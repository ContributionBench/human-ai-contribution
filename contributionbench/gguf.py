"""Local decoder-only GGUF support and fixed-answer negative log likelihood."""

from __future__ import annotations

import ctypes
import math
from bisect import bisect_left
from itertools import accumulate
from pathlib import Path

TEMPLATES = ("chatml", "qwen3", "plain")
_START = "<|im_start|>"
_END = "<|im_end|>"
_CHAT_PIECES = {_START.encode(), _END.encode(), b"<think>", b"</think>"}


class _InputError(ValueError):
    """An input or context diagnostic containing no caller-supplied text."""


def _literal(text):
    if any(t in text for t in ("\x00", "<|", "<think>", "</think>")):
        raise _InputError("NULs and reserved template markers are not allowed")
    return text.encode("utf-8")


def _prompt(prompt, template):
    if not isinstance(prompt, str) or (template == "plain" and not prompt):
        raise ValueError("Expected a string prompt (nonempty for plain)")
    raw = _literal(prompt)
    if template == "plain":
        return raw
    wrapped = (
        _START.encode()
        + b"user\n"
        + raw
        + _END.encode()
        + b"\n"
        + _START.encode()
        + b"assistant\n"
    )
    if template == "qwen3":
        wrapped += b"<think>\n\n</think>\n\n"
    return wrapped


def _answer(units):
    if (
        not isinstance(units, list)
        or not units
        or any(not isinstance(u, str) or not u for u in units)
    ):
        raise ValueError("Expected a nonempty list of nonempty string units")
    return _literal("".join(units))


def _align(units, pieces):
    """Assign each token to the unit containing its last UTF-8 byte."""
    cuts = list(accumulate(len(u.encode("utf-8")) for u in units))
    counts = [0] * len(units)
    owners, crossings = [], []
    start = 0
    for i, piece in enumerate(pieces):
        end = start + len(piece)
        unit = bisect_left(cuts, end)
        if unit and start < cuts[unit - 1]:
            crossings.append(i)
        counts[unit] += 1
        owners.append(unit)
        start = end
    if 0 in counts:
        raise ValueError(
            f"Unit {counts.index(0)} has no assigned tokens (zero-based). "
            "Merge adjacent units or move the boundary."
        )
    return owners, tuple(counts), tuple(crossings)


class _Backend:
    """Keep all optional imports and native resources behind this boundary."""

    def __init__(self, path, context, threads):
        try:
            import llama_cpp
            import numpy
        except (ImportError, OSError, RuntimeError) as exc:
            raise RuntimeError(
                "Local inference requires a working llama-cpp-python installation "
                "and NumPy. See docs/local-models.md."
            ) from exc

        self.lib = llama_cpp
        self.np = numpy
        self.batch_size = min(context, 128)
        self.model = llama_cpp.Llama(
            model_path=str(path),
            n_ctx=context,
            n_batch=self.batch_size,
            n_ubatch=self.batch_size,
            n_threads=threads,
            n_threads_batch=threads,
            n_gpu_layers=0,
            verbose=False,
        )
        try:
            net = self.model.model
            if llama_cpp.llama_model_has_encoder(
                net
            ) or not llama_cpp.llama_model_has_decoder(net):
                raise ValueError("Expected a decoder-only language model")
            self.vocab = llama_cpp.llama_model_get_vocab(net)
            self.nv = self.model.n_vocab()
            self.context = min(context, self.model.n_ctx())
        except BaseException:
            self.model.close()
            raise

    def close(self):
        self.model.close()

    def _piece(self, token):
        buf = ctypes.create_string_buffer(128)
        size = self.lib.llama_token_to_piece(self.vocab, token, buf, len(buf), 0, True)
        if size < 0:
            buf = ctypes.create_string_buffer(-size)
            size = self.lib.llama_token_to_piece(
                self.vocab, token, buf, len(buf), 0, True
            )
        if not 0 < size <= len(buf):
            raise ValueError("Invalid token byte length")
        return buf.raw[:size]

    def encode(self, raw, *, chat):
        tokens = self.model.tokenize(raw, add_bos=False, special=chat)
        if not tokens or any(t < 0 or t >= self.nv for t in tokens):
            raise ValueError("Empty or invalid token sequence")
        pieces = [self._piece(t) for t in tokens]
        if b"".join(pieces) != raw:
            raise ValueError("The tokenizer changed the provided UTF-8 bytes")
        if chat:
            for marker, count in ((_START, 2), (_END, 1)):
                if pieces.count(marker.encode()) != count:
                    raise ValueError(
                        "This model does not recognize the ChatML delimiters"
                    )
        for token, piece in zip(tokens, pieces, strict=True):
            if chat and piece in _CHAT_PIECES:
                continue
            if self.lib.llama_vocab_is_eog(
                self.vocab, token
            ) or self.lib.llama_vocab_is_control(self.vocab, token):
                raise ValueError("Unexpected control token in prompt or answer")
        return tokens, pieces

    def logits(self, row):
        ptr = self.lib.llama_get_logits_ith(self.model.ctx, row)
        if not ptr:
            raise RuntimeError("Missing next-token logits")
        return self.np.ctypeslib.as_array(ptr, shape=(self.nv,))

    def _nll(self, row, target):
        np = self.np
        logits = self.logits(row).astype(np.float64)
        peak = float(logits.max())
        if not math.isfinite(peak):
            raise ValueError("Nonfinite model logits")
        return (
            peak - float(logits[target]) + math.log(float(np.exp(logits - peak).sum()))
        )

    def losses(self, prefix, target):
        # Only the prompt's last position and the answer's earlier positions
        # need logits. Never allocate a context-by-vocabulary score matrix.
        lib, ctx = self.lib, self.model.ctx
        lib.llama_memory_clear(lib.llama_get_memory(ctx), True)
        history = prefix + target[:-1]
        first = len(prefix) - 1
        batch = lib.llama_batch_init(self.batch_size, 0, 1)
        values = []
        try:
            for offset in range(0, len(history), self.batch_size):
                chunk = history[offset : offset + self.batch_size]
                batch.n_tokens = len(chunk)
                for i, token in enumerate(chunk):
                    batch.token[i] = token
                    batch.pos[i] = offset + i
                    batch.n_seq_id[i] = 1
                    batch.seq_id[i][0] = 0
                    batch.logits[i] = int(offset + i >= first)
                status = lib.llama_decode(ctx, batch)
                if status:
                    raise RuntimeError(f"llama_decode failed with status {status}")
                for i in range(max(0, first - offset), len(chunk)):
                    values.append(self._nll(i, target[offset + i - first]))
        finally:
            lib.llama_batch_free(batch)
        return values


class _LocalModel:
    """Share the loader, chat format and cleanup between both inference modes."""

    def __init__(self, model_path, *, template="chatml", context=2048, threads=2):
        if template not in TEMPLATES:
            raise ValueError(f"Choose a template from {TEMPLATES}")
        if type(context) is not int or not 2 <= context <= 2**31 - 1:
            raise ValueError("context must be an integer of at least 2")
        if type(threads) is not int or not 1 <= threads <= 512:
            raise ValueError("threads must be an integer from 1 to 512")
        path = Path(model_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError("Expected a local GGUF model file")
        with path.open("rb") as stream:
            if stream.read(4) != b"GGUF":
                raise ValueError("Missing GGUF file signature")
        self.template = template
        self._backend = _Backend(path, context, threads)

    @property
    def _active(self):
        if self._backend is None:
            raise RuntimeError("Model is closed")
        return self._backend

    def __enter__(self):
        if self._backend is None:
            raise RuntimeError("Model is closed")
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def close(self):
        if self._backend is not None:
            self._backend.close()
            self._backend = None

    def _prefix(self, prompt):
        raw = _prompt(prompt, self.template)
        tokens, _ = self._active.encode(raw, chat=self.template != "plain")
        return tokens

    def _check_context(self, required):
        if required > self._active.context:
            raise _InputError(
                f"Need {required} tokens, exceeding context {self._active.context}"
            )


class GGUFScorer(_LocalModel):
    """Score a literal continuation. Use one context per worker and close after use."""

    unit_token_counts: tuple[int, ...] = ()
    crossing_tokens: tuple[int, ...] = ()

    def __call__(self, prompt: str, units: list[str]) -> list[float]:
        """Sum token losses per unit in nats, conditioned on the actual prefix."""
        backend = self._active
        self.unit_token_counts = self.crossing_tokens = ()
        answer = _answer(units)
        prefix = self._prefix(prompt)
        target, pieces = backend.encode(answer, chat=False)
        self._check_context(len(prefix) + len(target))
        owners, counts, crossings = _align(units, pieces)
        by_unit = [[] for _ in units]
        for owner, loss in zip(owners, backend.losses(prefix, target), strict=True):
            if not math.isfinite(loss) or loss < 0:
                raise ValueError("Invalid negative log likelihood")
            by_unit[owner].append(loss)
        sums = [math.fsum(values) for values in by_unit]
        self.unit_token_counts = counts
        self.crossing_tokens = crossings
        return sums
