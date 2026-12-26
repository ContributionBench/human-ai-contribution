"""Optional GGUF inference for fixed targets and unrestricted greedy replies.

This module only opens local checkpoints. Public checks and archive replay
do not import it or require NumPy, llama-cpp-python or checkpoint files.
"""

import base64
import ctypes
import hashlib
import math
import time
from pathlib import Path

import llama_cpp as L
import numpy as np

import unit_archive as u

GREEDY_CONTEXT = 20480
GREEDY_BATCH = 512


class Engine:
    """A single CPU context with unified KV storage and explicit sequence IDs."""

    def __init__(
        self, model, weights, threads, *,
        context=u.CONTEXT, batch=u.BATCH, sequences=u.MAX_PATHS,
    ):
        self.model = model
        self.sequences = sequences
        _, _, name, checkpoint = u.MODELS[model]
        filename = Path(weights) / name
        with filename.open("rb") as f:
            u.require(hashlib.file_digest(f, "sha256").hexdigest() == checkpoint,
                      "checkpoint identity")
        L.llama_backend_init()
        mp = L.llama_model_default_params()
        mp.n_gpu_layers = 0
        self.net = L.llama_model_load_from_file(str(filename).encode(), mp)
        if not self.net:
            raise RuntimeError("failed to load checkpoint")
        self.vocab = L.llama_model_get_vocab(self.net)
        self.nv = L.llama_vocab_n_tokens(self.vocab)
        cp = L.llama_context_default_params()
        cp.n_ctx = context
        cp.n_batch = cp.n_ubatch = batch
        cp.n_threads = cp.n_threads_batch = threads
        cp.n_seq_max = sequences
        cp.kv_unified = True
        self.ctx = L.llama_init_from_model(self.net, cp)
        if not self.ctx:
            L.llama_model_free(self.net)
            raise RuntimeError("failed to create context")
        self.b = L.llama_batch_init(batch, 0, sequences)

    def close(self):
        L.llama_batch_free(self.b)
        L.llama_free(self.ctx)
        L.llama_model_free(self.net)

    def enc(self, message):
        raw = message.encode()
        buf = (ctypes.c_int32 * (len(raw) + 1))()
        n = L.llama_tokenize(self.vocab, raw, len(raw), buf, len(buf), False, True)
        u.require(n > 0, "prompt tokenization")
        return buf[:n]


class FreeEngine(Engine):
    """Sample by unrestricted argmax until the first EOG token or the cap."""

    def __init__(self, model, weights, threads, *, sequences, cap):
        super().__init__(
            model, weights, threads,
            context=GREEDY_CONTEXT, batch=GREEDY_BATCH, sequences=sequences,
        )
        self.cap = cap

    def decode_bytes(self, tokens):
        if not tokens:
            return b""
        tok = (ctypes.c_int32 * len(tokens))(*tokens)
        out = ctypes.create_string_buffer(131072)
        size = L.llama_detokenize(self.vocab, tok, len(tok), out, len(out), False, True)
        if size < 0:
            raise ValueError("detokenization")
        return out.raw[:size]

    def advance(self, nodes):
        b = self.b
        by_id = {}
        for start in range(0, len(nodes), GREEDY_BATCH):
            chunk = nodes[start : start + GREEDY_BATCH]
            b.n_tokens = len(chunk)
            for i, (token, pos, seqs, want) in enumerate(chunk):
                b.token[i] = token
                b.pos[i] = pos
                b.n_seq_id[i] = len(seqs)
                for j, sid in enumerate(seqs):
                    b.seq_id[i][j] = sid
                b.logits[i] = int(bool(want))
            status = L.llama_decode(self.ctx, b)
            if status:
                raise RuntimeError(f"llama_decode {status}")
            for i, (_, _, _, want) in enumerate(chunk):
                if not want:
                    continue
                z = np.ctypeslib.as_array(
                    L.llama_get_logits_ith(self.ctx, i), shape=(self.nv,)
                )
                k = int(z.argmax())
                lp = -math.log(np.exp(z - z[k]).sum(dtype=np.float64))
                if not math.isfinite(lp):
                    raise ValueError("nonfinite log probability")
                for sid in want:
                    if sid in by_id:
                        raise ValueError("duplicate next token")
                    by_id[sid] = (k, round(lp, 7))
        return by_id

    def generate(self, prompts):
        u.require(len(prompts) == self.sequences, "incomplete batch")
        L.llama_memory_clear(L.llama_get_memory(self.ctx), True)
        encoded = [self.enc(x) for x in prompts]
        trie, nodes = {}, []
        for sid, tokens in enumerate(encoded):
            branch = trie
            for pos, token in enumerate(tokens):
                if token not in branch:
                    branch[token] = (len(nodes), {})
                    nodes.append((token, pos, [], []))
                idx, branch = branch[token]
                nodes[idx][2].append(sid)
            nodes[idx][3].append(sid)
        if len(nodes) + self.sequences * (self.cap - 1) > GREEDY_CONTEXT:
            raise ValueError("KV budget")
        results = [([], []) for _ in prompts]
        end = [False for _ in prompts]
        t0 = time.monotonic()
        print(self.model, "prompt_nodes", len(nodes), flush=True)
        for step in range(self.cap):
            predictions = self.advance(nodes)
            if set(predictions) != {i for i in range(self.sequences) if not end[i]}:
                raise ValueError("incomplete decoding")
            nodes = []
            for sid, (k, lp) in predictions.items():
                tokens, lps = results[sid]
                tokens.append(k)
                lps.append(lp)
                end[sid] = bool(L.llama_vocab_is_eog(self.vocab, k))
                if not end[sid]:
                    nodes.append((k, len(encoded[sid]) + step, [sid], [sid]))
            if step % 10 == 0 or not nodes or step + 1 == self.cap:
                print(
                    self.model,
                    step + 1,
                    len(nodes),
                    sum(len(t) for t, _ in results),
                    round(time.monotonic() - t0, 1),
                    flush=True,
                )
            if not nodes:
                break
        for src, (tokens, lps), eog in zip(encoded, results, end, strict=True):
            raw = self.decode_bytes(tokens[:-1] if eog else tokens)
            text = raw.decode("utf-8", errors="replace")
            item = {
                "prompt_ids": src,
                "generated_ids": tokens,
                "logp": lps,
                "finish": "eog" if eog else "cap",
                "text": text,
            }
            if raw != text.encode():
                item["bytes_base64"] = base64.b64encode(raw).decode("ascii")
            yield item
