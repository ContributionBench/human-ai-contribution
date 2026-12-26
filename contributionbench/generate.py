"""Unrestricted greedy generation from a local GGUF checkpoint."""

from __future__ import annotations

import math

from .gguf import _LocalModel


class GGUFGenerator(_LocalModel):
    """Return the generated text verbatim up to an end token or the length cap."""

    def __init__(
        self,
        model_path,
        *,
        template="chatml",
        context=2048,
        threads=2,
        max_tokens=128,
    ):
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        if type(context) is int and max_tokens >= context:
            raise ValueError("context must fit the prompt and max_tokens")
        super().__init__(
            model_path, template=template, context=context, threads=threads
        )
        self.max_tokens = max_tokens
        self.truncated = False

    def __call__(self, prompt: str) -> str:
        backend = self._active
        self.truncated = False
        prefix = self._prefix(prompt)
        self._check_context(len(prefix) + self.max_tokens)
        model = backend.model
        model.reset()
        model.eval(prefix)
        raw = bytearray()
        for step in range(self.max_tokens):
            # Read the last decoded row before the next eval replaces its buffer.
            logits = backend.logits(-1)
            token = int(logits.argmax())
            if not math.isfinite(float(logits[token])):
                raise ValueError("Nonfinite model logits")
            if backend.lib.llama_vocab_is_eog(backend.vocab, token):
                break
            raw.extend(backend._piece(token))
            if step + 1 < self.max_tokens:
                model.eval([token])
        else:
            self.truncated = True
        # A cap can split a UTF-8 code point. Decode once across the whole stream.
        return raw.decode("utf-8", errors="replace")
