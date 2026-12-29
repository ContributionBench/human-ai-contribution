"""Exclusive, private output reservations and failed-run journals."""

from __future__ import annotations

import json
import os
import sys
from contextlib import ExitStack, contextmanager

PARTIAL_SCHEMA = "contributionbench.suite.partial.v1"


class _Outputs:
    def __init__(self, trace):
        self.files = {}
        self.written = []
        self.journal = trace.with_name(trace.name + ".partial.jsonl") if trace else None
        self.completed = 0

    def reserve(self, path, stack):
        # Keep the original descriptor open. Never reopen a path for writing.
        target = path.absolute()
        try:
            stream = stack.enter_context(
                open(
                    target,
                    "x",
                    encoding="utf-8",
                    newline="\n",
                    opener=lambda name, flags: os.open(name, flags, 0o600),
                )
            )
        except FileExistsError:
            raise ValueError(
                f"Refusing to overwrite {path}. Choose a new path."
            ) from None
        self.files[path] = target, stream, os.fstat(stream.fileno())

    def _stream(self, path):
        target, stream, identity = self.files[path]
        current = target.lstat()
        if not os.path.samestat(current, identity) or current.st_nlink != 1:
            raise ValueError(f"Output destination changed during optimization: {path}")
        return stream

    def write(self, path, text):
        stream = self._stream(path)
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
        self.written.append(path)

    def _append(self, data):
        stream = self._stream(self.journal)
        stream.write(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")
        stream.flush()

    def start(self, fingerprint, model, repeats, max_masks):
        """Write the recovery header before the first paid request."""
        if self.journal:
            self._append(
                {
                    "schema": PARTIAL_SCHEMA,
                    "fingerprint": fingerprint,
                    "model": model,
                    "repeats": repeats,
                    "max_masks": max_masks,
                }
            )
            os.fsync(self._stream(self.journal).fileno())

    def record(self, row):
        # run_project serializes completed grades, including concurrent replies.
        self._append(row)
        self.completed += 1

    def check(self):
        for path in self.files:
            self._stream(path)

    def cleanup(self, keep):
        # If one cleanup fails, still attempt all the others. Never follow a
        # replacement symlink or delete a different file at the original name.
        with ExitStack() as stack:
            for path, (target, _, identity) in self.files.items():
                if path not in keep:
                    stack.callback(_remove, target, identity)


def _remove(target, identity):
    try:
        if os.path.samestat(target.lstat(), identity):
            target.unlink()
    except FileNotFoundError:
        pass


@contextmanager
def reserve_outputs(paths, *, trace=None):
    """Reserve a group, discarding every unfinished or unused destination."""
    outputs = _Outputs(trace)
    try:
        with ExitStack() as stack:
            for path in (*paths, outputs.journal):
                if path is not None:
                    outputs.reserve(path, stack)
            outputs.check()
            yield outputs
        outputs.check()
        outputs.cleanup(outputs.written)
    except BaseException:
        keep = {outputs.journal} if outputs.completed else set()
        outputs.cleanup(keep)
        if keep:
            outputs._stream(outputs.journal)
            print(
                f"Partial diagnostic only: {outputs.completed} completed rows in "
                f"{outputs.journal}. Cannot be replayed.",
                file=sys.stderr,
            )
        raise
