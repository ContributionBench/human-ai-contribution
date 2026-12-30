"""Exclusive, private output reservations and failed-run journals."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from contextlib import ExitStack, contextmanager

PARTIAL_SCHEMA = "contributionbench.suite.partial.v1"


def _unchanged(current, expected):
    return (
        os.path.samestat(current, expected)
        and current.st_nlink == 1
        and current.st_size == expected.st_size
        and current.st_mtime_ns == expected.st_mtime_ns
    )


class _Outputs:
    def __init__(self, trace):
        self.files = {}
        self.written = []
        self.digests = {}
        self.changed = set()
        self.journal = trace.with_name(trace.name + ".partial.jsonl") if trace else None
        self.completed = 0

    def reserve(self, path, stack):
        # Keep the original descriptor open. Never reopen a path for writing.
        target = path.absolute()
        try:
            stream = stack.enter_context(
                open(
                    target,
                    "x+b",
                    # A concurrent write between a size check and our write
                    # must never be overwritten at a stale descriptor offset.
                    opener=lambda name, flags: os.open(name, flags | os.O_APPEND, 0o600),
                )
            )
        except FileExistsError:
            raise ValueError(
                f"Refusing to overwrite {path}. Choose a new path."
            ) from None
        self.files[path] = target, stream, os.fstat(stream.fileno())
        self.digests[path] = hashlib.sha256()
        if self.files[path][2].st_size:
            self.changed.add(path)
            raise ValueError(f"Output destination changed during optimization: {path}")

    def _stream(self, path):
        target, stream, identity = self.files[path]
        current = target.lstat()
        if not _unchanged(current, identity) or path in self.changed:
            self.changed.add(path)
            raise ValueError(f"Output destination changed during optimization: {path}")
        return stream

    def _write(self, path, text):
        stream = self._stream(path)
        target, _, before = self.files[path]
        payload = text.encode("utf-8")
        stream.write(payload)
        stream.flush()
        current = os.fstat(stream.fileno())
        if current.st_size != before.st_size + len(payload):
            self.changed.add(path)
            raise ValueError(f"Output destination changed during optimization: {path}")
        self.files[path] = target, stream, current
        self.digests[path].update(payload)
        return stream

    def write(self, path, text):
        stream = self._write(path, text)
        os.fsync(stream.fileno())
        self.written.append(path)

    def _append(self, data):
        self._write(
            self.journal, json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n"
        )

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

    def check(self, *, contents=False):
        for path in self.files:
            stream = self._stream(path)
            if contents:
                # Detect same-size edits, even with coarse timestamps.
                stream.seek(0)
                actual = hashlib.sha256()
                for chunk in iter(lambda: stream.read(65536), b""):
                    actual.update(chunk)
                if actual.digest() != self.digests[path].digest():
                    self.changed.add(path)
                    raise ValueError(
                        f"Output contents changed during optimization: {path}"
                    )

    def cleanup(self, keep):
        # If one cleanup fails, still attempt all the others. Never follow a
        # replacement symlink or delete a different file at the original name.
        with ExitStack() as stack:
            for path, (target, _, identity) in self.files.items():
                if path not in keep and path not in self.changed:
                    stack.callback(_remove, target, identity)


def _remove(target, identity):
    try:
        if _unchanged(target.lstat(), identity):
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
            outputs.check(contents=True)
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
