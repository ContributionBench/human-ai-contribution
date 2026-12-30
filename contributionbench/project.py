"""One rendering, grading and trace format for local predictors and the CLI."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from threading import Event, Lock

from .blocks import PromptBlocks
from .core import MAX_CELLS, MAX_EVALS
from .optimize_files import reserve_outputs
from .suite import grade, optimize, plan_masks, validate_cases


def resolve_project_input(path, *, tests=False):
    """Keep CLI and Action parsing consistent for in-workspace aliases."""
    resolved = path.resolve(strict=True)
    suffixes = {".jsonl", ".ndjson"} if tests else {".json"}
    if (path.suffix.lower() in suffixes) != (resolved.suffix.lower() in suffixes):
        raise ValueError("A symlink changes the input format. Use the target directly.")
    return resolved


def fingerprint(blocks, cases):
    raw = json.dumps(
        [blocks.fingerprint, cases], ensure_ascii=True, separators=(",", ":")
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def make_trace(
    blocks, cases, model, repeats, max_masks, rows, *, result=None, settings=None
):
    """Legacy fixtures contain a score grid. New runs also bind a decision policy."""
    data = {
        "schema": "contributionbench.suite.v1",
        "fingerprint": fingerprint(blocks, cases),
        "model": model,
        "repeats": repeats,
        "max_masks": max_masks,
        "rows": sorted(rows, key=lambda r: (r["id"], r["mask"], r["repeat"])),
    }
    if result is not None:
        from . import __version__

        data.update(
            schema="contributionbench.suite.v2",
            version=__version__,
            policy={k: result[k] for k in ("min_score", "max_drop", "mask")},
            settings=settings,
        )
    return data


def trace_text(trace, path):
    # A single trace object, even when the destination requests JSON Lines.
    indent = None if path.suffix.lower() in (".jsonl", ".ndjson") else 2
    return json.dumps(trace, indent=indent, allow_nan=False) + "\n"


def templates_for(blocks, cases, repeats, max_masks):
    validate_cases(cases)
    if not isinstance(blocks, PromptBlocks):
        raise TypeError(
            "Expected PromptBlocks. Use decompose or PromptBlocks.from_dict."
        )
    if not 1 <= len(blocks.fields) <= 20:
        raise ValueError("Use 1 to 20 optional blocks. Run split to review the locks.")
    if type(repeats) is not int or not 1 <= repeats <= MAX_EVALS:
        raise ValueError("Invalid repeat count.")
    masks = plan_masks(len(blocks.fields), max_masks=max_masks)
    ndev = sum(c["split"] == "dev" for c in cases)
    calls = (len(masks) * ndev + 2 * (len(cases) - ndev)) * repeats
    if calls > MAX_EVALS or calls * len(cases[0]["expected"]) > MAX_CELLS:
        raise ValueError("Reduce the number of cases, repeats, masks or checks.")
    if len(blocks.prompt(masks[0]).encode()) * len(masks) > 64 * 1024 * 1024:
        raise ValueError(
            "Reduce --max-masks or shorten the template (64 MiB plan limit)."
        )
    return {mask: blocks.prompt(mask) for mask in masks}


def check_rendered_overlap(templates, cases):
    """Check known cross-split collisions and return any deferred mask check."""
    # Different inputs can render identically if the longer one starts with a
    # removed paragraph. Equal rendered prompts must share the final line.
    dev = [c["input"] for c in cases if c["split"] == "dev"]
    verify = [c["input"] for c in cases if c["split"] == "verify"]
    suffix = {x.rpartition("\n")[2] for x in dev}.intersection(
        x.rpartition("\n")[2] for x in verify
    )
    if not suffix:
        return lambda mask: None

    def keys(group, masks):
        inputs = [x.encode() for x in group if x.rpartition("\n")[2] in suffix]
        for mask in masks:
            prefix = hashlib.sha256(templates[mask].encode() + b"\n")
            for item in inputs:
                key = prefix.copy()
                key.update(item)
                yield key.digest()

    seen = set(keys(dev, templates))

    def check(masks):
        if any(k in seen for k in keys(verify, masks)):
            raise ValueError(
                "A rendered prompt is identical across splits. Review multiline inputs and block boundaries."
            )

    full = next(iter(templates))
    if len(verify) * len(templates) <= MAX_EVALS:
        check(templates)
        return lambda mask: None
    # Avoid a quadratic search. Only the original and frozen proposal will be used.
    check([full])
    return lambda mask: check([mask]) if mask != full else None


def run_project(
    blocks,
    cases,
    templates,
    *,
    predict=None,
    replay=None,
    model="custom",
    repeats=1,
    max_masks=32,
    max_drop=0.0,
    min_score=0.0,
    workers=1,
    on_freeze=None,
    on_row=None,
    record=False,
    settings=None,
):
    if (predict is None) == (replay is None):
        raise ValueError("Provide a predictor or a replay.")
    if not callable(predict if predict is not None else replay):
        raise TypeError("Expected a callable predictor or replay.")
    if on_freeze is not None and not callable(on_freeze):
        raise TypeError("Expected a callable on_freeze hook.")
    # Keep both the scored cases and the fingerprint stable if a callback
    # changes the caller's original objects.
    cases = json.loads(json.dumps(cases, allow_nan=False))
    check_overlap = check_rendered_overlap(templates, cases)
    rows = []
    lock = Lock()
    stopped = Event()

    def evaluate(case, mask, repeat):
        # Workers already dispatched may finish. Keep queued work from
        # spending more when prediction, grading or a journal write fails.
        if stopped.is_set():
            raise ValueError("Optimization stopped after an earlier failure.")
        try:
            return measure(case, mask, repeat)
        except BaseException:
            stopped.set()
            raise

    def measure(case, mask, repeat):
        if predict is None:
            scores = replay(case, mask, repeat)
        else:
            scores = grade(
                predict(templates[mask] + "\n" + case["input"]), case["expected"]
            )
        if record:
            row = {"id": case["id"], "mask": mask, "repeat": repeat, "scores": scores}
            with lock:
                if on_row is not None:
                    on_row(row)
                rows.append(row)
        return scores

    def freeze(mask):
        check_overlap(mask)
        if on_freeze is not None:
            on_freeze(mask)

    result = optimize(
        list(blocks.fields),
        cases,
        evaluate,
        repeats=repeats,
        max_masks=max_masks,
        max_drop=max_drop,
        min_score=min_score,
        workers=workers,
        costs={k: len(v) for k, v in templates.items()},
        on_freeze=freeze,
    )
    result.update(
        model=model,
        locked=list(blocks.locked),
        fingerprint=fingerprint(blocks, cases),
        source="replay"
        if replay is not None
        else "callback"
        if model == "custom"
        else "api",
        settings=settings,
    )
    trace = (
        make_trace(
            blocks,
            cases,
            model,
            repeats,
            max_masks,
            rows,
            result=result,
            settings=settings,
        )
        if record
        else None
    )
    return result, trace


def optimize_prompt(
    blocks: PromptBlocks,
    cases: list[dict],
    predict,
    *,
    repeats=1,
    max_masks=32,
    max_drop=0.0,
    min_score=0.0,
    workers=1,
    on_freeze=None,
    trace_path=None,
) -> dict:
    """Grade predict(rendered_text) locally. Only the prompt and input reach predict.

    Pass a new trace_path to save numeric observations for offline CLI replay.
    Use blocks.prompt(result["mask"]) only after checking for status "verified".
    """
    path = Path(trace_path) if trace_path is not None else None
    if path is not None and (
        path.exists() or path.is_symlink() or not path.parent.is_dir()
    ):
        raise ValueError("Choose a new trace path in an existing directory.")
    templates = templates_for(blocks, cases, repeats, max_masks)
    with reserve_outputs([path], trace=path) as files:
        if path is not None:
            files.start(fingerprint(blocks, cases), "custom", repeats, max_masks)
        result, trace = run_project(
            blocks,
            cases,
            templates,
            predict=predict,
            repeats=repeats,
            max_masks=max_masks,
            max_drop=max_drop,
            min_score=min_score,
            workers=workers,
            on_freeze=on_freeze,
            on_row=files.record if path is not None else None,
            record=path is not None,
        )
        if path is not None:
            files.write(path, trace_text(trace, path))
    return result
