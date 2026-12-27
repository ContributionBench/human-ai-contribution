"""Run a bounded block search against development and unseen cases."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from threading import Lock

from .blocks import PromptBlocks, decompose
from .cases import parse_json
from .hosted import MODELS, OpenAI
from .suite import grade, optimize, plan_masks, validate_cases


def add_commands(actions):
    split = actions.add_parser(
        "split", help="Split Markdown into editable, lockable prompt blocks."
    )
    split.add_argument("prompt", type=Path)
    split.add_argument("--json", required=True, type=Path, metavar="BLOCKS.json")
    lab = actions.add_parser(
        "lab", help="Try the interactive debugger with recorded API responses."
    )
    choices = lab.add_mutually_exclusive_group()
    choices.add_argument("--html", type=Path, help="Write the complete offline demo.")
    choices.add_argument(
        "--init", type=Path, metavar="DIR", help="Create a replayable example project."
    )
    p = actions.add_parser(
        "optimize",
        allow_abbrev=False,
        help="Choose a cut, freeze it and test it on held-out cases.",
    )
    p.add_argument("prompt", type=Path, help="Markdown or an edited blocks.json.")
    p.add_argument(
        "--tests", required=True, type=Path, help="JSONL or JSON array of cases."
    )
    sources = p.add_mutually_exclusive_group(required=True)
    sources.add_argument(
        "--model",
        choices=tuple(MODELS),
        help="OpenAI model. Preview only unless --execute is set.",
    )
    sources.add_argument(
        "--observations", type=Path, help="Replay a numeric suite trace offline."
    )
    p.add_argument(
        "--budget", type=float, help="Required USD spending limit for live runs."
    )
    p.add_argument(
        "--execute",
        action="store_true",
        help="Submit prompts and case inputs to OpenAI.",
    )
    p.add_argument("--effort", help="Model reasoning effort.")
    p.add_argument(
        "--max-tokens", type=int, help="Cap on generated tokens, including reasoning."
    )
    p.add_argument(
        "--repeats",
        type=int,
        help="Independent requests per input (default 1 or the saved count).",
    )
    p.add_argument("--workers", type=int, default=1, help="Concurrent calls (1 to 32).")
    p.add_argument(
        "--max-masks",
        type=int,
        help="Limit tested subsets (default 32 or the saved limit).",
    )
    p.add_argument(
        "--max-drop",
        type=float,
        default=0,
        help="Allowed mean loss on a 0 to 1 scale. Protected checks remain hard.",
    )
    p.add_argument("--json", type=Path, help="JSON report. Use - for stdout.")
    p.add_argument("--html", type=Path, help="Offline interactive report.")
    p.add_argument(
        "--markdown", type=Path, help="Markdown summary with IDs and numbers."
    )
    p.add_argument(
        "--trace", type=Path, help="Save numeric observations for offline replay."
    )
    p.add_argument(
        "--write-prompt",
        type=Path,
        help="Only write a shorter prompt after verification passes.",
    )
    p.add_argument(
        "--check", action="store_true", help="Return exit code 1 for a rejected cut."
    )


def fingerprint(blocks, cases):
    raw = json.dumps(
        [blocks.fingerprint, cases], ensure_ascii=True, separators=(",", ":")
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def make_trace(blocks, cases, model, repeats, max_masks, rows):
    return {
        "schema": "contributionbench.suite.v1",
        "fingerprint": fingerprint(blocks, cases),
        "model": model,
        "repeats": repeats,
        "max_masks": max_masks,
        "rows": sorted(rows, key=lambda r: (r["id"], r["mask"], r["repeat"])),
    }


def _replay(data, blocks, cases):
    keys = {"schema", "fingerprint", "model", "repeats", "max_masks", "rows"}
    if (
        not isinstance(data, dict)
        or data.keys() != keys
        or data["schema"] != "contributionbench.suite.v1"
    ):
        raise ValueError("Expected a ContributionBench suite trace.")
    if data["fingerprint"] != fingerprint(blocks, cases):
        raise ValueError("Trace does not match these blocks and test cases.")
    if data["model"] not in tuple(MODELS) + ("custom",):
        raise ValueError("Invalid trace model. Use custom for an external grader.")
    if not isinstance(data["rows"], list) or not 1 <= len(data["rows"]) <= 65536:
        raise ValueError("Expected 1 to 65,536 trace rows.")
    repeats = data["repeats"]
    if type(repeats) is not int or not 1 <= repeats <= 65536:
        raise ValueError("Invalid trace repeat count.")
    planned = set(plan_masks(len(blocks.fields), max_masks=data["max_masks"]))
    checks = cases[0]["expected"].keys()
    if len(data["rows"]) * len(checks) > 1048576:
        raise ValueError("Trace exceeds 1,048,576 check values.")
    splits = {case["id"]: case["split"] for case in cases}
    verification = set()
    seen = {}
    for row in data["rows"]:
        if not isinstance(row, dict) or row.keys() != {
            "id",
            "mask",
            "repeat",
            "scores",
        }:
            raise ValueError(
                "Expected id, mask, repeat and scores for every trace row."
            )
        cid, mask, rep, scores = (row[k] for k in ("id", "mask", "repeat", "scores"))
        if (
            not isinstance(cid, str)
            or cid not in splits
            or not isinstance(mask, str)
            or mask not in planned
        ):
            raise ValueError("Unknown case or invalid mask in trace.")
        if type(rep) is not int or not 1 <= rep <= repeats:
            raise ValueError("Invalid repeat index in trace.")
        if (
            not isinstance(scores, dict)
            or scores.keys() != checks
            or any(
                type(x) not in (int, bool) or x not in (0, 1) for x in scores.values()
            )
        ):
            raise ValueError("Expected a binary score for every named check.")
        if (cid, mask, rep) in seen:
            raise ValueError("Duplicate case, mask and repeat in trace.")
        seen[cid, mask, rep] = scores
        if splits[cid] == "verify":
            verification.add(mask)

    # Every row is unique and in range. Check the full saved design even when
    # the replay requests fewer repeats or masks. The verification grid may
    # contain just the original and frozen candidate, or extra recorded masks.
    ndev = sum(split == "dev" for split in splits.values())
    size = ndev * len(planned) + (len(cases) - ndev) * len(verification)
    if "1" * len(blocks.fields) not in verification or len(seen) != size * repeats:
        raise ValueError("Trace is missing observations for the saved design.")

    def evaluate(case, mask, repeat):
        try:
            return seen[case["id"], mask, repeat]
        except KeyError:
            raise ValueError(
                f"Missing observation for {case['id']}, mask {mask}, repeat {repeat}."
            ) from None

    return evaluate


def _dump(data):
    return json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def _template(path):
    source = path.read_bytes().decode(
        "utf-8-sig" if path.suffix.lower() == ".json" else "utf-8"
    )
    return (
        PromptBlocks.from_dict(parse_json(source))
        if path.suffix.lower() == ".json"
        else decompose(source)
    )


def _estimate(client, templates, cases, repeats):
    # Bound verification by the most expensive eligible non-baseline template.
    full, *alternatives = templates.values()
    verify = (full, max(alternatives, key=lambda s: len(s.encode("utf-8"))))
    # The per-call reserve is monotonic in input bytes. Do not enumerate
    # every possible verification mask, especially for large test sets.
    prices = (
        client.estimate(t + "\n" + case["input"])
        for case in cases
        for t in (templates.values() if case["split"] == "dev" else verify)
    )
    return round(math.fsum(prices) * repeats, 9)


def _run_optimization(args):
    from .cli import _new_paths, _records, _write
    from .suite_report import markdown

    stdout = args.json == Path("-")
    _new_paths(
        [
            None if stdout else args.json,
            args.html,
            args.markdown,
            args.trace,
            args.write_prompt,
        ]
    )
    blocks = _template(args.prompt)
    cases = _records(args.tests)
    validate_cases(cases)
    if not 1 <= len(blocks.fields) <= 20:
        raise ValueError("Use 1 to 20 optional blocks. Run split to review the locks.")
    if not 0 <= args.max_drop <= 1 or not 1 <= args.workers <= 32:
        raise ValueError("Use --max-drop in [0,1] and 1 to 32 workers.")
    client = None
    if args.observations:
        if args.execute or any(
            x is not None for x in (args.budget, args.effort, args.max_tokens)
        ):
            raise ValueError(
                "API options cannot be combined with offline observations."
            )
        data = _records(args.observations)
        compute = _replay(data, blocks, cases)
        model = data["model"]
    else:
        if args.budget is None:
            raise ValueError(
                "Provide --budget in USD. Preview does not submit requests."
            )
        data = {}
        model = args.model
        client = OpenAI(
            model, budget=args.budget, max_tokens=args.max_tokens, effort=args.effort
        )
    repeats = args.repeats if args.repeats is not None else data.get("repeats", 1)
    max_masks = (
        args.max_masks if args.max_masks is not None else data.get("max_masks", 32)
    )
    if repeats < 1 or repeats > data.get("repeats", 65536):
        raise ValueError("Invalid repeat count for this source.")
    masks = plan_masks(len(blocks.fields), max_masks=max_masks)
    ndev = sum(c["split"] == "dev" for c in cases)
    nverify = len(cases) - ndev
    calls = (len(masks) * ndev + 2 * nverify) * repeats
    if calls > 65536 or calls * len(cases[0]["expected"]) > 1048576:
        raise ValueError("Reduce the number of cases, repeats, masks or checks.")
    if len(blocks.prompt(masks[0]).encode()) * len(masks) > 64 * 1024 * 1024:
        raise ValueError(
            "Reduce --max-masks or shorten the template (64 MiB plan limit)."
        )
    templates = {mask: blocks.prompt(mask) for mask in masks}
    if client:
        bound = _estimate(client, templates, cases, repeats)
        preview = {
            "model": model,
            "locked": list(blocks.locked),
            "optional": list(blocks.fields),
            "masks": len(masks),
            "dev_cases": ndev,
            "verify_cases": nverify,
            "max_requests": calls,
            "upper_usd": bound,
            "budget": args.budget,
        }
        if stdout and not args.execute:
            sys.stdout.write(_dump(preview))
        else:
            print(
                f"{model} · {len(masks)} variants · {ndev} development + {nverify} verification cases\n"
                f"Locked: {', '.join(blocks.locked)}\nOptional: {', '.join(blocks.fields)}\n"
                f"At most {calls} requests. Conservative estimate ${bound:.6f} / ${args.budget:.6f}.",
                file=sys.stderr,
                flush=True,
            )
        client.preflight(bound)
        if not args.execute:
            if args.json and not stdout:
                _write(args.json, _dump(preview))
            print(
                "Preview only. Review the blocks and add --execute to submit to OpenAI.",
                file=sys.stderr,
            )
            return 0

        def compute(case, mask, repeat):
            reply = client(templates[mask] + "\n" + case["input"])
            return grade(reply["answer"], case["expected"])

    rows = []
    lock = Lock()

    def evaluate(case, mask, repeat):
        scores = compute(case, mask, repeat)
        with lock:
            rows.append(
                {"id": case["id"], "mask": mask, "repeat": repeat, "scores": scores}
            )
        return scores

    def freeze(mask):
        print(
            f"Frozen mask {mask}. Checking held-out cases.", file=sys.stderr, flush=True
        )

    try:
        result = optimize(
            list(blocks.fields),
            cases,
            evaluate,
            repeats=repeats,
            max_masks=max_masks,
            max_drop=args.max_drop,
            workers=args.workers,
            costs={k: len(v) for k, v in templates.items()},
            on_freeze=freeze,
        )
    finally:
        if client:
            print(
                "API usage",
                json.dumps(client.stats(), allow_nan=False),
                file=sys.stderr,
            )
    result.update(
        model=model, locked=list(blocks.locked), fingerprint=fingerprint(blocks, cases)
    )
    if client:
        result["usage"] = client.stats()
    if args.trace:
        _write(
            args.trace,
            _dump(make_trace(blocks, cases, model, repeats, max_masks, rows)),
        )
    if args.html:
        from .suite_report import render_suite

        _write(args.html, render_suite(result))
    summary = markdown(result)
    if args.markdown:
        _write(args.markdown, summary)
    if args.write_prompt:
        if (
            result["status"] == "verified"
            and result["selected_cost"] < result["full_cost"]
        ):
            _write(args.write_prompt, templates[result["mask"]])
        else:
            print("No verified reduction. No prompt written.", file=sys.stderr)
    if stdout:
        sys.stdout.write(_dump(result))
    else:
        if args.json:
            _write(args.json, _dump(result))
        print(summary)
    return int(args.check and result["status"] == "rejected")


def run(args):
    from .cli import _new_paths, _write

    if args.action == "split":
        _new_paths([args.json])
        b = decompose(args.prompt.read_bytes().decode("utf-8"))
        _write(args.json, _dump(b.to_dict()))
        print(
            f"{len(b.locked)} locked, {len(b.fields)} optional. Review the blocks before optimizing."
        )
        return 0
    if args.action == "lab":
        from .lab import init_project, lab_html

        if args.init:
            init_project(args.init)
            print(f"Created {args.init}. See README.md inside for the replay command.")
        else:
            page = args.html or Path("contributionbench-lab.html")
            _new_paths([page])
            _write(page, lab_html())
            if not args.html:
                import webbrowser

                webbrowser.open(page.resolve().as_uri())
        return 0
    return _run_optimization(args)
