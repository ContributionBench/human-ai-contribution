"""Run a bounded block search against development and unseen cases."""

from __future__ import annotations

import json
import math
import re
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .blocks import PromptBlocks, decompose
from .cases import _object, parse_json
from .optimize_files import PARTIAL_SCHEMA, reserve_outputs
from .project import (
    check_rendered_overlap,
    fingerprint,
    resolve_project_input,
    run_project,
    templates_for,
    trace_text,
)
from .providers import ALL_MODELS, PROVIDERS, client_for, validate_settings
from .suite import plan_masks, validate_cases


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
    p.add_argument(
        "--provider",
        choices=tuple(PROVIDERS),
        help="For --model. Defaults to openai. Select anthropic or gemini explicitly.",
    )
    sources = p.add_mutually_exclusive_group(required=True)
    sources.add_argument(
        "--model",
        choices=ALL_MODELS,
        help="Provider model ID. Preview only unless --execute is set.",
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
        help="Submit prompts and case inputs to the selected provider.",
    )
    p.add_argument("--effort", help="OpenAI reasoning effort.")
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
        default=None,
        help="Allowed mean loss on a 0 to 1 scale. Protected checks remain hard.",
    )
    p.add_argument(
        "--min-score",
        help="Required absolute candidate accuracy on both splits, from 0 to 1. Zero passes always fails.",
    )
    p.add_argument(
        "--require-cut",
        action="store_true",
        help="Fail unless a shorter prompt is verified. Implies --check.",
    )
    p.add_argument("--json", type=Path, help="JSON report. Use - for stdout.")
    p.add_argument("--html", type=Path, help="Offline interactive report.")
    p.add_argument(
        "--markdown", type=Path, help="Markdown summary with IDs and numbers."
    )
    p.add_argument(
        "--trace",
        type=Path,
        help="Save numeric scores for replay. Interrupted live runs keep completed rows in FILE.partial.jsonl.",
        metavar="FILE",
    )
    p.add_argument(
        "--write-prompt",
        type=Path,
        help="Only write a shorter prompt after verification passes.",
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="Exit 1 on rejection. Requires --observations or --execute.",
    )


def _fraction(x):
    return type(x) in (int, float) and 0 <= x <= 1


def _parse_trace(raw):
    # Keep saved thresholds exact until the same precision check used by the
    # CLI. Every other numeric field in a valid trace is an integer.
    from .cli import parse_threshold

    def decimal(raw):
        try:
            value = Decimal(raw)
        except InvalidOperation:
            raise ValueError("Expected a finite JSON number.") from None
        if not value.is_finite():
            raise ValueError("Expected a finite JSON number.")
        return value

    data = json.loads(
        raw, object_pairs_hook=_object, parse_float=decimal, parse_constant=decimal
    )
    if isinstance(data, dict) and isinstance(data.get("policy"), dict):
        for key in ("min_score", "max_drop"):
            value = data["policy"].get(key)
            if isinstance(value, Decimal):
                data["policy"][key] = parse_threshold(str(value), f"Saved {key}")
    return data


def _validate_metadata(data):
    version, policy, settings = (data.get(k) for k in ("version", "policy", "settings"))
    if (
        not isinstance(version, str)
        or not re.fullmatch(r"[0-9]{1,6}(?:\.[0-9]{1,6}){2}", version)
        or not isinstance(policy, dict)
        or policy.keys() != {"mask", "min_score", "max_drop"}
        or not _fraction(policy["min_score"])
        or not _fraction(policy["max_drop"])
        or not isinstance(policy["mask"], str)
        or not re.fullmatch("[01]{1,20}", policy["mask"])
    ):
        raise ValueError("Invalid saved decision policy or version.")
    validate_settings(data.get("model"), settings)


def _replay(data, blocks, cases):
    keys = {"schema", "fingerprint", "model", "repeats", "max_masks", "rows"}
    if not isinstance(data, dict) or "schema" not in data:
        raise ValueError("Expected a ContributionBench suite trace.")
    if data.get("schema") == "contributionbench.suite.v2":
        keys.update({"version", "policy", "settings"})
        _validate_metadata(data)
    elif data.get("schema") != "contributionbench.suite.v1":
        raise ValueError("Expected a ContributionBench suite trace.")
    if data.keys() != keys:
        raise ValueError("Unexpected trace fields.")
    if data["fingerprint"] != fingerprint(blocks, cases):
        raise ValueError("Trace does not match these blocks and test cases.")
    if data["model"] not in ALL_MODELS + ("custom",):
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

    if "policy" in data and data["policy"]["mask"] not in verification:
        raise ValueError("Trace lacks the original frozen proposal.")

    def evaluate(case, mask, repeat):
        try:
            return seen[case["id"], mask, repeat]
        except KeyError:
            raise ValueError(
                f"Missing observation for {case['id']}, mask {mask}, repeat {repeat}."
            ) from None

    return evaluate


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
    from .cli import _dump, _new_paths, _records, parse_threshold
    from .suite_report import markdown

    args.min_score = parse_threshold(args.min_score)
    args.max_drop = parse_threshold(args.max_drop, "--max-drop")
    stdout = args.json == Path("-")
    destinations = [
        None if stdout else args.json,
        args.html,
        args.markdown,
        args.trace,
        args.write_prompt,
    ]
    _new_paths(destinations)
    blocks = _template(resolve_project_input(args.prompt))
    cases = _records(resolve_project_input(args.tests, tests=True))
    validate_cases(cases)
    if not 1 <= len(blocks.fields) <= 20:
        raise ValueError("Use 1 to 20 optional blocks. Run split to review the locks.")
    if not 1 <= args.workers <= 32:
        raise ValueError("Use 1 to 32 workers.")
    if args.model and not args.execute and (args.check or args.require_cut):
        raise ValueError(
            "A cost preview cannot pass a check. Supply --observations for replay or remove the check flags to preview."
        )
    client = replay = predict = None
    if args.observations:
        if args.execute or any(
            x is not None
            for x in (args.provider, args.budget, args.effort, args.max_tokens)
        ):
            raise ValueError(
                "API options cannot be combined with offline observations."
            )
        raw = args.observations.read_text(encoding="utf-8-sig")
        # A recovery journal is JSON Lines. Recognize its header before
        # the single-object parser would give an opaque extra-data error.
        if raw.startswith('{"schema":"' + PARTIAL_SCHEMA + '"'):
            raise ValueError("An incomplete diagnostic journal cannot be replayed.")
        data = _parse_trace(raw)
        replay = _replay(data, blocks, cases)
        for key in ("repeats", "max_masks"):
            if getattr(args, key) is not None and getattr(args, key) != data[key]:
                raise ValueError(
                    "Replay must use every saved repeat and the recorded mask budget."
                )
        for key, value in data.get("policy", {}).items():
            if (
                key != "mask"
                and getattr(args, key) is not None
                and getattr(args, key) != value
            ):
                raise ValueError(
                    "Replay must use the saved score thresholds. Use new cases for a different policy."
                )
        model = data["model"]
    else:
        if args.budget is None:
            raise ValueError(
                "Provide --budget in USD. Preview does not submit requests."
            )
        data = {}
        model = args.model
        client = client_for(
            args.provider or "openai",
            model,
            budget=args.budget,
            max_tokens=args.max_tokens,
            effort=args.effort,
        )
    repeats = args.repeats if args.repeats is not None else data.get("repeats", 1)
    max_masks = (
        args.max_masks if args.max_masks is not None else data.get("max_masks", 32)
    )
    policy = data.get("policy", {})
    max_drop = policy.get(
        "max_drop", args.max_drop if args.max_drop is not None else 0.0
    )
    min_score = policy.get(
        "min_score", args.min_score if args.min_score is not None else 0.0
    )
    if not _fraction(max_drop) or not _fraction(min_score):
        raise ValueError("Use --max-drop and --min-score in [0,1].")
    templates = templates_for(blocks, cases, repeats, max_masks)
    ndev = sum(c["split"] == "dev" for c in cases)
    nverify = len(cases) - ndev
    calls = (len(templates) * ndev + 2 * nverify) * repeats
    settings = data.get("settings")
    if client:
        if not args.execute:
            check_rendered_overlap(templates, cases)
        bound = _estimate(client, templates, cases, repeats)
        preview = {
            "provider": client.provider,
            "model": model,
            "locked": list(blocks.locked),
            "optional": list(blocks.fields),
            "masks": len(templates),
            "max_drop": max_drop,
            "min_score": min_score,
            "effort": client.effort,
            "max_tokens": client.max_tokens,
            "dev_cases": ndev,
            "verify_cases": nverify,
            "max_requests": calls,
            "upper_usd": bound,
            "budget": args.budget,
        }
        if client.provider == "anthropic":
            print(
                "Claude requests use global inference routing. Check your regional requirements.",
                file=sys.stderr,
            )
        if args.execute or not stdout:
            print(
                f"{client.provider} / {model} / {len(templates)} variants / {ndev} development + {nverify} verification cases\n"
                f"Locked: {', '.join(blocks.locked)}\nOptional: {', '.join(blocks.fields)}\n"
                f"At most {calls} requests. Conservative estimate ${bound:.9f} / ${args.budget:.9f}.",
                file=sys.stderr,
                flush=True,
            )
        client.preflight(bound)
        if not args.execute:
            # Test every planned destination, including the recovery journal.
            # Only an explicitly requested preview JSON file survives.
            with reserve_outputs(destinations, trace=args.trace) as files:
                if args.json and not stdout:
                    files.write(args.json, _dump(preview))
            if stdout:
                sys.stdout.write(_dump(preview, stdout=True))
            elif args.json:
                print(f"Wrote {args.json}", file=sys.stderr)
            print(
                f"Preview only. Review the blocks and add --execute to submit to {client.provider}.",
                file=sys.stderr,
            )
            return 0

        settings = {
            "provider": client.provider,
            "max_tokens": client.max_tokens,
            "effort": client.effort,
        }

        def predict(text):
            return client(text)["answer"]

    def freeze(mask):
        if policy and policy["mask"] != mask:
            raise ValueError(
                "The recomputed choice differs from the frozen mask in this trace."
            )
        print(
            f"Frozen mask {mask}. Checking "
            + ("recorded verification cases." if replay else "held-out cases."),
            file=sys.stderr,
            flush=True,
        )

    journal = args.trace if client else None
    with reserve_outputs(destinations, trace=journal) as files:
        if journal:
            files.start(fingerprint(blocks, cases), model, repeats, max_masks)
        try:
            result, trace = run_project(
                blocks,
                cases,
                templates,
                predict=predict,
                replay=replay,
                model=model,
                repeats=repeats,
                max_masks=max_masks,
                max_drop=max_drop,
                min_score=min_score,
                workers=args.workers,
                on_freeze=freeze,
                on_row=files.record if journal else None,
                record=bool(args.trace),
                settings=settings,
            )
        finally:
            if client:
                print(
                    "API usage",
                    json.dumps(client.stats(), allow_nan=False),
                    file=sys.stderr,
                )
        if client:
            result["usage"] = client.stats()
        if args.trace:
            files.write(args.trace, trace_text(trace, args.trace))
        if args.html:
            from .suite_report import render_suite

            files.write(args.html, render_suite(result))
        summary = markdown(result)
        if args.markdown:
            files.write(args.markdown, summary)
        if args.write_prompt:
            if (
                result["status"] == "verified"
                and result["selected_cost"] < result["full_cost"]
            ):
                files.write(args.write_prompt, templates[result["mask"]])
            else:
                print("No verified reduction. No prompt written.", file=sys.stderr)
        if args.json and not stdout:
            files.write(args.json, _dump(result))
    for path in files.written:
        print(f"Wrote {path}", file=sys.stderr)
    if stdout:
        sys.stdout.write(_dump(result, stdout=True))
    else:
        # The UTF-8 Markdown file keeps its typography on a legacy console.
        try:
            print(summary)
        except UnicodeEncodeError:
            print(summary.encode("ascii", errors="replace").decode())
    return int(
        (args.check and result["status"] == "rejected")
        or (args.require_cut and result["status"] != "verified")
    )


def run(args):
    from .cli import _dump, _new_paths, _open_lab, _write

    if args.action == "split":
        if args.json.suffix.lower() != ".json":
            raise ValueError("Use a .json destination for the block manifest.")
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
            _open_lab(args.html, lab_html(), "Prompt Lab", "lab")
        return 0
    return _run_optimization(args)
