"""Debug prompt changes on test cases, measure influence and replay model runs."""

from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import ExitStack
from decimal import Decimal, InvalidOperation
from importlib.resources import files
from pathlib import Path

from . import __version__
from .calculator import add_commands, run_command
from .cases import Case, Observations, parse_json
from .core import analyze, plan
from .report import render_html
from .select import select_prompt


def parse_threshold(text, option="--min-score"):
    """Reject decimal thresholds that would change during float conversion."""
    if text is None:
        return None
    try:
        requested = Decimal(text)
    except InvalidOperation:
        raise ValueError(f"{option} must be a decimal from 0 to 1.") from None
    if not requested.is_finite() or not 0 <= requested <= 1:
        raise ValueError(f"{option} must be a decimal from 0 to 1.")
    value = float(requested)
    if Decimal(str(value)) != requested:
        raise ValueError(
            f"{option} would lose precision. Use fewer significant digits."
        )
    return value


def _fixture(name):
    return (
        files("contributionbench")
        .joinpath("fixtures", name)
        .read_text(encoding="utf-8")
    )


def _dump(obj, *, stdout=False):
    # A redirected terminal can silently replace unencodable characters.
    # JSON escapes survive both strict and lossy legacy encodings.
    return json.dumps(obj, ensure_ascii=stdout, indent=2, allow_nan=False) + "\n"


def _strategy(parser, default):
    parser.add_argument(
        "--method",
        choices=["loo", "exact", "sample"],
        default=default,
        help="Remove one field at a time, exact Shapley, or sampled Shapley.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=128,
        help="Random orders to sample. Complete coverage uses exact Shapley.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-evals", type=int, default=512, help="Stop before scoring if over budget."
    )


def _outputs(parser):
    for flag, help_text in [
        ("html", "Interactive offline report."),
        ("json", "Machine-readable report. Use - for stdout."),
        ("trace", "Reusable numeric scores. Excludes raw prompt and answer text."),
    ]:
        parser.add_argument("--" + flag, type=Path, help=help_text, metavar="FILE")


def _parser():
    p = argparse.ArgumentParser(prog="contributionbench", description=__doc__)
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    actions = p.add_subparsers(dest="action", required=True)
    add_commands(actions)
    from .idea_cli import add_commands as add_ideas
    from .optimize_cli import add_commands as add_optimizer
    from .probe_cli import add_command as add_probe
    from .promptfoo import add_commands as add_promptfoo

    add_probe(actions)
    add_ideas(actions)
    add_optimizer(actions)
    add_promptfoo(actions)
    demo = actions.add_parser(
        "demo", help="Explore a saved model trace, entirely offline."
    )
    demo.add_argument("--example", choices=["q25", "q3", "smol"], default="q25")
    _strategy(demo, "exact")
    _outputs(demo)
    init = actions.add_parser("init", help="Write an editable example case.")
    init.add_argument("path", type=Path, nargs="?", default=Path("case.json"))
    schedule = actions.add_parser(
        "plan", help="Count model evaluations and optionally export the prompts."
    )
    schedule.add_argument("case", type=Path)
    schedule.add_argument(
        "--prompts", type=Path, help="Write raw prompts to a new JSONL file."
    )
    _strategy(schedule, "loo")
    run = actions.add_parser("run", help="Analyze your own case.")
    run.add_argument("case", type=Path)
    choice = run.add_mutually_exclusive_group(required=True)
    choice.add_argument(
        "--observations",
        type=Path,
        metavar="FILE",
        help="JSON / JSONL answers, scores or losses.",
    )
    choice.add_argument(
        "--model", type=Path, metavar="FILE.gguf", help="Local model. No downloads."
    )
    run.add_argument(
        "--template", choices=["chatml", "qwen3", "plain"], help="Default chatml."
    )
    run.add_argument(
        "--generate",
        action="store_true",
        help="Measure real decisions by matching one generated line per unit.",
    )
    run.add_argument("--max-tokens", type=int, help="Generation cap (default 128).")
    run.add_argument("--context", type=int, help="Context length (default 2048).")
    run.add_argument("--threads", type=int, help="CPU threads (default 2).")
    _strategy(run, "loo")
    _outputs(run)
    select = actions.add_parser(
        "select", help="Find the cheapest tested prompt meeting an outcome threshold."
    )
    select.add_argument("case", type=Path)
    select.add_argument("--observations", type=Path, required=True, metavar="FILE")
    select.add_argument(
        "--min-score",
        help="Minimum acceptable task score. Defaults to best observed.",
    )
    select.add_argument("--cost", choices=["chars", "fields"], default="chars")
    select.add_argument(
        "--write-prompt",
        type=Path,
        metavar="FILE",
        help="Explicitly export the selected raw prompt.",
    )
    select.add_argument(
        "--json", action="store_true", help="Print the selection as JSON."
    )
    return p


def _new_paths(destinations):
    paths = [p for p in destinations if p is not None]
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("Choose distinct output files.")
    for path in paths:
        if path.exists() or path.is_symlink():
            raise ValueError(f"Refusing to overwrite {path}. Choose a new output path.")
        if not path.parent.is_dir():
            raise ValueError(f"Output directory does not exist for {path}.")


def _private_file(path):
    # Reports, prompts and imported cases may contain private material.
    return open(
        path, "x", encoding="utf-8", newline="\n",
        opener=lambda name, flags: os.open(name, flags, 0o600),
    )


def _write(path, text):
    with _private_file(path) as stream:
        stream.write(text)
    print(f"Wrote {path}", file=sys.stderr)


def _open_lab(page, html, name, prefix):
    """Export explicitly or launch a fresh page without touching older files."""
    if page:
        _new_paths([page])
        _write(page, html)
        return
    import webbrowser
    from tempfile import NamedTemporaryFile

    # The browser may not read the file until after the CLI has exited.
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", delete=False,
        prefix=f"contributionbench-{prefix}-", suffix=".html",
    ) as stream:
        stream.write(html)
        path = Path(stream.name)
    print(f"Open {name} at {path}", file=sys.stderr)
    webbrowser.open(path.resolve().as_uri())


def _records(path):
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() in (".jsonl", ".ndjson"):
        return [parse_json(line) for line in text.split("\n") if line.strip()]
    return parse_json(text)


def _summary(result):
    def fmt(x, *, error=False):
        if x is None:
            return "n/a"
        if error:
            return f"{x:.2e}" if 0 < x < 0.00005 else f"{x:.4f}"
        return f"{x:+.4f}"

    title, control = (
        ("H_TR", "Pooled") if result["mode"] == "loss" else ("Weighted", "Uniform")
    )
    rows = result["attributions"]
    coverage = result["coverage"]
    display = "<99%" if 0.9895 <= coverage < 0.99 else f"{coverage:.1%}"
    width = max([12] + [len(x["field"]) for x in rows])
    print(
        f"{result['mode']} / {result['method']}  |  {result['evaluations']} evaluations"
        f"  |  {display} weight coverage"
    )
    if result.get("requested_method") == "sample":
        print(
            "All combinations measured. Using exact Shapley without extra evaluations."
        )
    sampled = result["method"] == "sample"
    suffix = f" {'Weighted SE':>12} {'Control SE':>12}" if sampled else ""
    print(f"{'Field':<{width}} {title:>12} {control:>12}" + suffix)
    for row in sorted(rows, key=lambda r: -abs(r["weighted"] or 0)):
        if sampled:
            se = row["permutation_se"]
            suffix = f" {fmt(se['weighted'], error=True):>12} {fmt(se['pooled'], error=True):>12}"
        print(
            f"{row['field']:<{width}} {fmt(row['weighted']):>12} {fmt(row['pooled']):>12}"
            + suffix
        )
    if sampled:
        print(
            "SE measures order sampling only, holding observed model responses fixed."
        )
    print(
        f"{'Full gain':<{width}} {fmt(result['weighted']):>12} {fmt(result['pooled']):>12}"
    )
    if result["method"] == "loo":
        print("Removal effects can overlap. Their sum need not equal the full gain.")
    if result["weighted"] is None:
        print("Weighted score unavailable. Check baseline support and numeric range.")


def _run(args):
    if args.action in ("calculator", "score"):
        return run_command(args)
    if args.action == "init":
        _new_paths([args.path])
        _write(args.path, _fixture("case.json"))
        return
    demo = args.action == "demo"
    source = (
        _fixture("case.json") if demo else args.case.read_text(encoding="utf-8-sig")
    )
    case = Case.from_json(source)
    if args.action == "select":
        _new_paths([args.write_prompt])
        choice = select_prompt(
            case,
            _records(args.observations),
            min_score=parse_threshold(args.min_score),
            cost=args.cost,
        )
        if args.write_prompt:
            _write(args.write_prompt, case.prompt(choice["mask"]))
        if args.json:
            sys.stdout.write(_dump(choice, stdout=True))
        else:
            print(
                f"Keep: {', '.join(choice['keep']) or '(none)'}   Drop: {', '.join(choice['drop']) or '(none)'}"
            )
            print(
                f"Mask {choice['mask']}  |  Score {choice['score']:.4f} (full {choice['full_score']:.4f})"
            )
            print(
                f"Optional {choice['cost']}: {choice['selected_cost']} (full {choice['full_cost']})"
            )
            scope = "all masks" if choice["complete"] else "partial search"
            print(
                f"Compared {choice['tested']} measured prompts ({scope}). Validate on fresh inputs."
            )
        return
    options = {
        "method": args.method,
        "samples": args.samples,
        "seed": args.seed,
        "max_evals": args.max_evals,
    }
    masks = plan(len(case.fields), unit_count=len(case.units), **options)
    if args.action == "plan":
        print("Field order:", ", ".join(case.fields))
        print(
            f"{len(masks)} unique evaluations ({args.method}), limit {args.max_evals}."
        )
        if args.prompts:
            _new_paths([args.prompts])
            fingerprint = case.fingerprint
            with _private_file(args.prompts) as stream:
                for mask in masks:
                    obj = {
                        "mask": mask,
                        "case_sha256": fingerprint,
                        "prompt": case.prompt(mask),
                    }
                    stream.write(json.dumps(obj, ensure_ascii=False) + "\n")
            print(
                f"Wrote {args.prompts} with raw prompts. Keep this file private.",
                file=sys.stderr,
            )
        return

    stdout_json = args.json == Path("-")
    _new_paths([args.trace, args.html, None if stdout_json else args.json])
    generate = not demo and args.generate
    if not demo:
        if args.max_tokens is not None and not generate:
            raise ValueError("--max-tokens requires --generate.")
        if generate and not args.model:
            raise ValueError("--generate requires --model.")
        if args.observations and (
            args.template or args.context is not None or args.threads is not None
        ):
            raise ValueError("Model options require --model.")
    trace = []
    truncation = {}
    capped = []
    with ExitStack() as stack:
        if demo or args.observations:
            data = (
                parse_json(_fixture(args.example + ".json"))
                if demo
                else _records(args.observations)
            )
            observations = Observations(case, data)
            mode = observations.mode
            truncation = observations.truncated
            compute = observations
        else:
            kwargs = {
                "template": args.template or "chatml",
                "context": 2048 if args.context is None else args.context,
                "threads": 2 if args.threads is None else args.threads,
            }
            if generate:
                from .generate import GGUFGenerator

                mode = "utility"
                expected = [text.strip() for text in case.targets]
                if any(len(text.splitlines()) != 1 for text in expected):
                    raise ValueError(
                        "--generate requires a single nonblank line per target unit."
                    )
                model = stack.enter_context(
                    GGUFGenerator(
                        args.model,
                        **kwargs,
                        max_tokens=128 if args.max_tokens is None else args.max_tokens,
                    )
                )
                mismatches = 0

                def compute(mask):
                    nonlocal mismatches
                    lines = model(case.prompt(mask)).splitlines()
                    truncation[mask] = model.truncated
                    mismatches += int(len(lines) != len(expected))
                    # A capped prefix can match the key before the model finishes.
                    if model.truncated:
                        return [0] * len(expected)
                    return [
                        int(i < len(lines) and lines[i].strip() == target)
                        for i, target in enumerate(expected)
                    ]
            else:
                from .gguf import GGUFScorer

                mode = "loss"
                model = stack.enter_context(GGUFScorer(args.model, **kwargs))

                def compute(mask):
                    return model(case.prompt(mask), case.targets)

        def measure(mask):
            values = compute(mask)
            if truncation.get(mask):
                capped.append(mask)
            if args.trace:
                kind = "losses" if mode == "loss" else "scores"
                row = {"mask": mask, kind: dict(zip(case.units, values, strict=True))}
                if mask in truncation:
                    row["truncated"] = truncation[mask]
                trace.append(row)
            return values

        result = analyze(list(case.fields), case.weights, measure, mode=mode, **options)
        if truncation:
            result["truncated_masks"] = capped
            details = f"Line-count mismatches: {mismatches}. " if generate else ""
            print(
                f"{details}Truncated: {len(capped)}. "
                "Truncated responses score zero on every unit.",
                file=sys.stderr,
            )
        elif not demo and args.model and model.crossing_tokens:
            print(
                f"{len(model.crossing_tokens)} tokens cross unit boundaries. "
                "Each was assigned to its last byte's unit.",
                file=sys.stderr,
            )

    if args.trace:
        fingerprint = case.fingerprint
        if args.trace.suffix.lower() in (".jsonl", ".ndjson"):
            body = "".join(
                json.dumps({"case_sha256": fingerprint, **row}, allow_nan=False) + "\n"
                for row in trace
            )
        else:
            body = _dump({"case_sha256": fingerprint, "rows": trace})
        _write(args.trace, body)
    if args.html:
        _write(args.html, render_html(result))
    if stdout_json:
        sys.stdout.write(_dump(result, stdout=True))
    else:
        if args.json:
            _write(args.json, _dump(result))
        if demo:
            print(f"Saved local model trace ({args.example}). No live model call.")
        _summary(result)


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.action == "decision-htr":
            from .probe_cli import run

            return run(args)
        if args.action in (
            "idea-lab",
            "ideas",
            "uptake",
            "contrast",
            "counterfactual",
            "evidence",
        ):
            from .idea_cli import run

            return run(args)
        if args.action == "import-promptfoo":
            from .promptfoo import run

            return run(args)
        if args.action in ("split", "optimize", "lab"):
            from .optimize_cli import run

            return run(args)
        _run(args)
    except (ValueError, OSError, ImportError, RuntimeError, RecursionError) as err:
        print(f"contributionbench: {err}", file=sys.stderr)
        return 2
    return 0
