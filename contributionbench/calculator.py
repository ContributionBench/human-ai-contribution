"""Two-text calculator with an offline preview or a live local evaluator."""

from __future__ import annotations

import json
from importlib.resources import files


def calculator_html(*, live=False, template="chatml"):
    """Return a self-contained calculator. Live mode additionally needs /score."""
    if template not in ("chatml", "qwen3", "plain"):
        raise ValueError("Unknown prompt template.")
    root = files("contributionbench")
    page = root.joinpath("calculator.html").read_text(encoding="utf-8")
    examples = json.loads(
        root.joinpath("fixtures", "pairs.json").read_text(encoding="utf-8")
    )
    payload = json.dumps(examples, ensure_ascii=True, allow_nan=False).replace(
        "<", r"\u003c"
    )
    return (
        page.replace("__LIVE__", "true" if live else "false")
        .replace("__TEMPLATE__", template)
        .replace("__CONNECT__", "'self'" if live else "'none'")
        .replace(
            "__ESTIMATOR__", root.joinpath("estimate.js").read_text(encoding="utf-8")
        )
        .replace("__PAIRS__", payload)
    )


def add_commands(actions):
    from pathlib import Path

    app = actions.add_parser(
        "calculator", help="Paste a prompt and output in a local browser."
    )
    app.add_argument("--html", type=Path, help="Save a standalone HTML calculator.")
    app.add_argument("--no-open", action="store_true", help="Do not open a browser.")
    point = actions.add_parser(
        "score", help="Score a prompt and fixed output with a local model."
    )
    point.add_argument("--prompt-file", required=True, type=Path)
    point.add_argument("--output-file", required=True, type=Path)
    point.add_argument(
        "--baseline-file", type=Path, help="Alternative prompt for comparison."
    )
    point.add_argument(
        "--json", action="store_true", help="Print numeric results without input text."
    )
    for p in (app, point):
        p.add_argument(
            "--model", type=Path, required=p is point, help="Local GGUF checkpoint."
        )
        p.add_argument("--template", choices=["chatml", "qwen3", "plain"])
        p.add_argument("--context", type=int)
        p.add_argument("--threads", type=int)


def run_command(args):
    from .gguf import GGUFScorer

    app = args.action == "calculator"
    if app and not args.model:
        if any(x is not None for x in (args.context, args.template, args.threads)):
            raise ValueError("Model options require --model.")
        import webbrowser
        from pathlib import Path

        path = args.html or Path("influence.html")
        html = calculator_html()
        if args.html is None:
            # Reuse only a byte-identical local copy. Never launch an unrelated
            # page just because it already has the default filename.
            counter = 1
            raw = html.encode("utf-8")
            while path.exists() or path.is_symlink():
                if (
                    not path.is_symlink()
                    and path.is_file()
                    and path.stat().st_size == len(raw)
                    and path.read_bytes() == raw
                ):
                    break
                counter += 1
                path = Path(f"influence-{counter}.html")
            else:
                with path.open("xb") as f:
                    f.write(raw)
        else:
            with path.open("x", encoding="utf-8", newline="\n") as f:
                f.write(html)
        print(f"Saved {path}. Open it locally in a browser.")
        if not args.no_open and not args.html:
            webbrowser.open(path.resolve().as_uri())
        return
    if app and args.html:
        raise ValueError(
            "Use --model for live scoring or --html for a standalone page."
        )
    if not app:

        def read(path):
            with path.open(encoding="utf-8-sig", newline="") as f:
                s = f.read(20001)
            if len(s) > 20000:
                raise ValueError("Text exceeds the 20,000 character limit.")
            return s

        prompt = read(args.prompt_file)
        output = read(args.output_file)
        baseline = read(args.baseline_file) if args.baseline_file else ""
    with GGUFScorer(
        args.model,
        template=args.template or "chatml",
        context=2048 if args.context is None else args.context,
        threads=2 if args.threads is None else args.threads,
    ) as scorer:
        if app:
            from .server import serve

            serve(
                calculator_html(live=True, template=scorer.template),
                scorer,
                open_browser=not args.no_open,
            )
            return
        from .pair import influence

        result = influence(prompt, output, scorer, baseline=baseline)
        if args.json:
            for row in result["passages"]:
                row.pop("text")
            print(json.dumps(result, indent=2, allow_nan=False))
            return
        print(f"Prompt influence  {result['score']:+.2%}")
        print(f"Baseline  {result['baseline_nats']:.4f} nats")
        print(f"Prompt    {result['prompt_nats']:.4f} nats")
        print("Signed reduction in output surprisal. This does not measure authorship.")
