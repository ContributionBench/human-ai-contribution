"""Test a prompt with a local GGUF model and save only the numeric trace.

From a source checkout with the gguf extra installed, choose new output paths.

python -m contributionbench import-promptfoo --dev examples/promptfoo/dev.csv \
    --verify examples/promptfoo/verify.json --out cases.jsonl
python -m examples.local_predictor --model /path/to/model.gguf \
    --template chatml --tests cases.jsonl --trace local-scores.json
python -m contributionbench optimize examples/promptfoo/prompt.md \
    --tests cases.jsonl --observations local-scores.json

Use --template qwen3 with Qwen3. This small example requires every check
to pass by default. Set --min-score before collecting any observations.
Keep the checkpoint name, template and runtime settings alongside the trace.
The trace identifies a custom callback.
"""

import argparse
from pathlib import Path

from contributionbench import PromptBlocks, decompose, optimize_prompt
from contributionbench.cases import parse_json
from contributionbench.generate import GGUFGenerator

EXAMPLE = Path(__file__).resolve().parent / "promptfoo" / "prompt.md"


def run(model, template, tests, trace, prompt=EXAMPLE, min_score=1.0):
    """Run one greedy generation per planned prompt, sequentially on one CPU model."""
    if prompt.suffix.lower() == ".json":
        blocks = PromptBlocks.from_json(prompt.read_text(encoding="utf-8-sig"))
    else:
        # Preserve the template's exact line endings for replay.
        blocks = decompose(prompt.read_bytes().decode("utf-8"))
    text = tests.read_text(encoding="utf-8-sig")
    if tests.suffix.lower() in (".jsonl", ".ndjson"):
        cases = [parse_json(line) for line in text.split("\n") if line.strip()]
    else:
        cases = parse_json(text)

    capped = 0
    with GGUFGenerator(
        model, template=template, context=256, threads=2, max_tokens=24
    ) as generate:

        def predict(rendered):
            nonlocal capped
            answer = generate(rendered)
            if generate.truncated:
                # A partial answer can accidentally match the key. Fail every
                # check for that response and keep it in the denominator.
                capped += 1
                return ""
            return answer

        result = optimize_prompt(
            blocks, cases, predict, min_score=min_score, trace_path=trace
        )
    return result, capped


def main():
    parser = argparse.ArgumentParser(description="Replayable local prompt search.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--template", choices=("chatml", "qwen3"), default="chatml")
    parser.add_argument("--tests", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--prompt", type=Path, default=EXAMPLE)
    parser.add_argument(
        "--min-score",
        type=float,
        default=1.0,
        help="Minimum pass rate on each split (default 1.0).",
    )
    args = parser.parse_args()
    try:
        result, capped = run(**vars(args))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(f"{result['status']} | mask {result['mask']} | {result['evaluations']} calls")
    for split in ("dev", "verify"):
        row = result[split]
        print(
            f"{split} | original {row['full_passed']}/{row['total']} | "
            f"selected {row['passed']}/{row['total']}"
        )
    print(f"Responses at token cap graded as failures: {capped}")


if __name__ == "__main__":
    main()
