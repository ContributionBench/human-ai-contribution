"""Preview or send one fixed fictional question to a supported text provider."""

import argparse
import json
import sys

from contributionbench.hosted import estimate_plan
from contributionbench.providers import ALL_MODELS, PROVIDERS, client_for

PROMPT = (
    "In a fictional station, the green ticket says Gate 7. "
    "Which gate is on the green ticket?\n"
    "A: Gate 4\nB: Gate 7\nReply with exactly one uppercase letter, A or B."
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--provider", required=True, choices=list(PROVIDERS))
    parser.add_argument("--model", required=True, choices=ALL_MODELS)
    parser.add_argument(
        "--budget", required=True, type=float, help="Estimated USD limit."
    )
    parser.add_argument(
        "--max-tokens", type=int, help="Override the model's output cap."
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Send one request using the selected provider's key. May incur charges.",
    )
    args = parser.parse_args(argv)
    try:
        client = client_for(
            args.provider, args.model, budget=args.budget, max_tokens=args.max_tokens
        )
        upper = estimate_plan([(client, PROMPT)])
        client.preflight(upper, check_key=args.execute)
    except ValueError as exc:
        # Local validation errors identify the setting or missing variable only.
        print(f"provider_smoke: {exc}", file=sys.stderr)
        return 2

    summary = {
        "mode": "execute" if args.execute else "preview",
        "provider": client.provider,
        "model": client.model,
        "max_tokens": client.max_tokens,
        "effort": client.effort,
        "requests": 1,
        "upper_usd": upper,
        "budget_usd": args.budget,
    }
    print(
        f"{client.provider} / {client.model}  estimated ceiling ${upper:.9f}",
        file=sys.stderr,
    )
    if client.provider == "anthropic":
        print("Claude requests use global inference routing.", file=sys.stderr)
    if not args.execute:
        print(
            "Preview only. Adding --execute sends this fictional question to the provider.",
            file=sys.stderr,
        )
        print(PROMPT, file=sys.stderr)
        print(json.dumps(summary))
        return 0

    try:
        passed = client(PROMPT)["answer"].strip() == "B"
    except Exception:  # noqa: BLE001 - transport errors can contain credentials
        passed = None
        print(
            "Provider check failed. No retry. Check provider usage before rerunning.",
            file=sys.stderr,
        )
    usage = client.stats()
    summary.update(passed=passed)
    for field in (
        "requests",
        "estimated_usd",
        "reserved_usd",
        "input_tokens",
        "output_tokens",
    ):
        summary[field] = usage[field]
    print(json.dumps(summary))
    return 2 if passed is None else int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
