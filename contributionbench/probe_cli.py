"""Offline replay or four opt-in first-token measurements on OpenAI."""

import sys
from pathlib import Path

from .cases import parse_json
from .decision_htr import plan_probe, probe_decision, replay_probe, token_evidence
from .hosted import OpenAI, _post, estimate_plan
from .idea_cli import _report_file, _text


class _TokenClient(OpenAI):
    def _request(self, prompt, key):
        return _post(
            {
                "model": self.model,
                "input": prompt,
                "reasoning": {"effort": "none"},
                "max_output_tokens": self.max_tokens,
                "store": False,
                "service_tier": "default",
                "include": ["message.output_text.logprobs"],
                "top_logprobs": 20,
            },
            key,
        )

    def _settle(self, response, reservation):
        result = super()._settle(response, reservation)
        blocks = [
            b
            for item in response["output"]
            if item["type"] == "message"
            for b in item["content"]
        ]
        steps = blocks[0].get("logprobs") if len(blocks) == 1 else None
        first = steps[0] if isinstance(steps, list) and steps else None
        return token_evidence(result["answer"], first)


def add_command(actions):
    parser = actions.add_parser(
        "decision-htr",
        allow_abbrev=False,
        help="Estimate a fixed choice's likelihood shift under two label mappings.",
    )
    parser.add_argument("case", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--observations", type=Path, help="Replay saved numerical evidence offline."
    )
    source.add_argument("--model", choices=["gpt-6-luna", "gpt-6.1-terra"])
    parser.add_argument(
        "--budget", type=float, help="Maximum estimated USD. Required with a model."
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Send records and both choices to OpenAI. May incur charges.",
    )
    parser.add_argument(
        "--residual-bound",
        action="store_true",
        help="Also bound an absent label by the probability left by the other code.",
    )
    parser.add_argument(
        "--json", type=Path, help="Save to a new file or use - for stdout."
    )


def _measure(args):
    case = parse_json(_text(args.case))
    if args.observations:
        if args.execute or args.budget is not None:
            raise ValueError("Remove --execute and --budget for offline replay.")
        return replay_probe(
            case, parse_json(_text(args.observations)), residual=args.residual_bound
        )
    if args.budget is None:
        raise ValueError("Supply --budget with a model.")
    prompts = plan_probe(case)
    scorer = _TokenClient(args.model, budget=args.budget, max_tokens=128)
    upper = estimate_plan((scorer, p) for p in prompts)
    scorer.preflight(upper, check_key=args.execute)
    print(
        f"OpenAI / {args.model}, 4 calls, estimated ceiling ${upper:.9f}.",
        file=sys.stderr,
    )
    if not args.execute:
        print(
            "Preview only. Adding --execute sends instructions, both records and choices to OpenAI.",
            file=sys.stderr,
        )
        return {
            "mode": "preview",
            "provider": "openai",
            "model": args.model,
            "effort": scorer.effort,
            "max_tokens": scorer.max_tokens,
            "budget": args.budget,
            "requests": 4,
            "upper_usd": upper,
            **({"residual_bound": True} if args.residual_bound else {}),
        }
    print("Sending instructions, both records and choices to OpenAI.", file=sys.stderr)
    try:
        result = probe_decision(case, scorer, residual=args.residual_bound)
    finally:
        usage = scorer.stats()
        print(
            f"{usage['requests']} requests. Estimated ${usage['estimated_usd']:.9f}, "
            f"unresolved reserve ${usage['reserved_usd']:.9f}.",
            file=sys.stderr,
        )
    return {**result, "usage": usage}


def run(args):
    from .cli import _dump

    with _report_file(args.json) as stream:
        result = _measure(args)
        if stream:
            stream.write(_dump(result, stdout=stream is sys.stdout))
    if result.get("residual_bound"):
        message = "Residual bound enabled."
        if "residual_recoveries" in result:
            message += (
                f" Recovered {len(result['residual_recoveries'])} of 4 observations."
            )
        print(message, file=sys.stderr)
    if result.get("mode") == "preview":
        return 0
    if result["htr"] is None:
        print(
            "Insufficient token evidence for both label assignments. No score.",
            file=sys.stderr,
        )
        return 1
    if args.json != Path("-"):
        print(f"Decision H_TR {result['htr']:+.2%}")
        print(
            f"Target probability {result['reference_probability']:.2%} to "
            f"{result['prompt_probability']:.2%} ({result['shift'] * 100:+.2f} pp)"
        )
        if result["opposite_directions"]:
            print("Label assignments disagree on the direction.")
    return 0
