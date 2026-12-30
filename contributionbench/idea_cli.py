"""Local previews, private claim reports, decision tests and contrastive scoring."""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from itertools import cycle
from pathlib import Path

from .cases import parse_json
from .contrast import contrast_from_losses, contrast_htr
from .counterfactual import plan_decision, replay_decision, test_decision
from .hosted import estimate_plan
from .ideas import plan_ideas, trace_ideas
from .providers import ALL_MODELS, PROVIDERS, client_for
from .uptake import plan_uptake, trace_uptake


def add_commands(actions):
    lab = actions.add_parser(
        "idea-lab", help="Open the offline Idea Lab and its saved examples."
    )
    lab.add_argument(
        "--html", type=Path, help="Save a standalone copy instead of opening it."
    )
    local = actions.add_parser(
        "contrast", help="Compare fixed continuations with their foils."
    )
    local.add_argument(
        "input", type=Path, help="A contrast project with --model, or prepared losses."
    )
    local.add_argument(
        "--model", type=Path, help="Local GGUF checkpoint. Never downloaded."
    )
    local.add_argument("--template", choices=("chatml", "plain", "qwen3"))
    local.add_argument("--json", type=Path)
    evidence = actions.add_parser(
        "evidence", help="Break down local H_TR with two saved claim reviews."
    )
    evidence.add_argument("--reference-review", type=Path, required=True)
    evidence.add_argument("--prompt-review", type=Path, required=True)
    evidence.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Local GGUF checkpoint. No review requests.",
    )
    evidence.add_argument(
        "--template", choices=("chatml", "plain", "qwen3"), default="chatml"
    )
    evidence.add_argument(
        "--weights", type=Path, help="JSON array of priorities in claim order."
    )
    evidence.add_argument(
        "--json", type=Path, help="Write only numeric results, IDs and statuses."
    )
    claims = actions.add_parser(
        "ideas", help="Trace claims in an answer to prompt passages."
    )
    claims.add_argument(
        "--prompt", type=Path, required=True, help="Source prompt in a UTF-8 file."
    )
    claims.add_argument(
        "--answer", type=Path, required=True, help="Answer in a UTF-8 file."
    )
    uptake = actions.add_parser(
        "uptake",
        help="Measure how much of a requested idea checklist appears in a draft.",
    )
    uptake.add_argument(
        "--ideas",
        type=Path,
        required=True,
        help="JSON checklist of requested ideas and weights.",
    )
    uptake.add_argument("--draft", type=Path, required=True, help="Draft text file.")
    for cmd in (claims, uptake):
        cmd.add_argument("--batch-size", type=int, default=8)
        cmd.add_argument(
            "--reviewer-provider",
            choices=list(PROVIDERS),
            help="Second provider. Requires --reviewer-model. Both receive the raw texts.",
        )
        cmd.add_argument(
            "--reviewer-model",
            choices=ALL_MODELS,
            help="Second model. Defaults to using the first model and provider.",
        )
    decision = actions.add_parser(
        "counterfactual", help="Test a binary decision across five controlled changes."
    )
    decision.add_argument("case", type=Path)
    decision.add_argument("--repeats", type=int)
    decision.add_argument(
        "--seed",
        type=int,
        help="Randomize arm order reproducibly with a signed 64-bit integer.",
    )
    decision.add_argument(
        "--observations", type=Path, help="Regrade a previous JSON report offline."
    )
    decision.add_argument(
        "--check", action="store_true", help="Exit 1 if any decision check fails."
    )
    for cmd in (claims, uptake, decision):
        cmd.allow_abbrev = False
        cmd.add_argument("--provider", choices=list(PROVIDERS))
        cmd.add_argument("--model", choices=ALL_MODELS)
        cmd.add_argument("--max-tokens", type=int)
        cmd.add_argument("--effort")
        cmd.add_argument(
            "--budget", type=float, help="Maximum estimated USD for this run."
        )
        cmd.add_argument(
            "--execute",
            action="store_true",
            help="Send raw inputs to each selected provider. May incur charges.",
        )
        cmd.add_argument(
            "--json",
            type=Path,
            help="Save a private report. An ideas report includes both original texts. Use - for stdout.",
        )


def _text(path):
    return path.read_bytes().decode("utf-8-sig")


@contextmanager
def _report_file(path):
    """Reserve a private, writable destination before any paid request."""
    if path is None or path == Path("-"):
        yield None if path is None else sys.stdout
        return
    identity = None
    try:
        with open(
            path,
            "x",
            encoding="utf8",
            newline="\n",
            opener=lambda name, flags: os.open(name, flags, 0o600),
        ) as stream:
            identity = os.fstat(stream.fileno())
            yield stream
        if not os.path.samestat(path.lstat(), identity):
            raise ValueError("The report destination changed during the run.")
    except BaseException:
        # Never remove another file that replaced the original destination.
        try:
            if identity is not None and os.path.samestat(path.lstat(), identity):
                path.unlink()
        except FileNotFoundError:
            pass
        raise


def _summary(action, r):
    if action == "ideas":
        print("  ".join(f"{n} {k}" for k, n in r["counts"].items()))
        for claim in r["claims"]:
            refs = ", ".join(map(str, claim["sources"])) or "-"
            print(
                f"Claim {claim['id']}  {claim['status']}  sources {refs}  ({claim['reason']})"
            )
    elif action == "evidence":

        def pct(x):
            return "unavailable" if x is None else f"{x:+.2%}"

        print("Original H_TR", pct(r["weighted"]))
        for k, v in r["parts"].items():
            print(f"{k:19} {pct(v):>14}   {r['counts'][k]} claims")
    elif action == "uptake":
        print(
            f"Valid review pairs: {r['valid_pairs']}/{len(r['ideas'])}. "
            f"Missing or malformed pairs: {r['invalid_pairs']}."
        )
        if not r["valid_pairs"]:
            print("No complete review pairs. Weighted coverage unavailable.")
        else:
            lo, hi = r["sensitivity"]
            print(
                f"Weighted checklist kept {lo:.1%}. "
                f"If all uncertain ideas were kept: {hi:.1%}."
            )
        for item in r["ideas"]:
            refs = ", ".join(map(str, item["passages"])) or "-"
            print(
                f"{item['id']}  {item['status']}  passages {refs}  ({item['reason']})"
            )
    elif action == "counterfactual":
        print(
            f"{r['correct']}/{r['requests']} correct.  {'PASS' if r['passed'] else 'FAIL'}"
        )
        for arm, data in r["arms"].items():
            print(
                f"{arm:12}  expected {data['expected']}  {data['correct']}/{r['repeats']} correct"
            )
    else:
        value = r["weighted"]
        print("Original H_TR", "unavailable" if value is None else f"{value:+.2%}")
        print(f"Target share shift {r['contrast'] * 100:+.2f} pp")
        print(
            "Opposite signs across wordings:",
            ", ".join(r["disagreeing_units"]) or "none",
        )


def _local(args):
    data = parse_json(_text(args.input))
    if args.model is None:
        if args.template:
            raise ValueError("--template requires a GGUF model.")
        return contrast_from_losses(data)
    if not isinstance(data, dict) or set(data) != {"reference", "prompt", "units"}:
        raise ValueError("A GGUF project needs reference, prompt and units.")
    from .gguf import GGUFScorer

    with GGUFScorer(args.model, template=args.template or "chatml") as model:
        return contrast_htr(data["reference"], data["prompt"], data["units"], model)


def _hosted(args, planned, measure):
    if not args.model or args.budget is None:
        raise ValueError("Give a --model and --budget for a preview or live run.")
    cap = args.max_tokens
    if cap is None and args.action in ("ideas", "uptake"):
        # Two rows can require very different numbers of source IDs.
        cap = max(512, 64 * min(args.batch_size, 16))
    client = client_for(
        args.provider or "openai",
        args.model,
        budget=args.budget,
        max_tokens=cap,
        effort=args.effort,
    )
    second = getattr(args, "reviewer_model", None)
    requested_provider = getattr(args, "reviewer_provider", None)
    if requested_provider and not second:
        raise ValueError("--reviewer-provider requires --reviewer-model.")
    provider = requested_provider or client.provider
    reviewer = client
    if second and (provider, second) != (client.provider, client.model):
        reviewer = client_for(
            provider,
            second,
            budget=args.budget,
            max_tokens=cap,
            effort=args.effort if provider == client.provider else None,
        )
    clients = [client, reviewer] if reviewer is not client else [client]
    # Both reviewers share a single ceiling. Bind dispatch to these exact
    # provider/request pairs so neither ledger can spend the other's share.
    schedule = list(zip(cycle(clients), planned))
    estimate = estimate_plan(schedule)
    plan = {
        "mode": "preview",
        "provider": client.provider,
        "model": client.model,
        "max_tokens": client.max_tokens,
        "effort": client.effort,
        "requests": len(planned),
        "upper_usd": estimate,
        "budget": args.budget,
    }
    metadata = {"model": client.model}
    if second:
        metadata["reviewer_model"] = reviewer.model
        if requested_provider:
            metadata["reviewer_provider"] = reviewer.provider
        plan.update(metadata)
        plan["reviewer_effort"] = reviewer.effort
    if args.action == "counterfactual" and args.seed is not None:
        plan["seed"] = args.seed
    label = " + ".join(f"{c.provider} / {c.model}" for c in clients)
    print(
        f"{label}  {len(planned)} requests  estimated ceiling ${estimate:.9f}",
        file=sys.stderr,
    )
    providers = list(dict.fromkeys(c.provider for c in clients))
    if "anthropic" in providers:
        print("Claude requests use global inference routing.", file=sys.stderr)
    for c in clients:
        c.preflight(estimate, check_key=args.execute)
    content = {
        "ideas": "the raw prompt and answer",
        "uptake": "the raw draft and idea texts",
        "counterfactual": "the facts, question and choices",
    }[args.action]
    action = "Sending" if args.execute else "Preview only. Adding --execute sends"
    print(f"{action} {content} to {' and '.join(providers)}.", file=sys.stderr)
    if not args.execute:
        return plan

    pending = iter(schedule)

    def send(target, text):
        if next(pending, None) != (target, text):
            raise ValueError("Request does not match the priced plan.")
        return target(text)["answer"]

    try:
        result = measure(
            lambda text: send(client, text), lambda text: send(reviewer, text)
        )
        if next(pending, None) is not None:
            raise ValueError("Incomplete request plan.")
    finally:
        by_model = [c.stats() for c in clients]
        stats = {
            k: sum(r[k] for r in by_model)
            for k in ("requests", "failed", "estimated_usd", "reserved_usd")
        }
        print(
            f"{stats['requests']} requests. Provider failures: {stats['failed']}. "
            f"Estimated ${stats['estimated_usd']:.9f}, "
            f"unresolved reserve ${stats['reserved_usd']:.9f}.",
            file=sys.stderr,
        )
    return {
        **result,
        **metadata,
        "usage": {**stats, "budget_usd": args.budget, "by_model": by_model},
    }


def run(args):
    from .cli import _dump, _new_paths, _open_lab

    if args.action == "idea-lab":
        from .idea_lab import ideas_html

        _open_lab(args.html, ideas_html(), "Idea Lab", "ideas")
        return 0
    if args.json and args.json != Path("-"):
        _new_paths([args.json])
    with _report_file(args.json) as output:
        result = _measure(args)
        if output is not None:
            output.write(_dump(result, stdout=output is sys.stdout))
    if result.get("mode") == "preview":
        return 0
    if args.json != Path("-"):
        _summary(args.action, result)
    if args.action in ("ideas", "uptake"):
        rows = result["claims" if args.action == "ideas" else "ideas"]
        valid = sum(row["reason"] != "invalid_review" for row in rows)
        if valid < len(rows):
            print(
                f"Review format warning. {valid}/{len(rows)} complete review pairs. "
                "Check missing or malformed votes.",
                file=sys.stderr,
            )
            if not valid:
                return 1
    return int(args.action == "counterfactual" and args.check and not result["passed"])


def _measure(args):
    if args.action == "contrast":
        result = _local(args)
    elif args.action == "evidence":
        from .evidence import rescore_htr
        from .gguf import GGUFScorer

        base = parse_json(_text(args.reference_review))
        full = parse_json(_text(args.prompt_review))
        weights = parse_json(_text(args.weights)) if args.weights else None
        with GGUFScorer(args.model, template=args.template) as model:
            result = rescore_htr(base, full, model, weights=weights)
        for name in ("reference_review", "prompt_review"):
            result.pop(name)
    elif args.action == "uptake":
        ideas, draft = parse_json(_text(args.ideas)), _text(args.draft)
        options = {"batch_size": args.batch_size}
        result = _hosted(
            args,
            plan_uptake(ideas, draft, **options),
            lambda f, g: trace_uptake(ideas, draft, f, reviewer=g, **options),
        )
    elif args.action == "ideas":
        prompt, answer = _text(args.prompt), _text(args.answer)
        options = {"batch_size": args.batch_size}
        result = _hosted(
            args,
            plan_ideas(prompt, answer, **options),
            lambda f, g: trace_ideas(prompt, answer, f, reviewer=g, **options),
        )
    else:
        case = parse_json(_text(args.case))
        if args.observations:
            if args.execute or any(
                x is not None
                for x in (
                    args.provider,
                    args.repeats,
                    args.seed,
                    args.model,
                    args.budget,
                    args.max_tokens,
                    args.effort,
                )
            ):
                raise ValueError(
                    "Replay uses only the saved settings. Remove model, repeat and seed flags."
                )
            result = replay_decision(case, parse_json(_text(args.observations)))
        else:
            if args.check and not args.execute:
                raise ValueError("--check needs a live run or saved observations.")
            options = {
                "repeats": 1 if args.repeats is None else args.repeats,
                "seed": args.seed,
            }
            result = _hosted(
                args,
                plan_decision(case, **options),
                lambda f, _: test_decision(case, f, **options),
            )
    return result
