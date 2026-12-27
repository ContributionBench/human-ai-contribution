"""Preview or collect a contiguous slice of the published fictional update test."""

import argparse
import json
import os
import sys
from pathlib import Path

from contributionbench.hosted import OpenAI, _answer, estimate_plan
from contributionbench.ideas import _CODES, _decode
from contributionbench.probe_cli import _TokenClient

from . import transfer
from .design import HOLDOUT, PROBES, digest, schedule

FINGERPRINT = "dc7909f9668a7523ee64b0d11ea090a95ba165b57765216d2e284b08b201040f"
TRANSFER_FINGERPRINT = (
    "eca78f6c80f2972c3727e326a9bdcdc1a0544d89d44f16404ce544489ffbcffc"
)
SETTINGS = {
    "gpt-6-luna": (128, "none"),
    "gpt-6.1-terra": (128, "none"),
    "gpt-6.2-sol": (384, "low"),
    "gpt-6.3-astra": (512, "low"),
}


class _Probe(_TokenClient):
    def _settle(self, response, reservation):
        # Retain the hard choice as well as the first-token summary.
        evidence = super()._settle(response, reservation)
        return {"answer": _answer(response), "evidence": evidence}


def _code(task, prompt, text):
    text = text.strip()
    if task in (*PROBES, *HOLDOUT):
        return text if text in tuple(task) else "INVALID"
    size = len(json.loads(prompt.rsplit("\n", 1)[1])["sources"])
    guide = ("review0", "review1").index(task)
    if _decode(text, _CODES[guide], {1}, size).get(1):
        return " ".join(text.split())
    return "INVALID"


def _plan(args):
    if args.transfer:
        jobs, fingerprint = transfer.schedule(), TRANSFER_FINGERPRINT
    else:
        jobs, fingerprint = schedule(), FINGERPRINT
    if digest(json.dumps(jobs, separators=(",", ":"))) != fingerprint:
        raise ValueError("The generated schedule differs from the published plan.")
    stop = len(jobs) if args.stop is None else args.stop
    if not 0 <= args.start < stop <= len(jobs):
        raise ValueError(f"Use 0 <= start < stop <= {len(jobs)}.")
    plan = []
    for model, _, _, task, prompt in jobs[args.start : stop]:
        cap, effort = SETTINGS[model]
        adapter = _Probe if task in PROBES else OpenAI
        # A fresh ledger per row gives the individual token and cost fields.
        client = adapter(model, budget=args.budget, max_tokens=cap, effort=effort)
        plan.append((client, task, prompt))
    upper = estimate_plan((client, prompt) for client, _, prompt in plan)
    if args.transfer:
        print(f"Transfer schedule {fingerprint}", file=sys.stderr)
    print(
        f"OpenAI / {len(plan)} requests, estimated ceiling ${upper:.9f}",
        file=sys.stderr,
    )
    # Every row uses the same provider key and the same combined budget.
    plan[0][0].preflight(upper, check_key=args.execute)
    return plan, upper, fingerprint


def _collect(path, start, plan):
    with open(
        path,
        "x",
        encoding="utf8",
        newline="\n",
        opener=lambda name, flags: os.open(name, flags, 0o600),
    ) as stream:
        stream.write("[\n")
        stream.flush()
        try:
            for index, (client, task, prompt) in enumerate(plan, start):
                try:
                    result = client(prompt)
                except Exception:  # noqa: BLE001 - never echo provider or transport details
                    usage = client.stats()
                    print(
                        f"Stopped at index {index} without retry. "
                        f"Last request estimate ${usage['estimated_usd']:.9f}, "
                        f"unresolved reserve ${usage['reserved_usd']:.9f}.",
                        file=sys.stderr,
                    )
                    return 2
                code = _code(task, prompt, result["answer"])
                usage = client.stats()
                record = [
                    index,
                    digest(prompt),
                    code,
                    result.get("evidence"),
                    usage["input_tokens"],
                    usage["output_tokens"],
                    usage["estimated_usd"],
                ]
                prefix = "" if index == start else ",\n"
                stream.write(
                    prefix + json.dumps(record, separators=(",", ":"), allow_nan=False)
                )
                stream.flush()
        finally:
            stream.write("\n]\n")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--budget", required=True, type=float, help="Estimated USD limit."
    )
    parser.add_argument(
        "--transfer",
        action="store_true",
        help="Use the 2,160-request follow-up schedule. The default is the original 7,680.",
    )
    parser.add_argument("--start", type=int, default=0, help="First index, inclusive.")
    parser.add_argument(
        "--stop", type=int, help="End index, exclusive. Defaults to the full schedule."
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Send fictional records to OpenAI. May incur charges.",
    )
    parser.add_argument(
        "--out", type=Path, help="New JSON file. Required only for execution."
    )
    args = parser.parse_args(argv)
    if args.execute != bool(args.out) or args.out == Path("-"):
        parser.error(
            "Use --execute and --out NEW.json together, or omit both to preview."
        )
    try:
        plan, upper, fingerprint = _plan(args)
        if not args.execute:
            print(
                json.dumps(
                    {
                        "mode": "preview",
                        "start": args.start,
                        "stop": args.start + len(plan),
                        "requests": len(plan),
                        "schedule_sha256": fingerprint,
                        "upper_usd": upper,
                    }
                )
            )
            return 0
        return _collect(args.out, args.start, plan)
    except ValueError as exc:
        print(f"collect: {exc}", file=sys.stderr)
    except OSError:
        print(
            "Cannot create or write the output. Choose a new writable file.",
            file=sys.stderr,
        )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
