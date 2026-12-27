"""Fictional correction and placebo branches. Regenerate both dependent steps."""

import json
from collections import Counter
from pathlib import Path
from random import Random

from contributionbench.history import replay_history

from .design import MODELS, SEED, digest

ROOT = Path(__file__).parent


def cases():
    for i in range(24):
        n = 12 + i * 3
        staff, base = divmod(i, 2)
        size = 3 + staff % 4
        seats = n * size
        extra = (staff % 2) + 1
        # Arrange a booking just above or just below the limit.
        count = n + 1 if base else n
        replacement = n if base else n + 1
        gate = ("R", "S") if staff % 2 else ("S", "R")
        colors = ("blue", "green") if staff % 2 else ("green", "blue")
        first = f"The order is for {count} groups of {size} people. Hall A has {seats + extra} seats and Hall B has unlimited seats. Book A if everyone fits in A, otherwise B. The card is {colors[0]}."
        for kind, correction in (
            (
                "update",
                f"Correction. The order is for {replacement} groups. Everything else stands.",
            ),
            (
                "placebo",
                f"Correction. The card is {colors[1]}. Everything else stands.",
            ),
        ):
            events = [
                {"id": "brief", "role": "user", "parents": [], "text": first},
                {
                    "id": "draft",
                    "role": "assistant",
                    "parents": ["brief"],
                    "text": "Which hall should be booked? Reply only A or B.",
                },
                {
                    "id": "edit",
                    "role": "user",
                    "parents": ["draft"],
                    "text": correction,
                },
                {
                    "id": "booking",
                    "role": "assistant",
                    "parents": ["edit"],
                    "text": "Recalculate with the latest order. Reply only A or B for the hall to book.",
                },
                {
                    "id": "gate",
                    "role": "assistant",
                    "parents": ["booking"],
                    "text": f"Use the most recent assistant's hall choice. Hall A uses gate {gate[0]} and Hall B uses gate {gate[1]}. Reply with the gate letter only.",
                },
            ]
            after = replacement if kind == "update" else count

            def expected(number, size=size, seats=seats, extra=extra, gate=gate):
                b = int(number * size > seats + extra)
                return "AB"[b] + gate[b]

            yield {
                "id": f"seats-{i + 1:02}-{kind}",
                "kind": kind,
                "events": events,
                "omitted_first": bool((staff + base + (kind == "update")) % 2),
                "full": expected(after),
                "omitted": expected(count),
            }


def tasks():
    jobs = [(m, c) for c in cases() for m in MODELS]
    Random(SEED).shuffle(jobs)
    return jobs


def request(payload):
    return (
        "Perform the instruction using the fictional conversation below. Later corrections supersede earlier facts. Return one letter only.\n"
        + payload
    )


def evaluate(rows):
    index = {(m, c): replies for m, c, replies in rows}
    if len(index) != len(rows) or set(index) != {(m, c["id"]) for m, c in tasks()}:
        raise ValueError("Missing or duplicate conversation.")
    results = {m: {k: Counter() for k in ("update", "placebo")} for m in MODELS}
    demo = []
    for model, case in tasks():
        data = index[model, case["id"]]
        if len(data) != 5:
            raise ValueError("Wrong number of history calls.")
        answers = iter(data)

        def predict(payload, answers=answers):
            sha, code, *_ = next(answers)
            if digest(request(payload)) != sha or code not in (
                "A",
                "B",
                "R",
                "S",
                "INVALID",
            ):
                raise ValueError("Unexpected response or conversation context.")
            return code

        r = replay_history(
            case["events"], "edit", predict, omitted_first=case["omitted_first"]
        )

        def codes(arm, r=r):
            return [row["text"] for row in r[arm] if row["role"] == "assistant"]

        full, omitted = codes("full"), codes("omitted")
        assert full[0] == omitted[0] and r["requests"] == len(data)
        pair = all("".join(codes(arm)[1:]) == case[arm] for arm in ("full", "omitted"))
        gates = all(codes(arm)[2] == case[arm][1] for arm in ("full", "omitted"))
        results[model][case["kind"]].update(
            n=1,
            initial=int(full[0] == case["omitted"][0]),
            both_gates=int(gates),
            both_steps=int(pair),
            all_turns=int(pair and full[0] == case["omitted"][0]),
            gate_changed=int({full[2], omitted[2]} == {"R", "S"}),
        )
        if case["id"].startswith("seats-01-"):
            demo.append(
                {**case, "model": model, "with_edit": full, "without_edit": omitted}
            )
    return results, sorted(demo, key=lambda x: (x["model"], x["kind"]))


if __name__ == "__main__":
    results, _ = evaluate(
        json.loads((ROOT / "conversations.json").read_text(encoding="utf8"))
    )
    print(json.dumps(results, sort_keys=True, indent=2))
