"""Build the public model inputs and decoding settings without API calls."""

from contributionbench.ideas import plan_ideas

from .design import FAMILIES, cases, decision_prompt, idea_input


def single_index(c):
    number = int(c["id"].split("-")[-1])
    if number > 3:
        return None
    return (FAMILIES.index(c["family"]) + number - 1) % 3


def requests():
    for c in cases():
        for a in c["arms"]:
            yield c["id"], a["id"], decision_prompt(c, a)
        for i, t in enumerate(plan_ideas(*idea_input(c))):
            yield c["id"], f"review{i}", t
        idx = single_index(c)
        if idx is not None:
            for i, t in enumerate(
                plan_ideas(c["arms"][0]["text"], [c["claims"][idx]["text"]])
            ):
                yield c["id"], f"single{i}", t


def token_cap(model):
    return 320 if model == "gpt-6.3-astra" else 256 if model == "gpt-6.2-sol" else 128
