"""Exploratory follow-up. Score a single claim without its opposite in view."""

from contributionbench.ideas import plan_ideas

from .design import cases

REVIEWERS = ("gpt-6-luna", "gpt-6.1-terra")


def tasks():
    for c in cases():
        for variant, text in zip(("left", "right"), c["pairs"][0]):
            for index in (0, 4):
                arm = c["arms"][index]
                for m, request in zip(
                    REVIEWERS, plan_ideas(arm["text"], [text]), strict=True
                ):
                    yield m, c["id"], variant + "-" + arm["id"], request
