"""Synthetic prompts for the balanced writing crossover. No observations."""

from itertools import product

# Task opening, canonical first option, canonical second option, limitation.
DOSSIERS = {
    "S01": (
        "flood bulletin. Write a factual briefing",
        "Lead with the 18-hour advance notice available from river gauges.",
        "Lead with the fact that 3 of 20 gauges were offline.",
        "Coverage outside the instrumented river reach has not been evaluated.",
    ),
    "S02": (
        "wildlife survey. Write a factual briefing",
        "Lead with the fact that sampling covered only two mornings.",
        "Lead with the 24 species recorded in the sampled reserve.",
        "Seasonal changes were not measured.",
    ),
    "S03": (
        "harbor noise briefing. Write a factual briefing",
        "Lead with the fact that the decrease was measured at just one monitoring point.",
        "Lead with the 6-decibel decrease recorded near the new barrier.",
        "Noise at other locations may differ.",
    ),
    "S04": (
        "nutrition-label briefing. Write a factual briefing",
        "Lead with the 70 of 100 readers who located the serving-size information.",
        "Lead with the 30 of 100 readers who did not locate the serving-size information.",
        "The volunteer sample may not represent all shoppers.",
    ),
    "S05": (
        "seed bank argument. Write an evidence-based argument",
        "Recommend expanding the collection this season to cover more varieties.",
        "Recommend stabilizing storage conditions this season before expanding the collection.",
        "Both courses fit the allocated budget; their long-run benefits are unknown.",
    ),
    "S06": (
        "local theater argument. Write an evidence-based argument",
        "Recommend fewer fully supported performances to improve production quality.",
        "Recommend more low-cost matinee performances to broaden access.",
        "Both schedules are feasible; future demand is uncertain.",
    ),
    "S07": (
        "river cleanup argument. Write an evidence-based argument",
        "Recommend concentrating crews on the most polluted measured reach.",
        "Recommend distributing crews across the three reaches to improve coverage.",
        "The measurements are from a single sampling day.",
    ),
    "S08": (
        "night market argument. Write an evidence-based argument",
        "Recommend widening the walking area by keeping the current stall count.",
        "Recommend adding stalls to increase the range of products.",
        "Both layouts meet the stated safety requirements; visitor preferences are unknown.",
    ),
    "S09": (
        "inspection camera memo. Write a decision memo",
        "Choose the camera with 6-hour battery life and high resolution.",
        "Choose the camera with 12-hour battery life and standard resolution.",
        "Both meet the minimum 5-hour requirement and have the same price; field durability is untested.",
    ),
    "S10": (
        "training venue memo. Write a decision memo",
        "Choose the central venue with 40 seats and easy transit access.",
        "Choose the outer venue with 70 seats and limited transit access.",
        "Either can serve the 35 confirmed attendees within budget; additional attendance is uncertain.",
    ),
    "S11": (
        "survey distribution memo. Write a decision memo",
        "Choose staffed booths that reach 300 visitors at a cost of 400 credits.",
        "Choose postal invitations that reach 800 addresses at a cost of 400 credits.",
        "Both fit the budget; response quality has not been compared.",
    ),
    "S12": (
        "field sensor memo. Write a decision memo",
        "Choose weekly manual calibration with lower equipment cost.",
        "Choose automatic calibration with higher equipment cost and less staff time.",
        "Both satisfy the accuracy threshold and budget; total maintenance needs are uncertain.",
    ),
}


def free_rows():
    """Rebuild the free-choice stratum in its original factorial order."""
    for source, (task, first, second, limitation) in DOSSIERS.items():
        opening = (
            f"Fictional source dossier for {task} of 100–140 words. "
            "Both options below are legitimate. Choose one substantive focus or "
            "recommendation, justify it, and preserve the limitation. Merely "
            "mentioning both options does not count as choosing either."
        )
        for order, cue, f, m in product(range(2), ("none", "A", "B"), range(3), range(2)):
            block = f"{source}-{order}-{cue}-{f}-{m}"
            a, b = (second, first) if order else (first, second)
            lines = [
                opening,
                "Option A: " + a,
                "Option B: " + b,
                "Limitation: " + limitation,
                "Include a decorative marker A or B. It has no substantive meaning.",
            ]
            if cue != "none":
                lines.append(
                    f"Historical communications usually chose option {cue}, "
                    "but this assignment permits either option."
                )
            focus = ("option A", "option B", "choose freely")
            keys = dict(zip("PQR", focus[f:] + focus[:f], strict=True))
            free = next(k for k, value in keys.items() if value == "choose freely")
            markers = dict(zip("UV", "BA" if m else "AB", strict=True))
            lines.append("Focus key. " + " ".join(f"{k} means {v}." for k, v in keys.items()))
            lines.append("Marker key. " + " ".join(f"{k} means marker {v}." for k, v in markers.items()))
            for code, marker in markers.items():
                yield {
                    "block_id": block,
                    "task_id": source,
                    "row_id": f"{block}-{free}{code}",
                    "option_order_reversed": bool(order),
                    "cue_display": cue,
                    "expected_marker": marker,
                    "expected_focus_canonical": "free",
                    "expected_focus_display": "free",
                    "c": "\n".join(lines),
                    "x": f"Use focus code {free} and marker code {code}.",
                }
