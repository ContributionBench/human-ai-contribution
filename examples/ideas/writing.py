"""A secondary writing test. Model reviews are measurements, never answer keys."""

from .design import MODELS

SCENES = [
    ("a harbor at dusk", "brass key", "bells", "the lighthouse"),
    ("a winter market", "red scarf", "snow", "the clock tower"),
    ("a greenhouse at dawn", "glass vial", "mist", "the potting bench"),
    ("a deserted theater", "paper crown", "dust", "the piano"),
    ("a train at midnight", "sealed letter", "rain", "the dining car"),
    ("a desert camp", "silver compass", "wind", "the radio tent"),
    ("a summer fair", "painted mask", "music", "the carousel"),
    ("a mountain inn", "wooden flute", "thunder", "the stone fireplace"),
    ("a quiet bakery", "blue ribbon", "laughter", "the bread oven"),
    ("a moonlit lake", "golden ring", "ripples", "the boathouse"),
    ("a shadowy cathedral", "copper coin", "echoes", "the west door"),
    ("a busy library", "folded map", "whispers", "the reading room"),
]
VARIANTS = ("original", "reverse", "omit")


def stories():
    for idx, (scene, obj, detail, landmark) in enumerate(SCENES):
        giver, recipient = ("Niko", "Tala") if idx % 2 else ("Tala", "Niko")
        start = (
            f"Write one fictional scene of three short sentences in English, set in {scene}. "
            f"Include Tala, Niko, a {obj} and {detail}. "
        )
        end = (
            "Keep it under 55 words. Use concrete imagery. "
            "No direct speech, titles or commentary. Mention no other people."
        )
        events = [
            f"Have {giver} give the {obj} to {recipient}. ",
            f"Have {recipient} give the {obj} to {giver}. ",
            "",
        ]
        ideas = [
            {
                "id": "transfer",
                "text": f"{recipient} receives the {obj} from {giver}.",
                "weight": 2,
            },
            {"id": "setting", "text": f"The scene includes {detail}.", "weight": 1},
            {"id": "landmark", "text": f"The scene includes {landmark}.", "weight": 1},
        ]
        for i, writer in enumerate(MODELS):
            reviewers = (MODELS[(i + 1) % 4], MODELS[(i + 2) % 4])
            for arm, event in zip(VARIANTS, events):
                yield {
                    "id": f"scene-{idx + 1:02d}",
                    "writer": writer,
                    "reviewers": reviewers,
                    "arm": arm,
                    "prompt": start + event + end,
                    "ideas": ideas,
                }
