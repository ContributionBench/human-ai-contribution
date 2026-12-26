"""Replay an existing matrix of losses without exporting prompts or answers."""

from contributionbench import analyze

# Rows are masks. Columns follow the order of the two output units.
losses = {"00": [4, 20], "10": [1, 20], "01": [4, 1], "11": [1, 1]}
if __name__ == "__main__":
    result = analyze(
        ["deadline", "tracking"],
        {"route": 1, "code": 0},
        losses.__getitem__,
        mode="loss",
        method="exact",
    )
    for row in result["attributions"]:
        print(row["field"], "weighted", row["weighted"], "pooled", row["pooled"])
