"""Replace the toy routing function with your own local predictor."""

from pathlib import Path

from contributionbench import Case, audit


def predict(prompt):
    route = "Van" if "within 4 hours" in prompt else "Bike"
    code = prompt.split("Tracking code: ")[1] if "Tracking code: " in prompt else None
    return {"route": route, "code": code}


if __name__ == "__main__":
    case = Case.from_json(
        Path(__file__).with_name("route.json").read_text(encoding="utf-8")
    )
    result = audit(case, predict, kind="answers", method="exact")
    for row in result["attributions"]:
        print(row["field"], round(row["weighted"], 3))
