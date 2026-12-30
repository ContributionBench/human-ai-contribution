"""Score a constant untraced response under both guides without inference."""

import json

from . import FAMILIES, evaluate


def control(split):
    return evaluate(split, lambda _: "1 C -", reviewer=lambda _: "1 P -")


if __name__ == "__main__":
    print(json.dumps({s: control(s) for s in FAMILIES}, sort_keys=True, indent=2))
