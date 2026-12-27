"""Measure the two contrasts locally. Run as python -m examples.ideas.local ..."""

import argparse
import hashlib
import json
from pathlib import Path

from contributionbench.contrast import contrast_htr
from contributionbench.gguf import GGUFScorer

from .design import cases, inference_prompt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--template", choices=("chatml", "qwen3"), default="chatml")
    args = p.parse_args()
    digest = hashlib.sha256()
    with args.model.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            digest.update(chunk)
    with (
        GGUFScorer(args.model, template=args.template, threads=2) as scorer,
        args.out.open("x", encoding="utf8") as f,
    ):
        print(
            json.dumps({"sha256": digest.hexdigest(), "template": args.template}),
            file=f,
        )
        for c in cases():
            result = contrast_htr(
                inference_prompt(c["arms"][-1]),
                inference_prompt(c["arms"][0]),
                [{"id": "choice", "weight": 1, "pairs": [list(p) for p in c["pairs"]]}],
                scorer,
            )
            pairs = [
                {k: r[k] for k in ("reference", "prompt")}
                for r in result["units"][0]["pairs"]
            ]
            print(
                json.dumps({"id": c["id"], "pairs": pairs}, allow_nan=False),
                file=f,
                flush=True,
            )


if __name__ == "__main__":
    main()
