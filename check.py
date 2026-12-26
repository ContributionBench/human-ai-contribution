"""Check the public release offline with Python 3.12 and its standard library."""

import json
from pathlib import Path
import subprocess
import sys

import presentation

ROOT = Path(__file__).resolve().parent


def run(folder, *args, capture=False):
    print("Running", folder, *args, flush=True)
    return subprocess.run(
        [sys.executable, "-B", "-S", *args],
        cwd=ROOT / folder,
        check=True,
        stdout=subprocess.PIPE if capture else None,
    ).stdout


def main():
    run("study", "verify.py")
    run("replication", "test_replay.py")
    run("replication", "replay.py", "--check")
    run("replication", "crossover.py")
    run("conversation", "-m", "unittest", "discover", "-s", "tests", "-q")
    result = run("conversation", "-m", "conversation_xie.policy_replay", capture=True)
    if json.loads(result) != json.loads((ROOT / "conversation/reference.json").read_bytes()):
        raise ValueError("Conversation replay differs from the reference")
    for path, regenerated in (
        (presentation.PAGE, presentation.dashboard()),
        (presentation.CHART, presentation.chart()),
    ):
        if path.read_text(encoding="utf-8") != regenerated:
            raise ValueError(f"Outdated presentation data in {path.name}")
    print("Public checks passed, including the policy replay, chart and dashboard data.")


if __name__ == "__main__":
    main()
