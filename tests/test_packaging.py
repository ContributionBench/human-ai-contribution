"""Check the source distribution's test inputs without importing a build backend."""

import unittest
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parents[1]


class PackagingTests(unittest.TestCase):
    def test_explicit_public_inputs(self):
        manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
        names = set()
        for line in manifest.splitlines():
            line = line.partition("#")[0].strip()
            if not line:
                continue
            with self.subTest(line=line):
                command, name = line.split()
                self.assertEqual(command, "include")
                self.assertNotRegex(name, r"[*?\[\]\\]")
                path = PurePosixPath(name)
                self.assertFalse(path.is_absolute())
                self.assertNotIn("..", path.parts)
                self.assertNotIn(name, names)
                self.assertTrue((ROOT / name).is_file())
                names.add(name)

        # Both replay suites verify the entire inventory even when an individual
        # test only reads one dataset. Keep future additions in sync.
        for folder in ("examples/ideas", "examples/updates"):
            checksums = f"{folder}/SHA256SUMS"
            self.assertIn(checksums, names)
            for row in (ROOT / checksums).read_text(encoding="utf-8").splitlines():
                self.assertIn(f"{folder}/{row.split('  ', 1)[1]}", names)
        for name in (
            "scripts/check_candidate.py",
            "docs/ideas.html",
            "docs/decisions.html",
            "examples/promptfoo/dev.csv",
            "examples/promptfoo/prompt.md",
            "examples/promptfoo/verify.json",
        ):
            self.assertIn(name, names)
        self.assertEqual(
            {name for name in names if name.startswith("research/")},
            {
                "research/replication/replay.py",
                "research/replication/correctness.csv",
                "research/replication/unit_losses.csv",
                "research/study/unit_archive.py",
            },
        )
