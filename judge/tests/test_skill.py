"""The Agensi skill ships its rules as one standalone file; it must answer like the rules judge."""

import json
import runpy
import subprocess
import sys
import unittest
from pathlib import Path

from autoshift_judge import heuristic
from autoshift_judge.features import EFFORTS, JudgeRequest

SCRIPT = Path(__file__).parents[2] / "skill/autoshift/scripts/pick_effort.py"
pick = runpy.run_path(str(SCRIPT))

TASKS = [
    "use high effort here", "don't use max effort, fix the typo", "go", "thanks!", "hello there",
    "Rename the config option", "Migrate the session table without downtime", "debug this flaky test",
    "review the entire codebase", "what does this flag do?", "implement the parser " * 15, "word " * 130,
    "do these\n- one\n- two\n- three", "mach das bitte fertig",
]


class Skill(unittest.TestCase):
    def test_same_rules(self):
        def plain(rules):
            return [(p.pattern, p.flags, e, w) for p, e, w in rules]
        self.assertEqual(plain(pick["RULES"]), plain(heuristic._RULES))

    def test_same_answers(self):
        for task in TASKS:
            for current in EFFORTS:
                for asked in (False, True):
                    want = heuristic.judge(JudgeRequest(task, "Shall I?" if asked else "", None, current))
                    got = pick["pick"](task, current, asked)
                    with self.subTest(task=task[:40], current=current, asked=asked):
                        self.assertEqual((got["effort"], got["sure"]), (want["effort"], want["sure"]))

    def test_cli(self):
        def run(text, *args):
            return subprocess.run([sys.executable, str(SCRIPT), *args], input=text, capture_output=True, text=True)
        steps = json.loads(run("Rename it\n\nInvestigate the memory leak\n", "--steps").stdout)
        self.assertEqual([s["effort"] for s in steps], ["low", "high"])
        self.assertEqual(run(" \n").returncode, 2)


if __name__ == "__main__":
    unittest.main()
