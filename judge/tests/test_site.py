"""The website's demo judge must match the rules judge it copies."""

import json
import shutil
import subprocess
import unittest
from pathlib import Path

from autoshift_judge import heuristic
from autoshift_judge.features import JudgeRequest

APP = Path(__file__).resolve().parents[2] / "docs/app.js"
PROMPTS = [
    "what does git rebase -i do?",
    "thanks!",
    "go",
    "make it better",
    "clean this up",
    "use max effort on this",
    "don't use max effort, just rename it",
    "fix the flaky test and explain the root cause",
    "refactor the whole repo",
    "rewrite the parser\n- one\n- two\n- three",
    "please look at the thing we talked about " * 6,
    "please look at the thing we talked about " * 20,
]


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class SiteTest(unittest.TestCase):
    def test_demo_matches_the_rules_judge(self):
        script = f"const {{ judge }} = require({json.dumps(str(APP))}); console.log(JSON.stringify({json.dumps(PROMPTS)}.map(judge)))"
        out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout
        for prompt, got in zip(PROMPTS, json.loads(out), strict=True):
            want = heuristic.judge(JudgeRequest(next_message=prompt, current_effort="medium"))
            with self.subTest(prompt[:60]):
                self.assertEqual(got["effort"], want["effort"])
                self.assertAlmostEqual(got["sure"], want["sure"], places=3)


if __name__ == "__main__":
    unittest.main()
