"""The website's recorded example answers must match what the trained model says."""

import re
import unittest
from html import unescape
from pathlib import Path

from autoshift_judge.cli import DEFAULT_MODEL_DIR
from autoshift_judge.features import JudgeRequest
from autoshift_judge.onnx_backend import OnnxJudge

PAGE = Path(__file__).resolve().parents[2] / "docs/index.html"
PICK = re.compile(r'<button type="button" data-gear="(\w+)" data-sure="(\d+)"><span>(.*?)</span>')


@unittest.skipUnless((DEFAULT_MODEL_DIR / "model.onnx").exists(), "no installed model")
class SiteTest(unittest.TestCase):
    def test_examples_match_the_trained_model(self):
        picks = PICK.findall(PAGE.read_text())
        self.assertEqual({gear for gear, _, _ in picks}, {"low", "medium", "high", "xhigh", "max", "haiku"})
        model = OnnxJudge(DEFAULT_MODEL_DIR)
        for gear, sure, prompt in picks:
            verdict = model.judge(JudgeRequest(next_message=unescape(prompt)))
            with self.subTest(prompt):
                self.assertEqual(gear, "haiku" if verdict["sure"] < 0.5 else verdict["effort"])
                # The int8 model's probabilities move by a few points between onnxruntime versions.
                self.assertAlmostEqual(int(sure), verdict["sure"] * 100, delta=10)


if __name__ == "__main__":
    unittest.main()
