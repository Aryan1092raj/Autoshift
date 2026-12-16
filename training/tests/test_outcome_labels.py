"""Check how outcome labels are read from a transcript.

    ~/miniconda3/envs/cuda/bin/python -m unittest discover -s training/tests
"""

import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import outcome_labels as ol  # noqa: E402


def user(text, uuid):
    return {"type": "user", "uuid": uuid, "message": {"role": "user", "content": text}}


def assistant(mid, blocks, out_tokens, effort="medium"):
    return {"type": "assistant", "effort": effort,
            "message": {"id": mid, "role": "assistant", "content": blocks, "usage": {"output_tokens": out_tokens}}}


TOOL = {"type": "tool_use", "name": "Bash"}
EVENTS = [
    user("fix the flaky test", "u1"),
    assistant("m1", [{"type": "text", "text": "looking"}], 300),
    assistant("m1", [TOOL], 300),  # same API message logged twice: tokens count once
    {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "content": "ok"}]}},
    assistant("m2", [TOOL, TOOL], 2000),
    {"type": "system", "subtype": "turn_duration", "durationMs": 5000},
    user("no, that's wrong, it still fails", "u2"),
    assistant("m3", [{"type": "text", "text": "sorry"}], 50),
    user("/effort high", "u3"),  # slash command: not a prompt
    {"type": "assistant", "isSidechain": True, "message": {"id": "s", "role": "assistant", "content": [TOOL]}},
]


class OutcomeLabelsTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "session.jsonl"
        self.path.write_text("\n".join(json.dumps(e) for e in EVENTS) + "\n")
        self.turns = list(ol.turns_from(self.path))

    def tearDown(self):
        self.dir.cleanup()

    def test_turn_stats(self):
        t1, t2 = self.turns
        self.assertEqual((t1["tools"], sum(t1["out_tokens"].values()), len(t1["out_tokens"])), (3, 2300, 2))
        self.assertEqual(t1["duration_ms"], 5000)
        self.assertEqual(t1["next_message"], "no, that's wrong, it still fails")
        self.assertEqual((t2["tools"], t2["next_message"]), (0, None))
        self.assertIn("fix the flaky test", t2["context"])

    def test_correction_moves_up_one_level(self):
        t1, _ = self.turns
        cuts = [100.0] * 4  # every score lands in "low"
        self.assertEqual(ol.label(t1, cuts), 1)
        self.assertEqual(ol.label({**t1, "next_message": "thanks"}, cuts), 0)
        self.assertEqual(ol.label(t1, [-1.0] * 4), 4)  # capped at max

    def test_cut_points_keep_reference_mix(self):
        scores = [float(i) for i in range(100)]
        cuts = ol.cut_points(scores, Counter(low=50, medium=20, high=20, xhigh=5, max=5))
        levels = Counter(ol.bisect.bisect_right(cuts, s) for s in scores)
        self.assertEqual([levels[i] for i in range(5)], [50, 20, 20, 5, 5])

    def test_split_is_stable_per_session(self):
        self.assertEqual(ol.split_of("abc", 0.2), ol.split_of("abc", 0.2))
        self.assertIsNone(ol.split_of("abc", 0.0))


if __name__ == "__main__":
    unittest.main()
