"""Check the key pool that spreads labelling over several API keys.

    .venv/bin/python -m unittest discover -s training/tests
"""

import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from label_teacher import KeyPool  # noqa: E402
import label_teacher as lt  # noqa: E402


class KeyPoolTest(unittest.TestCase):
    def test_least_recently_used_first(self):
        pool = KeyPool(["a", "b", "c"])
        self.assertEqual([pool.next()[1] for _ in range(4)], ["a", "b", "c", "a"])

    def test_cooled_key_is_skipped(self):
        pool = KeyPool(["a", "b"])
        k, _ = pool.next()
        pool.cool(k, 30)
        self.assertEqual([pool.next()[1] for _ in range(2)], ["b", "b"])

    def test_waits_for_a_cooling_key(self):
        pool = KeyPool(["a"])
        pool.cool(0, 0.2)
        start = time.monotonic()
        self.assertEqual(pool.next()[1], "a")
        self.assertGreaterEqual(time.monotonic() - start, 0.15)

    def test_every_key_cooling_picks_the_soonest(self):
        pool = KeyPool(["a", "b"])
        pool.cool(0, 60)
        pool.cool(1, 0.2)
        start = time.monotonic()
        self.assertEqual(pool.next()[1], "b")
        self.assertLess(time.monotonic() - start, 5)

    def test_rejected_key_is_dropped(self):
        pool = KeyPool(["a", "b"])
        pool.kill(0)
        self.assertEqual(pool.alive(), 1)
        self.assertEqual([pool.next()[1] for _ in range(3)], ["b", "b", "b"])

    def test_no_live_keys_returns_none(self):
        pool = KeyPool(["a", "b"])
        pool.kill(0)
        pool.kill(1)
        self.assertIsNone(pool.next())

    def test_retry_after_parses_groq_style(self):
        self.assertEqual(lt.retry_after({"retry-after": "7.66s"}, 60), 7.66)
        self.assertEqual(lt.retry_after({}, 60), 60)

    def test_truncated_reply_keeps_complete_items(self):
        text = ('[{"id": "a", "probabilities": {"low": 1, "medium": 0, "high": 0, "xhigh": 0, "max": 0},'
                ' "effort": "low", "reason": "x"}, {"id": "b", "probab')
        rows = [{"id": "a"}, {"id": "b"}]
        self.assertEqual([r["id"] for r in lt.labels_from_reply(text, rows, "m")], ["a"])

    def test_reply_without_array_still_parses(self):
        text = 'here: {"id": "a", "probabilities": {"low": 0, "medium": 1, "high": 0, "xhigh": 0, "max": 0},' \
               ' "effort": "medium", "reason": "y"} done'
        out = lt.labels_from_reply(text, [{"id": "a"}], "m")
        self.assertEqual([r["effort"] for r in out], ["medium"])


if __name__ == "__main__":
    unittest.main()
