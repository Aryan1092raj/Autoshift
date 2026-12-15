import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

from autoshift_judge.features import JudgeRequest
from autoshift_judge.memory import Memory, cosine, vectorize
from autoshift_judge.server import serve

R = JudgeRequest


class Similarity(unittest.TestCase):
    def test_identical_and_paraphrase_and_unrelated(self):
        a = vectorize("rename the save button label")
        self.assertAlmostEqual(cosine(a, a), 1.0, places=5)
        self.assertGreater(cosine(a, vectorize("rename the Save button's label")), 0.55)
        self.assertLess(cosine(a, vectorize("design a distributed rate limiter with exact guarantees")), 0.3)

    def test_short_follow_ups_need_a_similar_spot(self):
        go_build = vectorize("go", "assistant: Step 1 of the migration done. Continue with step 2?")
        go_other = vectorize("go", "assistant: Here is the poem you asked for.")
        self.assertLess(cosine(go_build, go_other), 0.55)


class Lessons(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = Path(self.dir) / "lessons.jsonl"

    def test_a_lesson_turns_the_next_similar_verdict(self):
        mem = Memory(self.path)
        mem.add(R("rename the save button label"), "low", predicted="high")
        verdict = {"effort": "high", "effort_probs": {"low": 0.05, "medium": 0.15, "high": 0.6, "xhigh": 0.15, "max": 0.05}, "sure": 0.6, "why": "model"}
        out = mem.apply(R("rename the Save button's label"), verdict)
        self.assertEqual(out["effort"], "low")
        self.assertIn("like your pick", out["why"])
        self.assertAlmostEqual(sum(out["effort_probs"].values()), 1.0, places=2)
        unrelated = mem.apply(R("design a distributed rate limiter"), verdict)
        self.assertEqual(unrelated, verdict)

    def test_survives_restart_and_writes_training_rows(self):
        Memory(self.path).add(R("bump the version", "", "opus", "xhigh"), "low", "xhigh")
        mem = Memory(self.path)
        self.assertEqual(len(mem), 1)
        row = json.loads(self.path.read_text().splitlines()[0])
        self.assertEqual((row["effort"], row["label_source"], row["predicted"]), ("low", "user", "xhigh"))
        self.assertEqual(oct(self.path.stat().st_mode & 0o777), "0o600")

    def test_disabled_and_clear(self):
        off = Memory(self.path, enabled=False)
        v = {"effort": "high", "sure": 0.9, "why": ""}
        Memory(self.path).add(R("x y z"), "low")
        self.assertEqual(off.apply(R("x y z"), v), v)
        mem = Memory(self.path)
        self.assertEqual(mem.clear(), 1)
        self.assertFalse(self.path.exists())

    def test_bad_effort(self):
        with self.assertRaises(ValueError):
            Memory(self.path).add(R("x"), "huge")


class Endpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        cls.httpd = serve("127.0.0.1", 0, model_dir=None, lessons=str(Path(cls.dir) / "l.jsonl"))
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()

    def call(self, method, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, method=method, headers={"content-type": "application/json"})
        with urllib.request.urlopen(req) as r:
            return json.loads(r.read())

    def test_feedback_then_judge_then_forget(self):
        q = {"next_message": "update the changelog for the release", "current_effort": "high"}
        before = self.call("POST", "/v1/judge", q)
        target = "max" if before["effort"] != "max" else "low"
        self.assertTrue(self.call("POST", "/v1/feedback", {**q, "effort": target, "predicted": before["effort"]})["ok"])
        after = self.call("POST", "/v1/judge", q)
        self.assertEqual(after["effort"], target)
        self.assertIn("learned", after)
        ignored = self.call("POST", "/v1/judge", {**q, "learn": False})
        self.assertEqual(ignored["effort"], before["effort"])
        self.assertEqual(self.call("GET", "/v1/memory")["lessons"], 1)
        self.assertEqual(self.call("DELETE", "/v1/memory")["forgot"], 1)
        self.assertEqual(self.call("POST", "/v1/judge", q)["effort"], before["effort"])


if __name__ == "__main__":
    unittest.main()
