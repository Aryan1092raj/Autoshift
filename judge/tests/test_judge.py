import json
import threading
import unittest
import urllib.error
import urllib.request
from unittest import mock

from autoshift_judge import heuristic
from autoshift_judge.features import EFFORTS, JudgeRequest, build_text, context_tail
from autoshift_judge.cli import DEFAULT_MODEL_DIR
from autoshift_judge.onnx_backend import OnnxJudge, conformal, ordinal_probs, softmax_probs
from autoshift_judge.server import serve


def j(msg, ctx="", effort="medium"):
    return heuristic.judge(JudgeRequest(next_message=msg, recent_conversation=ctx, current_model="opus", current_effort=effort))


class Features(unittest.TestCase):
    def test_request_validation(self):
        with self.assertRaises(ValueError):
            JudgeRequest.from_json({"next_message": "  "})
        r = JudgeRequest.from_json({"next_message": "hi", "current_effort": "huge", "current_model": 3})
        self.assertIsNone(r.current_effort)
        self.assertIsNone(r.current_model)

    def test_message_is_second_segment(self):
        first, second = build_text(JudgeRequest("fix it", "user: a\nassistant: b", "opus", "low"))
        self.assertEqual(second, "fix it")
        self.assertTrue(first.startswith("model=opus effort=low"))

    def test_context_tail_keeps_the_end(self):
        self.assertTrue(context_tail("x" * 5000 + "END").endswith("END"))


class Rules(unittest.TestCase):
    def test_named_level_wins(self):
        self.assertEqual(j("use max effort on this rename")["effort"], "max")
        self.assertNotEqual(j("don't use max effort, just rename x")["effort"], "max")

    def test_follow_up_keeps_effort(self):
        r = j("go", effort="high")
        self.assertEqual(r["effort"], "high")
        self.assertGreaterEqual(r["sure"], 0.5)

    def test_follow_up_after_question_is_not_sure(self):
        r = j("yes", ctx="assistant: Should I delete the folder?", effort="high")
        self.assertLess(r["sure"], 0.8)

    def test_easy_and_hard(self):
        self.assertEqual(j("what is a mutex?")["effort"], "low")
        self.assertEqual(j("rename foo to bar")["effort"], "low")
        self.assertIn(j("there is an intermittent deadlock in the worker pool, find the root cause")["effort"], ("high", "xhigh"))
        self.assertEqual(j("ultrathink: redesign the plugin architecture")["effort"], "xhigh")

    def test_no_signal_is_unsure(self):
        self.assertLess(j("hmm the banana thing again")["sure"], 0.5)

    def test_probs_sum_to_one(self):
        for msg in ("what is x?", "refactor everything", "go", "use high effort"):
            self.assertAlmostEqual(sum(j(msg)["effort_probs"].values()), 1.0, places=2)


class Heads(unittest.TestCase):
    def test_ordinal_probs_valid_even_if_not_monotone(self):
        for logits in ([2.0, 0.5, -1.0, -3.0], [-1.0, 2.0, -5.0, 3.0]):
            p = ordinal_probs(logits)
            self.assertEqual(len(p), len(EFFORTS))
            self.assertAlmostEqual(sum(p), 1.0, places=6)
            self.assertTrue(all(v >= 0 for v in p))

    def test_ordinal_extremes(self):
        self.assertEqual(max(range(5), key=lambda i: ordinal_probs([-9, -9, -9, -9])[i]), 0)
        self.assertEqual(max(range(5), key=lambda i: ordinal_probs([9, 9, 9, 9])[i]), 4)

    def test_softmax(self):
        p = softmax_probs([0, 0, 5, 0, 0])
        self.assertAlmostEqual(sum(p), 1.0, places=6)
        self.assertEqual(p.index(max(p)), 2)


@unittest.skipUnless((DEFAULT_MODEL_DIR / "model.onnx").exists(), "no installed model")
class InstalledModel(unittest.TestCase):
    def test_message_longer_than_max_length(self):
        verdict = OnnxJudge(DEFAULT_MODEL_DIR).judge(JudgeRequest("fix this " * 2000, "user: hi", "opus", "high"))
        self.assertIn(verdict["effort"], EFFORTS)


class Server(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = serve("127.0.0.1", 0, model_dir=None)
        cls.port = cls.httpd.server_address[1]
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def post(self, body, path="/v1/judge"):
        data = json.dumps(body).encode() if not isinstance(body, bytes) else body
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, headers={"content-type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=2) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_judge_roundtrip(self):
        status, out = self.post({"next_message": "what is a mutex?", "current_model": "opus", "current_effort": "medium"})
        self.assertEqual(status, 200)
        self.assertEqual(out["effort"], "low")
        self.assertEqual(out["backend"], "rules")
        self.assertIn("ms", out)
        self.assertEqual(set(out["effort_probs"]), set(EFFORTS))

    def test_bad_requests(self):
        self.assertEqual(self.post({"nope": 1})[0], 400)
        self.assertEqual(self.post(b"not json")[0], 400)
        self.assertEqual(self.post({"next_message": "x"}, path="/other")[0], 404)

    def test_health(self):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
            self.assertEqual(json.loads(r.read())["backend"], "rules")

    def test_starts_without_a_hostname_lookup(self):
        with mock.patch("socket.getfqdn", side_effect=AssertionError("looked up the host name")):
            serve("127.0.0.1", 0, model_dir=None, learn=False).server_close()

    def test_refuses_public_bind_without_token(self):
        with self.assertRaises(SystemExit):
            serve("0.0.0.0", 0, model_dir=None)


class Conformal(unittest.TestCase):
    def test_adjacent_set_does_not_defer(self):
        self.assertEqual(conformal([0.1, 0.5, 0.35, 0.03, 0.02], 0.7), {"set": ["medium", "high"], "defer": False})

    def test_split_set_defers(self):
        self.assertEqual(conformal([0.45, 0.05, 0.45, 0.03, 0.02], 0.6)["defer"], True)

    def test_set_never_empty(self):
        self.assertEqual(conformal([0.1, 0.2, 0.4, 0.2, 0.1], 0.1), {"set": ["high"], "defer": False})


if __name__ == "__main__":
    unittest.main()
