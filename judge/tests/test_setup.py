import contextlib
import hashlib
import io
import plistlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from autoshift_judge import setup

GOOD = {"model.onnx": b"m", "tokenizer.json": b"t", "judge.json": b"j"}


class FetchModelTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "source"
        self.source.mkdir()
        for name, data in GOOD.items():
            (self.source / name).write_bytes(data)
        self.dst = Path(tmp.name) / "share/model"
        digests = {name: hashlib.sha256(data).hexdigest() for name, data in GOOD.items()}
        for patch in (
            mock.patch.object(setup, "MODEL_URL", self.source.as_uri()),
            mock.patch.object(setup, "MODEL_SHA256", digests),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            patch.__enter__()
            self.addCleanup(patch.__exit__, None, None, None)

    def test_installs_then_skips_the_download(self):
        setup.fetch_model(self.dst)
        self.assertEqual((self.dst / "model.onnx").read_bytes(), b"m")
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("downloaded again")):
            setup.fetch_model(self.dst)

    def test_replaced_model_is_kept(self):
        self.dst.mkdir(parents=True)
        (self.dst / "model.onnx").write_bytes(b"mine")
        setup.fetch_model(self.dst)
        self.assertEqual((self.dst.parent / "model.prev/model.onnx").read_bytes(), b"mine")

    def test_bad_checksum_leaves_the_model_alone(self):
        self.dst.mkdir(parents=True)
        (self.dst / "model.onnx").write_bytes(b"mine")
        (self.source / "judge.json").write_bytes(b"tampered")
        with self.assertRaises(SystemExit):
            setup.fetch_model(self.dst)
        self.assertEqual((self.dst / "model.onnx").read_bytes(), b"mine")


class ServiceFileTest(unittest.TestCase):
    def test_systemd_unit_quotes_the_command(self):
        unit = setup.systemd_unit(["/opt/my env/python", "100%", "$HOME"])
        self.assertIn('ExecStart="/opt/my env/python" "100%%" "$$HOME"\n', unit)
        self.assertNotIn("@COMMAND@", unit)

    def test_launchd_plist_runs_the_command(self):
        plist = plistlib.loads(setup.launchd_plist(["python", "serve"], Path("/tmp/x.log")))
        self.assertEqual(plist["ProgramArguments"], ["python", "serve"])
        self.assertTrue(plist["RunAtLoad"])


if __name__ == "__main__":
    unittest.main()
