"""`autoshift-judge setup`: fetch the published model and keep the judge running in the background."""

from __future__ import annotations

import hashlib
import json
import os
import plistlib
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from importlib.resources import files
from pathlib import Path

MODEL_URL = (
    "https://huggingface.co/aryanraj1092/autoshift-judge-mmbert-small/resolve/f1bdab98c1b574c005b7075fa0bbdfc527d56242"
)
MODEL_SHA256 = {
    "model.onnx": "5eb33e690f4ccc0fa64e441bbb293639315eff4fe9ff25e4af7b9aa31197b898",
    "tokenizer.json": "143004bdf46d2359ae232a668da45444797d71bc0925c04826909d5021454d61",
    "judge.json": "ffac2f886cf8a4add64593d8be35348b82b287438634fb0ac51ac3a90f489250",
}
URL = "http://127.0.0.1:8765"
LABEL = "io.github.aryan1092raj.autoshift-judge"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def install_model(src: Path, dst: Path) -> None:
    """Put a model dir in place and keep the one it replaces as `<name>.prev`."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        new = Path(tmp) / "model"
        shutil.copytree(src, new)
        if dst.exists():
            backup = dst.with_name(dst.name + ".prev")
            shutil.rmtree(backup, ignore_errors=True)
            dst.rename(backup)
            print(f"previous model kept in {backup}")
        new.rename(dst)


def fetch_model(dst: Path) -> None:
    if all((dst / name).is_file() and _sha256(dst / name) == digest for name, digest in MODEL_SHA256.items()):
        print(f"model already in {dst}")
        return
    with tempfile.TemporaryDirectory() as tmp:
        for name, digest in MODEL_SHA256.items():
            print(f"downloading {name} ...", flush=True)
            part = Path(tmp) / name
            with urllib.request.urlopen(f"{MODEL_URL}/{name}", timeout=60) as r, part.open("wb") as f:
                shutil.copyfileobj(r, f)
            if _sha256(part) != digest:
                raise SystemExit(f"{name} does not match its checksum; nothing was installed, run setup again")
        install_model(Path(tmp), dst)
    print(f"model installed in {dst}")


def serve_command(model_dir: Path) -> list[str]:
    return [sys.executable, "-m", "autoshift_judge.cli", "serve", "--model-dir", str(model_dir)]


def systemd_unit(command: list[str]) -> str:
    quoted = " ".join(
        '"' + a.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%").replace("$", "$$") + '"' for a in command
    )
    return files(__package__).joinpath("autoshift-judge.service").read_text().replace("@COMMAND@", quoted)


def launchd_plist(command: list[str], log: Path) -> bytes:
    return plistlib.dumps({
        "Label": LABEL,
        "ProgramArguments": command,
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "Nice": 5,
        "StandardOutPath": str(log),
        "StandardErrorPath": str(log),
    })


def _write_service(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() != content:
        backup = path.with_name(path.name + ".prev")
        path.replace(backup)
        print(f"previous service file kept in {backup}")
    path.write_bytes(content)


def _run(*command: str, check: bool = True) -> None:
    r = subprocess.run(command, capture_output=True, text=True)
    if check and r.returncode:
        raise SystemExit(f"{' '.join(command)} failed: {(r.stderr or r.stdout).strip()}")


def start_service(model_dir: Path) -> str:
    """Install and (re)start the background service. Returns the command that shows its log."""
    command = serve_command(model_dir)
    if sys.platform == "darwin":
        log = Path.home() / "Library/Logs/autoshift-judge.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        path = Path.home() / f"Library/LaunchAgents/{LABEL}.plist"
        domain = f"gui/{os.getuid()}"
        _write_service(path, launchd_plist(command, log))
        _run("launchctl", "bootout", f"{domain}/{LABEL}", check=False)
        while subprocess.run(["launchctl", "print", f"{domain}/{LABEL}"], capture_output=True).returncode == 0:
            time.sleep(0.1)
        _run("launchctl", "bootstrap", domain, str(path))
        return f"tail {log}"
    config = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    _write_service(config / "systemd/user/autoshift-judge.service", systemd_unit(command).encode())
    _run("systemctl", "--user", "daemon-reload")
    _run("systemctl", "--user", "enable", "autoshift-judge")
    _run("systemctl", "--user", "restart", "autoshift-judge")
    return "journalctl --user -u autoshift-judge"


def wait_until_ready(log_hint: str, seconds: float = 30) -> None:
    deadline = time.monotonic() + seconds
    last = "no answer"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{URL}/health", timeout=1) as r:
                health = json.load(r)
            if health["backend"] == "onnx":
                return
            last = f"it is serving rules: {health['error']}"
        except (OSError, ValueError) as e:
            last = str(e)
        time.sleep(0.3)
    raise SystemExit(f"the judge did not start ({last}); see: {log_hint}")


def setup(model_dir: Path) -> None:
    try:
        import numpy, onnxruntime, tokenizers  # noqa: E401,F401
    except ImportError as e:
        raise SystemExit(f"{e.name} is missing; install autoshift-judge with the [onnx] extra")
    model_dir = model_dir.expanduser().absolute()
    fetch_model(model_dir)
    if sys.platform != "darwin" and not shutil.which("systemctl"):
        print("no systemd or launchd here; keep this running yourself: autoshift-judge serve")
        return
    wait_until_ready(start_service(model_dir))
    print(f"the judge is running on {URL} and starts again when you log in")
