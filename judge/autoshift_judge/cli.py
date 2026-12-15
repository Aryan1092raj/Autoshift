"""autoshift-judge command line: serve | judge | bench | doctor | install-model."""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import statistics
import sys
import time
import urllib.request
from pathlib import Path

from . import __version__
from .features import JudgeRequest
from .server import Backend, serve

DATA_DIR = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "autoshift"
DEFAULT_MODEL_DIR = Path(os.environ.get("AUTOSHIFT_MODEL", DATA_DIR / "model"))
CONFIG_DIR = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "autoshift"
MODEL_FILES = ("model.onnx", "tokenizer.json", "judge.json")

BENCH_PROMPTS = [
    "what does git rebase -i do?",
    "rename getUser to fetchUser in src/api.ts",
    "fix the failing test in tests/test_auth.py",
    "add pagination to the /orders endpoint with tests",
    "refactor the payment module to use the new event bus and migrate the old handlers",
    "there is an intermittent deadlock in the worker pool under load, find the root cause",
    "go through the whole codebase and design a plugin architecture, then implement it",
    "thanks!",
]


def _token(path: str | None) -> str | None:
    if not path:
        return None
    return Path(path).expanduser().read_text().strip() or None


def cmd_serve(a):
    learn = not a.no_learn and os.environ.get("AUTOSHIFT_LEARN", "1") != "0"
    httpd = serve(a.host, a.port, str(a.model_dir), token=_token(a.token_file), threads=a.threads,
                  learn=learn, lessons=a.lessons)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


def cmd_memory(a):
    from .memory import Memory

    mem = Memory(a.lessons)
    if a.action == "clear":
        print(f"forgot {mem.clear()} lessons ({mem.path}); restart the server so it forgets too")
    elif a.action == "export":
        if not mem.path.exists():
            raise SystemExit("no lessons yet")
        shutil.copy(mem.path, a.out)
        print(f"copied {len(mem)} lessons to {a.out}; train with: python training/train.py --data <labeled> {a.out}")
    else:
        st = mem.stats()
        print(f"{st['lessons']} lessons in {st['path']}  {st['by_effort']}")
        for r in st["recent"]:
            print(f"  {r['predicted'] or '?':>6} -> {r['effort']:<6} {r['message']}")


def cmd_judge(a):
    backend = Backend(str(a.model_dir), threads=a.threads)
    req = JudgeRequest(next_message=a.message, recent_conversation=a.context or "", current_model=a.model, current_effort=a.effort)
    out = backend.judge(req)
    out["backend"] = backend.name
    print(json.dumps(out, indent=2))


def cmd_bench(a):
    backend = Backend(str(a.model_dir), threads=a.threads)
    times = []
    for _ in range(a.rounds):
        for p in BENCH_PROMPTS:
            t = time.perf_counter()
            backend.judge(JudgeRequest(next_message=p, current_model="opus", current_effort="medium"))
            times.append((time.perf_counter() - t) * 1000)
    times.sort()
    p95 = times[int(len(times) * 0.95) - 1]
    print(f"backend={backend.name} model={backend.model_version} threads={a.threads} n={len(times)}")
    print(f"mean={statistics.mean(times):.2f} ms  p50={statistics.median(times):.2f} ms  p95={p95:.2f} ms  max={times[-1]:.2f} ms")
    for p in BENCH_PROMPTS:
        r = backend.judge(JudgeRequest(next_message=p, current_model="opus", current_effort="medium"))
        print(f"  {r['effort']:>6} {r['sure']:.2f}  {p[:70]}")


def cmd_doctor(a):
    ok = True
    print(f"autoshift-judge {__version__}, python {sys.version.split()[0]}")
    for mod in ("numpy", "onnxruntime", "tokenizers"):
        try:
            m = __import__(mod)
            print(f"  [ok]   {mod} {getattr(m, '__version__', '')}")
        except ImportError:
            print(f"  [miss] {mod}  (pip install 'autoshift-judge[onnx]'; without it the rules judge answers)")
    d = Path(a.model_dir)
    for f in MODEL_FILES:
        present = (d / f).exists()
        ok &= present
        print(f"  [{'ok' if present else 'miss'}]   {d / f}")
    url = f"http://{a.host}:{a.port}/health"
    try:
        with urllib.request.urlopen(url, timeout=1) as r:
            print(f"  [ok]   server: {r.read().decode()}")
    except Exception as e:
        ok = False
        print(f"  [down] server at {url}: {e}  (start: autoshift-judge serve, or systemctl --user start autoshift-judge)")
    return 0 if ok else 1


def cmd_install_model(a):
    src = Path(a.source)
    missing = [f for f in MODEL_FILES if not (src / f).exists()]
    if missing:
        raise SystemExit(f"{src} lacks {', '.join(missing)} (write it with training/export.py)")
    dst = Path(a.model_dir)
    if dst.exists():
        backup = dst.with_name(dst.name + ".prev")
        shutil.rmtree(backup, ignore_errors=True)
        dst.rename(backup)
        print(f"previous model kept in {backup}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst)
    print(f"installed {src} -> {dst}; restart the server: systemctl --user restart autoshift-judge")


def main(argv=None):
    p = argparse.ArgumentParser(prog="autoshift-judge", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, server=False):
        sp.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, help=f"default {DEFAULT_MODEL_DIR}")
        sp.add_argument("--threads", type=int, default=1)
        if server:
            sp.add_argument("--host", default="127.0.0.1")
            sp.add_argument("--port", type=int, default=8765)

    s = sub.add_parser("serve", help="run the HTTP server")
    common(s, server=True)
    s.add_argument("--token-file", help="require 'Authorization: Bearer <token>' (needed off localhost)")
    s.add_argument("--no-learn", action="store_true", help="ignore and keep no lessons (also AUTOSHIFT_LEARN=0)")
    s.add_argument("--lessons", help="lessons file (default ~/.local/share/autoshift/lessons.jsonl)")
    s.set_defaults(fn=cmd_serve)

    m = sub.add_parser("memory", help="what it learned from your changes: show | clear | export OUT")
    m.add_argument("action", nargs="?", default="show", choices=["show", "clear", "export"])
    m.add_argument("out", nargs="?", default="lessons-export.jsonl")
    m.add_argument("--lessons", help="lessons file (default ~/.local/share/autoshift/lessons.jsonl)")
    m.set_defaults(fn=cmd_memory)

    j = sub.add_parser("judge", help="judge one message and print the verdict")
    common(j)
    j.add_argument("message")
    j.add_argument("--context")
    j.add_argument("--model")
    j.add_argument("--effort")
    j.set_defaults(fn=cmd_judge)

    b = sub.add_parser("bench", help="latency and sample verdicts")
    common(b)
    b.add_argument("--rounds", type=int, default=50)
    b.set_defaults(fn=cmd_bench)

    d = sub.add_parser("doctor", help="check packages, model files and the server")
    common(d, server=True)
    d.set_defaults(fn=cmd_doctor)

    i = sub.add_parser("install-model", help="copy an exported model dir into place (keeps the previous one)")
    common(i)
    i.add_argument("source")
    i.set_defaults(fn=cmd_install_model)

    a = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO, format="%(levelname)s %(message)s")
    return a.fn(a) or 0


if __name__ == "__main__":
    sys.exit(main())
