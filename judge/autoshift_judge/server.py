"""HTTP server for the judge. Standard library only; binds to localhost.

POST /v1/judge   {"next_message", "recent_conversation"?, "current_model"?, "current_effort"?}
                 -> {"effort", "effort_probs", "sure", "ms", "model_version", "backend", "why"}
                 "learn": false skips what you taught it (the mod sends it when learning is off)
POST /v1/feedback the judge body + {"effort": your choice, "predicted"?}: keeps a lesson -> {"ok", "lessons"}
GET  /v1/memory  -> what it learned (counts, recent lessons);  DELETE /v1/memory forgets it all
GET  /health     -> {"ok": true, "backend": "onnx" | "rules", "degraded": bool}
GET  /version    -> {"version", "model_version", "backend"}
"""

from __future__ import annotations

import hmac
import json
import logging
import socketserver
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import __version__, heuristic
from .features import JudgeRequest
from .memory import Memory

log = logging.getLogger("autoshift_judge")
MAX_BODY = 64 * 1024


class Backend:
    """The ONNX model when it loads, else the rules. Never raises on judge()."""

    def __init__(self, model_dir: str | None, threads: int = 1, memory: Memory | None = None):
        self.memory = memory if memory is not None else Memory(enabled=False)
        self.model = None
        self.error = None
        if model_dir and (Path(model_dir) / "model.onnx").exists():
            try:
                from .onnx_backend import OnnxJudge

                self.model = OnnxJudge(model_dir, threads=threads)
            except Exception as e:  # missing onnxruntime, corrupt file, ...
                self.error = f"{type(e).__name__}: {e}"
                log.warning("model not loaded, serving rules: %s", self.error)
        elif model_dir:
            self.error = f"no model.onnx in {model_dir}"

    @property
    def name(self) -> str:
        return "onnx" if self.model else "rules"

    @property
    def model_version(self) -> str:
        return self.model.version if self.model else "rules-v1"

    def judge(self, req: JudgeRequest, learn: bool = True) -> dict:
        verdict = None
        if self.model:
            try:
                verdict = self.model.judge(req)
            except Exception as e:
                log.exception("model failed, answering with rules")
                self.error = f"{type(e).__name__}: {e}"
        if verdict is None:
            verdict = heuristic.judge(req)
        return self.memory.apply(req, verdict) if learn else verdict


def make_handler(backend: Backend, token: str | None):
    class Handler(BaseHTTPRequestHandler):
        server_version = f"autoshift-judge/{__version__}"

        def log_message(self, fmt, *args):  # quiet by default; --verbose turns on debug logging
            log.debug("%s %s", self.address_string(), fmt % args)

        def _send(self, status: int, body: dict):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _authorized(self) -> bool:
            if not token:
                return True
            got = self.headers.get("authorization", "")
            return hmac.compare_digest(got, f"Bearer {token}")

        def do_GET(self):
            if self.path == "/health":
                return self._send(200, {"ok": True, "backend": backend.name, "degraded": backend.error is not None, "error": backend.error})
            if self.path == "/version":
                return self._send(200, {"version": __version__, "model_version": backend.model_version, "backend": backend.name})
            if self.path == "/v1/memory":
                if not self._authorized():
                    return self._send(401, {"error": "bad or missing token"})
                return self._send(200, backend.memory.stats())
            self._send(404, {"error": "not found"})

        def do_DELETE(self):
            if self.path != "/v1/memory":
                return self._send(404, {"error": "not found"})
            if not self._authorized():
                return self._send(401, {"error": "bad or missing token"})
            self._send(200, {"ok": True, "forgot": backend.memory.clear()})

        def do_POST(self):
            if self.path not in ("/v1/judge", "/v1/feedback"):
                return self._send(404, {"error": "not found"})
            if not self._authorized():
                return self._send(401, {"error": "bad or missing token"})
            try:
                length = int(self.headers.get("content-length", "0"))
            except ValueError:
                return self._send(400, {"error": "bad content-length"})
            if length <= 0 or length > MAX_BODY:
                return self._send(413 if length > MAX_BODY else 400, {"error": "body missing or too large"})
            try:
                data = json.loads(self.rfile.read(length))
                req = JudgeRequest.from_json(data)
            except (ValueError, json.JSONDecodeError, AttributeError) as e:
                return self._send(400, {"error": str(e)})
            if self.path == "/v1/feedback":
                if not backend.memory.enabled:
                    return self._send(200, {"ok": False, "reason": "learning is off on this server (--no-learn)"})
                try:
                    backend.memory.add(req, data.get("effort"), data.get("predicted"))
                except ValueError as e:
                    return self._send(400, {"error": str(e)})
                log.info("lesson: %s -> %s for %r", data.get("predicted"), data.get("effort"), req.next_message[:60])
                return self._send(200, {"ok": True, "lessons": len(backend.memory)})
            start = time.perf_counter()
            out = backend.judge(req, learn=data.get("learn", True) is not False)
            out["ms"] = round((time.perf_counter() - start) * 1000, 2)
            out["model_version"] = backend.model_version
            out["backend"] = backend.name
            self._send(200, out)

    return Handler


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def server_bind(self):
        # HTTPServer also looks up the host's full name here, which takes about 30 s on some Macs.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


def serve(host: str, port: int, model_dir: str | None, token: str | None = None, threads: int = 1,
          learn: bool = True, lessons: str | None = None) -> ThreadingHTTPServer:
    if host not in ("127.0.0.1", "::1", "localhost") and not token:
        raise SystemExit("refusing to listen beyond localhost without --token-file")
    backend = Backend(model_dir, threads=threads, memory=Memory(lessons, enabled=learn))
    httpd = Server((host, port), make_handler(backend, token))
    log.info("autoshift-judge %s on http://%s:%d (%s, %s)", __version__, host, port, backend.name,
             f"{len(backend.memory)} lessons" if learn else "learning off")
    return httpd
