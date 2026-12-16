"""What you taught the judge: every time you change an effort it picked, the prompt and your choice are kept here.

Two uses:
- at once: a new prompt that looks like one you corrected leans toward the effort you chose (nearest neighbours over
  hashed word and character features; no model, no GPU, microseconds);
- later: the file is a set of labeled training rows (label_source "user"), so the next fine-tune learns it for good:
  python training/train.py --data data/labeled.jsonl ~/.local/share/autoshift/lessons.jsonl

Stored as JSONL under ~/.local/share/autoshift/ (or $AUTOSHIFT_LESSONS). Nothing leaves the machine.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
from collections import Counter
from pathlib import Path

from .features import EFFORTS, JudgeRequest

DIM = 1 << 15
MIN_SIM = 0.55      # below this a lesson is not "like" the prompt
STRONG_SIM = 0.9    # near-identical: your choice dominates
MAX_ITEMS = 5000    # oldest lessons drop out of recall past this (the file keeps them all for training)
_WORD = re.compile(r"[a-z0-9_./-]+")


def default_path() -> Path:
    env = os.environ.get("AUTOSHIFT_LESSONS")
    if env:
        return Path(env).expanduser()
    base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
    return base / "autoshift" / "lessons.jsonl"


def _h(feature: str) -> int:
    return int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=4).digest(), "little") % DIM


def vectorize(message: str, context: str = "") -> dict[int, float]:
    """Sparse unit vector: message words and word pairs, message character 4-grams, and (weaker) the context's end.

    The context counts so that a short follow-up ("go", "yes") is only "like" a lesson given in a similar spot.
    """
    v: Counter[int] = Counter()
    msg = message.lower()
    words = _WORD.findall(msg)
    for w in words:
        v[_h("w:" + w)] += 1.0
    for a, b in zip(words, words[1:]):
        v[_h(f"b:{a} {b}")] += 1.0
    squashed = " ".join(words)
    for i in range(max(0, len(squashed) - 3)):
        v[_h("c:" + squashed[i:i + 4])] += 0.25
    ctx_words = _WORD.findall(context.lower()[-300:])
    short = len(words) <= 3
    for w in ctx_words:
        v[_h("x:" + w)] += 0.6 if short else 0.15
    norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
    return {k: x / norm for k, x in v.items()}


def cosine(a: dict[int, float], b: dict[int, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(x * b.get(k, 0.0) for k, x in a.items())


class Memory:
    """Lessons on disk plus their vectors in memory. Thread-safe; never raises on recall."""

    def __init__(self, path: str | Path | None = None, enabled: bool = True):
        self.path = Path(path) if path else default_path()
        self.enabled = enabled
        self._lock = threading.Lock()
        self._items: list[tuple[dict[int, float], dict]] = []
        if enabled:
            self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        for line in self.path.read_text(errors="replace").splitlines()[-MAX_ITEMS:]:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("effort") in EFFORTS and isinstance(row.get("next_message"), str):
                self._items.append((vectorize(row["next_message"], row.get("recent_conversation") or ""), row))

    def __len__(self) -> int:
        return len(self._items)

    def add(self, req: JudgeRequest, effort: str, predicted: str | None = None) -> dict:
        if effort not in EFFORTS:
            raise ValueError(f"effort must be one of {EFFORTS}")
        row = {
            "next_message": req.next_message,
            "recent_conversation": req.recent_conversation[-1200:],
            "current_model": req.current_model,
            "current_effort": req.current_effort,
            "effort": effort,
            "predicted": predicted if predicted in EFFORTS else None,
            "label_source": "user",
            "source": "lesson",
            "at": int(time.time()),
        }
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            os.chmod(self.path, 0o600)
            self._items.append((vectorize(req.next_message, req.recent_conversation), row))
            del self._items[:-MAX_ITEMS]
        return row

    def nearest(self, req: JudgeRequest, k: int = 5) -> list[tuple[float, dict]]:
        q = vectorize(req.next_message, req.recent_conversation)
        with self._lock:
            scored = [(cosine(q, vec), row) for vec, row in self._items]
        scored = [s for s in scored if s[0] >= MIN_SIM]
        scored.sort(key=lambda s: (-s[0], -s[1].get("at", 0)))
        return scored[:k]

    def apply(self, req: JudgeRequest, verdict: dict) -> dict:
        """Lean the verdict toward the efforts you chose for similar prompts. Returns the verdict unchanged if none."""
        if not self.enabled or not self._items:
            return verdict
        try:
            near = self.nearest(req)
        except Exception:
            return verdict
        if not near:
            return verdict
        weights = {e: 0.0 for e in EFFORTS}
        for sim, row in near:
            weights[row["effort"]] += sim * sim
        total = sum(weights.values())
        taught = {e: w / total for e, w in weights.items()}
        top = near[0][0]
        alpha = 0.85 if top >= STRONG_SIM else 0.65 * top
        probs = verdict.get("effort_probs") or {e: (1.0 if e == verdict["effort"] else 0.0) for e in EFFORTS}
        mixed = {e: round((1 - alpha) * probs.get(e, 0.0) + alpha * taught[e], 4) for e in EFFORTS}
        effort = max(EFFORTS, key=lambda e: mixed[e])
        snippet = near[0][1]["next_message"].strip().replace("\n", " ")
        snippet = snippet if len(snippet) <= 40 else snippet[:39] + "…"
        out = dict(verdict)
        out.pop("defer", None)  # your own past pick settles it
        out.update(effort=effort, effort_probs=mixed, sure=mixed[effort],
                   why=f"like your pick on “{snippet}”", learned={"lessons": len(near), "similarity": round(top, 3)})
        return out

    def clear(self) -> int:
        with self._lock:
            n = len(self._items)
            self._items.clear()
            if self.path.exists():
                self.path.unlink()
        return n

    def stats(self) -> dict:
        with self._lock:
            rows = [r for _, r in self._items]
        return {
            "enabled": self.enabled,
            "path": str(self.path),
            "lessons": len(rows),
            "by_effort": dict(Counter(r["effort"] for r in rows)),
            "recent": [{"message": r["next_message"][:80], "effort": r["effort"], "predicted": r.get("predicted")}
                       for r in rows[-10:]],
        }
