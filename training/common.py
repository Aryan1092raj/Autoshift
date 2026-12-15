"""Shared helpers for the training scripts: JSONL io, ids, splits. The judge's feature builder is imported from the
judge package so training and serving build the model input the same way."""

from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Iterable, Iterator

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "judge"))

from autoshift_judge.features import EFFORTS, JudgeRequest, build_text  # noqa: E402,F401

LEVEL = {e: i for i, e in enumerate(EFFORTS)}


def read_jsonl(path: str | Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def make_id(*parts: str) -> str:
    return hashlib.sha1("\x1f".join(parts).encode()).hexdigest()[:16]


def assign_splits(rows: list[dict], val: float = 0.1, test: float = 0.1, seed: int = 13,
                  fold: int | None = None, folds: int = 0) -> list[dict]:
    """Split by group (conversation), never by row, so one chat never sits in two splits. Rows that already carry a
    split (e.g. a hand-made gold set marked test) keep it. With folds, the test groups stay the same and val is fold
    `fold` of the remaining groups (k-fold cross-validation)."""
    groups = sorted({r.get("group") or r["id"] for r in rows if not r.get("split")})
    rng = random.Random(seed)
    rng.shuffle(groups)
    n_test, n_val = int(len(groups) * test), int(len(groups) * val)
    which = {g: "test" for g in groups[:n_test]}
    if folds:
        which.update({g: "val" for i, g in enumerate(groups[n_test:]) if i % folds == fold})
    else:
        which.update({g: "val" for g in groups[n_test : n_test + n_val]})
    for r in rows:
        if not r.get("split"):
            r["split"] = which.get(r.get("group") or r["id"], "train")
    return rows


def to_request(r: dict) -> JudgeRequest:
    return JudgeRequest(
        next_message=r["next_message"],
        recent_conversation=r.get("recent_conversation") or "",
        current_model=r.get("current_model"),
        current_effort=r.get("current_effort"),
    )


def soft_label(r: dict) -> list[float]:
    """Teacher probabilities when present, else a smoothed one-hot of the hard label."""
    p = r.get("effort_probs")
    if p:
        v = [max(float(p.get(e, 0.0)), 0.0) for e in EFFORTS]
        s = sum(v)
        if s > 0:
            return [x / s for x in v]
    i = LEVEL[r["effort"]]
    return [0.9 if j == i else 0.1 / (len(EFFORTS) - 1) for j in range(len(EFFORTS))]
