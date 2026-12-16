"""Label your own Claude Code prompts by what they turned out to need, not by what a teacher LLM guessed.

For every prompt in ~/.claude/projects/*/*.jsonl the script measures the turn that followed: tool calls, output tokens,
and whether your next message was a correction ("no, that's wrong", "still failing"). The work score
log1p(tool calls) + log1p(output tokens / 1000) is mapped to low..max by quantiles, so the levels keep the same mix as
the teacher labels in --ref. A correction moves the label up one level. Your own effort changes from lessons.jsonl
override everything (label_source "user").

About 20 % of sessions are marked split "test" and never trained on: that is the outcome test set.

    python training/outcome_labels.py --ref data/labeled.jsonl
    python training/evaluate.py ~/.local/share/autoshift/outcome.jsonl --model-dir runs/final/onnx --split test

The output holds your prompts: keep it out of git (the default path is outside the repo).
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import os
import re
from collections import Counter
from pathlib import Path

from common import EFFORTS, LEVEL, make_id, read_jsonl, write_jsonl
from import_transcripts import SKIP_PREFIXES, is_tool_result, text_of

CORRECTION = re.compile(
    r"^(no\b|nope\b|wrong\b)|\b(that'?s (not|wrong)|not what i|doesn'?t work|didn'?t work|still (fail|broken|wrong|not)"
    r"|try again|you (missed|forgot|broke)|it'?s broken)", re.I)


def is_prompt(role: str, content, text: str) -> bool:
    return (role == "user" and not is_tool_result(content) and bool(text)
            and not text.startswith(SKIP_PREFIXES) and not text.startswith("/"))


def turns_from(path: Path, context_turns: int = 4):
    """Yield one dict per real prompt with the stats of the work that answered it."""
    history: list[tuple[str, str]] = []
    cur = None
    for line in path.open(encoding="utf-8", errors="replace"):
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("isSidechain") or ev.get("isMeta"):
            continue
        if ev.get("type") == "system" and ev.get("subtype") == "turn_duration" and cur:
            cur["duration_ms"] = ev.get("durationMs")
            continue
        msg = ev.get("message") or {}
        role = msg.get("role") or ev.get("type")
        if role not in ("user", "assistant"):
            continue
        content = msg.get("content")
        text = text_of(content).strip()
        if is_prompt(role, content, text):
            if cur:
                cur["next_message"] = text
                yield cur
            cur = {"prompt": text, "uuid": ev.get("uuid"), "session": path.stem, "file": str(path), "tools": 0,
                   "out_tokens": {}, "effort_used": None, "next_message": None,
                   "context": "\n".join(f"{r}: {t[:600]}" for r, t in history[-context_turns:])}
        elif role == "assistant" and cur:
            cur["tools"] += sum(1 for b in content or [] if isinstance(b, dict) and b.get("type") == "tool_use")
            # One API message is logged as several events that repeat its usage; count each message id once.
            mid = msg.get("id") or ev.get("uuid")
            out = (msg.get("usage") or {}).get("output_tokens") or 0
            cur["out_tokens"][mid] = max(cur["out_tokens"].get(mid, 0), out)
            cur["effort_used"] = ev.get("effort") or cur["effort_used"]
        if text and not (role == "user" and is_tool_result(content)):
            history.append((role, text))
    if cur:
        yield cur


def work_score(t: dict) -> float:
    # shortcut: output tokens also grow with the effort Claude ran at, so the score leans toward the old pick;
    # upgrade to a per-effort normalised score once there are enough turns at every level.
    return math.log1p(t["tools"]) + math.log1p(sum(t["out_tokens"].values()) / 1000)


def cut_points(scores: list[float], ref: Counter) -> list[float]:
    """Score thresholds that give the levels the same shares as the reference labels."""
    total, acc, cuts = sum(ref.values()), 0, []
    s = sorted(scores)
    for e in EFFORTS[:-1]:
        acc += ref.get(e, 0)
        cuts.append(s[min(len(s) - 1, int(len(s) * acc / total))])
    return cuts


def label(t: dict, cuts: list[float]) -> int:
    lvl = bisect.bisect_right(cuts, work_score(t))
    if t["next_message"] and CORRECTION.search(t["next_message"][:200]):
        lvl += 1
    return min(lvl, len(EFFORTS) - 1)


def split_of(group: str, test: float) -> str | None:
    h = int(hashlib.sha1(group.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if h < test else None  # None: assign_splits puts it in train or val


def row(t: dict, effort: str, source: str, test: float) -> dict:
    return {
        "id": make_id("outcome", t["file"], t["uuid"] or "", t["prompt"]),
        "next_message": t["prompt"][:4000],
        "recent_conversation": t["context"],
        "current_model": None,
        "current_effort": None,
        "effort": effort,
        "label_source": source,
        "source": "transcript",
        "group": t["session"],
        "split": split_of(t["session"], test),
        "outcome": {"tools": t["tools"], "out_tokens": sum(t["out_tokens"].values()), "replies": len(t["out_tokens"]),
                    "effort_used": t["effort_used"], "duration_ms": t.get("duration_ms")},
    }


def main():
    data_home = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "autoshift"
    ap = argparse.ArgumentParser()
    ap.add_argument("--projects", default=str(Path.home() / ".claude/projects"))
    ap.add_argument("--ref", default="data/labeled.jsonl", help="teacher labels whose level mix the outcome labels keep")
    ap.add_argument("--lessons", default=str(data_home / "lessons.jsonl"))
    ap.add_argument("--out", default=str(data_home / "outcome.jsonl"))
    ap.add_argument("--test", type=float, default=0.2, help="share of sessions held out as the outcome test set")
    ap.add_argument("--min-assistant", type=int, default=1, help="drop turns with fewer replies (interrupted)")
    a = ap.parse_args()

    turns = [t for p in sorted(Path(a.projects).expanduser().glob("*/*.jsonl")) for t in turns_from(p)
             if len(t["out_tokens"]) >= a.min_assistant
             and not (t["next_message"] or "").startswith("[Request interrupted")]
    if not turns:
        raise SystemExit("no transcript turns found")
    ref = Counter(r["effort"] for r in read_jsonl(a.ref) if r.get("effort") in LEVEL)
    cuts = cut_points([work_score(t) for t in turns], ref)
    rows = [row(t, EFFORTS[label(t, cuts)], "outcome", a.test) for t in turns]

    lp = Path(a.lessons).expanduser()
    if lp.exists():
        for r in read_jsonl(lp):
            if r.get("effort") in LEVEL and isinstance(r.get("next_message"), str):
                t = {"prompt": r["next_message"], "context": r.get("recent_conversation") or "", "file": "lessons",
                     "uuid": str(r.get("at") or ""), "session": "lessons", "tools": 0, "out_tokens": {},
                     "effort_used": r.get("current_effort")}
                rows.append(row(t, r["effort"], "user", 0.0))  # your own picks: always train, never test

    n = write_jsonl(a.out, rows)
    mix = Counter(r["effort"] for r in rows)
    print(f"wrote {n} rows to {a.out}: " + " ".join(f"{e} {mix[e]}" for e in EFFORTS)
          + f"; test {sum(r['split'] == 'test' for r in rows)}; user {sum(r['label_source'] == 'user' for r in rows)}")
    print("score cut points:", " ".join(f"{c:.2f}" for c in cuts))


if __name__ == "__main__":
    main()
