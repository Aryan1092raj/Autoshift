"""Import your own Claude Code chats as unlabeled (or weakly labeled) examples. Opt-in; runs locally.

Reads ~/.claude/projects/**/*.jsonl. Each user prompt becomes one example with the conversation before it as context.
If autoshift logged its verdicts (verdicts.jsonl) and you overrode the effort, that override becomes a 'user'
label, the strongest signal there is about what you want.

    python training/import_transcripts.py --out ~/.local/share/autoshift/transcripts.jsonl

The output holds your prompts: keep it out of git (the default path is outside the repo).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from common import make_id, write_jsonl

SKIP_PREFIXES = ("<command-", "<local-command", "<system-reminder", "Caveat:", "[Request interrupted")


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
    return ""


def is_tool_result(content) -> bool:
    return isinstance(content, list) and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content)


def examples_from(path: Path, context_turns: int = 4):
    turns: list[tuple[str, str]] = []
    for line in path.open(encoding="utf-8", errors="replace"):
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        msg = ev.get("message") or {}
        role = msg.get("role") or ev.get("type")
        content = msg.get("content")
        if role not in ("user", "assistant") or ev.get("isSidechain") or ev.get("isMeta"):
            continue
        if role == "user" and is_tool_result(content):
            continue
        text = text_of(content).strip()
        if not text:
            continue
        if role == "user" and not text.startswith(SKIP_PREFIXES) and not text.startswith("/"):
            ctx = "\n".join(f"{r}: {t[:600]}" for r, t in turns[-context_turns:])
            yield {
                "id": make_id("transcript", str(path), ev.get("uuid", ""), text),
                "next_message": text[:4000],
                "recent_conversation": ctx,
                "current_model": None,
                "current_effort": None,
                "source": "transcript",
                "group": path.stem,
                "uuid": ev.get("uuid"),
            }
        turns.append((role, text))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--projects", default=str(Path.home() / ".claude/projects"))
    data_home = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "autoshift"
    ap.add_argument("--out", default=str(data_home / "transcripts.jsonl"))
    ap.add_argument("--verdicts", default=str(data_home / "verdicts.jsonl"), help="autoshift's own log, if any")
    a = ap.parse_args()

    overrides = {}
    vp = Path(a.verdicts)
    if vp.exists():
        for line in vp.open():
            try:
                v = json.loads(line)
            except json.JSONDecodeError:
                continue
            if v.get("overridden") and v.get("final_effort") and v.get("prompt_uuid"):
                overrides[v["prompt_uuid"]] = v["final_effort"]

    rows = []
    for p in sorted(Path(a.projects).expanduser().glob("**/*.jsonl")):
        for r in examples_from(p):
            if r.get("uuid") in overrides:
                r["effort"] = overrides[r["uuid"]]
                r["label_source"] = "user"
            rows.append(r)
    n = write_jsonl(a.out, rows)
    print(f"wrote {n} examples ({sum('effort' in r for r in rows)} with your own effort pick) to {a.out}")


if __name__ == "__main__":
    main()
