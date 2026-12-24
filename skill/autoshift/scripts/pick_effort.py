"""Recommend a reasoning effort for a task read from standard input. Prints JSON.

Standard library only. Opens no files and makes no network calls.
"""

from __future__ import annotations

import argparse
import json
import re
import sys

EFFORTS = ("low", "medium", "high", "xhigh", "max")
CONFIDENT = 0.5
MESSAGE_CHARS = 4000

NAMED = re.compile(
    r"\b(low|medium|high|xhigh|x-high|max|maximum)\s+effort\b|\beffort\s*(?:[:=]|to|at)?\s*(low|medium|high|xhigh|max)\b",
    re.I,
)
NEGATION = re.compile(r"\b(not|no|don'?t|never|without|instead of)\b", re.I)

# (pattern, effort, weight). Weights add up per level.
RULES = [
    (re.compile(r"\b(ultrathink|think (really )?hard|be thorough|deep dive)\b", re.I), "xhigh", 3.0),
    (re.compile(r"\b(quick question|briefly|one[- ]liner|tl;?dr)\b", re.I), "low", 2.5),
    (re.compile(r"\b(whole|entire|all of the|every) (repo|codebase|project|drive|folder|file)s?\b", re.I), "xhigh", 2.0),
    (re.compile(r"\b(architect(ure)?|redesign|migrat(e|ion)|rewrite|refactor)\b", re.I), "high", 1.5),
    (re.compile(r"\b(race condition|deadlock|memory leak|flaky|intermittent|segfault|heisenbug)\b", re.I), "high", 2.0),
    (re.compile(r"\b(debug|investigate|root cause|why (does|is|did)|figure out)\b", re.I), "high", 1.0),
    (re.compile(r"\b(implement|build|add (a|an|the)? ?feature|write tests?|set up|integrate)\b", re.I), "medium", 1.0),
    (re.compile(r"\b(fix|bug|error|failing|broken)\b", re.I), "medium", 0.8),
    (re.compile(r"\b(rename|typo|format|bump|lint|comment)\b", re.I), "low", 1.2),
    (re.compile(r"^\s*(what|who|when|where|which|is|are|does|can) [^?]{0,80}\?\s*$", re.I), "low", 1.5),
    (re.compile(r"\b(explain|what does|meaning of|define)\b", re.I), "low", 1.0),
    (re.compile(r"\b(thanks|thank you|cool|nice|great)\b[.!]*\s*$", re.I), "low", 2.0),
]
FOLLOW_UP = re.compile(r"^\s*(go|ok(ay)?|yes|yep|sure|continue|do it|proceed|y|k)\s*[.!]?\s*$", re.I)


def pick(task: str, current: str = "medium", after_question: bool = False) -> dict:
    task = task[:MESSAGE_CHARS].strip()

    for m in NAMED.finditer(task):
        if NEGATION.search(task[max(0, m.start() - 20) : m.start()]):
            continue
        word = (m.group(1) or m.group(2)).lower().replace("x-high", "xhigh").replace("maximum", "max")
        return answer({e: (0.96 if e == word else 0.01) for e in EFFORTS}, "named in the task")

    if FOLLOW_UP.match(task) and not after_question:
        return answer({e: (0.8 if e == current else 0.05) for e in EFFORTS}, "short follow-up keeps the effort")

    scores = {e: 0.2 for e in EFFORTS}
    hits = set()
    for pattern, effort, weight in RULES:
        if pattern.search(task):
            scores[effort] += weight
            hits.add(effort)

    # Length is weak evidence of scope.
    words = len(task.split())
    if words > 120:
        scores["high"] += 1.0
    elif words > 40:
        scores["medium"] += 0.6
    elif words <= 6 and not hits:
        scores["low"] += 0.6
    if task.count("\n- ") + task.count("\n1.") >= 3:
        scores["high"] += 0.8
    if not hits:
        scores[current] += 0.5

    total = sum(scores.values())
    why = "wording suggests: " + ", ".join(e for e in EFFORTS if e in hits) if hits else "no strong signal"
    return answer({e: s / total for e, s in scores.items()}, why)


def answer(probs: dict[str, float], why: str) -> dict:
    effort = max(EFFORTS, key=probs.__getitem__)  # a tie goes to the lower level
    sure = round(probs[effort], 4)
    return {"effort": effort, "sure": sure, "confident": sure >= CONFIDENT, "why": why}


def main() -> None:
    ap = argparse.ArgumentParser(description="Recommend a reasoning effort for the task on standard input.")
    ap.add_argument("--current", choices=EFFORTS, default="medium", help="effort in use now")
    ap.add_argument("--after-question", action="store_true", help="the task replies to a question from the agent")
    ap.add_argument("--steps", action="store_true", help="treat each non-empty line as its own task")
    a = ap.parse_args()

    text = sys.stdin.read()
    if not text.strip():
        ap.error("no task on standard input")
    if a.steps:
        steps = [line.strip() for line in text.splitlines() if line.strip()]
        result = [{"step": s, **pick(s, a.current, a.after_question)} for s in steps]
    else:
        result = pick(text, a.current, a.after_question)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
