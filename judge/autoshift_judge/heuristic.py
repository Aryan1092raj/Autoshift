"""A rule-based judge with no dependencies.

Used before a trained model exists, and as the fallback when the model files are missing. It is deliberately
cautious: when it has no strong signal it returns low sureness, so the mod keeps the current effort or asks Haiku.
"""

from __future__ import annotations

import re

from .features import EFFORTS, JudgeRequest

_LEVEL = {"low": 0, "medium": 1, "high": 2, "xhigh": 3, "max": 4}

_NAMED = re.compile(
    r"\b(low|medium|high|xhigh|x-high|max|maximum)\s+effort\b|\beffort\s*(?:[:=]|to|at)?\s*(low|medium|high|xhigh|max)\b",
    re.I,
)
_NEGATION = re.compile(r"\b(not|no|don'?t|never|without|instead of)\b", re.I)

# (pattern, effort, weight). Checked in order; scores add up per level.
_RULES: list[tuple[re.Pattern[str], str, float]] = [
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

_FOLLOW_UP = re.compile(r"^\s*(go|ok(ay)?|yes|yep|sure|continue|do it|proceed|y|k)\s*[.!]?\s*$", re.I)


def _probs(scores: dict[str, float]) -> dict[str, float]:
    total = sum(scores.values())
    return {e: scores[e] / total for e in EFFORTS}


def judge(req: JudgeRequest) -> dict:
    msg = req.next_message.strip()
    current = req.current_effort or "medium"

    for m in _NAMED.finditer(msg):
        if _NEGATION.search(msg[max(0, m.start() - 20) : m.start()]):
            continue
        word = (m.group(1) or m.group(2)).lower().replace("x-high", "xhigh").replace("maximum", "max")
        return _answer({e: (0.96 if e == word else 0.01) for e in EFFORTS}, "named in the message")

    # A bare "go" between steps keeps the effort; after a question it starts new work, so stay unsure then.
    ends_on_question = "?" in req.recent_conversation[-400:]
    if _FOLLOW_UP.match(msg) and not ends_on_question:
        return _answer({e: (0.8 if e == current else 0.05) for e in EFFORTS}, "short follow-up keeps the effort")

    scores = {e: 0.2 for e in EFFORTS}
    hits = []
    for pattern, effort, weight in _RULES:
        if pattern.search(msg):
            scores[effort] += weight
            hits.append(effort)

    # Length is weak evidence of scope: long, multi-part asks lean higher.
    words = len(msg.split())
    if words > 120:
        scores["high"] += 1.0
    elif words > 40:
        scores["medium"] += 0.6
    elif words <= 6 and not hits:
        scores["low"] += 0.6
    if msg.count("\n- ") + msg.count("\n1.") >= 3:
        scores["high"] += 0.8

    if not hits:
        # No signal: lean on the current effort and stay below the mod's 0.5 sureness bar.
        scores[current] += 0.5
    return _answer(_probs(scores), "rules: " + (", ".join(sorted(set(hits))) or "no strong signal"))


def _answer(probs: dict[str, float], why: str) -> dict:
    effort = max(EFFORTS, key=lambda e: (probs[e], -_LEVEL[e]))
    return {"effort": effort, "effort_probs": {e: round(p, 4) for e, p in probs.items()}, "sure": round(probs[effort], 4), "why": why}
