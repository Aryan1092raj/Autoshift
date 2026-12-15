"""Input text for the effort model. Training and serving must build it the same way, so both import this module."""

from __future__ import annotations

from dataclasses import dataclass

EFFORTS = ("low", "medium", "high", "xhigh", "max")

# Characters, not tokens: cheap to apply before tokenizing. The tokenizer still truncates to max_length.
CONTEXT_CHARS = 1200
MESSAGE_CHARS = 4000


@dataclass(frozen=True)
class JudgeRequest:
    next_message: str
    recent_conversation: str = ""
    current_model: str | None = None
    current_effort: str | None = None

    @staticmethod
    def from_json(data: dict) -> "JudgeRequest":
        msg = data.get("next_message")
        if not isinstance(msg, str) or not msg.strip():
            raise ValueError("next_message must be a non-empty string")
        ctx = data.get("recent_conversation") or ""
        model = data.get("current_model")
        effort = data.get("current_effort")
        return JudgeRequest(
            next_message=msg[:MESSAGE_CHARS],
            recent_conversation=ctx if isinstance(ctx, str) else "",
            current_model=model if isinstance(model, str) else None,
            current_effort=effort if effort in EFFORTS else None,
        )


def context_tail(context: str, limit: int = CONTEXT_CHARS) -> str:
    """The end of the recent conversation: the last assistant reply matters most (did it ask a question?)."""
    context = context.strip()
    return context if len(context) <= limit else "…" + context[-limit:]


def build_text(req: JudgeRequest) -> tuple[str, str]:
    """(first, second) segment for a pair-encoding tokenizer: state + context, then the message.

    The message goes second so truncation strategy 'only_first' cuts context, never the message.
    """
    head = f"model={req.current_model or 'none'} effort={req.current_effort or 'none'}"
    ctx = context_tail(req.recent_conversation)
    first = f"{head}\n{ctx}" if ctx else head
    return first, req.next_message
