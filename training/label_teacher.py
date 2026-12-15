"""Label prompts with an effort level using Claude as the teacher.

Each prompt gets soft probabilities over low..max plus the argmax and a short reason, via structured outputs (the
reply is guaranteed to match the JSON schema). Default path is the Message Batches API (50% price, results within
24 h, usually < 1 h). The rubric sits in a cached system block, so it is paid for once per cache lifetime.

    ant auth login            # or set ANTHROPIC_API_KEY
    bash -ic 'python training/label_teacher.py data/prompts.jsonl data/labeled.jsonl \
        --opencode agentrouter-gemini/gemini-4-neon'

--opencode labels through `opencode run` with any model opencode is set up for, in batches of --batch prompts, with
no Anthropic API credit; --max-usd does not apply. bash -ic loads the provider key from ~/.bashrc.
--chat labels through any OpenAI-compatible endpoint. Point --key-env at one env var, or several comma-separated
ones: each batch takes the least recently used key, and a 429 puts that key in cooldown instead of stalling the run.
    python training/label_teacher.py data/prompts.jsonl data/labeled.jsonl --limit 200 --sync   # try a few first
    python training/label_teacher.py data/prompts.jsonl data/labeled.jsonl --max-usd 40         # then the batch

Already-labeled ids in the output file are skipped, so a stopped run resumes. Nothing is sent before the cost
estimate is printed and is under --max-usd.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

from common import EFFORTS, read_jsonl

# $ per 1M tokens (input, output), standard API rates. Batch is half of this.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}
# Rough output per item: thinking at the chosen effort + ~80 tokens of JSON. Checked against real usage at the end.
EST_OUTPUT_TOKENS = {"low": 300, "medium": 700, "high": 1500}

# The rubric is adapted from effortless (MIT, HeyCubit), the task text it sends to its Jev judge.
RUBRIC = """You label messages sent to an agentic coding assistant (Claude Code) with the reasoning effort the
assistant should use to answer them well at the lowest cost. The assistant reads files, runs tools and edits things,
not only code.

Levels:
- low: quick answer, no tools or a couple of trivial ones, no planning (questions answerable from knowledge,
  renames, typos, one-line changes, thanks/closing remarks).
- medium: normal work: a few tool calls or edits in one area (a contained bug fix, a small feature, a test).
- high: hard or large multi-step job: many tool calls, mistakes are costly (refactors across files, migrations,
  tricky bugs, design + implementation).
- xhigh: very hard: a long investigation (intermittent/concurrency bugs, performance regressions with unknown
  cause, whole-codebase audits, architecture work).
- max: the hardest research-level work, where correctness matters far more than cost.

Rules:
- Judge the scope and amount of work, not the length of the message or whether it is code.
  "go through my whole drive and clean it up" is a big tool-heavy job.
- Effort is relative to current_model: a stronger model needs less for the same job. Opus at medium does about what
  Sonnet does at high, so for one task pick one step lower on Opus than on Sonnet. Fable is stronger still; Haiku
  weaker.
- A short follow-up ("yes", "go", "ok", in any language) between steps keeps current_effort.
- When the message answers a question in the assistant's last reply, judge only the work that answer starts:
  yes/no to one small action, or picking a value for one setting, is low; picking which way to build something
  starts that build, so judge the build; approving a whole plan takes the effort of that plan.
- Pushing back on or adding to a plan under discussion continues that work: keep its effort, never low.
- "think hard", "ultrathink" or "be thorough" means at least high; "quick question" means low.
- A level the user names ("max effort", "effort: high") is that level, unless negated ("don't use max effort").
- Messages may be in Hindi, Hinglish or other languages: judge them the same way.

Give a probability for every level (they must sum to 1; spread mass when two levels are plausible), the single
best level, and a reason of at most 15 words."""

SCHEMA = {
    "type": "object",
    "properties": {
        "probabilities": {
            "type": "object",
            "properties": {e: {"type": "number"} for e in EFFORTS},
            "required": list(EFFORTS),
            "additionalProperties": False,
        },
        "effort": {"type": "string", "enum": list(EFFORTS)},
        "reason": {"type": "string"},
    },
    "required": ["probabilities", "effort", "reason"],
    "additionalProperties": False,
}


def user_text(r: dict) -> str:
    return (
        f"current_model: {r.get('current_model') or 'unknown'}\n"
        f"current_effort: {r.get('current_effort') or 'unknown'}\n"
        f"recent_conversation:\n{(r.get('recent_conversation') or '(none)')[-2000:]}\n\n"
        f"next_message:\n{r['next_message'][:4000]}"
    )


def params(r: dict, model: str, effort: str) -> dict:
    return dict(
        model=model,
        # Thinking is on (and counts toward max_tokens) on current models; leave room for it.
        max_tokens=4000,
        system=[{"type": "text", "text": RUBRIC, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": user_text(r)}],
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA}},
    )


def parse_label(r: dict, message, model: str) -> dict | None:
    if message.stop_reason == "refusal":
        return None
    return label_from_text(r, next((b.text for b in message.content if b.type == "text"), ""), model)


def label_from_text(r: dict, text: str, model: str) -> dict | None:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    probs = {e: max(float(data["probabilities"].get(e, 0.0)), 0.0) for e in EFFORTS}
    total = sum(probs.values()) or 1.0
    probs = {e: round(p / total, 4) for e, p in probs.items()}
    out = dict(r)
    out.update(effort=max(EFFORTS, key=lambda e: probs[e]), effort_probs=probs, teacher_effort=data["effort"],
               teacher_reason=data["reason"][:200], label_source="teacher", teacher_model=model)
    return out


def estimate_usd(rows: list[dict], model: str, effort: str, batch: bool) -> float:
    pin, pout = PRICES.get(model, PRICES["claude-opus-5-5"])
    in_tok = sum(len(user_text(r)) / 3.5 for r in rows) + len(rows) * 60  # rubric mostly read from cache
    rubric_tok = len(RUBRIC) / 3.5
    out_tok = len(rows) * EST_OUTPUT_TOKENS.get(effort, 1500)
    usd = (in_tok * pin + out_tok * pout) / 1e6 + rubric_tok * pin * 1.25 / 1e6
    return usd * (0.5 if batch else 1.0)


def actual_usd(usages: list, model: str, batch: bool) -> float:
    pin, pout = PRICES.get(model, PRICES["claude-opus-5-5"])
    usd = 0.0
    for u in usages:
        usd += (u.input_tokens * pin + (u.cache_creation_input_tokens or 0) * pin * 1.25
                + (u.cache_read_input_tokens or 0) * pin * 0.1 + u.output_tokens * pout) / 1e6
    return usd * (0.5 if batch else 1.0)


def append(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def run_sync(client, todo, out, model, effort):
    usages, done, failed = [], 0, 0
    for r in todo:
        try:
            # Server-side fallback: if a safety classifier declines, the API retries on a fallback model in the same call.
            msg = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                                              **params(r, model, effort))
        except anthropic.BadRequestError as e:
            print(f"  [{r['id']}] bad request: {e.message}")
            failed += 1
            continue
        except anthropic.APIStatusError as e:
            print(f"  [{r['id']}] API error {e.status_code}: {e.message}")
            failed += 1
            continue
        except anthropic.APIConnectionError:
            print(f"  [{r['id']}] network error, stopping (rerun to resume)")
            break
        usages.append(msg.usage)
        lab = parse_label(r, msg, model)
        if lab:
            append(out, [lab])
            done += 1
        else:
            failed += 1
    return usages, done, failed


def run_batch(client, todo, out, model, effort, poll):
    by_id = {r["id"]: r for r in todo}
    batch = client.messages.batches.create(requests=[
        Request(custom_id=r["id"], params=MessageCreateParamsNonStreaming(**params(r, model, effort))) for r in todo
    ])
    print(f"batch {batch.id} submitted ({len(todo)} requests); safe to Ctrl-C and rerun with --resume {batch.id}")
    return collect(client, batch.id, by_id, out, model, poll)


def collect(client, batch_id, by_id, out, model, poll):
    while True:
        b = client.messages.batches.retrieve(batch_id)
        if b.processing_status == "ended":
            break
        c = b.request_counts
        print(f"  {b.processing_status}: processing={c.processing} succeeded={c.succeeded} errored={c.errored}")
        time.sleep(poll)
    usages, labeled, failed = [], [], 0
    for res in client.messages.batches.results(batch_id):  # any order: key by custom_id
        r = by_id.get(res.custom_id)
        if r is None:
            continue
        if res.result.type != "succeeded":
            failed += 1
            continue
        usages.append(res.result.message.usage)
        lab = parse_label(r, res.result.message, model)
        if lab:
            labeled.append(lab)
        else:
            failed += 1
    append(out, labeled)
    return usages, len(labeled), failed


REPLY_FORMAT = ("Reply with only a JSON array, one object per item: "
                '{"id": "<id>", "probabilities": {"low": p, "medium": p, "high": p, "xhigh": p, "max": p}, '
                '"effort": "<level>", "reason": "<= 15 words"}')


def items_text(rows: list[dict]) -> str:
    return "\n\n".join(f"### item {r['id']}\n{user_text(r)}" for r in rows)


def json_objects(text: str) -> list[dict]:
    """Every complete top-level object in the text, so a reply cut off at the token cap still yields labels."""
    dec, out, i = json.JSONDecoder(), [], 0
    while True:
        i = text.find("{", i)
        if i < 0:
            return out
        try:
            obj, end = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            i += 1
            continue
        out.append(obj)
        i = end


def labels_from_reply(text: str, rows: list[dict], model: str, error: str = "") -> list[dict]:
    m = re.search(r"\[.*\]", text, flags=re.S)
    try:
        replies = json.loads(m.group(0)) if m else []
    except json.JSONDecodeError:
        replies = []
    if not replies:
        replies = json_objects(text)  # truncated array: keep the items that did arrive
    if not replies:
        print(f"  batch at {rows[0]['id']}: no labels ({error or 'unparsable reply'})", flush=True)
    by_id = {r["id"]: r for r in rows}
    out = []
    for d in replies if isinstance(replies, list) else []:
        r = by_id.get(str(d.get("id"))) if isinstance(d, dict) else None
        lab = label_from_text(r, json.dumps(d), model) if r else None
        if lab:
            out.append(lab)
    return out


def opencode_batch(rows: list[dict], model: str, workdir: Path) -> list[dict]:
    """Label rows in one `opencode run` call; the items go in an attached file to stay under argv limits."""
    items = workdir / f"items-{rows[0]['id']}.txt"
    items.write_text(items_text(rows), encoding="utf-8")
    ask = (f"{RUBRIC}\n\nThe attached file has {len(rows)} items, each headed '### item <id>'. Label every item. "
           f"Do not use tools. {REPLY_FORMAT}")
    try:
        proc = subprocess.run(["opencode", "run", "--standalone", "--archived", "--format", "json", "-m", model,
                               "-f", str(items), ask], cwd=workdir, capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        print(f"  batch at {rows[0]['id']}: timed out", flush=True)
        return []
    finally:
        items.unlink(missing_ok=True)
    text, error = "", ""
    for line in proc.stdout.splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "text":
            text += ev["part"]["text"]
        elif ev.get("type") == "error":
            error = ev["error"].get("message", "error")
    return labels_from_reply(text, rows, model, error)


class KeyPool:
    """Several API keys, least-recently-used first. A key that answers 429 cools down instead of stalling the run."""

    def __init__(self, keys: list[str]):
        self.keys = list(keys)
        self.until = [0.0] * len(self.keys)  # monotonic time at which each key may be used again
        self.pick = [0.0] * len(self.keys)  # monotonic time each key was last handed out
        self.dead = [False] * len(self.keys)  # rejected for good (401/403): never handed out again
        self.lock = threading.Lock()

    def __len__(self) -> int:
        return len(self.keys)

    def alive(self) -> int:
        return sum(not d for d in self.dead)

    def next(self) -> tuple[int, str] | None:
        """Block until a live key is out of cooldown, then hand it out. None once every key is dead."""
        while True:
            with self.lock:
                now = time.monotonic()
                free = [k for k in range(len(self.keys)) if not self.dead[k] and self.until[k] <= now]
                if free:
                    k = min(free, key=lambda k: self.pick[k])
                    self.pick[k] = now
                    return k, self.keys[k]
                if all(self.dead):
                    return None
                wait = min(u for u, d in zip(self.until, self.dead) if not d) - now
            time.sleep(min(max(wait, 0.05), 30.0))  # capped so one dead key cannot stall a worker for long

    def cool(self, k: int, seconds: float):
        # Jitter keeps the keys from all coming back at the same instant and stampeding the API together.
        with self.lock:
            self.until[k] = max(self.until[k], time.monotonic() + seconds * (1.0 + random.random() * 0.15))

    def kill(self, k: int):
        with self.lock:
            self.dead[k] = True


def retry_after(headers, default: float) -> float:
    """Groq sends things like `7.66s`; only the number matters."""
    m = re.search(r"[0-9.]+", headers.get("retry-after") or "")
    return float(m.group(0)) if m else default


def chat_batch(rows: list[dict], base: str, model: str, pool: KeyPool) -> list[dict]:
    """Label rows in one OpenAI-compatible chat call (Groq, Gemini's /openai endpoint).

    A 429 puts that key in cooldown and the call retries on the next free key, so several keys finish more per minute.
    A key that is rejected outright (401/403) is dropped for the rest of the run.
    """
    body = json.dumps({"model": model, "temperature": 0, "max_completion_tokens": 8192,
                       # gpt-oss spends ~2/3 of its completion on reasoning; for a 5-way classification "low" is plenty.
                       **({"reasoning_effort": "low"} if "gpt-oss" in model else {}),
                       "messages": [
                           {"role": "system", "content": RUBRIC},
                           {"role": "user", "content": f"{len(rows)} items, each headed '### item <id>'. "
                                                       f"Label every item. {REPLY_FORMAT}\n\n{items_text(rows)}"}
                       ]}).encode()
    attempts = max(6, 4 * len(pool))
    for attempt in range(attempts):
        got = pool.next()
        if got is None:
            print("  no live keys left; stopping", flush=True)
            return []
        k, key = got
        req = urllib.request.Request(f"{base}/chat/completions", body,
                                     {"Content-Type": "application/json", "Authorization": f"Bearer {key}",
                                      "User-Agent": "autoshift-label-teacher/0.1"})
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                reply = json.load(resp)
            return labels_from_reply(reply["choices"][0]["message"].get("content") or "", rows, model)
        except urllib.error.HTTPError as e:
            try:
                detail = e.read()[:160]
            except OSError:  # the error body itself can time out
                detail = b""
            text = detail.decode(errors="replace")
            if e.code == 429:
                print(f"  key {k} ({key[:8]}…) at its limit ({text[:60]}); next key", flush=True)
                pool.cool(k, retry_after(e.headers, 60))
                continue
            if e.code in (401, 403):
                print(f"  key {k} ({key[:8]}…) rejected ({text[:60]}); dropped", flush=True)
                pool.kill(k)
                continue
            if e.code in (500, 502, 503) and attempt < attempts - 1:
                pool.cool(k, 2 ** min(attempt, 4) * 5)
                continue
            print(f"  batch at {rows[0]['id']}: HTTP {e.code} {text[:80]!r}", flush=True)
            return []
        except (OSError, KeyError, ValueError) as e:  # network drop, odd reply shape
            if attempt == attempts - 1:
                print(f"  batch at {rows[0]['id']}: {e}", flush=True)
                return []
            time.sleep(2 ** min(attempt, 4) * 5)
    return []


def labeled_ids(out: Path) -> set[str]:
    return set(re.findall(r'(?<!\\)"id": "([^"]+)"', out.read_text(encoding="utf-8"))) if out.exists() else set()


def run_batches(todo, out, label, workers, batch_size):
    """Several teachers can share one output file: each batch skips ids another run has labeled meanwhile."""
    batches = [todo[i:i + batch_size] for i in range(0, len(todo), batch_size)]
    lock, done = threading.Lock(), 0

    def one(rows):
        nonlocal done
        with lock:
            seen = labeled_ids(out)
        rows = [r for r in rows if r["id"] not in seen]
        labs = label(rows) if rows else []
        with lock:
            append(out, labs)
            done += len(labs)
            print(f"  labeled {done}/{len(todo)}", flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, batches))
    return done, len(todo) - done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--model", default="claude-opus-5-5", help="teacher model (default claude-opus-5-5)")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high"], help="teacher's own effort")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-usd", type=float, default=10.0, help="refuse to start above this estimate")
    ap.add_argument("--sync", action="store_true", help="one request at a time (small runs, full price)")
    ap.add_argument("--resume", metavar="BATCH_ID", help="collect a batch submitted earlier")
    ap.add_argument("--poll", type=int, default=60)
    ap.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    ap.add_argument("--opencode", metavar="MODEL", help="label through `opencode run -m MODEL` instead")
    ap.add_argument("--workers", type=int, default=0, help="parallel calls (default: 1 per API key)")
    ap.add_argument("--chat", nargs=2, metavar=("BASE_URL", "MODEL"),
                    help="label through an OpenAI-compatible endpoint; keys are read from --key-env")
    ap.add_argument("--key-env", default="GROQ_API_KEY",
                    help="env var holding the key, or several comma-separated env vars used in rotation")
    ap.add_argument("--batch", type=int, default=25, help="prompts per call")
    ap.add_argument("--reverse", action="store_true", help="work from the end, so two runs meet in the middle")
    ap.add_argument("--start", type=int, default=0, help="begin at this position (wrapping), for a third run")
    a = ap.parse_args()

    out = Path(a.out)
    done_ids = {r["id"] for r in read_jsonl(out)} if out.exists() else set()
    todo = [r for r in read_jsonl(a.inp) if r["id"] not in done_ids and not r.get("effort")]
    if a.limit:
        todo = todo[: a.limit]
    if a.reverse:
        todo.reverse()
    todo = todo[a.start:] + todo[:a.start]
    if a.opencode or a.chat:
        if a.opencode:
            model, workdir = a.opencode, Path(tempfile.mkdtemp(prefix="label-"))  # opencode's cwd: no repo to touch
            label = lambda rows: opencode_batch(rows, model, workdir)  # noqa: E731
            workers = a.workers or 4
        else:
            (base, model) = a.chat
            names = [n.strip() for n in a.key_env.split(",") if n.strip()]
            keys = [os.environ[n] for n in names if os.environ.get(n)]
            missing = [n for n in names if not os.environ.get(n)]
            if missing:
                print(f"  no value in {', '.join(missing)}")
            if not keys:
                raise SystemExit(f"no API key in {a.key_env}")
            pool = KeyPool(keys)
            workers = a.workers or len(pool)
            print(f"  {len(pool)} key(s), {workers} workers", flush=True)
            label = lambda rows: chat_batch(rows, base.rstrip("/"), model, pool)  # noqa: E731
        n, failed = run_batches(todo, out, label, workers, a.batch)
        print(f"labeled {n}, not labeled {failed} with {model} (rerun to retry)")
        return
    client = anthropic.Anthropic()

    if a.resume:
        usages, n, failed = collect(client, a.resume, {r["id"]: r for r in read_jsonl(a.inp)}, out, a.model, a.poll)
    else:
        if not todo:
            print("nothing to label")
            return
        est = estimate_usd(todo, a.model, a.effort, batch=not a.sync)
        print(f"{len(todo)} prompts, teacher {a.model} at effort {a.effort}, {'sync' if a.sync else 'batch (50% off)'}")
        print(f"estimated cost ≈ ${est:.2f} (rough; actual is printed at the end), cap ${a.max_usd:.2f}")
        if est > a.max_usd:
            raise SystemExit("estimate above --max-usd; lower --limit or raise the cap")
        if not a.yes and input("send? [y/N] ").strip().lower() != "y":
            raise SystemExit("not sent")
        if a.sync:
            usages, n, failed = run_sync(client, todo, out, a.model, a.effort)
        else:
            usages, n, failed = run_batch(client, todo, out, a.model, a.effort, a.poll)
    print(f"labeled {n}, failed/refused {failed}; actual cost ≈ ${actual_usd(usages, a.model, batch=not a.sync):.2f}")


if __name__ == "__main__":
    main()
