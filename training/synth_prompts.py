"""Generate a varied, unlabeled prompt set from templates (no API calls).

Covers the categories the judge must tell apart: questions, tiny edits, bug fixes, features, refactors, deep
debugging, research, ops/files, writing, follow-ups ("go", "yes"), answers to the assistant's questions, thanks,
named levels, and some Hindi/Hinglish. Label them afterwards with label_teacher.py.

    python training/synth_prompts.py --n 30000 --out data/prompts.jsonl
"""

from __future__ import annotations

import argparse
import random

from common import EFFORTS, make_id, write_jsonl

LANGS = ["Python", "TypeScript", "Rust", "Go", "Java", "C++", "Bash", "SQL", "Kotlin"]
THINGS = ["auth module", "payment service", "CLI parser", "React form", "cache layer", "job queue", "REST API",
          "database migration", "test suite", "build script", "logger", "config loader", "websocket server",
          "image pipeline", "rate limiter", "search index", "CI workflow", "Dockerfile", "GNOME extension", "theme"]
FILES = ["src/app.ts", "main.py", "lib/utils.rs", "cmd/server/main.go", "tests/test_api.py", "README.md",
         "package.json", "Makefile", "src/components/Login.tsx", "scripts/deploy.sh"]
SYMBOLS = ["getUser", "parseConfig", "handleRequest", "UserService", "retry_count", "MAX_SIZE", "fetchData"]
BUGS = ["a null pointer", "an off-by-one", "a race condition", "a memory leak", "a deadlock", "a flaky test",
        "wrong timezone handling", "a 500 on login", "slow queries", "a CORS error", "a segfault"]

T = {
    "question": [
        "what does {sym} do?", "what is the difference between a mutex and a semaphore?",
        "how do I reverse a list in {lang}?", "is {lang} garbage collected?", "what does this error mean: {bug}?",
        "quick question: which port does the dev server use?", "explain async/await in {lang} briefly",
        "why would someone use a {thing}?",
    ],
    "tiny_edit": [
        "rename {sym} to {sym2} in {file}", "fix the typo in {file}", "add a comment above {sym}",
        "bump the version in package.json", "change the log level to debug", "format {file}",
        "make the button text say Save instead of Submit", "delete the unused import in {file}",
    ],
    "bug_fix": [
        "fix the failing test in {file}", "there's {bug} in the {thing}, fix it", "{sym} throws on empty input, fix it",
        "the {thing} returns 404 for valid ids", "login is broken after the last commit, can you fix it?",
    ],
    "feature": [
        "add pagination to the {thing}", "implement retries with backoff in the {thing}",
        "add unit tests for {sym}", "add a --dry-run flag to the CLI", "integrate the {thing} with Redis",
        "write a {lang} script that renames all images in a folder by date",
        "add dark mode support to the {thing}",
    ],
    "refactor": [
        "refactor the {thing} to use dependency injection", "migrate the {thing} from callbacks to async/await",
        "split {file} into smaller modules", "rewrite the {thing} in {lang}",
        "redesign the {thing} so it can handle 10x the load",
    ],
    "deep": [
        "there is {bug} in the {thing} that only happens under load, find the root cause",
        "investigate why the {thing} got 3x slower since last week and fix it",
        "audit the whole codebase for security issues and fix what you find",
        "design a plugin architecture for this project and implement the first two plugins",
        "go through the entire repo and migrate every {thing} to the new API, keeping tests green",
        "ultrathink: our distributed {thing} loses messages sometimes. figure out why",
    ],
    "ops": [
        "clean up my downloads folder, sort files into subfolders by type",
        "set up a systemd user service for the {thing}", "find which process is using port 8080",
        "write a backup script for my home folder and schedule it nightly",
        "go through my whole drive and find duplicate photos",
    ],
    "writing": [
        "write a README for this project", "draft a commit message for these changes",
        "summarize what changed in the last 10 commits", "write docs for the {thing}",
    ],
    "thanks": ["thanks!", "perfect, thank you", "cool", "nice work", "great, that's all for now"],
    "named": [
        "use max effort: {deep}", "low effort is fine, {tiny}", "think hard about this: {feature}",
        "effort: high. {bug_fix}", "don't use max effort, just {tiny}",
    ],
    "hinglish": [
        "{file} mein {sym} ka naam badal do {sym2}", "yeh test fail kyun ho raha hai? fix kar do",
        "poore project ka architecture samjha do aur refactor ka plan banao", "bas ek chhota sa typo theek karna hai",
    ],
}

FOLLOW_UPS = ["go", "ok", "yes", "continue", "do it", "yep", "sure", "proceed"]
QUESTIONS = [
    ("Should I also update the tests?", ["yes", "no, skip them", "yes and add a few more cases"]),
    ("Which approach do you want: A) a quick patch or B) a proper refactor of the module?", ["A", "B", "go with B"]),
    ("I found 3 more places with the same bug. Fix them too?", ["yes", "only the first one", "yes fix all"]),
    ("Then I will migrate all 40 handlers to the new API. Proceed?", ["yes", "go ahead", "wait, only do 2 first"]),
    ("Should I delete the old folder?", ["yes", "no keep it"]),
]
MODELS = ["opus", "sonnet", "haiku", "fable"]


def fill(rng: random.Random, template: str) -> str:
    sub = {
        "lang": rng.choice(LANGS), "thing": rng.choice(THINGS), "file": rng.choice(FILES),
        "sym": rng.choice(SYMBOLS), "sym2": rng.choice(SYMBOLS) + "2", "bug": rng.choice(BUGS),
    }
    for cat in ("deep", "tiny", "feature", "bug_fix"):
        key = {"tiny": "tiny_edit"}.get(cat, cat)
        if "{" + cat + "}" in template:
            sub[cat] = fill(rng, rng.choice(T[key]))
    return template.format(**sub)


def make(rng: random.Random) -> dict:
    current_model = rng.choice(MODELS)
    current_effort = rng.choice(EFFORTS)
    roll = rng.random()
    ctx = ""
    if roll < 0.08:
        # A bare follow-up between steps of earlier work.
        prev = fill(rng, rng.choice(T[rng.choice(["feature", "refactor", "deep"])]))
        ctx = f"user: {prev}\nassistant: Done with step 1 of 3. Next I will wire it into the router."
        msg = rng.choice(FOLLOW_UPS)
        cat = "follow_up"
    elif roll < 0.16:
        q, answers = rng.choice(QUESTIONS)
        prev = fill(rng, rng.choice(T[rng.choice(["bug_fix", "feature", "refactor"])]))
        ctx = f"user: {prev}\nassistant: I looked into it. {q}"
        msg = rng.choice(answers)
        cat = "answer"
    else:
        cat = rng.choice(list(T))
        msg = fill(rng, rng.choice(T[cat]))
        if rng.random() < 0.3:
            prev = fill(rng, rng.choice(T[rng.choice(list(T))]))
            ctx = f"user: {prev}\nassistant: Done."
    return {"next_message": msg, "recent_conversation": ctx, "current_model": current_model,
            "current_effort": current_effort, "category": cat}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="data/prompts.jsonl")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    seen, rows = set(), []
    tries = 0
    while len(rows) < a.n and tries < a.n * 20:
        tries += 1
        r = make(rng)
        key = (r["next_message"], r["recent_conversation"], r["current_effort"], r["current_model"])
        if key in seen:
            continue
        seen.add(key)
        r["id"] = make_id("synthetic", *map(str, key))
        r["source"] = "synthetic"
        r["group"] = r["id"]
        rows.append(r)
    n = write_jsonl(a.out, rows)
    print(f"wrote {n} prompts to {a.out}" + (" (template space exhausted)" if n < a.n else ""))


if __name__ == "__main__":
    main()
