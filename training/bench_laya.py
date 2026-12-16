"""Score convaiinnovations/laya zero-shot on labeled data, with the same metrics as training/evaluate.py.

laya is not installed in the cuda env or .venv; give it its own venv once:

    ~/miniconda3/envs/cuda/bin/python -m venv --system-site-packages /home/aryan-raj/.cache/autoshift-laya-venv
    /home/aryan-raj/.cache/autoshift-laya-venv/bin/pip install -U laya

    PY=/home/aryan-raj/.cache/autoshift-laya-venv/bin/python
    $PY training/bench_laya.py --limit 20                                     # smoke
    $PY training/bench_laya.py --device cuda --out /tmp/laya-test.jsonl       # full test split

One forward pass asks two questions about the same state: a `choice` over the five levels (argmax, its probability
is "sure") and an ordinal `score` over the same levels (expected level, rounded). Both are reported.
"""

from __future__ import annotations

import argparse
import statistics
import time

from common import EFFORTS, LEVEL, ROOT, assign_splits, build_text, read_jsonl, to_request, write_jsonl

INSTRUCTIONS = "How much reasoning effort should an AI coding assistant spend on the next message?"
CRITERIA = {
    "low": "trivial: a greeting, a yes/no, a one-line fact or tiny edit",
    "medium": "routine: a small, clear coding task or explanation",
    "high": "substantial: a multi-step change, debugging, or design in one area",
    "xhigh": "hard: a tricky bug, a cross-cutting refactor, careful reasoning needed",
    "max": "hardest: deep architecture, research, or a problem that resisted earlier attempts",
}
QUESTIONS = {
    "effort": {"type": "choice", "instructions": INSTRUCTIONS, "criteria": CRITERIA},
    "level": {"type": "score", "instructions": INSTRUCTIONS, "criteria": [f"{e}: {d}" for e, d in CRITERIA.items()]},
}


def state_text(r: dict) -> str:
    # Message first: laya truncates a long state to one window, and the message must survive.
    context, message = build_text(to_request(r))
    return f"Next message:\n{message}\n\nSession and recent conversation:\n{context}"


def report(name: str, ys: list[int], ps: list[int], sures: list[float] | None, unsure_at: float):
    n = len(ys)
    conf = [[0] * len(EFFORTS) for _ in EFFORTS]
    for y, p in zip(ys, ps):
        conf[y][p] += 1
    exact = sum(p == y for y, p in zip(ys, ps))
    within1 = sum(abs(p - y) <= 1 for y, p in zip(ys, ps))
    under1 = sum(p < y for y, p in zip(ys, ps))
    under2 = sum(p <= y - 2 for y, p in zip(ys, ps))
    unsure = f"{sum(s < unsure_at for s in sures) / n:.3f}" if sures else "n/a"
    print(f"[{name}] exact {exact / n:.3f}  within1 {within1 / n:.3f}  under {under1 / n:.3f}  under2+ {under2 / n:.3f}  unsure {unsure}")
    print("confusion (rows = label, cols = predicted):")
    print("        " + " ".join(f"{e:>6}" for e in EFFORTS))
    for e, row in zip(EFFORTS, conf):
        print(f"{e:>7} " + " ".join(f"{c:>6}" for c in row))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=[str(ROOT / "data/labeled.jsonl")])
    ap.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
    ap.add_argument("--limit", type=int, default=0, help="score only the first N rows (smoke run)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--repo", default="convaiinnovations/laya")
    ap.add_argument("--subfolder", help="multilingual or typed-decisions; default is the English root checkpoint")
    ap.add_argument("--unsure", type=float, default=0.5)
    ap.add_argument("--out", help="write per-row predictions here (jsonl)")
    a = ap.parse_args()

    rows = assign_splits([r for p in a.data for r in read_jsonl(p) if r.get("effort") in LEVEL])
    if a.split != "all":
        rows = [r for r in rows if r["split"] == a.split]
    if a.limit:
        rows = rows[: a.limit]
    if not rows:
        raise SystemExit("no rows")

    import laya  # lazy: --help works without laya installed

    agent = laya.load(a.repo, device=a.device, **({"subfolder": a.subfolder} if a.subfolder else {}))
    print(f"backend=laya model={a.repo}{'/' + a.subfolder if a.subfolder else ''} device={a.device} rows={len(rows)}")

    agent.predict(state_text(rows[0]), QUESTIONS)  # warm-up, kept out of the latency numbers
    times, ys, choice_ps, sures, score_ps, out = [], [], [], [], [], []
    for r in rows:
        t = time.perf_counter()
        ans = agent.predict(state_text(r), QUESTIONS)["answers"]
        times.append((time.perf_counter() - t) * 1000)
        c, s = ans["effort"], ans["level"]
        p_choice = LEVEL[c["choice"]]
        p_score = min(max(round(float(s["score"])), 0), len(EFFORTS) - 1)
        ys.append(LEVEL[r["effort"]])
        choice_ps.append(p_choice)
        sures.append(float(c["probabilities"][c["choice"]]))
        score_ps.append(p_score)
        out.append({"id": r["id"], "effort": r["effort"], "choice": c["choice"], "probabilities": c["probabilities"],
                    "score": s["score"], "score_effort": EFFORTS[p_score]})

    n = len(rows)
    times.sort()
    report("choice", ys, choice_ps, sures, a.unsure)
    report("score", ys, score_ps, None, a.unsure)
    print(f"latency mean {statistics.mean(times):.2f} ms  p95 {times[int(n * 0.95) - 1] if n >= 20 else times[-1]:.2f} ms"
          " (both questions, one forward pass)")
    if a.out:
        write_jsonl(a.out, out)
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
