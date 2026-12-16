"""Score a judge (an exported model dir, or the rules) on labeled data, the way it runs in autoshift-judge.

    python training/evaluate.py data/labeled.jsonl --model-dir runs/modernbert/onnx --split test
    python training/evaluate.py data/labeled.jsonl --rules            # baseline to beat

Reports exact accuracy, within one level, under-effort rates, how often it would be "unsure" (< 0.5, Haiku then
decides), a confusion matrix, and latency.
"""

from __future__ import annotations

import argparse
import statistics
import time

from common import EFFORTS, LEVEL, assign_splits, read_jsonl, to_request
from autoshift_judge.server import Backend


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="+")
    ap.add_argument("--model-dir")
    ap.add_argument("--rules", action="store_true")
    ap.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
    ap.add_argument("--unsure", type=float, default=0.5)
    a = ap.parse_args()

    rows = assign_splits([r for p in a.data for r in read_jsonl(p) if r.get("effort") in LEVEL])
    if a.split != "all":
        rows = [r for r in rows if r["split"] == a.split]
    backend = Backend(None if a.rules else a.model_dir)
    print(f"backend={backend.name} model={backend.model_version} rows={len(rows)}" + (f" (load error: {backend.error})" if backend.error else ""))
    if not rows:
        raise SystemExit("no rows")

    conf = [[0] * len(EFFORTS) for _ in EFFORTS]
    times, exact, within1, under1, under2, unsure, defer = [], 0, 0, 0, 0, 0, 0
    for r in rows:
        t = time.perf_counter()
        v = backend.judge(to_request(r))
        times.append((time.perf_counter() - t) * 1000)
        p, y = LEVEL[v["effort"]], LEVEL[r["effort"]]
        conf[y][p] += 1
        exact += p == y
        within1 += abs(p - y) <= 1
        under1 += p < y
        under2 += p <= y - 2
        unsure += v["sure"] < a.unsure
        defer += bool(v.get("defer"))
    n = len(rows)
    times.sort()
    print(f"exact {exact / n:.3f}  within1 {within1 / n:.3f}  under {under1 / n:.3f}  under2+ {under2 / n:.3f}  unsure {unsure / n:.3f}  defer {defer / n:.3f}")
    print(f"latency mean {statistics.mean(times):.2f} ms  p95 {times[int(n * 0.95) - 1] if n >= 20 else times[-1]:.2f} ms")
    print("confusion (rows = label, cols = predicted):")
    print("        " + " ".join(f"{e:>6}" for e in EFFORTS))
    for e, row in zip(EFFORTS, conf):
        print(f"{e:>7} " + " ".join(f"{c:>6}" for c in row))


if __name__ == "__main__":
    main()
