"""Label unlabeled prompts with a trained (bigger) judge's probabilities, so a small student can learn from them.

The labeled rows go to train only (split "train"), and any prompt that appears in an --exclude file is skipped, so
nothing in a test set leaks in. Train the student on the teacher-labelled data plus this file; soft_label() reads
effort_probs.

    python training/distill_label.py ../runs/teacher-base data/pool.jsonl --exclude data/labeled.jsonl \
        ~/.local/share/autoshift/outcome.jsonl --out data/distilled.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from common import EFFORTS, LEVEL, assign_splits, build_text, read_jsonl, to_request, write_jsonl
from train import EffortModel, class_probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="train.py output dir (model.pt, tokenizer, train_config.json)")
    ap.add_argument("data", nargs="+", help="unlabeled JSONL (next_message, recent_conversation, ...)")
    ap.add_argument("--exclude", nargs="*", default=[], help="skip prompts found in these files (labeled, test sets)")
    ap.add_argument("--exclude-test", nargs="*", default=[], help="skip only the test-split prompts of these files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()

    from transformers import AutoTokenizer

    seen = {r["next_message"] for p in a.exclude for r in read_jsonl(Path(p).expanduser())}
    for p in a.exclude_test:  # labeled files whose test split must stay unseen; their other prompts may be pooled
        rs = assign_splits([r for r in read_jsonl(Path(p).expanduser()) if r.get("effort") in LEVEL])
        seen |= {r["next_message"] for r in rs if r["split"] == "test"}
    rows, msgs = [], set()
    for p in a.data:
        for r in read_jsonl(Path(p).expanduser()):
            if r["next_message"] not in seen and r["next_message"] not in msgs:
                msgs.add(r["next_message"])
                rows.append(r)
    print(f"{len(rows)} prompts to label ({len(seen)} excluded messages)")

    run = Path(a.run)
    cfg = json.loads((run / "train_config.json").read_text())
    tok = AutoTokenizer.from_pretrained(run / "tokenizer")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EffortModel(cfg["base"], cfg["head"], cfg["pooling"])
    model.load_state_dict(torch.load(run / "model.pt", map_location="cpu"))
    model.to(device).eval()

    out = []
    with torch.no_grad():
        for i in range(0, len(rows), a.batch):
            chunk = rows[i : i + a.batch]
            encs = []
            for r in chunk:
                first, second = build_text(to_request(r))
                try:
                    encs.append(tok(first, second, truncation="only_first", max_length=cfg["max_length"]))
                except Exception:  # the message alone exceeds max_length: judge the message, as OnnxJudge.judge does
                    encs.append(tok(second, truncation=True, max_length=cfg["max_length"]))
            enc = tok.pad(encs, return_tensors="pt").to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(**enc).float()
            for r, q in zip(chunk, class_probs(logits, cfg["head"], cfg["temperature"]).cpu().tolist()):
                probs = {e: round(p, 4) for e, p in zip(EFFORTS, q)}
                out.append({**{k: v for k, v in r.items() if k not in ("effort", "effort_probs", "split", "outcome")},
                            "effort": max(EFFORTS, key=probs.get), "effort_probs": probs,
                            "label_source": "distill", "teacher": cfg["base"], "split": "train"})
            if (i // a.batch) % 50 == 0:
                print(f"  {i + len(chunk)}/{len(rows)}", flush=True)
    print(f"wrote {write_jsonl(a.out, out)} rows to {a.out}")


if __name__ == "__main__":
    main()
