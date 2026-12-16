"""Fine-tune a small model to predict the effort level. Runs on the RTX 4050 (CUDA) or, slowly, on CPU.

Encoder students (ModernBERT, mmBERT, MiniLM, DeBERTa) are fully fine-tuned; decoder students (Gemma 3 270M,
Qwen3-0.6B, Llama-3.2-1B) can use LoRA (--lora, needs `peft`). Either way the model reads the input once and an
effort head scores it: no text is generated.

    python training/train.py --data data/labeled.jsonl --base answerdotai/ModernBERT-base --out runs/modernbert
    python training/train.py --data data/labeled.jsonl --base google/gemma-3-270m --lora --out runs/gemma270m

Loss: ordinal (4 cumulative thresholds) against the teacher's soft labels, plus a penalty for picking an effort
below the label (under-effort costs answer quality; over-effort only costs tokens). The temperature that best
calibrates the validation set is saved for the judge's "unsure" cut-off.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from common import EFFORTS, LEVEL, assign_splits, build_text, make_id, read_jsonl, soft_label, to_request

K = len(EFFORTS)


class EffortModel(nn.Module):
    def __init__(self, base: str, head: str = "ordinal", pooling: str | None = None, dropout: float = 0.1):
        super().__init__()
        cfg = AutoConfig.from_pretrained(base)
        self.is_decoder = bool(getattr(cfg, "is_decoder", False)) or cfg.model_type in {
            "gemma", "gemma2", "gemma3", "gemma3_text", "qwen2", "qwen3", "llama", "mistral", "phi3", "smollm3"}
        self.pooling = pooling or ("last" if self.is_decoder else "cls")
        self.encoder = AutoModel.from_pretrained(base)
        hidden = getattr(cfg, "hidden_size", None) or cfg.text_config.hidden_size
        self.head_type = head
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, K - 1 if head == "ordinal" else K)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        kw = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kw["token_type_ids"] = token_type_ids
        h = self.encoder(**kw).last_hidden_state
        if self.pooling == "cls":
            pooled = h[:, 0]
        elif self.pooling == "mean":
            m = attention_mask.unsqueeze(-1).to(h.dtype)
            pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        else:  # last real token (right padding)
            idx = attention_mask.sum(1) - 1
            pooled = h[torch.arange(h.size(0), device=h.device), idx]
        return self.head(self.dropout(pooled.float()))


def class_probs(logits: torch.Tensor, head: str, temperature: float = 1.0) -> torch.Tensor:
    if head != "ordinal":
        return F.softmax(logits / temperature, -1)
    cum = torch.sigmoid(logits / temperature)
    cum = torch.cummin(cum, dim=-1).values  # P(y>k) must not rise with k
    ones = torch.ones_like(cum[:, :1])
    zeros = torch.zeros_like(cum[:, :1])
    edges = torch.cat([ones, cum, zeros], -1)
    return (edges[:, :-1] - edges[:, 1:]).clamp(min=0.0)


def loss_fn(logits, target, head, under_weight):
    if head == "ordinal":
        # target cumulative: P(y > k) = sum_{j>k} p_j
        tcum = torch.flip(torch.cumsum(torch.flip(target, [-1]), -1), [-1])[:, 1:]
        base = F.binary_cross_entropy_with_logits(logits, tcum)
    else:
        base = -(target * F.log_softmax(logits, -1)).sum(-1).mean()
    q = class_probs(logits, head)
    levels = torch.arange(K, device=logits.device, dtype=q.dtype)
    true_level = (target * levels).sum(-1, keepdim=True)
    under = (q * (true_level - levels).clamp(min=0.0)).sum(-1).mean()  # expected levels below the label
    return base + under_weight * under


class Examples(Dataset):
    def __init__(self, rows, tok, max_length):
        self.rows, self.tok, self.max_length = rows, tok, max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        first, second = build_text(to_request(r))
        try:
            enc = self.tok(first, second, truncation="only_first", max_length=self.max_length)
        except Exception:  # the message alone exceeds max_length: judge the message, as OnnxJudge.judge does
            enc = self.tok(second, truncation=True, max_length=self.max_length)
        enc["labels"] = soft_label(r)
        return enc


def collate(tok):
    def f(batch):
        labels = torch.tensor([b.pop("labels") for b in batch], dtype=torch.float32)
        out = tok.pad(batch, return_tensors="pt", padding=True)
        out["labels"] = labels
        return out
    return f


@torch.no_grad()
def predict(model, loader, device, head):
    model.eval()
    all_logits, all_targets = [], []
    for b in loader:
        labels = b.pop("labels")
        b = {k: v.to(device) for k, v in b.items()}
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            all_logits.append(model(**b).float().cpu())
        all_targets.append(labels)
    return torch.cat(all_logits), torch.cat(all_targets)


def metrics(logits, targets, head, temperature=1.0):
    q = class_probs(logits, head, temperature)
    pred = q.argmax(-1)
    true = targets.argmax(-1)
    diff = pred - true
    nll = -torch.log(q[torch.arange(len(true)), true].clamp(min=1e-9)).mean().item()
    return {
        "acc": (diff == 0).float().mean().item(),
        "within1": (diff.abs() <= 1).float().mean().item(),
        "under2": (diff <= -2).float().mean().item(),
        "under1": (diff <= -1).float().mean().item(),
        "nll": nll,
    }


def fit_temperature(logits, targets, head):
    best = (math.inf, 1.0)
    for t in [x / 20 for x in range(10, 81)]:  # 0.5 .. 4.0
        nll = metrics(logits, targets, head, t)["nll"]
        best = min(best, (nll, t))
    return best[1]


def conformal_cut(logits, targets, head, temperature, alpha=0.1):
    """Split-conformal threshold on 1 - p(label): levels with p >= 1 - cut hold the label with ~(1 - alpha) coverage."""
    q = class_probs(logits, head, temperature)
    s = (1 - q[torch.arange(len(q)), targets.argmax(-1)]).sort().values
    k = min(len(s) - 1, math.ceil((len(s) + 1) * (1 - alpha)) - 1)
    return s[k].item()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help="labeled JSONL file(s)")
    ap.add_argument("--base", default="answerdotai/ModernBERT-base")
    ap.add_argument("--out", required=True)
    ap.add_argument("--head", default="ordinal", choices=["ordinal", "softmax"])
    ap.add_argument("--pooling", choices=["cls", "mean", "last"])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--under-weight", type=float, default=0.5)
    ap.add_argument("--user-weight", type=int, default=3,
                    help="repeat your own corrections (label_source user, e.g. lessons.jsonl) this many times in training")
    ap.add_argument("--lora", action="store_true", help="LoRA on a decoder student (needs peft)")
    ap.add_argument("--freeze-embeddings", action="store_true", help="don't train the token embeddings (saves VRAM)")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--fold", type=int, help="cross-validation: use fold N (0-based) of --folds as val")
    ap.add_argument("--folds", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="use only N rows (smoke tests)")
    a = ap.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else " (slow; fine for smoke tests)"))

    rows = []
    for p in a.data:  # split each file on its own, so its test set is the one evaluate.py scores that file on
        rs = [r for r in read_jsonl(p) if r.get("effort") in LEVEL]
        for r in rs:  # lessons.jsonl rows carry no id
            r.setdefault("id", make_id(r["next_message"], r.get("recent_conversation") or "", str(r.get("at", ""))))
        rows += assign_splits(rs, fold=a.fold, folds=a.folds)
    if a.limit:
        rows = rows[: a.limit]
    split = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    mine = [r for r in split["train"] if r.get("label_source") == "user"]
    split["train"] += mine * max(0, a.user_weight - 1)  # only in train, so val/test stay honest
    if mine:
        print(f"{len(mine)} of your corrections, weighted x{a.user_weight}")
    print({s: len(v) for s, v in split.items()})
    if not split["train"] or not split["val"]:
        raise SystemExit("need train and val rows")

    tok = AutoTokenizer.from_pretrained(a.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = EffortModel(a.base, a.head, a.pooling)
    if a.lora:
        from peft import LoraConfig, get_peft_model

        model.encoder = get_peft_model(model.encoder, LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05,
                                                                 target_modules="all-linear"))
        model.encoder.print_trainable_parameters()
    if a.freeze_embeddings:  # mmBERT's 256k-token table is most of its weights; its Adam state alone overflows 6 GB
        model.encoder.get_input_embeddings().weight.requires_grad_(False)
    model.to(device)

    mk = lambda rs, shuffle: DataLoader(Examples(rs, tok, a.max_length), batch_size=a.batch, shuffle=shuffle,
                                         collate_fn=collate(tok), num_workers=0)
    train_dl, val_dl = mk(split["train"], True), mk(split["val"], False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01)
    steps = math.ceil(len(train_dl) / a.grad_accum) * a.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    best = math.inf
    for epoch in range(a.epochs):
        model.train()
        t0, total = time.time(), 0.0
        for i, b in enumerate(train_dl):
            labels = b.pop("labels").to(device)
            b = {k: v.to(device) for k, v in b.items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(**b)
            loss = loss_fn(logits.float(), labels, a.head, a.under_weight) / a.grad_accum
            scaler.scale(loss).backward()
            if (i + 1) % a.grad_accum == 0 or i + 1 == len(train_dl):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            total += loss.item() * a.grad_accum
        logits, targets = predict(model, val_dl, device, a.head)
        m = metrics(logits, targets, a.head)
        print(f"epoch {epoch + 1}: train_loss={total / len(train_dl):.4f} val={json.dumps({k: round(v, 4) for k, v in m.items()})} ({time.time() - t0:.0f}s)")
        score = m["nll"] + 2 * m["under2"]
        if score < best:
            best = score
            if a.lora:
                model.encoder = model.encoder.merge_and_unload()
                a.lora = False  # merged: later epochs train the full model's head only on top of merged weights
                for p in model.encoder.parameters():
                    p.requires_grad_(False)
            torch.save(model.state_dict(), out / "model.pt")

    model.load_state_dict(torch.load(out / "model.pt", map_location=device))
    logits, targets = predict(model, val_dl, device, a.head)
    temperature = fit_temperature(logits, targets, a.head)
    qhat = conformal_cut(logits, targets, a.head, temperature)
    final = {"val": metrics(logits, targets, a.head, temperature), "temperature": temperature, "conformal_qhat": qhat}
    if split["test"]:
        tl, tt = predict(model, mk(split["test"], False), device, a.head)
        final["test"] = metrics(tl, tt, a.head, temperature)
    tok.save_pretrained(out / "tokenizer")
    (out / "train_config.json").write_text(json.dumps({
        "base": a.base, "head": a.head, "pooling": model.pooling, "max_length": a.max_length,
        "temperature": temperature, "conformal_qhat": qhat, "metrics": final, "n": {s: len(v) for s, v in split.items()},
    }, indent=2))
    print(json.dumps(final, indent=2))
    print(f"saved to {out}; next: python training/export.py {out} {out}/onnx")


if __name__ == "__main__":
    main()
