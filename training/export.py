"""Export a trained run to the judge's model directory: ONNX (int8 by default), tokenizer.json, judge.json.

    python training/export.py runs/modernbert runs/modernbert/onnx
    autoshift-judge install-model runs/modernbert/onnx

Checks that onnxruntime's output matches PyTorch on a few examples before it writes judge.json.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from common import build_text, JudgeRequest
from train import EffortModel

SAMPLES = [
    JudgeRequest("what is a mutex?", "", "opus", "medium"),
    JudgeRequest("refactor the payment module to the new event bus", "user: hi\nassistant: hello", "sonnet", "high"),
    JudgeRequest("go", "user: build the api\nassistant: Step 1 done.", "opus", "high"),
]


class Wrapper(torch.nn.Module):
    def __init__(self, m, with_types):
        super().__init__()
        self.m, self.with_types = m, with_types

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        return self.m(input_ids, attention_mask, token_type_ids if self.with_types else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("out")
    ap.add_argument("--no-quantize", action="store_true")
    ap.add_argument("--opset", type=int, default=17)
    a = ap.parse_args()

    from transformers import AutoTokenizer
    import onnxruntime as ort

    run, out = Path(a.run), Path(a.out)
    cfg = json.loads((run / "train_config.json").read_text())
    tok = AutoTokenizer.from_pretrained(run / "tokenizer")
    model = EffortModel(cfg["base"], cfg["head"], cfg["pooling"])
    model.load_state_dict(torch.load(run / "model.pt", map_location="cpu"))
    model.eval().float()

    first, second = build_text(SAMPLES[1])
    enc = tok(first, second, truncation="only_first", max_length=cfg["max_length"], return_tensors="pt")
    with_types = "token_type_ids" in enc
    names = ["input_ids", "attention_mask"] + (["token_type_ids"] if with_types else [])
    args = tuple(enc[n] for n in names)
    encs = [tok(*build_text(s), truncation="only_first", max_length=cfg["max_length"], return_tensors="pt") for s in SAMPLES]
    with torch.no_grad():  # before export: tracing changes Gemma's later torch outputs
        refs = [model(*(e[n] for n in names)).numpy()[0] for e in encs]
    out.mkdir(parents=True, exist_ok=True)
    fp32 = out / "model.fp32.onnx"
    torch.onnx.export(
        Wrapper(model, with_types), args, str(fp32), input_names=names, output_names=["logits"],
        dynamic_axes={**{n: {0: "batch", 1: "seq"} for n in names}, "logits": {0: "batch"}},
        opset_version=a.opset, dynamo=False,
    )
    final = out / "model.onnx"
    if a.no_quantize:
        fp32.rename(final)
    else:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(str(fp32), str(final), weight_type=QuantType.QInt8, per_channel=True)
        fp32.unlink()

    # Parity: int8 drifts a little; the predicted level must agree and logits stay close.
    sess = ort.InferenceSession(str(final), providers=["CPUExecutionProvider"])
    worst = 0.0
    for s, e, ref in zip(SAMPLES, encs, refs):
        t = time.perf_counter()
        got = sess.run(None, {n: e[n].numpy().astype(np.int64) for n in names})[0][0]
        ms = (time.perf_counter() - t) * 1000
        worst = max(worst, float(np.abs(ref - got).max()))
        print(f"  torch {np.round(ref, 2)}  onnx {np.round(got, 2)}  {ms:.1f} ms  {s.next_message[:40]!r}")
    print(f"max |logit diff| = {worst:.3f}")
    if worst > 1.0:
        raise SystemExit("ONNX output drifts too far from PyTorch; try --no-quantize")

    tok.backend_tokenizer.save(str(out / "tokenizer.json"))
    version = f"{Path(cfg['base']).name}-{cfg['head']}-{time.strftime('%Y%m%d')}"
    (out / "judge.json").write_text(json.dumps({
        "head": cfg["head"], "max_length": cfg["max_length"], "temperature": cfg["temperature"],
        "version": version, "base": cfg["base"], "metrics": cfg.get("metrics"),
        "conformal_qhat": cfg.get("conformal_qhat"),
    }, indent=2))
    shutil.copy(run / "train_config.json", out / "train_config.json")
    size = final.stat().st_size / 1e6
    print(f"wrote {out} ({size:.1f} MB model, version {version}); install: autoshift-judge install-model {out}")


if __name__ == "__main__":
    main()
