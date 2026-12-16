"""The trained judge: an int8 ONNX encoder with an effort head, run by onnxruntime on CPU.

A model directory (written by training/export.py) holds:
    model.onnx        inputs input_ids, attention_mask (+ token_type_ids if the encoder uses them); output logits
    tokenizer.json    Hugging Face fast tokenizer
    judge.json        {"head": "ordinal" | "softmax", "max_length": 512, "temperature": 1.0, "version": "..."}
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

from .features import EFFORTS, JudgeRequest, build_text


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def ordinal_probs(logits: list[float], temperature: float = 1.0) -> list[float]:
    """K-1 cumulative logits (P(y > k) = sigmoid(logit_k)) -> K class probabilities.

    The cumulative probabilities are made non-increasing first, so a badly trained head can never give a negative
    class probability.
    """
    cum = [_sigmoid(v / temperature) for v in logits]
    for i in range(1, len(cum)):
        cum[i] = min(cum[i], cum[i - 1])
    edges = [1.0, *cum, 0.0]
    return [max(edges[i] - edges[i + 1], 0.0) for i in range(len(edges) - 1)]


def softmax_probs(logits: list[float], temperature: float = 1.0) -> list[float]:
    m = max(logits)
    ex = [math.exp((v - m) / temperature) for v in logits]
    s = sum(ex)
    return [v / s for v in ex]


class OnnxJudge:
    def __init__(self, model_dir: str | os.PathLike, threads: int = 1):
        import numpy as np  # noqa: F401  (onnxruntime needs it; fail early with a clear error)
        import onnxruntime as ort
        from tokenizers import Tokenizer

        d = Path(model_dir)
        self.meta = json.loads((d / "judge.json").read_text())
        self.head = self.meta.get("head", "ordinal")
        self.temperature = float(self.meta.get("temperature", 1.0))
        self.version = self.meta.get("version", d.name)
        max_len = int(self.meta.get("max_length", 512))

        self.tokenizer = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=max_len, strategy="only_first")
        self.tokenizer.no_padding()

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(d / "model.onnx"), opts, providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}

    def judge(self, req: JudgeRequest) -> dict:
        import numpy as np

        first, second = build_text(req)
        try:
            enc = self.tokenizer.encode(first, second)
        except Exception:  # the message alone exceeds max_length, so 'only_first' cannot fit the pair: judge the message
            enc = self.tokenizer.encode(second)
        feeds = {
            "input_ids": np.asarray([enc.ids], dtype=np.int64),
            "attention_mask": np.asarray([enc.attention_mask], dtype=np.int64),
        }
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = np.asarray([enc.type_ids], dtype=np.int64)
        logits = self.session.run(None, feeds)[0][0].tolist()
        probs = ordinal_probs(logits, self.temperature) if self.head == "ordinal" else softmax_probs(logits, self.temperature)
        best = max(range(len(EFFORTS)), key=lambda i: probs[i])
        out = {
            "effort": EFFORTS[best],
            "effort_probs": {e: round(p, 4) for e, p in zip(EFFORTS, probs)},
            "sure": round(probs[best], 4),
            "why": f"model {self.version}",
        }
        qhat = self.meta.get("conformal_qhat")
        if qhat is not None:
            out.update(conformal(probs, float(qhat)))
        return out


def conformal(probs: list[float], qhat: float) -> dict:
    """The conformal set (levels with p >= 1 - qhat, never empty). Defer when it spans levels that are not adjacent."""
    keep = [i for i, p in enumerate(probs) if p >= 1 - qhat] or [max(range(len(probs)), key=lambda i: probs[i])]
    return {"set": [EFFORTS[i] for i in keep], "defer": max(keep) - min(keep) > 1}
