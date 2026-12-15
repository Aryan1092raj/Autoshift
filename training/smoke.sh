#!/usr/bin/env bash
# End-to-end check of the pipeline in a few minutes, no API key, CPU or GPU:
# synthetic prompts -> rules-judge labels (stand-in teacher) -> tiny model -> ONNX int8 -> judge loads it.
# The resulting model is NOT useful; it only proves every step runs. Usage: training/smoke.sh [workdir]
set -euo pipefail
cd "$(dirname "$0")/.."
W="${1:-$(mktemp -d)}"
mkdir -p "$W"
python training/synth_prompts.py --n 1200 --out "$W/prompts.jsonl"
python training/label_rules.py "$W/prompts.jsonl" "$W/labeled.jsonl"
(cd training && python train.py --data "$W/labeled.jsonl" --base sentence-transformers/paraphrase-MiniLM-L3-v2 \
  --out "$W/run" --epochs 3 --lr 2e-4 --batch 32 --max-length 256)
(cd training && python export.py "$W/run" "$W/run/onnx")
python training/evaluate.py "$W/labeled.jsonl" --model-dir "$W/run/onnx"
echo "smoke test passed: $W/run/onnx"
