# Train a model

You need a CUDA GPU (6 GB is enough) and Python 3.11 or later with a CUDA build of PyTorch. Run everything from the repo root:

```bash
pip install -r training/requirements.txt

O=~/.local/share/autoshift/outcome.jsonl
python training/synth_prompts.py --n 30000 --out data/prompts.jsonl
python training/label_teacher.py data/prompts.jsonl data/labeled.jsonl --max-usd 40       # costs API money
python training/outcome_labels.py --ref data/labeled.jsonl                                # your chats, local only
python training/hf_pool.py --n 30000 --out data/pool.jsonl                                # real prompts (WildChat-1M)

python training/train.py --data data/labeled.jsonl $O --base jhu-clsp/mmBERT-base --freeze-embeddings \
  --batch 8 --grad-accum 2 --out runs/teacher
python training/distill_label.py runs/teacher data/pool.jsonl --exclude data/labeled.jsonl --exclude-test $O \
  --out data/distilled.jsonl
python training/train.py --data data/labeled.jsonl $O data/distilled.jsonl --base jhu-clsp/mmBERT-small \
  --max-length 256 --batch 8 --grad-accum 2 --out runs/final
python training/export.py runs/final runs/final/onnx
python training/evaluate.py data/labeled.jsonl --model-dir runs/final/onnx --split test
```

`outcome.jsonl` holds your prompts, so it lives outside the repo. `data/*.jsonl`, `runs/` and `*.onnx` are gitignored.

To use the result, run `autoshift-judge install-model runs/final/onnx`. It keeps the previous model. Then restart the server: `systemctl --user restart autoshift-judge` on Linux, or `launchctl kickstart -k gui/$(id -u)/io.github.aryan1092raj.autoshift-judge` on macOS. Running `autoshift-judge setup` later puts the published model back.
