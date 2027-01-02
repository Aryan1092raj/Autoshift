# autoshift

[![CI](https://github.com/Aryan1092raj/Autoshift/actions/workflows/ci.yml/badge.svg)](https://github.com/Aryan1092raj/Autoshift/actions/workflows/ci.yml)

[![A gear knob with a face sits in the high slot of a gate marked with effort levels](docs/og.png)](https://aryan1092raj.github.io/Autoshift/)

**[Try it in your browser](https://aryan1092raj.github.io/Autoshift/)**

Autoshift is a Claude Code mod that sets the reasoning effort for each prompt. A small model reads the prompt on your CPU, picks a level from `low` to `max`, and the mod sets `/effort` before Claude answers. When the model is unsure, Haiku decides.

It is a fork of [effortless](https://github.com/HeyCubit/effortless), which asks a cloud judge instead.

## Results

The judge is [mmBERT-small](https://huggingface.co/aryanraj1092/autoshift-judge-mmbert-small) (int8 ONNX, 135 MB), distilled from mmBERT-base and trained on teacher and outcome labels. On held-out test sets:

| Measure | Local judge | Rules judge |
|---|---|---|
| Within one level of the teacher label | 95.8 % | 83.1 % |
| Exact level | 72.6 % | |
| Two or more levels too low | 1.8 % | |
| Within one level of the outcome label (your own chats) | 80.6 % | |
| Latency, p95, one CPU thread | 17 ms | 0.02 ms |

Teacher labels come from LLMs. Outcome labels come from what each prompt actually took (tool calls, output tokens, whether you corrected Claude next).

## How it works

1. The mod sends your prompt and the end of the chat to the judge at `http://127.0.0.1:8765/v1/judge`.
2. The judge returns a level, its probability and a conformal set of likely levels.
3. If the probability is below 0.5, or the set holds levels that are not adjacent, Haiku makes the call.
4. The mod sets `/effort` to the level.

When you change a level the judge picked, it keeps your choice in `~/.local/share/autoshift/lessons.jsonl` and uses it for similar prompts. This stays on your machine.

## Install

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and Claude Code, on Linux with systemd or on macOS 14 or later with Apple silicon. Paste this into a terminal, then restart Claude Code:

```bash
uv tool install --python 3.13 "autoshift-judge[onnx] @ git+https://github.com/Aryan1092raj/Autoshift#subdirectory=judge" &&
autoshift-judge setup &&
claude plugin marketplace add Aryan1092raj/Autoshift &&
claude plugin install autoshift@autoshift
```

`autoshift-judge setup` downloads the model (176 MB), checks it against pinned SHA-256 checksums, and runs the judge as a background service. Run it again at any time to repair the install. `autoshift-judge doctor` shows what is working.

The service listens only on `127.0.0.1:8765` and uses one CPU thread. On Linux, systemd also limits it to 800 MB of memory. Setup does not install a service on Windows or on Linux without systemd; keep `autoshift-judge serve` running there yourself.

Settings: `/autoshift settings`. To delete what the judge learned: `autoshift-judge memory clear`.

## Skill version

`skill/autoshift/` is a standalone skill for agents that cannot run the mod. It recommends an effort level for a task or for each step of a plan, using the rules judge only, and you set the level yourself. To package it:

```bash
(cd skill/autoshift && zip -X ~/autoshift-skill.zip SKILL.md references/levels.md scripts/pick_effort.py)
```

Its rules are a copy of `judge/autoshift_judge/heuristic.py`; `judge/tests/test_skill.py` fails when the two differ.

## Train a model

Needs a CUDA GPU (6 GB is enough) and Python 3.11+ with a CUDA build of PyTorch, then `pip install -r training/requirements.txt`. Run from the repo root:

```bash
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

## Tests

```bash
(cd judge && python -m unittest discover -s tests)
python -m unittest discover -s training/tests
```

The mod tests in `mod/tests/` run inside the Claude Code plugin harness.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). The most useful next step is measuring the tokens saved against a fixed effort level.

## Licence

MIT. The mod is a fork of effortless by HeyCubit (MIT); `mod/UPSTREAM_COMMIT` names the upstream commit.
