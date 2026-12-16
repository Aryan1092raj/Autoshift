# autoshift

Autoshift is a Claude Code mod that sets the reasoning effort for each prompt. A small fine-tuned model reads the prompt on your CPU and picks a level from `low` to `max`. The mod then sets `/effort` to that level before Claude answers.

Autoshift is a fork of [effortless](https://github.com/HeyCubit/effortless). Effortless asks a cloud judge (Jev) or Haiku. Autoshift asks a local judge first, and Haiku answers only when the local judge is unsure, down or slow.

## Results

The judge is mmBERT-small, exported as an int8 ONNX file of 142 MB. 3-fold cross-validation on 16.7k teacher labels selected this model. On the test split, the judge gives these results:

| Measure | Local judge | Rules judge |
|---|---|---|
| Within one level of the label | 97.5 % | 85.2 % |
| Two or more levels too low | 0.7 % | |
| Exact level | 73.4 % | |
| Latency, p95, one CPU thread | 20 ms | |

## How it works

1. You send a prompt.
2. The mod sends the prompt and the end of the conversation to the judge at `http://127.0.0.1:8765/v1/judge`.
3. The judge returns a level and a confidence. If the confidence is below 0.5, Haiku makes the call.
4. The mod sets the session's `/effort` to the level.

When you change a level that the judge picked, the judge keeps your choice in `~/.local/share/autoshift/lessons.jsonl`. It uses that choice for similar prompts later. This data stays on your machine.

When you turn Auto off, `/effort` goes back to the level that you set.

## Install

### 1. The judge

```bash
git clone https://github.com/Aryan1092raj/Autoshift.git autoshift && cd autoshift
uv tool install "./judge[onnx]"          # puts autoshift-judge in ~/.local/bin
```

Without the `onnx` extra, the judge uses only the rules judge. The rules judge needs no packages.

The repository does not contain a trained model. Download the published one from Hugging Face
([aryanraj1092/autoshift-judge-mmbert-small](https://huggingface.co/aryanraj1092/autoshift-judge-mmbert-small)):

```bash
hf download aryanraj1092/autoshift-judge-mmbert-small --local-dir runs/final/onnx
```

Or train your own (see [Train a model](#train-a-model)). Then install it:

```bash
autoshift-judge install-model runs/final/onnx
```

The model goes to `~/.local/share/autoshift/model`. To use a different folder, set `AUTOSHIFT_MODEL`.

### 2. The service

```bash
mkdir -p ~/.config/systemd/user
cp judge/systemd/autoshift-judge.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now autoshift-judge
autoshift-judge doctor                   # check packages, model files and the server
```

The service listens only on `127.0.0.1:8765`. It uses one CPU thread, `Nice=5` and at most 800 MB of memory.

### 3. The mod

In Claude Code, add the marketplace and install the plugin:

```text
/plugin marketplace add Aryan1092raj/Autoshift
/plugin install autoshift@autoshift
```

Restart Claude Code to load the mod.

## Settings

Open the settings with `/autoshift settings` (the old `/effortless` still works). These settings control the judge:

| Setting | Default | Effect |
|---|---|---|
| Judge | `local` | `local` asks the local judge first. `auto`, `haiku` and `jev` are the effortless judges. |
| Local judge URL | empty | Where the judge listens. Empty uses `AUTOSHIFT_URL`, then `http://127.0.0.1:8765/v1/judge`. |
| Learn from my changes | `on` | `off` keeps no lessons. To delete the lessons, run `autoshift-judge memory clear`. |
| Effort slider | `0` | From `-2` (cheaper) to `2` (smarter). It moves close calls only. |
| Never below, Never above | `low`, `max` | The lowest and the highest level that Auto can pick |
| Effort for helpers | `off` | `on` lets the judge pick a level for each subagent before it starts. |

The other settings (handoff, compact, theme, layout) come from effortless.

## Judge commands

```bash
autoshift-judge judge "fix the typo in README"   # judge one message and print the verdict
autoshift-judge bench                            # latency and sample verdicts
autoshift-judge memory show                      # what it learned from your changes
autoshift-judge memory export lessons.jsonl
autoshift-judge serve --token-file ~/.config/autoshift/token   # require a bearer token
```

Use `--token-file` if the server listens on an address other than localhost.

## Train a model

Training needs a CUDA GPU for a full run. Use any Python 3.11+ environment (venv or conda). If it already has a CUDA build of PyTorch, skip the first command. Otherwise install one that matches your driver, then the other packages:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r training/requirements.txt
```

The pipeline has five steps:

```bash
python training/synth_prompts.py --n 30000 --out data/prompts.jsonl
python training/label_teacher.py data/prompts.jsonl data/labeled.jsonl --max-usd 40   # costs API money
cd training && python train.py --data ../data/labeled.jsonl --base jhu-clsp/mmBERT-small --out ../runs/final
python export.py ../runs/final ../runs/final/onnx         # int8 ONNX, checks parity with PyTorch
cd .. && python training/evaluate.py data/labeled.jsonl --model-dir runs/final/onnx --split test
```

To add prompts from your own Claude Code chats, run `python training/import_transcripts.py`. It runs locally.

To check that every step runs, use the smoke test. It needs no API key and takes a few minutes on a CPU. The model that it makes is not useful.

```bash
training/smoke.sh /tmp/autoshift-smoke
```

## Tests

Run them with the same Python environment you train with:

```bash
pip install -e "judge[onnx]"
(cd judge && python -m unittest discover -s tests)
python -m unittest discover -s training/tests
```

The mod tests in `mod/tests/*.test.ts` import `claude-code/testing`. Run them inside the Claude Code plugin harness.

Do not commit `data/*.jsonl`, `runs/` or `*.onnx` files. The `.gitignore` file excludes them.

## Licence

MIT. The mod is a fork of effortless by HeyCubit (MIT). `mod/UPSTREAM_COMMIT` gives the upstream commit.
