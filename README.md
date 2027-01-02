# Autoshift

[![CI](https://github.com/Aryan1092raj/Autoshift/actions/workflows/ci.yml/badge.svg)](https://github.com/Aryan1092raj/Autoshift/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Autoshift is a Claude Code mod that sets the reasoning effort for each prompt. A small model reads the prompt on your CPU and picks a level from `low` to `max`, and the mod sets `/effort` before Claude answers.

[![The Autoshift website: example prompts on the left, and a 3D gear shifter with a red knob in the xhigh slot on the right](docs/screenshot.png)](https://aryan1092raj.github.io/Autoshift/)

**[Try it in your browser](https://aryan1092raj.github.io/Autoshift/)**

## Contents

- [Install](#install)
- [Usage](#usage)
- [How it works](#how-it-works)
- [Results](#results)
- [Troubleshooting](#troubleshooting)
- [Uninstall](#uninstall)
- [Skill version](#skill-version)
- [Contributing](#contributing)
- [License](#license)

## Install

You need:

- [Claude Code](https://code.claude.com/docs)
- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- Linux with systemd, or macOS 14 or later with Apple silicon

Paste this into a terminal, then restart Claude Code:

```bash
uv tool install --python 3.13 "autoshift-judge[onnx] @ git+https://github.com/Aryan1092raj/Autoshift#subdirectory=judge" &&
autoshift-judge setup &&
claude plugin marketplace add Aryan1092raj/Autoshift &&
claude plugin install autoshift@autoshift
```

`autoshift-judge setup` downloads the model (176 MB), checks it against pinned SHA-256 checksums, and runs the judge as a background service.

On Windows, or on Linux without systemd, setup does not install a service. Keep `autoshift-judge serve` running there yourself.

## Usage

Type prompts as usual; the mod picks the effort for each one. These commands change what it does.

In Claude Code:

| Command | What it does |
|---|---|
| `/autoshift auto` | Turn automatic effort on or off |
| `/autoshift settings` | Open the settings |
| `/effort <level>` | Pick a level yourself, which also turns automatic effort off |

In a terminal:

| Command | What it does |
|---|---|
| `autoshift-judge judge "<prompt>"` | Show the level the judge picks for one prompt |
| `autoshift-judge memory show` | Show what it learned from your changes |
| `autoshift-judge memory clear` | Delete what it learned |
| `autoshift-judge doctor` | Check the packages, the model files and the server |

## How it works

1. The mod sends your prompt and the end of the chat to the judge at `http://127.0.0.1:8765/v1/judge`.
2. The judge returns a level, its probability and a conformal set of likely levels.
3. If the probability is below 0.5, or the set holds levels that are not adjacent, Haiku makes the call.
4. The mod sets `/effort` to the level.

When you change a level the judge picked, it keeps your choice in `~/.local/share/autoshift/lessons.jsonl` and uses it for similar prompts. This file stays on your machine.

The service listens only on `127.0.0.1:8765` and uses one CPU thread. On Linux, systemd also limits it to 800 MB of memory.

## Results

The judge is [mmBERT-small](https://huggingface.co/aryanraj1092/autoshift-judge-mmbert-small) (int8 ONNX, 135 MB), distilled from mmBERT-base and trained on teacher and outcome labels. On held-out test sets:

| Measure | Local judge | Rules judge |
|---|---|---|
| Within one level of the teacher label | 95.8 % | 83.1 % |
| Exact level | 72.6 % | |
| Two or more levels too low | 1.8 % | |
| Within one level of the outcome label (the author's own chats) | 80.6 % | |
| Latency, p95, one CPU thread | 17 ms | 0.02 ms |

Teacher labels come from LLMs. Outcome labels come from what each prompt actually took: tool calls, output tokens, and whether the user corrected Claude next.

Token savings against a fixed effort level are not measured yet. To train your own model, see [training/README.md](training/README.md).

## Troubleshooting

Run `autoshift-judge doctor` first. Running `autoshift-judge setup` again repairs most installs. If the judge still does not answer, read its log:

- Linux: `journalctl --user -u autoshift-judge`
- macOS: `~/Library/Logs/autoshift-judge.log`

If that does not help, [open an issue](https://github.com/Aryan1092raj/Autoshift/issues) with the output of `autoshift-judge doctor`.

## Uninstall

Remove the mod, then stop the service.

```bash
claude plugin uninstall autoshift@autoshift

# Linux
systemctl --user disable --now autoshift-judge
rm ~/.config/systemd/user/autoshift-judge.service

# macOS
launchctl bootout gui/$(id -u)/io.github.aryan1092raj.autoshift-judge
rm ~/Library/LaunchAgents/io.github.aryan1092raj.autoshift-judge.plist

uv tool uninstall autoshift-judge
```

The model and what the judge learned stay in `~/.local/share/autoshift`. Delete that folder to remove them too.

## Skill version

`skill/autoshift/` is a standalone skill for agents that cannot run the mod, also listed [on Agensi](https://www.agensi.io/skills/autoshift). It recommends an effort level for a task or for each step of a plan, using the rules judge only, and you set the level yourself. To package it:

```bash
(cd skill/autoshift && zip -X ~/autoshift-skill.zip SKILL.md references/levels.md scripts/pick_effort.py)
```

## Contributing

[CONTRIBUTING.md](CONTRIBUTING.md) covers the repo layout, the tests and where help matters most. The most useful next step is measuring token savings. Everyone taking part follows the [Code of Conduct](CODE_OF_CONDUCT.md).

## License

[MIT](LICENSE). The mod is a fork of [effortless](https://github.com/HeyCubit/effortless) by HeyCubit (MIT), which asks a cloud judge instead. `mod/UPSTREAM_COMMIT` names the upstream commit.
