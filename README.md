# Autoshift

[![CI](https://github.com/Aryan1092raj/Autoshift/actions/workflows/ci.yml/badge.svg)](https://github.com/Aryan1092raj/Autoshift/actions/workflows/ci.yml)

Autoshift sets Claude Code's `/effort` for you. A small model on your CPU reads each prompt and picks a level from `low` to `max` before Claude answers.

[![The Autoshift website, with a 3D gear shifter in the xhigh slot](docs/screenshot.png)](https://aryan1092raj.github.io/Autoshift/)

[See the website](https://aryan1092raj.github.io/Autoshift/)

## Install

You need Claude Code and [uv](https://docs.astral.sh/uv/getting-started/installation/) on Linux with systemd or macOS 14+ on Apple silicon.

```bash
uv tool install --python 3.13 "autoshift-judge[onnx] @ git+https://github.com/Aryan1092raj/Autoshift#subdirectory=judge" &&
autoshift-judge setup &&
claude plugin marketplace add Aryan1092raj/Autoshift &&
claude plugin install autoshift@autoshift
```

Restart Claude Code and type prompts as usual. Setup downloads a 176 MB model and runs it in the background.

On Windows or other Linux systems, keep `autoshift-judge serve` running yourself.

## Use

- `/autoshift auto` turns it on or off.
- `/autoshift settings` opens the settings.
- `/effort high` picks a level yourself and turns Autoshift off.

If something breaks, run `autoshift-judge doctor`. Running `autoshift-judge setup` again fixes most problems.

## How it works

The model runs on your machine. When it isn't sure about a prompt, it asks Claude Haiku. If you change a level it picked, it remembers that for similar prompts, in a file that stays on your machine. To make it forget, run `autoshift-judge memory clear`, then `autoshift-judge setup` to restart it.

On test prompts labelled by larger models, it picked the exact level 72.6% of the time and was within one level 95.8% of the time. It takes about 17 ms per prompt. I haven't measured how many tokens it saves yet.

The [model](https://huggingface.co/aryanraj1092/autoshift-judge-mmbert-small) is on Hugging Face. You can also [train your own](training/README.md).

## Uninstall

```bash
claude plugin uninstall autoshift@autoshift
systemctl --user disable --now autoshift-judge                               # Linux
launchctl bootout gui/$(id -u)/io.github.aryan1092raj.autoshift-judge        # macOS
rm ~/Library/LaunchAgents/io.github.aryan1092raj.autoshift-judge.plist       # macOS
uv tool uninstall autoshift-judge
```

The model and saved choices stay in `~/.local/share/autoshift`. Delete that folder too if you want them gone.

## Other agents

There is also a [skill on Agensi](https://www.agensi.io/skills/autoshift) for agents that can't run the mod. It suggests a level using simple rules and you set it yourself.

## Contributing

Help is welcome, especially with measuring token savings. Start with [CONTRIBUTING.md](CONTRIBUTING.md) and the [Code of Conduct](CODE_OF_CONDUCT.md).

MIT licensed. The mod is a fork of [effortless](https://github.com/HeyCubit/effortless) by HeyCubit.
