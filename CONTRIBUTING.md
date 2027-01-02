# Contributing

Bug reports, fixes and measurements are all welcome. For a large change, open an issue first so we can agree on the approach.

## Layout

| Path | Contents |
|---|---|
| `judge/` | The Python package: local server, model runner, rules judge, `setup` |
| `mod/` | The Claude Code plugin that calls the judge and sets `/effort` |
| `training/` | Scripts that label data, then train, export and evaluate the model |
| `skill/` | A standalone skill that uses the rules judge only |
| `docs/` | The website, plain HTML, CSS and JavaScript |

## Run the tests

```bash
uv venv && uv pip install -e "./judge[onnx]" anthropic
(cd judge && uv run --no-project python -m unittest discover -s tests)
uv run --no-project python -m unittest discover -s training/tests
```

The tests that need the trained model are skipped until you run `autoshift-judge setup`. If you change `mod/`, also run `claude plugin test .` in that folder.

The rules in `judge/autoshift_judge/heuristic.py` are copied in `skill/autoshift/scripts/pick_effort.py` and `docs/app.js`. Tests fail when a copy differs, so change all three together.

To see the website, run `python3 -m http.server -d docs` and open `http://localhost:8000`.

## Where help matters most

- **Token savings:** compare Autoshift with a fixed effort level on the same tasks, and report both tokens and task success.
- **Windows:** `autoshift-judge setup` downloads the model there but does not install a service.
- **Other coding agents:** the judge is a local HTTP server, so a second agent needs only a small client.
- **Wrong picks:** open an issue with the prompt, the level it picked and the level you expected. Remove anything private first.
