---
name: autoshift
description: Recommends the reasoning effort (low, medium, high, xhigh or max) for a coding task, and for each step of a plan. Use when the user asks which effort or thinking level to use, wants to spend fewer tokens on easy work, or has a plan whose steps differ in difficulty.
summary: Pick the right reasoning effort for each task, so easy work stays cheap and hard work gets enough thinking.
version: 1.0.0
tags: [productivity, claude-code, reasoning-effort, cost]
keywords: [effort level, thinking level, token usage, claude code effort, plan steps]
use_cases:
  - Choose an effort level before starting a task
  - Give every step of a plan its own effort level
  - Decide whether to raise or lower the effort after a result
---

# Autoshift

Recommend a reasoning effort. Do not start the task itself unless the user also asked for that.

This skill recommends a level. It does not change the setting, and it does not run on every prompt by itself.

## Pick a level for one task

1. If the user already named a level for this task, use it and stop here.
2. Run `scripts/pick_effort.py` with Python 3.10 or newer. Send the task on standard input, in a quoted heredoc so the shell does not expand anything in it. If the task text contains the line `AUTOSHIFT_TASK`, choose another delimiter.

   ```bash
   python3 scripts/pick_effort.py --current medium <<'AUTOSHIFT_TASK'
   Find out why the upload test fails about once in ten runs
   AUTOSHIFT_TASK
   ```

   Set `--current` to the effort in use now, or leave it out if you do not know it. Add `--after-question` when the task text is the user's reply to a question you asked.
3. Read `references/levels.md` and check the script's answer against what you know about the task:
   - `"confident": true`: keep the script's level, unless the conversation shows that the job is clearly bigger or smaller than its wording.
   - `"confident": false`: the wording gave no strong signal. Choose the level yourself from `references/levels.md`.
4. If Python is not available, choose from `references/levels.md` alone and say so.

Reply with the level, one sentence of reasoning, and how to set it:

```text
Effort: high
Why: the failure is intermittent, so finding the cause takes several experiments.
Set it: /effort high
```

`/effort` is the Claude Code command. In another agent, name its own reasoning or thinking setting. If that agent has fewer levels, give the nearest one it has.

## Give each step of a plan its own level

1. Write the plan as one step per line.
2. Run the script with `--steps`. It returns one result per line, in order.

   ```bash
   python3 scripts/pick_effort.py --steps <<'AUTOSHIFT_TASK'
   Rename the config option
   Migrate the session table without downtime
   AUTOSHIFT_TASK
   ```
3. Check each result as above, then reply with a table: step, level, reason.
4. Group neighbouring steps that share a level, so the user switches as rarely as possible.

## Adjust after a result

When the user asks whether the level was right, compare it with what happened:

- Raise it one level if the answer missed a requirement, fixed a symptom but not the cause, or needed the same correction twice.
- Lower it one level if the work was finished at the first try with few tool calls and similar tasks come next.
- Keep it if the failure came from missing information. More reasoning does not replace a missing file, log or decision, so ask for that instead.

## Limits

- The script matches English wording. For other languages, use `references/levels.md`.
- It reads only the text it is given. It opens no files and makes no network calls.
- Do not promise a specific saving in tokens or money.
