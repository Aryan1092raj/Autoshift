# Choosing a level

Ask two questions: how much has to be worked out before the answer is clear, and what does a wrong answer cost?

| Level | Choose it when | Examples |
|---|---|---|
| low | The answer or edit is obvious once stated | Fix a typo, rename a variable, explain a flag |
| medium | The path is known and stays in one area | Add a form field, fix a bug with a clear error, write tests for one module |
| high | Several parts interact, or a mistake is expensive to undo | Refactor across modules, change a schema, debug without a clear error |
| xhigh | The cause or design is unknown and needs a long search | Intermittent failures, a slowdown with no suspect, a review of a whole codebase |
| max | Correctness matters far more than time or cost | Design a concurrent algorithm, prove that a security-critical protocol is sound |

## Common mistakes

- **Long text, small job.** A pasted log with "what does the last line mean?" is low.
- **Short text, big job.** "Move us to Postgres" is high or above.
- **Approval of a plan.** "Yes, go" takes the level of the work it starts. If work is already under way, keep the current level.
- **Lots of files, one mechanical change.** Repetition alone does not need more reasoning. A scripted rename in 200 files is medium.
- **Unsure between two levels.** Take the lower one if the result is easy to check and redo. Take the higher one if an error could go unnoticed or destroy data.
