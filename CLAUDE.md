# Whetstone

A platform for AI research loops, with an inference optimization system and benchmarking suite on it. `whetstone/` is the
platform: GPU VMs, the sandbox, the ledger, agent plumbing; it imports nothing from `lab/` or `evals/`. `lab/` is the optimization system: an agent loop that
measures an inference engine on GPU VMs and improves it, plus the kernel search. `evals/` is the benchmarking suite:
the load regimes, the correctness gate and the engine comparison. `lab` lists every command.

## Coding guidelines

1. **Simplicity first.** Minimum code that solves the problem. No speculative abstractions,
   no unrequested config knobs, no error handling for impossible cases.
2. **Surgical changes.** Touch only what you must. No drive-by refactors, no reformatting
   untouched code. Remove orphans your change created; leave pre-existing dead code alone
   (mention it, don't delete it). Every changed line traces to the stated goal.
3. **Goal-driven execution.** Turn tasks into verifiable goals ("write the test, then make
   it pass"). State a brief plan for multi-step work; check off as you go.
4. **Concise code docs.** Comments and docstrings are short one-liners; details and explanation
   go in chat, not source.

## PR titles

`[Type][Area] short imperative summary`, about 70 characters at most; detail goes in the body.
Exactly one type and one area. `[CI]`, `[Docs]` and `[Release]` take no area.
Example: `[Feat][Lab] configs: sustained closed-loop load search`.

| Type | Use |
|---|---|
| `[Perf]` | Faster or cheaper, same answers |
| `[Feat]` | New capability or flag |
| `[Fix]` | Wrong behaviour corrected |
| `[Refactor]` | Restructure, no behaviour change |
| `[Test]` | Tests only |
| `[CI]` | Workflows |
| `[Docs]` | README and other docs |
| `[Release]` | Version bumps |

| Area | Covers |
|---|---|
| `[Lab]` | Loop, worker, configs, proposer |
| `[Judge]` | Scoring, including the insystem judge |
| `[Referee]` | Correctness gate |
| `[Regimes]` | Load regime definitions |
| `[Evals]` | The rest of `evals/`: tasks, corpus, engine comparison |
