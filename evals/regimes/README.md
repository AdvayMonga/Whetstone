# evals/regimes/

The ways an inference server gets used. One file per regime; each has `run` and returns one headline number.

| regime | what it is | how the load is built | headline |
|---|---|---|---|
| `single_stream` | one user at a time | `steady_interactive` traffic, one request after another | p99 time per output token |
| `saturated` | as many users as it can hold | all traffic, closed loop, concurrency doubled then bisected | goodput, req/s, plus throughput vs speed-per-user curve |
| `realistic` | real conversation traffic | all traffic on real conversation timing, users added until it breaks | goodput, req/s |
| `bursty` | sudden spikes | the `spike` trace (or an imported request log, at its own recorded times) replayed at a growing multiple of its real rate | the highest multiple it holds |
| `long_prompt_short_output` | long documents, short answers | `long_context` traffic on real timing, 64-token answers | goodput, req/s |
| `short_prompt_long_output` | short questions, long answers | prompts ≤ 512 tokens, Poisson arrivals, 1,024-token answers | goodput, req/s |
| `shared_prefix_multi_turn` | chat with history | conversations under one shared system prompt, each turn resends its history | goodput, sittings/s |
| `overload` | more than it can take | real timing at 2× its goodput | good req/s; explicit errors allowed, silent drops invalid |
| `sustained` | as many users as it can hold, steadily | all traffic, closed loop, clients searched up and down; only requests between a lead-in and a tail are scored | goodput, req/s |
| `offline` | batch jobs | every request at once | output tokens/s, no latency limit |
| `elastic/mixed_1`–`3` | traffic that switches kinds | a real 20-minute window (idle restarts, bursts, steady chat) replayed at a growing multiple of its real rate | the highest multiple it holds, each request judged by its own kind's limits |
| `agentx` | coding agents with long, mostly cached contexts | InferenceX's AgentX traces replayed by AIPerf, 900 s per client count (needs `aiperf`) | the highest output tokens/s over the client counts |
| `cold_start` | starting the server | launch with empty compile caches, ask one fixed question | seconds to first correct token (cold and warm) |

- **Traffic** comes from `evals/traces/` (real BurstGPT timing, real WildChat text).
- **Limits**: elastic requests use their kind's limits from `evals/traces/manifest.json`; all others but `single_stream`, `offline` and `cold_start` are judged at TTFT 2 s, TPOT 100 ms (p99). Goodput is the highest load where ≥ 99% of requests meet both.
- **Shared machinery** (the context, tiers, warmup, goodput search) is in `evals/loadgen/regime_measure.py`.
- `REGIMES` in `__init__.py` maps each load regime's name to its `run(ctx)`; `cold_start.run` takes a launch command instead of a running server.
