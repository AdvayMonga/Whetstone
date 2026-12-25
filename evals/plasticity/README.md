# evals/plasticity/

Engines under a workload that changes on fixed hardware: six phases in a row, each engine arm a fresh server per run.
Raw rows are the product; every score is computed from them afterwards.

| file | what it is |
|---|---|
| `plasticity.toml` | the phases (streams), factors, train and test seeds, and each arm's launch command |
| `schedule.py` | a run's schedule from the config, by seed: phase order, open-loop requests, agent sessions |
| `client.py` | the open-loop client: prompts built before the clock starts, one raw row per request |
| `launch.py` | one run (server up, drive, server down, rows and manifest written) and the sweep over the factors |
| `premise.py` | one engine's auto_tune configs per phase: is one config best everywhere |
| `score.py` | limits from the steady runs, SLO attainment, retention, adaptation time, intervals over repeats |

```bash
# agent sessions: a WekaTrace file at [run].traces (local/plasticity/agentx.jsonl)
lab plasticity schedule --phase-s 30 --seed 1201                                # look at a schedule
lab plasticity run --arm insystem-warm --train --seed 9101 --phase-s 180 --library local/plasticity/lib --out local/plasticity/runs/train-9101
lab plasticity run --arm insystem-warm --seed 1201 --phase-s 30 --library local/plasticity/lib --out local/plasticity/runs/warm-shift
lab plasticity run --arm vllm --seed 1201 --phase-s 30 --only chat --out local/plasticity/runs/vllm-steady-chat   # steady control
lab plasticity score local/plasticity/runs                                      # the table; scores.json beside the runs
lab plasticity sweep --out local/plasticity/full [--arms vllm,sglang]            # every run of [factors], then the scores
```

- On a GPU VM (`lab vm start`, `lab vm setup` with the engine's target): `bash evals/plasticity/vm-setup.sh` adds docker,
  the vLLM and SGLang images and the AgentX traces (`semianalysisai/cc-traces-weka-062126-256k`). Only a session's
  main-agent turns are replayed, up to its first turn past `[model].max_model_len`.
- `lab plasticity premise --arm vllm --out DIR --phase-s 60 --seed 1201` runs each config of vLLM's auto_tune grid on
  each phase alone and prints, per phase, the best config against the one config best over all phases.
- A shifting run takes `--shuffled` (phase order by the seed), `--rate` (rate scale) and `--sessions trickle`.
- Each row keeps the request's output text. A run directory holds `rows.jsonl.gz`, `manifest.json` (wall-clock start, seed, config, launch command, engine
  version, hardware, the client's send lag) and `server.log`. A sweep skips runs that already have a manifest.
- A steady run's first `[score].lead_in_s` seconds (10) are recorded but left out of the limits and of the arm's
  steady baseline, so a server's start does not count against it.
- Scoring needs, for each arm, a steady run of every phase at the shifting run's phase length and rate, and steady
  runs at rate 1 for the limits.

| score | how |
|---|---|
| limits | per phase and class, `--k` (2) x the fastest arm's steady median: TTFT and time per output token, TTFT alone, or completion time (`slo`) |
| attainment | share of a phase's requests inside their limits; failed, shed and timed-out requests miss; mean over phases with equal weight, the worst phase beside it |
| retention | attainment in the shifting run / the arm's own steady attainment for that phase |
| adaptation | seconds after a shift until every later `--window` (10 s) is at 90% of steady attainment or better |
| same answers | each request of a shifting run paired with the same request in the arm's steady run of that phase (requests are greedy, seed 0): the share with identical output, and per phase the median matching prefix in characters; `[score].answers_min` marks a cell FAIL below it (unset: reported only) |
| intervals | mean and 95% bootstrap interval over the repeats (test seeds) |

Dry run, no GPU (a mock engine, phases of 3 s):

```bash
lab plasticity --config tests/fixtures/plasticity_dry.toml sweep --out local/plasticity/dry --window 0.5
```
