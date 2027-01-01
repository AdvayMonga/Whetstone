# Whetstone

The platform for AI research and autoresearch loops: GPU VMs, sandboxes, the run ledger and agent plumbing, with an inference-optimization lab and a benchmarking suite built on it.

- **`whetstone/`** — the platform, usable from any repo; it imports nothing from `lab/` or `evals/`
  - `gpu/`: cloud providers, one VM's lifecycle, a repo's jobs on it (`whetstone gpu`), nvidia-smi state
  - `sandbox/`: the OS jail and the Linux containers untrusted code runs in
  - `records/`: the append-only ledger, its remote store and the sync
  - `agents/`: the metering API proxy, the dollar budget and the progress log
- **`lab/`** — the inference optimization system: the agent loop and its tools, the kernel search, the config search, the correctness gate
- **`evals/`** — the benchmarking suite: the real-trace corpus, the load regimes, the engine comparison, the target specs, and the evals of the optimizing agent
- **`tests/`** — one directory per package: `tests/whetstone`, `tests/lab`, `tests/evals`
- **`whetstone gpu`** (also `lab gpu`) — any repo's GPU runs on a spot VM that is set up, used and deleted for it (`whetstone/gpu/gpu_job.py`):
  - `whetstone gpu exec CMD` and `whetstone gpu ssh` need nothing in the repo; `whetstone gpu doctor` says what the machine still needs
  - a `whetstone.toml` at the repo's root names its setup script, secrets and jobs: `whetstone gpu JOB` runs one (in the jail with `sandbox = true`) and brings its results to `local/runs/`
  - from Python: `import whetstone; whetstone.run("python bench.py", fetch="out")`
  - install once: `uv tool install git+https://github.com/AdvayMonga/Whetstone`
