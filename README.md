# Whetstone

The environment for autoresearch loops that optimize LLM inference. Point it at your inference system.

- **`lab/`** — the optimization system: the agent loop and its tools, the kernel search, the correctness gate, the ledger, the sandbox and cloud GPUs
- **`evals/`** — the benchmarking suite: the real-trace corpus, the load regimes, the engine comparison, and the evals of the optimizing agent
- **`lab gpu`** — any repo's GPU runs on a spot VM that is set up, used and deleted for it (`lab/infra/cloud/gpu_job.py`):
  - `lab gpu exec CMD` and `lab gpu ssh` need nothing in the repo; `lab gpu doctor` says what the machine still needs
  - a `whetstone.toml` at the repo's root names its setup script, secrets and jobs: `lab gpu JOB` runs one (in the jail with `sandbox = true`) and brings its results to `local/runs/`
  - from Python: `import whetstone; whetstone.run("python bench.py", fetch="out")`
  - install once: `uv tool install git+https://github.com/AdvayMonga/Whetstone`
