# Whetstone

The environment for autoresearch loops that optimize LLM inference. Point it at your inference system.

- **`lab/`** — the optimization system: the agent loop and its tools, the kernel search, the correctness gate, the ledger, the sandbox and cloud GPUs
- **`evals/`** — the benchmarking suite: the real-trace corpus, the load regimes, the engine comparison, and the evals of the optimizing agent
- **`lab gpu JOB`** — any repo's GPU runs: a `whetstone.toml` at its root names its setup script, secrets and jobs; one command starts a spot VM, sets it up, runs the job (in the jail with `sandbox = true`), brings the results back and deletes the VM. `lab gpu exec CMD` and `lab gpu ssh` are the ad hoc forms (`lab/infra/cloud/job.py`). Install once: `uv tool install -e .`
