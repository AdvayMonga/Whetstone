#!/usr/bin/env bash
# A fresh GPU VM made ready for the kernel agents on insystem (`lab.kernels.agents.engine.job`). Idempotent.
# Arg: the engine tree on the VM (insystem). Its .venv links to ~/venvs/lab, this environment's interpreter;
# ~/venvs/ref runs the reference model; the weights are ~/models/gpt-oss-20b, the reference answers beside them.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
env_dir=$(cd "$here/../.." && pwd)
cd "$1"
export PATH="/usr/local/cuda/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
MODEL=$HOME/models/gpt-oss-20b

echo "== GPU"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

echo "== toolchain"
sudo apt-get update -qq >/dev/null
sudo apt-get install -y -qq build-essential pkg-config git curl python3-dev >/dev/null
command -v cargo >/dev/null || curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal >/dev/null
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
command -v nebius >/dev/null || [ -x "$HOME/.nebius/bin/nebius" ] \
  || curl -sSL https://storage.eu-north1.nebius.cloud/cli/install.sh | bash >/dev/null   # the VM stopping itself
nvcc --version | tail -1
ncu --version | head -1

echo "== interpreters"
[ -x "$HOME/venvs/lab/bin/python" ] || uv venv -q -p 3.12 "$HOME/venvs/lab"
[ -e .venv ] || ln -s "$HOME/venvs/lab" .venv
uv pip install -q --python .venv/bin/python -e "$env_dir[agents,kernel-search,store]"
[ -x "$HOME/venvs/ref/bin/python" ] || uv venv -q -p 3.12 "$HOME/venvs/ref"
uv pip install -q --python "$HOME/venvs/ref/bin/python" torch transformers accelerate huggingface_hub kernels

echo "== weights"
"$HOME/venvs/ref/bin/python" -c "from huggingface_hub import snapshot_download as s; s('openai/gpt-oss-20b', local_dir='$MODEL')" >/dev/null

echo "== the engine built, its kernels, the reference answers, the check in every mode"
bash tools/gpu-golden.sh "$MODEL" "$HOME/venvs/ref/bin/python" > "$HOME/golden.log" 2>&1 \
  || { tail -40 "$HOME/golden.log"; echo "the engine fails its own check: this machine cannot be used"; exit 1; }
echo "== reference implementations"
if [ ! -d "$HOME/reference/triton_kernels" ]; then      # the MXFP4 MoE kernels vLLM serves gpt-oss with
  rm -rf /tmp/triton && git clone -q --depth 1 https://github.com/triton-lang/triton /tmp/triton
  mkdir -p "$HOME/reference" && cp -r /tmp/triton/python/triton_kernels "$HOME/reference/triton_kernels"
fi
ls "$HOME/reference" 2>/dev/null || echo "none"
echo "setup done"
