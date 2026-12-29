#!/usr/bin/env bash
# Every `lab gpu` VM's bootstrap, before the repo's own [setup] script: the GPU, uv, the Hub models. Idempotent.
#   base-setup.sh [MODEL...]     each to ~/models/<the last part of its name>
set -euo pipefail

echo "== GPU"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

echo "== uv"
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh

for m in "$@"; do
  echo "== model $m"
  uvx --from huggingface_hub hf download "$m" --local-dir "$HOME/models/${m##*/}" >/dev/null
done
echo "base setup done"
