#!/usr/bin/env bash
# Every `whetstone gpu` VM's bootstrap, before the repo's own [setup] script: the GPU, uv, the Hub models, and with
# --sandbox docker, the NVIDIA Container Toolkit and the jail image. Idempotent.
#   base-setup.sh [--sandbox] [MODEL...]     each model to ~/models/<the last part of its name>
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
SUDO=$([ "$(id -u)" = 0 ] && echo "" || echo sudo)
sandbox=0
[ "${1:-}" = --sandbox ] && { sandbox=1; shift; }

echo "== GPU"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

echo "== uv"
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh

for m in "$@"; do
  echo "== model $m"
  uvx --from huggingface_hub hf download "$m" --local-dir "$HOME/models/${m##*/}" >/dev/null
done

if [ "$sandbox" = 1 ]; then
  echo "== jail: docker + NVIDIA Container Toolkit + the whetstone-jail image"
  command -v docker >/dev/null || { $SUDO apt-get update -qq >/dev/null; $SUDO apt-get install -y -qq docker.io >/dev/null; }
  if ! command -v nvidia-ctk >/dev/null; then
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
      | $SUDO gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
      | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
      | $SUDO tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
    $SUDO apt-get update -qq && $SUDO apt-get install -y -qq nvidia-container-toolkit >/dev/null
    $SUDO nvidia-ctk runtime configure --runtime=docker >/dev/null && $SUDO systemctl restart docker
  fi
  [ "$(id -u)" = 0 ] || $SUDO usermod -aG docker "$USER"   # takes effect at the next login: the job's
  jail=$here; [ -f "$jail/jail.Dockerfile" ] || jail=$here/../sandbox     # copied beside this script, or this tree's
  $SUDO docker build -q -t whetstone-jail -f "$jail/jail.Dockerfile" "$jail" >/dev/null
  $SUDO docker run --rm --gpus all --network none whetstone-jail nvidia-smi -L
fi
echo "base setup done"
