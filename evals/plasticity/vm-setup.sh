#!/usr/bin/env bash
# What the plasticity benchmark needs on a GPU VM beyond its target's own setup (`lab vm setup`): docker with the
# GPU runtime, the vLLM and SGLang images, and the AgentX traces. Idempotent. Run on the VM, in this environment.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)

echo "== docker + NVIDIA Container Toolkit"
command -v docker >/dev/null || sudo apt-get install -y -qq docker.io >/dev/null
if ! command -v nvidia-ctk >/dev/null; then
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#' \
    | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
  sudo apt-get update -qq >/dev/null && sudo apt-get install -y -qq nvidia-container-toolkit >/dev/null
fi
sudo nvidia-ctk runtime configure --runtime=docker >/dev/null && sudo systemctl restart docker
sudo docker run --rm --gpus all ubuntu:24.04 nvidia-smi -L

echo "== images"
images=$(grep -o '[a-z]*/[a-z-]*:v[0-9.]*' "$here/plasticity.toml" | sort -u)
for img in $images; do sudo docker pull -q "$img" & done
wait

echo "== AgentX traces (WekaTrace)"
mkdir -p "$root/local/plasticity"
[ -s "$root/local/plasticity/agentx.jsonl" ] || curl -fsSL -o "$root/local/plasticity/agentx.jsonl" \
  https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k/resolve/main/traces.jsonl
wc -l "$root/local/plasticity/agentx.jsonl"
echo "plasticity setup done"
