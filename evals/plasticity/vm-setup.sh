#!/usr/bin/env bash
# What the plasticity benchmark needs on a GPU VM beyond its target's own setup (`lab vm setup`): docker with the
# GPU runtime, the vLLM and SGLang images, and the AgentX traces. Idempotent. Run on the VM, in this environment.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)

bash "$root/lab/infra/cloud/base-setup.sh" --sandbox      # docker with the GPU runtime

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
