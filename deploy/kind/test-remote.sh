#!/usr/bin/env bash
# Run the GPU and Kubernetes tests on a remote GPU host, before pushing:
# copies the working tree there, runs the real-device tests, brings up the
# environment with GPUs, runs the whole k8s suite on it and tears it down.
#
#   deploy/kind/test-remote.sh USER@HOST [REMOTE_DIR]
#
# KEEP=1 leaves the environment up (for inspection, or a faster next run).
# The host needs uv, docker, kind, kubectl, helm and the one-time GPU setup
# in the README; it needs no sudo here. Nothing else on it is touched: the
# cluster gets a kubeconfig of its own.
set -euo pipefail

HOST="${1:?usage: $0 USER@HOST [REMOTE_DIR]}"
DIR="${2:-hpo-template-remote-test}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# Only files git tracks or would track, so nothing git-ignored (local
# profiles with real credentials, run stores) leaves this machine.
cd "$ROOT"
files="$(mktemp)"
trap 'rm -f "$files"' EXIT
git ls-files -z --cached --others --exclude-standard \
  | while IFS= read -r -d '' f; do
      if [ -e "$f" ]; then printf '%s\0' "$f"; fi
    done | LC_ALL=C sort -zu > "$files"
ssh "$HOST" mkdir -p "$DIR"
# Files uploaded by an earlier run and since deleted here must not be tested.
# Only those are removed: the host's own files (.venv, kubeconfig) stay.
# Before the upload, so a file can also give way to a directory of its name.
rsync -a "$files" "$HOST:$DIR/.uploaded-files.new"
ssh "$HOST" "cd $(printf %q "$DIR") && touch .uploaded-files \
  && LC_ALL=C comm -z -23 .uploaded-files .uploaded-files.new \
    | xargs -0 -r rm -f -- \
  && mv .uploaded-files.new .uploaded-files"
rsync -a --from0 --files-from="$files" ./ "$HOST:$DIR/"

ssh -o ServerAliveInterval=30 "$HOST" "DIR=$(printf %q "$DIR") KEEP=${KEEP:-} bash -s" <<'EOF'
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH" KERAS_BACKEND=torch
cd "$DIR"
export KUBECONFIG="$PWD/.kube-kind-hpo"

uv sync --locked --extra s3 --extra torch-cuda --extra xgboost --extra keras
status=0
.venv/bin/python -m pytest -m gpu -v -rs || status=1

cleanup() {
  if [ -n "$KEEP" ]; then
    echo "KEEP: environment left up (KUBECONFIG=$KUBECONFIG)"
  else
    deploy/kind/down.sh
  fi
}
trap cleanup EXIT
deploy/kind/up.sh --gpu
K8S_REQUIRE_ENVIRONMENT=1 K8S_REQUIRE_GPU=1 \
  .venv/bin/python -m pytest -m k8s -v -rs || status=1
exit "$status"
EOF
