#!/usr/bin/env bash
# Bring up the local distributed test environment: a kind cluster with the
# KubeRay operator, an S3-API object store, Postgres and an MLflow tracking
# server, plus the buckets the profiles name. Safe to run again while the
# environment exists. Prints profile paths and component versions only —
# never credential values.
#
#   up.sh          CPU environment
#   up.sh --gpu    the same, with the host's NVIDIA GPUs schedulable
#                  (nvidia.com/gpu) and CUDA builds in the project image; the
#                  host's one-time setup is in the README
set -euo pipefail

GPU=0
case "${1:-}" in
  "") ;;
  --gpu) GPU=1 ;;
  *) echo "usage: $0 [--gpu]" >&2; exit 2 ;;
esac

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CLUSTER=hpo
NAMESPACE=hpo
KUBERAY_CHART_VERSION=1.6.2
PROJECT_IMAGE=hpo-template:local
MLFLOW_IMAGE=hpo-mlflow-server:local
NVIDIA_TOOLKIT_VERSION=1.20.3-1
DEVICE_PLUGIN_CHART_VERSION=0.20.2
NODE="$CLUSTER-control-plane"
PROFILE="$ROOT/deploy/profiles/kind.cluster.env"

for tool in docker kind kubectl helm python3 sha256sum base64; do
  command -v "$tool" >/dev/null \
    || { echo "missing required tool: $tool" >&2; exit 1; }
done

node_has_gpus() {
  docker inspect -f '{{json .Mounts}}' "$NODE" 2>/dev/null \
    | grep -q nvidia-container-devices
}
# An environment brought up with GPUs keeps them on a plain re-run.
if node_has_gpus; then GPU=1; fi

KIND_CONFIG="$ROOT/deploy/kind/kind-config.yaml"
PROJECT_EXTRAS="--extra s3"
PROJECT_OUTPUT=()
if [ "$GPU" = 1 ]; then
  KIND_CONFIG="$ROOT/deploy/kind/kind-config-gpu.yaml"
  PROJECT_EXTRAS="--extra s3 --extra torch-cuda --extra xgboost"
  # The CUDA libraries are one 13 GB layer: the default gzip, on one core,
  # takes over 15 minutes.
  PROJECT_OUTPUT=(--output
    "type=image,name=$PROJECT_IMAGE,compression=zstd,compression-level=1")
fi

echo "==> kind cluster '$CLUSTER'"
if ! kind get clusters 2>/dev/null | grep -qx "$CLUSTER"; then
  kind create cluster --name "$CLUSTER" \
    --config "$KIND_CONFIG"
elif [ "$GPU" = 1 ] && ! node_has_gpus; then
  echo "error: the running environment was created without --gpu, and a" \
    "node cannot be given GPUs afterwards." >&2
  echo "Recreate it: deploy/kind/down.sh && deploy/kind/up.sh --gpu" >&2
  exit 1
fi
# Also restores the context when this kubeconfig does not have it.
kind export kubeconfig --name "$CLUSTER" -q

if [ "$GPU" = 1 ]; then
  echo "==> GPUs (toolkit $NVIDIA_TOOLKIT_VERSION," \
    "device plugin chart $DEVICE_PLUGIN_CHART_VERSION)"
  if ! docker exec "$NODE" nvidia-smi -L >/dev/null 2>&1; then
    echo "error: the kind node sees no GPU; do the host's one-time setup" \
      "(README, GPU trials on Kubernetes), then deploy/kind/down.sh and" \
      "this command again." >&2
    exit 1
  fi
  # The node's own containerd needs the NVIDIA runtime to pass GPUs on to
  # pods. Restarting containerd leaves running pods alone.
  docker exec -i -e VERSION="$NVIDIA_TOOLKIT_VERSION" "$NODE" \
    bash -euo pipefail -s >/dev/null <<'EOF'
if ! command -v nvidia-ctk >/dev/null; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends gpg curl ca-certificates
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit.gpg
  echo "deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit.gpg]" \
    "https://nvidia.github.io/libnvidia-container/stable/deb/\$(ARCH) /" \
    > /etc/apt/sources.list.d/nvidia-container-toolkit.list
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends \
    "nvidia-container-toolkit=$VERSION" \
    "nvidia-container-toolkit-base=$VERSION" \
    "libnvidia-container-tools=$VERSION" "libnvidia-container1=$VERSION"
fi
if ! grep -rqs nvidia-container-runtime /etc/containerd; then
  nvidia-ctk runtime configure --runtime=containerd --set-as-default
  systemctl restart containerd
fi
# The host's runtime masks files here for the node's own use, which stops
# the runtime inside the node from preparing a container's.
awk '$2 ~ "^/proc/driver/nvidia" {print $2}' /proc/mounts | sort -r \
  | xargs -r -n1 umount
EOF
  helm repo add nvdp https://nvidia.github.io/k8s-device-plugin >/dev/null
  helm repo update nvdp >/dev/null
  # affinity=null: the chart otherwise waits for node labels that only
  # NVIDIA's feature discovery sets.
  helm upgrade --install nvidia-device-plugin nvdp/nvidia-device-plugin \
    --version "$DEVICE_PLUGIN_CHART_VERSION" \
    --namespace nvidia-device-plugin --create-namespace \
    --set-json affinity=null --wait >/dev/null
  gpus=0
  for _ in $(seq 60); do
    gpus="$(kubectl get node "$NODE" \
      -o jsonpath='{.status.allocatable.nvidia\.com/gpu}')"
    [ "${gpus:-0}" -gt 0 ] && break
    sleep 2
  done
  if [ "${gpus:-0}" -eq 0 ]; then
    echo "error: the node advertises no nvidia.com/gpu; see kubectl -n" \
      "nvidia-device-plugin logs ds/nvidia-device-plugin" >&2
    exit 1
  fi
  echo "    $gpus GPU(s) schedulable"
fi

echo "==> KubeRay operator (chart $KUBERAY_CHART_VERSION)"
helm repo add kuberay https://ray-project.github.io/kuberay-helm/ >/dev/null
helm repo update kuberay >/dev/null
helm upgrade --install kuberay-operator kuberay/kuberay-operator \
  --version "$KUBERAY_CHART_VERSION" \
  --namespace kuberay --create-namespace --wait >/dev/null

echo "==> images"
docker build -q -f "$ROOT/deploy/image/Dockerfile" \
  --build-arg EXTRAS="$PROJECT_EXTRAS" "${PROJECT_OUTPUT[@]}" \
  -t "$PROJECT_IMAGE" "$ROOT" >/dev/null
docker build -q -f "$ROOT/deploy/image/Dockerfile.mlflow" \
  -t "$MLFLOW_IMAGE" "$ROOT" >/dev/null
kind load docker-image --name "$CLUSTER" "$PROJECT_IMAGE" "$MLFLOW_IMAGE"

echo "==> profile -> ConfigMap + Secret (values not printed)"
kubectl create namespace "$NAMESPACE" \
  --dry-run=client -o yaml | kubectl apply -f - >/dev/null
workdir="$(mktemp -d)"
trap 'rm -rf "$workdir"' EXIT
grep -vE '^[[:space:]]*(#|$)' "$PROFILE" \
  | grep -vE '^AWS_(ACCESS_KEY_ID|SECRET_ACCESS_KEY)=' > "$workdir/config.env"
grep -E '^AWS_(ACCESS_KEY_ID|SECRET_ACCESS_KEY)=' "$PROFILE" \
  > "$workdir/secret.env"
# The object store keeps its data in memory (emptyDir), so its credentials
# cannot be rotated in place: a change needs a fresh environment.
running_key="$(kubectl -n "$NAMESPACE" get secret hpo-aws \
  -o jsonpath='{.data.AWS_ACCESS_KEY_ID}' 2>/dev/null | base64 -d || true)"
running_secret="$(kubectl -n "$NAMESPACE" get secret hpo-aws \
  -o jsonpath='{.data.AWS_SECRET_ACCESS_KEY}' 2>/dev/null | base64 -d || true)"
if [ -n "$running_key$running_secret" ] && [ \
    "$running_key" != "$(sed -n 's/^AWS_ACCESS_KEY_ID=//p' "$PROFILE")" -o \
    "$running_secret" != "$(sed -n 's/^AWS_SECRET_ACCESS_KEY=//p' "$PROFILE")" ]; then
  echo "error: the credentials in $PROFILE differ from the running" \
    "environment's; the object store cannot change them in place." >&2
  echo "Recreate the environment: deploy/kind/down.sh && deploy/kind/up.sh" >&2
  exit 1
fi
kubectl -n "$NAMESPACE" create configmap hpo-profile \
  --from-env-file="$workdir/config.env" \
  --dry-run=client -o yaml | kubectl apply -f - >/dev/null
kubectl -n "$NAMESPACE" create secret generic hpo-aws \
  --from-env-file="$workdir/secret.env" \
  --dry-run=client -o yaml | kubectl apply -f - >/dev/null

access_key="$(sed -n 's/^AWS_ACCESS_KEY_ID=//p' "$PROFILE")"
secret_key="$(sed -n 's/^AWS_SECRET_ACCESS_KEY=//p' "$PROFILE")"
cat > "$workdir/identity.json" <<EOF
{"identities":[{"name":"hpo","credentials":[{"accessKey":"$access_key","secretKey":"$secret_key"}],"actions":["Admin","Read","Write","List","Tagging","CreateBucket"]}]}
EOF
kubectl -n "$NAMESPACE" create secret generic objectstore-identities \
  --from-file=identity.json="$workdir/identity.json" \
  --dry-run=client -o yaml | kubectl apply -f - >/dev/null

echo "==> manifests (Postgres, MLflow, object store)"
kubectl apply -k "$ROOT/deploy/kind" >/dev/null
# MLflow is long-running and its image tag and pod template stay the same
# across reruns: stamp the pod template with the image and profile it runs
# on, so a changed image or profile rolls it out (an unchanged one leaves
# the pod alone). The image is identified by its runtime config and layer
# digests, not its ID: the ID also covers the build time, which changes on
# every cached rebuild.
mlflow_hash="$( { docker image inspect \
  -f '{{json .Config}}{{json .RootFS.Layers}}' \
  "$MLFLOW_IMAGE"; \
  cat "$workdir/config.env" "$workdir/secret.env"; } | sha256sum | cut -c1-16)"
kubectl -n "$NAMESPACE" patch deployment mlflow --type merge -p \
  "{\"spec\":{\"template\":{\"metadata\":{\"annotations\":{\"hpo/inputs\":\"$mlflow_hash\"}}}}}" \
  >/dev/null
# rollout status, not `wait pod -l`: it also waits for the pods to exist.
kubectl -n "$NAMESPACE" rollout status deployment/objectstore \
  --timeout=300s >/dev/null

echo "==> buckets"
kubectl -n "$NAMESPACE" delete job bucket-init --ignore-not-found >/dev/null
kubectl -n "$NAMESPACE" apply -f "$ROOT/deploy/kind/bucket-job.yaml" >/dev/null
kubectl -n "$NAMESPACE" wait --for=condition=complete job/bucket-init \
  --timeout=300s >/dev/null

echo "==> waiting for readiness"
kubectl -n "$NAMESPACE" rollout status deployment/postgres \
  --timeout=300s >/dev/null
kubectl -n "$NAMESPACE" rollout status deployment/mlflow \
  --timeout=300s >/dev/null

versions="$(python3 - "$ROOT/uv.lock" <<'EOF'
import re, sys
text = open(sys.argv[1]).read()
found = {}
for pkg in ("mlflow", "ray"):
    m = re.search(rf'\[\[package\]\]\nname = "{pkg}"\nversion = "([^"]+)"', text)
    found[pkg] = m.group(1) if m else "unknown"
print(f"mlflow {found['mlflow']}, ray {found['ray']}")
EOF
)"
operator="$(helm list -n kuberay --filter '^kuberay-operator$' -o json \
  | python3 -c 'import json,sys; r=json.load(sys.stdin)[0]; print(r["chart"], "app", r["app_version"])')"

cat <<EOF

Environment ready.
  profiles:      deploy/profiles/kind.cluster.env (in-cluster)
                 deploy/profiles/kind.host.env (host, loopback ports)
  MLflow:        http://127.0.0.1:5000
  object store:  http://127.0.0.1:8333 (s3://mlflow, s3://ray-results)
  locked:        $versions
  operator:      $operator
EOF
