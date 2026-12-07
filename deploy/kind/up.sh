#!/usr/bin/env bash
# Bring up the local distributed test environment: a kind cluster with the
# KubeRay operator, an S3-API object store, Postgres and an MLflow tracking
# server, plus the buckets the profiles name. Safe to run again while the
# environment exists. Prints profile paths and component versions only —
# never credential values.
set -euo pipefail

CLUSTER=hpo
NAMESPACE=hpo
KUBERAY_CHART_VERSION=1.6.2
PROJECT_IMAGE=hpo-template:local
MLFLOW_IMAGE=hpo-mlflow-server:local

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PROFILE="$ROOT/deploy/profiles/kind.cluster.env"

for tool in docker kind kubectl helm python3 sha256sum base64; do
  command -v "$tool" >/dev/null \
    || { echo "missing required tool: $tool" >&2; exit 1; }
done

echo "==> kind cluster '$CLUSTER'"
if ! kind get clusters 2>/dev/null | grep -qx "$CLUSTER"; then
  kind create cluster --name "$CLUSTER" \
    --config "$ROOT/deploy/kind/kind-config.yaml"
fi
kubectl config use-context "kind-$CLUSTER" >/dev/null

echo "==> KubeRay operator (chart $KUBERAY_CHART_VERSION)"
helm repo add kuberay https://ray-project.github.io/kuberay-helm/ >/dev/null
helm repo update kuberay >/dev/null
helm upgrade --install kuberay-operator kuberay/kuberay-operator \
  --version "$KUBERAY_CHART_VERSION" \
  --namespace kuberay --create-namespace --wait >/dev/null

echo "==> images"
docker build -q -f "$ROOT/deploy/image/Dockerfile" \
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
