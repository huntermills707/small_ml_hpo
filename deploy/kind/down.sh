#!/usr/bin/env bash
# Tear the local distributed test environment down entirely: the kind
# cluster and everything in it (Postgres, MLflow, the object store, the
# KubeRay operator, all Ray clusters).
set -euo pipefail

CLUSTER=hpo

# A checked assignment: a failing query aborts instead of reading as
# "no cluster".
clusters="$(kind get clusters 2>/dev/null)"
if grep -qx "$CLUSTER" <<<"$clusters"; then
  kind delete cluster --name "$CLUSTER"
  echo "cluster '$CLUSTER' deleted"
else
  echo "no kind cluster '$CLUSTER'"
fi
