"""Submit one walkthrough session to the kind environment as a RayJob.

Each session runs on its own RayCluster (created for the job and shut down
after it), so sessions share state only through the tracking server and the
object store. The head runs no trials (``num-cpus: 0``) and is the only Ray
pod started with object-store credentials; two 2-CPU workers run the trials.
Ray Tune still forwards the head's ``AWS_*`` credentials to each trial
actor's runtime env, so trial processes on the workers receive them.

Usage:
    python deploy/kind/submit.py --name hpo-run-s1 --session 1 \
        --namespace myrun [--n-trials 4] [--step-budget 20] \
        [--max-concurrent-trials 2] [--cpus-per-trial 2] [--timeout 1800]

Prints a JSON object with the RayJob's ``name``, ``jobStatus`` and
``rayClusterName`` once the job reaches a terminal state.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

NAMESPACE = "hpo"
# Every kubectl call names the kind cluster's context, so a different
# current context can never be read or modified by mistake.
KUBE_CONTEXT = "kind-hpo"
PROJECT_IMAGE = "hpo-template:local"
RAY_VERSION = "2.60.1"
TTL_SECONDS = 900  # long enough for tests to read status and logs
OBJECT_STORE_MEMORY = 536870912  # 512MiB per Ray node
SHM_SIZE = "768Mi"
WORKER_MEMORY = "3Gi"
GPU_WORKER_MEMORY = "6Gi"  # each process using CUDA holds a few GB itself

RAYJOB_TEMPLATE = """\
apiVersion: ray.io/v1
kind: RayJob
metadata:
  name: {name}
  namespace: {k8s_namespace}
spec:
  entrypoint: {entrypoint}
  # The operator submits through the dashboard API; the default
  # K8sJobMode submitter pod would need CPU the two test clusters
  # already claim on a small node.
  submissionMode: HTTPMode
  shutdownAfterJobFinishes: true
  ttlSecondsAfterFinished: {ttl}
  rayClusterSpec:
    rayVersion: "{ray_version}"
    headGroupSpec:
      rayStartParams:
        num-cpus: "0"
        object-store-memory: "{osm}"
      template:
        spec:
          containers:
          - name: ray-head
            image: {image}
            imagePullPolicy: IfNotPresent
            env:
            - name: OMP_NUM_THREADS
              value: "2"
            envFrom:
            - configMapRef:
                name: hpo-profile
            - secretRef:
                name: hpo-aws
            # Requests are kept small so two RayJobs fit a 4-vCPU CI
            # runner next to the control plane and services (~1.5 CPU);
            # the limits still let a pod burst to the full size.
            resources:
              requests:
                cpu: 100m
                memory: 512Mi
              limits:
                cpu: "2"
                memory: 4Gi
            volumeMounts:
            - name: dshm
              mountPath: /dev/shm
{head_cm_mount}          volumes:
          - name: dshm
            emptyDir:
              medium: Memory
              sizeLimit: {shm}
{head_cm_volume}    workerGroupSpecs:
    - groupName: workers
      replicas: 2
      minReplicas: 2
      maxReplicas: 2
      rayStartParams:
        # Stated explicitly: Ray's logical CPUs stay 2 per worker whatever
        # the (deliberately small) CPU request below is.
        num-cpus: "2"
        object-store-memory: "{osm}"
      template:
        spec:
          containers:
          - name: ray-worker
            image: {image}
            imagePullPolicy: IfNotPresent
            env:
            - name: OMP_NUM_THREADS
              value: "2"
            envFrom:
            - configMapRef:
                name: hpo-profile
            resources:
              requests:
                cpu: 250m
                memory: 1Gi
              limits:
                cpu: "2"
                memory: {worker_memory}
{worker_gpu}            volumeMounts:
            - name: dshm
              mountPath: /dev/shm
          volumes:
          - name: dshm
            emptyDir:
              medium: Memory
              sizeLimit: {shm}
"""


def kubectl(*args: str, input_text: str | None = None,
            timeout: float = 120) -> str:
    try:
        result = subprocess.run(
            ["kubectl", "--context", KUBE_CONTEXT, *args], input=input_text,
            capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(
            f"kubectl {' '.join(args)} did not finish within {timeout:.0f}s"
        ) from exc
    if result.returncode != 0:
        raise RuntimeError(
            f"kubectl {' '.join(args)} failed: {result.stderr.strip()}"
        )
    return result.stdout


def build_entrypoint(session: int, namespace: str, *,
                     n_trials: int | None = None,
                     max_concurrent_trials: int | None = None,
                     cpus_per_trial: int | None = None,
                     step_budget: int | None = None) -> str:
    # No shell syntax (&&, pipes): the job submission path does not
    # reliably preserve it. run_demo.py puts its parent directory on
    # sys.path itself.
    parts = [
        "python /app/demo/run_demo.py",
        f"--session {session}",
        f"--namespace {namespace}",
    ]
    for flag, value in (("--n-trials", n_trials),
                        ("--max-concurrent-trials", max_concurrent_trials),
                        ("--cpus-per-trial", cpus_per_trial),
                        ("--step-budget", step_budget)):
        if value is not None:
            parts.append(f"{flag} {value}")
    return " ".join(parts)


def render_rayjob(name: str, entrypoint: str, *,
                  head_configmap: str | None = None,
                  head_configmap_mount: str = "/app/tests/k8s",
                  gpus_per_worker: int = 0) -> str:
    """The RayJob manifest. ``head_configmap`` mounts a ConfigMap into the
    head pod (where the job's driver runs), so test entrypoint scripts can
    be shipped without baking them into the image. ``gpus_per_worker``
    reserves whole GPUs for each worker pod (``up.sh --gpu``); KubeRay
    advertises them to Ray from the pod's limits, and the head gets none."""
    if head_configmap:
        head_cm_mount = (
            "            - name: head-configmap\n"
            f"              mountPath: {head_configmap_mount}\n"
            "              readOnly: true\n"
        )
        head_cm_volume = (
            "          - name: head-configmap\n"
            "            configMap:\n"
            f"              name: {head_configmap}\n"
        )
    else:
        head_cm_mount = ""
        head_cm_volume = ""
    return RAYJOB_TEMPLATE.format(
        name=name,
        k8s_namespace=NAMESPACE,
        entrypoint=json.dumps(entrypoint),
        ttl=TTL_SECONDS,
        ray_version=RAY_VERSION,
        image=PROJECT_IMAGE,
        osm=OBJECT_STORE_MEMORY,
        shm=SHM_SIZE,
        worker_memory=GPU_WORKER_MEMORY if gpus_per_worker else WORKER_MEMORY,
        worker_gpu=(f"                nvidia.com/gpu: {gpus_per_worker}\n"
                    if gpus_per_worker else ""),
        head_cm_mount=head_cm_mount,
        head_cm_volume=head_cm_volume,
    )


def apply(name: str, entrypoint: str, *,
          head_configmap: str | None = None,
          gpus_per_worker: int = 0) -> None:
    """Render and apply the RayJob (it starts running)."""
    kubectl("apply", "-f", "-",
            input_text=render_rayjob(name, entrypoint,
                                     head_configmap=head_configmap,
                                     gpus_per_worker=gpus_per_worker))


def wait(name: str, *, timeout: float = 1800, poll: float = 5.0) -> dict:
    """Wait for the RayJob's terminal status; return it with the cluster.

    Returns the RayJob's name, jobStatus and rayClusterName. Raises on
    kubectl errors and on timeout (a job that never finishes is an
    environment problem, not a session result).
    """
    deadline = time.monotonic() + timeout
    while True:
        status = json.loads(
            kubectl("-n", NAMESPACE, "get", "rayjob", name, "-o", "json",
                    timeout=max(1.0, deadline - time.monotonic()))
        ).get("status", {})
        job_status = status.get("jobStatus")
        if job_status in ("SUCCEEDED", "FAILED", "STOPPED"):
            return {
                "name": name,
                "jobStatus": job_status,
                "rayClusterName": status.get("rayClusterName"),
            }
        if status.get("jobDeploymentStatus") == "ValidationFailed":
            raise RuntimeError(f"RayJob {name} failed validation: {status}")
        if time.monotonic() > deadline:
            raise TimeoutError(
                f"RayJob {name} did not finish within {timeout:.0f}s "
                f"(last status: {status})"
            )
        time.sleep(poll)


def submit(name: str, entrypoint: str, *, timeout: float = 1800,
           poll: float = 5.0, head_configmap: str | None = None) -> dict:
    """Apply the RayJob and wait for a terminal job status."""
    apply(name, entrypoint, head_configmap=head_configmap)
    return wait(name, timeout=timeout, poll=poll)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True,
                        help="RayJob name (unique per submission)")
    parser.add_argument("--session", type=int, required=True)
    parser.add_argument("--namespace", required=True,
                        help="walkthrough namespace (demo --namespace)")
    parser.add_argument("--n-trials", type=int, default=None)
    parser.add_argument("--max-concurrent-trials", type=int, default=None)
    parser.add_argument("--cpus-per-trial", type=int, default=None)
    parser.add_argument("--step-budget", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=1800)
    args = parser.parse_args(argv)

    entrypoint = build_entrypoint(
        args.session, args.namespace,
        n_trials=args.n_trials,
        max_concurrent_trials=args.max_concurrent_trials,
        cpus_per_trial=args.cpus_per_trial,
        step_budget=args.step_budget,
    )
    result = submit(args.name, entrypoint, timeout=args.timeout)
    print(json.dumps(result))
    return 0 if result["jobStatus"] == "SUCCEEDED" else 1


if __name__ == "__main__":
    sys.exit(main())
