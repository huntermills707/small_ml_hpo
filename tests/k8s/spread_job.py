"""Entrypoint for the distributed test: wait for both workers, then run.

The RayJob is submitted once KubeRay reports the cluster ready, but the
test asserts that trials ran on two worker nodes, so it does not rely on
that: this gate blocks until ``--workers`` Ray nodes with CPUs are alive,
then replaces itself with the walkthrough driver (remaining arguments are
passed through). Each worker has 2 logical CPUs and the test runs 2-CPU
trials two at a time on a head with none, so with both workers present the
two concurrent trials necessarily land on different workers.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

DEMO = "/app/demo/run_demo.py"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=600)
    args, rest = parser.parse_known_args()

    import ray

    ray.init()
    deadline = time.monotonic() + args.timeout
    while True:
        workers = [
            n for n in ray.nodes()
            if n["Alive"] and n["Resources"].get("CPU", 0) > 0
        ]
        if len(workers) >= args.workers:
            break
        if time.monotonic() > deadline:
            print(f"only {len(workers)} of {args.workers} worker nodes "
                  f"joined within {args.timeout:.0f}s", file=sys.stderr)
            sys.exit(4)
        time.sleep(2)
    ray.shutdown()
    print(f"{len(workers)} worker nodes alive; starting the walkthrough",
          flush=True)
    os.execv(sys.executable, [sys.executable, DEMO, *rest])


if __name__ == "__main__":
    main()
