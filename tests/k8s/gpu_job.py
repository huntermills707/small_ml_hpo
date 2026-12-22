"""Entrypoint for the GPU cluster test: GPU searches on GPU worker pods.

Runs on a head without a GPU. Waits for ``--workers`` Ray nodes with one,
then runs a search per case, each in the experiment ``<namespace>_<case>``:
whole GPUs with XGBoost and with the skorch recipe, and half GPUs with
XGBoost. Two whole-GPU trials run at once, so with one GPU per worker they
land on different workers.
"""

from __future__ import annotations

import argparse
import sys
import time

sys.path.insert(0, "/app")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from optuna.distributions import FloatDistribution  # noqa: E402


class Linear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(2, 1)

    def forward(self, x):
        return self.lin(x.float()).reshape(-1)


def wait_for_gpu_nodes(count: int, timeout: float) -> None:
    import ray

    ray.init()
    deadline = time.monotonic() + timeout
    while True:
        nodes = [n for n in ray.nodes()
                 if n["Alive"] and n["Resources"].get("GPU", 0) > 0]
        if len(nodes) >= count:
            break
        if time.monotonic() > deadline:
            sys.exit(f"only {len(nodes)} of {count} GPU nodes joined "
                     f"within {timeout:.0f}s")
        time.sleep(2)
    print(f"{len(nodes)} GPU nodes alive", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    wait_for_gpu_nodes(args.workers, args.timeout)

    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBRegressor

    from hpo_template import HoldoutSearch
    from hpo_template.stepwise import StepwisePipeline
    from recipes.skorch_step import StepNeuralNetRegressor

    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 2)).astype("float32")
    y = (2 * X[:, 0] - X[:, 1]).astype("float32")

    def xgb():
        return XGBRegressor(n_estimators=20)

    def net():
        return StepNeuralNetRegressor(
            Linear, max_epochs=20, lr=0.05, verbose=0, train_split=None,
            step_seed=0)

    rate = FloatDistribution(0.01, 0.3)
    cases = {
        "xgboost": (xgb, "learning_rate", {"cpu": 2, "gpu": 1}, 2),
        "skorch": (net, "lr", {"cpu": 2, "gpu": 1}, 2),
        "fractional": (xgb, "learning_rate", {"cpu": 1, "gpu": 0.5}, 4),
    }
    for case, (make, param, resources, concurrent) in cases.items():
        search = HoldoutSearch(
            StepwisePipeline([("scale", StandardScaler()),
                              ("model", make())]),
            {f"model__{param}": rate}, n_trials=4, max_iter=20,
            grace_period=5, max_concurrent_trials=concurrent,
            resources_per_trial=resources,
            experiment_name=f"{args.namespace}_{case}").fit(X, y)
        # the refit on this GPU-less head must still predict
        assert np.isfinite(search.predict(X)).all()
        print(f"case {case} done", flush=True)


if __name__ == "__main__":
    main()
