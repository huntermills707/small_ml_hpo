"""The four-session walkthrough: fresh, warm, greedy, warm.

Runs four sessions in order against one fresh tracking store and registry,
each seeded from the parent sessions created earlier in the same run:

1. a fresh session on snapshot 6
2. a warm session on snapshot 7, seeded from session 1
3. a greedy session on snapshot 8, seeded from session 2
4. a warm session on snapshot 9, seeded from sessions 2 and 3 with gamma 0.8

Each session is fitted, promoted on its test month, and summarized.
CPU-only; small budgets keep the whole walkthrough to a few minutes.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

DEMO_DIR = Path(__file__).resolve().parent
RUNS_DIR = DEMO_DIR.parent / "demo_runs"


def run_session(k: int, tracking_uri: str, *, data_home=None, **kwargs):
    """One demo session: fit, promote on the test month, print the summary."""
    from demo import demo_config

    search, data = demo_config.make_search(
        k, tracking_uri, data_home=data_home, **kwargs
    )
    search.fit(data.X_fit, data.y_fit)
    search.promote(data.X_test, data.y_test)
    print(f"=== session on snapshot {k} ({search.mode} mode) ===")
    search.summary()
    print()
    return search


def run_walkthrough(
    tracking_uri: str,
    data_home=None,
    *,
    fresh_trials: int = 12,
    warm_trials: int = 10,
    n_seeds: int = 3,
    step_budget: int | None = None,
) -> list:
    """The four-session walkthrough, in order, chained by parent run IDs."""
    from demo import demo_config

    budget = {} if step_budget is None else {"step_budget": step_budget}
    s1 = run_session(
        6, tracking_uri, data_home=data_home, mode="fresh",
        n_trials=fresh_trials, n_startup_trials=4, seed=1, **budget,
    )
    s2 = run_session(
        7, tracking_uri, data_home=data_home, mode="warm",
        parents=[s1.parent_run_id_], n_seeds=n_seeds,
        n_startup_trials=2, n_trials=warm_trials, seed=2, **budget,
    )
    s3 = run_session(
        8, tracking_uri, data_home=data_home, mode="greedy",
        parents=[s2.parent_run_id_], n_seeds=n_seeds, seed=3, **budget,
    )
    s4 = run_session(
        9, tracking_uri, data_home=data_home, mode="warm",
        parents=[s2.parent_run_id_, s3.parent_run_id_], n_seeds=n_seeds,
        n_startup_trials=2, n_trials=warm_trials, gamma=0.8, seed=4, **budget,
    )
    return [s1, s2, s3, s4]


def main() -> int:
    sys.path.insert(0, str(DEMO_DIR.parent))

    if RUNS_DIR.exists():
        shutil.rmtree(RUNS_DIR)
    RUNS_DIR.mkdir(parents=True)
    tracking_uri = f"sqlite:///{RUNS_DIR / 'mlflow.db'}"

    print("Bike Sharing demo: monthly snapshots, fresh -> warm -> greedy -> warm\n")
    run_walkthrough(tracking_uri)

    print(f"Tracking store: {tracking_uri}")
    print("Inspect with: uv run mlflow ui --backend-store-uri", tracking_uri)
    return 0


if __name__ == "__main__":
    sys.exit(main())
