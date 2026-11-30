"""The four-session walkthrough: fresh, warm, greedy, warm.

Runs four sessions in order against one fresh tracking store and registry,
each seeded from the parent sessions created earlier in the same run:

1. a fresh session on snapshot 6
2. a warm session on snapshot 7, seeded from session 1
3. a greedy session on snapshot 8, seeded from session 2
4. a warm session on snapshot 9, seeded from sessions 2 and 3 with gamma 0.8

After each session it prints the mode requested and run, the data version,
the best validation RMSE, the refit test scores, and the promotion decision.
CPU-only; small budgets keep the whole walkthrough to a few minutes.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

from hpo_template import session as session_mod
from hpo_template.config import SessionSettings

DEMO_DIR = Path(__file__).resolve().parent
RUNS_DIR = DEMO_DIR.parent / "demo_runs"


def _print_summary(title: str, result: session_mod.SessionResult) -> None:
    promo = result.promotion
    best = min((r.metric for r in result.rows
                if r.metric is not None and r.outcome == "completed"),
               default=None)
    def fmt(x: float | None) -> str:
        return "n/a" if x is None else f"{x:.4f}"

    print(f"=== {title} ===")
    print(f"  session:     {result.parent_run_id}")
    print(f"  mode:        requested={result.requested_mode} run={result.mode_run}"
          + (f" (fallback: {result.fallback_reason})" if result.fallback_reason else ""))
    print(f"  data:        version={result.data_version}"
          + (f" label={result.data_label}" if result.data_label else ""))
    print(f"  trials:      {len(result.rows)} "
          f"(seed shortfall={result.seed_shortfall}, dropped={result.seed_drops})")
    print(f"  best val:    {fmt(best)}")
    print(f"  test scores: champion={fmt(promo.champion_test)} "
          f"challenger={fmt(promo.challenger_test)}")
    print(f"  promotion:   {promo.decision} "
          f"(champion version {promo.champion_version})")
    print()


def main() -> int:
    sys.path.insert(0, str(DEMO_DIR.parent))
    from demo import demo_config

    if RUNS_DIR.exists():
        shutil.rmtree(RUNS_DIR)
    RUNS_DIR.mkdir(parents=True)
    tracking_uri = f"sqlite:///{RUNS_DIR / 'mlflow.db'}"

    def cfg(k: int):
        return demo_config.build_user_config(k)

    print("Bike Sharing demo: monthly snapshots, fresh -> warm -> greedy -> warm\n")

    s1 = session_mod.run(
        SessionSettings(mode="fresh", m=4, budget=12, label="snapshot-6", seed=1),
        cfg(6), tracking_uri=tracking_uri,
    )
    _print_summary("session 1: fresh on snapshot 6", s1)

    s2 = session_mod.run(
        SessionSettings(mode="warm", n=3, m=2, budget=10, label="snapshot-7",
                        parents=[s1.parent_run_id], seed=2),
        cfg(7), tracking_uri=tracking_uri,
    )
    _print_summary("session 2: warm on snapshot 7 (parents: session 1)", s2)

    s3 = session_mod.run(
        SessionSettings(mode="greedy", n=3, label="snapshot-8",
                        parents=[s2.parent_run_id], seed=3),
        cfg(8), tracking_uri=tracking_uri,
    )
    _print_summary("session 3: greedy on snapshot 8 (parents: session 2)", s3)

    s4 = session_mod.run(
        SessionSettings(mode="warm", n=3, m=2, budget=10, label="snapshot-9",
                        parents=[s2.parent_run_id, s3.parent_run_id],
                        gamma=0.8, seed=4),
        cfg(9), tracking_uri=tracking_uri,
    )
    _print_summary("session 4: warm on snapshot 9 (parents: sessions 2+3, gamma=0.8)", s4)

    print(f"Tracking store: {tracking_uri}")
    print("Inspect with: uv run mlflow ui --backend-store-uri", tracking_uri)
    return 0


if __name__ == "__main__":
    sys.exit(main())
