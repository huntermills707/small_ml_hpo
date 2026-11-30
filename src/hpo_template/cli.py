"""`hpo run` command-line interface.

Design D1: one entry point, `hpo run`, whose flags map onto
:class:`SessionSettings`. The user module (loader, hook, search space, fixed
params, metric, columns, windows) comes from ``--config`` (default
``user_config.py`` in the working directory).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from hpo_template import session as session_mod
from hpo_template.config import SessionSettings, load_user_config
from hpo_template.seeds import OUTCOME_COMPLETED

MODES = ("fresh", "warm", "greedy")
POLICIES = ("fresh", "defaults")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hpo",
        description="Small-data HPO template: fresh / warm / greedy sessions "
                    "with champion-challenger promotion.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run", help="run one HPO session")
    run_p.add_argument("--mode", required=True, choices=MODES,
                       help="session mode")
    run_p.add_argument("--parents", nargs="*", default=[],
                       metavar="RUN_ID", help="parent session run IDs for seeds")
    run_p.add_argument("--n", type=int, default=1,
                       help="number of seed configs (warm/greedy)")
    run_p.add_argument("--m", type=int, default=0,
                       help="number of random startup trials (fresh/warm)")
    run_p.add_argument("--budget", type=int, default=0,
                       help="total trial budget (fresh/warm)")
    run_p.add_argument("--gamma", type=float, default=0.8,
                       help="age discount factor in (0, 1]")
    run_p.add_argument("--label", default=None, help="human-readable data label")
    run_p.add_argument("--policy", choices=POLICIES, default="defaults",
                       help="added-hyperparameter policy for warm/greedy seeds")
    run_p.add_argument("--allow-no-baseline", action="store_true",
                       help="promote even if the champion config is not runnable")
    run_p.add_argument("--config", default="user_config.py",
                       help="path to the user config module")
    run_p.add_argument("--tracking-uri", default=None,
                       help="MLflow tracking URI (default: sqlite mlflow.db "
                            "under ./mlruns)")
    run_p.add_argument("--seed", type=int, default=0,
                       help="session random seed")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        settings = SessionSettings(
            mode=args.mode,
            n=args.n,
            m=args.m,
            budget=args.budget,
            parents=list(args.parents),
            gamma=args.gamma,
            label=args.label,
            policy=args.policy,
            allow_no_baseline=args.allow_no_baseline,
            seed=args.seed,
        )
        user_cfg = None
        try:
            user_cfg = load_user_config(args.config)
        except Exception as exc:
            print(f"failed to load user config '{args.config}': {exc}",
                  file=sys.stderr)
            return 1
        # Design: the template documents local SQLite; a file store is only
        # used when the user explicitly asks for one.
        tracking_uri = (
            args.tracking_uri
            or os.environ.get("MLFLOW_TRACKING_URI")
            or f"sqlite:///{Path.cwd() / 'mlruns' / 'mlflow.db'}"
        )
        try:
            result = session_mod.run(settings, user_cfg, tracking_uri=tracking_uri)
        except Exception as exc:
            print(f"hpo run failed: {exc}", file=sys.stderr)
            return 1
        best_vals = [r.metric for r in result.rows
                     if r.metric is not None and r.outcome == OUTCOME_COMPLETED]
        best = (min if user_cfg.metric.direction == "minimize" else max)(
            best_vals, default=None
        )
        print(f"session:     {result.parent_run_id}")
        print(f"mode:        requested={result.requested_mode} "
              f"run={result.mode_run}"
              + (f" (fallback: {result.fallback_reason})"
                 if result.fallback_reason else ""))
        print(f"data:        version={result.data_version}"
              + (f" label={result.data_label}" if result.data_label else ""))
        print(f"trials:      {len(result.rows)} "
              f"(shortfall={result.seed_shortfall}, dropped={result.seed_drops})")
        print(f"best val:    {best}")
        print(f"promotion:   {result.promotion.decision} "
              f"(champion version {result.promotion.champion_version})")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
