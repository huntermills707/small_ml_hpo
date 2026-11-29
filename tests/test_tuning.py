"""Tests for trainable.py and tuning.py (tasks 5.1-5.2)."""

from types import SimpleNamespace

import pytest
from ray import tune

from hpo_template import tracking
from hpo_template.config import SessionSettings
from hpo_template.seeds import Candidate
from hpo_template.space import to_tune
from hpo_template.trainable import lightgbm_trial
from hpo_template.tuning import TrialRecorder, build_searcher, run_tuning
from tests.conftest import good_seed


def _candidate(config: dict, trial_id: str = "t1") -> Candidate:
    return Candidate(
        config=config, percentile=1.0, effective_score=1.0,
        session_id="s1", trial_id=trial_id, rank=1, age=0,
    )


def _run_config(tmp_path, name: str):
    return tune.RunConfig(storage_path=str(tmp_path), name=name, verbose=0)


class _ProgressRecorder(tune.Callback):
    """Records every intermediate result per trial."""

    def __init__(self) -> None:
        self.by_trial: dict[str, list[int]] = {}

    def on_trial_result(self, iteration, trials, trial, result, **info):
        self.by_trial.setdefault(str(trial.trial_id), []).append(
            result.get("training_iteration", -1)
        )


# --- 5.1 single trial ------------------------------------------------------

def test_single_trial_reports_every_round(tiny_prepared, tiny_user_config, tmp_path):
    recorder = _ProgressRecorder()
    trainable = tune.with_parameters(
        lightgbm_trial,
        data=tiny_prepared,
        fixed_params=tiny_user_config.fixed_params,
        metric_name="rmse",
        num_boost_round=tiny_user_config.num_boost_round,
        early_stopping_rounds=tiny_user_config.early_stopping_rounds,
        seed=0,
    )
    tuner = tune.Tuner(
        trainable,
        param_space=to_tune(tiny_user_config.space),
        tune_config=tune.TuneConfig(
            search_alg=tune.search.basic_variant.BasicVariantGenerator(
                points_to_evaluate=[good_seed()]
            ),
            num_samples=1,
            metric="rmse",
            mode="min",
        ),
        run_config=tune.RunConfig(
            storage_path=str(tmp_path), name="single", verbose=0,
            callbacks=[recorder],
        ),
    )
    grid = tuner.fit()
    result = grid[0]
    assert result.metrics["outcome"] == "completed"
    assert result.metrics["best_iteration"] >= 1
    assert result.metrics["rmse"] > 0

    iterations = recorder.by_trial[str(result.metrics["trial_id"])]
    assert iterations[0] == 1
    assert iterations == list(range(1, iterations[-1] + 1)), (
        "metric must be reported every training round"
    )


# --- 5.2a warm ordering ----------------------------------------------------

def test_searcher_startup_threshold_counts_seeds_and_m(tiny_space):
    seeds = [_candidate(good_seed()), _candidate(good_seed(lr=0.08), "t2")]
    searcher = build_searcher(tiny_space, "rmse", "min", seeds, m=3, seed=1)
    # proposal-based startup (design D3): seeds + m random, then guided
    assert searcher._sampler._startup_proposals == 2 + 3
    assert searcher._sampler._constant_liar
    assert searcher._points_to_evaluate == [c.config for c in seeds]


def test_warm_run_proposes_seeds_then_random_then_tpe(
    tiny_prepared, tiny_user_config, tmp_path
):
    seed_cfgs = [good_seed(), good_seed(lr=0.08, leaves=12)]
    seeds = [_candidate(seed_cfgs[0], "t1"), _candidate(seed_cfgs[1], "t2")]
    settings = SessionSettings(mode="warm", n=2, m=3, budget=8,
                               parents=["s1"], gamma=0.8, seed=3)
    _, recorder = run_tuning(
        "warm", tiny_user_config, tiny_prepared, settings, seeds,
        max_concurrent=1, grace_period=30,  # no pruning: order is what we test
        run_config=_run_config(tmp_path, "warm_order"),
    )
    records = recorder.records
    assert len(records) == 8
    # Seeds are proposed first, in order (trial-start order == proposal
    # order at concurrency 1).
    assert records[0].config == seed_cfgs[0]
    assert records[1].config == seed_cfgs[1]
    later_configs = [r.config for r in records[2:]]
    assert all(c not in (seed_cfgs[0], seed_cfgs[1]) for c in later_configs)
    assert all(set(c) == set(seed_cfgs[0]) for c in later_configs)
    assert all(r.outcome(30) == "completed" for r in records)


# --- 5.2b greedy runs only the seeds ----------------------------------------

def test_greedy_runs_exactly_the_seeds_unpruned(
    tiny_prepared, tiny_user_config, tmp_path
):
    seed_cfgs = [good_seed(), good_seed(lr=0.08, leaves=12), good_seed(lr=0.03)]
    seeds = [_candidate(c, f"t{i}") for i, c in enumerate(seed_cfgs)]
    settings = SessionSettings(mode="greedy", n=3, parents=["s1"])
    _, recorder = run_tuning(
        "greedy", tiny_user_config, tiny_prepared, settings, seeds,
        run_config=_run_config(tmp_path, "greedy"),
    )
    records = recorder.records
    assert len(records) == 3
    assert sorted(tuple(sorted(r.config.items())) for r in records) == \
        sorted(tuple(sorted(c.items())) for c in seed_cfgs)
    for r in records:
        assert r.outcome(30) == "completed"
        assert r.training_iteration > 0  # ran to its own stopping rule


# --- 5.2c fresh prunes a clearly bad config ---------------------------------

def test_fresh_prunes_clearly_bad_config(
    tiny_prepared, tiny_user_config, tmp_path
):
    settings = SessionSettings(mode="fresh", m=6, budget=10, seed=5)
    _, recorder = run_tuning(
        "fresh", tiny_user_config, tiny_prepared, settings, seeds=[],
        grace_period=5, reduction_factor=2,
        run_config=_run_config(tmp_path, "fresh_prune"),
    )
    records = recorder.records
    assert len(records) == 10
    outcomes = [r.outcome(30) for r in records]
    assert "pruned" in outcomes, f"expected a pruned trial, got {outcomes}"
    assert outcomes.count("completed") >= 1


# --- review regressions ------------------------------------------------------

def test_error_before_start_creates_one_failed_record():
    recorder = TrialRecorder()
    trial = SimpleNamespace(trial_id="abc123", config=good_seed())
    recorder.on_trial_error(0, [], trial)
    recorder.on_trial_start(0, [], trial)
    assert len(recorder.records) == 1
    assert recorder.records[0].outcome(30) == "failed"


def test_mae_metric_trials_complete(tiny_prepared, tiny_space, tmp_path):
    """LightGBM canonicalizes mae->l1; trials must still report and complete."""
    from hpo_template.config import MetricConfig, UserConfig
    from hpo_template.data import SplitConfig

    cfg = UserConfig(
        loader=lambda: None,
        space=tiny_space,
        fixed_params={"objective": "regression", "metric": "mae", "verbosity": -1},
        metric=MetricConfig(name="mae", direction="minimize"),
        time_col="month", target_col="y",
        split=SplitConfig(val_window=1, test_window=1),
        num_boost_round=30, early_stopping_rounds=8,
    )
    settings = SessionSettings(mode="greedy", n=1, parents=["s1"])
    _, recorder = run_tuning(
        "greedy", cfg, tiny_prepared, settings,
        [_candidate(good_seed())],
        run_config=_run_config(tmp_path, "mae_metric"),
    )
    rec = recorder.records[0]
    assert rec.outcome(30) == "completed"
    assert rec.metric_value("mae") is not None and rec.metric_value("mae") > 0


def test_startup_boundary_under_simulated_concurrency(tiny_space):
    """Finding-1 regression: Optuna's stock n_startup_trials counts
    completions, so at concurrency K up to K-1 extra random trials slip in.
    The startup gate here is proposal-based: trials are proposed two at a
    time (completing each batch before proposing the next), so at proposal
    index len(seeds)+m several trials are still pending; guided search must
    begin exactly at the boundary regardless."""
    seeds = [_candidate(good_seed()), _candidate(good_seed(lr=0.08, leaves=12), "t2")]
    good_results = [10, 12, 9, 11, 8, 13, 9.5, 10.5]
    bad_results = [50, 48, 51, 49, 52, 47, 50.5, 49.5]

    def drive(results, batch: int):
        searcher = build_searcher(tiny_space, "rmse", "min", seeds, m=2, seed=11)
        configs = []
        pending = []
        for i, result in enumerate(results):
            tid = f"t{i:05d}"
            configs.append(dict(searcher.suggest(tid)))
            pending.append((tid, result))
            if len(pending) >= batch:
                for ptid, pr in pending:
                    searcher.on_trial_complete(ptid, {"rmse": pr,
                                                      "training_iteration": 1})
                pending = []
        return configs

    for batch in (1, 2, 4):  # concurrency 1, 2, 4
        good = drive(good_results, batch)
        bad = drive(bad_results, batch)
        assert good[0] == seeds[0].config and good[1] == seeds[1].config
        # positions 2..3 are the m random startup trials, result-independent
        assert good[2] == bad[2] and good[3] == bad[3]
        assert good[2] not in (seeds[0].config, seeds[1].config)
        # guided search begins at position len(seeds)+m == 4 in every case
        assert good[4] != bad[4], f"guided search not active at boundary (batch={batch})"
        assert good[5] != bad[5]


def test_startup_trials_are_seeds_then_random_then_tpe(tiny_space):
    """Task 5.2(a) mechanism: seeds are proposed first, then m random
    trials, then guided search (design D3, enforced proposal-based by
    _StartupTPESampler). Random startup draws are result-independent; guided
    draws respond to trial results."""
    seeds = [_candidate(good_seed()), _candidate(good_seed(lr=0.08, leaves=12), "t2")]
    # varied rewards: TPE only diverges from prior draws once the reward
    # distributions of the two streams actually differ
    good_results = [10, 12, 9, 11, 8, 13, 9.5, 10.5, 8.5, 11.5, 9.8, 10.2]
    bad_results = [50, 48, 51, 49, 52, 47, 50.5, 49.5, 52.5, 48.5, 50.2, 49.8]

    def drive(results):
        searcher = build_searcher(tiny_space, "rmse", "min", seeds, m=2, seed=7)
        configs = []
        for i, result in enumerate(results):
            tid = f"ray_{i:05d}"
            configs.append(dict(searcher.suggest(tid)))
            searcher.on_trial_complete(tid, {"rmse": result,
                                             "training_iteration": 1})
        return configs

    good = drive(good_results)
    bad = drive(bad_results)
    # seeds are proposed first, in order
    assert good[0] == seeds[0].config
    assert good[1] == seeds[1].config
    # the m random startup trials (positions 2..3) ignore trial results
    assert good[2] == bad[2]
    assert good[3] == bad[3]
    assert good[2] not in (seeds[0].config, seeds[1].config)
    # guided search late in the run responds to trial results
    assert good[-1] != bad[-1]
    assert good[-2] != bad[-2]


def test_full_length_trial_records_best_metric(tiny_prepared, tiny_user_config,
                                               tmp_path):
    """A trial that runs every round (no early stop) is stopped by ASHA at
    max_t; its recorded metric must be the best round's, not the last."""
    import dataclasses

    cfg = dataclasses.replace(tiny_user_config, early_stopping_rounds=1000)
    settings = SessionSettings(mode="greedy", n=1, parents=["s1"])
    _, recorder = run_tuning(
        "greedy", cfg, tiny_prepared, settings,
        [_candidate(good_seed())],
        run_config=_run_config(tmp_path, "full_length"),
    )
    rec = recorder.records[0]
    assert rec.outcome(30) == "completed"
    assert rec.training_iteration == 30
    assert rec.best_iteration is not None and 1 <= rec.best_iteration <= 30
    stream = [r["rmse"] for r in rec.results if "rmse" in r]
    assert rec.metric_value("rmse") == min(stream)
    rows = tracking.build_trials_rows(
        recorder, metric_name="rmse", data_version="v",
        num_boost_round=30,
    )
    assert rows[0].best_iteration == rec.best_iteration


def test_full_length_asha_trial_records_best_round(
    tiny_prepared, tiny_user_config, tmp_path
):
    import dataclasses

    cfg = dataclasses.replace(tiny_user_config, early_stopping_rounds=1000)
    settings = SessionSettings(
        mode="warm", n=1, m=0, budget=1, parents=["s1"]
    )
    _, recorder = run_tuning(
        "warm", cfg, tiny_prepared, settings, [_candidate(good_seed())],
        run_config=_run_config(tmp_path, "full_length_asha"),
    )
    rec = recorder.records[0]
    assert rec.outcome(30) == "completed"
    reports = [r for r in rec.results if "rmse" in r and "outcome" not in r]
    best_report = min(reports, key=lambda r: r["rmse"])
    assert rec.best_iteration == best_report["boosting_rounds"]
    assert rec.metric_value("rmse") == best_report["rmse"]
