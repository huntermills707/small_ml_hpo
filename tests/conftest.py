"""Shared test fixtures: a tiny learnable tabular dataset and search setup."""

import json
import os
import shutil
import tempfile
from types import SimpleNamespace

# Ray's `uv run` integration (on by default) runs every Ray session's
# workers through `uv run` in a copy of the working directory, which builds
# a fresh ~1 GB .venv per ray.init under RAY_TMPDIR; a full test run then
# fills a 16 GB /tmp. The tests start local Ray clusters with this very
# interpreter, so the integration buys nothing here (hpo_template still
# ships to clusters via py_modules). Ray reads the flag at import time, so
# it is set before anything imports ray; an explicit setting wins.
os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session", autouse=True)
def ray_temp_dir():
    """Give Ray a throwaway temp root for this test run and delete it after.

    Ray otherwise leaves a ``/tmp/ray/session_*`` directory (logs, object
    spill, sockets) behind for every ``ray.init``, gigabytes per full run.
    The path must stay short: Ray's unix sockets live under it, and socket
    paths are capped (~103 bytes on macOS). So on POSIX it is rooted at
    ``/tmp`` rather than ``$TMPDIR``, which on macOS is a long
    ``/var/folders/...`` path (the same reason Ray itself defaults to
    ``/tmp/ray`` there).
    """
    previous = os.environ.get("RAY_TMPDIR")
    root = "/tmp" if os.name == "posix" and os.path.isdir("/tmp") else None
    path = tempfile.mkdtemp(prefix="hpo-ray-", dir=root)
    os.environ["RAY_TMPDIR"] = path
    try:
        yield path
    finally:
        import ray

        if ray.is_initialized():
            ray.shutdown()
        if previous is None:
            os.environ.pop("RAY_TMPDIR", None)
        else:
            os.environ["RAY_TMPDIR"] = previous
        shutil.rmtree(path, ignore_errors=True)


@pytest.fixture(autouse=True)
def _unmarked_tests_do_not_start_ray(request):
    """Keep the default (fast) run honest: starting Ray needs ``slow``
    (or ``gpu`` / ``k8s``).

    Catches a test that would start Ray itself; in a full run a test can
    still reuse Ray started by an earlier slow test, so check new tests
    with a plain ``pytest`` run, which selects no slow tests.
    """
    if (request.node.get_closest_marker("slow")
            or request.node.get_closest_marker("k8s")
            or request.node.get_closest_marker("gpu")):
        yield
        return
    import ray

    def refuse(*args, **kwargs):
        pytest.fail("this test starts Ray: mark it @pytest.mark.slow",
                    pytrace=False)

    # not the monkeypatch fixture: tests may call monkeypatch.undo()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ray, "init", refuse)
        yield


def require_xgboost_cuda():
    """Skip unless XGBoost really trains on a GPU here (a probe fit: XGBoost
    has no device query, and falls back to CPU with only a warning)."""
    xgboost = pytest.importorskip("xgboost")
    probe = xgboost.XGBRegressor(n_estimators=1, device="cuda", verbosity=0)
    try:
        probe.fit(np.zeros((4, 1)), np.arange(4.0))
    except xgboost.core.XGBoostError as exc:
        pytest.skip(f"XGBoost cannot use a CUDA device: {exc}")
    # read here, not through device_snapshot: the tests this gates check it
    config = json.loads(probe.get_booster().save_config())
    if not config["learner"]["generic_param"]["device"].startswith("cuda"):
        pytest.skip("XGBoost cannot use a CUDA device here")


def require_torch_cuda():
    """Skip unless torch sees a CUDA device."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("torch sees no CUDA device")


def make_tiny_frame(seed: int = 42, n_months: int = 10, rows_per_month: int = 50) -> pd.DataFrame:
    """Ten months, 50 rows each; y is a noisy linear signal of two features."""
    rng = np.random.default_rng(seed)
    rows = []
    for month in range(1, n_months + 1):
        x1 = rng.normal(size=rows_per_month)
        x2 = rng.normal(size=rows_per_month)
        y = 2.0 * x1 + 1.0 * x2 + 0.5 * month + rng.normal(scale=0.1, size=rows_per_month)
        rows.append(pd.DataFrame({"month": month, "x1": x1, "x2": x2, "y": y}))
    return pd.concat(rows, ignore_index=True)


def make_tiny_xy(seed: int = 42, n_months: int = 8):
    """Train-frame features/target split off the tiny frame's early months."""
    df = make_tiny_frame(seed=seed, n_months=n_months)
    X = df[["x1", "x2"]]
    y = df["y"]
    return X, y


def good_config(lr: float = 0.05, leaves: int = 8, alpha: float = 1e-3) -> dict:
    return {
        "model__learning_rate": lr,
        "model__num_leaves": leaves,
        "model__reg_alpha": alpha,
    }


@pytest.fixture
def in_process_tuning():
    """Replace Ray scheduling and trial execution with one completed trial.

    The rest of ``fit`` (parent run, trials table, refit, promotion
    snapshot) and all of ``promote`` run for real against a real store.
    For tests of what happens around tuning (registry state machine,
    delegation, scoring, seeding), not of the search itself. No child
    runs are recorded.

    A pruning session's fake trial also reports ``steps``/``best_step``
    (full budget, best halfway), so stepwise refits and the champion
    training-length probe run in process.
    """
    sessions = []

    def run_tuning(*, folds, enable_pruning=False, max_iter=None, **_):
        from hpo_template import tuning

        recorder = tuning.TrialRecorder()  # the real record format
        trial = SimpleNamespace(trial_id=f"fake{len(sessions):04d}",
                                config=good_config())
        recorder.on_trial_start(0, [], trial)
        result = {
            "score": -1.0, "split_scores": [-1.0] * len(folds),
            "outcome": "completed",
        }
        if enable_pruning:
            result["steps"] = max_iter
            result["best_step"] = max(1, max_iter // 2)
        recorder.on_trial_result(0, [], trial, result)
        sessions.append(trial)
        return None, recorder

    # not the monkeypatch fixture: tests call monkeypatch.undo() to lift
    # their injected failures, which must leave the double in place
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("hpo_template.cluster.connect",
                      lambda address: "in-process")
        patch.setattr("hpo_template.cluster.check_feasible",
                      lambda resources: None)
        patch.setattr("hpo_template.cluster.alive_nodes", lambda: [])
        patch.setattr("hpo_template.tuning.run_tuning", run_tuning)
        yield sessions
    assert sessions, "the in-process tuning double was never used"
