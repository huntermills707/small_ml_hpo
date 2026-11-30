"""Tests for cli.py (task 8.2)."""

import subprocess
import sys
from pathlib import Path

import pytest

from hpo_template import cli, tracking

HPO_BIN = Path(sys.executable).parent / "hpo"

CONFIG_SOURCE = '''
import numpy as np
import pandas as pd

from hpo_template.config import MetricConfig
from hpo_template.data import SplitConfig
from hpo_template.space import Param

time_col = "month"
target_col = "y"


def loader():
    rng = np.random.default_rng(0)
    rows = []
    for month in range(1, 11):
        x1 = rng.normal(size=40)
        x2 = rng.normal(size=40)
        y = 2.0 * x1 - x2 + month + rng.normal(scale=0.1, size=40)
        rows.append(pd.DataFrame({"month": month, "x1": x1, "x2": x2, "y": y}))
    return pd.concat(rows, ignore_index=True)


hook = None
split = SplitConfig(val_window=1, test_window=1)
metric = MetricConfig(name="rmse", direction="minimize")
fixed_params = {"objective": "regression", "metric": "rmse", "verbosity": -1}
num_boost_round = 30
early_stopping_rounds = 8
space = [
    Param("learning_rate", "logfloat", low=0.01, high=0.3, default=0.05),
    Param("num_leaves", "int", low=2, high=32, default=8),
]
experiment_name = "cli_test"
model_name = "cli_champion"
promotion_margin = 0.0
'''


def test_run_help_lists_every_option():
    out = subprocess.run(
        [str(HPO_BIN), "run", "--help"], capture_output=True, text=True
    )
    assert out.returncode == 0
    for flag in ("--mode", "--parents", "--n", "--m", "--budget", "--gamma",
                 "--label", "--policy", "--allow-no-baseline", "--config"):
        assert flag in out.stdout, f"missing option {flag} in help"


def test_unknown_mode_rejected_by_cli():
    with pytest.raises(SystemExit) as exc:
        cli.main(["run", "--mode", "hot"])
    assert exc.value.code == 2


def test_cli_bad_config_reports_error(tmp_path, capsys):
    rc = cli.main([
        "run", "--mode", "fresh", "--m", "1", "--budget", "2",
        "--config", str(tmp_path / "no_such_config.py"),
    ])
    assert rc == 1
    assert "failed to load user config" in capsys.readouterr().err


def test_cli_fresh_run_completes(tmp_path):
    config_path = tmp_path / "user_config.py"
    config_path.write_text(CONFIG_SOURCE)
    tracking_uri = f"sqlite:///{tmp_path}/mlflow.db"

    rc = cli.main([
        "run", "--mode", "fresh", "--m", "2", "--budget", "3",
        "--label", "cli-run",
        "--config", str(config_path),
        "--tracking-uri", tracking_uri,
    ])
    assert rc == 0

    client = tracking.make_client(tracking_uri)
    exp = client.get_experiment_by_name("cli_test")
    parents = [r for r in client.search_runs([exp.experiment_id])
               if r.data.tags.get(tracking.PARENT_ROLE_TAG) == tracking.PARENT_ROLE_VALUE]
    assert len(parents) == 1
    assert parents[0].info.status == "FINISHED"
    assert parents[0].data.params["requested_mode"] == "fresh"
    assert parents[0].data.params["mode"] == "fresh"
