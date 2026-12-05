"""The README quickstart runs as written (task 6.3)."""

import re
from pathlib import Path

README = Path(__file__).resolve().parent.parent / "README.md"


def _quickstart_code() -> str:
    text = README.read_text()
    match = re.search(r"## Quickstart.*?```python\n(.*?)```", text, re.S)
    assert match, "README has no python quickstart block"
    return match.group(1)


def test_readme_quickstart_runs_as_written(tmp_path, monkeypatch, capsys):
    # The quickstart resolves the tracking store from the environment.
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    code = _quickstart_code()
    namespace: dict = {}
    exec(compile(code, str(README), "exec"), namespace)
    search = namespace["search"]
    assert search.n_trials_ == 4
    out = capsys.readouterr().out
    assert "best score" in out  # summary() printed


def test_readme_shared_storage_example_runs(tmp_path, monkeypatch):
    # The first python block of "Shared storage" is the local example.
    text = README.read_text()
    match = re.search(r"## Shared storage.*?```python\n(.*?)```", text, re.S)
    assert match, "README has no python shared-storage block"
    code = match.group(1).replace("/mnt/shared/hpo", str(tmp_path / "shared"))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")

    from tests.test_search import DISTS, make_data, make_estimator

    X, y = make_data()
    namespace = {
        "estimator": make_estimator(),
        "param_distributions": dict(DISTS),
        "X_train": X,
        "y_train": y,
    }
    exec(compile(code, str(README), "exec"), namespace)
    search = namespace["search"]
    run_artifacts = tmp_path / "shared" / "artifacts" / search.parent_run_id_ \
        / "artifacts"
    assert (run_artifacts / "trials.jsonl").is_file()
    assert (tmp_path / "shared" / "ray-results").is_dir()


def test_readme_concurrency_example_runs(tmp_path, monkeypatch):
    # The first python block of "Concurrency and clusters" is the local
    # example: max_concurrent_trials=2, resources_per_trial={"cpu": 1}.
    text = README.read_text()
    match = re.search(r"## Concurrency and clusters.*?```python\n(.*?)```",
                      text, re.S)
    assert match, "README has no python concurrency block"
    code = match.group(1)
    assert 'max_concurrent_trials=2' in code
    assert 'resources_per_trial={"cpu": 1}' in code
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")

    from tests.test_search import DISTS, make_data, make_estimator

    X, y = make_data()
    namespace = {
        "estimator": make_estimator(),
        "param_distributions": dict(DISTS),
        "X_train": X,
        "y_train": y,
    }
    exec(compile(code, str(README), "exec"), namespace)
    search = namespace["search"]
    assert search.n_trials_ == 4
    assert search.get_params()["resources_per_trial"] == {"cpu": 1}
