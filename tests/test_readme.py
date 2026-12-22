"""The README quickstart runs as written (task 6.3).

The other examples are compiled and their configuration checked; the
storage and resource behavior they show is covered in test_search.py,
test_tracking.py and test_tuning.py.
"""

import re
from pathlib import Path

import pytest

from hpo_template import CVSearch, HoldoutSearch

README = Path(__file__).resolve().parent.parent / "README.md"


def _quickstart_code() -> str:
    text = README.read_text()
    match = re.search(r"## Quickstart.*?```python\n(.*?)```", text, re.S)
    assert match, "README has no python quickstart block"
    return match.group(1)


@pytest.mark.slow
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


def test_readme_python_blocks_compile():
    blocks = re.findall(r"```python\n(.*?)```", README.read_text(), re.S)
    assert len(blocks) >= 3
    for code in blocks:
        compile(code, str(README), "exec")


def _configured_search(section: str, monkeypatch) -> CVSearch | HoldoutSearch:
    """Run a section's first python block with ``fit`` doing nothing, so
    the constructor call is checked without running a search."""
    match = re.search(rf"## {section}.*?```python\n(.*?)```",
                      README.read_text(), re.S)
    assert match, f"README has no python block under {section!r}"
    fitted = []

    def record_fit(self, X, y=None, groups=None):
        fitted.append((self, X, y))
        return self

    # whichever search class the block constructs
    monkeypatch.setattr(CVSearch, "fit", record_fit)
    monkeypatch.setattr(HoldoutSearch, "fit", record_fit)
    # distinct sentinels, so swapped or missing fit arguments are caught
    X_train, y_train = object(), object()
    namespace = {"estimator": None, "param_distributions": None,
                 "X_train": X_train, "y_train": y_train}
    exec(compile(match.group(1), str(README), "exec"), namespace)
    search = namespace["search"]
    assert len(fitted) == 1
    assert fitted[0][0] is search
    assert fitted[0][1] is X_train
    assert fitted[0][2] is y_train
    return search


def test_readme_shared_storage_example_configuration(monkeypatch):
    search = _configured_search("Shared storage", monkeypatch)
    assert search.artifact_location == "/mnt/shared/hpo/artifacts"
    assert search.storage_path == "/mnt/shared/hpo/ray-results"


def test_readme_concurrency_example_configuration(monkeypatch):
    search = _configured_search("Concurrency and clusters", monkeypatch)
    assert search.max_concurrent_trials == 2
    assert search.resources_per_trial == {"cpu": 1}
    assert search.n_trials == 4


def test_readme_gpu_example_configuration():
    blocks = re.findall(r"```python\n(.*?)```", README.read_text(), re.S)
    (code,) = [b for b in blocks if '"gpu"' in b]
    namespace = {"HoldoutSearch": HoldoutSearch, "estimator": None,
                 "param_distributions": None}
    exec(compile(code, str(README), "exec"), namespace)
    search = namespace["search"]
    search._validate_parameters()
    assert search._resolved_resources == {"cpu": 2, "gpu": 0.5}
