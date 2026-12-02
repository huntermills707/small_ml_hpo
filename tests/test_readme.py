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
