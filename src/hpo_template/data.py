"""Data provenance: full-content digests and MLflow dataset logging.

Design D6: the data version is a SHA-256 over the *data alone* — the
features, target and groups in the order given, including column names and
dtypes. The cross-validation splitter and scorer are not part of it (they
are recorded separately on the parent run). Nothing in the template makes
decisions from the digest; it is provenance, logged as MLflow dataset
inputs so it shows up in the MLflow UI.

MLflow's default dataset digest only hashes leading rows, so the template
supplies its own full-content digest.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd


def _as_frame(X: Any) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X
    arr = np.asarray(X)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return pd.DataFrame(arr, columns=[f"x{i}" for i in range(arr.shape[1])])


def _as_series(v: Any, name: str) -> pd.Series | None:
    if v is None:
        return None
    if isinstance(v, pd.Series):
        return v
    return pd.Series(np.asarray(v), name=name)


def _hash_part(h: Any, frame: pd.DataFrame) -> None:
    h.update(json.dumps(
        {c: str(frame[c].dtype) for c in frame.columns}, sort_keys=True
    ).encode("utf-8"))
    # hash_pandas_object in the given row order: order can change the folds,
    # so it is part of the data's identity.
    h.update(pd.util.hash_pandas_object(frame, index=False).to_numpy(dtype="<u8").tobytes())


def data_digest(X: Any, y: Any = None, groups: Any = None) -> str:
    """SHA-256 over the full ordered content of X, y and groups."""
    h = hashlib.sha256()
    _hash_part(h, _as_frame(X))
    for name, value in (("y", y), ("groups", groups)):
        series = _as_series(value, name)
        if series is None:
            h.update(f"{name}:none".encode("utf-8"))
        else:
            h.update(name.encode("utf-8"))
            _hash_part(h, series.to_frame())
    return h.hexdigest()


def feature_schema(X: Any) -> dict[str, str]:
    """Column names and dtypes of a table X; empty for arrays."""
    if not isinstance(X, pd.DataFrame):
        return {}
    return {c: str(X[c].dtype) for c in X.columns}


def _target_name(y: Any) -> str:
    if isinstance(y, pd.Series) and y.name is not None:
        return str(y.name)
    return "target"


def log_dataset_input(
    client: Any,
    run_id: str,
    X: Any,
    y: Any = None,
    *,
    name: str,
    context: str,
) -> str:
    """Log X/y as an MLflow dataset input with the template's full digest.

    Tables go through ``mlflow.data.from_pandas`` (y joined as the target
    column); arrays through ``from_numpy``. The dataset is attached to the
    run with a ``context`` tag (``training`` or ``test``). MLflow caps
    dataset digests at 36 characters, so the dataset carries the digest's
    first 36 hex characters; the full 64-character digest is returned (it is
    logged separately as the ``data_version`` param).
    """
    import mlflow
    from mlflow.entities import DatasetInput, InputTag
    from mlflow.exceptions import MlflowException

    digest = data_digest(X, y)
    dataset_digest = digest[:36]
    if isinstance(X, pd.DataFrame):
        df = X.copy()
        target = None
        if y is not None:
            target = _target_name(y)
            if target in df.columns:
                target = f"{target}_label"
            df[target] = np.asarray(y)
        ds = mlflow.data.from_pandas(df, targets=target, name=name,
                                     digest=dataset_digest)
    else:
        ds = mlflow.data.from_numpy(
            np.asarray(X),
            targets=None if y is None else np.asarray(y),
            name=name,
            digest=dataset_digest,
        )
    inputs = [DatasetInput(ds._to_mlflow_entity(),
                           tags=[InputTag(key="context", value=context)])]
    try:
        client.log_inputs(run_id, inputs)
    except MlflowException:
        # Two sessions sharing one experiment can insert the same
        # (experiment, name, digest) dataset row concurrently; the loser
        # gets a unique-constraint error. The row exists by now, so one
        # retry records just the input association; any other error fails
        # again here and propagates.
        client.log_inputs(run_id, inputs)
    return digest
