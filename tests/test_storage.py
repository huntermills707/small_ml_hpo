"""Tests for storage.py (tasks 2.1-2.2, specs/artifact-storage)."""

import logging
import os
import sys
import types
from pathlib import Path

import pytest

from hpo_template import storage


@pytest.fixture()
def registry():
    """Snapshot and restore the backend registry around a test."""
    saved = dict(storage._REGISTRY)
    yield storage._REGISTRY
    storage._REGISTRY.clear()
    storage._REGISTRY.update(saved)


# --- local storage and the registry (task 2.1) --------------------------------

def test_local_paths_and_file_uris_pass_with_nothing_registered():
    storage.check("/data/hpo", "/data/ray-results")
    storage.check("file:///data/hpo", "file:///data/ray-results")
    storage.check(None, None)


def test_registering_a_fake_scheme_makes_it_pass(registry):
    with pytest.raises(ValueError, match="example"):
        storage.check("example://bucket/hpo", None)
    storage.register_backend(storage.StorageBackend("example"))
    storage.check("example://bucket/hpo", "example://bucket/results")


def test_reregistering_replaces_the_backend(registry):
    storage.register_backend(
        storage.StorageBackend("example", artifact_location=False)
    )
    with pytest.raises(ValueError, match="artifact_location"):
        storage.check("example://bucket/hpo", None)
    storage.register_backend(storage.StorageBackend("example"))
    storage.check("example://bucket/hpo", None)


def test_normalize_location(tmp_path):
    assert storage.normalize_location(str(tmp_path)) == tmp_path.as_uri()
    assert storage.normalize_location(tmp_path.as_uri()) == tmp_path.as_uri()
    assert storage.normalize_location("s3://bucket/prefix/") == \
        "s3://bucket/prefix"


# --- rejections (task 2.2) ------------------------------------------------------

def test_unregistered_scheme_names_scheme_and_register_backend():
    with pytest.raises(ValueError, match="gs") as exc:
        storage.check("gs://bucket/path", None)
    assert "register_backend" in str(exc.value)


def test_missing_client_package_names_package(registry):
    storage.register_backend(storage.StorageBackend(
        "nope", client_module="nonexistent_module_xyz", package="nope-pkg"
    ))
    with pytest.raises(ValueError, match="nope-pkg"):
        storage.check("nope://bucket/hpo", None)


def test_backend_restricted_to_artifact_location(registry):
    storage.register_backend(
        storage.StorageBackend("alonly", storage_path=False)
    )
    storage.check("alonly://bucket/hpo", None)
    with pytest.raises(ValueError, match="storage_path"):
        storage.check(None, "alonly://bucket/results")


def test_credentials_in_uri_rejected_without_echoing(registry):
    storage.register_backend(storage.StorageBackend("s3like"))
    with pytest.raises(ValueError, match="credentials") as exc:
        storage.check("s3like://key:secret@bucket/prefix", None)
    assert "secret" not in str(exc.value)
    with pytest.raises(ValueError, match="credentials") as exc:
        storage.check("s3like://bucket/prefix?token=secret", None)
    assert "secret" not in str(exc.value)
    with pytest.raises(ValueError, match="credentials"):
        storage.check("file://user:pw@/data/hpo", None)


def test_credential_bearing_ray_storage_rejected_without_echo_or_log(
    monkeypatch, caplog
):
    monkeypatch.setenv("RAY_STORAGE", "s3://key:secret@bucket/results")
    with caplog.at_level(logging.INFO):
        with pytest.raises(ValueError, match="RAY_STORAGE") as exc:
            storage.check(None, None)
    assert "secret" not in str(exc.value)
    for record in caplog.records:
        assert "secret" not in record.getMessage()


def test_explicit_storage_path_means_ray_storage_is_not_consulted(monkeypatch):
    monkeypatch.setenv("RAY_STORAGE", "s3://key:secret@bucket/results")
    storage.check(None, "/data/results")  # no error


def test_redact_strips_user_info_and_query():
    assert storage.redact("s3://key:secret@bucket/prefix?x=1") == \
        "s3://bucket/prefix"
    assert storage.redact("/plain/path") == "/plain/path"
    assert storage.redact("file:///data/hpo") == "file:///data/hpo"


# --- review regressions ---------------------------------------------------------

def test_normalize_location_decodes_percent_encoded_file_uri(tmp_path):
    spaced = tmp_path / "hpo artifacts"
    assert storage.normalize_location(spaced.as_uri()) == spaced.as_uri()
    assert storage.normalize_location(str(spaced)) == spaced.as_uri()


def test_absolutize_local(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert storage.absolutize_local("ray-results") == \
        str(tmp_path / "ray-results")
    absolute = str(tmp_path / "abs")
    assert storage.absolutize_local(absolute) == absolute
    assert storage.absolutize_local("s3://bucket/x") == "s3://bucket/x"
    file_uri = (tmp_path / "x").as_uri()
    assert storage.absolutize_local(file_uri) == file_uri


def test_local_paths_with_query_or_colon_are_paths(tmp_path):
    # Valid POSIX names, not URIs: no credentials or scheme errors.
    weird = str(tmp_path / "hpo?run=1")
    storage.check(weird, "runs:v1/x")
    assert storage.redact(weird) == weird
    assert storage.normalize_location(weird) == \
        (tmp_path / "hpo?run=1").as_uri()
    assert storage.absolutize_local("runs:v1/x").endswith("runs:v1/x")


def test_relative_ray_storage_rejected(monkeypatch):
    monkeypatch.setenv("RAY_STORAGE", "relative/results")
    with pytest.raises(ValueError, match="RAY_STORAGE"):
        storage.check(None, None)


def test_relative_file_uri_ray_storage_rejected(monkeypatch):
    monkeypatch.setenv("RAY_STORAGE", "file:relative/results")
    with pytest.raises(ValueError, match="RAY_STORAGE"):
        storage.check(None, None)


def test_absolute_local_ray_storage_accepted(monkeypatch, tmp_path):
    monkeypatch.setenv("RAY_STORAGE", str(tmp_path / "results"))
    storage.check(None, None)
    monkeypatch.setenv("RAY_STORAGE", (tmp_path / "results").as_uri())
    storage.check(None, None)


def test_normalize_location_preserves_root_path(tmp_path):
    root_uri = Path(os.path.abspath(os.sep)).as_uri()
    assert storage.normalize_location(os.sep) == root_uri
    assert storage.normalize_location(root_uri) == root_uri
    trailing = (tmp_path / "hpo").as_uri() + "/"
    assert storage.normalize_location(trailing) == (tmp_path / "hpo").as_uri()


def test_absolutize_local_resolves_relative_file_uri(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    resolved = storage.absolutize_local("file:relative/results")
    assert resolved == (tmp_path / "relative" / "results").as_uri()


def test_normalize_location_keeps_file_uri_server():
    a = storage.normalize_location("file://server-a/share/hpo")
    b = storage.normalize_location("file://server-b/share/hpo")
    assert a != b  # shares on different hosts stay distinct
    assert "server-a" in a and "server-b" in b
    assert storage.normalize_location(a) == a  # stable round trip


def test_normalize_location_keeps_mlflow_artifacts_form():
    # MLflow's authority-free served-artifact location must not be treated
    # as a local path.
    assert storage.normalize_location("mlflow-artifacts:/1") == \
        "mlflow-artifacts:/1"


def test_mlflow_artifacts_scheme_needs_registration(registry):
    with pytest.raises(ValueError, match="mlflow-artifacts"):
        storage.check("mlflow-artifacts:/1", None)
    storage.register_backend(storage.StorageBackend("mlflow-artifacts"))
    storage.check("mlflow-artifacts:/1", None)


# --- built-in S3-API storage (external-platform-targets tasks 1.1/1.3) ----------

def test_s3_trial_storage_passes_with_no_registration():
    storage.check(None, "s3://ray-results/hpo")


def test_s3_artifact_location_without_boto3_fails_naming_extra(
    monkeypatch, tmp_path
):
    # Even with the s3 extra installed, simulate its absence.
    monkeypatch.setitem(sys.modules, "boto3", None)
    with pytest.raises(ValueError) as exc:
        storage.check("s3://mlflow/hpo", None)
    assert "boto3" in str(exc.value)
    assert "hpo-template[s3]" in str(exc.value)

    # Nothing is recorded: the failure happens before the experiment exists.
    from tests.test_search import make_data, make_search

    search = make_search(tmp_path, artifact_location="s3://mlflow/hpo")
    with pytest.raises(ValueError, match="hpo-template\\[s3\\]"):
        search.fit(*make_data())
    from hpo_template import tracking

    client = tracking.make_client(f"sqlite:///{tmp_path}/mlflow.db")
    assert client.get_experiment_by_name(search.experiment_name) is None


def test_s3_artifact_location_with_boto3_passes(monkeypatch):
    monkeypatch.setitem(sys.modules, "boto3", types.ModuleType("boto3"))
    storage.check("s3://mlflow/hpo", None)


def test_user_registration_replaces_builtin_s3(registry):
    storage.register_backend(
        storage.StorageBackend("s3", artifact_location=False)
    )
    with pytest.raises(ValueError, match="artifact_location"):
        storage.check("s3://mlflow/hpo", None)
    storage.check(None, "s3://ray-results/hpo")


def test_s3_endpoint_in_uri_rejected_as_query_string():
    with pytest.raises(ValueError, match="credentials") as exc:
        storage.check(None, "s3://ray-results/hpo?endpoint_override=objectstore:8333")
    assert "environment" in str(exc.value)


def test_recorded_s3_location_carries_no_endpoint_or_credentials(monkeypatch):
    monkeypatch.setitem(sys.modules, "boto3", types.ModuleType("boto3"))
    for uri in ("s3://ray-results/hpo",
                "s3://key:secret@ray-results/hpo?endpoint_override=x:8333"):
        recorded = storage.redact(storage.normalize_location(uri))
        assert "secret" not in recorded
        assert "endpoint" not in recorded
        assert "8333" not in recorded
