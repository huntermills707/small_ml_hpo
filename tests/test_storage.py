"""Tests for storage.py (tasks 2.1-2.2, specs/artifact-storage)."""

import logging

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
    assert storage.absolutize_local("/abs/path") == "/abs/path"
    assert storage.absolutize_local("s3://bucket/x") == "s3://bucket/x"
    assert storage.absolutize_local("file:///data/x") == "file:///data/x"
