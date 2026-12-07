"""Storage backend registry and URI checks (designs D2/D3).

Local storage (plain paths and ``file:`` URIs, including shared mounts such
as NFS) and S3-API object storage (``s3://``) are built in and tested. The
S3-API endpoint and credentials come from the standard AWS environment and
credential chain (e.g. ``AWS_ENDPOINT_URL``, ``AWS_*``), never from the URI;
trial storage resolves through Ray's pyarrow, while an ``s3://`` artifact
location needs boto3 (the ``s3`` extra). Any other scheme is one
``register_backend`` call away: it declares the scheme, the client package
the scheme needs, and which of the two storage parameters it may be used
for. Registration only makes ``fit`` accept and check the scheme; MLflow
and Ray still do the actual I/O through their own backends.
"""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import SplitResult, urlsplit, urlunsplit
from urllib.request import url2pathname


@dataclass(frozen=True)
class StorageBackend:
    """One URI scheme's declaration: what ``fit`` accepts and checks."""

    scheme: str                      # e.g. "s3"
    client_module: str | None = None  # imported by the check, e.g. "boto3"
    package: str | None = None       # named in the error, e.g. "boto3"
    artifact_location: bool = True   # MLflow can resolve this scheme
    storage_path: bool = True        # Ray (pyarrow.fs) can resolve this scheme
    # Artifact-location-only client (falls back to client_module/package):
    # a scheme can need a client for MLflow artifacts while its trial
    # storage resolves through pyarrow alone (e.g. s3 needs boto3 for
    # artifacts, nothing beyond Ray's pyarrow for trial results).
    artifact_client_module: str | None = None
    artifact_package: str | None = None


_REGISTRY: dict[str, StorageBackend] = {}


def register_backend(backend: StorageBackend) -> None:
    """Register a storage backend; re-registering a scheme replaces it."""
    _REGISTRY[backend.scheme.lower()] = backend


# S3-API storage is built in: Ray reaches s3:// through pyarrow (a Ray
# dependency), so trial storage needs no client; MLflow artifacts need
# boto3 (the 's3' extra). A user registration for "s3" replaces this.
register_backend(StorageBackend(
    "s3", artifact_client_module="boto3", artifact_package="boto3",
))


def _parse(uri: str):
    """Split ``uri``, returning (scheme, parsed); scheme None means local.

    Only ``scheme://...``, ``file:...`` and ``mlflow-artifacts:...`` values
    are URIs. Everything else is a plain local path (including Windows drive
    paths, and POSIX names containing ``?`` or ``:``), like a ``file:`` URI.
    ``mlflow-artifacts:`` is MLflow's authority-free served-artifact form
    (e.g. ``mlflow-artifacts:/1``), which an experiment can report as its
    location.
    """
    if "://" not in uri and not uri.lower().startswith(
        ("file:", "mlflow-artifacts:")
    ):
        return None, SplitResult("", "", uri, "", "")
    parsed = urlsplit(uri)
    scheme = parsed.scheme.lower()
    if len(scheme) <= 1:
        # A Windows drive letter ("C:\..."), not a scheme.
        return None, SplitResult("", "", uri, "", "")
    return scheme, parsed


def redact(uri: str) -> str:
    """The URI without user info or query string (safe to show or record)."""
    scheme, parsed = _parse(uri)
    if scheme is None:
        return uri
    netloc = parsed.hostname or ""
    if parsed.port is not None:
        netloc = f"{netloc}:{parsed.port}"
    return urlunsplit((scheme, netloc, parsed.path, "", parsed.fragment))


def _file_uri_to_path(parsed) -> str:
    """Local path of a ``file:`` URI, keeping the server of UNC locations.

    url2pathname unquotes (``Path.as_uri()`` re-encodes, so a percent-encoded
    file URI must be decoded first) and, on Windows, drops the slash before
    the drive letter in ``file:///C:/...`` URIs.
    """
    path = url2pathname(parsed.path)
    if parsed.hostname and parsed.hostname.lower() != "localhost":
        # file://server/share/...: keep the server (a UNC path on Windows),
        # or shares on different hosts would compare equal.
        path = f"//{parsed.hostname}{path}"
    return path


def normalize_location(uri: str) -> str:
    """Normalize an artifact location for comparison and recording.

    Local paths become absolute ``file:`` URIs (as MLflow resolves them when
    the experiment is created); a trailing ``/`` is ignored.
    """
    scheme, parsed = _parse(uri)
    if scheme is None or scheme == "file":
        path = _file_uri_to_path(parsed) if scheme == "file" else uri
        return Path(os.path.abspath(path)).as_uri()
    return uri.rstrip("/")


def absolutize_local(path: str) -> str:
    """Make a local storage path absolute; leave remote URIs unchanged.

    Ray resolves the trial-results path through ``pyarrow.fs.from_uri``,
    which requires an absolute local path; a relative ``storage_path``
    (plain or a relative ``file:`` URI) would otherwise fail when tuning
    starts.
    """
    scheme, parsed = _parse(path)
    if scheme is None:
        return os.path.abspath(path)
    if scheme == "file":
        local = _file_uri_to_path(parsed)
        if not os.path.isabs(local):
            return Path(os.path.abspath(local)).as_uri()
    return path


def is_local(uri: str | None) -> bool:
    """True for unset values, plain paths and ``file:`` URIs (local storage)."""
    if uri is None:
        return True
    scheme, _ = _parse(uri)
    return scheme is None or scheme == "file"


def _check_uri(uri: str, *, parameter: str, label: str | None = None) -> None:
    name = label or parameter
    scheme, parsed = _parse(uri)
    if parsed.username or parsed.password or parsed.query:
        raise ValueError(
            f"{name} must not carry credentials (user info or a query "
            "string); credentials come from the storage backend's standard "
            "environment and credential chain (e.g. AWS_*), never from the "
            "URI"
        )
    if scheme is None or scheme == "file":
        return  # local storage: built in for both parameters
    backend = _REGISTRY.get(scheme)
    if backend is None:
        raise ValueError(
            f"{name} uses URI scheme '{scheme}', which has no registered "
            "storage backend; register one before fit with "
            "hpo_template.storage.register_backend("
            f"StorageBackend('{scheme}', ...))"
        )
    if not getattr(backend, parameter):
        raise ValueError(
            f"storage backend '{scheme}' is not registered for {parameter}; "
            f"register it with StorageBackend('{scheme}', {parameter}=True) "
            "to use it here"
        )
    if parameter == "artifact_location":
        client_module = backend.artifact_client_module or backend.client_module
        package = backend.artifact_package or backend.package
    else:
        client_module = backend.client_module
        package = backend.package
    if client_module is not None:
        try:
            importlib.import_module(client_module)
        except ImportError:
            package = package or client_module
            hint = (
                " (the 's3' extra provides it: pip install"
                " 'hpo-template[s3]')" if package == "boto3" else ""
            )
            raise ValueError(
                f"URI scheme '{scheme}' for {name} needs the '{package}' "
                f"package, which is not installed{hint}; install it to use "
                "this storage backend"
            ) from None


def check(artifact_location: str | None, storage_path: str | None) -> None:
    """Reject misconfigured storage before anything is recorded (design D3).

    When ``storage_path`` is None and ``RAY_STORAGE`` is set, ``RAY_STORAGE``
    supplies the trial-results storage and is checked in its place, before
    any ``RunConfig`` is built (Ray logs its raw value at INFO otherwise).
    """
    if artifact_location is not None:
        _check_uri(artifact_location, parameter="artifact_location")
    if storage_path is not None:
        _check_uri(storage_path, parameter="storage_path")
    else:
        ray_storage = os.environ.get("RAY_STORAGE")
        if ray_storage:
            _check_uri(ray_storage, parameter="storage_path",
                       label="RAY_STORAGE")
            scheme, parsed = _parse(ray_storage)
            if scheme is None:
                local = ray_storage
            elif scheme == "file":
                local = _file_uri_to_path(parsed)
            else:
                local = None  # remote URI: resolved by Ray's backend
            if local is not None and not os.path.isabs(local):
                # Ray passes it to pyarrow.fs, which needs an absolute
                # local path; reject before any run is recorded (the value
                # itself is never echoed).
                raise ValueError(
                    "RAY_STORAGE is a relative path, which Ray cannot "
                    "resolve; make it absolute or set storage_path instead"
                )
