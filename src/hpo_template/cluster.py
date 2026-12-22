"""Ray cluster connection, per-trial resource sizes, placement feasibility.

Designs D4/D5:

- ``connect`` picks the Ray instance a session runs on: an existing
  connection in the process wins (a Ray Client connection is rejected),
  then the ``ray_address`` parameter, then ``RAY_ADDRESS``; with neither it
  starts a new local instance with ``ray.init(address="local")`` — never
  plain ``ray.init()``, which would silently join a ``ray start`` cluster on
  this machine without shipping the package. Only when the search connects
  to an address itself is ``hpo_template`` shipped to the workers via
  ``runtime_env``; other dependencies (including the user's own modules)
  must be installed on every node.
- ``check_feasible`` rejects a per-trial reservation no alive node can ever
  satisfy, before anything is recorded. Only node totals are compared: a
  busy node frees up, a node that is too small never does.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

_SIZE_RE = re.compile(r"(\d+)\s*([A-Za-z]*)")

_SIZE_SUFFIXES = {
    "": 1,
    "B": 1,
    "KB": 10**3,
    "MB": 10**6,
    "GB": 10**9,
    "TB": 10**12,
    "KIB": 2**10,
    "MIB": 2**20,
    "GIB": 2**30,
    "TIB": 2**40,
}

# (ray_address argument, GCS address) of the connection ``connect`` itself
# made, so a repeated fit with the same ray_address can reuse it.
_own_connection: tuple[str | None, str] | None = None

RAY_CLIENT_ERROR = (
    "Ray Client connections (ray://) are not supported; run the script on a "
    "cluster node instead, or submit it as a cluster job with ray job submit"
)


def parse_size(value: str) -> int:
    """Bytes for a size string: ``512MB``, ``4GB``, ``4GiB``, or plain bytes.

    SI suffixes (KB/MB/GB/TB) are decimal, IEC suffixes (KiB/MiB/GiB/TiB)
    binary; a bare integer is a byte count. Suffixes are case-insensitive
    (``4gib`` is ``4GiB``) and may follow a space; the number must be a
    whole number (``1.5GiB`` is rejected — write ``1536MiB``).
    """
    match = _SIZE_RE.fullmatch(value.strip())
    suffix = match.group(2).upper() if match else None
    if suffix not in _SIZE_SUFFIXES:
        raise ValueError(
            f"invalid memory size {value!r}; use an integer byte count or a "
            "size such as '512MB', '4GB' or '4GiB'"
        )
    return int(match.group(1)) * _SIZE_SUFFIXES[suffix]


def _package_dir() -> str:
    import hpo_template

    return str(Path(hpo_template.__file__).resolve().parent)


def connect(ray_address: str | None) -> str:
    """Connect this process to Ray (design D4); returns the GCS address.

    An existing connection is reused as is when ``ray_address`` is None (so
    repeated fits and a user's own ``ray.init(...)`` with custom options keep
    working), except a Ray Client connection, which is rejected like a
    ``ray://`` address. A set ``ray_address`` reuses only a connection this
    function made for the same ``ray_address``; any other existing
    connection is a conflict and raises, since address strings (``auto``,
    ``host:6379``) can't be compared reliably with the connected GCS
    address. With no existing connection the address is ``ray_address``,
    else ``RAY_ADDRESS``;
    connecting to an address ships ``hpo_template`` to the workers. With
    neither, a new local instance is started — joining a cluster is always
    explicit.
    """
    import ray
    from ray.util.client import ray as ray_client

    global _own_connection
    if ray_client.is_connected():
        raise ValueError(RAY_CLIENT_ERROR)
    if ray.is_initialized():
        address = ray.get_runtime_context().gcs_address
        if ray_address is not None and _own_connection != (ray_address,
                                                            address):
            raise ValueError(
                f"ray_address={ray_address!r} conflicts with this process's "
                f"existing Ray connection to {address}; pass "
                "ray_address=None to use the existing connection, or call "
                "ray.shutdown() first to connect to ray_address"
            )
        return address
    env_address = os.environ.get("RAY_ADDRESS")
    address = ray_address if ray_address is not None else env_address
    if address == "auto" and env_address:
        # ray.init itself replaces "auto" with RAY_ADDRESS when it is set
        # (Ray 2.60 worker.init), so validate the address Ray will use: a
        # ray:// RAY_ADDRESS must not slip through behind "auto".
        address = env_address
    if address:
        if address.startswith("ray://"):
            raise ValueError(RAY_CLIENT_ERROR)
        ray.init(
            address=address,
            runtime_env={"py_modules": [_package_dir()]},
        )
    else:
        ray.init(address="local")
    connected = ray.get_runtime_context().gcs_address
    _own_connection = (ray_address, connected)
    return connected


def alive_nodes() -> list[dict]:
    """The cluster's alive nodes, as reported by ``ray.nodes()``."""
    import ray

    return [node for node in ray.nodes() if node.get("Alive")]


def check_feasible(resources: dict[str, int | float]) -> None:
    """Reject a per-trial reservation no alive node can fit (design D5)."""
    cpu = resources.get("cpu", 1)
    memory = resources.get("memory", 0)
    gpu = resources.get("gpu", 0)
    gpu_request = f" and {gpu:g} GPU(s)" if gpu else ""
    nodes = alive_nodes()
    if not nodes:
        raise ValueError(
            f"resources_per_trial requests {cpu} CPU(s) and {memory} bytes "
            f"of memory{gpu_request} per trial, but the cluster has no "
            "alive nodes"
        )
    max_cpu = 0
    max_memory = 0
    max_gpu = 0
    for node in nodes:
        capacities = node.get("Resources", {})
        node_cpu = capacities.get("CPU", 0)
        node_memory = capacities.get("memory", 0)
        node_gpu = capacities.get("GPU", 0)
        if node_cpu >= cpu and node_memory >= memory and node_gpu >= gpu:
            return
        max_cpu = max(max_cpu, node_cpu)
        max_memory = max(max_memory, node_memory)
        max_gpu = max(max_gpu, node_gpu)
    # The maxima are reported separately: the node with the most CPUs need
    # not be the one with the most memory, and either may be the constraint.
    # GPUs are mentioned only when the request includes one.
    if gpu:
        raise ValueError(
            f"resources_per_trial requests {cpu} CPU(s), {memory} bytes of "
            f"memory and {gpu:g} GPU(s) per trial, but no alive node has "
            f"them all: the most CPUs on any node is {max_cpu}, the most "
            f"memory is {max_memory} bytes and the most GPUs is "
            f"{max_gpu:g}; lower the request or add a node that can fit one "
            "trial"
        )
    raise ValueError(
        f"resources_per_trial requests {cpu} CPU(s) and {memory} bytes of "
        f"memory per trial, but no alive node has both: the most CPUs on "
        f"any node is {max_cpu} and the most memory is {max_memory} bytes; "
        "lower the request or add a node that can fit one trial"
    )
