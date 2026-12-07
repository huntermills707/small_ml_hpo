"""The library contains no platform-specific code.

Specs/distributed-test-environment: platforms are external targets. Nothing
under ``src/hpo_template`` may reference Kubernetes, KubeRay, an object-store
product or the repository's ``deploy/`` environment files; the cluster,
object store and tracking server are reached only through search parameters
and environment variables the library already honors.
"""

import re
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src" / "hpo_template"

FORBIDDEN = re.compile(
    r"kubernetes|kuberay|seaweedfs|minio|rustfs|garage\b|"
    r"deploy/|profiles/|kind\.cluster|kind\.host|bare-metal",
    re.IGNORECASE,
)


def test_no_platform_references_in_library():
    offenders = []
    for path in sorted(SRC.rglob("*.py")):
        for lineno, line in enumerate(
            path.read_text().splitlines(), start=1
        ):
            if FORBIDDEN.search(line):
                offenders.append(f"{path.name}:{lineno}: {line.strip()}")
    assert not offenders, (
        "platform-specific references in the library:\n"
        + "\n".join(offenders)
    )
