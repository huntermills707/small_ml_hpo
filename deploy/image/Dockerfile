# The one image for driver (Ray head) and workers: locked dependencies,
# the library, the demo, and the demo dataset baked in, so no pod needs
# internet access. Build from the repository root:
#   docker build -f deploy/image/Dockerfile -t hpo-template .
FROM python:3.13-slim

# LightGBM links libgomp dynamically.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.11.20 /uv /uvx /bin/

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --locked --no-dev --extra s3

COPY demo ./demo
# The dataset is git-ignored, so download it during the build; afterwards
# every snapshot loads from the image with no network.
RUN uv run --no-sync python -c \
    "from demo import bike_snapshots as b; b.load_snapshot(1)"

ENV PATH="/app/.venv/bin:$PATH" VIRTUAL_ENV=/app/.venv

CMD ["python", "-m", "demo.run_demo"]
