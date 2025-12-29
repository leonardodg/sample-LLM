FROM python:3.14-slim-bookworm AS development

ENV PYTHONUNBUFFERED=1 \
  UV_COMPILE_BYTECODE=1 \
  UV_LINK_MODE=copy \
  UV_PYTHON_PREFERENCE=only-managed \
  UV_NO_DEV=1

# Expose the venv to non-root user and make it the default python environment
ENV VIRTUAL_ENV=/opt/venv
# Ensure system directories are present on PATH so core utilities (sleep, sh, etc.) are available.
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"

# Install OS packages we need for building and runtime
RUN apt-get update && apt-get install --no-install-recommends -y \
    build-essential \
    curl \
    git \
    ca-certificates \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

COPY . /app
WORKDIR /app

RUN pip install uv
# RUN --mount=type=cache,target=/root/.cache/uv \
#   --mount=type=bind,source=uv.lock,target=uv.lock \
#   --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
#   uv sync --frozen --no-install-project ;


RUN --mount=type=cache,target=/root/.cache/uv
  # uv sync --frozen ;

# Create non-root user and ensure ownership of persistent folders. Also make the venv accessible.
RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /commandhistory \
    && chown -R appuser:appuser ${VIRTUAL_ENV} /commandhistory /app || true


# Switch to non-root user for interactive sessions
USER appuser


# Keep container running for development; VS Code will attach to it
ENTRYPOINT ["sleep", "infinity"]