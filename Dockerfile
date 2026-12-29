FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.0 /uv /bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PATH="/app/.venv/bin:$PATH"

# Dependencies first, so a code change does not reinstall them.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-default-groups --no-install-project

COPY README.md LICENSE ./
COPY config config
COPY src src
RUN uv sync --locked --no-default-groups --no-editable

# A new named volume copies the ownership of this folder, so the user can write to it.
RUN useradd --create-home collector && mkdir data && chown collector data
USER collector

CMD ["lob", "collect", "--config", "config/collector.yaml"]
