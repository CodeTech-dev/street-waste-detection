ARG PYTHON_VERSION=3.14
FROM python:3.14-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/

COPY pyproject.toml uv.lock ./
RUN uv sync --no-dev --locked --no-install-project

COPY models/model.pt ./models/model.pt
COPY predict.py ./

ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 8000
CMD ["sh", "-c", "uvicorn predict:app --host 0.0.0.0 --port ${PORT:-8000}"]