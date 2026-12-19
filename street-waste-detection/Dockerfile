ARG PYTHON_VERSION=3.14
FROM python:${PYTHON_VERSION}-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:0.13.17 /uv /bin/

COPY pyproject.toml uv.lock ./
RUN uv sync --no-dev --locked --no-install-project

COPY models/model.pt ./models/model.pt
COPY predict.py ./
COPY dashboard ./dashboard

# Hugging Face Spaces runs the container as UID 1000
RUN useradd -m -u 1000 user
USER user

ENV PATH="/app/.venv/bin:$PATH" \
    WASTE_WEIGHTS=/app/models/model.pt \
    APP_MODULE="dashboard.main:app"

EXPOSE 8000
CMD ["sh", "-c", "uvicorn ${APP_MODULE} --host 0.0.0.0 --port ${PORT:-8000}"]