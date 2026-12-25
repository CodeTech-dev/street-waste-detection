FROM python:3.14-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:0.13.17 /uv /bin/

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --no-cache

COPY models/model_640.onnx ./models/
COPY predict.py inference.py ./

# Run as a non-root user
RUN useradd -m user
USER user

ENV PATH="/app/.venv/bin:$PATH" \
    WASTE_WEIGHTS=/app/models/model_640.onnx

EXPOSE 8000
CMD ["uvicorn", "predict:app", "--host", "0.0.0.0", "--port", "8000"]