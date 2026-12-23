FROM python:3.14-slim-bookworm

ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:0.13.17 /uv /bin/

COPY requirements-runtime.txt ./
RUN uv pip install --system --no-cache -r requirements-runtime.txt

COPY models/model_640.onnx ./models/model_640.onnx
COPY models/model_1024.onnx ./models/model_1024.onnx
COPY predict.py ./
COPY streamlit_app.py ./
COPY dashboard ./dashboard

# Run as a non-root user.
RUN useradd -m -u 1000 user
USER user

ENV WASTE_WEIGHTS=/app/models/model_640.onnx \
    PORT=8000

EXPOSE 8000
CMD ["sh", "-c", "uvicorn dashboard.main:app --host 0.0.0.0 --port ${PORT:-8000}"]

# To run the Streamlit app instead:
# docker run -p 8000:8000 <image> streamlit run streamlit_app.py --server.address 0.0.0.0 --server.port 8000
