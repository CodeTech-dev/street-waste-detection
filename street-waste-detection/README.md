APP URL: https://waste-detection-classifier.streamlit.app/

# Task: clean up predict.py (no behaviour changes)

1. First grep the repo (especially streamlit_app.py) for: rss_mb, psutil, router, lifespan.
   If anything outside predict.py uses one of them, stop and report it.
2. Remove psutil, rss_mb() and both "[mem]" log lines.
3. Remove lifespan and router. Define /health, /materials and /predict with @app.get / @app.post,
   creating `app = FastAPI(...)` above them. Remove unused imports.
4. Add a short module docstring: what the file does, how to serve it, the CLI commands, the
   endpoints and the WASTE_* environment variables.
5. Leave all inference code, decode_image, read_upload, image_to_base64_jpeg, the CLI and
   all defaults unchanged.
6. Run `uv remove psutil` (and regenerate requirements.txt only if it was generated from uv).
