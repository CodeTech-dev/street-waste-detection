# Task: add a Streamlit app and keep Docker working

Read predict.py, dashboard/, Dockerfile, .dockerignore and pyproject.toml first.

## predict.py (small change only)
- Add `decode_image(data: bytes) -> np.ndarray` (BGR). Raise ValueError if the data is larger
  than MAX_UPLOAD_MB or cannot be decoded.
- Make `read_upload` use it, keeping the same 413 and 400 responses and bounded read.
- Change nothing in inference, the API or the CLI.

## streamlit_app.py (new, repo root)
- Before importing predict, copy WASTE_WEIGHTS and WASTE_CONF from st.secrets into os.environ
  if present. It must also work with no secrets file.
- File uploader (jpg, jpeg, png, webp) and a confidence slider (default predict.CONF).
- decode_image, then shrink so the longest side is at most 1600 px, then call assess().
- Show: annotated image, total items, types found, one table (Material, Items, Recycling,
  What to know) built from RECYCLING_INFO and RECYCLING_GROUPS, a detections table
  (class, confidence, group), a zero-detection message, and a note on limitations
  (generic recycling guide, items can be missed, piles are undercounted).
- No risk or coverage. Show friendly errors, never a traceback. Store nothing.

## pyproject.toml
- Delete [project.scripts] and [build-system]. Add streamlit to the main dependencies.
- Run `uv lock`, then regenerate requirements-runtime.txt with
  `uv export --no-dev --no-emit-project --no-hashes -o requirements-runtime.txt`.

## Dockerfile
- Also copy streamlit_app.py. Keep the current uvicorn CMD as the default.
- Add a comment showing how to run the Streamlit app instead:
  `docker run -p 8000:8000 <image> streamlit run streamlit_app.py --server.address 0.0.0.0 --server.port 8000`

## Verify (report real output)
- torch and ultralytics are absent from requirements-runtime.txt; both model files are tracked by git.
- `uv sync` succeeds.