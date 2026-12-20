"""Server-rendered street-waste detection dashboard.

Run from the repository root:

    uvicorn dashboard.main:app --port 8000
    # or
    python -m dashboard.main

Routes:
    GET  /            upload form and detection results
    POST /analyze     multipart upload ("file", optional "conf") -> HTML result
    GET  /health      reused from predict.router
    POST /predict     reused from predict.router (JSON API)
    /docs             interactive API docs
    /static/*         static assets (style.css)

Uploads are processed in memory only and are never stored.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from predict import (
    CONF,
    RECYCLING_GROUPS,
    RECYCLING_INFO,
    assess,
    image_to_base64_jpeg,
    lifespan,
    load_model,
    read_upload,
    recycling_group,
    router,
)

log = logging.getLogger("dashboard")

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

# Longest side of the annotated image shown in the page (display only).
MAX_DISPLAY_PX = 1280

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

app = FastAPI(
    title="Waste Detection",
    description="Upload a photo to detect waste items, count classes, and show recycling groups.",
    version="1.0.0",
    lifespan=lifespan,
)
app.include_router(router)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _parse_conf(raw: Optional[str]) -> Optional[float]:
    """Turn the optional form field into a confidence threshold.

    Empty or missing means "use the default" (None). Raises ValueError when the
    value is not a number or is outside the allowed 0.01-0.99 range.
    """
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError("Confidence must be a number between 0.01 and 0.99.") from None
    if not 0.01 <= value <= 0.99:
        raise ValueError("Confidence must be between 0.01 and 0.99.")
    return value


def _downscale_for_display(rgb: np.ndarray, max_side: int = MAX_DISPLAY_PX) -> np.ndarray:
    """Shrink an RGB image so its longest side is at most max_side pixels."""
    height, width = rgb.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return rgb
    scale = max_side / longest
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(rgb, new_size, interpolation=cv2.INTER_AREA)


def _page_context(
    request: Request,
    result: Optional[dict] = None,
    error: Optional[str] = None,
) -> dict:
    """Build the template context shared by the form and the result page."""
    return {
        "request": request,
        "result": result,
        "error": error,
        "conf_default": CONF,
        "classes": list(load_model().names.values()),
        "group_labels": RECYCLING_GROUPS,
    }


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    """Render the empty upload form."""
    return templates.TemplateResponse(request, "index.html", _page_context(request))


@app.post("/analyze", response_class=HTMLResponse)
def analyze(
    request: Request,
    file: UploadFile = File(..., description="Image file (jpg, png, ...)"),
    conf: Optional[str] = Form(None, description="Optional confidence threshold"),
):
    """Assess an uploaded image and render the result page."""
    try:
        conf_value = _parse_conf(conf)
    except ValueError as exc:
        return templates.TemplateResponse(
            request,
            "index.html",
            _page_context(request, error=str(exc)),
            status_code=400,
        )

    try:
        image = read_upload(file)
    except HTTPException as exc:
        return templates.TemplateResponse(
            request,
            "index.html",
            _page_context(request, error=exc.detail),
            status_code=exc.status_code,
        )

    started = time.perf_counter()
    try:
        result = assess(image, conf=conf_value)
    except ValueError as exc:
        return templates.TemplateResponse(
            request,
            "index.html",
            _page_context(request, error=str(exc)),
            status_code=400,
        )
    except Exception:
        log.exception("assessment failed for upload %r", file.filename)
        return templates.TemplateResponse(
            request,
            "index.html",
            _page_context(request, error="Could not analyze the image. Please try again."),
            status_code=500,
        )
    seconds = time.perf_counter() - started

    annotated = _downscale_for_display(result["annotated"])
    data_uri = "data:image/jpeg;base64," + image_to_base64_jpeg(annotated)

    counts = result["counts"]
    counts_present = []
    for name, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        if count > 0:
            group = recycling_group(name)
            note = RECYCLING_INFO.get(name, {}).get("note", "")
            counts_present.append({
                "name": name,
                "count": count,
                "group": group,
                "note": note,
            })

    group_data = {key: [] for key in RECYCLING_GROUPS}
    for item in counts_present:
        group_data[item["group"]].append({
            "name": item["name"],
            "count": item["count"],
            "note": item["note"],
        })

    groups = []
    for key, label in RECYCLING_GROUPS.items():
        classes_in_group = sorted(
            group_data[key],
            key=lambda item: (-item["count"], item["name"]),
        )
        groups.append({
            "key": key,
            "label": label,
            "count": sum(item["count"] for item in classes_in_group),
            "classes": classes_in_group,
        })

    view = {
        "filename": file.filename or "image",
        "total_items": result["total_items"],
        "classes_found": len(counts_present),
        "counts_present": counts_present,
        "groups": groups,
        "detections": result["detections"],
        "annotated_data_uri": data_uri,
        "conf_used": CONF if conf_value is None else conf_value,
        "seconds": round(seconds, 2),
    }
    return templates.TemplateResponse(
        request, "index.html", _page_context(request, result=view)
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
