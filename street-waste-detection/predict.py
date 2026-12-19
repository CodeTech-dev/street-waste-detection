"""Street-waste assessment service: coverage, risk, class counts and detections.

Serve:   uvicorn predict:app --host 0.0.0.0 --port 8000
         (or: python predict.py serve --port 8000)
One image from the command line:
         python predict.py image path/to/photo.jpg [--save annotated.png]

Endpoints:
    GET  /health                       model status and settings
    POST /predict?annotated=false      multipart upload, field name "file"
                                       optional confidence override: conf=0.30
Interactive docs are at /docs.

The module also exposes assess(), read_upload(), image_to_base64_jpeg(),
router and lifespan for reuse by another FastAPI application.

Settings (environment variables, all optional):
    WASTE_WEIGHTS         path to model weights    (default: model.pt next to this file)
    WASTE_CONF            confidence threshold     (default 0.30)
    WASTE_IMGSZ           inference image size     (default 1024)
    WASTE_LOW_MAX_PCT     Low/Medium boundary, % of image covered   (default 10)
    WASTE_MEDIUM_MAX_PCT  Medium/High boundary, % of image covered  (default 30)
    WASTE_MAX_DET         max detections per image (default 100)
    WASTE_MAX_UPLOAD_MB   upload size limit        (default 10)
The thresholds are heuristic (set on TACO close-ups) and should be re-tuned
on street-level images. Class names are read from the model file itself.
"""
from __future__ import annotations

import argparse
import base64
import logging
import os
import threading
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from fastapi import APIRouter, FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel
from ultralytics import YOLO

log = logging.getLogger("predict")

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS = Path(os.environ.get("WASTE_WEIGHTS") or BASE_DIR / "models" / "model.pt")
# WEIGHTS = Path(os.environ.get("WASTE_WEIGHTS") or BASE_DIR / "model.pt")
CONF = float(os.environ.get("WASTE_CONF", 0.30))
IMGSZ = int(os.environ.get("WASTE_IMGSZ", 1024))
LOW_MAX_PCT = float(os.environ.get("WASTE_LOW_MAX_PCT", 10))
MEDIUM_MAX_PCT = float(os.environ.get("WASTE_MEDIUM_MAX_PCT", 30))
MAX_DET = int(os.environ.get("WASTE_MAX_DET", 100))
MAX_UPLOAD_MB = int(os.environ.get("WASTE_MAX_UPLOAD_MB", 10))

ADVICE = {
    "Low": "Normal monitoring.",
    "Medium": "Cleaning recommended.",
    "High": "Immediate attention required.",
}

_predict_lock = threading.Lock()

def inference_settings() -> dict:
    """GPU with half precision if available, otherwise CPU."""
    if torch.cuda.is_available():
        return {"device": 0, "half": True}
    return {"device": "cpu", "half": False}


def risk_level(coverage_pct: float) -> str:
    """Low / Medium / High from the percent of the image covered by waste."""
    if coverage_pct < LOW_MAX_PCT:
        return "Low"
    if coverage_pct < MEDIUM_MAX_PCT:
        return "Medium"
    return "High"


@lru_cache(maxsize=1)
def load_model(weights: Optional[str] = None) -> YOLO:
    path = Path(weights) if weights else WEIGHTS
    if not path.exists():
        raise FileNotFoundError(
            f"Weights not found: {path}. Put model.pt at model.pt "
            "or set WASTE_WEIGHTS=/path/to/model.pt."
        )
    log.info("loading weights: %s", path)
    return YOLO(str(path))


def assess(
    image: str | Path | np.ndarray,
    model: Optional[YOLO] = None,
    annotate: bool = True,
    conf: Optional[float] = None,
) -> dict:
    """Run the model on an image (path or BGR array) and score the waste.

    Coverage is the share of the image covered by the union of all predicted
    masks, regardless of class. Detections are sorted by confidence. Set
    annotate=False to skip drawing the annotated image (faster).
    """
    if conf is not None and not 0.01 <= conf <= 0.99:
        raise ValueError("conf must be between 0.01 and 0.99")

    model = model or load_model()
    confidence_threshold = CONF if conf is None else conf
    with _predict_lock:
        r = model.predict(image, imgsz=IMGSZ, conf=confidence_threshold, max_det=MAX_DET,
                          verbose=False, **inference_settings())[0]

    names = model.names                                  # {0: 'rigid_plastic', ...}
    h, w = r.orig_shape
    mask = np.zeros((h, w), np.uint8)
    counts = {n: 0 for n in names.values()}

    raw_detections = []
    if r.boxes is not None:
        for class_id, confidence, bbox in zip(
            r.boxes.cls.cpu().numpy(),
            r.boxes.conf.cpu().numpy(),
            r.boxes.xyxy.cpu().numpy(),
        ):
            class_name = names[int(class_id)]
            raw_detections.append(
                (
                    float(confidence),
                    {
                        "class_name": class_name,
                        "confidence": round(float(confidence), 3),
                        "bbox": [int(coordinate) for coordinate in bbox],
                    },
                )
            )
    raw_detections.sort(key=lambda item: item[0], reverse=True)
    detections = [item[1] for item in raw_detections]
    for detection in detections:
        counts[detection["class_name"]] += 1

    if r.masks is not None:
        for poly, _ in zip(r.masks.xy, r.boxes.cls.cpu().numpy()):
            cv2.fillPoly(mask, [poly.astype(np.int32)], 1)

    coverage = 100 * mask.mean()
    level = risk_level(coverage)
    return dict(
        coverage=round(coverage, 1),
        risk=level,
        action=ADVICE[level],
        counts=counts,
        total_items=len(detections),
        detections=detections,
        annotated=r.plot()[..., ::-1] if annotate else None,    # RGB array
    )


def read_upload(file: UploadFile) -> np.ndarray:
    """Read and decode an upload as a BGR image, enforcing the configured limit."""
    limit = MAX_UPLOAD_MB * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"Image larger than {MAX_UPLOAD_MB} MB")

    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "Could not decode the file as an image")
    return image


def image_to_base64_jpeg(rgb: np.ndarray, quality: int = 85) -> str:
    """Encode an RGB image as a base64 JPEG string."""
    bgr = np.ascontiguousarray(rgb[..., ::-1])
    ok, buffer = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Could not encode annotated image as JPEG")
    return base64.b64encode(buffer.tobytes()).decode("ascii")


# --------------------------------------------------------------------------- #
# Web service
# --------------------------------------------------------------------------- #
class Detection(BaseModel):
    class_name: str
    confidence: float
    bbox: list[int]


class Assessment(BaseModel):
    coverage: float
    risk: str
    action: str
    counts: dict[str, int]
    total_items: int
    detections: list[Detection]
    thresholds: dict[str, float]
    annotated_jpeg_base64: Optional[str] = None


router = APIRouter()


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()          # fail fast at startup if the weights are missing
    yield


@router.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "classes": list(load_model().names.values()),
        "imgsz": IMGSZ,
        "conf": CONF,
        "device": str(inference_settings()["device"]),
        "thresholds_pct": {"low_max": LOW_MAX_PCT, "medium_max": MEDIUM_MAX_PCT},
    }


@router.post("/predict", response_model=Assessment)
def predict(
    file: UploadFile = File(..., description="Image file (jpg, png, ...)"),
    annotated: bool = Query(False, description="Also return the annotated image as base64 JPEG"),
    conf: Optional[float] = Query(
        None, ge=0.01, le=0.99, description="Override the model confidence threshold"
    ),
) -> dict:
    image = read_upload(file)
    res = assess(image, annotate=annotated, conf=conf)
    out = {
        "coverage": res["coverage"],
        "risk": res["risk"],
        "action": res["action"],
        "counts": res["counts"],
        "total_items": res["total_items"],
        "detections": res["detections"],
        "thresholds": {"low_max": LOW_MAX_PCT, "medium_max": MEDIUM_MAX_PCT},
    }
    if annotated:
        out["annotated_jpeg_base64"] = image_to_base64_jpeg(res["annotated"])
    return out


app = FastAPI(
    title="Street waste detection",
    description="Detects street waste, measures how much of the image it covers "
                "and returns a cleanup risk level.",
    version="1.0.0",
    lifespan=lifespan,
)
app.include_router(router)


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def _cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_img = sub.add_parser("image", help="assess one image file")
    p_img.add_argument("path")
    p_img.add_argument("--save", help="write the annotated image here")

    p_srv = sub.add_parser("serve", help="start the web service")
    p_srv.add_argument("--host", default="0.0.0.0")
    p_srv.add_argument("--port", type=int, default=8000)

    ns = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)

    if ns.cmd == "serve":
        import uvicorn
        uvicorn.run(app, host=ns.host, port=ns.port)
    else:
        res = assess(ns.path)
        print(f"{res['coverage']}% | {res['risk']} | {res['action']} | {res['counts']}")
        if ns.save:
            cv2.imwrite(ns.save, np.ascontiguousarray(res["annotated"][..., ::-1]))
            print("saved", ns.save)


if __name__ == "__main__":
    _cli()