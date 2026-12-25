from __future__ import annotations

import argparse
import base64
import logging
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel

from inference import (
    CONF,
    IMGSZ,
    MAX_UPLOAD_MB,
    RECYCLING_GROUPS,
    RECYCLING_INFO,
    assess,
    decode_image,
    load_model,
)


def read_upload(file: UploadFile) -> np.ndarray:
    limit = MAX_UPLOAD_MB * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"Image larger than {MAX_UPLOAD_MB} MB")
    try:
        return decode_image(data)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


def image_to_base64_jpeg(rgb: np.ndarray, quality: int = 85) -> str:
    bgr = np.ascontiguousarray(rgb[..., ::-1])
    ok, buffer = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Could not encode annotated image as JPEG")
    return base64.b64encode(buffer.tobytes()).decode("ascii")


# Web service
class Detection(BaseModel):
    class_name: str
    confidence: float
    bbox: list[int]
    group: str


class Assessment(BaseModel):
    counts: dict[str, int]
    total_items: int
    detections: list[Detection]
    recycling: dict[str, int]
    annotated_jpeg_base64: Optional[str] = None


app = FastAPI(
    title="Street waste detection",
    description="Detects street waste, counts items by class, and groups them "
                "by generic recycling material. Local collection rules differ.",
    version="1.0.0",
)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "classes": list(load_model().names.values()),
        "imgsz": IMGSZ,
        "conf": CONF,
        "device": "cpu",
        "recycling_groups": list(RECYCLING_GROUPS),
    }


@app.get("/materials")
def materials() -> dict:
    return {
        "groups": RECYCLING_GROUPS,
        "classes": RECYCLING_INFO,
    }


@app.post("/predict", response_model=Assessment)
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
        "counts": res["counts"],
        "total_items": res["total_items"],
        "detections": res["detections"],
        "recycling": res["recycling"],
    }
    if annotated:
        out["annotated_jpeg_base64"] = image_to_base64_jpeg(res["annotated"])
    return out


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
        print(f"total items: {res['total_items']}")
        nonzero_counts = {name: count for name, count in res["counts"].items() if count}
        print(f"class counts: {nonzero_counts}")
        print(f"recycling: {res['recycling']}")
        if ns.save:
            cv2.imwrite(ns.save, np.ascontiguousarray(res["annotated"][..., ::-1]))
            print("saved", ns.save)


if __name__ == "__main__":
    _cli()
