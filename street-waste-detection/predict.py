from __future__ import annotations

import argparse
import ast
import base64
import json
import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import onnxruntime as ort
import psutil
from fastapi import APIRouter, FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel

log = logging.getLogger("uvicorn.error")

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS = Path(os.environ.get("WASTE_WEIGHTS") or BASE_DIR / "models" / "model_640.onnx")
CONF = float(os.environ.get("WASTE_CONF", 0.25))
MAX_DET = int(os.environ.get("WASTE_MAX_DET", 100))
MAX_UPLOAD_MB = int(os.environ.get("WASTE_MAX_UPLOAD_MB", 10))
IOU_THRESHOLD = 0.45
MASK_THRESHOLD = 0.5

RECYCLING_GROUPS = {
    "recyclable": "Generally recyclable",
    "hard_to_recycle": "Hard to recycle",
    "unsure": "Not sure",
}

RECYCLING_INFO = {
    "metal": {
        "group": "recyclable",
        "note": "Cans and scrap metal are widely accepted.",
    },
    "glass": {
        "group": "recyclable",
        "note": "Often accepted, but broken glass is a hazard. Handle with care.",
    },
    "paper_cardboard": {
        "group": "recyclable",
        "note": "Accepted when clean and dry. Soiled paper, tissues and lined cups usually are not.",
    },
    "rigid_plastic": {
        "group": "recyclable",
        "note": "Bottles and containers are often accepted. Caps, cups, straws and utensils often are not.",
    },
    "plastic_bags_films": {
        "group": "hard_to_recycle",
        "note": "Soft plastics such as bags, wrappers and sachets are rarely accepted in standard collection.",
    },
    "other": {
        "group": "unsure",
        "note": "Mixed or unidentified items. Check before recycling.",
    },
}

# Distinct BGR colors for drawing; assigned by class index.
PALETTE = (
    (0, 0, 255),
    (0, 165, 255),
    (0, 255, 255),
    (0, 255, 0),
    (255, 0, 0),
    (255, 0, 255),
    (128, 0, 255),
    (255, 255, 0),
)

_predict_lock = threading.Lock()


def rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024


def recycling_group(class_name: str) -> str:
    info = RECYCLING_INFO.get(class_name)
    return info["group"] if info is not None else "unsure"


def _parse_names(raw_names: Optional[str]) -> dict[int, str]:
    if not raw_names:
        raise ValueError("ONNX model metadata does not contain 'names'")
    try:
        names_obj = json.loads(raw_names)
    except json.JSONDecodeError:
        # Older Ultralytics exports store a Python dict repr with single quotes.
        names_obj = ast.literal_eval(raw_names)
    if isinstance(names_obj, dict):
        names = {int(key): str(value) for key, value in names_obj.items()}
    elif isinstance(names_obj, list):
        names = {index: str(value) for index, value in enumerate(names_obj)}
    else:
        raise ValueError(f"Unsupported ONNX metadata 'names' format: {type(names_obj).__name__}")
    if sorted(names) != list(range(len(names))):
        raise ValueError(f"ONNX class ids must be contiguous from 0, got {sorted(names)}")
    return dict(sorted(names.items()))


class OnnxModel:
    """Loaded ONNX Runtime session and the metadata needed for inference."""

    def __init__(self, path: Path):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(
                f"Weights not found: {self.path}. Put the ONNX model in models/ "
                "or set WASTE_WEIGHTS=/path/to/model.onnx."
            )
        log.info("loading ONNX model: %s", self.path)
        self.session = ort.InferenceSession(
            str(self.path), providers=["CPUExecutionProvider"]
        )

        inputs = self.session.get_inputs()
        if len(inputs) != 1:
            raise ValueError(f"Expected one model input, got {len(inputs)}")
        model_input = inputs[0]
        input_shape = model_input.shape
        if (
            len(input_shape) != 4
            or not all(isinstance(dim, int) for dim in input_shape)
            or input_shape[0] != 1
            or input_shape[1] != 3
        ):
            raise ValueError(
                f"Expected static ONNX input [1, 3, H, W], got {input_shape}"
            )
        if input_shape[2] != input_shape[3]:
            raise ValueError(f"Expected a square input, got {input_shape}")
        self.input_name = model_input.name
        self.imgsz = int(input_shape[2])
        self.imgsz_h = int(input_shape[2])
        self.imgsz_w = int(input_shape[3])

        metadata = self.session.get_modelmeta().custom_metadata_map
        self.names = _parse_names(metadata.get("names"))
        self.nc = len(self.names)
        self.colors = {
            class_id: PALETTE[class_id % len(PALETTE)] for class_id in self.names
        }

        outputs = self.session.get_outputs()
        self.output_names = [output.name for output in outputs]
        detection = None
        prototypes = None
        for output in outputs:
            shape = output.shape
            if shape is None or not all(isinstance(dim, int) for dim in shape):
                continue
            if len(shape) == 3 and shape[0] == 1:
                detection = output
            elif len(shape) == 4 and shape[0] == 1:
                prototypes = output
        if detection is None or prototypes is None:
            raise ValueError(
                "Could not find detection [1, C, M] and prototype [1, nm, H, W] "
                f"outputs in {[(o.name, o.shape) for o in outputs]}"
            )

        self.det_name = detection.name
        self.proto_name = prototypes.name
        self.nm = int(prototypes.shape[1])
        channels = int(detection.shape[1])
        expected_channels = 4 + self.nc + self.nm
        if channels != expected_channels:
            raise ValueError(
                f"Detection tensor has {channels} channels; expected "
                f"4 + {self.nc} classes + {self.nm} mask coefficients = "
                f"{expected_channels}"
            )
        self.proto_h = int(prototypes.shape[2])
        self.proto_w = int(prototypes.shape[3])
        self.mask_stride_x = self.imgsz_w / self.proto_w
        self.mask_stride_y = self.imgsz_h / self.proto_h

        log.info(
            "loaded ONNX model: imgsz=%d classes=%d outputs=%s(det %s) "
            "%s(proto %s) nm=%d",
            self.imgsz,
            self.nc,
            self.det_name,
            list(detection.shape),
            self.proto_name,
            list(prototypes.shape),
            self.nm,
        )
        unmapped = sorted(
            name for name in self.names.values() if name not in RECYCLING_INFO
        )
        if unmapped:
            log.warning("Unmapped model classes: %s", ", ".join(unmapped))


_MODEL: Optional[OnnxModel] = None


def load_model(weights: Optional[str] = None) -> OnnxModel:
    """Return the process-wide ONNX model, loaded once at module import."""
    global _MODEL
    if _MODEL is None:
        path = Path(weights) if weights else WEIGHTS
        _MODEL = OnnxModel(path)
    return _MODEL


# Module-level singleton: the ONNX session is created once at import time.
_MODEL = load_model()
IMGSZ = _MODEL.imgsz


def _as_bgr(image: str | Path | np.ndarray) -> np.ndarray:
    if isinstance(image, (str, Path)):
        img = cv2.imread(str(image), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {image}")
        return img
    if not isinstance(image, np.ndarray):
        raise TypeError(f"Unsupported image type: {type(image).__name__}")
    img = image
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected a 3-channel image, got shape {img.shape}")
    return img


def _letterbox(
    image_bgr: np.ndarray, imgsz_h: int, imgsz_w: int
) -> tuple[np.ndarray, tuple[float, int, int, int, int]]:
    height, width = image_bgr.shape[:2]
    scale = min(imgsz_w / width, imgsz_h / height)
    new_w = max(1, min(imgsz_w, int(round(width * scale))))
    new_h = max(1, min(imgsz_h, int(round(height * scale))))
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_w = imgsz_w - new_w
    pad_h = imgsz_h - new_h
    pad_left = pad_w // 2
    pad_top = pad_h // 2
    padded = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_h - pad_top,
        pad_left,
        pad_w - pad_left,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = rgb.astype(np.float32) / 255.0
    tensor = np.transpose(tensor, (2, 0, 1))[None]
    return np.ascontiguousarray(tensor), (scale, pad_left, pad_top, new_w, new_h)


def _xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    xyxy = np.empty_like(boxes, dtype=np.float32)
    half_w = boxes[:, 2] / 2.0
    half_h = boxes[:, 3] / 2.0
    xyxy[:, 0] = boxes[:, 0] - half_w
    xyxy[:, 1] = boxes[:, 1] - half_h
    xyxy[:, 2] = boxes[:, 0] + half_w
    xyxy[:, 3] = boxes[:, 1] + half_h
    return xyxy


def _nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_threshold: float,
    max_det: int,
) -> np.ndarray:
    if boxes.shape[0] == 0 or max_det <= 0:
        return np.empty((0,), dtype=np.int64)
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0 and len(keep) < max_det:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        same_class = class_ids[rest] == class_ids[i]
        order = rest[~((iou > iou_threshold) & same_class)]
    return np.asarray(keep, dtype=np.int64)


def _postprocess(
    model: OnnxModel,
    det: np.ndarray,
    lb_meta: tuple[float, int, int, int, int],
    orig_hw: tuple[int, int],
    conf_threshold: float,
    max_det: int,
) -> list[dict]:
    pred = np.asarray(det)[0].T
    expected_channels = 4 + model.nc + model.nm
    if pred.shape[1] != expected_channels:
        raise ValueError(
            f"Detection tensor has {pred.shape[1]} channels; expected {expected_channels}"
        )

    boxes_cxcywh = pred[:, :4]
    class_scores = pred[:, 4 : 4 + model.nc]
    mask_coeffs = pred[:, 4 + model.nc : 4 + model.nc + model.nm]

    class_ids = np.argmax(class_scores, axis=1)
    scores = class_scores[np.arange(class_scores.shape[0]), class_ids]
    candidates = np.flatnonzero(scores >= conf_threshold)
    if candidates.size == 0:
        return []

    boxes_lb = _xywh_to_xyxy(boxes_cxcywh[candidates])
    scores = scores[candidates]
    class_ids = class_ids[candidates]
    mask_coeffs = mask_coeffs[candidates]

    kept = _nms(boxes_lb, scores, class_ids, IOU_THRESHOLD, max_det)
    if kept.size == 0:
        return []

    scale, pad_left, pad_top, _, _ = lb_meta
    orig_h, orig_w = orig_hw
    items: list[dict] = []
    for index in kept:
        x1_lb, y1_lb, x2_lb, y2_lb = boxes_lb[index]
        x1 = float(np.clip((x1_lb - pad_left) / scale, 0, orig_w))
        y1 = float(np.clip((y1_lb - pad_top) / scale, 0, orig_h))
        x2 = float(np.clip((x2_lb - pad_left) / scale, 0, orig_w))
        y2 = float(np.clip((y2_lb - pad_top) / scale, 0, orig_h))
        bbox = [
            int(x1),
            int(y1),
            int(x2),
            int(y2),
        ]
        bbox[0] = min(max(bbox[0], 0), orig_w)
        bbox[1] = min(max(bbox[1], 0), orig_h)
        bbox[2] = min(max(bbox[2], bbox[0]), orig_w)
        bbox[3] = min(max(bbox[3], bbox[1]), orig_h)

        class_id = int(class_ids[index])
        class_name = model.names[class_id]
        confidence = float(scores[index])
        item = {
            "class_id": class_id,
            "box_lb": np.array([x1_lb, y1_lb, x2_lb, y2_lb], dtype=np.float32),
            "coeffs": mask_coeffs[index].astype(np.float32),
            "bbox": bbox,
            "detection": {
                "class_name": class_name,
                "confidence": round(confidence, 3),
                "bbox": bbox,
                "group": recycling_group(class_name),
            },
        }
        items.append(item)
    return items


def _assemble_mask(
    model: OnnxModel,
    coeffs: np.ndarray,
    proto: np.ndarray,
    box_lb: np.ndarray,
    lb_meta: tuple[float, int, int, int, int],
    orig_hw: tuple[int, int],
) -> Optional[np.ndarray]:
    logits = coeffs @ proto.reshape(model.nm, -1)
    logits = logits.reshape(model.proto_h, model.proto_w)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))

    bx1 = float(np.clip(box_lb[0], 0, model.imgsz_w))
    by1 = float(np.clip(box_lb[1], 0, model.imgsz_h))
    bx2 = float(np.clip(box_lb[2], 0, model.imgsz_w))
    by2 = float(np.clip(box_lb[3], 0, model.imgsz_h))

    px1 = max(0, min(model.proto_w, int(np.floor(bx1 / model.mask_stride_x))))
    py1 = max(0, min(model.proto_h, int(np.floor(by1 / model.mask_stride_y))))
    px2 = max(0, min(model.proto_w, int(np.ceil(bx2 / model.mask_stride_x))))
    py2 = max(0, min(model.proto_h, int(np.ceil(by2 / model.mask_stride_y))))

    tx1 = max(0, min(model.imgsz_w, int(np.floor(bx1))))
    ty1 = max(0, min(model.imgsz_h, int(np.floor(by1))))
    tx2 = max(0, min(model.imgsz_w, int(np.ceil(bx2))))
    ty2 = max(0, min(model.imgsz_h, int(np.ceil(by2))))
    if px2 <= px1 or py2 <= py1 or tx2 <= tx1 or ty2 <= ty1:
        return None

    crop = probs[py1:py2, px1:px2]
    resized = cv2.resize(
        crop, (tx2 - tx1, ty2 - ty1), interpolation=cv2.INTER_LINEAR
    )
    letterboxed = np.zeros((model.imgsz_h, model.imgsz_w), dtype=np.float32)
    letterboxed[ty1:ty2, tx1:tx2] = resized

    scale, pad_left, pad_top, new_w, new_h = lb_meta
    unpadded = letterboxed[pad_top : pad_top + new_h, pad_left : pad_left + new_w]
    orig_h, orig_w = orig_hw
    mask = cv2.resize(unpadded, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    return mask >= MASK_THRESHOLD


def _annotate(
    image_bgr: np.ndarray,
    model: OnnxModel,
    items: list[dict],
    proto: np.ndarray,
    lb_meta: tuple[float, int, int, int, int],
) -> np.ndarray:
    annotated = image_bgr.copy()
    orig_h, orig_w = annotated.shape[:2]
    overlay_alpha = 0.45
    for item in items:
        class_id = item["class_id"]
        color = model.colors[class_id]
        color_arr = np.asarray(color, dtype=np.float32)

        mask = _assemble_mask(
            model,
            item["coeffs"],
            proto,
            item["box_lb"],
            lb_meta,
            (orig_h, orig_w),
        )
        if mask is not None and mask.any():
            annotated[mask] = (
                annotated[mask].astype(np.float32) * (1.0 - overlay_alpha)
                + color_arr * overlay_alpha
            ).astype(np.uint8)

        x1, y1, x2, y2 = item["bbox"]
        cv2.rectangle(
            annotated, (x1, y1), (x2, y2), color, 2, lineType=cv2.LINE_AA
        )
        detection = item["detection"]
        label = f"{detection['class_name']} {detection['confidence']:.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1
        (text_w, text_h), baseline = cv2.getTextSize(
            label, font, font_scale, thickness
        )
        label_y1 = y1 - text_h - baseline - 4
        if label_y1 < 0:
            label_y1 = y1
        label_x2 = min(orig_w, x1 + text_w + 6)
        cv2.rectangle(
            annotated,
            (x1, label_y1),
            (label_x2, label_y1 + text_h + baseline + 4),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (x1 + 3, label_y1 + text_h + 2),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )
    return annotated[..., ::-1]  # RGB array


def _infer(
    image: str | Path | np.ndarray,
    model: OnnxModel,
    conf_threshold: float,
    max_det: int,
    annotate: bool,
) -> tuple[list[dict], Optional[np.ndarray]]:
    image_bgr = _as_bgr(image)
    orig_h, orig_w = image_bgr.shape[:2]
    tensor, lb_meta = _letterbox(image_bgr, model.imgsz_h, model.imgsz_w)

    raw_outputs = model.session.run(None, {model.input_name: tensor})
    outputs = dict(zip(model.output_names, raw_outputs))
    det = outputs[model.det_name]
    proto = outputs[model.proto_name]

    items = _postprocess(
        model, det, lb_meta, (orig_h, orig_w), conf_threshold, max_det
    )
    detections = [item["detection"] for item in items]
    annotated = (
        _annotate(image_bgr, model, items, proto, lb_meta) if annotate else None
    )
    return detections, annotated


def assess(
    image: str | Path | np.ndarray,
    model: Optional[OnnxModel] = None,
    annotate: bool = True,
    conf: Optional[float] = None,
) -> dict:
    """Run the model and return class counts and recycling groups.

    Detections are sorted by confidence. Set annotate=False to skip drawing
    the annotated image (faster).
    """
    if conf is not None and not 0.01 <= conf <= 0.99:
        raise ValueError("conf must be between 0.01 and 0.99")

    model = model or load_model()
    confidence_threshold = CONF if conf is None else conf
    with _predict_lock:
        log.info(f"[mem] before infer rss={rss_mb():.1f} MB")
        detections, annotated = _infer(
            image, model, confidence_threshold, MAX_DET, annotate
        )
        log.info(f"[mem] after infer  rss={rss_mb():.1f} MB")

    names = model.names
    counts = {name: 0 for name in names.values()}
    recycling = {group: 0 for group in RECYCLING_GROUPS}
    for detection in detections:
        counts[detection["class_name"]] += 1
        recycling[detection["group"]] += 1

    return dict(
        counts=counts,
        total_items=len(detections),
        detections=detections,
        recycling=recycling,
        annotated=annotated,
    )


def decode_image(data: bytes) -> np.ndarray:
    limit = MAX_UPLOAD_MB * 1024 * 1024
    if len(data) > limit:
        raise ValueError(f"Image larger than {MAX_UPLOAD_MB} MB")
    if not data:
        raise ValueError("Could not decode the file as an image")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode the file as an image")
    return image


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


router = APIRouter()


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info(
        f"[mem] startup rss={rss_mb():.1f} MB weights={WEIGHTS} imgsz={IMGSZ}"
    )
    yield


@router.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "classes": list(load_model().names.values()),
        "imgsz": IMGSZ,
        "conf": CONF,
        "device": "cpu",
        "recycling_groups": list(RECYCLING_GROUPS),
    }


@router.get("/materials")
def materials() -> dict:
    return {
        "groups": RECYCLING_GROUPS,
        "classes": RECYCLING_INFO,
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
        "counts": res["counts"],
        "total_items": res["total_items"],
        "detections": res["detections"],
        "recycling": res["recycling"],
    }
    if annotated:
        out["annotated_jpeg_base64"] = image_to_base64_jpeg(res["annotated"])
    return out


app = FastAPI(
    title="Street waste detection",
    description="Detects street waste, counts items by class, and groups them "
                "by generic recycling material. Local collection rules differ.",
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
        print(f"total items: {res['total_items']}")
        nonzero_counts = {name: count for name, count in res["counts"].items() if count}
        print(f"class counts: {nonzero_counts}")
        print(f"recycling: {res['recycling']}")
        if ns.save:
            cv2.imwrite(ns.save, np.ascontiguousarray(res["annotated"][..., ::-1]))
            print("saved", ns.save)


if __name__ == "__main__":
    _cli()
