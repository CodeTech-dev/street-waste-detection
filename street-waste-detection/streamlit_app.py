from __future__ import annotations

import os

import streamlit as st

st.set_page_config(page_title="Street Waste Detection", page_icon="♻️")

# Copy Streamlit secrets into the environment before predict reads them at import.
for _key in ("WASTE_WEIGHTS", "WASTE_CONF"):
    try:
        _value = st.secrets[_key]
    except Exception:
        continue
    if _value is not None:
        os.environ[_key] = str(_value)

import cv2
import numpy as np

try:
    import predict
except Exception as exc:
    st.error(f"Could not load the detection model: {exc}")
    st.stop()

MAX_IMAGE_SIDE = 1600


def _friendly_name(name: str) -> str:
    return name.replace("_", " ").strip().capitalize()


def _shrink_for_inference(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= MAX_IMAGE_SIDE:
        return image
    scale = MAX_IMAGE_SIDE / longest
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)


def _render_result(result: dict, conf_threshold: float) -> None:
    annotated = result["annotated"]
    if annotated is not None:
        st.image(annotated, caption="Detected items")

    counts = result["counts"]
    types_found = sum(1 for count in counts.values() if count > 0)
    total_col, types_col = st.columns(2)
    total_col.metric("Total items", result["total_items"])
    types_col.metric("Types found", types_found)

    if result["total_items"] == 0:
        st.info(
            f"No waste items were detected at a confidence of {conf_threshold:.2f} "
            "or higher. Try lowering the confidence to catch more, but expect "
            "more false alarms."
        )
    else:
        material_rows = []
        for name, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
            if count <= 0:
                continue
            info = predict.RECYCLING_INFO.get(name, {})
            group_key = info.get("group") or predict.recycling_group(name)
            group_label = predict.RECYCLING_GROUPS.get(
                group_key, predict.RECYCLING_GROUPS.get("unsure", "Not sure")
            )
            material_rows.append(
                {
                    "Material": _friendly_name(name),
                    "Items": count,
                    "Recycling": group_label,
                    "What to know": info.get("note", "")
                    or "No material note available.",
                }
            )
        st.subheader("Materials found")
        st.dataframe(material_rows, hide_index=True)

        st.subheader("Detections")
        detection_rows = [
            {
                "Class": _friendly_name(detection["class_name"]),
                "Confidence": round(float(detection["confidence"]) * 100),
                "Group": predict.RECYCLING_GROUPS.get(
                    detection["group"], detection["group"]
                ),
            }
            for detection in result["detections"]
        ]
        st.dataframe(detection_rows, hide_index=True)


st.title("Street Waste Detection")
st.write(
    "Upload a street photo to detect waste items, count them by material, "
    "and see which materials are generally recyclable."
)

uploaded = st.file_uploader("Street photo", type=["jpg", "jpeg", "png", "webp"])

default_conf = min(max(float(predict.CONF), 0.01), 0.99)
confidence = st.slider(
    "Confidence threshold",
    min_value=0.01,
    max_value=0.99,
    value=default_conf,
    step=0.01,
    help="Lower finds more items but adds false alarms.",
)

if uploaded is not None:
    try:
        image = predict.decode_image(uploaded.getvalue())
        image = _shrink_for_inference(image)
        result = predict.assess(image, conf=confidence)
    except ValueError as exc:
        st.error(f"Could not analyze the image: {exc}")
    except Exception:
        st.error("Could not analyze the image. Please try again.")
    else:
        _render_result(result, confidence)

st.caption(
    "This is a generic recycling guide; local collection rules differ. "
    "The model can miss items, and piles or overlapping objects are undercounted. "
    "Photos are processed in memory and are not stored."
)
