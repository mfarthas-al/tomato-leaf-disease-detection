"""
Tomato Leaf Disease Detection API.

A small Flask service for the web demo. It runs two ONNX models with onnxruntime,
so it needs no PyTorch and fits in a free Render instance:

1. Leaf validator (EfficientNet-B0): checks the photo is a tomato leaf.
2. Detector (YOLOv8s): finds Early Blight, Late Blight, Leaf Miner and healthy areas.

Treatment and prevention advice for each disease found comes straight from
knowledge_base.json (sourced mainly from the Department of Agriculture Sri Lanka).

Routes:
  GET  /health   status check, also used by the keep-alive job
  POST /predict  form-data field "image" -> detections, annotated image, treatment advice
"""

import base64
import json
import os
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from flask import Flask, jsonify, request
from flask_cors import CORS

MODELS_DIR = Path(__file__).resolve().parent / "models"

# Leaf validator
VALIDATOR_CLASSES = ["tomato_leaf", "other_plant_leaf", "random_object"]
VALIDATOR_THRESHOLD = 0.5
VALIDATOR_MESSAGES = {
    "other_plant_leaf": "This looks like a different plant's leaf, not a tomato leaf. Please upload a photo of a tomato leaf.",
    "random_object": "This doesn't look like a leaf at all. Please upload a clear photo of a tomato leaf.",
}
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Detector
CLASS_NAMES = ["Early_Blight", "Late_Blight", "Healthy", "Leaf_Miner"]
CLASS_COLORS_BGR = {
    "Early_Blight": (50, 100, 255),
    "Late_Blight": (255, 180, 50),
    "Healthy": (60, 200, 60),
    "Leaf_Miner": (0, 165, 255),
}
INPUT_SIZE = 640
CONF_THRESHOLD = 0.30
IOU_THRESHOLD = 0.45
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_SIDE = 1600  # large photos are shrunk first to save memory and time

# Treatment knowledge base
KB = json.loads((Path(__file__).resolve().parent / "knowledge_base.json").read_text(encoding="utf-8"))
KB_KEYS = {"Early_Blight": "early_blight", "Late_Blight": "late_blight", "Leaf_Miner": "leaf_miner"}
UNVERIFIED_SOURCES = {"GENERAL_IPM_UNVERIFIED"}


def source_info(source_id):
    for s in KB["metadata"]["sources"]:
        if s["id"] == source_id:
            return {"id": source_id, "name": s["name"], "url": s.get("url") or None,
                    "verified": source_id not in UNVERIFIED_SOURCES}
    return {"id": None, "name": source_id, "url": None, "verified": True}


def disease_advice(class_name):
    d = KB["diseases"][KB_KEYS[class_name]]
    t = d["treatment"]
    return {
        "class_name": class_name,
        "name": d["name"],
        "scientific_name": d.get("scientific_name"),
        "type": d.get("type"),
        "sprays": [{
            "product": c.get("fungicide") or c.get("insecticide") or c.get("product"),
            "dosage": c.get("dosage"),
            "interval": c.get("interval"),
            "pre_harvest_interval": c.get("pre_harvest_interval"),
            "action": c.get("type"),
            "source": source_info(c.get("source")),
        } for c in t.get("chemical", [])],
        "biological": [{
            "agent": b.get("agent"),
            "kind": b.get("type"),
            "source": source_info(b.get("source")),
        } for b in t.get("biological", [])],
        "tips": t.get("application_tips", []),
        "prevention": [{"category": p["category"], "practices": p["practices"]} for p in d.get("prevention", [])],
    }


def combined_advice(diseases):
    """Guidance for treating several detected problems together."""
    blights = {"Early_Blight", "Late_Blight"} & diseases
    notes = KB["co_occurrence_guidance"]["notes"]
    picked = []
    if len(blights) == 2:
        picked.append(notes[0])
    if "Leaf_Miner" in diseases and blights:
        picked.append(notes[1])
    if len(blights) == 2 and "Leaf_Miner" in diseases:
        picked.append(notes[2])
    return [{"topic": n["topic"], "text": n["text"], "source": source_info(n["source"])} for n in picked]


def treatment_for(diseases_found):
    found = {d for d in diseases_found if d in KB_KEYS}
    if not found:
        return None
    return {
        "diseases": [disease_advice(d) for d in sorted(found)],
        "combined": combined_advice(found),
    }


opts = ort.SessionOptions()
opts.intra_op_num_threads = 1
opts.inter_op_num_threads = 1
validator = ort.InferenceSession(str(MODELS_DIR / "leaf_validator.onnx"), opts, providers=["CPUExecutionProvider"])
detector = ort.InferenceSession(str(MODELS_DIR / "detector.onnx"), opts, providers=["CPUExecutionProvider"])

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
allowed = os.getenv("ALLOWED_ORIGINS", "*")
CORS(app, origins=[o.strip() for o in allowed.split(",")] if allowed != "*" else "*")


def classify_leaf(img_bgr):
    """Return (is_tomato_leaf, predicted_class)."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    x = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    x = ((x - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None]
    logits = validator.run(None, {validator.get_inputs()[0].name: x})[0][0]
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    pred = VALIDATOR_CLASSES[int(np.argmax(probs))]
    return pred == "tomato_leaf" and probs[0] >= VALIDATOR_THRESHOLD, pred


def letterbox(img, size=INPUT_SIZE):
    """Resize keeping aspect ratio and pad to a square, as YOLOv8 expects."""
    h, w = img.shape[:2]
    scale = min(size / h, size / w)
    nh, nw = round(h * scale), round(w * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, scale, left, top


def detect(img_bgr):
    h, w = img_bgr.shape[:2]
    padded, scale, pad_x, pad_y = letterbox(img_bgr)
    x = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    out = detector.run(None, {detector.get_inputs()[0].name: x})[0][0].T  # (8400, 4 + classes)

    scores = out[:, 4:]
    cls_ids = scores.argmax(axis=1)
    confs = scores[np.arange(len(scores)), cls_ids]
    keep = confs >= CONF_THRESHOLD
    boxes, confs, cls_ids = out[keep, :4], confs[keep], cls_ids[keep]
    if len(boxes) == 0:
        return []

    # centre x, centre y, width, height -> corners in original image pixels
    xyxy = np.empty_like(boxes)
    xyxy[:, 0] = (boxes[:, 0] - boxes[:, 2] / 2 - pad_x) / scale
    xyxy[:, 1] = (boxes[:, 1] - boxes[:, 3] / 2 - pad_y) / scale
    xyxy[:, 2] = (boxes[:, 0] + boxes[:, 2] / 2 - pad_x) / scale
    xyxy[:, 3] = (boxes[:, 1] + boxes[:, 3] / 2 - pad_y) / scale
    xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w)
    xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h)

    detections = []
    for c in np.unique(cls_ids):  # non-maximum suppression per class
        idx = np.where(cls_ids == c)[0]
        rects = [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in xyxy[idx]]
        kept = cv2.dnn.NMSBoxes(rects, confs[idx].tolist(), CONF_THRESHOLD, IOU_THRESHOLD)
        for k in np.array(kept).flatten():
            i = idx[k]
            x1, y1, x2, y2 = (int(v) for v in xyxy[i])
            detections.append({
                "class_name": CLASS_NAMES[int(c)],
                "confidence": round(float(confs[i]), 4),
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            })
    detections.sort(key=lambda d: d["confidence"], reverse=True)
    return detections


def draw_detections(img, detections):
    out = img.copy()
    thickness = max(2, round(max(img.shape[:2]) / 400))
    font_scale = max(0.55, max(img.shape[:2]) / 1400)
    for d in detections:
        color = CLASS_COLORS_BGR[d["class_name"]]
        x1, y1, x2, y2 = d["x1"], d["y1"], d["x2"], d["y2"]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        label = f"{d['class_name'].replace('_', ' ')} {d['confidence']:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        ty = max(y1, th + 8)
        cv2.rectangle(out, (x1, ty - th - 8), (x1 + tw + 6, ty), color, -1)
        cv2.putText(out, label, (x1 + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return out


def encode_image(img):
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return base64.b64encode(buf).decode("utf-8")


def fail(message, status="invalid", code=200):
    return jsonify({"status": status, "message": message, "detections": [], "diseases_found": []}), code


@app.get("/")
@app.get("/health")
def health():
    return jsonify({"status": "ok", "model": "YOLOv8s (ONNX)", "classes": CLASS_NAMES})


@app.post("/predict")
def predict():
    file = request.files.get("image")
    if file is None:
        return fail("No image was uploaded.", "error", 400)

    img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return fail("This file could not be read as an image. Please upload a JPG or PNG.", "error", 400)

    h, w = img.shape[:2]
    if max(h, w) > MAX_SIDE:
        s = MAX_SIDE / max(h, w)
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)

    if float(np.std(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))) < 10:
        return fail("The image looks blank. Please upload a clear photo of a tomato leaf.")

    is_leaf, leaf_class = classify_leaf(img)
    if not is_leaf:
        return fail(VALIDATOR_MESSAGES.get(leaf_class, "This is not a tomato leaf image."))

    detections = detect(img)
    if not detections:
        return jsonify({
            "status": "no_detection",
            "message": "No disease symptoms were detected on this tomato leaf. If the leaf looks unhealthy, try a closer, well-lit photo.",
            "detections": [], "diseases_found": [],
            "annotated_image": encode_image(img),
        })

    diseases_found = sorted({d["class_name"] for d in detections})
    return jsonify({
        "status": "ok",
        "detections": detections,
        "diseases_found": diseases_found,
        "multiple_diseases": len([d for d in diseases_found if d != "Healthy"]) >= 2,
        "annotated_image": encode_image(draw_detections(img, detections)),
        "treatment": treatment_for(diseases_found),
    })


@app.errorhandler(413)
def too_large(_):
    return fail("The image is larger than 10 MB. Please upload a smaller photo.", "error", 413)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 5000)), debug=False)
