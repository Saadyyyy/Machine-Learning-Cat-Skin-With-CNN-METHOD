import os
import io
import json
import glob
from typing import List, Dict, Any

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image

try:
    from ultralytics import YOLOv10  # type: ignore
except Exception:
    YOLOv10 = None  # YOLOv10 optional, handled gracefully

# Allow loading YOLOv10 .pt checkpoints under PyTorch >=2.6 (weights_only=True)
try:
    import torch  # type: ignore
    from ultralytics.nn.tasks import YOLOv10DetectionModel  # type: ignore
    try:
        torch.serialization.add_safe_globals([YOLOv10DetectionModel])
    except Exception:
        pass
    # Monkey-patch torch.load to default weights_only=False for Ultralytics compatibility on PyTorch>=2.6
    try:
        _orig_torch_load = torch.load
        def _patched_torch_load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return _orig_torch_load(*args, **kwargs)
        torch.load = _patched_torch_load  # type: ignore
    except Exception:
        pass
except Exception:
    pass


MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join("models", "catskin.keras"))
LABELS_PATH = os.environ.get("LABELS_PATH")

app = FastAPI(title="Cat Skin Disease Classifier API", version="1.0")


class ModelState:
    model = None
    image_size = 224
    labels: Dict[int, str] = {}
    yolo = None
    yolo_names: Dict[int, str] = {}


def _find_fallback_model() -> str:
    candidates = []
    for pattern in [os.path.join("models", "*_best.keras"), os.path.join("models", "*_final.keras")]:
        candidates.extend(glob.glob(pattern))
    if not candidates:
        return MODEL_PATH
    candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return candidates[0]


def _load_label_map() -> Dict[int, str]:
    # 1) explicit path
    if LABELS_PATH and os.path.exists(LABELS_PATH):
        with open(LABELS_PATH, "r") as f:
            data = json.load(f)
        return {int(k): str(v) for k, v in data.items()}
    # 2) latest labels in models/
    label_files = glob.glob(os.path.join("models", "*_labels.json"))
    if label_files:
        label_files.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        with open(label_files[0], "r") as f:
            data = json.load(f)
        return {int(k): str(v) for k, v in data.items()}
    # 3) fallback generic labels
    return {}


def _infer_image_size(model: tf.keras.Model) -> int:
    shape = model.input_shape
    if isinstance(shape, list):
        shape = shape[0]
    h = shape[1] if len(shape) > 1 else 224
    return int(h or 224)


@app.on_event("startup")
def load_model_on_startup():
    path = MODEL_PATH
    if not os.path.exists(path):
        path = _find_fallback_model()
    
    if not os.path.exists(path):
        print(f"Warning: Model file not found at {MODEL_PATH}. API will run in mock mode for demonstration.")
        ModelState.model = None
        ModelState.labels = {}
    else:
        try:
            ModelState.model = tf.keras.models.load_model(path)
            ModelState.image_size = _infer_image_size(ModelState.model)
            ModelState.labels = _load_label_map()
        except Exception as e:
            print(f"Error loading model: {e}")
            ModelState.model = None

    # Load YOLOv10 if available
    if YOLOv10 is not None:
        # Prefer local weight if exists, otherwise fallback to pretrained hub
        yolo10_weight = os.environ.get("YOLOV10_MODEL", "yolov10n.pt")
        try:
            if os.path.exists(yolo10_weight):
                try:
                    ModelState.yolo = YOLOv10(yolo10_weight)
                except Exception:
                    # Fallback to pretrained hub if local .pt fails to load (e.g., PyTorch weights_only)
                    ModelState.yolo = YOLOv10.from_pretrained("jameslahm/yolov10n")
            else:
                # Auto-download pretrained weights from the official repo hub
                ModelState.yolo = YOLOv10.from_pretrained("jameslahm/yolov10n")
            # model.names is a dict {index: name}
            ModelState.yolo_names = ModelState.yolo.names if hasattr(ModelState.yolo, "names") else {}
        except Exception:
            ModelState.yolo = None
            ModelState.yolo_names = {}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": ModelState.model is not None,
        "image_size": ModelState.image_size,
        "num_labels": len(ModelState.labels) if ModelState.labels else 0,
        "yolo_loaded": ModelState.yolo is not None,
    }


@app.get("/labels")
def labels():
    return {"labels": ModelState.labels}


def _read_image_bytes_to_tensor(data: bytes, image_size: int) -> tf.Tensor:
    img = tf.io.decode_image(data, channels=3, expand_animations=False)
    img = tf.cast(img, tf.float32)  # keep range 0..255; model handles normalization internally
    img = tf.image.resize(img, [image_size, image_size], method=tf.image.ResizeMethod.BILINEAR)
    return img


def _read_image_bytes_to_pil(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data)).convert("RGB")


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if ModelState.model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    if file.content_type not in {"image/jpeg", "image/png", "image/jpg"}:
        raise HTTPException(status_code=400, detail="File harus berupa gambar JPEG/PNG")

    data = await file.read()
    try:
        img = _read_image_bytes_to_tensor(data, ModelState.image_size)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Gagal membaca gambar: {e}")

    batch = tf.expand_dims(img, axis=0)
    preds = ModelState.model.predict(batch, verbose=0)
    probs = preds[0]
    top_idx = int(np.argmax(probs))
    top_prob = float(np.max(probs))

    label_name = ModelState.labels.get(top_idx, str(top_idx))
    topk_idx = list(np.argsort(probs)[::-1][:3])
    topk = [
        {
            "index": int(i),
            "label": ModelState.labels.get(int(i), str(int(i))),
            "prob": float(probs[i]),
        }
        for i in topk_idx
    ]

    return {
        "predicted_index": top_idx,
        "predicted_label": label_name,
        "confidence": top_prob,
        "top3": topk,
    }

@app.post("/predict/batch")
async def predict_batch(files: List[UploadFile] = File(...)):
    if ModelState.model is None:
        raise HTTPException(status_code=500, detail="Model tidak dimuat")
    if not files or len(files) == 0:
        raise HTTPException(status_code=400, detail="Minimal kirim 1 gambar (disarankan 3–4 daun)")

    image_tensors: List[tf.Tensor] = []
    metas: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []

    for idx, file in enumerate(files):
        if file.content_type not in {"image/jpeg", "image/png", "image/jpg"}:
            errors.append(
                {"file_index": idx, "file_name": getattr(file, "filename", None), "error": "File harus berupa gambar JPEG/PNG"}
            )
            continue
        data = await file.read()
        try:
            img = _read_image_bytes_to_tensor(data, ModelState.image_size)
            image_tensors.append(img)
            metas.append({"file_index": idx, "file_name": getattr(file, "filename", None)})
        except Exception as e:
            errors.append(
                {"file_index": idx, "file_name": getattr(file, "filename", None), "error": f"Gagal membaca gambar: {e}"}
            )

    if not image_tensors:
        raise HTTPException(status_code=400, detail="Tidak ada gambar valid untuk diproses")

    batch = tf.stack(image_tensors, axis=0)
    preds = ModelState.model.predict(batch, verbose=0)

    results: List[Dict[str, Any]] = []
    for meta, probs in zip(metas, list(preds)):
        top_idx = int(np.argmax(probs))
        top_prob = float(np.max(probs))
        label_name = ModelState.labels.get(top_idx, str(top_idx))
        topk_idx = list(np.argsort(probs)[::-1][:3])
        topk = [
            {
                "index": int(i),
                "label": ModelState.labels.get(int(i), str(int(i))),
                "prob": float(probs[i]),
            }
            for i in topk_idx
        ]
        results.append(
            {
                "file_index": meta["file_index"],
                "file_name": meta["file_name"],
                "predicted_index": top_idx,
                "predicted_label": label_name,
                "confidence": top_prob,
                "top3": topk,
            }
        )

    for e in errors:
        results.append(e)

    results.sort(key=lambda x: x.get("file_index", 0))
    return {
        "count": len(files),
        "processed": len(image_tensors),
        "results": results,
    }


@app.post("/predict-leaves")
async def predict_leaves(files: List[UploadFile] = File(...)):
    results = []
    
    for file in files:
        if file.content_type not in {"image/jpeg", "image/png", "image/jpg"}:
            results.append({
                "filename": file.filename,
                "error": "File harus berupa gambar JPEG/PNG"
            })
            continue

        data = await file.read()
        
        # Mock prediction if model is missing
        if ModelState.model is None:
            # Mock logic for demonstration
            import random
            mock_leaves = ["Tomato", "Potato", "Corn", "Grape", "Apple"]
            mock_diseases = ["Healthy", "Blight", "Rust", "Spot", "Rot"]
            leaf = random.choice(mock_leaves)
            disease = random.choice(mock_diseases)
            label = f"{leaf}___{disease}"
            conf = 0.85 + (random.random() * 0.14)
            
            results.append({
                "filename": file.filename,
                "prediction": label,
                "plant_type": leaf,
                "disease": disease,
                "confidence": round(conf, 4),
                "note": "Mock result (Model not loaded)"
            })
            continue

        try:
            img = _read_image_bytes_to_tensor(data, ModelState.image_size)
            batch = tf.expand_dims(img, axis=0)
            preds = ModelState.model.predict(batch, verbose=0)
            probs = preds[0]
            top_idx = int(np.argmax(probs))
            top_prob = float(np.max(probs))
            
            label_name = ModelState.labels.get(top_idx, str(top_idx))
            
            # Attempt to parse plant type and disease from label
            # Assumes format "PlantName___DiseaseName" or similar
            if "___" in label_name:
                parts = label_name.split("___")
                plant_type = parts[0]
                disease = parts[1].replace("_", " ")
            else:
                plant_type = "Unknown"
                disease = label_name

            results.append({
                "filename": file.filename,
                "predicted_index": top_idx,
                "predicted_label": label_name,
                "plant_type": plant_type,
                "disease": disease,
                "confidence": top_prob,
            })
        except Exception as e:
            results.append({
                "filename": file.filename,
                "error": f"Gagal memproses gambar: {e}"
            })

    return {"results": results}


@app.get("/yolo/health")
def yolo_health():
    return {
        "yolo_loaded": ModelState.yolo is not None,
        "yolo_names_count": len(ModelState.yolo_names) if ModelState.yolo_names else 0,
    }


@app.post("/detect-cat")
async def detect_cat(file: UploadFile = File(...), conf: float = 0.25):
    if ModelState.yolo is None:
        raise HTTPException(status_code=500, detail="YOLOv10 tidak tersedia. Pastikan paket YOLOv10 & torch terpasang.")
    if file.content_type not in {"image/jpeg", "image/png", "image/jpg"}:
        raise HTTPException(status_code=400, detail="File harus berupa gambar JPEG/PNG")

    data = await file.read()
    try:
        img = _read_image_bytes_to_pil(data)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Gagal membaca gambar: {e}")

    try:
        results = ModelState.yolo.predict(img, conf=conf, verbose=False)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inferensi YOLO gagal: {e}")

    r = results[0]
    detections = []
    is_cat = False
    cat_confidence = 0.0

    # Each r.boxes contains tensors for cls, conf, and xyxy
    for b in r.boxes:
        try:
            cls_idx = int(b.cls[0].item())
        except Exception:
            cls_idx = int(b.cls.tolist()[0]) if hasattr(b.cls, "tolist") else 0
        name = ModelState.yolo_names.get(cls_idx, str(cls_idx))
        try:
            conf_score = float(b.conf[0].item())
        except Exception:
            conf_score = float(b.conf.tolist()[0]) if hasattr(b.conf, "tolist") else 0.0
        try:
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
        except Exception:
            x1, y1, x2, y2 = 0.0, 0.0, 0.0, 0.0

        if name.lower() == "cat":
            is_cat = True
            cat_confidence = max(cat_confidence, conf_score)

        detections.append({
            "cls_index": cls_idx,
            "cls_name": name,
            "conf": conf_score,
            "bbox": [x1, y1, x2, y2],
        })

    return {
        "is_cat": is_cat,
        "cat_confidence": cat_confidence,
        "num_detections": len(detections),
        "detections": detections,
    }
