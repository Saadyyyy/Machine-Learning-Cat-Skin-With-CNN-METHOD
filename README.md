# Cat Skin Disease Classifier API

API untuk klasifikasi penyakit kulit kucing (CNN/Keras) dan deteksi kucing (YOLOv10) yang dibangun dengan FastAPI.

## Menjalankan Server
- Aktifkan virtual env lokal bila tersedia: `source nenv/bin/activate`
- Jalankan server pengembangan: `uvicorn api:app --reload`
- Default URL: `http://127.0.0.1:8000`
- Dokumentasi interaktif: `http://127.0.0.1:8000/docs`
- Skema OpenAPI: `http://127.0.0.1:8000/openapi.json`

## Konfigurasi (ENV)
- `MODEL_PATH`: path file model Keras utama, default `models/catskin.keras`
- `LABELS_PATH`: path file label JSON; jika tidak di-set, otomatis mencari `*_labels.json` terbaru di `models/`
- `YOLOV10_MODEL`: path file YOLOv10 lokal (mis. `yolov10n.pt`); jika tidak ada, akan fallback ke `jameslahm/yolov10n` (auto-download)

## Endpoint

- GET `/health`
  - Mengembalikan status server dan info model.
  - Respons contoh:
    ```json
    {
      "status": "ok",
      "model_loaded": true,
      "image_size": 224,
      "num_labels": 4,
      "yolo_loaded": true
    }
    ```

- GET `/labels`
  - Mengembalikan peta label indeks → nama.
  - Respons contoh:
    ```json
    {
      "labels": {
        "0": "Health",
        "1": "Flea_Allergy",
        "2": "Ringworm",
        "3": "Scabies"
      }
    }
    ```

- POST `/predict`
  - Klasifikasi gambar penyakit kulit kucing menggunakan model Keras.
  - Form-data: `file` (JPEG/PNG)
  - Respons contoh:
    ```json
    {
      "predicted_index": 2,
      "predicted_label": "Ringworm",
      "confidence": 0.93,
      "top3": [
        {"index": 2, "label": "Ringworm", "prob": 0.93},
        {"index": 1, "label": "Flea_Allergy", "prob": 0.05},
        {"index": 3, "label": "Scabies", "prob": 0.02}
      ]
    }
    ```

- GET `/yolo/health`
  - Status pemuatan YOLOv10.
  - Respons contoh:
    ```json
    {"yolo_loaded": true, "yolo_names_count": 80}
    ```

- POST `/detect-cat`
  - Deteksi objek kucing pada gambar menggunakan YOLOv10.
  - Form-data: `file` (JPEG/PNG)
  - Query param opsional: `conf` (default `0.25`) – ambang kepercayaan deteksi.
  - Respons contoh:
    ```json
    {
      "is_cat": true,
      "cat_confidence": 0.61,
      "num_detections": 3,
      "detections": [
        {"cls_index": 15, "cls_name": "cat", "conf": 0.61, "bbox": [x1, y1, x2, y2]},
        {"cls_index": 0,  "cls_name": "person", "conf": 0.40, "bbox": [x1, y1, x2, y2]},
        {"cls_index": 2,  "cls_name": "car",    "conf": 0.32, "bbox": [x1, y1, x2, y2]}
      ]
    }
    ```

## Contoh Penggunaan (curl)
- Health: `curl http://127.0.0.1:8000/health`
- Labels: `curl http://127.0.0.1:8000/labels`
- Predict:
  ```bash
  curl -X POST \
    -F "file=@/path/ke/gambar.jpg" \
    http://127.0.0.1:8000/predict
  ```
- Detect Cat:
  ```bash
  curl -X POST \
    -F "file=@/path/ke/gambar.jpg" \
    "http://127.0.0.1:8000/detect-cat?conf=0.25"
  ```

## Error & Kode Status
- 400: File bukan gambar JPEG/PNG atau gagal dibaca.
- 500: Model belum dimuat atau YOLOv10 tidak tersedia.

## Catatan
- Server otomatis memuat model Keras dari `MODEL_PATH` (atau kandidat terbaru di `models/*_best.keras` / `models/*_final.keras`).
- Jika `YOLOV10_MODEL` menunjuk `.pt` lokal dan gagal dimuat pada PyTorch ≥2.6, server akan fallback ke `from_pretrained('jameslahm/yolov10n')`.
- Dokumentasi interaktif tersedia di `/docs` (Swagger UI). Gunakan itu untuk mencoba endpoint tanpa curl.