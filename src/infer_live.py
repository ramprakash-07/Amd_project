import argparse
import csv
from datetime import datetime
from pathlib import Path
from typing import List, Tuple
import time
import re

import cv2
import easyocr
import numpy as np
import tensorflow as tf
from ultralytics import YOLO

from src.config import CAPTURES_DIR, FACE_CLASSES_PATH, FACE_MODEL_PATH, PLATE_MODEL_PATH


def load_face_model() -> Tuple[tf.keras.Model, List[str]]:
    if not FACE_MODEL_PATH.exists() or not FACE_CLASSES_PATH.exists():
        raise FileNotFoundError("Face model or class file missing. Train TensorFlow face model first.")

    model = tf.keras.models.load_model(FACE_MODEL_PATH)
    class_names = [line.strip() for line in FACE_CLASSES_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    return model, class_names


def normalize_plate_text(raw_text: str) -> str:
    return "".join(ch for ch in raw_text.upper() if ch.isalnum() or ch == "-")


def is_plate_candidate(text: str) -> bool:
    if not text:
        return False
    if len(text) < 5 or len(text) > 12:
        return False
    if not re.fullmatch(r"[A-Z0-9-]+", text):
        return False

    letters = sum(1 for ch in text if ch.isalpha())
    digits = sum(1 for ch in text if ch.isdigit())
    return letters >= 2 and digits >= 2


def append_plate_log(text: str, source: str, confidence: float) -> None:
    log_path = CAPTURES_DIR / "plates" / "plate_log.csv"
    row = [datetime.now().isoformat(), text, source, f"{confidence:.4f}"]
    file_exists = log_path.exists()
    with log_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp", "plate_text", "source", "confidence"])
        writer.writerow(row)


def detect_and_predict_face(frame: np.ndarray, detector, model, class_names, threshold: float) -> List[Tuple[int, int, int, int, str, float, np.ndarray]]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60))

    outputs = []
    for (x, y, w, h) in faces:
        face = frame[y : y + h, x : x + w]
        if face.size == 0:
            continue

        resized = cv2.resize(face, (160, 160)).astype(np.float32)
        preds = model.predict(np.expand_dims(resized, axis=0), verbose=0)[0]
        idx = int(np.argmax(preds))
        conf = float(preds[idx])
        label = class_names[idx] if conf >= threshold else "unknown"
        outputs.append((x, y, w, h, label, conf, face))

    return outputs


def detect_faces_only(frame: np.ndarray, detector) -> List[Tuple[int, int, int, int, str, float, np.ndarray]]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60))

    outputs = []
    for (x, y, w, h) in faces:
        face = frame[y : y + h, x : x + w]
        if face.size == 0:
            continue
        outputs.append((x, y, w, h, "unknown", 0.0, face))

    return outputs


def detect_plate_and_ocr(frame: np.ndarray, yolo_model: YOLO, ocr_reader: easyocr.Reader, plate_conf: float) -> List[Tuple[int, int, int, int, str, float, np.ndarray]]:
    results = yolo_model.predict(source=frame, conf=plate_conf, verbose=False)
    detections = []

    for result in results:
        if result.boxes is None:
            continue
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0])
            crop = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
            if crop.size == 0:
                continue

            ocr_results = ocr_reader.readtext(crop)
            text = ""
            if ocr_results:
                text = max(ocr_results, key=lambda item: item[2])[1]
                text = normalize_plate_text(text)

            detections.append((x1, y1, x2, y2, text, conf, crop))

    return detections


def detect_plate_with_ocr_fallback(frame: np.ndarray, ocr_reader: easyocr.Reader) -> List[Tuple[int, int, int, int, str, float, np.ndarray]]:
    detections = []
    ocr_results = ocr_reader.readtext(frame)
    for bbox, text, conf in ocr_results:
        cleaned = normalize_plate_text(text)
        if not is_plate_candidate(cleaned):
            continue

        points = np.array(bbox, dtype=np.int32)
        x_coords = points[:, 0]
        y_coords = points[:, 1]
        x1 = max(0, int(np.min(x_coords)))
        y1 = max(0, int(np.min(y_coords)))
        x2 = min(frame.shape[1], int(np.max(x_coords)))
        y2 = min(frame.shape[0], int(np.max(y_coords)))
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        detections.append((x1, y1, x2, y2, cleaned, float(conf), crop))

    return detections


def save_capture(image: np.ndarray, folder: Path, prefix: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = folder / f"{prefix}_{timestamp}.jpg"
    cv2.imwrite(str(path), image)
    return path


def run(camera_index: int, face_threshold: float, plate_conf: float) -> None:
    try:
        face_model, face_classes = load_face_model()
        face_mode = "recognition"
    except FileNotFoundError:
        face_model, face_classes = None, []
        face_mode = "detection-only"
        print("Face model not found. Using detection-only mode for faces.")

    if PLATE_MODEL_PATH.exists():
        plate_model = YOLO(str(PLATE_MODEL_PATH))
        plate_source = "yolo+ocr"
    else:
        plate_model = None
        plate_source = "ocr-fallback"
        print("Plate YOLO model not found. Using OCR fallback for automatic plate storage.")

    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    ocr_reader = easyocr.Reader(["en"], gpu=False)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError("Could not open camera.")

    print("Running live detection. Press 'q' to stop.")
    last_saved = {}
    save_interval_seconds = 2.0
    last_ocr_fallback_ts = 0.0
    ocr_fallback_interval_seconds = 0.8

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        if face_mode == "recognition":
            face_detections = detect_and_predict_face(frame, detector, face_model, face_classes, face_threshold)
        else:
            face_detections = detect_faces_only(frame, detector)

        for x, y, w, h, label, conf, face_crop in face_detections:
            color = (0, 255, 0) if label != "unknown" else (0, 120, 255)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, f"{label}:{conf:.2f}", (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            key = f"face_{label}"
            now = time.time()
            if now - last_saved.get(key, 0.0) >= save_interval_seconds:
                save_capture(face_crop, CAPTURES_DIR / "faces", key)
                last_saved[key] = now

        if plate_model is not None:
            plate_detections = detect_plate_and_ocr(frame, plate_model, ocr_reader, plate_conf)
        else:
            now = time.time()
            if now - last_ocr_fallback_ts >= ocr_fallback_interval_seconds:
                plate_detections = detect_plate_with_ocr_fallback(frame, ocr_reader)
                last_ocr_fallback_ts = now
            else:
                plate_detections = []

        for x1, y1, x2, y2, plate_text, conf, plate_crop in plate_detections:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 180, 40), 2)
            txt = plate_text if plate_text else "plate"
            cv2.putText(frame, f"{txt}:{conf:.2f}", (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 180, 40), 2)
            key = f"plate_{txt or 'unknown'}"
            now = time.time()
            if now - last_saved.get(key, 0.0) >= save_interval_seconds:
                save_capture(plate_crop, CAPTURES_DIR / "plates", key)
                last_saved[key] = now
                append_plate_log(txt, plate_source, conf)

            face_mode_label = "Face mode: recognition" if face_mode == "recognition" else "Face mode: detection-only"
            cv2.putText(frame, face_mode_label, (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        mode_label = "Plate mode: YOLO+OCR" if plate_model is not None else "Plate mode: OCR fallback"
        cv2.putText(frame, mode_label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

        cv2.imshow("Face + Plate Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live face and number-plate detection/recognition.")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--face-threshold", type=float, default=0.65)
    parser.add_argument("--plate-conf", type=float, default=0.35)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(camera_index=args.camera, face_threshold=args.face_threshold, plate_conf=args.plate_conf)
