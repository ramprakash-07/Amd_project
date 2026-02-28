from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
CAPTURES_DIR = ROOT_DIR / "captures"

FACE_RAW_DIR = DATA_DIR / "faces" / "raw"
FACE_TRAIN_DIR = DATA_DIR / "faces" / "train"
PLATE_DATA_DIR = DATA_DIR / "plates"

FACE_MODEL_PATH = MODELS_DIR / "face_classifier.keras"
FACE_CLASSES_PATH = MODELS_DIR / "face_classes.txt"
PLATE_MODEL_PATH = MODELS_DIR / "plate_yolo_best.pt"

for path in [
    DATA_DIR,
    MODELS_DIR,
    CAPTURES_DIR,
    FACE_RAW_DIR,
    FACE_TRAIN_DIR,
    PLATE_DATA_DIR,
    CAPTURES_DIR / "faces",
    CAPTURES_DIR / "plates",
]:
    path.mkdir(parents=True, exist_ok=True)
