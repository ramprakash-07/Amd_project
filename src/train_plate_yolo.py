import argparse
import shutil

from ultralytics import YOLO

from src.config import PLATE_DATA_DIR, PLATE_MODEL_PATH


def train(
    data_yaml: str,
    epochs: int = 80,
    imgsz: int = 640,
    batch: int = 16,
    device: str = "cpu",
    model_name: str = "yolov8n.pt",
) -> None:
    data_path = PLATE_DATA_DIR / data_yaml
    if not data_path.exists():
        raise RuntimeError(f"YOLO data config not found: {data_path}")

    model = YOLO(model_name)
    results = model.train(
        data=str(data_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project="runs",
        name="plate_train",
    )

    best_model = results.save_dir / "weights" / "best.pt"
    if best_model.exists():
        shutil.copy2(best_model, PLATE_MODEL_PATH)
        print(f"Best plate model copied to {PLATE_MODEL_PATH}")
    else:
        print("Training finished but best.pt not found.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO model for number plate detection.")
    parser.add_argument("--data", default="data.yaml", help="Path inside data/plates, e.g., data.yaml")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="cpu", help="cpu, 0, 0,1 ...")
    parser.add_argument("--base-model", default="yolov8n.pt")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        data_yaml=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        model_name=args.base_model,
    )
