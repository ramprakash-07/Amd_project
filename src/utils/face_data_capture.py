import argparse
from pathlib import Path
import time

import cv2

from src.config import FACE_RAW_DIR


def _center_crop(frame, size: int = 160):
    height, width = frame.shape[:2]
    side = min(height, width)
    x1 = (width - side) // 2
    y1 = (height - side) // 2
    crop = frame[y1 : y1 + side, x1 : x1 + side]
    return cv2.resize(crop, (size, size))


def _save_face_image(person_dir: Path, image, index: int) -> None:
    image_path = person_dir / f"{index:05d}.jpg"
    cv2.imwrite(str(image_path), image)


def capture_face_samples(
    person_name: str,
    camera_index: int = 0,
    max_images: int = 200,
    save_interval: float = 0.2,
    manual_only: bool = False,
) -> None:
    person_dir = FACE_RAW_DIR / person_name
    person_dir.mkdir(parents=True, exist_ok=True)

    face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        raise RuntimeError("Could not open camera. Check camera index or permissions.")

    saved = 0
    last_auto_save_ts = 0.0
    print("Press 'c' to manually capture. Press 'q' to quit.")

    while saved < max_images:
        success, frame = cap.read()
        if not success:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60))

        largest_face = None
        if len(faces) > 0:
            largest_face = max(faces, key=lambda item: item[2] * item[3])

        if largest_face is not None:
            x, y, w, h = largest_face
            cv2.rectangle(frame, (x, y), (x + w, y + h), (50, 200, 50), 2)

        now = time.time()
        auto_saved = False
        if (not manual_only) and largest_face is not None and (now - last_auto_save_ts >= save_interval):
            x, y, w, h = largest_face
            face = frame[y : y + h, x : x + w]
            if face.size > 0:
                face = cv2.resize(face, (160, 160))
                _save_face_image(person_dir, face, saved)
                saved += 1
                auto_saved = True
                last_auto_save_ts = now

        status = f"Saved: {saved}/{max_images}"
        mode = "Mode: manual" if manual_only else f"Mode: auto+manual ({save_interval:.2f}s)"
        cv2.putText(frame, status, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 220, 20), 2)
        cv2.putText(frame, mode, (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 40), 2)
        if auto_saved:
            cv2.putText(frame, "Auto-captured", (10, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 240, 80), 2)
        cv2.putText(frame, "Keys: c=capture, q=quit", (10, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        cv2.imshow("Face Data Capture", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("c") and saved < max_images:
            if largest_face is not None:
                x, y, w, h = largest_face
                capture_img = frame[y : y + h, x : x + w]
                if capture_img.size == 0:
                    capture_img = _center_crop(frame, size=160)
                else:
                    capture_img = cv2.resize(capture_img, (160, 160))
            else:
                capture_img = _center_crop(frame, size=160)

            _save_face_image(person_dir, capture_img, saved)
            saved += 1
            print(f"Manual capture saved {saved}/{max_images}")

        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Captured {saved} images for {person_name} in {person_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture face images from webcam for one person.")
    parser.add_argument("--name", required=True, help="Person label/class name, e.g., ram")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    parser.add_argument("--max-images", type=int, default=200, help="Number of images to capture")
    parser.add_argument("--save-interval", type=float, default=0.2, help="Auto-capture interval in seconds")
    parser.add_argument("--manual-only", action="store_true", help="Disable auto capture; save only when pressing 'c'")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    capture_face_samples(
        person_name=args.name,
        camera_index=args.camera,
        max_images=args.max_images,
        save_interval=args.save_interval,
        manual_only=args.manual_only,
    )
