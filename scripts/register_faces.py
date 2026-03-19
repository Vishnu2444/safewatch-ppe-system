"""
scripts/register_faces.py
─────────────────────────────────────────────────────────────────────────────
Run this ONCE per worker to register their face into the system.

Usage
─────
# Webcam capture (interactive):
    python scripts/register_faces.py --worker_id W001

# From an existing photo file:
    python scripts/register_faces.py --worker_id W001 --image path/to/photo.jpg

# Register ALL workers that have a photo in  data/photos/<worker_id>.jpg
    python scripts/register_faces.py --all

Tips for best accuracy on CPU
──────────────────────────────
  • Capture the face at the same distance + lighting as the camera
  • Worker should face straight ahead — avoid extreme angles
  • Capture 3–5 photos and pick the sharpest one
  • If worker wears a helmet on site, register WITH the helmet on too
"""

import sys
import os
import cv2
import argparse

# Make sure backend modules are importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

from database        import init_db, get_connection
from face_recognizer import FaceRecognizer


def register_from_webcam(recognizer: FaceRecognizer, worker_id: str, worker_name: str):
    """Interactive webcam capture for face registration."""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        return False

    print(f"\n  Registering: {worker_name} ({worker_id})")
    print("  ─────────────────────────────────────────")
    print("  SPACE  →  capture and register")
    print("  R      →  retake / discard last")
    print("  Q      →  quit without saving\n")

    captured = None
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        display = frame.copy()

        # Face guide overlay
        h, w = display.shape[:2]
        cx, cy = w // 2, h // 2
        cv2.ellipse(display, (cx, cy), (90, 115), 0, 0, 360, (0, 255, 150), 2)
        cv2.putText(display, f"Worker: {worker_name} | {worker_id}",
                    (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(display, "SPACE=capture  R=retake  Q=quit",
                    (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        if captured is not None:
            cv2.putText(display, "CAPTURED - press SPACE again to save or R to retake",
                        (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 100), 1)

        cv2.imshow("Face Registration", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print("  [SKIP] Registration cancelled.")
            break
        elif key == ord('r'):
            captured = None
            print("  [RETAKE] Frame discarded — try again")
        elif key == 32:  # SPACE
            if captured is None:
                captured = frame.copy()
                print("  [CAPTURED] Press SPACE again to confirm, R to retake")
            else:
                # Confirm and save
                success = recognizer.register_worker(worker_id, captured)
                if success:
                    print(f"  ✓ Face registered for {worker_name} ({worker_id})")
                else:
                    print(f"  ✗ Registration failed — try a clearer photo")
                break

    cap.release()
    cv2.destroyAllWindows()
    return captured is not None


def register_from_image(recognizer: FaceRecognizer, worker_id: str,
                         worker_name: str, image_path: str):
    """Register face from a photo file."""
    if not os.path.exists(image_path):
        print(f"[ERROR] Image not found: {image_path}")
        return False

    img = cv2.imread(image_path)
    if img is None:
        print(f"[ERROR] Cannot read image: {image_path}")
        return False

    success = recognizer.register_worker(worker_id, img)
    if success:
        print(f"  ✓ Face registered for {worker_name} ({worker_id}) from {image_path}")
    else:
        print(f"  ✗ Registration failed — face not clearly detectable in image")
    return success


def register_all(recognizer: FaceRecognizer):
    """
    Batch-register all workers that have a photo at
    data/photos/<worker_id>.jpg  (or .png)
    """
    photos_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'photos')
    if not os.path.exists(photos_dir):
        print(f"[ERROR] Photos folder not found: {photos_dir}")
        print("  Create it and place photos named  <worker_id>.jpg  inside.")
        return

    conn    = get_connection()
    workers = {r['worker_id']: r['name']
               for r in conn.execute("SELECT worker_id, name FROM workers WHERE is_active=1").fetchall()}
    conn.close()

    for worker_id, name in workers.items():
        for ext in ['.jpg', '.jpeg', '.png']:
            path = os.path.join(photos_dir, f"{worker_id}{ext}")
            if os.path.exists(path):
                register_from_image(recognizer, worker_id, name, path)
                break
        else:
            print(f"  [SKIP] No photo found for {worker_id} ({name})")


def main():
    parser = argparse.ArgumentParser(description="PPE System — Worker Face Registration")
    parser.add_argument('--worker_id', help="Worker ID to register, e.g. W001")
    parser.add_argument('--image',     help="Path to photo file (optional; uses webcam if omitted)")
    parser.add_argument('--all',       action='store_true',
                        help="Batch-register all workers from data/photos/")
    args = parser.parse_args()

    print("\n  PPE Compliance System — Face Registration")
    print("  ==========================================\n")

    init_db()
    recognizer = FaceRecognizer()

    if args.all:
        register_all(recognizer)
        return

    if not args.worker_id:
        parser.print_help()
        print("\n[ERROR] Provide --worker_id or --all\n")
        return

    # Look up worker name
    conn = get_connection()
    row  = conn.execute(
        "SELECT name FROM workers WHERE worker_id=?", (args.worker_id,)
    ).fetchone()
    conn.close()

    if not row:
        print(f"[ERROR] Worker '{args.worker_id}' not found in database.")
        print("  Add the worker first via the dashboard or  POST /api/workers")
        return

    worker_name = row['name']

    if args.image:
        register_from_image(recognizer, args.worker_id, worker_name, args.image)
    else:
        register_from_webcam(recognizer, args.worker_id, worker_name)


if __name__ == "__main__":
    main()
