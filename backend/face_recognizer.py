"""
face_recognizer.py  —  DeepFace Worker Identification  (CPU-optimised)
----------------------------------------------------------------------
CPU optimisations:
  • Model    : Facenet  (128-dim embeddings, ~90 MB)
               ArcFace is more accurate but needs ~500 MB RAM on CPU —
               swap model_name to "ArcFace" if you have enough RAM.
  • Detector : opencv   (fastest; retinaface is 10× slower on CPU)
  • Embedding cache: embeddings computed once per worker, reused every frame
  • Distance threshold tuned for Facenet cosine: 0.40
"""

import os
import cv2
import json
import pickle
import numpy as np
from typing import Optional, Dict, List

try:
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
except ImportError:
    DEEPFACE_AVAILABLE = False
    print("[WARN] DeepFace not installed — face recognition in SIMULATION mode")

from database import get_connection, log_system

# ── Paths ─────────────────────────────────────────────────────────────────────
FACES_DIR   = os.path.join(os.path.dirname(__file__), '..', 'data', 'faces')
CACHE_FILE  = os.path.join(os.path.dirname(__file__), '..', 'data', 'embeddings_cache.pkl')

# ── CPU-safe model + detector choices ────────────────────────────────────────
#   Model options (lightest → heaviest):
#     "Facenet"   ~90 MB  ← recommended for CPU
#     "VGG-Face"  ~550 MB
#     "ArcFace"   ~500 MB  (most accurate but slow on CPU)
FACE_MODEL          = "Facenet"
DETECTOR_BACKEND    = "opencv"   # opencv > ssd > mtcnn > retinaface (speed order)
DISTANCE_METRIC     = "cosine"
DISTANCE_THRESHOLD  = 0.55       # Facenet cosine: 0.40 too strict for CPU quality; 0.55 more practical


class FaceRecognizer:
    """
    Worker face recognition with DeepFace + embedding cache.
    Embeddings are computed once per registered worker and reused,
    so per-frame cost is just a cosine distance lookup.
    """

    def __init__(self):
        os.makedirs(FACES_DIR, exist_ok=True)
        self._worker_db: Dict[str, dict] = {}   # worker_id → DB row
        self._embed_cache: Dict[str, np.ndarray] = {}  # worker_id → embedding
        self._load_worker_db()
        self._load_embedding_cache()
        print(f"[FACE] FaceRecognizer ready | workers={len(self._worker_db)} "
              f"| cached={len(self._embed_cache)} | model={FACE_MODEL} | detector={DETECTOR_BACKEND}")

    # ── DB / cache loading ────────────────────────────────────────────────────
    def _load_worker_db(self):
        try:
            conn = get_connection()
            rows = conn.execute("""
                SELECT worker_id, name, department, zone, supervisor_id, face_image_path
                FROM workers WHERE face_encoded=1 AND is_active=1
            """).fetchall()
            conn.close()
            self._worker_db = {
                r['worker_id']: dict(r) for r in rows
                if r['face_image_path'] and os.path.exists(r['face_image_path'])
            }
        except Exception as e:
            print(f"[FACE] DB load error: {e}")

    def _load_embedding_cache(self):
        """Load pre-computed embeddings from disk (avoids recomputing on restart)."""
        if not DEEPFACE_AVAILABLE:
            return
        if os.path.exists(CACHE_FILE):
            try:
                with open(CACHE_FILE, 'rb') as f:
                    self._embed_cache = pickle.load(f)
                print(f"[FACE] Loaded {len(self._embed_cache)} cached embeddings from disk")
            except Exception as e:
                print(f"[FACE] Cache load error: {e} — will recompute")
                self._embed_cache = {}

        # Compute any missing embeddings for registered workers
        self._build_missing_embeddings()

    def _build_missing_embeddings(self):
        """Compute and cache embeddings for workers not yet in cache."""
        if not DEEPFACE_AVAILABLE:
            return
        updated = False
        for wid, info in self._worker_db.items():
            if wid in self._embed_cache:
                continue
            img_path = info.get('face_image_path', '')
            if not img_path or not os.path.exists(img_path):
                continue
            try:
                rep = DeepFace.represent(
                    img_path=img_path,
                    model_name=FACE_MODEL,
                    detector_backend=DETECTOR_BACKEND,
                    enforce_detection=False,
                )
                self._embed_cache[wid] = np.array(rep[0]['embedding'])
                print(f"[FACE] Computed embedding for {wid} ({info['name']})")
                updated = True
            except Exception as e:
                print(f"[FACE] Embedding failed for {wid}: {e}")

        if updated:
            self._save_embedding_cache()

    def _save_embedding_cache(self):
        try:
            os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
            with open(CACHE_FILE, 'wb') as f:
                pickle.dump(self._embed_cache, f)
        except Exception as e:
            print(f"[FACE] Cache save error: {e}")

    # ── Worker registration ───────────────────────────────────────────────────
    def register_worker(self, worker_id: str, face_image: np.ndarray) -> bool:
        """
        Register a worker's face from a BGR numpy array.
        Saves image, computes embedding, updates DB.
        """
        try:
            worker_dir = os.path.join(FACES_DIR, worker_id)
            os.makedirs(worker_dir, exist_ok=True)
            img_path = os.path.join(worker_dir, f"{worker_id}_face.jpg")
            cv2.imwrite(img_path, face_image)

            conn = get_connection()
            conn.execute("""
                UPDATE workers SET face_encoded=1, face_image_path=?
                WHERE worker_id=?
            """, (img_path, worker_id))
            conn.commit()
            conn.close()

            # Build embedding — first try WITH detection (validates face exists)
            if DEEPFACE_AVAILABLE:
                embedding = None
                # Try strict detection first
                try:
                    rep = DeepFace.represent(
                        img_path=img_path,
                        model_name=FACE_MODEL,
                        detector_backend=DETECTOR_BACKEND,
                        enforce_detection=True,   # strict: must detect a face
                    )
                    embedding = np.array(rep[0]['embedding'])
                    print(f"[FACE] Face detected and embedded for {worker_id}")
                except Exception as e:
                    # No face detected with strict mode — try relaxed (full image)
                    print(f"[FACE] Strict detection failed ({e}), trying relaxed mode...")
                    try:
                        rep = DeepFace.represent(
                            img_path=img_path,
                            model_name=FACE_MODEL,
                            detector_backend="skip",   # skip detection, embed whole image
                            enforce_detection=False,
                        )
                        embedding = np.array(rep[0]['embedding'])
                        print(f"[FACE] Embedded (relaxed) for {worker_id}")
                    except Exception as e2:
                        print(f"[FACE] Embedding failed: {e2}")
                        embedding = None

                if embedding is not None:
                    self._embed_cache[worker_id] = embedding
                    self._save_embedding_cache()
                else:
                    print(f"[FACE] Warning: could not embed face for {worker_id} — recognition may not work")

            self._load_worker_db()
            log_system("INFO", "FaceRecognizer", f"Registered face for {worker_id}")
            return True

        except Exception as e:
            log_system("ERROR", "FaceRecognizer", f"Registration failed for {worker_id}: {e}")
            return False

    # ── Per-frame identification ──────────────────────────────────────────────
    def identify_worker(self, face_roi: np.ndarray, zone_id: str) -> Optional[Dict]:
        """
        Identify one face ROI against the embedding cache.
        Returns worker info dict or None.
        """
        if not DEEPFACE_AVAILABLE:
            return self._simulate_identification(zone_id)
        if not self._embed_cache:
            return None

        try:
            rep = DeepFace.represent(
                img_path=face_roi,
                model_name=FACE_MODEL,
                detector_backend=DETECTOR_BACKEND,
                enforce_detection=False,
            )
            query_vec = np.array(rep[0]['embedding'])
        except Exception:
            return None  # No face detected in ROI

        # Cosine distance against all cached embeddings
        best_id, best_dist = None, float('inf')
        for wid, cached_vec in self._embed_cache.items():
            dist = self._cosine_distance(query_vec, cached_vec)
            if dist < best_dist:
                best_dist, best_id = dist, wid

        print(f"[FACE] Best match: {best_id} dist={best_dist:.3f} (threshold={DISTANCE_THRESHOLD})")

        if best_id and best_dist <= DISTANCE_THRESHOLD:
            info = dict(self._worker_db.get(best_id, {'worker_id': best_id}))
            info['match_confidence'] = round(1 - best_dist, 3)
            return info

        return None

    def identify_in_frame(
        self,
        frame: np.ndarray,
        person_bboxes: List[tuple],
        zone_id: str,
    ) -> List[Optional[Dict]]:
        """Identify all persons detected in a frame."""
        h_frame, w_frame = frame.shape[:2]
        identities = []
        for (x1, y1, x2, y2) in person_bboxes:
            # Check if this is a full-image fallback bbox
            is_full_image = (x1 == 0 and y1 == 0 and
                             abs(x2 - w_frame) < 5 and abs(y2 - h_frame) < 5)

            if is_full_image:
                # Use full frame for face search — let DeepFace find the face
                face_roi = frame
            else:
                # Use top 50% of the person bbox as the face region
                face_y2  = y1 + int((y2 - y1) * 0.50)
                face_roi = frame[max(0, y1):face_y2, max(0, x1):x2]

            if face_roi.size == 0:
                identities.append(None)
                continue
            identities.append(self.identify_worker(face_roi, zone_id))
        return identities

    # ── Utility ───────────────────────────────────────────────────────────────
    @staticmethod
    def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
        denom = (np.linalg.norm(a) * np.linalg.norm(b))
        if denom == 0:
            return 1.0
        return float(1 - np.dot(a, b) / denom)

    def reload_database(self):
        """Reload workers + rebuild any missing embeddings. Call after new registrations."""
        self._load_worker_db()
        self._build_missing_embeddings()
        return len(self._worker_db)

    def clear_cache(self):
        """Delete the on-disk embedding cache. Embeddings will be recomputed on next start."""
        self._embed_cache = {}
        if os.path.exists(CACHE_FILE):
            os.remove(CACHE_FILE)
        print("[FACE] Embedding cache cleared.")

    # ── Simulation fallback ───────────────────────────────────────────────────
    def _simulate_identification(self, zone_id: str) -> Optional[Dict]:
        import random
        try:
            conn = get_connection()
            workers = conn.execute(
                "SELECT * FROM workers WHERE zone=? AND is_active=1", (zone_id,)
            ).fetchall()
            conn.close()
            if workers and random.random() > 0.2:
                w = dict(random.choice(workers))
                w['match_confidence'] = round(random.uniform(0.82, 0.97), 3)
                return w
        except Exception:
            pass
        return None
