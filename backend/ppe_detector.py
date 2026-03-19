"""
ppe_detector.py  —  YOLOv8 PPE Detection Engine  (CPU-optimised)
-----------------------------------------------------------------
Pre-trained model used:
  keremberke/yolov8n-hard-hat-detection  (via Hugging Face / ultralytics hub)
  – OR –
  The popular Roboflow "Construction Site Safety" export whose classes are:
      0:Hardhat  1:Mask  2:NO-Hardhat  3:NO-Mask  4:NO-Safety Vest
      5:Person   6:Safety Cone  7:Safety Vest  8:machinery  9:vehicle

CPU optimisations applied:
  • YOLOv8-NANO  (yolov8n) — smallest + fastest variant
  • Frames resized to 416×416 before inference
  • imgsz=416, half=False (FP32, required on CPU)
  • Every-N-frame skip in the live-stream loop
  • Single-threaded inference (no extra threads needed on CPU)
"""

import cv2
import numpy as np
import os
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("[WARN] ultralytics not installed - running in SIMULATION mode")

# ── Inference settings (CPU-safe) ─────────────────────────────────────────────
INFER_SIZE   = 416      # resize input to this before inference (smaller = faster)
CONF_DEFAULT = 0.45     # balanced threshold - not too low (false positives) not too high (misses)
DEVICE       = "cpu"    # force CPU — avoids CUDA-not-found warnings

# ── Model: Tanishjain9/yolov8n-ppe-detection-6classes (HuggingFace) ──────────
# Exactly 6 classes matching our system:
#   0: Gloves        -> maps to  "gloves"
#   1: Hard_hat      -> maps to  "helmet"
#   2: Mask          -> maps to  "mask"
#   3: Person        -> "person"
#   4: Safety_boots  -> maps to  "boots"
#   5: Vest          -> maps to  "vest"
#
# Trained on Roboflow dataset sdp-lfigk/ppe-detection-ozhfb (CC BY 4.0)
# mAP@50: ~0.70+  |  Model size: ~6 MB (YOLOv8 Nano)  |  License: MIT
# ──────────────────────────────────────────────────────────────────────────────

# Actual class names from YOUR model (ppe_yolov8.pt)
# No 'person' class - compliance uses PPE clustering instead
PPE_CLASSES = {
    0: "Gloves",
    1: "Vest",
    2: "goggles",
    3: "helmet",
    4: "mask",
    5: "safety_shoe",
}
HAS_PERSON_CLASS = False

# ── Actual classes from YOUR model (ppe_yolov8.pt): ───────────────────────────
# {0:'Gloves', 1:'Vest', 2:'goggles', 3:'helmet', 4:'mask', 5:'safety_shoe'}
# Maps every lowercased class name → internal PPE key used in zone requirements
CLASS_TO_PPE = {
    # Your model's exact output names (auto-lowercased in _parse_results)
    "gloves":        "gloves",
    "vest":          "vest",
    "goggles":       "goggles",
    "helmet":        "helmet",
    "mask":          "mask",
    "safety_shoe":   "boots",
    # Common aliases from other PPE datasets (fallback)
    "hard_hat":      "helmet",
    "hardhat":       "helmet",
    "safety_helmet": "helmet",
    "safety_vest":   "vest",
    "hi_vis":        "vest",
    "glove":         "gloves",
    "boots":         "boots",
    "safety_boots":  "boots",
    "safety_shoes":  "boots",
    "safety_boot":   "boots",
    "goggle":        "goggles",
    "face_shield":   "goggles",
    "respirator":    "mask",
}

# For models that output explicit "no_X" violation classes
VIOLATION_MAP = {
    "no_helmet":      "helmet",
    "no_hardhat":     "helmet",
    "no_hard_hat":    "helmet",
    "no_mask":        "mask",
    "no_vest":        "vest",
    "no_safety_vest": "vest",
    "no_gloves":      "gloves",
    "no_glove":       "gloves",
    "no_boots":       "boots",
    "no_goggles":     "goggles",
}

COLORS = {
    "compliant": (0, 220, 90),
    "violation": (0, 50, 240),
}

# ── Model priority ────────────────────────────────────────────────────────────
CUSTOM_PATH    = os.path.join(os.path.dirname(__file__), '..', 'models', 'ppe_yolov8.pt')

# PRIMARY: YOLOv8n trained on all 6 PPE classes (person, hardhat, mask, gloves, boots, vest)
HF_REPO_PRIMARY  = "Tanishjain9/yolov8n-ppe-detection-6classes"
HF_FILE_PRIMARY  = "best.pt"

# FALLBACK: broader PPE model if primary unavailable
HF_REPO_FALLBACK = "keremberke/yolov8n-hard-hat-detection"
HF_FILE_FALLBACK = "best.pt"

FALLBACK_MODEL = "yolov8n.pt"   # person-only if all else fails


def _resolve_model_path():
    """
    Return local .pt path. Download order:
      1. models/ppe_yolov8.pt         (your own custom model)
      2. Tanishjain9 HuggingFace      (6-class: person/hardhat/mask/gloves/boots/vest)
      3. keremberke HuggingFace       (hardhat/mask/vest fallback)
      4. yolov8n.pt                   (person only — PPE via simulation)
    """
    # 1. Custom model
    if os.path.exists(CUSTOM_PATH):
        print(f"[PPE] Using custom model: {CUSTOM_PATH}")
        return CUSTOM_PATH

    # 2 & 3. HuggingFace models
    try:
        from huggingface_hub import hf_hub_download
        for repo, filename, label in [
            (HF_REPO_PRIMARY,  HF_FILE_PRIMARY,  "6-class PPE model (all classes)"),
            (HF_REPO_FALLBACK, HF_FILE_FALLBACK, "hardhat/mask/vest fallback model"),
        ]:
            try:
                print(f"[PPE] Downloading {label}")
                print(f"[PPE]   from: https://huggingface.co/{repo}")
                local = hf_hub_download(repo_id=repo, filename=filename)
                print(f"[PPE] Cached at: {local}")
                return local
            except Exception as e:
                print(f"[PPE] {label} failed: {e}")
    except ImportError:
        print("[PPE] huggingface_hub not installed.")
        print("[PPE] Run:  pip install huggingface_hub")

    # 4. Base YOLOv8n fallback
    print("[PPE] Using base yolov8n.pt (person detection only — PPE via simulation)")
    print("[PPE] For real PPE detection, run:  pip install huggingface_hub")
    return FALLBACK_MODEL




@dataclass
class Detection:
    bbox: Tuple[int, int, int, int]   # x1, y1, x2, y2
    class_name: str
    confidence: float
    class_id: int


@dataclass
class PersonDetection:
    bbox: Tuple[int, int, int, int]
    detected_ppe: List[str] = field(default_factory=list)
    missing_ppe: List[str] = field(default_factory=list)
    is_compliant: bool = False
    confidence: float = 0.0
    worker_id: Optional[str] = None
    worker_name: Optional[str] = None


class PPEDetector:
    """
    YOLOv8-based PPE Detection Engine — tuned for CPU-only inference.
    """

    def __init__(self, confidence: float = CONF_DEFAULT):
        self.conf  = confidence
        self.model = None
        self._load_model()

    # ── Model loading ─────────────────────────────────────────────────────────
    def _load_model(self):
        if not YOLO_AVAILABLE:
            print("[PPE] ultralytics missing — simulation mode active.")
            return

        path = _resolve_model_path()

        try:
            self.model = YOLO(path)
            # CPU warm-up pass — avoids slow first real frame
            dummy = np.zeros((INFER_SIZE, INFER_SIZE, 3), dtype=np.uint8)
            self.model(dummy, imgsz=INFER_SIZE, conf=self.conf,
                       device=DEVICE, verbose=False)
            print(f"[PPE] Model ready  |  device={DEVICE}  |  imgsz={INFER_SIZE}")
            print(f"[PPE] Classes detected by model: {self.model.names}")
        except Exception as e:
            print(f"[PPE] Model load failed: {e}")
            print("[PPE] Falling back to simulation mode.")
            self.model = None

    def reload_class_map(self):
        """Print model class names — use this to update PPE_CLASSES if needed."""
        if self.model:
            print("[PPE] Model class map:")
            for cid, name in self.model.names.items():
                print(f"  {cid}: {name}")

    # ── Main detection entry point ────────────────────────────────────────────
    def detect_frame(
        self,
        frame: np.ndarray,
        required_ppe: List[str],
        zone_id: str = "Z001",
        high_res: bool = False,
    ) -> Tuple[np.ndarray, List[PersonDetection]]:
        """
        Run PPE detection on one BGR frame.
        high_res=True: run at native resolution (for uploaded images, better accuracy)
        high_res=False: resize to INFER_SIZE first (for live stream, faster)
        """
        if self.model is None:
            return self._simulate_detection(frame, required_ppe)

        h_orig, w_orig = frame.shape[:2]

        if high_res:
            # Use native resolution — better accuracy for uploaded images
            # Cap at 640 to avoid OOM on CPU
            max_dim = max(h_orig, w_orig)
            if max_dim > 640:
                scale  = 640 / max_dim
                infer_frame = cv2.resize(frame, (int(w_orig*scale), int(h_orig*scale)))
                infer_size  = max(int(w_orig*scale), int(h_orig*scale))
            else:
                infer_frame = frame
                infer_size  = max(h_orig, w_orig)
            sx, sy = w_orig / infer_frame.shape[1], h_orig / infer_frame.shape[0]
        else:
            infer_frame = cv2.resize(frame, (INFER_SIZE, INFER_SIZE))
            infer_size  = INFER_SIZE
            sx = w_orig / INFER_SIZE
            sy = h_orig / INFER_SIZE

        results = self.model(
            infer_frame,
            imgsz=infer_size,
            conf=self.conf,
            device=DEVICE,
            half=False,
            verbose=False,
        )[0]

        raw = self._parse_results(results, sx, sy)

        if HAS_PERSON_CLASS:
            persons   = [d for d in raw if d.class_name == "person"]
            ppe_items = [d for d in raw if d.class_name != "person"]
            person_dets = [self._assess_compliance(p, ppe_items, required_ppe) for p in persons]
        else:
            ppe_items   = raw
            person_dets = self._cluster_ppe_into_workers(ppe_items, required_ppe, w_orig, h_orig)

            # Fallback: if NO clusters formed (no PPE detected at all),
            # treat whole image as one worker with ALL PPE missing
            if not person_dets and not HAS_PERSON_CLASS:
                person_dets = [PersonDetection(
                    bbox=(0, 0, w_orig, h_orig),
                    detected_ppe=[],
                    missing_ppe=list(required_ppe),
                    is_compliant=False,
                    confidence=0.0,
                )]

        annotated = self._draw_annotations(frame.copy(), person_dets, required_ppe)
        return annotated, person_dets

    # ── Parsing ───────────────────────────────────────────────────────────────
    def _parse_results(self, results, sx: float, sy: float) -> List[Detection]:
        detections = []
        if results.boxes is None:
            return detections

        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Scale back to original resolution
            x1, x2 = int(x1 * sx), int(x2 * sx)
            y1, y2 = int(y1 * sy), int(y2 * sy)

            # Normalise raw model class name → lowercase underscore key
            # Works with Tanishjain9 model: "Hard_hat", "Gloves", "Safety_boots" etc.
            raw_name = self.model.names.get(cls_id, f"class_{cls_id}")                            .lower().replace(" ", "_").replace("-", "_")
            cls_name = raw_name   # CLASS_TO_PPE handles the mapping in _assess_compliance

            detections.append(Detection(
                bbox=(x1, y1, x2, y2),
                class_name=cls_name,
                confidence=conf,
                class_id=cls_id,
            ))
        return detections

    # ── Compliance check ──────────────────────────────────────────────────────
    def _assess_compliance(
        self,
        person: Detection,
        ppe_items: List[Detection],
        required_ppe: List[str],
    ) -> PersonDetection:
        detected_ppe       = []
        violated_ppe_types = []

        for item in ppe_items:
            if not self._boxes_overlap(person.bbox, item.bbox, threshold=0.25):
                continue
            if item.class_name in VIOLATION_MAP:
                violated_ppe_types.append(VIOLATION_MAP[item.class_name])
            else:
                internal = CLASS_TO_PPE.get(item.class_name, item.class_name)
                if internal in required_ppe:
                    detected_ppe.append(internal)

        missing_ppe = list(set(
            p for p in required_ppe
            if p not in detected_ppe or p in violated_ppe_types
        ))

        return PersonDetection(
            bbox=person.bbox,
            detected_ppe=detected_ppe,
            missing_ppe=missing_ppe,
            is_compliant=len(missing_ppe) == 0,
            confidence=person.confidence,
        )

    def _boxes_overlap(self, b1, b2, threshold: float = 0.25) -> bool:
        x1 = max(b1[0], b2[0]); y1 = max(b1[1], b2[1])
        x2 = min(b1[2], b2[2]); y2 = min(b1[3], b2[3])
        if x2 <= x1 or y2 <= y1:
            return False
        inter = (x2 - x1) * (y2 - y1)
        union = ((b1[2]-b1[0])*(b1[3]-b1[1]) +
                 (b2[2]-b2[0])*(b2[3]-b2[1]) - inter)
        return (inter / union) > threshold if union > 0 else False

    # ── Annotation ────────────────────────────────────────────────────────────

    def _cluster_ppe_into_workers(
        self,
        ppe_items: List[Detection],
        required_ppe: List[str],
        frame_w: int = 640,
        frame_h: int = 480,
    ) -> List[PersonDetection]:
        """Group nearby PPE detections into worker clusters. Each cluster = 1 worker."""
        if not ppe_items:
            return []

        items = sorted(ppe_items, key=lambda d: (d.bbox[0] + d.bbox[2]) / 2)
        clusters: List[List[Detection]] = []

        for item in items:
            placed = False
            for cluster in clusters:
                for member in cluster:
                    cx1 = (item.bbox[0]   + item.bbox[2])   / 2
                    cy1 = (item.bbox[1]   + item.bbox[3])   / 2
                    cx2 = (member.bbox[0] + member.bbox[2]) / 2
                    cy2 = (member.bbox[1] + member.bbox[3]) / 2
                    # Use image-relative threshold (30% of image width/height)
                    w_thresh = frame_w * 0.35 if frame_w else 250
                    h_thresh = frame_h * 0.55 if frame_h else 350
                    if abs(cx1 - cx2) < w_thresh and abs(cy1 - cy2) < h_thresh:
                        cluster.append(item)
                        placed = True
                        break
                if placed:
                    break
            if not placed:
                clusters.append([item])

        results = []
        for cluster in clusters:
            x1 = max(0, min(d.bbox[0] for d in cluster) - 20)
            y1 = max(0, min(d.bbox[1] for d in cluster) - 20)
            x2 = max(d.bbox[2] for d in cluster) + 20
            y2 = max(d.bbox[3] for d in cluster) + 20
            avg_conf     = sum(d.confidence for d in cluster) / len(cluster)
            detected_ppe = []
            violated_ppe = []

            seen_ppe = set()
            for item in cluster:
                if item.class_name in VIOLATION_MAP:
                    viol_type = VIOLATION_MAP[item.class_name]
                    if viol_type not in violated_ppe:
                        violated_ppe.append(viol_type)
                else:
                    internal = CLASS_TO_PPE.get(item.class_name, item.class_name)
                    if internal in required_ppe and internal not in seen_ppe:
                        detected_ppe.append(internal)
                        seen_ppe.add(internal)

            missing_ppe = list(set(
                p for p in required_ppe
                if p not in detected_ppe or p in violated_ppe
            ))
            results.append(PersonDetection(
                bbox=(x1, y1, x2, y2),
                detected_ppe=detected_ppe,
                missing_ppe=missing_ppe,
                is_compliant=len(missing_ppe) == 0,
                confidence=round(avg_conf, 2),
            ))
        return results

    def _draw_annotations(
        self,
        frame: np.ndarray,
        detections: List[PersonDetection],
        required_ppe: List[str],
    ) -> np.ndarray:
        h_frame, w_frame = frame.shape[:2]

        for idx, det in enumerate(detections):
            x1, y1, x2, y2 = det.bbox
            # Clamp to frame
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w_frame-1, x2), min(h_frame-1, y2)

            is_ok = det.is_compliant
            box_color = COLORS["compliant"] if is_ok else COLORS["violation"]

            # ── Thick bounding box ──────────────────────────────────────────
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

            # ── Corner accents ──────────────────────────────────────────────
            clen = min(18, (x2-x1)//4, (y2-y1)//4)
            ct   = 3
            for (cx, cy, dx, dy) in [
                (x1, y1,  1,  1), (x2, y1, -1,  1),
                (x1, y2,  1, -1), (x2, y2, -1, -1),
            ]:
                cv2.line(frame, (cx, cy), (cx + dx*clen, cy), box_color, ct)
                cv2.line(frame, (cx, cy), (cx, cy + dy*clen), box_color, ct)

            # ── Header label (name + status) ────────────────────────────────
            person_label = det.worker_name if det.worker_name else f"Person {idx+1}"
            if det.worker_id:
                person_label += f"  [{det.worker_id}]"
            status_label  = "COMPLIANT" if is_ok else "VIOLATION"
            conf_label    = f"{det.confidence:.0%}"
            header_text   = f"{person_label}   {status_label}  {conf_label}"

            font       = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.50
            thickness  = 1
            (tw, th), baseline = cv2.getTextSize(header_text, font, font_scale, thickness)

            # Background pill for header
            pad = 5
            hdr_x1 = x1
            hdr_y1 = max(0, y1 - th - pad*2 - 2)
            hdr_x2 = min(w_frame-1, x1 + tw + pad*2)
            hdr_y2 = y1

            cv2.rectangle(frame, (hdr_x1, hdr_y1), (hdr_x2, hdr_y2), box_color, -1)
            cv2.putText(frame, header_text,
                        (hdr_x1 + pad, hdr_y2 - pad),
                        font, font_scale, (0, 0, 0), thickness+1, cv2.LINE_AA)

            # ── PPE status tags (inside box, top area) ──────────────────────
            tag_font  = cv2.FONT_HERSHEY_SIMPLEX
            tag_scale = 0.40
            tag_thick = 1
            tag_h     = 18
            tag_pad   = 4
            tag_y     = y1 + 6

            # Detected PPE — green tags
            for ppe_name in det.detected_ppe:
                tag_text = f"+ {ppe_name.upper()}"
                (ttw, tth), _ = cv2.getTextSize(tag_text, tag_font, tag_scale, tag_thick)
                tag_x2 = min(w_frame-1, x1 + ttw + tag_pad*2)
                if tag_y + tag_h > y2: break
                cv2.rectangle(frame,
                    (x1, tag_y), (tag_x2, tag_y + tag_h),
                    (0, 100, 0), -1)
                cv2.rectangle(frame,
                    (x1, tag_y), (tag_x2, tag_y + tag_h),
                    COLORS["compliant"], 1)
                cv2.putText(frame, tag_text,
                    (x1 + tag_pad, tag_y + tth + 2),
                    tag_font, tag_scale, (180, 255, 180), tag_thick, cv2.LINE_AA)
                tag_y += tag_h + 3

            # Missing PPE — red tags
            for ppe_name in det.missing_ppe:
                tag_text = f"- {ppe_name.upper()}"
                (ttw, tth), _ = cv2.getTextSize(tag_text, tag_font, tag_scale, tag_thick)
                tag_x2 = min(w_frame-1, x1 + ttw + tag_pad*2)
                if tag_y + tag_h > y2: break
                cv2.rectangle(frame,
                    (x1, tag_y), (tag_x2, tag_y + tag_h),
                    (0, 0, 120), -1)
                cv2.rectangle(frame,
                    (x1, tag_y), (tag_x2, tag_y + tag_h),
                    COLORS["violation"], 1)
                cv2.putText(frame, tag_text,
                    (x1 + tag_pad, tag_y + tth + 2),
                    tag_font, tag_scale, (255, 150, 150), tag_thick, cv2.LINE_AA)
                tag_y += tag_h + 3

            # ── Bottom status bar ────────────────────────────────────────────
            if det.missing_ppe:
                missing_str = "MISSING: " + ", ".join(p.upper() for p in det.missing_ppe)
                (msw, msh), _ = cv2.getTextSize(missing_str, font, 0.42, 1)
                bar_y1 = max(0, y2 - msh - pad*2)
                bar_x2 = min(w_frame-1, x1 + msw + pad*2)
                cv2.rectangle(frame, (x1, bar_y1), (bar_x2, y2), (0,0,140), -1)
                cv2.putText(frame, missing_str,
                            (x1 + pad, y2 - pad),
                            font, 0.42, (255, 200, 200), 1, cv2.LINE_AA)

        # ── Global HUD (top-left) ────────────────────────────────────────────
        violations = sum(1 for d in detections if not d.is_compliant)
        hud_lines = [
            f"Persons: {len(detections)}   Violations: {violations}   Compliant: {len(detections)-violations}",
            f"Required PPE: {', '.join(p.upper() for p in required_ppe)}",
        ]
        for i, line in enumerate(hud_lines):
            y_pos = 22 + i * 20
            (lw, lh), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            cv2.rectangle(frame, (0, y_pos - lh - 4), (lw + 12, y_pos + 4),
                          (0, 0, 0), -1)
            cv2.putText(frame, line, (6, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (100, 255, 100) if violations == 0 else (255, 200, 100),
                        1, cv2.LINE_AA)
        return frame

    # ── Simulation fallback ───────────────────────────────────────────────────
    def _simulate_detection(
        self,
        frame: np.ndarray,
        required_ppe: List[str],
    ) -> Tuple[np.ndarray, List[PersonDetection]]:
        import random
        h, w   = frame.shape[:2]
        result = []
        for _ in range(random.randint(1, 3)):
            x1 = random.randint(40, max(41, w - 180))
            y1 = random.randint(40, max(41, h - 280))
            x2, y2 = x1 + 120, y1 + 240
            compliant = random.random() > 0.4
            if compliant:
                detected, missing = required_ppe[:], []
            else:
                missing  = random.sample(required_ppe,
                               random.randint(1, min(3, len(required_ppe))))
                detected = [p for p in required_ppe if p not in missing]
            result.append(PersonDetection(
                bbox=(x1, y1, x2, y2),
                detected_ppe=detected, missing_ppe=missing,
                is_compliant=compliant,
                confidence=round(random.uniform(0.72, 0.95), 2),
            ))
        annotated = self._draw_annotations(frame.copy(), result, required_ppe)
        cv2.putText(annotated, "[ SIMULATION MODE ]",
                    (8, frame.shape[0] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
        return annotated, result

