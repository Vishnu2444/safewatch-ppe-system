"""
compliance_engine.py - PPE Compliance Rule Engine
Evaluates PPE detections, determines violations,
and generates compliance events for the attendance manager.
"""

import json
import time
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field

from database import get_connection, log_system
from ppe_detector import PersonDetection

# Compliance event types
class EventType:
    COMPLIANT        = "compliant"
    VIOLATION        = "violation"
    ABSENT           = "absent"
    PARTIAL_COMPLY   = "partial_comply"
    ZONE_ENTRY       = "zone_entry"
    ZONE_EXIT        = "zone_exit"

# Violation severity
class Severity:
    CRITICAL = "critical"    # e.g., no helmet in welding zone
    HIGH     = "high"        # e.g., no gloves in chemical zone
    MEDIUM   = "medium"      # e.g., no vest in loading dock
    LOW      = "low"

# PPE criticality by equipment type
PPE_SEVERITY = {
    "helmet":      Severity.CRITICAL,
    "face_shield": Severity.CRITICAL,
    "goggles":     Severity.HIGH,
    "mask":        Severity.HIGH,
    "gloves":      Severity.HIGH,
    "vest":        Severity.MEDIUM,
    "boots":       Severity.MEDIUM,
}

# Violation messages for alerts
VIOLATION_MESSAGES = {
    "helmet":      "is not wearing a safety helmet",
    "vest":        "is not wearing a high-visibility vest",
    "gloves":      "is not wearing protective gloves",
    "boots":       "is not wearing safety boots",
    "goggles":     "is not wearing safety goggles",
    "face_shield": "is not wearing a face shield",
    "mask":        "is not wearing a respiratory mask",
}

# Consecutive frames needed to confirm violation (debounce)
VIOLATION_CONFIRM_FRAMES = 3
COMPLIANCE_CONFIRM_FRAMES = 5
ALERT_COOLDOWN_SECONDS   = 300  # 5 min between alerts for same worker


@dataclass
class ComplianceEvent:
    worker_id:    Optional[str]
    worker_name:  Optional[str]
    zone_id:      str
    zone_name:    str
    event_type:   str
    detected_ppe: List[str] = field(default_factory=list)
    missing_ppe:  List[str] = field(default_factory=list)
    severity:     str = Severity.LOW
    timestamp:    str = field(default_factory=lambda: datetime.now().isoformat())
    message:      str = ""
    should_alert: bool = False
    should_freeze: bool = False


class ComplianceEngine:
    """
    Core rule engine for PPE compliance assessment.
    Tracks per-worker violation state across frames with debouncing.
    """

    def __init__(self):
        self._worker_state: Dict[str, dict] = {}   # worker_id → state
        self._alert_timestamps: Dict[str, float] = {}
        self._zone_cache: Dict[str, dict] = {}
        self._load_zones()
        print("[COMPLIANCE] Compliance engine initialized.")

    def _load_zones(self):
        try:
            conn = get_connection()
            zones = conn.execute("SELECT * FROM zones WHERE is_active = 1").fetchall()
            conn.close()
            self._zone_cache = {z['zone_id']: dict(z) for z in zones}
        except Exception as e:
            log_system("ERROR", "ComplianceEngine", f"Zone load failed: {e}")

    def get_required_ppe(self, zone_id: str) -> List[str]:
        """Get list of required PPE for a zone."""
        zone = self._zone_cache.get(zone_id, {})
        ppe_str = zone.get('required_ppe', 'helmet,vest,gloves,boots')
        return [p.strip() for p in ppe_str.split(',') if p.strip()]

    def evaluate_detection(
        self,
        detection: PersonDetection,
        zone_id: str
    ) -> Optional[ComplianceEvent]:
        """
        Evaluate a single PersonDetection and produce a ComplianceEvent.
        Uses frame-based debouncing to avoid false alarms.
        """
        zone = self._zone_cache.get(zone_id, {})
        zone_name = zone.get('zone_name', zone_id)
        worker_id = detection.worker_id
        key = worker_id or f"unknown_{zone_id}"

        if key not in self._worker_state:
            self._worker_state[key] = {
                'violation_frames': 0,
                'compliant_frames': 0,
                'last_state': None,
                'confirmed_violation': False,
                'confirmed_compliant': False,
            }

        state = self._worker_state[key]

        if detection.is_compliant:
            state['violation_frames'] = 0
            state['compliant_frames'] += 1
            state['confirmed_violation'] = False

            if state['compliant_frames'] >= COMPLIANCE_CONFIRM_FRAMES:
                state['confirmed_compliant'] = True

            if state['last_state'] != EventType.COMPLIANT and state['confirmed_compliant']:
                state['last_state'] = EventType.COMPLIANT
                return ComplianceEvent(
                    worker_id=worker_id,
                    worker_name=detection.worker_name,
                    zone_id=zone_id,
                    zone_name=zone_name,
                    event_type=EventType.COMPLIANT,
                    detected_ppe=detection.detected_ppe,
                    missing_ppe=[],
                    severity=Severity.LOW,
                    message=self._build_compliant_message(detection, zone_name),
                    should_alert=False,
                    should_freeze=False,
                )
        else:
            state['compliant_frames'] = 0
            state['violation_frames'] += 1
            state['confirmed_compliant'] = False

            if state['violation_frames'] >= VIOLATION_CONFIRM_FRAMES:
                state['confirmed_violation'] = True

            if state['confirmed_violation']:
                severity  = self._get_max_severity(detection.missing_ppe)
                msg       = self._build_violation_message(detection, zone_name)
                alert_key = f"{key}_{','.join(sorted(detection.missing_ppe))}"
                should_alert = self._should_send_alert(alert_key)

                state['last_state'] = EventType.VIOLATION

                return ComplianceEvent(
                    worker_id=worker_id,
                    worker_name=detection.worker_name,
                    zone_id=zone_id,
                    zone_name=zone_name,
                    event_type=EventType.VIOLATION,
                    detected_ppe=detection.detected_ppe,
                    missing_ppe=detection.missing_ppe,
                    severity=severity,
                    message=msg,
                    should_alert=should_alert,
                    should_freeze=True,
                )

        return None

    def _build_violation_message(self, det: PersonDetection, zone_name: str) -> str:
        worker_label = det.worker_name or (f"Worker {det.worker_id}" if det.worker_id else "Unknown Worker")
        missing_desc = " and ".join(
            VIOLATION_MESSAGES.get(p, f"is not wearing {p}") for p in det.missing_ppe
        )
        return f"{worker_label} from {zone_name} {missing_desc}."

    def _build_compliant_message(self, det: PersonDetection, zone_name: str) -> str:
        worker_label = det.worker_name or (f"Worker {det.worker_id}" if det.worker_id else "Unknown Worker")
        return f"{worker_label} from {zone_name} is PPE compliant."

    def _get_max_severity(self, missing_ppe: List[str]) -> str:
        severities = [PPE_SEVERITY.get(p, Severity.LOW) for p in missing_ppe]
        order = [Severity.CRITICAL, Severity.HIGH, Severity.MEDIUM, Severity.LOW]
        for s in order:
            if s in severities:
                return s
        return Severity.LOW

    def _should_send_alert(self, alert_key: str) -> bool:
        """Cooldown check — don't spam alerts for same violation."""
        now = time.time()
        last = self._alert_timestamps.get(alert_key, 0)
        if now - last > ALERT_COOLDOWN_SECONDS:
            self._alert_timestamps[alert_key] = now
            return True
        return False

    def evaluate_batch(
        self,
        detections: List[PersonDetection],
        zone_id: str
    ) -> List[ComplianceEvent]:
        """Evaluate a batch of detections from one frame."""
        events = []
        for det in detections:
            event = self.evaluate_detection(det, zone_id)
            if event:
                events.append(event)
        return events

    def get_zone_compliance_summary(self, zone_id: str) -> Dict:
        """Return compliance summary for a zone."""
        total = compliant = violations = 0
        for key, state in self._worker_state.items():
            if zone_id in key:
                total += 1
                if state.get('confirmed_compliant'):
                    compliant += 1
                elif state.get('confirmed_violation'):
                    violations += 1

        return {
            'zone_id':    zone_id,
            'total':      total,
            'compliant':  compliant,
            'violations': violations,
            'rate':       round(compliant / total * 100, 1) if total > 0 else 0
        }

    def reload_zones(self):
        """Reload zone configuration from DB."""
        self._load_zones()
