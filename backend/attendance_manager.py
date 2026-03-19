"""
attendance_manager.py - Attendance Logic Engine
Rules:
  ✓ Worker present + ALL PPE worn       → PRESENT
  ✗ Worker present + PPE violation      → FROZEN (attendance suspended)
  ✗ Worker not detected                 → ABSENT
  Resumption: violation cleared → attendance resumes from freeze point
"""

import json
from datetime import datetime, date
from typing import Dict, List, Optional

from database import get_connection, log_system
from compliance_engine import ComplianceEvent, EventType


# Attendance status constants
class AttendanceStatus:
    PRESENT  = "present"
    ABSENT   = "absent"
    FROZEN   = "frozen"
    PARTIAL  = "partial"


class AttendanceManager:
    """
    Manages worker attendance records based on presence + PPE compliance.
    Integrates with the compliance engine to update real-time status.
    """

    def __init__(self):
        self._active_sessions: Dict[str, dict] = {}  # worker_id → session
        print("[ATTENDANCE] Attendance manager initialized.")

    def process_compliance_event(self, event: ComplianceEvent) -> Optional[dict]:
        """
        Process a compliance event and update attendance accordingly.
        Returns updated attendance record or None.
        """
        if not event.worker_id:
            return None

        today     = date.today().isoformat()
        worker_id = event.worker_id
        zone_id   = event.zone_id
        now       = datetime.now().isoformat()

        record = self._get_or_create_record(worker_id, zone_id, today, now)

        if event.event_type == EventType.COMPLIANT:
            return self._handle_compliant(record, event, now)
        elif event.event_type == EventType.VIOLATION:
            return self._handle_violation(record, event, now)

        return record

    def _handle_compliant(self, record: dict, event: ComplianceEvent, now: str) -> dict:
        """Worker is compliant — mark/keep as PRESENT, unfreeze if needed."""
        worker_id = record['worker_id']
        zone_id   = record['zone_id']

        # If was frozen, unfreeze
        was_frozen = record.get('frozen', 0)

        updates = {
            'status':       AttendanceStatus.PRESENT,
            'ppe_compliant': 1,
            'frozen':        0,
            'frozen_reason': None,
            'violations':    json.dumps([]),
            'last_updated':  now,
        }

        if not record.get('check_in'):
            updates['check_in'] = now

        self._update_record(record['worker_id'], record['zone_id'], record['date'], updates)

        if was_frozen:
            log_system("INFO", "AttendanceManager",
                f"Worker {worker_id} in {zone_id} — attendance RESUMED (PPE compliant)")

        return {**record, **updates}

    def _handle_violation(self, record: dict, event: ComplianceEvent, now: str) -> dict:
        """Worker has PPE violations — FREEZE attendance."""
        worker_id = record['worker_id']
        zone_id   = record['zone_id']

        violations = event.missing_ppe
        freeze_msg = f"PPE violation: missing {', '.join(violations)}"

        updates = {
            'status':        AttendanceStatus.FROZEN,
            'ppe_compliant': 0,
            'frozen':        1,
            'frozen_reason': freeze_msg,
            'violations':    json.dumps(violations),
            'last_updated':  now,
        }

        # Set check_in if first detection of the day
        if not record.get('check_in'):
            updates['check_in'] = now

        self._update_record(worker_id, zone_id, record['date'], updates)
        self._save_violation_to_db(event, now)

        log_system("WARNING", "AttendanceManager",
            f"Worker {worker_id} FROZEN — {freeze_msg}")

        return {**record, **updates}

    def mark_absent(self, worker_id: str, zone_id: str, reason: str = "Not detected"):
        """Mark a worker as absent for today."""
        today = date.today().isoformat()
        record = self._get_or_create_record(worker_id, zone_id, today,
                                            datetime.now().isoformat())
        if record.get('status') != AttendanceStatus.PRESENT:
            self._update_record(worker_id, zone_id, today, {
                'status': AttendanceStatus.ABSENT,
                'last_updated': datetime.now().isoformat()
            })

    def checkout_worker(self, worker_id: str, zone_id: str) -> Optional[dict]:
        """Record check-out time and compute total hours."""
        today = date.today().isoformat()
        now   = datetime.now().isoformat()

        conn = get_connection()
        record = conn.execute("""
            SELECT * FROM attendance WHERE worker_id=? AND zone_id=? AND date=?
        """, (worker_id, zone_id, today)).fetchone()
        conn.close()

        if not record:
            return None

        record = dict(record)
        check_in = record.get('check_in')
        hours = 0.0

        if check_in:
            try:
                ci = datetime.fromisoformat(check_in)
                co = datetime.fromisoformat(now)
                hours = round((co - ci).total_seconds() / 3600, 2)
            except Exception:
                pass

        self._update_record(worker_id, zone_id, today, {
            'check_out':    now,
            'total_hours':  hours,
            'last_updated': now,
        })

        log_system("INFO", "AttendanceManager",
            f"Worker {worker_id} checked out from {zone_id} | Hours: {hours}")
        return {'worker_id': worker_id, 'check_out': now, 'total_hours': hours}

    def get_today_attendance(self) -> List[dict]:
        """Get all attendance records for today."""
        today = date.today().isoformat()
        conn  = get_connection()
        rows  = conn.execute("""
            SELECT a.*, w.name, w.department, w.zone AS worker_zone
            FROM attendance a
            JOIN workers w ON a.worker_id = w.worker_id
            WHERE a.date = ?
            ORDER BY a.last_updated DESC
        """, (today,)).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def get_attendance_summary(self) -> dict:
        """Get today's summary stats."""
        today = date.today().isoformat()
        conn  = get_connection()

        total    = conn.execute("SELECT COUNT(*) FROM workers WHERE is_active=1").fetchone()[0]
        present  = conn.execute(
            "SELECT COUNT(*) FROM attendance WHERE date=? AND status='present'", (today,)
        ).fetchone()[0]
        frozen   = conn.execute(
            "SELECT COUNT(*) FROM attendance WHERE date=? AND status='frozen'", (today,)
        ).fetchone()[0]
        absent   = total - present - frozen

        conn.close()

        return {
            'date':             today,
            'total_workers':    total,
            'present':          present,
            'frozen':           frozen,
            'absent':           max(0, absent),
            'compliance_rate':  round(present / total * 100, 1) if total > 0 else 0,
        }

    def get_worker_attendance_history(self, worker_id: str, days: int = 30) -> List[dict]:
        """Get attendance history for a worker."""
        conn = get_connection()
        rows = conn.execute("""
            SELECT * FROM attendance
            WHERE worker_id = ?
            ORDER BY date DESC
            LIMIT ?
        """, (worker_id, days)).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    # ── Private helpers ────────────────────────────────────────────────────────

    def _get_or_create_record(
        self, worker_id: str, zone_id: str, date_str: str, now: str
    ) -> dict:
        conn = get_connection()
        record = conn.execute("""
            SELECT * FROM attendance WHERE worker_id=? AND zone_id=? AND date=?
        """, (worker_id, zone_id, date_str)).fetchone()

        if not record:
            conn.execute("""
                INSERT OR IGNORE INTO attendance
                (worker_id, zone_id, date, status, last_updated)
                VALUES (?, ?, ?, 'absent', ?)
            """, (worker_id, zone_id, date_str, now))
            conn.commit()
            record = conn.execute("""
                SELECT * FROM attendance WHERE worker_id=? AND zone_id=? AND date=?
            """, (worker_id, zone_id, date_str)).fetchone()

        conn.close()
        return dict(record) if record else {}

    def _update_record(self, worker_id: str, zone_id: str, date_str: str, updates: dict):
        if not updates:
            return
        set_clause = ", ".join(f"{k}=?" for k in updates.keys())
        values     = list(updates.values()) + [worker_id, zone_id, date_str]
        conn       = get_connection()
        conn.execute(f"""
            UPDATE attendance SET {set_clause}
            WHERE worker_id=? AND zone_id=? AND date=?
        """, values)
        conn.commit()
        conn.close()

    def _save_violation_to_db(self, event: ComplianceEvent, timestamp: str):
        conn = get_connection()
        conn.execute("""
            INSERT INTO ppe_detections
            (worker_id, zone_id, timestamp, detected_ppe, missing_ppe,
             confidence, is_violation, alert_sent)
            VALUES (?,?,?,?,?,?,1,?)
        """, (
            event.worker_id,
            event.zone_id,
            timestamp,
            json.dumps(event.detected_ppe),
            json.dumps(event.missing_ppe),
            0.0,
            1 if event.should_alert else 0
        ))
        conn.commit()
        conn.close()
