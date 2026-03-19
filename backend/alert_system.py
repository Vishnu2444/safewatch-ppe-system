"""
alert_system.py - PPE Violation Alert & Notification System
Sends real-time alerts to supervisors via Email / SMS / WebSocket.
"""

import json
import smtplib
import os
from email.mime.text   import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
from typing import Optional

from database import get_connection, log_system
from compliance_engine import ComplianceEvent, Severity

# ── Config — loaded from .env on each send so changes take effect immediately ──
_ENV_PATH = os.path.join(os.path.dirname(__file__), '..', '.env')

def _load_env():
    """Reload .env and return SMTP config dict."""
    try:
        from dotenv import load_dotenv
        load_dotenv(_ENV_PATH, override=True)
    except Exception:
        pass
    return {
        'host':   os.getenv("SMTP_HOST",    "smtp.gmail.com"),
        'port':   int(os.getenv("SMTP_PORT", "587")),
        'user':   os.getenv("SMTP_USER",    ""),
        'passwd': os.getenv("SMTP_PASS",    ""),
        'name':   os.getenv("SENDER_NAME",  "PPE Compliance System"),
    }

# Initial load
_cfg        = _load_env()
SMTP_HOST   = _cfg['host']
SMTP_PORT   = _cfg['port']
SMTP_USER   = _cfg['user']
SMTP_PASS   = _cfg['passwd']
SENDER_NAME = _cfg['name']

SEVERITY_EMOJI = {
    Severity.CRITICAL: "🔴",
    Severity.HIGH:     "🟠",
    Severity.MEDIUM:   "🟡",
    Severity.LOW:      "🟢",
}


class AlertSystem:
    """
    Dispatches PPE violation alerts to supervisors and logs to database.
    Supports: Email, WebSocket push, Database log.
    """

    def __init__(self, socketio=None):
        self._socketio = socketio
        self._email_available = bool(_cfg['user'] and _cfg['passwd'])
        print(f"[ALERT] AlertSystem initialized | Email: {'✓' if self._email_available else '✗ (configure SMTP)'}")

    def dispatch(self, event: ComplianceEvent) -> bool:
        """
        Dispatch alert for a compliance event.
        Saves to DB, emits via WebSocket, optionally sends email.
        """
        if not event.should_alert:
            return False

        alert_id = self._save_alert(event)

        # WebSocket push to dashboard
        self._emit_websocket(event, alert_id)

        # Email to supervisor
        if self._email_available:
            supervisor = self._get_supervisor(event.worker_id)
            if supervisor:
                self._send_email(event, supervisor)

        log_system("WARNING", "AlertSystem",
            f"Alert dispatched [{event.severity}] — {event.message}")
        return True

    def dispatch_batch(self, events: list) -> int:
        count = 0
        for event in events:
            if self.dispatch(event):
                count += 1
        return count

    def _save_alert(self, event: ComplianceEvent) -> Optional[int]:
        try:
            supervisor  = self._get_supervisor(event.worker_id)
            sent_to     = supervisor['email'] if supervisor else None

            conn = get_connection()
            cur  = conn.execute("""
                INSERT INTO alerts
                (worker_id, zone_id, alert_type, message, severity, sent_to, timestamp)
                VALUES (?,?,?,?,?,?,?)
            """, (
                event.worker_id,
                event.zone_id,
                event.event_type,
                event.message,
                event.severity,
                sent_to,
                event.timestamp,
            ))
            conn.commit()
            alert_id = cur.lastrowid
            conn.close()
            return alert_id
        except Exception as e:
            log_system("ERROR", "AlertSystem", f"Alert save failed: {e}")
            return None

    def _emit_websocket(self, event: ComplianceEvent, alert_id: Optional[int]):
        if not self._socketio:
            return
        try:
            emoji = SEVERITY_EMOJI.get(event.severity, "⚠️")
            payload = {
                'id':          alert_id,
                'worker_id':   event.worker_id,
                'worker_name': event.worker_name,
                'zone_id':     event.zone_id,
                'zone_name':   event.zone_name,
                'severity':    event.severity,
                'message':     event.message,
                'missing_ppe': event.missing_ppe,
                'detected_ppe':event.detected_ppe,
                'emoji':       emoji,
                'timestamp':   event.timestamp,
            }
            self._socketio.emit('ppe_violation', payload)
            self._socketio.emit('alert_notification', payload)
        except Exception as e:
            log_system("ERROR", "AlertSystem", f"WebSocket emit failed: {e}")

    def _send_email(self, event: ComplianceEvent, supervisor: dict) -> bool:
        try:
            cfg   = _load_env()   # always read latest config
            if not cfg['user'] or not cfg['passwd']:
                log_system("WARN", "AlertSystem", "SMTP not configured — skipping email")
                return False

            emoji     = SEVERITY_EMOJI.get(event.severity, "!")
            subject   = f"[{event.severity.upper()}] PPE Violation — {event.zone_name}"
            body_html = self._build_email_html(event, supervisor, emoji)

            msg = MIMEMultipart("alternative")
            msg["Subject"] = subject
            msg["From"]    = f"{cfg['name']} <{cfg['user']}>"
            msg["To"]      = supervisor["email"]
            msg.attach(MIMEText(body_html, "html"))

            with smtplib.SMTP(cfg['host'], cfg['port']) as server:
                server.starttls()
                server.login(cfg['user'], cfg['passwd'])
                server.sendmail(cfg['user'], supervisor["email"], msg.as_string())

            log_system("INFO", "AlertSystem",
                f"Email sent to {supervisor['email']} for {event.worker_id}")
            return True

        except Exception as e:
            log_system("ERROR", "AlertSystem", f"Email send failed: {e}")
            return False

    def _build_email_html(self, event: ComplianceEvent, supervisor: dict, emoji: str) -> str:
        missing_list = "".join(
            f"<li style='color:#e53e3e;font-weight:bold'>{p.upper()}</li>"
            for p in event.missing_ppe
        )
        detected_list = "".join(
            f"<li style='color:#38a169'>{p}</li>"
            for p in event.detected_ppe
        )
        color_map = {
            Severity.CRITICAL: "#e53e3e",
            Severity.HIGH:     "#dd6b20",
            Severity.MEDIUM:   "#d69e2e",
            Severity.LOW:      "#38a169",
        }
        border_color = color_map.get(event.severity, "#718096")

        return f"""
        <html><body style="font-family:Arial,sans-serif;background:#f7fafc;padding:20px">
        <div style="max-width:580px;margin:auto;background:white;border-radius:8px;
                    border-left:6px solid {border_color};box-shadow:0 2px 8px rgba(0,0,0,0.1)">
            <div style="background:{border_color};padding:16px 24px;border-radius:6px 6px 0 0">
                <h2 style="color:white;margin:0">{emoji} PPE Compliance Violation Alert</h2>
            </div>
            <div style="padding:24px">
                <p>Dear <strong>{supervisor.get('name','Supervisor')}</strong>,</p>
                <p>A PPE compliance violation has been detected in your zone. Immediate action required.</p>

                <table style="width:100%;border-collapse:collapse;margin:16px 0">
                    <tr style="background:#f7fafc">
                        <td style="padding:8px 12px;font-weight:bold;width:40%">Worker</td>
                        <td style="padding:8px 12px">{event.worker_name or event.worker_id or 'Unknown'}</td>
                    </tr>
                    <tr>
                        <td style="padding:8px 12px;font-weight:bold">Zone</td>
                        <td style="padding:8px 12px">{event.zone_name}</td>
                    </tr>
                    <tr style="background:#f7fafc">
                        <td style="padding:8px 12px;font-weight:bold">Severity</td>
                        <td style="padding:8px 12px;color:{border_color};font-weight:bold">
                            {emoji} {event.severity.upper()}
                        </td>
                    </tr>
                    <tr>
                        <td style="padding:8px 12px;font-weight:bold">Time</td>
                        <td style="padding:8px 12px">{event.timestamp}</td>
                    </tr>
                    <tr style="background:#fff5f5">
                        <td style="padding:8px 12px;font-weight:bold;color:#e53e3e">Missing PPE</td>
                        <td style="padding:8px 12px"><ul style="margin:0;padding-left:20px">
                            {missing_list}
                        </ul></td>
                    </tr>
                    <tr style="background:#f0fff4">
                        <td style="padding:8px 12px;font-weight:bold;color:#38a169">Detected PPE</td>
                        <td style="padding:8px 12px"><ul style="margin:0;padding-left:20px">
                            {detected_list if detected_list else '<li>None detected</li>'}
                        </ul></td>
                    </tr>
                </table>

                <div style="background:#fff5f5;border:1px solid #fed7d7;
                            border-radius:6px;padding:12px 16px;margin:16px 0">
                    <strong>⚠️ Attendance Impact:</strong><br>
                    Worker's attendance has been <strong>FROZEN</strong> until PPE compliance is restored.
                </div>

                <p style="color:#718096;font-size:13px">
                    This alert was generated by the PPE Compliance Monitoring System.<br>
                    Please visit the admin dashboard for full details and camera feed.
                </p>
            </div>
        </div>
        </body></html>
        """

    def _get_supervisor(self, worker_id: Optional[str]) -> Optional[dict]:
        if not worker_id:
            return None
        try:
            conn = get_connection()
            result = conn.execute("""
                SELECT s.* FROM supervisors s
                JOIN workers w ON s.supervisor_id = w.supervisor_id
                WHERE w.worker_id = ? AND s.is_active = 1
            """, (worker_id,)).fetchone()
            conn.close()
            return dict(result) if result else None
        except Exception as e:
            log_system("ERROR", "AlertSystem", f"Supervisor lookup failed: {e}")
            return None

    def get_recent_alerts(self, limit: int = 50) -> list:
        try:
            conn  = get_connection()
            rows  = conn.execute("""
                SELECT a.*, w.name as worker_name
                FROM alerts a
                LEFT JOIN workers w ON a.worker_id = w.worker_id
                ORDER BY a.timestamp DESC
                LIMIT ?
            """, (limit,)).fetchall()
            conn.close()
            return [dict(r) for r in rows]
        except Exception as e:
            return []

    def mark_alert_resolved(self, alert_id: int) -> bool:
        try:
            conn = get_connection()
            conn.execute(
                "UPDATE alerts SET is_resolved=1 WHERE id=?", (alert_id,)
            )
            conn.commit()
            conn.close()
            return True
        except Exception:
            return False
