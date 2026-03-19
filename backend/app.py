"""
app.py - Flask Backend API + WebSocket Server
PPE Compliance & Attendance Management System
"""

import os
import sys
import cv2
import json
import base64
import hashlib
import secrets
import threading
import time
import numpy as np
from datetime import datetime, date
from flask import Flask, request, jsonify, send_from_directory, session
from flask_cors import CORS
from flask_socketio import SocketIO, emit

# Local modules
sys.path.insert(0, os.path.dirname(__file__))
from database         import init_db, get_connection, log_system
from ppe_detector     import PPEDetector
from face_recognizer  import FaceRecognizer
from compliance_engine import ComplianceEngine, ComplianceEvent
from attendance_manager import AttendanceManager, AttendanceStatus
from alert_system     import AlertSystem

# ── App Setup ──────────────────────────────────────────────────────────────────
app      = Flask(__name__, static_folder='../frontend', static_url_path='')
app.secret_key = os.getenv('SECRET_KEY', secrets.token_hex(32))
CORS(app, origins="*", supports_credentials=True)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# Allow camera/microphone access when served over HTTP on local network
@app.after_request
def add_security_headers(response):
    # Permissions-Policy allows camera on HTTP for local network use
    response.headers['Permissions-Policy']          = 'camera=*, microphone=*'
    response.headers['Cross-Origin-Opener-Policy']  = 'same-origin-allow-popups'
    response.headers['Cross-Origin-Embedder-Policy'] = 'unsafe-none'
    return response

# ── Init Core Modules ──────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  PPE COMPLIANCE & ATTENDANCE MANAGEMENT SYSTEM")
print("="*60)

init_db()
ppe_detector    = PPEDetector()
face_recognizer = FaceRecognizer()
compliance_engine = ComplianceEngine()
attendance_manager = AttendanceManager()
alert_system    = AlertSystem(socketio=socketio)

# Camera stream state
_stream_threads: dict = {}   # zone_id → thread
_stream_active:  dict = {}   # zone_id → bool

FRONTEND_DIR = os.path.join(os.path.dirname(__file__), '..', 'frontend')


# ── Static Routes ──────────────────────────────────────────────────────────────
def _hash_password(pw: str) -> str:
    return hashlib.sha256(pw.encode()).hexdigest()

def _is_logged_in() -> bool:
    return session.get('admin_logged_in') is True

@app.route('/')
def index():
    if _is_logged_in():
        return send_from_directory(FRONTEND_DIR, 'dashboard.html')
    return send_from_directory(FRONTEND_DIR, 'login.html')

@app.route('/camera')
def camera_page():
    return send_from_directory(FRONTEND_DIR, 'camera.html')

@app.route('/setup')
def setup_page():
    return send_from_directory(FRONTEND_DIR, 'setup.html')

@app.route('/people')
def people_page():
    return send_from_directory(FRONTEND_DIR, 'people.html')

@app.route('/api/stream/status', methods=['GET'])
def stream_status():
    return jsonify({zid: active for zid, active in _stream_active.items()})


# ── Auth API ──────────────────────────────────────────────────────────────────
@app.route('/api/auth/status', methods=['GET'])
def auth_status():
    conn  = get_connection()
    count = conn.execute("SELECT COUNT(*) FROM admins WHERE is_active=1").fetchone()[0]
    conn.close()
    return jsonify({
        'logged_in':    _is_logged_in(),
        'admin_id':     session.get('admin_id'),
        'admin_name':   session.get('admin_name'),
        'has_admin':    count > 0,
    })


@app.route('/api/auth/register', methods=['POST'])
def auth_register():
    """Register the first admin account. Only works if no admin exists yet."""
    data = request.json or {}
    conn = get_connection()
    count = conn.execute("SELECT COUNT(*) FROM admins WHERE is_active=1").fetchone()[0]
    if count > 0:
        conn.close()
        return jsonify({'error': 'Admin already registered. Use login.'}), 400

    admin_id = data.get('admin_id', '').strip()
    name     = data.get('name', '').strip()
    password = data.get('password', '').strip()

    if not admin_id or not name or not password:
        conn.close()
        return jsonify({'error': 'Admin ID, name and password are required'}), 400
    if len(password) < 6:
        conn.close()
        return jsonify({'error': 'Password must be at least 6 characters'}), 400

    try:
        conn.execute(
            "INSERT INTO admins (admin_id, name, password_hash) VALUES (?,?,?)",
            (admin_id, name, _hash_password(password))
        )
        conn.commit()
        conn.close()
        # Auto-login after registration
        session['admin_logged_in'] = True
        session['admin_id']        = admin_id
        session['admin_name']      = name
        session.permanent          = True
        log_system("INFO", "Auth", f"Admin {admin_id} registered")
        return jsonify({'success': True, 'admin_id': admin_id, 'name': name})
    except Exception as e:
        conn.close()
        return jsonify({'error': str(e)}), 400


@app.route('/api/auth/login', methods=['POST'])
def auth_login():
    data     = request.json or {}
    admin_id = data.get('admin_id', '').strip()
    password = data.get('password', '').strip()

    if not admin_id or not password:
        return jsonify({'error': 'Admin ID and password are required'}), 400

    conn  = get_connection()
    admin = conn.execute(
        "SELECT * FROM admins WHERE admin_id=? AND is_active=1", (admin_id,)
    ).fetchone()

    if not admin:
        conn.close()
        return jsonify({'error': 'Admin ID not found'}), 401

    if admin['password_hash'] != _hash_password(password):
        conn.close()
        log_system("WARN", "Auth", f"Failed login attempt for {admin_id}")
        return jsonify({'error': 'Incorrect password'}), 401

    # Update last login
    conn.execute("UPDATE admins SET last_login=? WHERE admin_id=?",
                 (datetime.now().isoformat(), admin_id))
    conn.commit()
    conn.close()

    session['admin_logged_in'] = True
    session['admin_id']        = admin['admin_id']
    session['admin_name']      = admin['name']
    session.permanent          = True
    log_system("INFO", "Auth", f"Admin {admin_id} logged in")
    return jsonify({'success': True, 'admin_id': admin['admin_id'], 'name': admin['name']})


@app.route('/api/auth/logout', methods=['POST'])
def auth_logout():
    admin_id = session.get('admin_id', 'unknown')
    session.clear()
    log_system("INFO", "Auth", f"Admin {admin_id} logged out")
    return jsonify({'success': True})


@app.route('/api/auth/change-password', methods=['POST'])
def change_password():
    if not _is_logged_in():
        return jsonify({'error': 'Not logged in'}), 401
    data        = request.json or {}
    old_pw      = data.get('old_password', '').strip()
    new_pw      = data.get('new_password', '').strip()
    admin_id    = session.get('admin_id')

    if not old_pw or not new_pw:
        return jsonify({'error': 'Both old and new password required'}), 400
    if len(new_pw) < 6:
        return jsonify({'error': 'New password must be at least 6 characters'}), 400

    conn  = get_connection()
    admin = conn.execute(
        "SELECT * FROM admins WHERE admin_id=?", (admin_id,)
    ).fetchone()
    if not admin or admin['password_hash'] != _hash_password(old_pw):
        conn.close()
        return jsonify({'error': 'Current password is incorrect'}), 401

    conn.execute("UPDATE admins SET password_hash=? WHERE admin_id=?",
                 (_hash_password(new_pw), admin_id))
    conn.commit()
    conn.close()
    log_system("INFO", "Auth", f"Admin {admin_id} changed password")
    return jsonify({'success': True})


# ── Workers API ────────────────────────────────────────────────────────────────
@app.route('/api/workers', methods=['GET'])
def get_workers():
    conn  = get_connection()
    rows  = conn.execute(
        "SELECT * FROM workers WHERE is_active=1 ORDER BY name"
    ).fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])


@app.route('/api/workers', methods=['POST'])
def add_worker():
    data = request.json
    required = ['worker_id', 'name', 'department', 'zone']
    if not all(k in data for k in required):
        return jsonify({'error': 'Missing required fields'}), 400
    try:
        conn = get_connection()
        # Check if worker_id exists but is soft-deleted
        existing = conn.execute(
            "SELECT worker_id, is_active FROM workers WHERE worker_id=?",
            (data['worker_id'],)
        ).fetchone()

        if existing and existing['is_active'] == 0:
            # Reactivate and update the existing record
            conn.execute("""
                UPDATE workers SET
                    name=?, department=?, zone=?, role=?,
                    supervisor_id=?, email=?, phone=?, is_active=1,
                    face_encoded=0, face_image_path=NULL
                WHERE worker_id=?
            """, (
                data['name'], data['department'], data['zone'],
                data.get('role','worker'), data.get('supervisor_id'),
                data.get('email'), data.get('phone'), data['worker_id']
            ))
            conn.commit()
            conn.close()
            log_system("INFO", "API", f"Worker {data['worker_id']} reactivated")
            return jsonify({'success': True, 'worker_id': data['worker_id'], 'reactivated': True})
        elif existing and existing['is_active'] == 1:
            conn.close()
            return jsonify({'error': f"Worker ID {data['worker_id']} already exists. Use a different ID."}), 400
        else:
            conn.execute("""
                INSERT INTO workers (worker_id, name, department, zone, role, supervisor_id, email, phone)
                VALUES (?,?,?,?,?,?,?,?)
            """, (
                data['worker_id'], data['name'], data['department'],
                data['zone'], data.get('role','worker'),
                data.get('supervisor_id'), data.get('email'), data.get('phone')
            ))
            conn.commit()
            conn.close()
            log_system("INFO", "API", f"Worker {data['worker_id']} added")
            return jsonify({'success': True, 'worker_id': data['worker_id']})
    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/api/workers/<worker_id>', methods=['GET'])
def get_worker(worker_id):
    conn = get_connection()
    row  = conn.execute(
        "SELECT * FROM workers WHERE worker_id=?", (worker_id,)
    ).fetchone()
    conn.close()
    if not row:
        return jsonify({'error': 'Worker not found'}), 404
    return jsonify(dict(row))


@app.route('/api/workers/<worker_id>', methods=['DELETE'])
def delete_worker(worker_id):
    try:
        conn = get_connection()
        conn.execute("UPDATE workers SET is_active=0 WHERE worker_id=?", (worker_id,))
        conn.commit()
        conn.close()
        log_system("INFO", "API", f"Worker {worker_id} deactivated")
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/workers/<worker_id>', methods=['PUT'])
def update_worker(worker_id):
    data   = request.json
    fields = ['name', 'department', 'zone', 'role', 'supervisor_id', 'email', 'phone']
    updates = {k: data[k] for k in fields if k in data}
    if not updates:
        return jsonify({'error': 'No fields to update'}), 400
    set_clause = ", ".join(f"{k}=?" for k in updates)
    conn = get_connection()
    conn.execute(f"UPDATE workers SET {set_clause} WHERE worker_id=?",
                 list(updates.values()) + [worker_id])
    conn.commit()
    conn.close()
    return jsonify({'success': True})


# ── Workers DELETE + restore ──────────────────────────────────────────────────
@app.route('/api/workers/<worker_id>/restore', methods=['POST'])
def restore_worker(worker_id):
    conn = get_connection()
    conn.execute("UPDATE workers SET is_active=1 WHERE worker_id=?", (worker_id,))
    conn.commit()
    conn.close()
    return jsonify({'success': True})


@app.route('/api/workers/all', methods=['GET'])
def get_all_workers():
    conn  = get_connection()
    rows  = conn.execute("SELECT * FROM workers ORDER BY is_active DESC, name").fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])


# ── Supervisors full CRUD ──────────────────────────────────────────────────────
@app.route('/api/supervisors/<supervisor_id>', methods=['GET'])
def get_supervisor(supervisor_id):
    conn = get_connection()
    row  = conn.execute(
        "SELECT * FROM supervisors WHERE supervisor_id=?", (supervisor_id,)
    ).fetchone()
    conn.close()
    if not row:
        return jsonify({'error': 'Not found'}), 404
    return jsonify(dict(row))


@app.route('/api/supervisors/<supervisor_id>', methods=['PUT'])
def update_supervisor(supervisor_id):
    data   = request.json
    fields = ['name', 'email', 'phone', 'zones']
    updates = {k: data[k] for k in fields if k in data}
    if not updates:
        return jsonify({'error': 'Nothing to update'}), 400
    set_clause = ", ".join(f"{k}=?" for k in updates)
    conn = get_connection()
    conn.execute(f"UPDATE supervisors SET {set_clause} WHERE supervisor_id=?",
                 list(updates.values()) + [supervisor_id])
    conn.commit()
    conn.close()
    return jsonify({'success': True})


@app.route('/api/supervisors/<supervisor_id>', methods=['DELETE'])
def delete_supervisor(supervisor_id):
    try:
        conn = get_connection()
        conn.execute(
            "UPDATE supervisors SET is_active=0 WHERE supervisor_id=?", (supervisor_id,)
        )
        conn.commit()
        conn.close()
        log_system("INFO", "API", f"Supervisor {supervisor_id} deactivated")
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ── Face Registration API ─────────────────────────────────────────────────────
@app.route('/api/workers/<worker_id>/register-face', methods=['POST'])
def register_face(worker_id):
    """Accept base64 image from browser webcam and register worker face."""
    data = request.json
    if not data or 'image' not in data:
        return jsonify({'error': 'image field required'}), 400
    try:
        # Decode base64 → numpy array
        img_data  = data['image'].split(',')[-1]
        img_bytes = base64.b64decode(img_data)
        img_array = np.frombuffer(img_bytes, np.uint8)
        frame     = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify({'error': 'Invalid image data'}), 400

        success = face_recognizer.register_worker(worker_id, frame)
        if success:
            face_recognizer.reload_database()
            log_system("INFO", "API", f"Face registered for {worker_id}")
            return jsonify({'success': True, 'worker_id': worker_id,
                            'message': f'Face registered successfully for {worker_id}'})
        else:
            return jsonify({'error': 'Face not detected in image — try a clearer photo'}), 400
    except Exception as e:
        log_system("ERROR", "API", f"Face registration error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/workers/<worker_id>/face-status', methods=['GET'])
def face_status(worker_id):
    conn = get_connection()
    row  = conn.execute(
        "SELECT worker_id, name, face_encoded, face_image_path FROM workers WHERE worker_id=?",
        (worker_id,)
    ).fetchone()
    conn.close()
    if not row:
        return jsonify({'error': 'Worker not found'}), 404
    return jsonify(dict(row))


# ── Email / SMTP Config API ────────────────────────────────────────────────────
@app.route('/api/config/email', methods=['GET'])
def get_email_config():
    """Return current SMTP config (password masked)."""
    return jsonify({
        'smtp_host': os.getenv('SMTP_HOST', 'smtp.gmail.com'),
        'smtp_port': os.getenv('SMTP_PORT', '587'),
        'smtp_user': os.getenv('SMTP_USER', ''),
        'smtp_pass': '***' if os.getenv('SMTP_PASS') else '',
        'sender_name': os.getenv('SENDER_NAME', 'PPE Compliance System'),
        'configured': bool(os.getenv('SMTP_USER') and os.getenv('SMTP_PASS')),
    })


@app.route('/api/config/email', methods=['POST'])
def save_email_config():
    """Save SMTP config to .env file and reload alert system."""
    data = request.json
    env_path = os.path.join(os.path.dirname(__file__), '..', '.env')
    try:
        lines = []
        if os.path.exists(env_path):
            with open(env_path, 'r') as f:
                lines = [l for l in f.readlines()
                         if not l.startswith(('SMTP_', 'SENDER_'))]

        with open(env_path, 'w') as f:
            f.writelines(lines)
            f.write(f"SMTP_HOST={data.get('smtp_host', 'smtp.gmail.com')}\n")
            f.write(f"SMTP_PORT={data.get('smtp_port', '587')}\n")
            f.write(f"SMTP_USER={data.get('smtp_user', '')}\n")
            f.write(f"SMTP_PASS={data.get('smtp_pass', '')}\n")
            f.write(f"SENDER_NAME={data.get('sender_name', 'PPE Compliance System')}\n")

        # Reload env vars + reinitialise alert system
        from dotenv import load_dotenv
        load_dotenv(env_path, override=True)
        alert_system._email_available = bool(
            os.getenv('SMTP_USER') and os.getenv('SMTP_PASS')
        )
        alert_system.SMTP_USER = os.getenv('SMTP_USER', '')
        alert_system.SMTP_PASS = os.getenv('SMTP_PASS', '')

        log_system("INFO", "API", "SMTP config updated")
        return jsonify({'success': True,
                        'email_active': alert_system._email_available})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/config/email/test', methods=['POST'])
def test_email():
    """Send a test email to verify SMTP config."""
    data      = request.json
    recipient = data.get('recipient', os.getenv('SMTP_USER', ''))
    if not recipient:
        return jsonify({'error': 'No recipient provided'}), 400
    try:
        import smtplib
        from email.mime.text      import MIMEText
        from email.mime.multipart import MIMEMultipart
        smtp_host = os.getenv('SMTP_HOST', 'smtp.gmail.com')
        smtp_port = int(os.getenv('SMTP_PORT', 587))
        smtp_user = os.getenv('SMTP_USER', '')
        smtp_pass = os.getenv('SMTP_PASS', '')
        if not smtp_user or not smtp_pass:
            return jsonify({'error': 'SMTP credentials not configured'}), 400

        msg = MIMEMultipart('alternative')
        msg['Subject'] = '[TEST] PPE Compliance System — Email Alert Working'
        msg['From']    = smtp_user
        msg['To']      = recipient
        msg.attach(MIMEText(
            '<h2 style="color:#38a169">✓ Email alerts are configured correctly!</h2>'
            '<p>Your PPE Compliance System will send violation alerts to this address.</p>',
            'html'
        ))
        with smtplib.SMTP(smtp_host, smtp_port) as server:
            server.starttls()
            server.login(smtp_user, smtp_pass)
            server.sendmail(smtp_user, recipient, msg.as_string())

        log_system("INFO", "API", f"Test email sent to {recipient}")
        return jsonify({'success': True, 'message': f'Test email sent to {recipient}'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/config/email/reload', methods=['POST'])
def reload_email_config():
    """Reload .env without restarting — call this after editing .env manually."""
    env_path = os.path.join(os.path.dirname(__file__), '..', '.env')
    from dotenv import load_dotenv
    load_dotenv(env_path, override=True)
    alert_system._email_available = bool(os.getenv('SMTP_USER') and os.getenv('SMTP_PASS'))
    return jsonify({'success': True, 'email_active': alert_system._email_available})


# ── Supervisors API ────────────────────────────────────────────────────────────
@app.route('/api/supervisors', methods=['GET'])
def get_supervisors():
    conn = get_connection()
    rows = conn.execute("SELECT * FROM supervisors WHERE is_active=1").fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])


@app.route('/api/supervisors', methods=['POST'])
def add_supervisor():
    data = request.json
    if not data.get('supervisor_id') or not data.get('name') or not data.get('email'):
        return jsonify({'error': 'supervisor_id, name and email are required'}), 400
    try:
        conn = get_connection()
        existing = conn.execute(
            "SELECT supervisor_id, is_active FROM supervisors WHERE supervisor_id=?",
            (data['supervisor_id'],)
        ).fetchone()

        if existing and existing['is_active'] == 0:
            # Reactivate soft-deleted supervisor with new details
            conn.execute("""
                UPDATE supervisors SET name=?, email=?, phone=?, zones=?, is_active=1
                WHERE supervisor_id=?
            """, (data['name'], data['email'], data.get('phone',''),
                    data.get('zones','[]'), data['supervisor_id']))
            conn.commit()
            conn.close()
            log_system("INFO", "API", f"Supervisor {data['supervisor_id']} reactivated")
            return jsonify({'success': True, 'reactivated': True})
        elif existing and existing['is_active'] == 1:
            conn.close()
            return jsonify({'error': f"Supervisor ID {data['supervisor_id']} already exists. Use a different ID or delete the existing one first."}), 400
        else:
            conn.execute("""
                INSERT INTO supervisors (supervisor_id, name, email, phone, zones)
                VALUES (?,?,?,?,?)
            """, (data['supervisor_id'], data['name'], data['email'],
                   data.get('phone',''), data.get('zones','[]')))
            conn.commit()
            conn.close()
            log_system("INFO", "API", f"Supervisor {data['supervisor_id']} added")
            return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 400


# ── Zones API ─────────────────────────────────────────────────────────────────
@app.route('/api/zones', methods=['GET'])
def get_zones():
    conn = get_connection()
    rows = conn.execute("SELECT * FROM zones WHERE is_active=1").fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])


@app.route('/api/zones', methods=['POST'])
def add_zone():
    data = request.json
    conn = get_connection()
    conn.execute("""
        INSERT INTO zones (zone_id, zone_name, description, camera_url, required_ppe)
        VALUES (?,?,?,?,?)
    """, (data['zone_id'], data['zone_name'], data.get('description',''),
          data.get('camera_url',''), data.get('required_ppe','helmet,vest')))
    conn.commit()
    conn.close()
    compliance_engine.reload_zones()
    return jsonify({'success': True})


# ── Attendance API ────────────────────────────────────────────────────────────
@app.route('/api/attendance/today', methods=['GET'])
def get_today_attendance():
    records = attendance_manager.get_today_attendance()
    return jsonify(records)


@app.route('/api/attendance/summary', methods=['GET'])
def get_attendance_summary():
    summary = attendance_manager.get_attendance_summary()
    return jsonify(summary)


@app.route('/api/attendance/worker/<worker_id>', methods=['GET'])
def get_worker_attendance(worker_id):
    days    = int(request.args.get('days', 30))
    history = attendance_manager.get_worker_attendance_history(worker_id, days)
    return jsonify(history)


@app.route('/api/attendance/checkout', methods=['POST'])
def checkout():
    data      = request.json
    worker_id = data.get('worker_id')
    zone_id   = data.get('zone_id')
    if not worker_id or not zone_id:
        return jsonify({'error': 'worker_id and zone_id required'}), 400
    result = attendance_manager.checkout_worker(worker_id, zone_id)
    if result:
        socketio.emit('attendance_update', result)
    return jsonify(result or {'error': 'No active session'})


# ── Alerts API ────────────────────────────────────────────────────────────────
@app.route('/api/alerts', methods=['GET'])
def get_alerts():
    limit   = int(request.args.get('limit', 50))
    alerts  = alert_system.get_recent_alerts(limit)
    return jsonify(alerts)


@app.route('/api/alerts/<int:alert_id>/resolve', methods=['POST'])
def resolve_alert(alert_id):
    success = alert_system.mark_alert_resolved(alert_id)
    return jsonify({'success': success})


@app.route('/api/alerts/unread-count', methods=['GET'])
def unread_alert_count():
    conn  = get_connection()
    count = conn.execute(
        "SELECT COUNT(*) FROM alerts WHERE is_read=0 AND is_resolved=0"
    ).fetchone()[0]
    conn.close()
    return jsonify({'count': count})


# ── PPE Detection API (Manual frame upload) ───────────────────────────────────
@app.route('/api/detect', methods=['POST'])
def detect_ppe():
    """Accept a base64 image, run PPE detection, return results."""
    data = request.json
    if not data or 'image' not in data:
        return jsonify({'error': 'image field required'}), 400

    zone_id = data.get('zone_id', 'Z001')

    try:
        # Decode base64 image
        img_bytes = base64.b64decode(data['image'].split(',')[-1])
        img_array = np.frombuffer(img_bytes, np.uint8)
        frame     = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({'error': 'Invalid image'}), 400

        required_ppe = compliance_engine.get_required_ppe(zone_id)
        # high_res=True for uploaded images — better accuracy at the cost of speed
        annotated, detections = ppe_detector.detect_frame(frame, required_ppe, zone_id, high_res=True)

        # Run face recognition
        bboxes     = [d.bbox for d in detections]
        identities = face_recognizer.identify_in_frame(frame, bboxes, zone_id)

        # Attach identities to detections
        for det, identity in zip(detections, identities):
            if identity:
                det.worker_id   = identity.get('worker_id')
                det.worker_name = identity.get('name')

        # Run compliance engine
        events = compliance_engine.evaluate_batch(detections, zone_id)

        # Process attendance + alerts
        attendance_updates = []
        for event in events:
            record = attendance_manager.process_compliance_event(event)
            if record:
                attendance_updates.append(record)
                socketio.emit('attendance_update', record)
            alert_system.dispatch(event)

        # Encode annotated frame
        _, buffer = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
        annotated_b64 = base64.b64encode(buffer).decode('utf-8')

        return jsonify({
            'annotated_image': f"data:image/jpeg;base64,{annotated_b64}",
            'detections': [{
                'bbox':         d.bbox,
                'worker_id':    d.worker_id,
                'worker_name':  d.worker_name,
                'detected_ppe': d.detected_ppe,
                'missing_ppe':  d.missing_ppe,
                'is_compliant': d.is_compliant,
                'confidence':   d.confidence,
            } for d in detections],
            'events':            [e.__dict__ for e in events],
            'attendance_updates': attendance_updates,
            'zone_id':           zone_id,
        })

    except Exception as e:
        log_system("ERROR", "API", f"Detection error: {e}")
        return jsonify({'error': str(e)}), 500


# ── Webcam Frame Detection (single frame from browser webcam) ────────────────
@app.route('/api/webcam-detect', methods=['POST'])
def webcam_detect():
    """
    Accept a single base64 frame from browser getUserMedia,
    run PPE detection, return annotated image + detections.
    Called repeatedly by the browser for live webcam detection.
    """
    data = request.json
    if not data or 'image' not in data:
        return jsonify({'error': 'image required'}), 400

    zone_id = data.get('zone_id', 'Z001')
    try:
        img_bytes = base64.b64decode(data['image'].split(',')[-1])
        img_array = np.frombuffer(img_bytes, np.uint8)
        frame     = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify({'error': 'Invalid image'}), 400

        required_ppe = compliance_engine.get_required_ppe(zone_id)
        # Use normal (not high_res) for webcam — speed over accuracy
        annotated, detections = ppe_detector.detect_frame(frame, required_ppe, zone_id, high_res=False)

        _, buf = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
        b64 = base64.b64encode(buf).decode()

        return jsonify({
            'annotated_image': f"data:image/jpeg;base64,{b64}",
            'detections': [{
                'worker_id':    d.worker_id,
                'worker_name':  d.worker_name,
                'detected_ppe': d.detected_ppe,
                'missing_ppe':  d.missing_ppe,
                'is_compliant': d.is_compliant,
                'confidence':   round(d.confidence, 2),
            } for d in detections],
            'total':      len(detections),
            'violations': sum(1 for d in detections if not d.is_compliant),
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ── Camera Stream Control ─────────────────────────────────────────────────────
@app.route('/api/stream/start', methods=['POST'])
def start_stream():
    data    = request.json
    zone_id = data.get('zone_id', 'Z001')

    if _stream_active.get(zone_id):
        return jsonify({'message': f'Stream for {zone_id} already running'})

    conn = get_connection()
    zone = conn.execute(
        "SELECT * FROM zones WHERE zone_id=?", (zone_id,)
    ).fetchone()
    conn.close()

    if not zone:
        return jsonify({'error': 'Zone not found'}), 404

    camera_url = data.get('camera_url', zone['camera_url'])
    source     = int(camera_url) if camera_url.isdigit() else camera_url

    _stream_active[zone_id] = True
    t = threading.Thread(
        target=_camera_loop,
        args=(zone_id, source, zone['required_ppe']),
        daemon=True
    )
    _stream_threads[zone_id] = t
    t.start()

    return jsonify({'success': True, 'zone_id': zone_id})


@app.route('/api/stream/stop', methods=['POST'])
def stop_stream():
    zone_id = request.json.get('zone_id', 'Z001')
    _stream_active[zone_id] = False
    return jsonify({'success': True})


def _camera_loop(zone_id: str, source, required_ppe_str: str):
    """Background thread: capture frames and run full detection pipeline."""
    required_ppe = [p.strip() for p in required_ppe_str.split(',')]

    # ── Open camera with retry ────────────────────────────────────────────────
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[STREAM] ERROR: Cannot open camera source={source} for zone {zone_id}")
        socketio.emit(f'stream_error_{zone_id}', {
            'zone_id': zone_id,
            'error': f'Cannot open camera (source={source}). Check webcam connection.'
        })
        _stream_active[zone_id] = False
        return

    # Set reasonable resolution for CPU performance
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 15)

    print(f"[STREAM] Zone {zone_id} STARTED | source={source} | PPE={required_ppe}")

    frame_count    = 0
    last_annotated = None   # cache last annotated frame
    last_detections = []

    while _stream_active.get(zone_id, False):
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.3)
            continue

        frame_count += 1

        try:
            # ── Run YOLO detection every 3rd frame (CPU speed) ──────────────
            if frame_count % 3 == 0:
                annotated, detections = ppe_detector.detect_frame(
                    frame, required_ppe, zone_id
                )
                last_annotated  = annotated
                last_detections = detections

                # Face recognition on detected persons
                if detections:
                    bboxes     = [d.bbox for d in detections]
                    identities = face_recognizer.identify_in_frame(frame, bboxes, zone_id)
                    for det, identity in zip(detections, identities):
                        if identity:
                            det.worker_id   = identity.get('worker_id')
                            det.worker_name = identity.get('name')

                # Compliance + attendance
                events = compliance_engine.evaluate_batch(detections, zone_id)
                for event in events:
                    attendance_manager.process_compliance_event(event)
                    if event.should_alert:
                        alert_system.dispatch(event)

            # ── Always emit a frame (use cached annotated if available) ──────
            emit_frame = last_annotated if last_annotated is not None else frame
            dets       = last_detections

            _, buf = cv2.imencode('.jpg', emit_frame,
                                  [cv2.IMWRITE_JPEG_QUALITY, 75])
            b64 = base64.b64encode(buf).decode()
            socketio.emit(f'frame_{zone_id}', {
                'image':      f"data:image/jpeg;base64,{b64}",
                'zone_id':    zone_id,
                'detections': len(dets),
                'violations': sum(1 for d in dets if not d.is_compliant),
                'timestamp':  datetime.now().isoformat(),
                'person_details': [{
                    'worker_id':    d.worker_id,
                    'worker_name':  d.worker_name,
                    'detected_ppe': d.detected_ppe,
                    'missing_ppe':  d.missing_ppe,
                    'is_compliant': d.is_compliant,
                    'confidence':   round(d.confidence, 2),
                } for d in dets],
            })

        except Exception as e:
            print(f"[STREAM] Error zone {zone_id}: {e}")
            import traceback; traceback.print_exc()

        time.sleep(0.067)   # ~15 fps max

    cap.release()
    print(f"[STREAM] Zone {zone_id} STOPPED.")




# ── Face Enrollment API ───────────────────────────────────────────────────────
@app.route('/api/workers/<worker_id>/enroll-face', methods=['POST'])
def enroll_face(worker_id):
    """Receive base64 image, register face for a worker."""
    data = request.json
    if not data or 'image' not in data:
        return jsonify({'error': 'image field required'}), 400

    # Check worker exists
    conn = get_connection()
    worker = conn.execute(
        "SELECT * FROM workers WHERE worker_id=?", (worker_id,)
    ).fetchone()
    conn.close()
    if not worker:
        return jsonify({'error': f'Worker {worker_id} not found'}), 404

    try:
        # Decode base64 image
        b64 = data['image'].split(',')[-1]
        img_bytes = base64.b64decode(b64)
        img_array = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({'error': 'Invalid image data'}), 400

        success = face_recognizer.register_worker(worker_id, frame)
        if success:
            log_system("INFO", "FaceEnroll", f"Worker {worker_id} face enrolled via dashboard")
            socketio.emit('worker_enrolled', {'worker_id': worker_id, 'name': worker['name']})
            return jsonify({'success': True, 'worker_id': worker_id, 'name': worker['name']})
        else:
            return jsonify({'error': 'Face not detected clearly. Try better lighting and face the camera directly.'}), 400

    except Exception as e:
        log_system("ERROR", "FaceEnroll", f"Enrollment error for {worker_id}: {e}")
        return jsonify({'error': str(e)}), 500

# ── Analytics API ─────────────────────────────────────────────────────────────
@app.route('/api/analytics/violations', methods=['GET'])
def get_violations():
    days = int(request.args.get('days', 7))
    conn = get_connection()
    rows = conn.execute("""
        SELECT d.*, w.name as worker_name, w.zone as worker_zone
        FROM ppe_detections d
        LEFT JOIN workers w ON d.worker_id = w.worker_id
        WHERE d.is_violation = 1
          AND d.timestamp >= datetime('now', ? || ' days')
        ORDER BY d.timestamp DESC
        LIMIT 200
    """, (f'-{days}',)).fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])


@app.route('/api/analytics/zone-summary', methods=['GET'])
def get_zone_summary():
    conn = get_connection()
    rows = conn.execute("""
        SELECT
            a.zone_id,
            z.zone_name,
            COUNT(*)                                         AS total,
            SUM(CASE WHEN a.status='present'  THEN 1 END)   AS present,
            SUM(CASE WHEN a.status='frozen'   THEN 1 END)   AS frozen,
            SUM(CASE WHEN a.status='absent'   THEN 1 END)   AS absent
        FROM attendance a
        JOIN zones z ON a.zone_id = z.zone_id
        WHERE a.date = date('now')
        GROUP BY a.zone_id
    """).fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])


@app.route('/api/analytics/ppe-violation-stats', methods=['GET'])
def get_ppe_stats():
    conn = get_connection()
    rows = conn.execute("""
        SELECT missing_ppe, COUNT(*) as count
        FROM ppe_detections
        WHERE is_violation = 1
          AND timestamp >= datetime('now', '-30 days')
        GROUP BY missing_ppe
        ORDER BY count DESC
    """).fetchall()
    conn.close()

    # Aggregate per PPE type
    ppe_counts = {}
    for row in rows:
        try:
            items = json.loads(row['missing_ppe'])
            for item in items:
                ppe_counts[item] = ppe_counts.get(item, 0) + row['count']
        except Exception:
            pass

    return jsonify(ppe_counts)


# ── System Log API ────────────────────────────────────────────────────────────
@app.route('/api/logs', methods=['GET'])
def get_logs():
    limit = int(request.args.get('limit', 100))
    conn  = get_connection()
    rows  = conn.execute(
        "SELECT * FROM system_logs ORDER BY timestamp DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])


# ── Demo: Simulate real-time events ──────────────────────────────────────────
@app.route('/api/demo/simulate', methods=['POST'])
def simulate_event():
    """Trigger a simulated PPE violation for demo purposes."""
    import random
    data = request.json or {}
    zone_id = data.get('zone_id', 'Z001')

    conn = get_connection()
    worker = conn.execute(
        "SELECT * FROM workers WHERE zone=? AND is_active=1 ORDER BY RANDOM() LIMIT 1",
        (zone_id,)
    ).fetchone()
    zone = conn.execute("SELECT * FROM zones WHERE zone_id=?", (zone_id,)).fetchone()
    conn.close()

    if not worker or not zone:
        return jsonify({'error': 'No workers/zone found'}), 404

    required = [p.strip() for p in zone['required_ppe'].split(',')]
    n_missing = random.randint(1, min(3, len(required)))
    missing   = random.sample(required, n_missing)

    from compliance_engine import ComplianceEvent, EventType, Severity, PPE_SEVERITY
    event = ComplianceEvent(
        worker_id=worker['worker_id'],
        worker_name=worker['name'],
        zone_id=zone_id,
        zone_name=zone['zone_name'],
        event_type=EventType.VIOLATION,
        detected_ppe=[p for p in required if p not in missing],
        missing_ppe=missing,
        severity=max(
            [PPE_SEVERITY.get(p, Severity.LOW) for p in missing],
            key=lambda s: ['low','medium','high','critical'].index(s)
        ),
        message=f"{worker['name']} from {zone['zone_name']} is not wearing: {', '.join(missing)}.",
        should_alert=True,
        should_freeze=True,
    )

    attendance_manager.process_compliance_event(event)
    alert_system.dispatch(event)

    return jsonify({'success': True, 'event': event.__dict__})


# ── WebSocket Events ──────────────────────────────────────────────────────────
@socketio.on('connect')
def on_connect():
    print(f"[WS] Client connected: {request.sid}")
    emit('connected', {'message': 'PPE Monitoring System connected'})

@socketio.on('disconnect')
def on_disconnect():
    print(f"[WS] Client disconnected: {request.sid}")

@socketio.on('join_zone')
def on_join_zone(data):
    zone_id = data.get('zone_id')
    emit('joined_zone', {'zone_id': zone_id})


# ── Entry Point ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("\n[SERVER] Starting PPE Compliance Server on http://0.0.0.0:5000")
    socketio.run(app, host='0.0.0.0', port=5000, debug=False)
