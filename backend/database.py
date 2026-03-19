"""
database.py - SQLite Database Setup & Models
PPE Compliance Attendance Management System
"""

import sqlite3
import os
import hashlib
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'ppe_attendance.db')


def get_connection():
    # timeout=30: wait up to 30s if DB locked by another thread
    conn = sqlite3.connect(DB_PATH, timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=30000")   # 30s busy wait
    conn.execute("PRAGMA synchronous=NORMAL")   # faster writes, still safe
    return conn


def init_db():
    """Initialize all database tables."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = get_connection()
    cur = conn.cursor()

    # ── Admin Table ───────────────────────────────────────────────────────────
    cur.execute("""
        CREATE TABLE IF NOT EXISTS admins (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            admin_id    TEXT    UNIQUE NOT NULL,
            name        TEXT    NOT NULL,
            password_hash TEXT  NOT NULL,
            created_at  TEXT    DEFAULT (datetime('now')),
            last_login  TEXT,
            is_active   INTEGER DEFAULT 1
        )
    """)

    # ── Workers Table ──────────────────────────────────────────────────────────
    cur.execute("""
        CREATE TABLE IF NOT EXISTS workers (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            worker_id   TEXT    UNIQUE NOT NULL,
            name        TEXT    NOT NULL,
            department  TEXT    NOT NULL,
            zone        TEXT    NOT NULL,
            role        TEXT    DEFAULT 'worker',
            supervisor_id TEXT,
            email       TEXT,
            phone       TEXT,
            face_encoded INTEGER DEFAULT 0,
            face_image_path TEXT,
            is_active   INTEGER DEFAULT 1,
            created_at  TEXT    DEFAULT (datetime('now'))
        )
    """)

    # ── Zones Table ────────────────────────────────────────────────────────────
    cur.execute("""
        CREATE TABLE IF NOT EXISTS zones (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            zone_id     TEXT    UNIQUE NOT NULL,
            zone_name   TEXT    NOT NULL,
            description TEXT,
            camera_url  TEXT,
            required_ppe TEXT   NOT NULL DEFAULT 'helmet,vest,gloves,boots',
            is_active   INTEGER DEFAULT 1
        )
    """)

    # ── Attendance Table ───────────────────────────────────────────────────────
    cur.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            worker_id       TEXT    NOT NULL,
            zone_id         TEXT    NOT NULL,
            date            TEXT    NOT NULL,
            check_in        TEXT,
            check_out       TEXT,
            status          TEXT    DEFAULT 'absent',
            ppe_compliant   INTEGER DEFAULT 0,
            violations      TEXT    DEFAULT '[]',
            frozen          INTEGER DEFAULT 0,
            frozen_reason   TEXT,
            total_hours     REAL    DEFAULT 0.0,
            last_updated    TEXT    DEFAULT (datetime('now')),
            UNIQUE(worker_id, zone_id, date)
        )
    """)

    # ── PPE Detections Table ───────────────────────────────────────────────────
    cur.execute("""
        CREATE TABLE IF NOT EXISTS ppe_detections (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            worker_id       TEXT,
            zone_id         TEXT    NOT NULL,
            timestamp       TEXT    DEFAULT (datetime('now')),
            detected_ppe    TEXT    NOT NULL DEFAULT '[]',
            missing_ppe     TEXT    NOT NULL DEFAULT '[]',
            confidence      REAL    DEFAULT 0.0,
            frame_path      TEXT,
            is_violation    INTEGER DEFAULT 0,
            alert_sent      INTEGER DEFAULT 0
        )
    """)

    # ── Alerts Table ──────────────────────────────────────────────────────────
    cur.execute("""
        CREATE TABLE IF NOT EXISTS alerts (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            worker_id   TEXT,
            zone_id     TEXT    NOT NULL,
            alert_type  TEXT    NOT NULL,
            message     TEXT    NOT NULL,
            severity    TEXT    DEFAULT 'warning',
            sent_to     TEXT,
            timestamp   TEXT    DEFAULT (datetime('now')),
            is_read     INTEGER DEFAULT 0,
            is_resolved INTEGER DEFAULT 0
        )
    """)

    # ── Supervisors Table ─────────────────────────────────────────────────────
    cur.execute("""
        CREATE TABLE IF NOT EXISTS supervisors (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            supervisor_id TEXT UNIQUE NOT NULL,
            name        TEXT    NOT NULL,
            email       TEXT    NOT NULL,
            phone       TEXT,
            zones       TEXT    DEFAULT '[]',
            is_active   INTEGER DEFAULT 1
        )
    """)

    # ── System Logs ───────────────────────────────────────────────────────────
    cur.execute("""
        CREATE TABLE IF NOT EXISTS system_logs (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            level       TEXT    NOT NULL,
            module      TEXT    NOT NULL,
            message     TEXT    NOT NULL,
            timestamp   TEXT    DEFAULT (datetime('now'))
        )
    """)

    conn.commit()

    # Always remove old factory-seeded supervisors on startup
    _remove_seeded_supervisors(cur, conn)

    _seed_demo_data(cur, conn)
    conn.close()
    print("[DB] Database initialized successfully.")


def _remove_seeded_supervisors(cur, conn):
    """
    Remove factory-demo supervisors that were auto-seeded in older versions.
    Runs on every startup — safe because it only targets known demo IDs/emails.
    User-added supervisors are NOT affected.
    """
    demo_ids    = ('SUP001', 'SUP002')
    demo_emails = ('rajesh.kumar@factory.com', 'priya.sharma@factory.com')
    try:
        # Delete by demo supervisor_id OR demo email (catches either form)
        cur.execute(
            "DELETE FROM supervisors WHERE supervisor_id IN (?,?) OR email IN (?,?)",
            (demo_ids[0], demo_ids[1], demo_emails[0], demo_emails[1])
        )
        deleted = cur.rowcount
        conn.commit()
        if deleted:
            print(f"[DB] Removed {deleted} factory-seeded supervisor(s) — add your own via Setup.")
    except Exception as e:
        print(f"[DB] Cleanup warning: {e}")


def _seed_demo_data(cur, conn):
    """Seed demo data for testing."""
    # Zones
    # PPE values must match CLASS_TO_PPE internal keys in ppe_detector.py
    # Your model detects: gloves, vest, goggles, helmet, mask, boots (safety_shoe)
    zones = [
        ('Z001', 'Welding Bay A',   'High-temperature welding operations', 'rtsp://cam1/stream', 'helmet,gloves,boots,vest'),
        ('Z002', 'Assembly Line B', 'General assembly and manufacturing',   'rtsp://cam2/stream', 'helmet,vest,boots'),
        ('Z003', 'Chemical Lab C',  'Chemical handling and processing',      'rtsp://cam3/stream', 'helmet,gloves,mask,boots,goggles'),
        ('Z004', 'Loading Dock D',  'Warehouse and loading operations',      'rtsp://cam4/stream', 'helmet,vest,boots'),
    ]
    for z in zones:
        cur.execute("""
            INSERT OR IGNORE INTO zones (zone_id, zone_name, description, camera_url, required_ppe)
            VALUES (?,?,?,?,?)
        """, z)

    # NOTE: No supervisor is seeded — add supervisors via Setup > Supervisors tab.
    # This ensures the supervisor list is always under user control.

    # Workers
    workers = [
        ('W001', 'Arun Selvam',    'Welding',   'Z001', 'worker', None, 'arun@factory.com'),
        ('W002', 'Meena Devi',     'Assembly',  'Z002', 'worker', None, 'meena@factory.com'),
        ('W003', 'Karthik Raj',    'Chemical',  'Z003', 'worker', None, 'karthik@factory.com'),
        ('W004', 'Lakshmi Priya',  'Welding',   'Z001', 'worker', None, 'lakshmi@factory.com'),
        ('W005', 'Senthil Kumar',  'Loading',   'Z004', 'worker', None, 'senthil@factory.com'),
        ('W006', 'Divya Nair',     'Assembly',  'Z002', 'worker', None, 'divya@factory.com'),
        ('W007', 'Vijay Anand',    'Chemical',  'Z003', 'worker', None, 'vijay@factory.com'),
        ('W008', 'Ravi Chandran',  'Loading',   'Z004', 'worker', None, 'ravi@factory.com'),
    ]
    for w in workers:
        cur.execute("""
            INSERT OR IGNORE INTO workers (worker_id, name, department, zone, role, supervisor_id, email)
            VALUES (?,?,?,?,?,?,?)
        """, w)

    conn.commit()


def log_system(level: str, module: str, message: str):
    try:
        conn = get_connection()
        conn.execute(
            "INSERT INTO system_logs (level, module, message) VALUES (?,?,?)",
            (level, module, message)
        )
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"[LOG ERROR] {e}")
