"""
fix_supervisors.py
Run this ONCE from your project root to permanently delete the
seeded supervisors (SUP001, SUP002) from the existing database.

    python fix_supervisors.py
"""
import sqlite3, os, sys

DB = os.path.join(os.path.dirname(__file__), 'data', 'ppe_attendance.db')

if not os.path.exists(DB):
    print("Database not found at:", DB)
    print("Start the server first (python backend/app.py), then run this script.")
    sys.exit(1)

conn = sqlite3.connect(DB)

rows = conn.execute("SELECT supervisor_id, name, email FROM supervisors").fetchall()
print(f"\nCurrent supervisors in database ({len(rows)} total):")
for r in rows:
    print(f"  {r[0]}  |  {r[1]}  |  {r[2]}")

conn.execute("""
    DELETE FROM supervisors
    WHERE supervisor_id IN ('SUP001','SUP002')
       OR email IN ('rajesh.kumar@factory.com','priya.sharma@factory.com')
""")
deleted = conn.total_changes
conn.commit()

conn.execute("""
    UPDATE workers SET supervisor_id = NULL
    WHERE supervisor_id IN ('SUP001','SUP002')
""")
conn.commit()
conn.close()

print(f"\n[OK] Deleted {deleted} seeded supervisor(s).")
print("[OK] Cleared old supervisor references from workers.")
print("\nRestart the server:  python backend/app.py")
print("Add supervisors at:  http://<your-ip>:5000/setup  > Supervisors tab\n")
