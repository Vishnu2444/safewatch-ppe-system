# 🦺 SafeWatch — PPE Compliance & Attendance Management System

A full-stack deep learning system using **YOLOv8** for real-time PPE detection,
**DeepFace** for worker identification, and an automated **attendance management system**.

---

## 🚀 Setup (after cloning)

### Step 1 — Create virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### Step 2 — Install dependencies

```bash
pip install -r backend/requirements.txt
```

### Step 3 — Download the PPE detection model

Download `best.pt` from HuggingFace:
```
https://huggingface.co/Tanishjain9/yolov8n-ppe-detection-6classes/resolve/main/best.pt
```

Rename it to `ppe_yolov8.pt` and place it here:
```
models/ppe_yolov8.pt
```

### Step 4 — Run the server

```bash
python backend/app.py
```

Open browser: `http://localhost:5000`

You will be prompted to **create an admin account** on first run.

---

## 📁 Project Structure

```
lol ppe/
├── backend/
│   ├── app.py                  # Flask API + WebSocket server
│   ├── database.py             # SQLite schema
│   ├── ppe_detector.py         # YOLOv8 PPE detection
│   ├── face_recognizer.py      # DeepFace worker identification
│   ├── compliance_engine.py    # PPE rule engine
│   ├── attendance_manager.py   # Attendance logic
│   ├── alert_system.py         # Email alerts
│   └── requirements.txt
├── frontend/
│   ├── login.html              # Admin login/register
│   ├── dashboard.html          # Main dashboard
│   ├── camera.html             # Live camera feed
│   └── setup.html              # Face registration + email config
├── models/
│   └── ppe_yolov8.pt           # ← Download separately (see Step 3)
└── data/                       # Auto-created on first run
```

---

## 🤖 YOLOv8 Model Classes

Your model detects: `Gloves`, `Vest`, `goggles`, `helmet`, `mask`, `safety_shoe`

---

## 📋 Attendance Logic

| Condition | Status |
|---|---|
| Worker detected + ALL PPE worn | ✅ Present |
| Worker detected + PPE missing | 🔒 Frozen |
| Worker not detected | ❌ Absent |

---

## ⚙️ Tech Stack

| Layer | Technology |
|---|---|
| PPE Detection | YOLOv8 (Ultralytics) |
| Face Recognition | DeepFace + Facenet |
| Backend | Flask + Flask-SocketIO |
| Database | SQLite3 |
| Frontend | HTML / CSS / JavaScript |

---

## 📧 Email Alerts (Optional)

Configure Gmail SMTP at `http://localhost:5000/setup` → Email Alerts tab.
Requires a Gmail App Password (not your login password).
See: https://myaccount.google.com/apppasswords

---

## 🔑 First Run

1. Open `http://localhost:5000`
2. Register an admin account
3. Add supervisors at `/setup` → Supervisors tab
4. Add workers at Dashboard → Workers
5. Enroll worker faces at `/setup` → Face Registration
6. Start live detection at `/camera`
