#!/usr/bin/env python3
"""
run.py - Quick Start Script
Checks dependencies, initializes DB, and starts the server.
"""

import sys
import os
import subprocess

def check_python():
    if sys.version_info < (3, 10):
        print("❌ Python 3.10+ required")
        sys.exit(1)
    print(f"✓ Python {sys.version_info.major}.{sys.version_info.minor}")

def check_install():
    try:
        import flask
        print("✓ Flask installed")
    except ImportError:
        print("Installing backend dependencies...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r",
                               "backend/requirements.txt"])

def start_server():
    os.chdir("backend")
    print("\n" + "="*60)
    print("  Starting PPE Compliance Server")
    print("  Dashboard: http://localhost:5000")
    print("="*60 + "\n")
    os.execv(sys.executable, [sys.executable, "app.py"])

if __name__ == "__main__":
    check_python()
    check_install()
    start_server()
