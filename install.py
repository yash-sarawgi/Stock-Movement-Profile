#!/usr/bin/env python3
"""Run this once: python install.py"""
import subprocess, sys

packages = [
    "yfinance",
    "flask",
    "flask-cors",
    "pandas",
    "numpy",
    "scipy",
    "scikit-learn",
]

print("Installing QuantEdge dependencies...")
for pkg in packages:
    print(f"  Installing {pkg}...", end=" ", flush=True)
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", pkg, "--quiet"],
        capture_output=True
    )
    print("✓" if result.returncode == 0 else f"✗ {result.stderr.decode()[:80]}")

print("\nDone. Now run:  python server.py")
