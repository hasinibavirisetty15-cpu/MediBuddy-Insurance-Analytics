"""Run the whole pipeline in order: prepare data -> analysis -> model.

Usage (from the project folder):   python src/run_all.py
"""
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
STEPS = ["01_prepare_data.py", "02_analysis.py", "03_model.py"]

for step in STEPS:
    print(f"\n===== Running {step} =====")
    result = subprocess.run([sys.executable, str(SRC / step)], cwd=SRC)
    if result.returncode != 0:
        sys.exit(f"{step} failed - see the error above.")
print("\nAll steps finished. See the outputs/ folder.")
