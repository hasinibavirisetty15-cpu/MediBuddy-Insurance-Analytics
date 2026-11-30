"""Load the saved model and predict the charge for example customers.

Usage (from the project folder):   python src/predict_example.py
"""
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import medibuddy_features  # noqa: E402,F401  (needed so the saved model can be loaded)

model = joblib.load(ROOT / "outputs" / "models" / "best_model.joblib")

customers = pd.DataFrame(
    [
        {"age": 25, "sex": "female", "bmi": 22.0, "children": 0, "smoker": "no", "region": "southwest"},
        {"age": 45, "sex": "male", "bmi": 31.5, "children": 2, "smoker": "no", "region": "southeast"},
        {"age": 45, "sex": "male", "bmi": 31.5, "children": 2, "smoker": "yes", "region": "southeast"},
        {"age": 60, "sex": "female", "bmi": 35.0, "children": 1, "smoker": "yes", "region": "northeast"},
    ]
)
customers["predicted charge (INR)"] = model.predict(customers).round(0)
print(customers.to_string(index=False))
