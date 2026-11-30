"""Shared helpers for the MediBuddy charge-prediction model.

Kept in its own module (not inside a script) so that the saved model file can be
loaded from any script or notebook without errors.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RAW_FEATURES = ["age", "sex", "bmi", "children", "smoker", "region"]
TARGET = "charges in INR"

NUMERIC_RAW = ["age", "bmi", "children"]
NUMERIC_ENGINEERED = NUMERIC_RAW + [
    "obese", "smoker_x_obese", "smoker_x_bmi", "smoker_x_age", "age_squared",
]
CATEGORICAL = ["sex", "smoker", "region"]


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """Add features suggested by the exploratory analysis.

    - obese            : 1 if BMI >= 30 (WHO threshold)
    - smoker_x_obese   : smoker AND obese (the costliest group in the EDA)
    - smoker_x_bmi     : BMI only matters strongly for smokers
    - smoker_x_age     : the age effect differs for smokers
    - age_squared      : allows a curved age effect
    """
    X = X.copy()
    smoker = (X["smoker"] == "yes").astype(int)
    X["obese"] = (X["bmi"] >= 30).astype(int)
    X["smoker_x_obese"] = smoker * X["obese"]
    X["smoker_x_bmi"] = smoker * X["bmi"]
    X["smoker_x_age"] = smoker * X["age"]
    X["age_squared"] = X["age"] ** 2
    return X


def build_pipeline(estimator, engineered=True, scale=False):
    """raw columns -> (optional extra features) -> encode/scale -> model."""
    numeric = NUMERIC_ENGINEERED if engineered else NUMERIC_RAW
    prep = ColumnTransformer(
        [
            ("num", StandardScaler() if scale else "passthrough", numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )
    steps = []
    if engineered:
        steps.append(("features", FunctionTransformer(add_features, validate=False)))
    steps += [("prep", prep), ("model", estimator)]
    return Pipeline(steps)
