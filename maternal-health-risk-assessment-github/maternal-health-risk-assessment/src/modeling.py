from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["age", "systolic_bp", "diastolic_bp", "blood_glucose", "body_temperature", "heart_rate"]
LABEL = "risk_level"
ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "risk_model.joblib"


def make_demo_data(rows=600, seed=42):
    """Make fabricated examples for software demonstration, not clinical use."""
    rng = np.random.default_rng(seed)
    age = rng.uniform(18, 42, rows)
    systolic = rng.normal(118, 17, rows).clip(85, 180)
    diastolic = rng.normal(76, 12, rows).clip(50, 120)
    glucose = rng.normal(6.2, 1.7, rows).clip(3.2, 15)
    temperature = rng.normal(36.8, 0.55, rows).clip(35, 40)
    heart_rate = rng.normal(82, 13, rows).clip(50, 135)

    # These arbitrary score bands only create learnable demo labels. They are not medical thresholds.
    score = ((age - 30) / 12 + (systolic - 120) / 35 + (diastolic - 80) / 25
             + (glucose - 6) / 3 + (temperature - 37) / 1.4 + (heart_rate - 85) / 25
             + rng.normal(0, 0.7, rows))
    risk = np.where(score > 1.8, "high", np.where(score > -0.3, "medium", "low"))
    return pd.DataFrame({
        "age": age.round(1), "systolic_bp": systolic.round(1), "diastolic_bp": diastolic.round(1),
        "blood_glucose": glucose.round(2), "body_temperature": temperature.round(2),
        "heart_rate": heart_rate.round(1), LABEL: risk,
    })


def build_model():
    base = [
        ("rf", RandomForestClassifier(n_estimators=120, min_samples_leaf=2, class_weight="balanced", random_state=42)),
        ("extra_trees", ExtraTreesClassifier(n_estimators=120, min_samples_leaf=2, class_weight="balanced", random_state=42)),
        ("gradient_boosting", GradientBoostingClassifier(random_state=42)),
    ]
    meta = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
    return StackingClassifier(estimators=base, final_estimator=meta, cv=5, stack_method="predict_proba")
