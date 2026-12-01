import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from src.modeling import FEATURES, LABEL, MODEL_PATH, ROOT, build_model, make_demo_data


def main():
    parser = argparse.ArgumentParser(description="Train the educational maternal-risk demo model.")
    parser.add_argument("--data", help="CSV file with documented feature columns and risk_level label")
    parser.add_argument("--generate-demo-data", action="store_true", help="Generate fabricated sample data")
    args = parser.parse_args()

    if args.generate_demo_data:
        data_path = ROOT / "data" / "demo_maternal_health.csv"
        data_path.parent.mkdir(parents=True, exist_ok=True)
        make_demo_data().to_csv(data_path, index=False)
        print(f"Wrote synthetic demonstration data to {data_path}")
    elif args.data:
        data_path = Path(args.data)
    else:
        parser.error("Choose --generate-demo-data or --data PATH")

    df = pd.read_csv(data_path)
    required = FEATURES + [LABEL]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise SystemExit("Missing required columns: " + ", ".join(missing))
    df = df[required].dropna()
    df[LABEL] = df[LABEL].astype(str).str.strip().str.lower()
    allowed = {"low", "medium", "high"}
    if not set(df[LABEL]).issubset(allowed):
        raise SystemExit("risk_level values must be low, medium, or high")
    if len(df) < 15 or df[LABEL].nunique() < 2:
        raise SystemExit("Provide at least 15 complete rows and at least two risk classes")

    x_train, x_test, y_train, y_test = train_test_split(
        df[FEATURES], df[LABEL], test_size=0.2, random_state=42, stratify=df[LABEL]
    )
    model = build_model()
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    print(f"Holdout accuracy (not clinical validation): {accuracy_score(y_test, predicted):.3f}")
    print(classification_report(y_test, predicted, zero_division=0))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
