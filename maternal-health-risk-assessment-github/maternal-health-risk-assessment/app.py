from pathlib import Path

import pandas as pd
from flask import Flask, render_template, request
import joblib

from src.modeling import FEATURES, MODEL_PATH

app = Flask(__name__)
MODEL = None


def get_model():
    global MODEL
    if MODEL is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError("Model not found. Run: python train_model.py --generate-demo-data")
        MODEL = joblib.load(MODEL_PATH)
    return MODEL


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None
    values = {name: "" for name in FEATURES}

    if request.method == "POST":
        try:
            row = {}
            for name in FEATURES:
                raw = request.form.get(name, "").strip()
                values[name] = raw
                if not raw:
                    raise ValueError(f"Please enter a value for {name.replace('_', ' ')}.")
                row[name] = float(raw)
            prediction = get_model().predict(pd.DataFrame([row], columns=FEATURES))[0]
            result = str(prediction).title()
        except ValueError as exc:
            error = str(exc)
        except (FileNotFoundError, OSError) as exc:
            error = str(exc)

    return render_template("index.html", features=FEATURES, values=values, result=result, error=error)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
