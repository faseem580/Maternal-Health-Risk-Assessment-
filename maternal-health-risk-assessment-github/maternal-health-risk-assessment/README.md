# Maternal Health Risk Assessment (Educational Prototype)

A small Flask application that demonstrates a machine-learning workflow for classifying maternal-health records into **low**, **medium**, or **high** risk categories. It includes a reproducible synthetic-data generator, a training script, a stacked scikit-learn model, and a browser-based form.

> **Educational prototype only.** The included data is entirely synthetic, the model is not clinically validated, and predictions must never be used for diagnosis, triage, treatment, or any real care decision. Do not enter real patient or identifying information. A qualified clinical team must validate any real-world system using appropriate data, privacy controls, and prospective evaluation.

## Features

- Flask web interface for entering a single sample record
- Reproducible synthetic sample data for a local demonstration
- Stacked ensemble model using Random Forest, Extra Trees, and Gradient Boosting with a Logistic Regression meta-estimator
- Training script accepts a CSV using the documented feature and label columns
- Input checks and a visible prototype-use notice

## Run locally

Requires Python 3.10 or newer.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python train_model.py --generate-demo-data
python app.py
```

Open http://127.0.0.1:5000 in your browser. The demo CSV and model file are generated locally and are excluded from Git by `.gitignore`.

## Train with a CSV

Provide a CSV with these columns:

`age, systolic_bp, diastolic_bp, blood_glucose, body_temperature, heart_rate, risk_level`

`risk_level` must contain `low`, `medium`, or `high`. Measurements must use consistent units throughout the file. The app does not convert units or determine whether values are clinically appropriate.

```bash
python train_model.py --data path/to/your_dataset.csv
```

This writes `models/risk_model.joblib`. Keep private or sensitive datasets out of the repository. Use only data you are authorized to process, and review applicable ethics, consent, security, and privacy requirements before any research use.

## Model and evaluation notes

The training script uses a stratified train/test split and reports accuracy and a classification report for the supplied dataset. These are software demonstration metrics, not evidence of clinical safety or generalization. Synthetic-data metrics have no clinical meaning. A useful research evaluation would require a documented dataset, external validation, subgroup analysis, calibration, and clinical review. This MVP does not implement the presentation's proposed LSTM sequence model, SMOTE balancing, MySQL storage, authentication, or clinical workflow integrations.

## Repository layout

```text
app.py                 Flask application
train_model.py         Dataset generation and model training
src/modeling.py        Feature schema, synthetic demo data, model pipeline
templates/index.html   Single-record entry form
requirements.txt       Python dependencies
```

## License

MIT. See [LICENSE](LICENSE).
