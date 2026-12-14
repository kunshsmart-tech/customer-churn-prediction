import json
import sqlite3
import secrets
from datetime import datetime
from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "customer_churn_model.pkl"
SETTINGS_PATH = BASE_DIR / "settings.json"
DATABASE_PATH = BASE_DIR / "churnguard.db"

def initialize_database():
    conn = sqlite3.connect(DATABASE_PATH)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            customer_id TEXT UNIQUE NOT NULL,
            created_at TEXT NOT NULL,
            probability REAL NOT NULL,
            prediction INTEGER NOT NULL,
            label TEXT NOT NULL,
            contract TEXT,
            tenure REAL,
            monthly_charges REAL,
            total_charges REAL,
            threshold REAL,
            customer_data TEXT
        )
    """)

    conn.commit()
    conn.close()

app = Flask(__name__)

initialize_database()

# Load the trained model once when the server starts.
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}. Copy customer_churn_model.pkl into this folder."
    )
artifact = joblib.load(MODEL_PATH)

# Support either a plain sklearn pipeline or a dictionary saved with metadata.
if isinstance(artifact, dict):
    model = None
    for key in ("pipeline", "model", "best_model", "best_pipeline", "best_estimator"):
        candidate = artifact.get(key)
        if candidate is not None and hasattr(candidate, "predict_proba"):
            model = candidate
            break
    # As a fallback, find a fitted estimator stored under another dictionary key.
    if model is None:
        for candidate in artifact.values():
            if hasattr(candidate, "predict_proba"):
                model = candidate
                break
    threshold = float(artifact.get("threshold", 0.56))
    if model is None:
        raise ValueError("Could not find a fitted model with predict_proba() inside customer_churn_model.pkl.")
else:
    model = artifact
    threshold = 0.56

# HTML form names are converted to the exact Telco dataset column names.
FIELD_MAP = {
    "gender": "gender",
    "seniorCitizen": "SeniorCitizen",
    "partner": "Partner",
    "dependents": "Dependents",
    "tenure": "tenure",
    "phoneService": "PhoneService",
    "multipleLines": "MultipleLines",
    "internetService": "InternetService",
    "onlineSecurity": "OnlineSecurity",
    "onlineBackup": "OnlineBackup",
    "deviceProtection": "DeviceProtection",
    "techSupport": "TechSupport",
    "streamingTV": "StreamingTV",
    "streamingMovies": "StreamingMovies",
    "contract": "Contract",
    "paperlessBilling": "PaperlessBilling",
    "paymentMethod": "PaymentMethod",
    "monthlyCharges": "MonthlyCharges",
    "totalCharges": "TotalCharges",
}

CATEGORICAL_FIELDS = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
NUMERIC_FIELDS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]

@app.get("/")
def dashboard():
    return render_template("DashboardOverview.html")

@app.get("/predict")
def predict_page():
    return render_template("PredictChurn.html")

@app.get("/analytics")
def analytics():
    return render_template("CustomerAnalytics.html")

@app.get("/history")
def history():
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row

    predictions = conn.execute("""
        SELECT *
        FROM predictions
        ORDER BY id DESC
    """).fetchall()

    conn.close()

    return render_template(
        "PredictionHistory.html",
        predictions=predictions
    )

@app.get("/model")
def model_information():
    return render_template("ModelInformation.html")

@app.route("/settings", methods=["GET", "POST"])
def settings():
    api_endpoint = "/api/predict"
    message = ""

    if SETTINGS_PATH.exists():
        with open(SETTINGS_PATH, "r") as file:
            saved_settings = json.load(file)
            api_endpoint = saved_settings.get("api_endpoint", api_endpoint)

    if request.method == "POST":
        new_endpoint = request.form.get("api_endpoint", "").strip()

        if not new_endpoint.startswith("/") or new_endpoint.startswith("//"):
            message = "Please enter a valid local API endpoint."
        else:
            api_endpoint = new_endpoint

            with open(SETTINGS_PATH, "w") as file:
                json.dump(
                    {"api_endpoint": api_endpoint},
                    file,
                    indent=4
                )

            message = "Configuration saved successfully!"

    return render_template(
        "Settings.html",
        api_endpoint=api_endpoint,
        model_filename=MODEL_PATH.name,
        threshold=f"{threshold:.2f}",
        message=message
    )

@app.post("/api/predict")
def api_predict():
    try:
        submitted = request.get_json(silent=True) or request.form.to_dict()
        missing = [key for key in FIELD_MAP if key not in submitted or str(submitted[key]).strip() == ""]
        if missing:
            return jsonify({"error": "Missing fields: " + ", ".join(missing)}), 400

        row = {}
        for html_name, model_name in FIELD_MAP.items():
            value = submitted[html_name]
            if html_name == "seniorCitizen":
                row[model_name] = 1 if str(value).strip().lower() in ("yes", "1", "true") else 0
            elif html_name in ("tenure", "monthlyCharges", "totalCharges"):
                row[model_name] = float(value)
            else:
                row[model_name] = str(value).strip()

        if not 0 <= row["tenure"] <= 72:
            return jsonify({"error": "Tenure must be between 0 and 72 months."}), 400
        if row["MonthlyCharges"] < 0 or row["TotalCharges"] < 0:
            return jsonify({"error": "Charges cannot be negative."}), 400

        customer = pd.DataFrame([row])
        probability = float(model.predict_proba(customer)[0][1])
        prediction = int(probability >= threshold)

        label = "Likely to Churn" if prediction == 1 else "Likely to Stay"
        customer_id = f"CUST-{secrets.token_hex(4).upper()}"
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        conn = sqlite3.connect(DATABASE_PATH)

        try:
            conn.execute("""
                INSERT INTO predictions (
                    customer_id,
                    created_at,
                    probability,
                    prediction,
                    label,
                    contract,
                    tenure,
                    monthly_charges,
                    total_charges,
                    threshold,
                    customer_data
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                customer_id,
                created_at,
                probability,
                prediction,
                label,
                row["Contract"],
                row["tenure"],
                row["MonthlyCharges"],
                row["TotalCharges"],
                threshold,
                json.dumps(row)
            ))
            conn.commit()
        finally:
            conn.close()

        return jsonify({
            "customer_id": customer_id,
            "probability": probability,
            "prediction": prediction,
            "label": "Likely to Churn" if prediction == 1 else "Likely to Stay",
            "threshold": threshold,
        })
    except Exception as exc:
        app.logger.exception("Prediction error")
        return jsonify({"error": f"Could not generate prediction: {exc}"}), 500

if __name__ == "__main__":
    app.run(debug=True)