import csv
import io
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, Response, jsonify, render_template, request
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "customer_churn_model.pkl"
SETTINGS_PATH = BASE_DIR / "settings.json"
DATABASE_PATH = BASE_DIR / "churn_predictions.db"
DATASET_PATH = BASE_DIR / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def get_db_connection():
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    return conn


app = Flask(__name__)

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
    model_name = str(artifact.get("model_name", "Logistic Regression"))
    DEFAULT_THRESHOLD = float(artifact.get("threshold", 0.56))
    if model is None:
        raise ValueError("Could not find a fitted model with predict_proba() inside customer_churn_model.pkl.")
else:
    model = artifact
    model_name = "Logistic Regression"
    DEFAULT_THRESHOLD = 0.56

DEFAULT_API_ENDPOINT = "/api/predict"
_EVAL_CACHE = None


def get_active_settings():
    """Return persisted application settings merged with defaults."""
    config = {
        "api_endpoint": DEFAULT_API_ENDPOINT,
        "threshold": DEFAULT_THRESHOLD,
    }
    if SETTINGS_PATH.exists():
        try:
            with open(SETTINGS_PATH, "r", encoding="utf-8") as file:
                saved = json.load(file)
            endpoint = str(saved.get("api_endpoint", DEFAULT_API_ENDPOINT)).strip()
            if endpoint.startswith("/") and not endpoint.startswith("//"):
                config["api_endpoint"] = endpoint
            if "threshold" in saved:
                t_val = float(saved["threshold"])
                if 0.05 <= t_val <= 0.95:
                    config["threshold"] = round(t_val, 2)
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass
    return config


def explain_prediction(customer_df, row):
    """Compute top churn risk/protective drivers from the LogisticRegression pipeline and retention tips."""
    drivers = {"risk": [], "protective": []}
    try:
        preprocessor = model.named_steps.get("preprocessor")
        classifier = model.named_steps.get("classifier")
        if preprocessor is not None and classifier is not None and hasattr(classifier, "coef_"):
            feature_names = preprocessor.get_feature_names_out()
            transformed = preprocessor.transform(customer_df)
            vec = transformed.toarray()[0] if hasattr(transformed, "toarray") else transformed[0]
            coefs = classifier.coef_[0]

            label_map = {
                "SeniorCitizen": f"Senior Citizen ({'Yes' if row.get('SeniorCitizen') == 1 else 'No'})",
                "tenure": f"Tenure ({int(row.get('tenure', 0))} mo)",
                "MonthlyCharges": f"Monthly Charges (${float(row.get('MonthlyCharges', 0)):.2f})",
                "TotalCharges": f"Total Charges (${float(row.get('TotalCharges', 0)):.2f})",
            }

            items = []
            for name, val, coef in zip(feature_names, vec, coefs):
                if abs(val) < 1e-9:
                    continue
                contrib = float(val * coef)
                if name.startswith("num__"):
                    raw_col = name[5:]
                    display = label_map.get(raw_col, raw_col)
                elif name.startswith("cat__"):
                    raw_rest = name[5:]
                    col, _, category = raw_rest.partition("_")
                    display = f"{col}: {category}"
                else:
                    display = name
                items.append({"feature": display, "impact": round(contrib, 3)})

            risk = sorted([d for d in items if d["impact"] > 0], key=lambda x: x["impact"], reverse=True)[:3]
            protective = sorted([d for d in items if d["impact"] < 0], key=lambda x: x["impact"])[:2]
            drivers = {"risk": risk, "protective": protective}
    except Exception:
        pass

    recommendations = []
    if row.get("Contract") == "Month-to-month":
        recommendations.append("Offer a 1-year or 2-year contract upgrade with a loyalty discount.")
    if row.get("InternetService") == "Fiber optic" and (
        row.get("OnlineSecurity") == "No" or row.get("TechSupport") == "No"
    ):
        recommendations.append("Bundle Online Security or Tech Support at a promotional rate.")
    if row.get("PaymentMethod") == "Electronic check":
        recommendations.append("Encourage switching to automatic bank transfer or credit card billing.")
    if float(row.get("tenure", 0)) < 12:
        recommendations.append("Schedule a proactive onboarding check-in to improve early retention.")
    if not recommendations:
        recommendations.append("Customer profile is stable; maintain regular engagement and loyalty rewards.")

    return drivers, recommendations


def compute_model_metrics(active_threshold):
    """Evaluate the loaded pipeline on the 20% stratified holdout split at active_threshold."""
    global _EVAL_CACHE
    if _EVAL_CACHE is None:
        if not DATASET_PATH.exists():
            return None
        df = pd.read_csv(DATASET_PATH)
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df = df.dropna(subset=["TotalCharges"]).copy()
        X = df.drop(columns=["customerID", "Churn"], errors="ignore")
        y = (df["Churn"] == "Yes").astype(int)
        _, X_test, _, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        probs = model.predict_proba(X_test)[:, 1]
        _EVAL_CACHE = (y_test, probs)

    y_test, probs = _EVAL_CACHE
    preds = (probs >= active_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
    return {
        "n_test": int(len(y_test)),
        "accuracy": float(accuracy_score(y_test, preds)) * 100.0,
        "precision": float(precision_score(y_test, preds, zero_division=0)) * 100.0,
        "recall": float(recall_score(y_test, preds, zero_division=0)) * 100.0,
        "f1": float(f1_score(y_test, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probs)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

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

def init_db():
    with sqlite3.connect(DATABASE_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                customer_id TEXT UNIQUE NOT NULL,
                prediction_date TEXT NOT NULL,
                customer_data TEXT NOT NULL,
                probability REAL NOT NULL,
                prediction_result TEXT NOT NULL,
                threshold REAL NOT NULL
            )
        """)

init_db()

def save_prediction_record(row, probability, prediction, threshold_val, custom_customer_id=None):
    """Persist a churn prediction into prediction_history and return the customer_id."""
    cleaned_id = (custom_customer_id or "").strip()
    with get_db_connection() as conn:
        if cleaned_id:
            existing = conn.execute(
                "SELECT 1 FROM prediction_history WHERE customer_id = ?",
                (cleaned_id,)
            ).fetchone()
            if existing:
                raise ValueError(f"Customer ID '{cleaned_id}' already exists in history.")

        cursor = conn.execute("""
            INSERT INTO prediction_history (
                customer_id,
                prediction_date,
                customer_data,
                probability,
                prediction_result,
                threshold
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            cleaned_id or f"TEMP-{uuid.uuid4().hex}",
            datetime.now(timezone.utc).isoformat(),
            json.dumps(row),
            float(probability),
            "Likely to Churn" if int(prediction) == 1 else "Likely to Stay",
            float(threshold_val),
        ))

        record_id = cursor.lastrowid
        customer_id = cleaned_id or f"CUST-{1000 + record_id}"

        if not cleaned_id:
            conn.execute("""
                UPDATE prediction_history
                SET customer_id = ?
                WHERE id = ?
            """, (customer_id, record_id))

        conn.commit()
        return customer_id

@app.get("/")
def dashboard():
    with get_db_connection() as conn:
        stats = conn.execute("""
            SELECT
                COUNT(*) AS total_predictions,
                COALESCE(SUM(CASE WHEN prediction_result = 'Likely to Churn' THEN 1 ELSE 0 END), 0) AS likely_churn,
                COALESCE(SUM(CASE WHEN prediction_result = 'Likely to Stay' THEN 1 ELSE 0 END), 0) AS likely_stay,
                COALESCE(AVG(probability), 0.0) AS avg_probability
            FROM prediction_history
        """).fetchone()

        recent_rows = conn.execute("""
            SELECT *
            FROM prediction_history
            ORDER BY id DESC
            LIMIT 5
        """).fetchall()

    total_predictions = int(stats["total_predictions"])
    likely_churn = int(stats["likely_churn"])
    likely_stay = int(stats["likely_stay"])
    avg_probability = float(stats["avg_probability"]) * 100.0
    churn_share = (likely_churn / total_predictions * 100.0) if total_predictions else 0.0
    stay_share = (likely_stay / total_predictions * 100.0) if total_predictions else 0.0

    recent_records = []
    for row in recent_rows:
        item = dict(row)
        item["customer"] = json.loads(item["customer_data"])
        recent_records.append(item)

    active_threshold = get_active_settings()["threshold"]

    return render_template(
        "DashboardOverview.html",
        total_predictions=total_predictions,
        likely_churn=likely_churn,
        likely_stay=likely_stay,
        avg_probability=avg_probability,
        churn_share=churn_share,
        stay_share=stay_share,
        recent_records=recent_records,
        model_name=model_name,
        threshold=active_threshold,
    )

@app.get("/predict")
def predict_page():
    cfg = get_active_settings()
    return render_template(
        "PredictChurn.html",
        api_endpoint=cfg["api_endpoint"],
        threshold=cfg["threshold"],
    )

@app.get("/analytics")
def analytics():
    with get_db_connection() as conn:
        rows = conn.execute("""
            SELECT probability, prediction_result, customer_data
            FROM prediction_history
        """).fetchall()

    total = len(rows)
    churned = sum(1 for r in rows if r["prediction_result"] == "Likely to Churn")
    retained = total - churned
    churn_rate = (churned / total * 100.0) if total else 0.0
    stay_rate = (retained / total * 100.0) if total else 0.0

    circumference = 376.99
    retained_dash = circumference * (stay_rate / 100.0)
    churn_dash = circumference - retained_dash

    # Helper to compute churn rate per bucket
    def bucket_stats(items, predicate):
        subset = [r for r in items if predicate(r)]
        count = len(subset)
        if count == 0:
            return {"count": 0, "rate": 0.0}
        c = sum(1 for r in subset if r["prediction_result"] == "Likely to Churn")
        return {"count": count, "rate": c / count * 100.0}

    parsed_rows = []
    for r in rows:
        parsed_rows.append({
            "probability": float(r["probability"]),
            "prediction_result": r["prediction_result"],
            "customer": json.loads(r["customer_data"]),
        })

    contract_stats = [
        ("Month-to-month", "bg-light-error", "text-light-error",
         bucket_stats(parsed_rows, lambda r: r["customer"].get("Contract") == "Month-to-month")),
        ("One year", "bg-light-primary-container", "text-light-primary",
         bucket_stats(parsed_rows, lambda r: r["customer"].get("Contract") == "One year")),
        ("Two year", "bg-success", "text-success",
         bucket_stats(parsed_rows, lambda r: r["customer"].get("Contract") == "Two year")),
    ]

    active_threshold = get_active_settings()["threshold"]

    # 10 probability decile buckets: [0.0-0.1), ..., [0.9-1.0]
    decile_counts = [0] * 10
    for r in parsed_rows:
        idx = min(int(r["probability"] * 10), 9)
        decile_counts[idx] += 1
    max_decile = max(decile_counts) if any(decile_counts) else 1
    decile_buckets = []
    for i, count in enumerate(decile_counts):
        upper = (i + 1) / 10.0
        height_pct = (count / max_decile * 100.0) if count else 4.0
        if upper >= active_threshold + 0.14:
            bar_cls, text_cls = "bg-light-error", "text-light-error"
        elif upper >= active_threshold:
            bar_cls, text_cls = "bg-warning", "text-warning"
        else:
            bar_cls, text_cls = "bg-light-primary-container", "text-light-on-surface-variant"
        decile_buckets.append({
            "label": f"{upper:.1f}",
            "count": count,
            "height": round(height_pct, 1),
            "bar_cls": bar_cls,
            "text_cls": text_cls,
        })

    tenure_stats = [
        ("0–12 months", "bg-light-error", "text-light-error",
         bucket_stats(parsed_rows, lambda r: float(r["customer"].get("tenure", 0)) <= 12)),
        ("13–24 months", "bg-warning", "text-warning",
         bucket_stats(parsed_rows, lambda r: 12 < float(r["customer"].get("tenure", 0)) <= 24)),
        ("25–48 months", "bg-light-primary-container", "text-light-primary",
         bucket_stats(parsed_rows, lambda r: 24 < float(r["customer"].get("tenure", 0)) <= 48)),
        ("49–72 months", "bg-success", "text-success",
         bucket_stats(parsed_rows, lambda r: float(r["customer"].get("tenure", 0)) > 48)),
    ]

    charges_stats = [
        ("$0–$45 / mo", "bg-success", "text-success",
         bucket_stats(parsed_rows, lambda r: float(r["customer"].get("MonthlyCharges", 0)) <= 45)),
        ("$46–$70 / mo", "bg-light-primary-container", "text-light-primary",
         bucket_stats(parsed_rows, lambda r: 45 < float(r["customer"].get("MonthlyCharges", 0)) <= 70)),
        ("$71–$95 / mo", "bg-warning", "text-warning",
         bucket_stats(parsed_rows, lambda r: 70 < float(r["customer"].get("MonthlyCharges", 0)) <= 95)),
        ("$96+ / mo", "bg-light-error", "text-light-error",
         bucket_stats(parsed_rows, lambda r: float(r["customer"].get("MonthlyCharges", 0)) > 95)),
    ]

    return render_template(
        "CustomerAnalytics.html",
        total=total,
        retained=retained,
        churned=churned,
        churn_rate=churn_rate,
        stay_rate=stay_rate,
        retained_dash=round(retained_dash, 2),
        churn_dash=round(churn_dash, 2),
        contract_stats=contract_stats,
        decile_buckets=decile_buckets,
        tenure_stats=tenure_stats,
        charges_stats=charges_stats,
        threshold=active_threshold,
    )

@app.get("/history")
def history():
    with sqlite3.connect(DATABASE_PATH) as conn:
        conn.row_factory = sqlite3.Row
        records = conn.execute("""
            SELECT *
            FROM prediction_history
            ORDER BY id DESC
        """).fetchall()

    history_records = []
    for record in records:
        item = dict(record)
        item["customer"] = json.loads(item["customer_data"])
        history_records.append(item)

    return render_template(
        "PredictionHistory.html",
        records=history_records
    )

@app.get("/model")
def model_information():
    active_threshold = get_active_settings()["threshold"]
    metrics = compute_model_metrics(active_threshold)
    return render_template(
        "ModelInformation.html",
        model_name=model_name,
        threshold=active_threshold,
        default_threshold=DEFAULT_THRESHOLD,
        metrics=metrics,
    )

@app.route("/settings", methods=["GET", "POST"])
def settings():
    cfg = get_active_settings()
    api_endpoint = cfg["api_endpoint"]
    active_threshold = cfg["threshold"]
    message = ""
    error_message = ""

    if request.method == "POST":
        if request.form.get("action") == "reset":
            api_endpoint = DEFAULT_API_ENDPOINT
            active_threshold = DEFAULT_THRESHOLD
            with open(SETTINGS_PATH, "w", encoding="utf-8") as file:
                json.dump(
                    {"api_endpoint": api_endpoint, "threshold": active_threshold},
                    file,
                    indent=4,
                )
            message = "Settings reset to model defaults."
        else:
            new_endpoint = request.form.get("api_endpoint", "").strip()
            raw_threshold = request.form.get("threshold", str(active_threshold)).strip()

            try:
                parsed_threshold = round(float(raw_threshold), 2)
            except ValueError:
                parsed_threshold = -1.0

            if not new_endpoint.startswith("/") or new_endpoint.startswith("//"):
                error_message = "Please enter a valid local API endpoint (e.g. /api/predict)."
            elif not (0.05 <= parsed_threshold <= 0.95):
                error_message = "Decision threshold must be between 0.05 and 0.95."
            else:
                api_endpoint = new_endpoint
                active_threshold = parsed_threshold

                with open(SETTINGS_PATH, "w", encoding="utf-8") as file:
                    json.dump(
                        {"api_endpoint": api_endpoint, "threshold": active_threshold},
                        file,
                        indent=4,
                    )

                message = "Configuration saved successfully!"

    return render_template(
        "Settings.html",
        api_endpoint=api_endpoint,
        model_filename=MODEL_PATH.name,
        threshold=f"{active_threshold:.2f}",
        default_threshold=f"{DEFAULT_THRESHOLD:.2f}",
        message=message,
        error_message=error_message,
    )

@app.post("/api/predict")
def api_predict():
    try:
        submitted = request.get_json(silent=True) or request.form.to_dict()

        # Check required fields
        missing = [key for key in FIELD_MAP if key not in submitted or str(submitted[key]).strip() == ""]

        if missing:
            return jsonify({
                "error": "Missing fields: " + ", ".join(missing)
            }), 400

        row = {}

        for html_name, model_name in FIELD_MAP.items():
            value = submitted[html_name]

            if html_name == "seniorCitizen":
                row[model_name] = (
                    1 if str(value).strip().lower()
                    in ("yes", "1", "true") else 0
                )

            elif html_name in (
                "tenure", "monthlyCharges", "totalCharges"
            ):
                row[model_name] = float(value)

            else:
                row[model_name] = str(value).strip()

        # Validate input
        if not 0 <= row["tenure"] <= 72:
            return jsonify({
                "error": "Tenure must be between 0 and 72 months."
            }), 400

        if (
            row["MonthlyCharges"] < 0
            or row["TotalCharges"] < 0
        ):
            return jsonify({
                "error": "Charges cannot be negative."
            }), 400

        # Generate prediction
        active_threshold = get_active_settings()["threshold"]
        customer = pd.DataFrame([row])

        probability = float(
            model.predict_proba(customer)[0][1]
        )

        prediction = int(probability >= active_threshold)

        label = (
            "Likely to Churn"
            if prediction == 1
            else "Likely to Stay"
        )

        # Check user's save preference
        should_save = (
            str(submitted.get("save_prediction", "")).lower()
            in ("yes", "true", "1", "on")
        )

        saved_customer_id = None
        if should_save:
            saved_customer_id = save_prediction_record(row, probability, prediction, active_threshold)

        drivers, recommendations = explain_prediction(customer, row)

        return jsonify({
            "probability": probability,
            "prediction": prediction,
            "label": label,
            "threshold": active_threshold,
            "saved": should_save,
            "customer_id": saved_customer_id,
            "customer_data": row,
            "drivers": drivers,
            "recommendations": recommendations,
        })

    except Exception as exc:
        app.logger.exception("Prediction error")

        return jsonify({
            "error": f"Could not generate prediction: {exc}"
        }), 500


@app.post("/api/save_prediction")
def api_save_prediction():
    """Manually store a previously computed prediction result in prediction_history."""
    try:
        payload = request.get_json(silent=True) or {}
        customer_data = payload.get("customer_data")
        probability = payload.get("probability")
        prediction = payload.get("prediction")
        threshold_val = payload.get("threshold", get_active_settings()["threshold"])
        custom_customer_id = payload.get("customer_id")

        if not isinstance(customer_data, dict) or not customer_data:
            return jsonify({"error": "Missing or invalid customer_data."}), 400
        if probability is None or prediction is None:
            return jsonify({"error": "Missing prediction probability or classification."}), 400

        saved_id = save_prediction_record(
            customer_data,
            float(probability),
            int(prediction),
            float(threshold_val),
            custom_customer_id=custom_customer_id,
        )

        return jsonify({
            "status": "saved",
            "customer_id": saved_id,
            "message": f"Prediction saved to history as {saved_id}."
        }), 201

    except ValueError as exc:
        return jsonify({"error": str(exc)}), 409
    except Exception as exc:
        app.logger.exception("Manual save error")
        return jsonify({"error": f"Could not save prediction: {exc}"}), 500


@app.get("/api/export_history")
def api_export_history():
    """Export all saved predictions in prediction_history as a downloadable CSV."""
    with get_db_connection() as conn:
        rows = conn.execute("""
            SELECT customer_id, prediction_date, probability, prediction_result, threshold, customer_data
            FROM prediction_history
            ORDER BY id DESC
        """).fetchall()

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "Customer ID",
        "Prediction Date",
        "Churn Probability (%)",
        "Prediction Result",
        "Threshold",
        "Contract",
        "Tenure (mo)",
        "Monthly Charges",
        "Total Charges",
        "Internet Service",
        "Payment Method",
    ])
    for r in rows:
        cust = json.loads(r["customer_data"])
        writer.writerow([
            r["customer_id"],
            r["prediction_date"][:19].replace("T", " "),
            f"{float(r['probability']) * 100:.2f}",
            r["prediction_result"],
            f"{float(r['threshold']):.2f}",
            cust.get("Contract", ""),
            cust.get("tenure", ""),
            cust.get("MonthlyCharges", ""),
            cust.get("TotalCharges", ""),
            cust.get("InternetService", ""),
            cust.get("PaymentMethod", ""),
        ])

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=churnguard_prediction_history.csv"},
    )


@app.delete("/api/history/<customer_id>")
def api_delete_history(customer_id):
    """Delete a saved prediction record by customer_id."""
    with get_db_connection() as conn:
        cursor = conn.execute(
            "DELETE FROM prediction_history WHERE customer_id = ?",
            (customer_id,),
        )
        conn.commit()
    if cursor.rowcount == 0:
        return jsonify({"error": f"Record '{customer_id}' not found."}), 404
    return jsonify({"status": "deleted", "customer_id": customer_id})


@app.get("/api/batch_template")
def api_batch_template():
    """Download a sample CSV template for Batch CSV Prediction."""
    columns = ["customerID"] + CATEGORICAL_FIELDS + NUMERIC_FIELDS
    sample_rows = [
        [
            "CUST-SAMPLE-1", "Female", "No", "No", "Yes", "No", "Fiber optic",
            "No", "No", "No", "No", "Yes", "Yes", "Month-to-month", "Yes",
            "Electronic check", 0, 4, 89.50, 358.00,
        ],
        [
            "CUST-SAMPLE-2", "Male", "Yes", "Yes", "Yes", "Yes", "DSL",
            "Yes", "Yes", "Yes", "Yes", "No", "No", "Two year", "No",
            "Bank transfer (automatic)", 0, 48, 65.20, 3129.60,
        ],
    ]
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(columns)
    writer.writerows(sample_rows)
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=churnguard_batch_template.csv"},
    )


@app.post("/api/predict_batch")
def api_predict_batch():
    """Score a CSV of customers in batch and optionally save results to prediction_history."""
    try:
        uploaded = request.files.get("file")
        if not uploaded or not uploaded.filename:
            return jsonify({"error": "Please select a CSV file to upload."}), 400

        df = pd.read_csv(uploaded)
        if df.empty:
            return jsonify({"error": "The uploaded CSV file is empty."}), 400

        required_cols = CATEGORICAL_FIELDS + NUMERIC_FIELDS
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            return jsonify({
                "error": "CSV is missing required columns: " + ", ".join(missing_cols)
            }), 400

        work_df = df[required_cols].copy()
        for num_col in NUMERIC_FIELDS:
            work_df[num_col] = pd.to_numeric(work_df[num_col], errors="coerce").fillna(0.0)
        for cat_col in CATEGORICAL_FIELDS:
            work_df[cat_col] = work_df[cat_col].astype(str).str.strip()

        active_threshold = get_active_settings()["threshold"]
        probs = model.predict_proba(work_df)[:, 1]
        preds = (probs >= active_threshold).astype(int)

        should_save = str(request.form.get("save_batch", "")).lower() in ("yes", "true", "1", "on")
        saved_count = 0
        results = []

        for idx in range(len(work_df)):
            row_dict = {}
            for col in required_cols:
                val = work_df.iloc[idx][col]
                row_dict[col] = int(val) if col == "SeniorCitizen" else (float(val) if col in NUMERIC_FIELDS else str(val))

            prob = float(probs[idx])
            pred = int(preds[idx])
            label = "Likely to Churn" if pred == 1 else "Likely to Stay"

            raw_id = ""
            if "customerID" in df.columns:
                candidate_id = str(df.iloc[idx]["customerID"]).strip()
                if candidate_id and candidate_id.lower() != "nan":
                    raw_id = candidate_id

            assigned_id = raw_id or f"Row-{idx + 1}"
            if should_save:
                try:
                    assigned_id = save_prediction_record(
                        row_dict, prob, pred, active_threshold, custom_customer_id=raw_id or None
                    )
                    saved_count += 1
                except ValueError:
                    # If custom ID already exists, fall back to auto-generated ID
                    assigned_id = save_prediction_record(
                        row_dict, prob, pred, active_threshold, custom_customer_id=None
                    )
                    saved_count += 1

            results.append({
                "customer_id": assigned_id,
                "contract": row_dict["Contract"],
                "tenure": row_dict["tenure"],
                "monthly_charges": row_dict["MonthlyCharges"],
                "probability": round(prob * 100, 2),
                "prediction": pred,
                "label": label,
            })

        churn_count = sum(1 for r in results if r["prediction"] == 1)
        stay_count = len(results) - churn_count

        return jsonify({
            "total": len(results),
            "churn_count": churn_count,
            "stay_count": stay_count,
            "threshold": active_threshold,
            "saved_count": saved_count,
            "results": results,
        })

    except Exception as exc:
        app.logger.exception("Batch prediction error")
        return jsonify({"error": f"Could not process CSV batch: {exc}"}), 500

if __name__ == "__main__":
    app.run(debug=True)