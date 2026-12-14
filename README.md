# ChurnGuard AI — Customer Churn Prediction System

ChurnGuard AI is a full-stack machine learning web application built with **Flask**, **scikit-learn**, **Tailwind CSS**, and **SQLite** to predict customer churn for subscription-based businesses.

## Features

- **Dashboard (`/`)**: Live KPIs from saved SQLite predictions (total saved, likely to churn, likely to stay, average churn probability) and recent evaluations.
- **Predict Churn (`/predict`)**:
  - Interactive 19-field customer form with validation and live probability gauge.
  - **Manual Result Storage**: Save predictions to history *after* reviewing the result, with optional custom Customer IDs.
  - **Key Drivers & Actions**: Per-customer top risk drivers, protective factors, and retention recommendations derived from the Logistic Regression pipeline.
  - **Batch CSV Prediction**: Download a sample CSV template, score multiple customers at once, optionally save to history, and download the scored CSV.
- **Customer Analytics (`/analytics`)**: Live charts from saved SQLite predictions (churn distribution, contract type, probability deciles, tenure cohorts, and monthly charge tiers).
- **Prediction History (`/history`)**: Search by Customer ID, filter by prediction result, inspect full details in a modal, export history to CSV, or delete records.
- **Model Information (`/model`)**: Real holdout evaluation metrics (Accuracy, Precision, Recall, F1, ROC-AUC, and Confusion Matrix) dynamically recalculated at the active decision threshold.
- **Settings (`/settings`)**: Persistent decision threshold (`0.05`–`0.95`) and API endpoint configuration with one-click reset to model defaults.

## Tech Stack

- **Backend**: Python, Flask, Jinja2, SQLite
- **Machine Learning**: scikit-learn (`ColumnTransformer` + `LogisticRegression`), pandas, numpy, joblib
- **Frontend**: HTML5, Tailwind CSS, Vanilla JavaScript

## Project Structure

```text
customer-churn-prediction/
├── app.py                          # Flask application, routes, ML inference & SQLite logic
├── database.py                     # SQLite schema initializer (churn_predictions.db)
├── predict.py                      # Standalone CLI prediction script
├── customer_churn_model.pkl        # Trained scikit-learn pipeline & default threshold
├── requirements.txt                # Python dependencies
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── templates/
│   ├── DashboardOverview.html
│   ├── PredictChurn.html
│   ├── CustomerAnalytics.html
│   ├── PredictionHistory.html
│   ├── ModelInformation.html
│   └── Settings.html
└── tests/
    └── test_app.py                 # Automated unit & integration tests
```

## Local Setup & Running

1. **Create and activate a virtual environment**:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```
3. **Run the Flask application**:
   ```powershell
   python app.py
   ```
4. Open `http://127.0.0.1:5000` in your browser.

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
