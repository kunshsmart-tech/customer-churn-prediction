import numpy as np
import pandas as pd

# Load the CSV dataset
df = pd.read_csv(
    "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

# Display the first five customers
print("First five rows:")
print(df.head())

# Check the number of rows and columns
print("\nDataset shape:")
print(df.shape)

# Inspect column names and data types
print("\nDataset information:")
df.info()

# Count missing values
print("\nMissing values:")
print(df.isnull().sum())

# Count customers who churned and stayed
print("\nChurn distribution:")
print(df["Churn"].value_counts())

# Remove leading/trailing spaces and convert to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"].astype(str).str.strip(),
    errors="coerce"
)

# Check missing values again
print("\nMissing values after conversion:")
print(df.isnull().sum())

# Display customers whose TotalCharges are missing
print("\nRows with missing TotalCharges:")
print(df[df["TotalCharges"].isnull()][
    ["customerID", "tenure", "TotalCharges", "Churn"]
])

# Remove leading/trailing spaces and convert to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"].astype(str).str.strip(),
    errors="coerce"
)

# Check missing values again
print("\nMissing values after conversion:")
print(df.isnull().sum())

# Display customers whose TotalCharges are missing
print("\nRows with missing TotalCharges:")
print(df[df["TotalCharges"].isnull()][
    ["customerID", "tenure", "TotalCharges", "Churn"]
])

# Calculate churn percentage
churn_percentage = df["Churn"].value_counts(normalize=True) * 100

print("\nChurn percentage:")
print(churn_percentage.round(2))

# Examine churn by contract type
print("\nChurn by contract type:")
print(pd.crosstab(
    df["Contract"],
    df["Churn"],
    normalize="index"
).round(3) * 100)


# STEP 1: Clean the dataset

# Remove rows where TotalCharges is missing
df = df.dropna(subset=["TotalCharges"]).copy()

# Remove customerID because it is only an identifier
df = df.drop(columns=["customerID"])

# STEP 2: Separate input features and target

# X = information used to predict customer churn
X = df.drop(columns=["Churn"])

# y = the result we want to predict
y = df["Churn"]

# STEP 3: Check the prepared data

print("\nCleaned dataset shape:")
print(df.shape)

print("\nInput features shape:")
print(X.shape)

print("\nTarget shape:")
print(y.shape)

print("\nTarget distribution:")
print(y.value_counts())


# STEP 4: Split data into training, validation, and testing sets

from sklearn.model_selection import train_test_split

# First, reserve 20% for final testing
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Split the remaining 80% into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full,
    y_train_full,
    test_size=0.25,
    random_state=42,
    stratify=y_train_full
)

print("Training set:", X_train.shape)
print("Validation set:", X_val.shape)
print("Testing set:", X_test.shape)

print("\nTraining churn distribution:")
print(y_train.value_counts(normalize=True).round(3) * 100)

print("\nValidation churn distribution:")
print(y_val.value_counts(normalize=True).round(3) * 100)

print("\nTesting churn distribution:")
print(y_test.value_counts(normalize=True).round(3) * 100)


# STEP 5: Model training, cross-validation and threshold tuning

import numpy as np
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix
)

# The target is stored as Yes/No in the source dataset; use numeric labels
# for threshold-based predictions and the requested metric functions.
y_train = (y_train == "Yes").astype(int)
y_val = (y_val == "Yes").astype(int)
y_test = (y_test == "Yes").astype(int)

# STEP 6: Identify numerical and categorical columns

numeric_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "category"]
).columns.tolist()

# STEP 7: Create preprocessing pipeline

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# STEP 8: Define three machine learning models

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        random_state=42
    )
}

# STEP 9: Perform 5-fold stratified cross-validation

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "average_precision": "average_precision"
}

cv_results = []

for model_name, model in models.items():

    print(f"\nCross-validating {model_name}...")

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring
    )

    result = {"Model": model_name}

    for metric in scoring:
        mean_score = scores[f"test_{metric}"].mean()
        std_score = scores[f"test_{metric}"].std()

        result[metric] = mean_score
        print(
            f"{metric}: {mean_score:.3f} "
            f"(+/- {std_score:.3f})"
        )

    cv_results.append(result)

# Display cross-validation comparison

cv_table = pd.DataFrame(cv_results)

print("\n========== CROSS-VALIDATION COMPARISON ==========")
print(
    cv_table.sort_values(
        by="f1",
        ascending=False
    ).round(3).to_string(index=False)
)

# STEP 10: Select model with highest cross-validation F1

best_model_name = cv_table.loc[
    cv_table["f1"].idxmax(),
    "Model"
]

print("\nSelected model:", best_model_name)

best_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", models[best_model_name])
])

# Fit only on training data

best_pipeline.fit(X_train, y_train)

# STEP 11: Tune threshold using validation data

validation_probabilities = best_pipeline.predict_proba(X_val)[:, 1]

MAX_OUTREACH = 500

threshold_results = []

for threshold in np.arange(0.01, 1.00, 0.01):

    validation_predictions = (
        validation_probabilities >= threshold
    ).astype(int)

    customers_flagged = int(
        validation_predictions.sum()
    )

    if customers_flagged <= MAX_OUTREACH:

        precision = precision_score(
            y_val,
            validation_predictions,
            zero_division=0
        )

        recall = recall_score(
            y_val,
            validation_predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_val,
            validation_predictions,
            zero_division=0
        )

        threshold_results.append({
            "threshold": threshold,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "customers_flagged": customers_flagged
        })

if not threshold_results:
    raise ValueError(
        "No threshold satisfies the outreach limit."
    )

threshold_table = pd.DataFrame(threshold_results)

# Select highest F1; use precision as tie-breaker

best_threshold_row = threshold_table.sort_values(
    by=["f1", "precision"],
    ascending=[False, False]
).iloc[0]

best_threshold = best_threshold_row["threshold"]

print("\n========== THRESHOLD SELECTION ==========")
print(f"Selected threshold: {best_threshold:.2f}")
print(f"Validation precision: {best_threshold_row['precision']:.3f}")
print(f"Validation recall: {best_threshold_row['recall']:.3f}")
print(f"Validation F1-score: {best_threshold_row['f1']:.3f}")
print(f"Customers flagged: {int(best_threshold_row['customers_flagged'])}")

# STEP 12: Final evaluation on untouched test data

test_probabilities = best_pipeline.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

print("\n========== FINAL TEST RESULTS ==========")
print("Selected model:", best_model_name)
print(f"Selected threshold: {best_threshold:.2f}")

print(f"Test accuracy: {accuracy_score(y_test, test_predictions):.2%}")
print(f"Test precision: {precision_score(y_test, test_predictions):.2%}")
print(f"Test recall: {recall_score(y_test, test_predictions):.2%}")
print(f"Test F1-score: {f1_score(y_test, test_predictions):.3f}")

print(f"Test ROC-AUC: {roc_auc_score(y_test, test_probabilities):.3f}")
print(
    f"Test Average Precision: "
    f"{average_precision_score(y_test, test_probabilities):.3f}"
)

print("\nTest Classification Report:")
print(
    classification_report(
        y_test,
        test_predictions,
        target_names=["No Churn", "Churn"]
    )
)

print("Test Confusion Matrix:")
print(confusion_matrix(y_test, test_predictions))

print(
    "\nCustomers flagged in test set:",
    int(test_predictions.sum())
)

# STEP 13: Save trained model

model_artifact = {
    "model": best_pipeline,
    "threshold": best_threshold,
    "model_name": best_model_name
}

joblib.dump(
    model_artifact,
    "customer_churn_model.pkl"
)

print("\nModel saved successfully!")
