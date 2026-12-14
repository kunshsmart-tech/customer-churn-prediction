import pandas as pd

data = {
    "Tenure": [2, 24, 48, 5, 36],
    "MonthlyCharges": [80, 60, 45, 90, 55],
    "Contract": [
        "Month-to-month",
        "One year",
        "Two year",
        "Month-to-month",
        "One year"
    ],
    "Churn": ["Yes", "No", "No", "Yes", "No"]
}

df = pd.DataFrame(data)

print(df)

print("\nDataset shape:", df.shape)

print("\nDataset information:")
df.info()

print("\nChurn counts:")
print(df["Churn"].value_counts())
# Check for missing values in each column
print("\nMissing values:")
print(df.isnull().sum())

# Calculate the average monthly charge
print("\nAverage monthly charges:")
print(df["MonthlyCharges"].mean())

# Compare average charges for customers who churned and stayed
print("\nAverage charges by churn status:")
print(df.groupby("Churn")["MonthlyCharges"].mean())

# Compare average tenure for customers who churned and stayed
print("\nAverage tenure by churn status:")
print(df.groupby("Churn")["Tenure"].mean())