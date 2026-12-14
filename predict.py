
import joblib
import pandas as pd

# Load trained model
model_artifact = joblib.load("customer_churn_model.pkl")

model = model_artifact["model"]
threshold = model_artifact["threshold"]


# ---------------------------------
# INPUT VALIDATION FUNCTIONS
# ---------------------------------

def get_choice(question, valid_options):

    while True:
        answer = input(question).strip()

        if answer in valid_options:
            return answer

        print("Invalid input. Please choose:", ", ".join(valid_options))


def get_number(question, minimum, maximum=None):

    while True:
        try:
            value = float(input(question))

            if value < minimum:
                print(f"Value cannot be less than {minimum}.")
                continue

            if maximum is not None and value > maximum:
                print(f"Value cannot be greater than {maximum}.")
                continue

            return value

        except ValueError:
            print("Please enter a valid number.")


# ---------------------------------
# COLLECT CUSTOMER DETAILS
# ---------------------------------

def get_customer_details():

    print("\nEnter Customer Details")
    print("----------------------")

    customer = {}

    customer["gender"] = get_choice(
        "Gender (Male/Female): ",
        ["Male", "Female"]
    )

    customer["SeniorCitizen"] = int(
        get_choice("Senior Citizen (0 = No, 1 = Yes): ", ["0", "1"])
    )

    customer["Partner"] = get_choice("Has Partner (Yes/No): ", ["Yes", "No"])
    customer["Dependents"] = get_choice("Has Dependents (Yes/No): ", ["Yes", "No"])

    customer["tenure"] = get_number(
        "Tenure (0-72 months): ", 0, 72
    )

    customer["PhoneService"] = get_choice(
        "Phone Service (Yes/No): ", ["Yes", "No"]
    )

    customer["MultipleLines"] = get_choice(
        "Multiple Lines (Yes/No/No phone service): ",
        ["Yes", "No", "No phone service"]
    )

    customer["InternetService"] = get_choice(
        "Internet Service (DSL/Fiber optic/No): ",
        ["DSL", "Fiber optic", "No"]
    )

    internet_options = ["Yes", "No", "No internet service"]

    customer["OnlineSecurity"] = get_choice(
        "Online Security: ", internet_options
    )

    customer["OnlineBackup"] = get_choice(
        "Online Backup: ", internet_options
    )

    customer["DeviceProtection"] = get_choice(
        "Device Protection: ", internet_options
    )

    customer["TechSupport"] = get_choice(
        "Tech Support: ", internet_options
    )

    customer["StreamingTV"] = get_choice(
        "Streaming TV: ", internet_options
    )

    customer["StreamingMovies"] = get_choice(
        "Streaming Movies: ", internet_options
    )

    customer["Contract"] = get_choice(
        "Contract (Month-to-month/One year/Two year): ",
        ["Month-to-month", "One year", "Two year"]
    )

    customer["PaperlessBilling"] = get_choice(
        "Paperless Billing (Yes/No): ", ["Yes", "No"]
    )

    customer["PaymentMethod"] = get_choice(
        "Payment Method: ",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    customer["MonthlyCharges"] = get_number(
        "Monthly Charges (0-150): ", 0, 150
    )

    customer["TotalCharges"] = get_number(
        "Total Charges (0-10000): ", 0, 10000
    )

    return customer


# ---------------------------------
# PREDICT CHURN
# ---------------------------------

def predict_churn(customer):

    customer_df = pd.DataFrame([customer])

    probability = model.predict_proba(customer_df)[0][1]

    prediction = probability >= threshold

    print("\nPrediction Result")
    print("-----------------")

    print(f"Churn Probability: {probability:.2%}")
    print(f"Decision Threshold: {threshold:.2f}")

    if prediction:
        print("Prediction: Customer is likely to churn.")
    else:
        print("Prediction: Customer is likely to stay.")


# ---------------------------------
# MAIN PROGRAM
# ---------------------------------

print("CUSTOMER CHURN PREDICTION SYSTEM")
print("================================")

customer = get_customer_details()

predict_churn(customer)