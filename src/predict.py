#10
import joblib
import pandas as pd

MODEL_PATH = "../models/churn_model.pkl"


def predict_churn(customer_data):

    # Load trained model
    model = joblib.load(
        MODEL_PATH
    )

    # Convert input to DataFrame
    customer = pd.DataFrame(
        [customer_data]
    )

    # Prediction
    prediction = model.predict(
        customer
    )[0]

    # Probability
    probability = model.predict_proba(
        customer
    )[0][1]

    return prediction, probability


def main():

    customer = {
        "Age": 35,
        "Gender": "Male",
        "Tenure": 12,
        "UsageFrequency": 15,
        "SupportCalls": 4,
        "PaymentDelay": 10,
        "SubscriptionType": "Premium",
        "ContractLength": "Annual",
        "TotalSpend": 750,
        "LastInteraction": 20
    }

    prediction, probability = predict_churn(
        customer
    )

    print("=" * 50)
    print("CUSTOMER CHURN PREDICTION")
    print("=" * 50)

    if prediction == 1:
        print(
            "\nPrediction: CUSTOMER WILL CHURN"
        )
    else:
        print(
            "\nPrediction: CUSTOMER WILL STAY"
        )

    print(
        f"Churn Probability: "
        f"{probability * 100:.2f}%"
    )


if __name__ == "__main__":
    main()