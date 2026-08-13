import streamlit as st
import pandas as pd
import joblib


MODEL_PATH = "models/churn_model.pkl"


# ---------------------------------
# Page Configuration
# ---------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)


# ---------------------------------
# Load Model
# ---------------------------------

@st.cache_resource
def load_model():

    return joblib.load(
        MODEL_PATH
    )


model = load_model()


# ---------------------------------
# Title
# ---------------------------------

st.title(
    "📊 Customer Churn Prediction"
)

st.write(
    "Enter customer information to predict "
    "the probability of churn."
)


# ---------------------------------
# Customer Inputs
# ---------------------------------

st.header(
    "Customer Information"
)


col1, col2 = st.columns(2)


with col1:

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=35
    )

    gender = st.selectbox(
        "Gender",
        [
            "Male",
            "Female"
        ]
    )

    tenure = st.number_input(
        "Tenure",
        min_value=0,
        value=12
    )

    usage_frequency = st.number_input(
        "Usage Frequency",
        min_value=0,
        value=15
    )

    support_calls = st.number_input(
        "Support Calls",
        min_value=0,
        value=4
    )


with col2:

    payment_delay = st.number_input(
        "Payment Delay",
        min_value=0,
        value=10
    )

    subscription_type = st.selectbox(
        "Subscription Type",
        [
            "Basic",
            "Standard",
            "Premium"
        ]
    )

    contract_length = st.selectbox(
        "Contract Length",
        [
            "Monthly",
            "Quarterly",
            "Annual"
        ]
    )

    total_spend = st.number_input(
        "Total Spend",
        min_value=0,
        value=750
    )

    last_interaction = st.number_input(
        "Last Interaction",
        min_value=0,
        value=20
    )


# ---------------------------------
# Create Customer DataFrame
# ---------------------------------

customer = pd.DataFrame([
    {
        "Age": age,
        "Gender": gender,
        "Tenure": tenure,
        "UsageFrequency": usage_frequency,
        "SupportCalls": support_calls,
        "PaymentDelay": payment_delay,
        "SubscriptionType": subscription_type,
        "ContractLength": contract_length,
        "TotalSpend": total_spend,
        "LastInteraction": last_interaction
    }
])


# ---------------------------------
# Prediction
# ---------------------------------

if st.button(
    "Predict Churn",
    type="primary"
):

    prediction = model.predict(
        customer
    )[0]

    probability = model.predict_proba(
        customer
    )[0][1]

    st.subheader(
        "Prediction Result"
    )

    # -----------------------------
    # Prediction
    # -----------------------------

    if prediction == 1:

        st.error(
            "⚠️ Customer is likely to churn."
        )

    else:

        st.success(
            "✅ Customer is likely to stay."
        )

    # -----------------------------
    # Probability
    # -----------------------------

    st.metric(
        "Churn Probability",
        f"{probability * 100:.2f}%"
    )

    # -----------------------------
    # Risk Level
    # -----------------------------

    if probability >= 0.75:

        risk = "High"

    elif probability >= 0.50:

        risk = "Medium"

    else:

        risk = "Low"

    st.metric(
        "Risk Level",
        risk
    )