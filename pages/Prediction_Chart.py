import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


st.set_page_config(
    page_title="Data Analysis",
    page_icon="📈",
    layout="wide"
)


st.title("📈 Customer Churn Data Analysis")
st.write("Explore customer data using Seaborn visualizations.")


# Load Dataset
@st.cache_data
def load_data():

    df = pd.read_csv("data/customer_churn_dataset.csv")
    print(df)
    return df


df = load_data()


# Dataset Information
st.header("Dataset Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Total Customers",
        len(df)
    )

with col2:
    st.metric(
        "Total Columns",
        len(df.columns)
    )

with col3:
    if "Churn" in df.columns:
        churn_count = df["Churn"].sum()
        st.metric(
            "Churned Customers",
            churn_count
        )


# Count Plot
st.header("Customer Distribution")


plot_column = st.selectbox(
    "Select column for Count Plot",
    [
        "Gender",
        "SubscriptionType",
        "ContractLength",
        "Churn"
    ]
)


fig, ax = plt.subplots(figsize=(8, 5))

sns.countplot(
    data=df,
    x=plot_column,
    ax=ax
)

ax.set_title(
    f"Distribution of {plot_column}"
)

ax.set_xlabel(plot_column)
ax.set_ylabel("Number of Customers")

st.pyplot(fig)


# Churn Analysis
if "Churn" in df.columns:

    st.header("Churn Analysis")

    col1, col2 = st.columns(2)

    with col1:

        fig, ax = plt.subplots(figsize=(7, 5))

        sns.countplot(
            data=df,
            x="Gender",
            hue="Churn",
            ax=ax
        )

        ax.set_title(
            "Churn by Gender"
        )

        st.pyplot(fig)


    with col2:

        fig, ax = plt.subplots(figsize=(7, 5))

        sns.countplot(
            data=df,
            x="SubscriptionType",
            hue="Churn",
            ax=ax
        )

        ax.set_title(
            "Churn by Subscription Type"
        )

        st.pyplot(fig)