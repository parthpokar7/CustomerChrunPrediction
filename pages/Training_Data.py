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


st.header("Dataset")

st.dataframe(
    df,
    use_container_width=True
)
