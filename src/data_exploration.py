#1
'''
file run sequence:

01 data_exploration
02 eda
03 correlation
04 logistic_regression
05 random_forest
06 model_comparison
07 train_model
08 evaluate_model
09 feature_importance
10 predict
'''

import pandas as pd

# Load dataset
df = pd.read_csv("../data/customer_churn_dataset.csv")

# Basic information
print("Dataset Shape: ", df.shape)
print("First 5 Rows: ", df.head())
print("Column Names: ", df.columns.tolist())
print("Data Types: ", df.dtypes)
print("Missing Values: ", df.isnull().sum())

print("Duplicate Rows: ", df.duplicated().sum())

print("Statistical Summary: ", df.describe())

print("Churn Distribution: ", df["Churn"].value_counts())

print("Churn Percentage: ", df["Churn"].value_counts(normalize=True) * 100)
