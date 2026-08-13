# https://chatgpt.com/c/6a7d95fa-34d4-83e9-aad2-66223a7a5cba
#1
import pandas as pd

# Load dataset
df = pd.read_csv("../data/customer_churn_dataset.csv")

# Basic information
print("Dataset Shape:")
print(df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\nColumn Names:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nStatistical Summary:")
print(df.describe())

print("\nChurn Distribution:")
print(df["Churn"].value_counts())

print("\nChurn Percentage:")
print(df["Churn"].value_counts(normalize=True) * 100)


'''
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
11 
'''
