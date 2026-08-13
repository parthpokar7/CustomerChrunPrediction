#2
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("../data/customer_churn_dataset.csv")

# -----------------------------
# 1. Churn Distribution
# -----------------------------

plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="Churn")

plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")

plt.show()


# -----------------------------
# 2. Churn Percentage
# -----------------------------

churn_percentage = df["Churn"].value_counts(normalize=True) * 100

print("Churn Percentage:")
print(churn_percentage)


# -----------------------------
# 3. Age vs Churn
# -----------------------------

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Churn",
    y="Age"
)

plt.title("Age vs Churn")

plt.show()


# -----------------------------
# 4. Tenure vs Churn
# -----------------------------

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Churn",
    y="Tenure"
)

plt.title("Tenure vs Churn")

plt.show()


# -----------------------------
# 5. Support Calls vs Churn
# -----------------------------

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Churn",
    y="SupportCalls"
)

plt.title("Support Calls vs Churn")

plt.show()


# -----------------------------
# 6. Payment Delay vs Churn
# -----------------------------

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Churn",
    y="PaymentDelay"
)

plt.title("Payment Delay vs Churn")

plt.show()


# -----------------------------
# 7. Subscription Type
# -----------------------------

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="SubscriptionType",
    hue="Churn"
)

plt.title("Subscription Type vs Churn")

plt.xticks(rotation=45)

plt.show()


# -----------------------------
# 8. Contract Length
# -----------------------------

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="ContractLength",
    hue="Churn"
)

plt.title("Contract Length vs Churn")

plt.xticks(rotation=45)

plt.show()