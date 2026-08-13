#7
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split

from sklearn.compose import ColumnTransformer

from sklearn.preprocessing import OneHotEncoder

from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestClassifier


# ---------------------------------
# Load data
# ---------------------------------

df = pd.read_csv("../data/customer_churn_dataset.csv")


# ---------------------------------
# Remove ID
# ---------------------------------

df = df.drop(
    columns=["CustomerID"]
)


# ---------------------------------
# Features and target
# ---------------------------------

X = df.drop(
    columns=["Churn"]
)

y = df["Churn"]


# ---------------------------------
# Column types
# ---------------------------------

categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()

numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()


# ---------------------------------
# Preprocessor
# ---------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            "passthrough",
            numerical_features
        ),
        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            categorical_features
        )
    ]
)


# ---------------------------------
# Model
# ---------------------------------

model = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),

        (
            "classifier",
            RandomForestClassifier(
                n_estimators=300,
                random_state=42,
                n_jobs=-1,
                class_weight="balanced"
            )
        )
    ]
)


# ---------------------------------
# Train/test split
# ---------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ---------------------------------
# Train
# ---------------------------------

model.fit(
    X_train,
    y_train
)


# ---------------------------------
# Save model
# ---------------------------------

joblib.dump(
    model,
    "../models/churn_model.pkl"
)


print("Model successfully saved!")

print(
    "Location: models/churn_model.pkl"
)