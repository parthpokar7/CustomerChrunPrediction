
from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "customer_churn_dataset.csv"
)


# ============================================================
# CONSTANTS
# ============================================================

TARGET_COLUMN = "Churn"
ID_COLUMN = "CustomerID"


# ============================================================
# LOAD DATA
# ============================================================

def load_data():
    """
    Load the customer churn dataset.
    """

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {DATA_PATH}"
        )

    df = pd.read_csv(
        DATA_PATH
    )

    return df


# ============================================================
# PREPARE FEATURES AND TARGET
# ============================================================

def prepare_features(df):
    """
    Remove unnecessary columns and separate
    features (X) from target (y).
    """

    df = df.copy()

    # Remove CustomerID because it is only an identifier
    if ID_COLUMN in df.columns:
        df = df.drop(
            columns=[ID_COLUMN]
        )

    # Separate features
    X = df.drop(
        columns=[TARGET_COLUMN]
    )

    # Target
    y = df[TARGET_COLUMN]

    return X, y


# ============================================================
# CREATE PREPROCESSOR
# ============================================================

def create_preprocessor(X):
    """
    Create preprocessing pipeline.

    Numerical features:
        StandardScaler

    Categorical features:
        OneHotEncoder
    """

    # Pandas-compatible selection
    categorical_features = X.select_dtypes(
        include=[
            "object",
            "string",
            "category"
        ]
    ).columns.tolist()

    numerical_features = X.select_dtypes(
        include=[
            "number"
        ]
    ).columns.tolist()

    print(
        "\nCategorical Features:"
    )

    print(
        categorical_features
    )

    print(
        "\nNumerical Features:"
    )

    print(
        numerical_features
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                StandardScaler(),
                numerical_features
            ),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                categorical_features
            )
        ]
    )

    return preprocessor