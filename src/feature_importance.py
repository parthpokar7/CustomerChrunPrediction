#9
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from src.preprocessing import (
    load_data,
    prepare_features
)

MODEL_PATH = "../models/churn_model.pkl"


def main():
    # -----------------------------
    # Load model
    # -----------------------------

    model = joblib.load(
        MODEL_PATH
    )

    # -----------------------------
    # Load dataset
    # -----------------------------

    df = load_data()

    X, y = prepare_features(df)

    # -----------------------------
    # Get preprocessing object
    # -----------------------------

    preprocessor = model.named_steps[
        "preprocessor"
    ]

    classifier = model.named_steps[
        "classifier"
    ]

    # -----------------------------
    # Feature names
    # -----------------------------

    feature_names = (
        preprocessor
        .get_feature_names_out()
    )

    # -----------------------------
    # Feature importance
    # -----------------------------

    importance = (
        classifier
        .feature_importances_
    )

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance
    })

    importance_df = (
        importance_df
        .sort_values(
            by="Importance",
            ascending=False
        )
        .head(15)
    )

    print("\nTop Churn Features:")
    print(
        importance_df.to_string(
            index=False
        )
    )

    # -----------------------------
    # Plot
    # -----------------------------

    plt.figure(
        figsize=(10, 7)
    )

    plt.barh(
        importance_df["Feature"],
        importance_df["Importance"]
    )

    plt.gca().invert_yaxis()

    plt.xlabel(
        "Importance"
    )

    plt.ylabel(
        "Feature"
    )

    plt.title(
        "Top 15 Churn Features"
    )

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
