
import pandas as pd

from src.data_validation import (
    validate_target_column,
    validate_target_labels,
)


def prepare_features_and_target(
    df: pd.DataFrame,
    target_column: str = "Churn",
    id_column: str = "customerID",
):
    """
    Prepare features and target from the Telco Churn dataset.
    """

    validate_target_column(df, target_column)

    data = df.copy()

    # Remove customer ID if present
    if id_column in data.columns:
        data = data.drop(columns=[id_column])

    # Convert TotalCharges to numeric when present
    if "TotalCharges" in data.columns:
        data["TotalCharges"] = pd.to_numeric(
            data["TotalCharges"],
            errors="coerce",
        )

    # Remove rows where target is missing
    data = data.dropna(subset=[target_column])

    # Clean and validate target labels
    target = data[target_column].astype(str).str.strip()
    validate_target_labels(target)

    # Separate features and encode target
    X = data.drop(columns=[target_column])
    y = target.map({"No": 0, "Yes": 1})

    return X, y
