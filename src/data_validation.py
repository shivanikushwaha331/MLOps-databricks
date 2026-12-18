
import pandas as pd


def validate_target_column(
    df: pd.DataFrame,
    target_column: str = "Churn"
) -> None:
    """
    Validate that the expected target column exists.
    """
    if target_column not in df.columns:
        raise ValueError(
            f"Expected target column '{target_column}' "
            f"was not found. Available columns: "
            f"{df.columns.tolist()}"
        )


def validate_target_labels(
    target: pd.Series
) -> None:
    """
    Validate that the target contains only Yes and No labels.
    """
    if target.isna().any():
        raise ValueError("Target contains missing values.")

    labels = set(target.astype(str).str.strip().unique())

    if not labels.issubset({"Yes", "No"}):
        raise ValueError(
            f"Unexpected target labels: {labels}"
        )
