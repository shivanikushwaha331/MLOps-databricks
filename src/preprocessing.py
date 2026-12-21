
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
    validate_target_column(df, target_column)

    data = df.copy()

    if id_column in data.columns:
        data = data.drop(columns=[id_column])

    if "TotalCharges" in data.columns:
        data["TotalCharges"] = pd.to_numeric(
            data["TotalCharges"], errors="coerce"
        )

    # Convert integer features to float64 for MLflow schema compatibility
    integer_columns = data.select_dtypes(
        include=["int64", "int32"]
    ).columns

    data[integer_columns] = data[integer_columns].astype("float64")

    data = data.dropna(subset=[target_column])

    target = data[target_column].astype(str).str.strip()
    validate_target_labels(target)

    X = data.drop(columns=[target_column])
    y = target.map({"No": 0, "Yes": 1})

    return X, y
