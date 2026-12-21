from pathlib import Path
import os
import tempfile

import pandas as pd
from databricks.sdk import WorkspaceClient

from src.logger import get_logger

logger = get_logger(__name__)

DATASET_VOLUME_PATH = (
    "/Volumes/mlflow/model_logging/"
    "telco_customer_churn_dataset/"
    "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)


def load_databricks_csv(
    volume_path: str = DATASET_VOLUME_PATH,
) -> pd.DataFrame:
    """
    Download the existing CSV from Databricks UC Volume
    to a temporary local file and load it into pandas.
    """

    workspace = WorkspaceClient()

    with tempfile.TemporaryDirectory() as temp_dir:
        local_path = Path(temp_dir) / "telco_customer_churn.csv"

        response = workspace.files.download(volume_path)

        with response.contents as file_content:
            with open(local_path, "wb") as output_file:
                output_file.write(file_content.read())

        df = pd.read_csv(local_path)

    logger.info(
        "Loaded Databricks dataset with %s rows and %s columns",
        len(df),
        len(df.columns),
    )

    return df


def load_csv_data(file_path: str) -> pd.DataFrame:
    """
    Load a local CSV file.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    if path.suffix.lower() != ".csv":
        raise ValueError("Expected a CSV file.")

    return pd.read_csv(path)