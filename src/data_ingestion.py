
from pathlib import Path
import pandas as pd


def load_csv_data(file_path: str) -> pd.DataFrame:
    """
    Load a CSV dataset from a local file path.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    if path.suffix.lower() != ".csv":
        raise ValueError("Expected a CSV file.")

    return pd.read_csv(path)
