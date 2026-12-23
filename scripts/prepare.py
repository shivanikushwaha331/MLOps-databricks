
from pathlib import Path
import yaml
import joblib

from src.data_ingestion import load_csv_data
from src.preprocessing import prepare_features_and_target
from src.data_split import split_data

with open("params.yaml", "r") as file:
    params = yaml.safe_load(file)

df = load_csv_data("data/raw/telco_customer_churn.csv")

X, y = prepare_features_and_target(df)

X_train, X_test, y_train, y_test = split_data(
    X,
    y,
    test_size=params["prepare"]["test_size"],
    random_state=params["prepare"]["random_state"],
)

output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

joblib.dump(
    (X_train, X_test, y_train, y_test),
    output_dir / "prepared_data.pkl",
)

print("Data preparation completed.")
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))
