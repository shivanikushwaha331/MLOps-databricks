import os

RANDOM_STATE = 42
TEST_SIZE = 0.2

TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"

MODEL_NAME = os.getenv(
    "MLFLOW_MODEL_NAME",
    "mlflow.model_logging.telco_chrn_classification",
)

# Set this only after verifying the actual Databricks experiment path.
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME")