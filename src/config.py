import os
from dotenv import load_dotenv

load_dotenv()

RANDOM_STATE = 42
TEST_SIZE = 0.2

TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"

MODEL_NAME = os.getenv(
    "MLFLOW_MODEL_NAME",
    "mlflow.model_logging.telco_chrn_classification",
)

EXPERIMENT_NAME = os.getenv(
    "MLFLOW_EXPERIMENT_NAME",
    "/Users/shivanikushwaha0809@gmail.com/mlflow_learning/04. MLflow_Model_Registry",
)

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "databricks")