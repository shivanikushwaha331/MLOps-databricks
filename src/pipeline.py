from src.data_ingestion import load_databricks_csv, load_csv_data
from src.preprocessing import prepare_features_and_target
from src.data_split import split_data
from src.model_training import build_model_pipeline
from src.model_evaluation import calculate_metrics
from src.mlflow_tracking import log_model_run
from src.config import TEST_SIZE, RANDOM_STATE, EXPERIMENT_NAME, TRACKING_URI
from src.logger import get_logger

logger = get_logger(__name__)


def run_training_pipeline(data_path: str | None = None):
    """
    Execute the Telco Churn training and MLflow tracking workflow.
    """

    logger.info("Starting Telco Churn training pipeline")

    # 1. Data ingestion
    if data_path:
        df = load_csv_data(data_path)
    else:
        df = load_databricks_csv()

    logger.info("Dataset loaded: %s rows, %s columns", *df.shape)

    # 2. Feature and target preparation
    X, y = prepare_features_and_target(df)

    # 3. Train-test split
    X_train, X_test, y_train, y_test = split_data(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    # 4. Model building
    model = build_model_pipeline(X_train)

    # 5. Training
    model.fit(X_train, y_train)

    logger.info("Model training completed")

    # 6. Evaluation
    predictions = model.predict(X_test)
    metrics = calculate_metrics(y_test, predictions)

    logger.info("Model metrics: %s", metrics)

    # 7. MLflow experiment tracking
    model_info = log_model_run(
        model=model,
        X_train=X_train,
        metrics=metrics,
        experiment_name=EXPERIMENT_NAME,
        tracking_uri=TRACKING_URI,
    )

    logger.info("MLflow logging completed: %s", model_info.model_uri)

    return model, metrics