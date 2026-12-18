
from src.data_ingestion import load_csv_data
from src.preprocessing import prepare_features_and_target
from src.data_split import split_data
from src.model_training import build_model_pipeline
from src.model_evaluation import calculate_metrics


def run_training_pipeline(data_path: str):
    """
    Execute the local ML training workflow.
    """

    # Load data
    df = load_csv_data(data_path)

    # Prepare features and target
    X, y = prepare_features_and_target(df)

    # Split data
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Build model
    model = build_model_pipeline(X_train)

    # Train model
    model.fit(X_train, y_train)

    # Predict
    predictions = model.predict(X_test)

    # Evaluate
    metrics = calculate_metrics(y_test, predictions)

    return model, metrics
