import mlflow
import mlflow.sklearn

from mlflow.models import infer_signature


def log_model_run(
    model,
    X_train,
    metrics: dict,
    experiment_name: str,
    tracking_uri: str = "databricks",
):
    """
    Log parameters, metrics and model artifact to MLflow.
    Does not register the model in Unity Catalog.
    """

    if not experiment_name or not experiment_name.strip():
        raise ValueError("A verified MLflow experiment name is required.")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    predictions = model.predict(X_train)
    signature = infer_signature(X_train, predictions)

    with mlflow.start_run(run_name="telco_churn_random_forest") as run:

        classifier = model.named_steps["classifier"]

        mlflow.log_params(classifier.get_params())
        mlflow.log_metrics(metrics)

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            signature=signature,
            input_example=X_train.head(5),
        )

        print("MLflow Run ID:", run.info.run_id)
        print("MLflow Model URI:", model_info.model_uri)

        return model_info