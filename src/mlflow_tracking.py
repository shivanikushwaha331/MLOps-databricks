import mlflow
import mlflow.sklearn

from mlflow.models import infer_signature


def log_model_run(
    model,
    X_train,
    metrics: dict,
    experiment_name: str,
):
    """
    Log model parameters, metrics, signature and artifact to MLflow.

    This function does not register a model in Model Registry.
    """

    if not experiment_name or not experiment_name.strip():
        raise ValueError(
            "A verified MLflow experiment name is required."
        )

    mlflow.set_experiment(experiment_name)

    predictions = model.predict(X_train)

    signature = infer_signature(
        X_train,
        predictions,
    )

    with mlflow.start_run():

        classifier = model.named_steps["classifier"]

        mlflow.log_params(classifier.get_params())
        mlflow.log_metrics(metrics)

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            signature=signature,
            input_example=X_train.head(5),
        )

        return model_info