
import json
import joblib

from src.model_evaluation import calculate_metrics

X_train, X_test, y_train, y_test = joblib.load(
    "data/processed/prepared_data.pkl"
)

model = joblib.load("models/model.pkl")

predictions = model.predict(X_test)

metrics = calculate_metrics(y_test, predictions)

with open("metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

print("Model evaluation completed.")
print(json.dumps(metrics, indent=4))
