
from pathlib import Path
import joblib

from src.model_training import build_model_pipeline

X_train, X_test, y_train, y_test = joblib.load(
    "data/processed/prepared_data.pkl"
)

model = build_model_pipeline(X_train)
model.fit(X_train, y_train)

output_dir = Path("models")
output_dir.mkdir(parents=True, exist_ok=True)

joblib.dump(model, output_dir / "model.pkl")

print("Model training completed.")
print("Model saved to models/model.pkl")
