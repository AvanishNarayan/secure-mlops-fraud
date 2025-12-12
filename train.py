import pandas as pd
import joblib
import json
import os
import mlflow
import mlflow.sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score

DATA_PATH = "data/transactions.csv"
ARTIFACT_DIR = "artifacts"

def main():
    os.makedirs(ARTIFACT_DIR, exist_ok=True)

    print("Loading data...")
    df = pd.read_csv(DATA_PATH)

    # Remove unused column
    if "Time" in df.columns:
        df = df.drop(columns=["Time"])

    print("Training data shape:", df.shape)

    X = df.drop("Class", axis=1)
    y = df["Class"]

    # Train-test split for metrics
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Save correct feature order
    features = list(X.columns)
    with open(f"{ARTIFACT_DIR}/features.json", "w") as f:
        json.dump(features, f)

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=3,
            random_state=42
        ))
    ])

    # Start MLflow logging
    mlflow.set_experiment("fraud_detection")

    with mlflow.start_run():
        print("Training model...")
        pipeline.fit(X_train, y_train)

        # Evaluate
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= 0.5).astype(int)

        auc = roc_auc_score(y_test, y_proba)
        acc = accuracy_score(y_test, y_pred)

        mlflow.log_metric("auc", auc)
        mlflow.log_metric("accuracy", acc)

        mlflow.log_param("n_estimators", 200)
        mlflow.log_param("learning_rate", 0.1)
        mlflow.log_param("max_depth", 3)

        # Save model
        model_path = f"{ARTIFACT_DIR}/fraud_detection_pipeline.pkl"
        joblib.dump(pipeline, model_path)

        # Log artifacts
        mlflow.log_artifact(model_path)
        mlflow.log_artifact(f"{ARTIFACT_DIR}/features.json")

        print(f"Training complete. AUC={auc}, Accuracy={acc}")
        print("Model and artifacts saved.")

if __name__ == "__main__":
    main()
