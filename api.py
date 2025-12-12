from flask import Flask, request, jsonify
import pandas as pd
import joblib
import json
import numpy as np
import os

app = Flask(__name__)

MODEL_PATH = "artifacts/fraud_detection_pipeline.pkl"
FEATURE_PATH = "artifacts/features.json"

# Validate existence
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Model file missing. Run train.py first.")

if not os.path.exists(FEATURE_PATH):
    raise FileNotFoundError("features.json missing. Run train.py first.")

pipeline = joblib.load(MODEL_PATH)
with open(FEATURE_PATH, "r") as f:
    expected_features = json.load(f)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded"}), 400

        file = request.files["file"]
        df = pd.read_csv(file, header=None)

        # Validate input
        if df.shape[1] != len(expected_features):
            return jsonify({
                "error": "Column count mismatch",
                "received": df.shape[1],
                "expected": len(expected_features)
            }), 400

        # Assign proper feature names
        df.columns = expected_features

        # Clean values
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.fillna(0, inplace=True)

        # Predict
        proba = pipeline.predict_proba(df)[:, 1]
        preds = (proba >= 0.5).astype(int)

        response = [
            {
                "score": float(s),
                "label": "Fraud" if p == 1 else "Legit"
            }
            for p, s in zip(preds, proba)
        ]

        return jsonify({"predictions": response})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(port=5000, debug=True)
