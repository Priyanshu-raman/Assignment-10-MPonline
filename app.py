"""
app.py
------
Task 3: API Development

A Flask REST API that loads the trained model and serves predictions.

Endpoints:
  GET  /            -> health check / simple info page
  GET  /health       -> JSON health check (used by Render)
  POST /predict      -> accepts patient details as JSON, returns prediction
"""

import os
import joblib
import pandas as pd
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")
artifact = joblib.load(MODEL_PATH)
model = artifact["model"]
FEATURE_ORDER = artifact["feature_order"]


@app.route("/")
def home():
    return render_template("index.html", features=FEATURE_ORDER)


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None})


@app.route("/predict", methods=["POST"])
def predict():
    """
    Expected JSON body, e.g.:
    {
        "age": 63, "sex": 1, "cp": 3, "trestbps": 145, "chol": 233,
        "fbs": 1, "restecg": 0, "thalach": 150, "exang": 0,
        "oldpeak": 2.3, "slope": 0, "ca": 0, "thal": 1
    }
    """
    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"error": "Request body must be JSON"}), 400

    missing = [f for f in FEATURE_ORDER if f not in data]
    if missing:
        return jsonify({"error": f"Missing required fields: {missing}"}), 400

    try:
        row = pd.DataFrame([{f: data[f] for f in FEATURE_ORDER}], columns=FEATURE_ORDER)
        prediction = int(model.predict(row)[0])
        probability = float(model.predict_proba(row)[0][prediction])
    except (ValueError, TypeError) as e:
        return jsonify({"error": f"Invalid input values: {e}"}), 400

    result = "Heart Disease Detected" if prediction == 1 else "No Heart Disease Detected"

    return jsonify({
        "prediction": result,
        "prediction_label": prediction,
        "confidence": round(probability, 4),
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
