from pathlib import Path
import joblib
import pandas as pd

from flask import Flask, request


app = Flask(__name__)


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "bank_transaction_lof_model.pkl"
)

model_bundle = joblib.load(MODEL_PATH)

scaler = model_bundle["scaler"]
lof = model_bundle["lof"]

feature_columns = model_bundle["features"]


@app.route("/health")
def home():

    return {
        "status": "Bank Transaction LOF Anomaly Detection AI service healthy"
    }, 200


@app.route("/api/predict", methods=["POST"])
def predict():

    data = request.get_json(silent=True)

    # Data validation
    if not isinstance(data, dict):

        return {
            "error": "Missing or invalid request body"
        }, 400

    missing_fields = [
        field
        for field in feature_columns
        if field not in data
    ]

    if missing_fields:

        return {
            "error": (
                f"Missing required field/s: "
                f"{', '.join(missing_fields)}"
            )
        }, 400

    try:

        # Validate numerical features
        transaction_data = {}

        for field in feature_columns:

            value = data[field]

            if isinstance(value, bool):
                raise ValueError(
                    f"{field} must be a numerical value"
                )

            transaction_data[field] = float(value)

        # Create DataFrame
        df = pd.DataFrame(
            [transaction_data],
            columns=feature_columns
        )

        # Scale transaction features
        scaled_data = scaler.transform(df)

        # Predict anomaly
        prediction = int(
            lof.predict(scaled_data)[0]
        )

        # Calculate anomaly score
        anomaly_score = float(
            lof.decision_function(scaled_data)[0]
        )

        # Classification result
        if prediction == -1:

            result = "Fraud Suspected"

            description = (
                "Transaction exhibits unusual behavior "
                "compared with neighboring transactions"
            )

        else:

            result = "Normal Transaction"

            description = (
                "Transaction does not exhibit unusual "
                "behavior based on local density"
            )

    except (ValueError, TypeError) as e:

        return {
            "error": f"Invalid input data: {e}"
        }, 400

    except Exception as e:

        return {
            "error": f"Prediction failed: {e}"
        }, 500

    return {
        "prediction": prediction,
        "classification": result,
        "description": description,
        "anomaly_score": round(anomaly_score, 4)
    }, 200