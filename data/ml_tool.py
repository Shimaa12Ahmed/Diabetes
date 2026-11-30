import joblib
import pandas as pd
import math
import numbers

from pathlib import Path

MODEL_PATH = Path(__file__).parent / "model.joblib"

model = joblib.load(MODEL_PATH)

FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age"
]


def validate_patient_data(patient_data):

    if not isinstance(patient_data, dict):
        raise TypeError("Input must be a dictionary")

    missing_features = [
        feature for feature in FEATURES
        if feature not in patient_data
    ]

    if missing_features:
        raise ValueError(
            f"Missing features: {missing_features}"
        )

    for feature in FEATURES:
        value = patient_data[feature]

        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise TypeError(
                f"{feature} must be a numeric value"
            )

        if not math.isfinite(value):
            raise ValueError(
                f"{feature} must be finite"
            )

        if value < 0:
            raise ValueError(
                f"{feature} cannot be negative"
            )

        if feature == "Pregnancies" and not float(value).is_integer():
            raise ValueError(
                "Pregnancies must be an integer"
            )

    return True


def predict_diabetes_risk(patient_data):

    
    validate_patient_data(patient_data)

  
    input_data = pd.DataFrame(
        [[patient_data[feature] for feature in FEATURES]],
        columns=FEATURES
    )

   
    prediction = int(model.predict(input_data)[0])

    probability = float(
        model.predict_proba(input_data)[0][1]
    )

    if probability < 0.30:
        risk_level = "Low"
    elif probability < 0.60:
        risk_level = "Moderate"
    else:
        risk_level = "High"

    return {
        "prediction": prediction,
        "probability": round(probability, 3),
        "risk_level": risk_level
    }
