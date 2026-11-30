
import json
import joblib
import pandas as pd

from pathlib import Path
from fastapi import FastAPI, HTTPException

from schemas import BorrowerFeatures


# Project directories
PROJECT_PATH = Path(__file__).resolve().parents[1]
ARTIFACT_PATH = PROJECT_PATH / "artifacts"

# Load saved model artifacts
MODEL_PATH = ARTIFACT_PATH / "best_model.joblib"
PREPROCESSOR_PATH = ARTIFACT_PATH / "preprocessor.joblib"
METADATA_PATH = ARTIFACT_PATH / "model_metadata.json"

model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)

with open(METADATA_PATH, "r") as file:
    metadata = json.load(file)

FEATURES = metadata["features"]
THRESHOLD = metadata["classification_threshold"]
MODEL_NAME = metadata["model_name"]


# Initialize FastAPI
app = FastAPI(
    title="Credit Risk Prediction API",
    description=(
        "API for predicting serious delinquency risk "
        "using a trained machine learning model."
    ),
    version="1.0.0"
)


@app.get("/")
def root():
    return {
        "message": "Credit Risk Prediction API is running",
        "model": MODEL_NAME
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True,
        "model_name": MODEL_NAME
    }


@app.post("/predict")
def predict(borrower: BorrowerFeatures):

    try:
        # Convert validated input into a DataFrame
        borrower_data = borrower.model_dump(by_alias=True)

        input_df = pd.DataFrame(
            [borrower_data]
        )

        # Ensure exact training feature order
        input_df = input_df.reindex(columns=FEATURES)

        # Convert None values to numeric NaN
        input_df = input_df.astype(float)

        # Apply saved preprocessing
        processed_data = preprocessor.transform(input_df)

        # Predict delinquency score
        probability = model.predict_proba(
            processed_data
        )[0, 1]

        # Apply the threshold selected during Stage 4
        predicted_class = int(probability >= THRESHOLD)

        prediction_label = (
            "Serious Delinquency Risk"
            if predicted_class == 1
            else "No Serious Delinquency Risk"
        )

        return {
            "model_name": MODEL_NAME,
            "predicted_class": predicted_class,
            "prediction": prediction_label,
            "delinquency_score": round(float(probability), 6),
            "classification_threshold": round(float(THRESHOLD), 6)
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )
