from typing import Dict

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


MODEL_PATH = "breast_cancer_fastapi_model.joblib"


class CancerInput(BaseModel):
    worst_concave_points: float = Field(0.2654, description="worst concave points")
    worst_perimeter: float = Field(184.6, description="worst perimeter")
    worst_radius: float = Field(25.38, description="worst radius")
    mean_concave_points: float = Field(0.1471, description="mean concave points")
    worst_area: float = Field(2019.0, description="worst area")
    mean_concavity: float = Field(0.3001, description="mean concavity")
    mean_perimeter: float = Field(122.8, description="mean perimeter")
    worst_concavity: float = Field(0.7119, description="worst concavity")
    mean_area: float = Field(1001.0, description="mean area")
    worst_texture: float = Field(17.33, description="worst texture")


def train_and_save_model() -> Dict:
    data = load_breast_cancer()

    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name="target")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        random_state=42
    )

    model.fit(X_train, y_train)

    bundle = {
        "model": model,
        "feature_names": list(X.columns),
        "target_names": list(data.target_names),
        "medians": X.median().to_dict()
    }

    joblib.dump(bundle, MODEL_PATH)

    return bundle


def load_model() -> Dict:
    try:
        bundle = joblib.load(MODEL_PATH)
    except Exception:
        bundle = train_and_save_model()

    return bundle


bundle = load_model()
model = bundle["model"]
feature_names = bundle["feature_names"]
target_names = bundle["target_names"]
medians = bundle["medians"]


app = FastAPI(
    title="Breast Cancer Classification API",
    description="API для доступа к обученной модели классификации опухоли.",
    version="1.0"
)


@app.get("/")
def root():
    return {
        "message": "FastAPI service is running",
        "docs": "/docs",
        "predict_endpoint": "/api/predict"
    }


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model": "RandomForestClassifier",
        "task": "classification"
    }


@app.post("/api/predict")
def predict(data: CancerInput):
    input_data = medians.copy()

    input_data["worst concave points"] = data.worst_concave_points
    input_data["worst perimeter"] = data.worst_perimeter
    input_data["worst radius"] = data.worst_radius
    input_data["mean concave points"] = data.mean_concave_points
    input_data["worst area"] = data.worst_area
    input_data["mean concavity"] = data.mean_concavity
    input_data["mean perimeter"] = data.mean_perimeter
    input_data["worst concavity"] = data.worst_concavity
    input_data["mean area"] = data.mean_area
    input_data["worst texture"] = data.worst_texture

    input_df = pd.DataFrame([input_data], columns=feature_names)

    prediction = int(model.predict(input_df)[0])
    probabilities = model.predict_proba(input_df)[0]

    return {
        "prediction_id": prediction,
        "prediction_label": target_names[prediction],
        "probabilities": {
            target_names[0]: round(float(probabilities[0]), 4),
            target_names[1]: round(float(probabilities[1]), 4)
        }
    }
