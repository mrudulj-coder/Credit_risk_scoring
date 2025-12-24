from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI(title="Credit Risk Scoring API")

bundle = joblib.load("model/credit_model.pkl")
model = bundle["model"]
scaler = bundle["scaler"]
FEATURES = bundle["features"]

class CreditApplication(BaseModel):
    features: list[float]

@app.get("/")
def root():
    return {"status": "Credit Risk Scoring API is running"}

@app.post("/predict")
def predict(application: CreditApplication):

    if len(application.features) != len(FEATURES):
        raise HTTPException(
            status_code=400,
            detail=f"Expected {len(FEATURES)} features, got {len(application.features)}"
        )

    data = np.array(application.features).reshape(1, -1)
    data_scaled = scaler.transform(data)

    default_prob = model.predict_proba(data_scaled)[0][1]

    if default_prob < 0.3:
        risk = "Low Risk"
    elif default_prob < 0.6:
        risk = "Medium Risk"
    else:
        risk = "High Risk"

    return {
        "default_probability": round(float(default_prob), 4),
        "risk_category": risk
    }
