import json
import os
from typing import Dict

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.database import Patient, Prediction, get_db, init_db

# 1. Make sure database tables exist
init_db()

# 2. Load saved ML model, scaler, and metadata from Step 4
ARTIFACTS_DIR = os.path.join("ml", "artifacts")
CHARTS_DIR = os.path.join("ml", "charts")
FRONTEND_DIR = "frontend"

best_model = joblib.load(os.path.join(ARTIFACTS_DIR, "best_model.pkl"))
scaler = joblib.load(os.path.join(ARTIFACTS_DIR, "scaler.pkl"))

with open(os.path.join(ARTIFACTS_DIR, "feature_names.json"), "r") as f:
    FEATURE_NAMES = json.load(f)

with open(os.path.join(ARTIFACTS_DIR, "model_comparison.json"), "r") as f:
    MODEL_COMPARISON = json.load(f)

with open(os.path.join(ARTIFACTS_DIR, "sample_patients.json"), "r") as f:
    SAMPLE_PATIENTS = json.load(f)

BEST_MODEL_NAME = MODEL_COMPARISON["best_model"]

# 3. Create FastAPI app
app = FastAPI(
    title="AI-Based Parkinson's Disease Prediction API",
    version="1.0.0",
)

# Serve generated ML charts so the frontend can display them
if os.path.exists(CHARTS_DIR):
    app.mount("/charts", StaticFiles(directory=CHARTS_DIR), name="charts")


# 4. Input validation schema (checks that user inputs are valid)
class PredictionRequest(BaseModel):
    patient_name: str = Field(..., min_length=1, max_length=100)
    age: int = Field(..., ge=1, le=120)
    gender: str = Field(..., min_length=1, max_length=20)
    features: Dict[str, float]


# 5. Serve the Frontend web page at http://127.0.0.1:8000/
@app.get("/")
def serve_frontend():
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {
        "message": "Backend is running! Open /docs to test the API. Frontend will be added in Step 7."
    }


# 6. Health check endpoint
@app.get("/api/health")
def health_check():
    return {"status": "ok", "active_model": BEST_MODEL_NAME}


# 7. Return 5-model comparison results for the dashboard
@app.get("/api/metrics")
def get_metrics():
    return MODEL_COMPARISON


# 8. Return feature list + 2 real test samples for 1-click demo buttons
@app.get("/api/samples")
def get_samples():
    return {
        "feature_names": FEATURE_NAMES,
        "samples": SAMPLE_PATIENTS,
    }


# 9. Run ML prediction and save to SQLite database
@app.post("/api/predict")
def predict_parkinsons(payload: PredictionRequest, db: Session = Depends(get_db)):
    # Verify all 22 required voice features are present
    missing = [col for col in FEATURE_NAMES if col not in payload.features]
    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"Missing required biomedical features: {', '.join(missing)}",
        )

    # Arrange features in the exact order used during training
    ordered_values = [float(payload.features[col]) for col in FEATURE_NAMES]
    input_df = pd.DataFrame([ordered_values], columns=FEATURE_NAMES)

    # Scale inputs and predict
    scaled_input = scaler.transform(input_df)
    predicted_status = int(best_model.predict(scaled_input)[0])
    prob_parkinsons = float(best_model.predict_proba(scaled_input)[0][1]) * 100.0

    # Confidence in the predicted class
    confidence_score = round(
        prob_parkinsons if predicted_status == 1 else (100.0 - prob_parkinsons), 2
    )

    # Map probability to a clear risk tier
    if prob_parkinsons >= 70.0:
        risk_level = "High"
    elif prob_parkinsons >= 40.0:
        risk_level = "Moderate"
    else:
        risk_level = "Low"

    # Save Patient and Prediction to SQLite database
    patient = Patient(
        name=payload.patient_name.strip(),
        age=payload.age,
        gender=payload.gender.strip(),
    )
    db.add(patient)
    db.flush()  # Generates patient.id without finishing the transaction yet

    prediction_record = Prediction(
        patient_id=patient.id,
        model_used=BEST_MODEL_NAME,
        predicted_status=predicted_status,
        confidence_score=confidence_score,
        risk_level=risk_level,
        input_features_json=json.dumps(payload.features),
    )
    db.add(prediction_record)
    db.commit()
    db.refresh(prediction_record)

    return {
        "prediction_id": prediction_record.id,
        "patient_name": patient.name,
        "age": patient.age,
        "gender": patient.gender,
        "model_used": BEST_MODEL_NAME,
        "predicted_status": predicted_status,
        "prediction_label": "Parkinson's Detected" if predicted_status == 1 else "Healthy",
        "parkinsons_probability": round(prob_parkinsons, 2),
        "confidence_score": confidence_score,
        "risk_level": risk_level,
        "created_at": prediction_record.created_at.isoformat(),
    }


# 10. Fetch past predictions from SQLite database (newest first)
@app.get("/api/predictions")
def get_prediction_history(db: Session = Depends(get_db)):
    records = (
        db.query(Prediction)
        .join(Patient)
        .order_by(Prediction.created_at.desc())
        .all()
    )
    return [
        {
            "prediction_id": r.id,
            "patient_name": r.patient.name,
            "age": r.patient.age,
            "gender": r.patient.gender,
            "model_used": r.model_used,
            "predicted_status": r.predicted_status,
            "prediction_label": "Parkinson's Detected" if r.predicted_status == 1 else "Healthy",
            "confidence_score": r.confidence_score,
            "risk_level": r.risk_level,
            "created_at": r.created_at.isoformat(),
        }
        for r in records
    ]


# 11. Delete a prediction record (for database management / CRUD)
@app.delete("/api/predictions/{prediction_id}")
def delete_prediction(prediction_id: int, db: Session = Depends(get_db)):
    record = db.query(Prediction).filter(Prediction.id == prediction_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Prediction record not found")
    db.delete(record)
    db.commit()
    return {"message": f"Prediction {prediction_id} deleted successfully"}