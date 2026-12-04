import json
import os
from typing import Dict

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.database import Patient, Prediction, get_db, init_db
from backend.disease_knowledge import DISEASE_INFO
from backend.pdf_parser import parse_lab_report_pdf

# 1. Ensure SQLite tables exist
init_db()

# 2. Load Parkinson's + Multi-Disease ML artifacts
ARTIFACTS_DIR = os.path.join("ml", "artifacts")
CHARTS_DIR = os.path.join("ml", "charts")
FRONTEND_DIR = "frontend"

parkinsons_model = joblib.load(os.path.join(ARTIFACTS_DIR, "best_model.pkl"))
parkinsons_scaler = joblib.load(os.path.join(ARTIFACTS_DIR, "scaler.pkl"))

with open(os.path.join(ARTIFACTS_DIR, "feature_names.json"), "r") as f:
    FEATURE_NAMES = json.load(f)

with open(os.path.join(ARTIFACTS_DIR, "model_comparison.json"), "r") as f:
    MODEL_COMPARISON = json.load(f)

with open(os.path.join(ARTIFACTS_DIR, "sample_patients.json"), "r") as f:
    SAMPLE_PATIENTS = json.load(f)

BEST_MODEL_NAME = MODEL_COMPARISON["best_model"]

# Load Diabetes & Heart Disease models (from Step 11)
diabetes_model = joblib.load(os.path.join(ARTIFACTS_DIR, "diabetes_model.pkl"))
diabetes_scaler = joblib.load(os.path.join(ARTIFACTS_DIR, "diabetes_scaler.pkl"))
heart_model = joblib.load(os.path.join(ARTIFACTS_DIR, "heart_model.pkl"))
heart_scaler = joblib.load(os.path.join(ARTIFACTS_DIR, "heart_scaler.pkl"))

with open(os.path.join(ARTIFACTS_DIR, "multidisease_metrics.json"), "r") as f:
    MULTIDISEASE_META = json.load(f)

# 3. Create FastAPI app
app = FastAPI(
    title="AI-Based Multi-Disease & Parkinson's Prediction API",
    version="2.0.0",
)

if os.path.exists(CHARTS_DIR):
    app.mount("/charts", StaticFiles(directory=CHARTS_DIR), name="charts")


class PredictionRequest(BaseModel):
    patient_name: str = Field(..., min_length=1, max_length=100)
    age: int = Field(..., ge=1, le=120)
    gender: str = Field(..., min_length=1, max_length=20)
    features: Dict[str, float]


def _risk_tier(prob_percent: float) -> str:
    if prob_percent >= 70.0:
        return "High"
    if prob_percent >= 40.0:
        return "Moderate"
    return "Low"


def _format_history_label(model_used: str, status: int) -> str:
    if status == 0:
        return "Healthy (Low Risk)"
    if model_used.startswith("Diabetes"):
        return "Diabetes Detected"
    if model_used.startswith("Heart"):
        return "Heart Disease Detected"
    return "Parkinson's Detected"


@app.get("/")
def serve_frontend():
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "Backend is running! Open /docs to test the API."}


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "active_model": BEST_MODEL_NAME,
        "supported_diseases": ["Parkinson's Disease", "Diabetes", "Heart Disease"],
    }


@app.get("/api/metrics")
def get_metrics():
    return MODEL_COMPARISON


@app.get("/api/samples")
def get_samples():
    return {
        "feature_names": FEATURE_NAMES,
        "samples": SAMPLE_PATIENTS,
    }


# --- MODE 1: PARKINSON'S VOICE SCREENING ---
@app.post("/api/predict")
def predict_parkinsons(payload: PredictionRequest, db: Session = Depends(get_db)):
    missing = [col for col in FEATURE_NAMES if col not in payload.features]
    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"Missing required biomedical features: {', '.join(missing)}",
        )

    ordered_values = [float(payload.features[col]) for col in FEATURE_NAMES]
    input_df = pd.DataFrame([ordered_values], columns=FEATURE_NAMES)

    scaled_input = parkinsons_scaler.transform(input_df)
    predicted_status = int(parkinsons_model.predict(scaled_input)[0])
    prob_parkinsons = float(parkinsons_model.predict_proba(scaled_input)[0][1]) * 100.0
    confidence_score = round(
        prob_parkinsons if predicted_status == 1 else (100.0 - prob_parkinsons), 2
    )
    risk_level = _risk_tier(prob_parkinsons)

    patient = Patient(
        name=payload.patient_name.strip(),
        age=payload.age,
        gender=payload.gender.strip(),
    )
    db.add(patient)
    db.flush()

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

    advisory = DISEASE_INFO["parkinsons"] if predicted_status == 1 else DISEASE_INFO["healthy"]

    return {
        "prediction_id": prediction_record.id,
        "patient_name": patient.name,
        "age": patient.age,
        "gender": patient.gender,
        "model_used": BEST_MODEL_NAME,
        "predicted_status": predicted_status,
        "prediction_label": "Parkinson's Detected" if predicted_status == 1 else "Healthy",
        "predicted_disease": advisory["display_name"],
        "parkinsons_probability": round(prob_parkinsons, 2),
        "confidence_score": confidence_score,
        "risk_level": risk_level,
        "symptoms": advisory["symptoms"],
        "preventions": advisory["preventions"],
        "created_at": prediction_record.created_at.isoformat(),
    }


# --- MODE 2: MULTI-DISEASE LAB REPORT PDF ANALYZER ---
def _run_single_disease_model(disease_key: str, extracted: Dict[str, float], model, scaler):
    meta = MULTIDISEASE_META[disease_key]
    cols = meta["feature_names"]
    medians = meta["feature_medians"]

    # Fill any unmentioned minor fields with training-set medians
    complete_row = {col: float(extracted.get(col, medians[col])) for col in cols}
    input_df = pd.DataFrame([[complete_row[c] for c in cols]], columns=cols)
    scaled = scaler.transform(input_df)

    pred = int(model.predict(scaled)[0])
    prob = float(model.predict_proba(scaled)[0][1]) * 100.0
    confidence = round(prob if pred == 1 else (100.0 - prob), 2)

    return {
        "disease_key": disease_key,
        "disease_name": DISEASE_INFO[disease_key]["display_name"],
        "model_used": f"{disease_key.title()} ({meta['best_model']})",
        "predicted_status": pred,
        "disease_probability": round(prob, 2),
        "confidence_score": confidence,
        "risk_level": _risk_tier(prob),
        "matched_features_count": len(extracted),
    }


@app.post("/api/analyze-pdf")
async def analyze_lab_pdf(file: UploadFile = File(...), db: Session = Depends(get_db)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a valid .pdf lab report file.")

    pdf_bytes = await file.read()
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")

    try:
        parsed = parse_lab_report_pdf(pdf_bytes)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read PDF file: {exc}")

    ext_diabetes = parsed["extracted_diabetes"]
    ext_heart = parsed["extracted_heart"]

    # Check which disease panels have enough real lab markers in the PDF
    diabetes_markers = {"Glucose", "BMI", "Insulin", "BloodPressure", "SkinThickness"}
    heart_markers = {"chol", "trestbps", "thalach", "cp", "oldpeak", "ca", "thal"}

    evaluations = []
    if len(diabetes_markers.intersection(ext_diabetes.keys())) >= 2:
        evaluations.append(
            _run_single_disease_model("diabetes", ext_diabetes, diabetes_model, diabetes_scaler)
        )
    if len(heart_markers.intersection(ext_heart.keys())) >= 2:
        evaluations.append(
            _run_single_disease_model("heart", ext_heart, heart_model, heart_scaler)
        )

    if not evaluations:
        raise HTTPException(
            status_code=400,
            detail=(
                "No recognized Diabetes or Heart Disease lab parameters were found in this PDF. "
                "Make sure it is a text-based PDF containing values like Glucose, BMI, Blood Pressure, "
                "Cholesterol, or Max Heart Rate."
            ),
        )

    # Pick the primary finding (highest-probability positive disease, or Healthy if all negative)
    positives = [e for e in evaluations if e["predicted_status"] == 1]
    if positives:
        primary = max(positives, key=lambda x: x["disease_probability"])
        advisory = DISEASE_INFO[primary["disease_key"]]
    else:
        primary = max(evaluations, key=lambda x: x["confidence_score"])
        advisory = DISEASE_INFO["healthy"]

    # Save result into SQLite database
    p_info = parsed["patient_info"]
    patient = Patient(
        name=p_info["patient_name"],
        age=p_info["age"],
        gender=p_info["gender"],
    )
    db.add(patient)
    db.flush()

    record = Prediction(
        patient_id=patient.id,
        model_used=primary["model_used"],
        predicted_status=primary["predicted_status"],
        confidence_score=primary["confidence_score"],
        risk_level=primary["risk_level"],
        input_features_json=json.dumps({"diabetes": ext_diabetes, "heart": ext_heart}),
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    return {
        "prediction_id": record.id,
        "patient_name": patient.name,
        "age": patient.age,
        "gender": patient.gender,
        "predicted_disease": advisory["display_name"],
        "predicted_status": primary["predicted_status"],
        "risk_level": primary["risk_level"],
        "confidence_score": primary["confidence_score"],
        "model_used": primary["model_used"],
        "symptoms": advisory["symptoms"],
        "preventions": advisory["preventions"],
        "extracted_values": {"diabetes": ext_diabetes, "heart": ext_heart},
        "disease_breakdown": evaluations,
        "created_at": record.created_at.isoformat(),
    }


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
            "prediction_label": _format_history_label(r.model_used, r.predicted_status),
            "confidence_score": r.confidence_score,
            "risk_level": r.risk_level,
            "created_at": r.created_at.isoformat(),
        }
        for r in records
    ]


@app.delete("/api/predictions/{prediction_id}")
def delete_prediction(prediction_id: int, db: Session = Depends(get_db)):
    record = db.query(Prediction).filter(Prediction.id == prediction_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Prediction record not found")
    db.delete(record)
    db.commit()
    return {"message": f"Prediction {prediction_id} deleted successfully"}