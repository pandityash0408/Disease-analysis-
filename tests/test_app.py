from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_health_endpoint():
    """Verify the server is alive and an ML model is loaded."""
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert isinstance(data["active_model"], str) and len(data["active_model"]) > 0


def test_metrics_endpoint():
    """Verify Baseline + all 5 required ML models are returned."""
    response = client.get("/api/metrics")
    assert response.status_code == 200
    data = response.json()
    model_names = [m["model"] for m in data["models"]]
    for expected in [
        "Baseline (Majority)",
        "Decision Tree",
        "KNN",
        "SVM",
        "Random Forest",
        "XGBoost",
    ]:
        assert expected in model_names


def test_samples_endpoint():
    """Verify 22 biomedical feature names and 2 demo samples are available."""
    response = client.get("/api/samples")
    assert response.status_code == 200
    data = response.json()
    assert len(data["feature_names"]) == 22
    assert "healthy_sample" in data["samples"]
    assert "parkinsons_sample" in data["samples"]


def test_predict_history_and_delete_flow():
    """End-to-end test: predict -> verify saved in SQLite -> delete test record."""
    sample_data = client.get("/api/samples").json()
    features = sample_data["samples"]["parkinsons_sample"]["features"]

    payload = {
        "patient_name": "Pytest Demo Patient",
        "age": 60,
        "gender": "Male",
        "features": features,
    }

    # 1. Create prediction
    pred_res = client.post("/api/predict", json=payload)
    assert pred_res.status_code == 200
    pred = pred_res.json()
    assert pred["predicted_status"] in (0, 1)
    assert 0.0 <= pred["confidence_score"] <= 100.0
    assert pred["risk_level"] in ("Low", "Moderate", "High")
    prediction_id = pred["prediction_id"]

    # 2. Verify it is stored in SQLite database history
    hist_res = client.get("/api/predictions")
    assert hist_res.status_code == 200
    saved_ids = [item["prediction_id"] for item in hist_res.json()]
    assert prediction_id in saved_ids

    # 3. Clean up by deleting the test record
    del_res = client.delete(f"/api/predictions/{prediction_id}")
    assert del_res.status_code == 200


def test_predict_missing_features_returns_422():
    """Verify API rejects incomplete biomedical inputs cleanly."""
    payload = {
        "patient_name": "Incomplete Patient",
        "age": 45,
        "gender": "Female",
        "features": {"MDVP:Fo(Hz)": 120.0},
    }
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 422


def test_delete_nonexistent_prediction_returns_404():
    """Verify deleting a non-existent record returns 404 Not Found."""
    response = client.delete("/api/predictions/999999")
    assert response.status_code == 404

    def test_analyze_pdf_diabetes_report():
        """Verify PDF lab report upload extracts values, predicts, returns symptoms/preventions, and saves to DB."""
    with open("sample_pdfs/sample_diabetes_report.pdf", "rb") as f:
        response = client.post(
            "/api/analyze-pdf",
            files={"file": ("sample_diabetes_report.pdf", f, "application/pdf")},
        )
    assert response.status_code == 200
    data = response.json()
    assert "predicted_disease" in data
    assert len(data["symptoms"]) > 0
    assert len(data["preventions"]) > 0
    assert "Glucose" in data["extracted_values"]["diabetes"]

    # Clean up test record from SQLite
    del_res = client.delete(f"/api/predictions/{data['prediction_id']}")
    assert del_res.status_code == 200


def test_analyze_pdf_rejects_non_pdf():
    """Verify non-PDF uploads are cleanly rejected with HTTP 400."""
    response = client.post(
        "/api/analyze-pdf",
        files={"file": ("notes.txt", b"not a pdf", "text/plain")},
    )
    assert response.status_code == 400
    