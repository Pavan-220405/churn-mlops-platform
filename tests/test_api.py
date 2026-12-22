"""Exercise the API without requiring a local MLflow registry."""

from fastapi.testclient import TestClient
import numpy as np

from api.main import LoadedModel, create_app
from api.schemas import ModelInfo


class FakePipeline:
    def predict_proba(self, frame):
        assert "Churn" not in frame
        assert "tenure_band" not in frame
        return np.array([[0.6, 0.4]])


def make_app():
    return create_app(lambda: LoadedModel(
        FakePipeline(), ModelInfo(name="Customer-Churn-XGBoost", version="1", threshold=0.3479)
    ))


def customer():
    return {
        "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
        "tenure": 18, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "DSL", "OnlineSecurity": "Yes", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "Yes", "StreamingTV": "No",
        "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 65.0, "TotalCharges": 1170.0,
    }


def test_health_and_model_info():
    with TestClient(make_app()) as client:
        assert client.get("/health").json() == {"status": "healthy", "model_loaded": True}
        assert client.get("/model-info").json()["version"] == "1"


def test_prediction_uses_registered_threshold():
    with TestClient(make_app()) as client:
        response = client.post("/predict", json=customer())
        assert response.status_code == 200
        assert response.json()["churn_prediction"] == 1
        assert response.json()["churn_probability"] == 0.4


def test_invalid_input():
    with TestClient(make_app()) as client:
        payload = customer()
        payload["tenure"] = -1
        assert client.post("/predict", json=payload).status_code == 422
        assert client.post("/predict", json={}).status_code == 422
