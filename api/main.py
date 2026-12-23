"""Serve the registered churn pipeline with its selected threshold."""

import os
import json
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, Request
from mlflow import MlflowClient

from api.schemas import CustomerInput, ModelInfo, PredictionResponse


@dataclass
class LoadedModel:
    """The fitted pipeline and its registered decision threshold."""

    pipeline: Any
    info: ModelInfo


def load_registered_model() -> LoadedModel:
    """Load a pinned model version and its threshold from MLflow."""
    local_path = os.getenv("MODEL_PATH")
    if local_path:
        directory = Path(local_path)
        info = ModelInfo.model_validate_json((directory / "serving_info.json").read_text(encoding="utf-8"))
        if not 0 <= info.threshold <= 1:
            raise ValueError("Model prediction threshold must be between 0 and 1")
        return LoadedModel(mlflow.sklearn.load_model(str(directory)), info)
    from src.tracking.mlflow_config import local_tracking_uri

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI") or local_tracking_uri())
    name = os.getenv("MODEL_NAME", "Customer-Churn-XGBoost")
    version = os.getenv("MODEL_VERSION", "1")
    client = MlflowClient()
    registered = client.get_model_version(name, version)
    threshold = float(registered.tags["prediction_threshold"])
    if not 0 <= threshold <= 1:
        raise ValueError("Model prediction threshold must be between 0 and 1")
    pipeline = mlflow.sklearn.load_model(f"models:/{name}/{version}")
    return LoadedModel(pipeline, ModelInfo(name=name, version=version, threshold=threshold))


def create_app(loader: Callable[[], LoadedModel] = load_registered_model) -> FastAPI:
    """Create the API, loading the model once during startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model = loader()
        yield
        del app.state.model

    app = FastAPI(title="Customer Churn Prediction", version="1.0.0", lifespan=lifespan)

    @app.get("/health")
    def health(request: Request):
        return {"status": "healthy", "model_loaded": hasattr(request.app.state, "model")}

    @app.get("/model-info", response_model=ModelInfo)
    def model_info(request: Request):
        return request.app.state.model.info

    @app.post("/predict", response_model=PredictionResponse)
    def predict(customer: CustomerInput, request: Request):
        loaded = request.app.state.model
        frame = pd.DataFrame([customer.model_dump()])
        probability = float(loaded.pipeline.predict_proba(frame)[0, 1])
        return PredictionResponse(
            churn_probability=probability,
            churn_prediction=int(probability >= loaded.info.threshold),
            threshold=loaded.info.threshold,
        )

    return app


app = create_app()
