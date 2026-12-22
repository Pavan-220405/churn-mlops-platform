"""Request and response schemas for Telco churn prediction."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

YesNo = Literal["Yes", "No"]
InternetOption = Literal["Yes", "No", "No internet service"]


class CustomerInput(BaseModel):
    """Original customer features used by the registered pipeline."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0)
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: InternetOption
    OnlineBackup: InternetOption
    DeviceProtection: InternetOption
    TechSupport: InternetOption
    StreamingTV: InternetOption
    StreamingMovies: InternetOption
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check", "Mailed check", "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float | None = Field(default=None, ge=0)

    @field_validator("TotalCharges", mode="before")
    @classmethod
    def blank_total_is_missing(cls, value):
        """Accept the blank charge found in the original dataset."""
        return None if isinstance(value, str) and not value.strip() else value


class PredictionResponse(BaseModel):
    churn_probability: float
    churn_prediction: int
    threshold: float


class ModelInfo(BaseModel):
    name: str
    version: str
    threshold: float
