"""Pydantic request/response schemas."""
from typing import Any

from pydantic import BaseModel, Field


class Scope(BaseModel):
    store_nbr: int | None = Field(default=None, ge=1, description="None = all stores")
    family: str | None = Field(default=None, description="None = all product families")


class TrainRequest(Scope):
    test_days: int = Field(default=28, ge=7, le=120)


class ForecastRequest(Scope):
    horizon: int = Field(default=28, ge=1, le=90)
    promo_multiplier: float = Field(default=1.0, ge=0, le=5)


class HealthResponse(BaseModel):
    status: str
    data_available: bool
    models_trained: int
    model_loaded: bool


class ForecastPoint(BaseModel):
    ds: str
    hybrid: float
    base: float
    lower: float
    upper: float


class HistoryPoint(BaseModel):
    ds: str
    y: float


class ForecastResponse(BaseModel):
    store_nbr: int | None
    family: str | None
    trained_at: str
    history: list[HistoryPoint]
    forecast: list[ForecastPoint]
    total: float
    assumptions: dict[str, Any]


class TrainResponse(BaseModel):
    key: str
    store_nbr: int | None
    family: str | None
    trained_at: str
    base_backend: str
    corrector_backend: str
    rows: int
    date_max: str
    test_days: int
    metrics: dict[str, dict[str, float]]
    feature_importances: dict[str, float]
    holdout: list[dict[str, Any]]


class ModelInfoResponse(BaseModel):
    base_backend: str
    corrector_backend: str
    random_state: int
    auto_retrain_hours: float
    models: list[dict[str, Any]]
    history: list[dict[str, Any]]
