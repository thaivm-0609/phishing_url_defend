"""Schema request và response của API chấm điểm URL."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, HttpUrl, field_validator

ModelName = Literal["xgboost", "random_forest", "decision_tree", "logistic_regression"]
Classification = Literal["MALICIOUS", "SUSPICIOUS", "SAFE"]


class URLScanRequest(BaseModel):
    url: HttpUrl
    use_network_features: bool = True
    model_override: Optional[ModelName] = None

    @field_validator("url")
    @classmethod
    def limit_length(cls, value: HttpUrl) -> HttpUrl:
        if len(str(value)) > 4096:
            raise ValueError("URL vượt quá 4096 ký tự")
        return value


class URLScanResponse(BaseModel):
    url: str
    model_used: str
    risk_score: float = Field(ge=0, le=100)
    classification: Classification
    threshold_used: float
    latency_ms: float
    is_cached: bool
    top_contributing_factors: list[dict]


class ModelComparisonResponse(BaseModel):
    metrics_summary: list[dict]
