"""Nạp 4 mô hình và chấm điểm một URL."""

from __future__ import annotations

import logging
import math
import time

import numpy as np
import pandas as pd
import xgboost as xgb

from src.api.cache import RedisCacheManager
from src.config import ALLOWED_MODELS, get_settings
from src.features.extractor import FEATURE_COLUMNS, URLExtractor
from src.modeling.trainer import load_trained_bundle, positive_proba

logger = logging.getLogger(__name__)


class ModelNotLoadedError(RuntimeError):
    pass


def classification_for(score: float) -> str:
    if score >= 75:
        return "MALICIOUS"
    if score >= 30:
        return "SUSPICIOUS"
    return "SAFE"


class ModelRegistry:
    def __init__(self) -> None:
        self.models: dict[str, object] = {}
        self.preprocessor: dict | None = None
        self.metadata: dict = {}
        self.extractor = URLExtractor(use_network=False)

    def load(self) -> None:
        bundle = load_trained_bundle(get_settings().model_path)
        self.models = bundle["models"]
        self.preprocessor = bundle["preprocessor"]
        self.metadata = bundle["metadata"]
        logger.info("Đã nạp mô hình: %s", ", ".join(sorted(self.models)) or "không có")

    def loaded(self, name: str) -> bool:
        return name in self.models


class PredictionService:
    def __init__(self, registry: ModelRegistry, cache: RedisCacheManager) -> None:
        self.registry = registry
        self.cache = cache

    def predict_url(self, url: str, model_name: str | None, use_network: bool) -> dict:
        settings = get_settings()
        chosen = (model_name or settings.active_model).strip().lower()
        if chosen not in ALLOWED_MODELS:
            raise ValueError(f"Mô hình không được hỗ trợ: {chosen}")
        if not self.registry.loaded(chosen):
            raise ModelNotLoadedError(
                f"Mô hình '{chosen}' chưa được nạp. Hãy huấn luyện và đặt file vào {settings.model_path}."
            )
        if chosen != "xgboost" and self.registry.preprocessor is None:
            raise ModelNotLoadedError("Thiếu preprocessor_pipeline.joblib cho mô hình scikit-learn")

        started = time.perf_counter()
        cache_key = self.cache.make_key(chosen, url, use_network)
        cached = self.cache.get(cache_key)
        if cached and "risk_score" in cached:
            cached["is_cached"] = True
            cached["latency_ms"] = round((time.perf_counter() - started) * 1000, 3)
            cached["model_used"] = chosen
            return cached

        frame = self.registry.extractor.extract_dataframe([url], use_network=use_network)
        model = self.registry.models[chosen]
        probability = float(positive_proba(chosen, model, self.registry.preprocessor, frame)[0])
        probability = min(1.0, max(0.0, probability))
        score = round(probability * 100, 2)
        payload = {
            "url": url,
            "model_used": chosen,
            "risk_score": score,
            "classification": classification_for(score),
            "threshold_used": settings.classification_threshold,
            "latency_ms": 0.0,
            "is_cached": False,
            "top_contributing_factors": _top_factors(chosen, model, self.registry.preprocessor, frame),
        }
        self.cache.set(cache_key, {key: value for key, value in payload.items() if key not in {"latency_ms", "is_cached"}})
        payload["latency_ms"] = round((time.perf_counter() - started) * 1000, 3)
        return payload


def _top_factors(model_name: str, model: object, preprocessor: dict | None, frame: pd.DataFrame) -> list[dict]:
    try:
        values = frame.loc[:, FEATURE_COLUMNS].iloc[0].to_numpy(dtype=float)
        if model_name == "xgboost":
            contributions = _xgb_contributions(model, frame)
        elif model_name == "logistic_regression" and preprocessor is not None:
            imputed = preprocessor["imputer"].transform(frame.loc[:, FEATURE_COLUMNS])
            scaled = preprocessor["scaler"].transform(imputed)[0]
            contributions = model.coef_.ravel() * scaled
        elif preprocessor is not None and hasattr(model, "feature_importances_"):
            imputed = preprocessor["imputer"].transform(frame.loc[:, FEATURE_COLUMNS])[0]
            median = np.asarray(preprocessor["imputer"].statistics_, dtype=float)
            contributions = model.feature_importances_ * (imputed - median)
        else:
            return []
        return _pack_factors(FEATURE_COLUMNS, contributions, values)
    except Exception:
        logger.debug("Không giải thích được dự đoán", exc_info=True)
        return []


def _xgb_contributions(model: object, frame: pd.DataFrame) -> np.ndarray:
    matrix = xgb.DMatrix(frame.loc[:, FEATURE_COLUMNS], feature_names=FEATURE_COLUMNS)
    contributions = model.get_booster().predict(matrix, pred_contribs=True)[0]
    return np.asarray(contributions[:-1], dtype=float)


def _pack_factors(names: list[str], contributions: np.ndarray, values: np.ndarray) -> list[dict]:
    rows: list[dict] = []
    for name, contribution, value in zip(names, contributions, values):
        numeric = float(value)
        rows.append(
            {
                "feature": name,
                "contribution": round(float(contribution), 6),
                "value": None if math.isnan(numeric) else round(numeric, 6),
            }
        )
    rows.sort(key=lambda item: abs(item["contribution"]), reverse=True)
    return rows[:5]
