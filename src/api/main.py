"""FastAPI service chấm điểm rủi ro URL."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from src.api.cache import RedisCacheManager
from src.api.schemas import ModelComparisonResponse, URLScanRequest, URLScanResponse
from src.api.service import ModelNotLoadedError, ModelRegistry, PredictionService
from src.config import ALLOWED_MODELS, get_settings

logger = logging.getLogger(__name__)
DEMO_PAGE = Path(__file__).with_name("demo.html")


@asynccontextmanager
async def lifespan(app: FastAPI):
    registry = ModelRegistry()
    registry.load()
    cache = RedisCacheManager(get_settings().redis_url)
    cache.ping()
    app.state.registry = registry
    app.state.cache = cache
    app.state.service = PredictionService(registry, cache)
    yield


def create_app() -> FastAPI:
    application = FastAPI(
        title="Phishing URL Defense",
        version="1.0.0",
        summary="Chấm điểm rủi ro URL bằng Logistic Regression, Decision Tree, Random Forest và XGBoost.",
        lifespan=lifespan,
    )

    @application.get("/", response_class=HTMLResponse, include_in_schema=False)
    def demo_page() -> HTMLResponse:
        return HTMLResponse(DEMO_PAGE.read_text(encoding="utf-8"))

    @application.get("/api/v1/health")
    def health() -> dict:
        registry: ModelRegistry = application.state.registry
        cache: RedisCacheManager = application.state.cache
        models = {name: registry.loaded(name) for name in ALLOWED_MODELS}
        redis_ok = cache.ping()
        ready = all(models.values()) and redis_ok
        return {"status": "ok" if ready else "degraded", "models": models, "redis": redis_ok}

    @application.post("/api/v1/scan", response_model=URLScanResponse)
    def scan(body: URLScanRequest) -> dict:
        service: PredictionService = application.state.service
        try:
            return service.predict_url(str(body.url), body.model_override, body.use_network_features)
        except ModelNotLoadedError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.get("/api/v1/models/benchmark", response_model=ModelComparisonResponse)
    def benchmark() -> dict:
        path = get_settings().reports_path / "model_comparison_metrics.csv"
        if not path.exists():
            return {"metrics_summary": []}
        frame = pd.read_csv(path)
        frame = frame.replace({np.nan: None})
        return {"metrics_summary": frame.to_dict(orient="records")}

    return application


app = create_app()


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=False)


if __name__ == "__main__":
    main()
