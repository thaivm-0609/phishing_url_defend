"""Cấu hình ứng dụng, đọc từ biến môi trường và file .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ALLOWED_MODELS: tuple[str, ...] = (
    "xgboost",
    "random_forest",
    "decision_tree",
    "logistic_regression",
)


class Settings(BaseSettings):
    """Biến môi trường của pipeline thu thập, huấn luyện và API."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    redis_url: str = "redis://localhost:6379/0"
    active_model: str = "xgboost"
    model_dir: str = "models"
    classification_threshold: float = 0.75
    dns_timeout: float = 2.0
    raw_data_dir: str = "data/raw"
    processed_data_dir: str = "data/processed"
    logs_dir: str = "data/logs"
    reports_dir: str = "reports"
    phishtank_feed: str = ""
    openphish_feed: str = ""
    tranco_list: str = ""
    feed_timeout: float = Field(default=60.0, gt=0, le=180)

    @field_validator("active_model")
    @classmethod
    def validate_active_model(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in ALLOWED_MODELS:
            allowed = ", ".join(ALLOWED_MODELS)
            raise ValueError(f"ACTIVE_MODEL phải thuộc: {allowed}")
        return normalized

    @field_validator("dns_timeout")
    @classmethod
    def validate_dns_timeout(cls, value: float) -> float:
        if value <= 0 or value > 2.0:
            raise ValueError("DNS_TIMEOUT phải nằm trong khoảng (0, 2.0] giây")
        return value

    @field_validator("classification_threshold")
    @classmethod
    def validate_threshold(cls, value: float) -> float:
        if value <= 0 or value >= 1:
            raise ValueError("CLASSIFICATION_THRESHOLD phải nằm trong khoảng (0, 1)")
        return value

    def resolve(self, value: str) -> Path:
        path = Path(value)
        if path.is_absolute():
            return path
        return PROJECT_ROOT / path

    @property
    def model_path(self) -> Path:
        return self.resolve(self.model_dir)

    @property
    def raw_data_path(self) -> Path:
        return self.resolve(self.raw_data_dir)

    @property
    def processed_data_path(self) -> Path:
        return self.resolve(self.processed_data_dir)

    @property
    def logs_path(self) -> Path:
        return self.resolve(self.logs_dir)

    @property
    def reports_path(self) -> Path:
        return self.resolve(self.reports_dir)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reset_settings() -> None:
    """Xóa cache cấu hình. Dùng trong kiểm thử khi đổi biến môi trường."""
    get_settings.cache_clear()
