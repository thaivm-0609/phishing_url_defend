"""Redis cache cho kết quả chấm điểm. Lỗi Redis không được làm hỏng API."""

from __future__ import annotations

import hashlib
import json
import logging
import time

logger = logging.getLogger(__name__)

CACHE_TTL_SECONDS = 86_400
_RETRY_AFTER_SECONDS = 30.0


class RedisCacheManager:
    def __init__(self, url: str, ttl_seconds: int = CACHE_TTL_SECONDS) -> None:
        self.url = url
        self.ttl_seconds = ttl_seconds
        self._client = None
        self._down_until = 0.0

    def _connect(self):
        if self._client is None:
            import redis

            self._client = redis.Redis.from_url(
                self.url,
                socket_connect_timeout=0.25,
                socket_timeout=0.25,
                decode_responses=True,
            )
        return self._client

    def _mark_down(self) -> None:
        self._client = None
        self._down_until = time.monotonic() + _RETRY_AFTER_SECONDS
        logger.info("Redis không sẵn sàng, bỏ qua cache trong %.0f giây", _RETRY_AFTER_SECONDS)

    def _unavailable(self) -> bool:
        return time.monotonic() < self._down_until

    def ping(self) -> bool:
        if self._unavailable():
            return False
        try:
            alive = bool(self._connect().ping())
        except Exception:
            self._mark_down()
            return False
        if alive:
            self._down_until = 0.0
        return alive

    @staticmethod
    def make_key(model_name: str, url: str, use_network: bool) -> str:
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
        network_flag = "1" if use_network else "0"
        return f"{model_name}:net{network_flag}:{digest}"

    def get(self, key: str) -> dict | None:
        if self._unavailable():
            return None
        try:
            raw = self._connect().get(key)
        except Exception:
            logger.warning("Đọc Redis thất bại", exc_info=True)
            self._mark_down()
            return None
        if raw is None:
            return None
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return None
        return payload if isinstance(payload, dict) else None

    def set(self, key: str, value: dict) -> None:
        if self._unavailable():
            return
        try:
            self._connect().setex(key, self.ttl_seconds, json.dumps(value, ensure_ascii=False))
        except Exception:
            logger.warning("Ghi Redis thất bại, bỏ qua cache", exc_info=True)
            self._mark_down()
