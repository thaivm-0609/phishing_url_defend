"""Đọc feed PhishTank (JSON hoặc JSON nén gzip) và giữ bản ghi đã xác minh."""

from __future__ import annotations

import gzip
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


def _is_verified(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"yes", "true", "1"}


def _load_payload(path: Path) -> Any:
    opener = gzip.open if path.name.endswith(".gz") else path.open
    with opener(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _records_from_payload(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        for key in ("data", "results", "phishtank"):
            nested = payload.get(key)
            if isinstance(nested, list):
                return [item for item in nested if isinstance(item, dict)]
    raise ValueError("Feed PhishTank không phải danh sách JSON hợp lệ")


def read_phishtank(path: Path) -> pd.DataFrame:
    """Giải nén theo luồng rồi lọc verified. Không tải trang phishing."""
    records = _records_from_payload(_load_payload(path))
    rows: list[dict[str, Any]] = []
    for record in records:
        if not _is_verified(record.get("verified", record.get("verified_status"))):
            continue
        url = str(record.get("url") or "").strip()
        if not url:
            continue
        rows.append(
            {
                "url": url,
                "target": record.get("target") or "",
                "submission_time": record.get("submission_time") or "",
                "verification_time": record.get("verification_time") or "",
                "label": 1,
                "source": "phishtank",
                "collected_at": datetime.now(timezone.utc).isoformat(),
            }
        )
    return pd.DataFrame(rows)


def save_phishtank(frame: pd.DataFrame, raw_dir: Path, timestamp: str | None = None) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    stamp = timestamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = raw_dir / f"phishtank_{stamp}.parquet"
    frame.to_parquet(destination, index=False)
    return destination
