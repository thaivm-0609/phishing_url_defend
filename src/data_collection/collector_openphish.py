"""Đọc feed OpenPhish dạng văn bản, mỗi dòng một URL."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def read_openphish(path: Path) -> pd.DataFrame:
    rows: list[dict[str, str | int]] = []
    collected_at = datetime.now(timezone.utc).isoformat()
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            url = line.strip()
            if not url or url.startswith("#"):
                continue
            if not url.lower().startswith(("http://", "https://")):
                continue
            rows.append(
                {
                    "url": url,
                    "label": 1,
                    "source": "openphish",
                    "collected_at": collected_at,
                }
            )
    return pd.DataFrame(rows)


def save_openphish(frame: pd.DataFrame, raw_dir: Path, timestamp: str | None = None) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    stamp = timestamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = raw_dir / f"openphish_{stamp}.parquet"
    frame.to_parquet(destination, index=False)
    return destination
