"""Đọc danh sách Tranco Top 1M và lấy các domain lành tính đứng đầu."""

from __future__ import annotations

import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            name = archive.namelist()[0]
            with archive.open(name) as handle:
                frame = pd.read_csv(handle, header=None)
    else:
        frame = pd.read_csv(path, header=None)

    if frame.shape[1] < 2:
        raise ValueError("File Tranco cần ít nhất hai cột rank, domain")
    first = str(frame.iloc[0, 0]).strip().lower()
    if first in {"rank", "ranking"} or not _is_number(frame.iloc[0, 0]):
        frame = pd.read_csv(path, header=0) if path.suffix.lower() != ".zip" else _zip_with_header(path)
    frame = frame.iloc[:, :2].copy()
    frame.columns = ["rank", "domain"]
    frame["rank"] = pd.to_numeric(frame["rank"], errors="coerce")
    frame["domain"] = frame["domain"].astype(str).str.strip().str.lower()
    frame = frame.dropna(subset=["rank", "domain"])
    frame = frame[frame["domain"].map(_plausible_domain)]
    return frame.sort_values("rank")


def _zip_with_header(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        name = archive.namelist()[0]
        with archive.open(name) as handle:
            return pd.read_csv(handle, header=0)


def _is_number(value: object) -> bool:
    try:
        float(str(value))
    except (TypeError, ValueError):
        return False
    return True


def _plausible_domain(domain: str) -> bool:
    if not domain or len(domain) > 253 or " " in domain or "/" in domain:
        return False
    return "." in domain


def read_tranco(path: Path, top_n: int = 50_000) -> pd.DataFrame:
    """Lấy top_n domain lành tính, đã sắp theo hạng tăng dần."""
    if top_n <= 0:
        raise ValueError("top_n phải lớn hơn 0")
    frame = _read_table(path).head(top_n).copy()
    collected_at = datetime.now(timezone.utc).isoformat()
    frame["url"] = "https://" + frame["domain"] + "/"
    frame["label"] = 0
    frame["source"] = "tranco"
    frame["collected_at"] = collected_at
    return frame.reset_index(drop=True)


def save_tranco(frame: pd.DataFrame, raw_dir: Path, timestamp: str | None = None) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    stamp = timestamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = raw_dir / f"tranco_{stamp}.parquet"
    frame.to_parquet(destination, index=False)
    return destination
