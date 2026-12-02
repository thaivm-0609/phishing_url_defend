"""Gộp đặc trưng từ vựng và mạng cho một URL hoặc một batch."""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import get_settings
from src.features.lexical import (
    LEXICAL_COLUMNS,
    extract_lexical_from_parsed,
    parse_url,
)
from src.features.network import NETWORK_COLUMNS, NetworkFeatureLookup

FEATURE_COLUMNS: list[str] = LEXICAL_COLUMNS + NETWORK_COLUMNS


class URLExtractor:
    """Trích xuất vector đặc trưng cố định thứ tự `FEATURE_COLUMNS`."""

    def __init__(self, dns_timeout: float | None = None, use_network: bool = False) -> None:
        settings = get_settings()
        self.dns_timeout = settings.dns_timeout if dns_timeout is None else min(float(dns_timeout), 2.0)
        self.use_network = use_network

    def extract_dataframe(self, urls: Iterable[str], use_network: bool | None = None) -> pd.DataFrame:
        enabled = self.use_network if use_network is None else use_network
        lookup = NetworkFeatureLookup(timeout=self.dns_timeout) if enabled else None
        rows: list[dict[str, float]] = []
        for url in urls:
            parsed = parse_url(str(url))
            row = extract_lexical_from_parsed(parsed)
            if lookup is None:
                row.update({column: float(np.nan) for column in NETWORK_COLUMNS})
            else:
                row.update(lookup.features_for_host(parsed.host))
            rows.append(row)
        frame = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
        return frame.astype(float)

    def extract_one(self, url: str, use_network: bool | None = None) -> pd.DataFrame:
        return self.extract_dataframe([url], use_network=use_network)


def featurize_file(input_path: Path, output_path: Path, use_network: bool = False, limit: int = 0) -> Path:
    """Đọc parquet/csv có cột url (và label nếu có), ghi parquet đã gắn đặc trưng."""
    frame = _read_table(input_path)
    if limit > 0:
        frame = frame.head(limit).copy()
    if "url" not in frame.columns:
        raise ValueError(f"{input_path} thiếu cột url")
    features = URLExtractor(use_network=use_network).extract_dataframe(
        frame["url"].astype(str),
        use_network=use_network,
    )
    overlap = [column for column in FEATURE_COLUMNS if column in frame.columns]
    base = frame.drop(columns=overlap).reset_index(drop=True)
    combined = pd.concat([base, features], axis=1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(output_path, index=False)
    return output_path


def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    raise ValueError(f"Định dạng chưa hỗ trợ: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gắn đặc trưng URL vào file dữ liệu đã gán nhãn.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--network", action="store_true", help="Bật DNS/RDAP/WHOIS (timeout 2s/host).")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    destination = featurize_file(args.input, args.output, use_network=args.network, limit=args.limit)
    print(f"Wrote {destination}")


if __name__ == "__main__":
    main()
