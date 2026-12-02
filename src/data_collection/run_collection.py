"""Điều phối thu thập PhishTank, OpenPhish, Tranco và ghi nhật ký."""

from __future__ import annotations

import argparse
import csv
import logging
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pandas as pd

from src.config import get_settings
from src.data_collection import RESEARCH_USER_AGENT
from src.data_collection.collector_openphish import read_openphish, save_openphish
from src.data_collection.collector_phishtank import read_phishtank, save_phishtank
from src.data_collection.collector_tranco import read_tranco, save_tranco
from src.data_collection.deep_path_crawler import generate_deep_paths

logger = logging.getLogger(__name__)

LOG_COLUMNS = ["timestamp_utc", "source_name", "records_count", "status", "error_details"]


def append_collection_log(logs_dir: Path, source_name: str, records_count: int, status: str, error_details: str = "") -> None:
    logs_dir.mkdir(parents=True, exist_ok=True)
    path = logs_dir / "data_collection_log.csv"
    is_new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LOG_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "source_name": source_name,
                "records_count": records_count,
                "status": status,
                "error_details": error_details[:500],
            }
        )


def materialize_feed(source: str, destination: Path, timeout_seconds: float) -> Path:
    """Tải feed dữ liệu đã biết, hoặc trả về đường dẫn cục bộ.

    Kết nối bị giới hạn 2 giây. Thời gian đọc thân file lớn dùng `timeout_seconds`
    vì đây là mirror dữ liệu (PhishTank/OpenPhish/Tranco), không phải trang đích của URL mẫu.
    """
    if not source:
        raise ValueError("Chưa cấu hình nguồn dữ liệu")
    if not source.startswith(("http://", "https://")):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(path)
        return path

    destination.parent.mkdir(parents=True, exist_ok=True)
    timeout = httpx.Timeout(connect=2.0, read=timeout_seconds, write=timeout_seconds, pool=2.0)
    headers = {"User-Agent": RESEARCH_USER_AGENT}
    with httpx.stream("GET", source, timeout=timeout, follow_redirects=True, headers=headers) as response:
        response.raise_for_status()
        with destination.open("wb") as handle:
            for chunk in response.iter_bytes():
                handle.write(chunk)
    return destination


def _deep_path_frame(domains: pd.Series, per_domain: int) -> pd.DataFrame:
    collected_at = datetime.now(timezone.utc).isoformat()
    rows: list[dict[str, object]] = []
    for domain in domains.astype(str):
        for url in generate_deep_paths(domain, per_domain=per_domain):
            rows.append(
                {
                    "url": url,
                    "domain": domain,
                    "label": 0,
                    "source": "tranco_deep_path",
                    "collected_at": collected_at,
                }
            )
    return pd.DataFrame(rows)


def run_collection(
    phishtank: str = "",
    openphish: str = "",
    tranco: str = "",
    top_n: int = 50_000,
    deep_paths: int = 3,
) -> int:
    settings = get_settings()
    raw_dir = settings.raw_data_path
    logs_dir = settings.logs_path
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    labeled_frames: list[pd.DataFrame] = []
    successes = 0

    jobs = (
        ("phishtank", phishtank, "phishtank_feed.json"),
        ("openphish", openphish, "openphish_feed.txt"),
        ("tranco", tranco, "tranco_list.csv"),
    )
    materialized: dict[str, Path] = {}
    for name, source, filename in jobs:
        if not source:
            append_collection_log(logs_dir, name, 0, "skipped", "Nguồn chưa được cấu hình")
            continue
        try:
            destination = raw_dir / f"{stamp}_{filename}"
            materialized[name] = materialize_feed(source, destination, settings.feed_timeout)
        except Exception as exc:
            logger.exception("Download failed for %s", name)
            append_collection_log(logs_dir, name, 0, "failed", str(exc))

    if "phishtank" in materialized:
        try:
            frame = read_phishtank(materialized["phishtank"])
            save_phishtank(frame, raw_dir, stamp)
            labeled_frames.append(frame)
            append_collection_log(logs_dir, "phishtank", len(frame), "success")
            successes += 1
        except Exception as exc:
            logger.exception("PhishTank parse failed")
            append_collection_log(logs_dir, "phishtank", 0, "failed", str(exc))

    if "openphish" in materialized:
        try:
            frame = read_openphish(materialized["openphish"])
            save_openphish(frame, raw_dir, stamp)
            labeled_frames.append(frame)
            append_collection_log(logs_dir, "openphish", len(frame), "success")
            successes += 1
        except Exception as exc:
            logger.exception("OpenPhish parse failed")
            append_collection_log(logs_dir, "openphish", 0, "failed", str(exc))

    if "tranco" in materialized:
        try:
            frame = read_tranco(materialized["tranco"], top_n=top_n)
            save_tranco(frame, raw_dir, stamp)
            labeled_frames.append(frame[["url", "label", "source", "collected_at", "domain"]])
            append_collection_log(logs_dir, "tranco", len(frame), "success")
            successes += 1
            if deep_paths > 0 and not frame.empty:
                deep_frame = _deep_path_frame(frame["domain"], deep_paths)
                deep_path = raw_dir / f"tranco_deep_paths_{stamp}.parquet"
                deep_frame.to_parquet(deep_path, index=False)
                labeled_frames.append(deep_frame)
                append_collection_log(logs_dir, "tranco_deep_path", len(deep_frame), "success")
        except Exception as exc:
            logger.exception("Tranco parse failed")
            append_collection_log(logs_dir, "tranco", 0, "failed", str(exc))

    if labeled_frames:
        combined = pd.concat(labeled_frames, ignore_index=True)
        combined_path = raw_dir / f"labeled_urls_{stamp}.parquet"
        combined.to_parquet(combined_path, index=False)
        latest = raw_dir / "labeled_urls_latest.parquet"
        combined.to_parquet(latest, index=False)
        logger.info("Wrote %s rows to %s", len(combined), combined_path)
    return 0 if successes else 1


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Thu thập URL phishing và URL lành tính.")
    parser.add_argument("--phishtank", default=settings.phishtank_feed)
    parser.add_argument("--openphish", default=settings.openphish_feed)
    parser.add_argument("--tranco", default=settings.tranco_list)
    parser.add_argument("--top-n", type=int, default=50_000)
    parser.add_argument("--deep-paths", type=int, default=3)
    parser.add_argument("--skip-openphish", action="store_true")
    args = parser.parse_args()
    openphish = "" if args.skip_openphish else args.openphish
    raise SystemExit(
        run_collection(
            phishtank=args.phishtank,
            openphish=openphish,
            tranco=args.tranco,
            top_n=args.top_n,
            deep_paths=args.deep_paths,
        )
    )


if __name__ == "__main__":
    main()
