"""Thu thập feed cục bộ, deep path và nhật ký."""

from __future__ import annotations

import gzip
import json
import zipfile
from pathlib import Path

import pandas as pd

from src.config import reset_settings
from src.data_collection.collector_openphish import read_openphish
from src.data_collection.collector_phishtank import read_phishtank
from src.data_collection.collector_tranco import read_tranco
from src.data_collection.deep_path_crawler import generate_deep_paths, paths_from_html
from src.data_collection.run_collection import run_collection


def test_phishtank_keeps_only_verified_records(tmp_path: Path):
    payload = [
        {
            "url": "http://phish.example/a",
            "verified": "yes",
            "target": "Bank",
            "submission_time": "2026-01-01T00:00:00Z",
            "verification_time": "2026-01-01T01:00:00Z",
        },
        {"url": "http://unverified.example", "verified": "no", "target": "Other"},
    ]
    path = tmp_path / "phishtank.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle)
    frame = read_phishtank(path)
    assert list(frame["url"]) == ["http://phish.example/a"]
    assert int(frame.loc[0, "label"]) == 1
    assert frame.loc[0, "target"] == "Bank"


def test_openphish_skips_blank_lines(tmp_path: Path):
    path = tmp_path / "feed.txt"
    path.write_text("# comment\n\nhttp://bad.example/a\nnot-a-url\nhttps://bad.example/b\n", encoding="utf-8")
    frame = read_openphish(path)
    assert list(frame["url"]) == ["http://bad.example/a", "https://bad.example/b"]
    assert set(frame["label"]) == {1}


def test_tranco_top_n_and_zip(tmp_path: Path):
    csv_path = tmp_path / "tranco.csv"
    csv_path.write_text("rank,domain\n1,a.com\n2,b.com\n3,c.com\n", encoding="utf-8")
    frame = read_tranco(csv_path, top_n=2)
    assert list(frame["domain"]) == ["a.com", "b.com"]
    assert list(frame["label"]) == [0, 0]

    zip_path = tmp_path / "top-1m.csv.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("top-1m.csv", "1,z.com\n2,y.com\n")
    zipped = read_tranco(zip_path, top_n=1)
    assert list(zipped["domain"]) == ["z.com"]


def test_deep_paths_are_local_and_capped():
    urls = generate_deep_paths("example.com", per_domain=3)
    assert len(urls) == 3
    assert len(set(urls)) == 3
    assert all(url.startswith("https://example.com/") for url in urls)
    assert all(url.count("/") >= 3 for url in urls)

    html = """
    <a href="/news/2024/story">news</a>
    <a href="https://evil.test/steal">external</a>
    <a href="https://www.example.com/help/faq">help</a>
    <a href="mailto:person@example.com">mail</a>
    <a href="/">root</a>
    """
    selected = paths_from_html("example.com", html, per_domain=3)
    assert len(selected) == 2
    assert all("evil.test" not in url for url in selected)
    assert all("example.com" in url for url in selected)


def test_run_collection_writes_log(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("RAW_DATA_DIR", str(tmp_path / "raw"))
    monkeypatch.setenv("LOGS_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("PROCESSED_DATA_DIR", str(tmp_path / "processed"))
    monkeypatch.setenv("REPORTS_DIR", str(tmp_path / "reports"))
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "models"))
    reset_settings()
    phish = tmp_path / "phish.json"
    phish.write_text(
        json.dumps([{"url": "http://phish.example/a", "verified": "yes", "target": "Bank"}]),
        encoding="utf-8",
    )
    tranco = tmp_path / "tranco.csv"
    tranco.write_text("1,example.com\n2,iana.org\n", encoding="utf-8")
    code = run_collection(phishtank=str(phish), openphish="", tranco=str(tranco), top_n=2, deep_paths=3)
    assert code == 0
    log = pd.read_csv(tmp_path / "logs" / "data_collection_log.csv")
    assert {"phishtank", "tranco", "tranco_deep_path", "openphish"}.issubset(set(log["source_name"]))
    assert int(log.loc[log["source_name"] == "tranco_deep_path", "records_count"].iloc[0]) == 6
    assert (tmp_path / "raw" / "labeled_urls_latest.parquet").exists()
