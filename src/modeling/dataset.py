"""Đọc dữ liệu đã xử lý và chia Domain-Disjoint theo registered domain."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.features.extractor import FEATURE_COLUMNS, URLExtractor
from src.features.lexical import registered_domain_of

LABEL_MAP = {
    "1": 1,
    "0": 0,
    "true": 1,
    "false": 0,
    "phishing": 1,
    "malicious": 1,
    "bad": 1,
    "benign": 0,
    "legitimate": 0,
    "safe": 0,
    "good": 0,
}

SPLIT_FILES = {
    "train": "split_train.parquet",
    "validation": "split_validation.parquet",
    "test": "split_test.parquet",
    "holdout": "holdout_time.parquet",
}


@dataclass
class SplitBundle:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    holdout: pd.DataFrame | None


def normalize_labels(series: pd.Series) -> pd.Series:
    def convert(value: object) -> int:
        if pd.isna(value):
            raise ValueError("Có nhãn bị thiếu")
        if isinstance(value, (int, np.integer)):
            return int(value)
        if isinstance(value, float) and value in (0.0, 1.0):
            return int(value)
        key = str(value).strip().lower()
        if key not in LABEL_MAP:
            raise ValueError(f"Nhãn không được hỗ trợ: {value}")
        label = LABEL_MAP[key]
        if label not in (0, 1):
            raise ValueError(f"Nhãn phải là 0 hoặc 1, nhận được {label}")
        return label

    return series.map(convert).astype(int)


def load_processed_frame(directory: Path) -> pd.DataFrame:
    """Nối các parquet đã xử lý, bỏ qua các file split và holdout do trainer ghi ra."""
    if not directory.exists():
        return pd.DataFrame()
    frames: list[pd.DataFrame] = []
    reserved = set(SPLIT_FILES.values())
    for path in sorted(directory.glob("*.parquet")):
        if path.name in reserved or path.name.startswith("split_"):
            continue
        frames.append(pd.read_parquet(path))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def ensure_features(frame: pd.DataFrame, use_network: bool = False) -> pd.DataFrame:
    missing = [column for column in FEATURE_COLUMNS if column not in frame.columns]
    if not missing:
        return frame
    if "url" not in frame.columns:
        raise ValueError("Dữ liệu cần cột url hoặc đủ các cột đặc trưng")
    extracted = URLExtractor(use_network=use_network).extract_dataframe(
        frame["url"].astype(str),
        use_network=use_network,
    )
    overlap = [column for column in FEATURE_COLUMNS if column in frame.columns]
    base = frame.drop(columns=overlap).reset_index(drop=True)
    return pd.concat([base, extracted], axis=1)


def _both_classes(frame: pd.DataFrame) -> bool:
    return frame["label"].nunique() >= 2 and len(frame) >= 2


def _assert_disjoint(*frames: pd.DataFrame) -> None:
    seen: set[str] = set()
    for frame in frames:
        domains = set(frame["registered_domain"].astype(str))
        overlap = seen.intersection(domains)
        if overlap:
            sample = ", ".join(sorted(overlap)[:5])
            raise RuntimeError(f"Domain-Disjoint Split thất bại, domain bị lặp: {sample}")
        seen.update(domains)


def _time_holdout(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    if "collected_at" not in frame.columns:
        return frame, None
    times = pd.to_datetime(frame["collected_at"], utc=True, errors="coerce")
    if int(times.notna().sum()) < 10:
        return frame, None
    cutoff = times.quantile(0.85)
    if pd.isna(cutoff):
        return frame, None
    late_domains = set(frame.loc[times >= cutoff, "registered_domain"].astype(str))
    all_domains = set(frame["registered_domain"].astype(str))
    if not late_domains or late_domains == all_domains:
        return frame, None
    holdout = frame.loc[frame["registered_domain"].astype(str).isin(late_domains)].copy()
    modeling = frame.loc[~frame["registered_domain"].astype(str).isin(late_domains)].copy()
    if modeling["registered_domain"].nunique() < 10 or holdout.empty:
        return frame, None
    return modeling, holdout


def _split_once(modeling: pd.DataFrame, random_state: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    groups = modeling["registered_domain"].astype(str)
    outer = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=random_state)
    train_idx, temp_idx = next(outer.split(modeling, modeling["label"], groups))
    train = modeling.iloc[train_idx]
    temp = modeling.iloc[temp_idx]
    inner = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=random_state)
    val_rel, test_rel = next(inner.split(temp, temp["label"], temp["registered_domain"].astype(str)))
    validation = temp.iloc[val_rel]
    test = temp.iloc[test_rel]
    return (
        train.reset_index(drop=True),
        validation.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def domain_disjoint_split(frame: pd.DataFrame, random_state: int = 42) -> SplitBundle:
    """Chia 70/15/15 theo nhóm registered domain. Không domain nào nằm ở hai tập."""
    if "label" not in frame.columns:
        raise ValueError("Thiếu cột label")
    prepared = ensure_features(frame)
    prepared = prepared.copy()
    prepared["label"] = normalize_labels(prepared["label"])
    if "url" not in prepared.columns:
        raise ValueError("Thiếu cột url để xác định registered domain")
    prepared["registered_domain"] = prepared["url"].map(registered_domain_of)
    modeling, holdout = _time_holdout(prepared)
    if modeling["registered_domain"].nunique() < 10:
        raise ValueError("Cần ít nhất 10 registered domain khác nhau để chia tập")

    last_error: Exception | None = None
    for attempt in range(6):
        train, validation, test = _split_once(modeling, random_state + attempt)
        try:
            _assert_disjoint(train, validation, test)
        except RuntimeError as exc:
            last_error = exc
            continue
        if _both_classes(train) and _both_classes(validation) and _both_classes(test):
            return SplitBundle(train=train, validation=validation, test=test, holdout=holdout)
    if last_error:
        raise last_error
    raise ValueError("Không tạo được tập train/validation/test còn đủ cả hai nhãn")


def save_splits(bundle: SplitBundle, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    bundle.train.to_parquet(directory / SPLIT_FILES["train"], index=False)
    bundle.validation.to_parquet(directory / SPLIT_FILES["validation"], index=False)
    bundle.test.to_parquet(directory / SPLIT_FILES["test"], index=False)
    if bundle.holdout is not None and not bundle.holdout.empty:
        bundle.holdout.to_parquet(directory / SPLIT_FILES["holdout"], index=False)


def load_saved_splits(directory: Path) -> SplitBundle:
    required = ("train", "validation", "test")
    missing = [SPLIT_FILES[name] for name in required if not (directory / SPLIT_FILES[name]).exists()]
    if missing:
        joined = ", ".join(missing)
        raise FileNotFoundError(f"Chưa có tập đã chia ({joined}). Hãy chạy python -m src.modeling.trainer trước.")
    holdout_path = directory / SPLIT_FILES["holdout"]
    holdout = pd.read_parquet(holdout_path) if holdout_path.exists() else None
    return SplitBundle(
        train=pd.read_parquet(directory / SPLIT_FILES["train"]),
        validation=pd.read_parquet(directory / SPLIT_FILES["validation"]),
        test=pd.read_parquet(directory / SPLIT_FILES["test"]),
        holdout=holdout,
    )


def make_synthetic_frame(
    n_domains: int = 80,
    urls_per_domain: int = 3,
    random_state: int = 42,
) -> pd.DataFrame:
    """Bộ dữ liệu giả lập để kiểm thử pipeline khi chưa có feed thật.

    Tín hiệu phishing có nhiễu. Nhãn gắn theo domain, đúng giả định Domain-Disjoint Split.
    """
    if n_domains < 20 or urls_per_domain < 1:
        raise ValueError("Synthetic dataset cần ít nhất 20 domain và 1 URL mỗi domain")
    rng = np.random.default_rng(random_state)
    common_tlds = ("com", "org", "net", "edu", "vn")
    risky_tlds = ("xyz", "top", "tk")
    benign_paths = ("", "about", "news/2024/story", "products/item", "help/faq", "company/team")
    phish_paths = ("login/verify", "account/confirm", "secure/update", "signin", "banking/account", "index")
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    domain_ids = rng.permutation(n_domains)
    label_flags = np.zeros(n_domains, dtype=int)
    label_flags[n_domains // 2 :] = 1
    rng.shuffle(label_flags)
    urls: list[str] = []
    labels: list[int] = []
    collected: list[str] = []
    for domain_id, label in zip(domain_ids, label_flags):
        # Số trong tên miền không được gắn với nhãn, nếu không entropy/độ dài sẽ rò nhãn.
        label = int(label)
        if label == 1 and rng.random() < 0.35:
            tld = str(rng.choice(risky_tlds))
        elif label == 0 and rng.random() < 0.1:
            tld = str(rng.choice(risky_tlds))
        else:
            tld = str(rng.choice(common_tlds))
        domain = f"site{int(domain_id)}.{tld}"
        moment = base + timedelta(days=int(rng.integers(0, 42)), hours=int(rng.integers(0, 23)))
        stamp = moment.isoformat()
        for _ in range(urls_per_domain):
            use_phish_style = (label == 1 and rng.random() < 0.62) or (label == 0 and rng.random() < 0.18)
            path = str(rng.choice(phish_paths if use_phish_style else benign_paths))
            host = f"www.{domain}" if rng.random() < 0.25 else domain
            if path:
                url = f"https://{host}/{path}"
            else:
                url = f"https://{host}/"
            if rng.random() < 0.3:
                url = f"{url}?id={int(rng.integers(10, 99999))}"
            urls.append(url)
            labels.append(label)
            collected.append(stamp)

    meta = pd.DataFrame(
        {
            "url": urls,
            "label": labels,
            "source": "synthetic",
            "collected_at": collected,
        }
    )
    features = URLExtractor(use_network=False).extract_dataframe(meta["url"], use_network=False)
    frame = pd.concat([meta, features], axis=1)
    count = len(frame)
    label_array = frame["label"].to_numpy()
    age = rng.normal(900, 350, size=count) - label_array * 180
    frame["f_domain_age_days"] = np.clip(age, 1, None)
    frame.loc[rng.random(count) < 0.08, "f_domain_age_days"] = np.nan
    frame["f_dns_ttl"] = rng.integers(30, 7200, size=count).astype(float)
    frame.loc[rng.random(count) < 0.05, "f_dns_ttl"] = np.nan
    frame["f_dns_has_a_record"] = rng.integers(0, 2, size=count).astype(float)
    frame["f_dns_ip_count"] = rng.integers(0, 4, size=count).astype(float)
    frame["f_dns_has_mx_record"] = np.where(rng.random(count) > 0.35 + 0.15 * label_array, 1.0, 0.0)
    return frame
