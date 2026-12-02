"""Single-Feature Classifier Probe để phát hiện đặc trưng có nguy cơ rò rỉ nhãn."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

LEAKAGE_AUC_LIMIT = 0.85
LEAKY_COLUMN_NAMES = {
    "url",
    "registered_domain",
    "domain",
    "host",
    "collected_at",
    "submission_time",
    "verification_time",
    "source",
    "target",
    "label",
}


def audit_single_feature_leakage(
    X: pd.DataFrame,
    y: pd.Series,
    X_test: pd.DataFrame | None = None,
    y_test: pd.Series | None = None,
) -> pd.DataFrame:
    """Huấn luyện cây một tầng trên từng cột và tính AUC.

    Nếu `X_test` không được truyền, hàm tự chia tập truyền vào theo tỉ lệ 70/30.
    AUC > 0.85 phát UserWarning để điều tra label leakage.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X phải là pandas DataFrame để giữ tên đặc trưng")
    leaked = sorted(set(X.columns).intersection(LEAKY_COLUMN_NAMES))
    if leaked:
        warnings.warn(
            "Ma trận đặc trưng đang chứa cột dễ rò rỉ nhãn: " + ", ".join(leaked),
            UserWarning,
            stacklevel=2,
        )

    labels = pd.Series(y).reset_index(drop=True).astype(int)
    features = X.reset_index(drop=True)
    if X_test is None or y_test is None:
        if labels.nunique() < 2 or len(features) < 8:
            warnings.warn("Không đủ dữ liệu hai lớp để chạy leakage probe", UserWarning, stacklevel=2)
            return pd.DataFrame(columns=["feature", "auc", "status"])
        features, X_test, labels, y_test = train_test_split(
            features,
            labels,
            test_size=0.30,
            random_state=42,
            stratify=labels,
        )
    else:
        X_test = X_test.reset_index(drop=True)
        y_test = pd.Series(y_test).reset_index(drop=True).astype(int)

    rows: list[dict[str, object]] = []
    for column in features.columns:
        if column in LEAKY_COLUMN_NAMES:
            continue
        auc, status = _probe_column(features[column], labels, X_test[column], y_test)
        rows.append({"feature": column, "auc": auc, "status": status})
        if status == "ok" and auc > LEAKAGE_AUC_LIMIT:
            warnings.warn(
                f"Đặc trưng '{column}' đạt AUC={auc:.3f} > {LEAKAGE_AUC_LIMIT:.2f}. "
                "Kiểm tra nguy cơ rò rỉ nhãn trước khi đưa vào mô hình.",
                UserWarning,
                stacklevel=2,
            )

    report = pd.DataFrame(rows)
    if report.empty:
        return report
    return report.sort_values("auc", ascending=False, na_position="last").reset_index(drop=True)


def _probe_column(
    train_values: pd.Series,
    y_train: pd.Series,
    test_values: pd.Series,
    y_test: pd.Series,
) -> tuple[float, str]:
    if y_train.nunique() < 2 or y_test.nunique() < 2:
        return float("nan"), "single_class"
    observed = train_values.dropna()
    if observed.empty or observed.nunique() <= 1:
        return float("nan"), "constant"
    median = float(observed.median())
    x_train = train_values.fillna(median).to_numpy(dtype=float).reshape(-1, 1)
    x_test = test_values.fillna(median).to_numpy(dtype=float).reshape(-1, 1)
    stump = DecisionTreeClassifier(max_depth=1, random_state=42)
    stump.fit(x_train, y_train)
    proba = stump.predict_proba(x_test)
    classes = list(stump.classes_)
    if 1 not in classes:
        return float("nan"), "missing_positive_class"
    try:
        auc = float(roc_auc_score(y_test, proba[:, classes.index(1)]))
    except ValueError:
        return float("nan"), "undefined_auc"
    return auc, "ok"
