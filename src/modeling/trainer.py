"""Huấn luyện Logistic Regression, Decision Tree, Random Forest và XGBoost."""

from __future__ import annotations

import argparse
import json
import logging
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import get_settings
from src.features.extractor import FEATURE_COLUMNS
from src.modeling.dataset import (
    SplitBundle,
    domain_disjoint_split,
    load_processed_frame,
    make_synthetic_frame,
    save_splits,
)
from src.modeling.leakage_detector import audit_single_feature_leakage

logger = logging.getLogger(__name__)

MODEL_FILES = {
    "logistic_regression": "logistic_regression.joblib",
    "decision_tree": "decision_tree.joblib",
    "random_forest": "random_forest.joblib",
    "xgboost": "xgboost_model.json",
}


def build_logistic_regression() -> LogisticRegression:
    return LogisticRegression(
        max_iter=1000,
        C=1.0,
        solver="lbfgs",
        class_weight="balanced",
        random_state=42,
    )


def build_decision_tree() -> DecisionTreeClassifier:
    return DecisionTreeClassifier(
        max_depth=10,
        min_samples_split=20,
        min_samples_leaf=10,
        criterion="gini",
        random_state=42,
    )


def build_random_forest() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_split=10,
        n_jobs=-1,
        random_state=42,
    )


def build_xgboost(early_stopping_rounds: int | None = 20) -> xgb.XGBClassifier:
    """Champion model. Early stopping (patience 20) là tham số constructor từ XGBoost 2/3."""
    return xgb.XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        gamma=0.2,
        reg_lambda=1.5,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        eval_metric=["logloss", "auc"],
        early_stopping_rounds=early_stopping_rounds,
        random_state=42,
    )


def feature_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in FEATURE_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError("Thiếu đặc trưng: " + ", ".join(missing))
    return frame.loc[:, FEATURE_COLUMNS].astype(float)


def fit_preprocessor(x_train: pd.DataFrame) -> dict[str, object]:
    """Imputer cho LR/DT/RF. Scaler chỉ dùng cho Logistic Regression."""
    prepared = x_train.copy()
    for column in prepared.columns:
        if prepared[column].isna().all():
            prepared[column] = 0.0
    imputer = SimpleImputer(strategy="median")
    imputer.fit(prepared)
    statistics = np.asarray(imputer.statistics_, dtype=float)
    imputer.statistics_ = np.where(np.isnan(statistics), 0.0, statistics)
    imputed = imputer.transform(x_train)
    scaler = StandardScaler()
    scaler.fit(imputed)
    return {"imputer": imputer, "scaler": scaler, "feature_columns": list(FEATURE_COLUMNS)}


def positive_proba(
    model_name: str,
    model: object,
    preprocessor: dict[str, object] | None,
    frame: pd.DataFrame,
) -> np.ndarray:
    """Xác suất lớp phishing (nhãn 1). XGBoost nhận NaN; các mô hình còn lại đi qua imputer."""
    matrix = feature_matrix(frame)
    if model_name == "xgboost":
        probabilities = model.predict_proba(matrix)
        return _positive_column(model, probabilities)
    if preprocessor is None:
        raise RuntimeError("Thiếu preprocessor_pipeline.joblib cho mô hình scikit-learn")
    imputed = preprocessor["imputer"].transform(matrix)
    if model_name == "logistic_regression":
        transformed = preprocessor["scaler"].transform(imputed)
    else:
        transformed = imputed
    probabilities = model.predict_proba(transformed)
    return _positive_column(model, probabilities)


def _positive_column(model: object, probabilities: np.ndarray) -> np.ndarray:
    classes = list(getattr(model, "classes_", [0, 1]))
    if 1 not in classes:
        raise RuntimeError("Mô hình không có lớp dương (nhãn 1)")
    return probabilities[:, classes.index(1)]


def _fit_xgboost(x_train: pd.DataFrame, y_train: pd.Series, x_val: pd.DataFrame, y_val: pd.Series) -> xgb.XGBClassifier:
    use_stopping = int(y_val.nunique()) >= 2
    model = build_xgboost(early_stopping_rounds=20 if use_stopping else None)
    if use_stopping:
        model.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)
    else:
        model.fit(x_train, y_train, verbose=False)
    return model


def train_bundle(bundle: SplitBundle, model_dir: Path, reports_dir: Path) -> dict[str, object]:
    model_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    x_train = feature_matrix(bundle.train)
    y_train = bundle.train["label"].astype(int)
    x_val = feature_matrix(bundle.validation)
    y_val = bundle.validation["label"].astype(int)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        leakage = audit_single_feature_leakage(x_train, y_train, x_val, y_val)
    leakage_path = reports_dir / "leakage_audit.csv"
    leakage.to_csv(leakage_path, index=False)
    for warning in caught:
        logger.warning("%s", warning.message)

    preprocessor = fit_preprocessor(x_train)
    joblib.dump(preprocessor, model_dir / "preprocessor_pipeline.joblib")
    imputed_train = preprocessor["imputer"].transform(x_train)
    scaled_train = preprocessor["scaler"].transform(imputed_train)

    timings: dict[str, float] = {}
    models: dict[str, object] = {}

    started = time.perf_counter()
    logistic = build_logistic_regression()
    logistic.fit(scaled_train, y_train)
    timings["logistic_regression"] = time.perf_counter() - started
    models["logistic_regression"] = logistic
    joblib.dump(logistic, model_dir / MODEL_FILES["logistic_regression"])

    started = time.perf_counter()
    tree = build_decision_tree()
    tree.fit(imputed_train, y_train)
    timings["decision_tree"] = time.perf_counter() - started
    models["decision_tree"] = tree
    joblib.dump(tree, model_dir / MODEL_FILES["decision_tree"])

    started = time.perf_counter()
    forest = build_random_forest()
    forest.fit(imputed_train, y_train)
    timings["random_forest"] = time.perf_counter() - started
    models["random_forest"] = forest
    joblib.dump(forest, model_dir / MODEL_FILES["random_forest"])

    started = time.perf_counter()
    champion = _fit_xgboost(x_train, y_train, x_val, y_val)
    timings["xgboost"] = time.perf_counter() - started
    models["xgboost"] = champion
    champion.save_model(model_dir / MODEL_FILES["xgboost"])

    metadata = {
        "project": "phishing-url-defense",
        "version": "1.0.0",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "classification_threshold": get_settings().classification_threshold,
        "feature_columns": list(FEATURE_COLUMNS),
        "champion_model": "xgboost",
        "split_counts": {
            "train": int(len(bundle.train)),
            "validation": int(len(bundle.validation)),
            "test": int(len(bundle.test)),
            "time_holdout": int(len(bundle.holdout)) if bundle.holdout is not None else 0,
        },
        "models": {
            name: {"file": MODEL_FILES[name], "train_seconds": round(seconds, 4)}
            for name, seconds in timings.items()
        },
        "notes": (
            "XGBoost được huấn luyện trên giá trị NaN. "
            "Decision Tree và Random Forest dùng median imputer. "
            "StandardScaler chỉ áp dụng cho Logistic Regression. "
            "Tập train/validation/test không dùng chung registered domain."
        ),
    }
    (model_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info("Đã lưu 4 mô hình vào %s", model_dir)
    return metadata


def load_trained_bundle(model_dir: Path) -> dict[str, object]:
    models: dict[str, object] = {}
    for name in ("logistic_regression", "decision_tree", "random_forest"):
        path = model_dir / MODEL_FILES[name]
        if path.exists():
            models[name] = joblib.load(path)
    xgb_path = model_dir / MODEL_FILES["xgboost"]
    if xgb_path.exists():
        champion = xgb.XGBClassifier()
        champion.load_model(xgb_path)
        models["xgboost"] = champion
    preprocessor_path = model_dir / "preprocessor_pipeline.joblib"
    preprocessor = joblib.load(preprocessor_path) if preprocessor_path.exists() else None
    metadata_path = model_dir / "model_metadata.json"
    metadata: dict[str, object] = {}
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return {"models": models, "preprocessor": preprocessor, "metadata": metadata}


def train_from_frame(frame: pd.DataFrame, model_dir: Path, processed_dir: Path, reports_dir: Path) -> dict[str, object]:
    bundle = domain_disjoint_split(frame)
    save_splits(bundle, processed_dir)
    logger.info(
        "Split domain-disjoint: train=%s validation=%s test=%s holdout=%s",
        len(bundle.train),
        len(bundle.validation),
        len(bundle.test),
        0 if bundle.holdout is None else len(bundle.holdout),
    )
    return train_bundle(bundle, model_dir, reports_dir)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Huấn luyện 4 mô hình phát hiện URL lừa đảo.")
    parser.add_argument("--synthetic", action="store_true", help="Sinh dữ liệu giả lập rồi huấn luyện.")
    parser.add_argument("--domains", type=int, default=80)
    parser.add_argument("--urls-per-domain", type=int, default=3)
    args = parser.parse_args(argv)
    settings = get_settings()
    processed_dir = settings.processed_data_path
    processed_dir.mkdir(parents=True, exist_ok=True)
    if args.synthetic:
        synthetic = make_synthetic_frame(n_domains=args.domains, urls_per_domain=args.urls_per_domain)
        destination = processed_dir / "synthetic_features.parquet"
        synthetic.to_parquet(destination, index=False)
        logger.info("Đã ghi dữ liệu giả lập %s dòng vào %s", len(synthetic), destination)

    frame = load_processed_frame(processed_dir)
    if frame.empty:
        raise SystemExit(
            "Không có dữ liệu trong data/processed. "
            "Hãy chạy featurize hoặc `python -m src.modeling.trainer --synthetic`."
        )
    train_from_frame(frame, settings.model_path, processed_dir, settings.reports_path)


if __name__ == "__main__":
    main()
