"""Huấn luyện và suy luận của cả 4 mô hình trên dữ liệu giả lập."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import reset_settings
from src.features.extractor import FEATURE_COLUMNS
from src.modeling.dataset import domain_disjoint_split, make_synthetic_frame
from src.modeling.evaluator import evaluate_models
from src.modeling.leakage_detector import audit_single_feature_leakage
from src.modeling.trainer import (
    build_decision_tree,
    build_logistic_regression,
    build_random_forest,
    build_xgboost,
    load_trained_bundle,
    main as train_main,
    positive_proba,
)


def _redirect_outputs(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("PROCESSED_DATA_DIR", str(tmp_path / "processed"))
    monkeypatch.setenv("REPORTS_DIR", str(tmp_path / "reports"))
    monkeypatch.setenv("RAW_DATA_DIR", str(tmp_path / "raw"))
    monkeypatch.setenv("LOGS_DIR", str(tmp_path / "logs"))
    reset_settings()


def test_model_hyperparameters_match_specification():
    logistic = build_logistic_regression()
    assert logistic.C == 1.0
    assert logistic.solver == "lbfgs"
    assert logistic.class_weight == "balanced"
    tree = build_decision_tree()
    assert tree.max_depth == 10
    assert tree.min_samples_leaf == 10
    forest = build_random_forest()
    assert forest.n_estimators == 200
    assert forest.max_depth == 15
    champion = build_xgboost()
    assert champion.n_estimators == 300
    assert champion.learning_rate == 0.05
    assert champion.max_depth == 6
    assert champion.tree_method == "hist"


def test_domain_disjoint_split_has_no_shared_domain():
    frame = make_synthetic_frame(n_domains=40, urls_per_domain=2, random_state=7)
    bundle = domain_disjoint_split(frame, random_state=7)
    groups = [
        set(bundle.train["registered_domain"]),
        set(bundle.validation["registered_domain"]),
        set(bundle.test["registered_domain"]),
    ]
    assert groups[0].isdisjoint(groups[1])
    assert groups[0].isdisjoint(groups[2])
    assert groups[1].isdisjoint(groups[2])
    if bundle.holdout is not None:
        holdout_domains = set(bundle.holdout["registered_domain"])
        assert holdout_domains.isdisjoint(groups[0])
        assert holdout_domains.isdisjoint(groups[1])
        assert holdout_domains.isdisjoint(groups[2])
    for part in (bundle.train, bundle.validation, bundle.test):
        assert set(FEATURE_COLUMNS).issubset(part.columns)


def test_single_feature_probe_warns_on_direct_label_copy():
    labels = np.array([0] * 20 + [1] * 20)
    features = pd.DataFrame(
        {
            "f_leak": labels.astype(float),
            "f_noise": np.random.default_rng(1).integers(0, 2, size=40),
        }
    )
    with pytest.warns(UserWarning, match="f_leak"):
        report = audit_single_feature_leakage(features, pd.Series(labels))
    leaked = report.loc[report["feature"] == "f_leak", "auc"].iloc[0]
    assert leaked > 0.85


def test_four_models_emit_valid_probabilities(tmp_path, monkeypatch):
    _redirect_outputs(monkeypatch, tmp_path)
    train_main(["--synthetic", "--domains", "48", "--urls-per-domain", "2"])
    trained = load_trained_bundle(tmp_path / "models")
    assert set(trained["models"]) == {
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "xgboost",
    }
    sample = pd.read_parquet(tmp_path / "processed" / "split_test.parquet").head(25)
    for name, model in trained["models"].items():
        probabilities = positive_proba(name, model, trained["preprocessor"], sample)
        assert probabilities.shape == (len(sample),)
        assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))

    metrics = evaluate_models(tmp_path / "processed", tmp_path / "models", tmp_path / "reports")
    assert list(metrics["Model Name"]) == [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "XGBoost",
    ]
    assert (tmp_path / "reports" / "comparison_roc_curve.png").exists()
    assert (tmp_path / "reports" / "comparison_pr_curve.png").exists()
    assert (tmp_path / "reports" / "model_comparison_report.md").exists()
    assert (tmp_path / "reports" / "feature_importance_xgb.png").exists()
