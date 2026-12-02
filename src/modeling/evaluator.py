"""So sánh hiệu năng 4 mô hình và xuất báo cáo, biểu đồ."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import get_settings
from src.modeling.dataset import load_saved_splits
from src.modeling.trainer import load_trained_bundle, positive_proba

logger = logging.getLogger(__name__)

DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}
MODEL_ORDER = ("logistic_regression", "decision_tree", "random_forest", "xgboost")
METRIC_COLUMNS = [
    "Model Name",
    "Accuracy",
    "Precision",
    "Recall",
    "F1-Score",
    "ROC-AUC",
    "PR-AUC",
    "Recall @ FPR <= 0.1%",
    "Training Time (seconds)",
    "Inference Latency (ms per 1,000 samples)",
]


def recall_at_max_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float = 0.001) -> float:
    """Recall cao nhất khi tỉ lệ báo động giả không vượt ngưỡng."""
    if len(np.unique(y_true)) < 2:
        return float("nan")
    fpr, tpr, _thresholds = roc_curve(y_true, scores)
    eligible = fpr <= max_fpr + 1e-12
    if not np.any(eligible):
        return 0.0
    return float(np.max(tpr[eligible]))


def _safe_binary_metric(function, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    try:
        return float(function(y_true, y_pred, zero_division=0))
    except TypeError:
        return float(function(y_true, y_pred))
    except ValueError:
        return float("nan")


def _safe_score_metric(function, y_true: np.ndarray, scores: np.ndarray) -> float:
    try:
        return float(function(y_true, scores))
    except ValueError:
        return float("nan")


def inference_latency_ms_per_thousand(predict, frame: pd.DataFrame) -> float:
    """Thời gian predict_proba quy về 1.000 dòng.

    Lặp batch cho đủ ít nhất 1.000 dự đoán để chi phí khởi tạo thread không át mất thời gian suy luận.
    """
    if frame.empty:
        return float("nan")
    repeats = max(1, (1000 + len(frame) - 1) // len(frame))
    batch = pd.concat([frame] * repeats, ignore_index=True) if repeats > 1 else frame
    predict(frame.head(min(32, len(frame))))
    started = time_perf()
    predict(batch)
    elapsed = time_perf() - started
    return float(elapsed / len(batch) * 1_000_000)


def time_perf() -> float:
    import time

    return time.perf_counter()


def evaluate_models(processed_dir: Path, model_dir: Path, reports_dir: Path) -> pd.DataFrame:
    bundle = load_saved_splits(processed_dir)
    trained = load_trained_bundle(model_dir)
    models: dict[str, object] = trained["models"]
    preprocessor = trained["preprocessor"]
    metadata = trained["metadata"] or {}
    reports_dir.mkdir(parents=True, exist_ok=True)

    y_test = bundle.test["label"].to_numpy(dtype=int)
    y_train = bundle.train["label"].to_numpy(dtype=int)
    rows: list[dict[str, float | str]] = []
    curves: dict[str, np.ndarray] = {}
    train_f1: dict[str, float] = {}

    for name in MODEL_ORDER:
        model = models.get(name)
        if model is None:
            logger.warning("Bỏ qua %s vì chưa có file mô hình", name)
            continue

        def predict(frame: pd.DataFrame, model_name: str = name, estimator: object = model) -> np.ndarray:
            return positive_proba(model_name, estimator, preprocessor, frame)

        scores = predict(bundle.test)
        train_scores = predict(bundle.train)
        curves[name] = scores
        train_f1[name] = _safe_binary_metric(f1_score, y_train, (train_scores >= 0.5).astype(int))
        predictions = (scores >= 0.5).astype(int)
        train_seconds = (
            metadata.get("models", {}).get(name, {}).get("train_seconds", float("nan"))
            if isinstance(metadata.get("models", {}), dict)
            else float("nan")
        )
        rows.append(
            {
                "Model Name": DISPLAY_NAMES[name],
                "Accuracy": _safe_binary_metric(accuracy_score, y_test, predictions),
                "Precision": _safe_binary_metric(precision_score, y_test, predictions),
                "Recall": _safe_binary_metric(recall_score, y_test, predictions),
                "F1-Score": _safe_binary_metric(f1_score, y_test, predictions),
                "ROC-AUC": _safe_score_metric(roc_auc_score, y_test, scores),
                "PR-AUC": _safe_score_metric(average_precision_score, y_test, scores),
                "Recall @ FPR <= 0.1%": recall_at_max_fpr(y_test, scores),
                "Training Time (seconds)": float(train_seconds),
                "Inference Latency (ms per 1,000 samples)": inference_latency_ms_per_thousand(predict, bundle.test),
                "_key": name,
                "_train_f1": train_f1[name],
            }
        )

    if not rows:
        raise RuntimeError("Không có mô hình nào để đánh giá")

    metrics = pd.DataFrame(rows)
    metrics[METRIC_COLUMNS].to_csv(reports_dir / "model_comparison_metrics.csv", index=False)
    _plot_roc(y_test, curves, reports_dir / "comparison_roc_curve.png")
    _plot_pr(y_test, curves, reports_dir / "comparison_pr_curve.png")
    _plot_bars(metrics, reports_dir / "comparison_metrics_bar.png")
    champion = models.get("xgboost")
    if champion is not None:
        _plot_importance(champion, reports_dir / "feature_importance_xgb.png")
    report = _render_report(metrics, bundle)
    (reports_dir / "model_comparison_report.md").write_text(report, encoding="utf-8")
    logger.info("Đã ghi báo cáo so sánh vào %s", reports_dir)
    return metrics


def _plot_roc(y_true: np.ndarray, curves: dict[str, np.ndarray], destination: Path) -> None:
    sns.set_theme(style="whitegrid")
    figure, axis = plt.subplots(figsize=(8, 6))
    for name in MODEL_ORDER:
        scores = curves.get(name)
        if scores is None or len(np.unique(y_true)) < 2:
            continue
        fpr, tpr, _thresholds = roc_curve(y_true, scores)
        auc = roc_auc_score(y_true, scores)
        axis.plot(fpr, tpr, label=f"{DISPLAY_NAMES[name]} (AUC={auc:.3f})")
    axis.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=1, label="Random")
    axis.set_xlabel("False Positive Rate")
    axis.set_ylabel("True Positive Rate")
    axis.set_title("ROC curve comparison")
    axis.legend(loc="lower right")
    figure.tight_layout()
    figure.savefig(destination, dpi=120)
    plt.close(figure)


def _plot_pr(y_true: np.ndarray, curves: dict[str, np.ndarray], destination: Path) -> None:
    sns.set_theme(style="whitegrid")
    figure, axis = plt.subplots(figsize=(8, 6))
    for name in MODEL_ORDER:
        scores = curves.get(name)
        if scores is None or len(np.unique(y_true)) < 2:
            continue
        precision, recall, _thresholds = precision_recall_curve(y_true, scores)
        average_precision = average_precision_score(y_true, scores)
        axis.plot(recall, precision, label=f"{DISPLAY_NAMES[name]} (AP={average_precision:.3f})")
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_title("Precision-Recall curve comparison")
    axis.legend(loc="lower left")
    figure.tight_layout()
    figure.savefig(destination, dpi=120)
    plt.close(figure)


def _plot_bars(metrics: pd.DataFrame, destination: Path) -> None:
    sns.set_theme(style="whitegrid")
    plot_frame = metrics.melt(
        id_vars=["Model Name"],
        value_vars=["F1-Score", "ROC-AUC"],
        var_name="Metric",
        value_name="Score",
    )
    figure, axis = plt.subplots(figsize=(10, 6))
    sns.barplot(data=plot_frame, x="Model Name", y="Score", hue="Metric", ax=axis)
    axis.set_ylim(0, 1)
    axis.set_title("F1-Score, ROC-AUC and inference latency")
    latency_axis = axis.twinx()
    positions = list(range(len(metrics)))
    latency_axis.plot(
        positions,
        metrics["Inference Latency (ms per 1,000 samples)"],
        color="black",
        marker="o",
        label="Latency",
    )
    latency_axis.set_ylabel("Inference latency (ms / 1,000 samples)")
    handles, labels = axis.get_legend_handles_labels()
    line_handles, line_labels = latency_axis.get_legend_handles_labels()
    axis.legend(handles + line_handles, labels + line_labels, loc="upper right")
    figure.tight_layout()
    figure.savefig(destination, dpi=120)
    plt.close(figure)


def _plot_importance(model: object, destination: Path) -> None:
    from src.features.extractor import FEATURE_COLUMNS

    booster = model.get_booster()
    raw_scores = booster.get_score(importance_type="gain")
    mapped: dict[str, float] = {}
    for key, value in raw_scores.items():
        if key in FEATURE_COLUMNS:
            mapped[key] = float(value)
        elif key.startswith("f") and key[1:].isdigit():
            index = int(key[1:])
            if index < len(FEATURE_COLUMNS):
                mapped[FEATURE_COLUMNS[index]] = float(value)
    if not mapped:
        return
    series = pd.Series(mapped).sort_values(ascending=False).head(15).sort_values()
    figure, axis = plt.subplots(figsize=(8, 6))
    axis.barh(series.index, series.values, color="#1f77b4")
    axis.set_xlabel("Gain")
    axis.set_title("XGBoost top 15 features by gain")
    figure.tight_layout()
    figure.savefig(destination, dpi=120)
    plt.close(figure)


def _fmt(value: object) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-"
    if np.isnan(number):
        return "-"
    return f"{number:.4f}"


def _render_report(metrics: pd.DataFrame, bundle) -> str:
    header = "| " + " | ".join(METRIC_COLUMNS) + " |"
    separator = "| " + " | ".join("---" for _ in METRIC_COLUMNS) + " |"
    lines = [
        "| " + " | ".join(_fmt(row[column]) if column != "Model Name" else str(row[column]) for column in METRIC_COLUMNS) + " |"
        for _, row in metrics.iterrows()
    ]
    by_name = {row["_key"]: row for _, row in metrics.iterrows()}

    def gap(name: str) -> float:
        row = by_name.get(name)
        if row is None:
            return float("nan")
        return float(row["_train_f1"]) - float(row["F1-Score"])

    tree_gap = gap("decision_tree")
    forest_gap = gap("random_forest")
    holdout_count = 0 if bundle.holdout is None else len(bundle.holdout)
    champion = metrics.sort_values(["Recall @ FPR <= 0.1%", "ROC-AUC"], ascending=False).iloc[0]
    return "\n".join(
        [
            "# Báo cáo so sánh 4 mô hình phát hiện URL lừa đảo",
            "",
            "Ngưỡng Accuracy / Precision / Recall / F1 là 0.5. "
            "Chỉ số vận hành `Recall @ FPR <= 0.1%` chọn ngưỡng cao nhất còn giữ báo động giả không quá 0.1%. "
            "Độ trễ là thời gian `predict_proba` theo lô, chưa gồm truy vấn DNS/WHOIS.",
            "",
            f"Kích thước tập domain-disjoint: train {len(bundle.train)}, "
            f"validation {len(bundle.validation)}, test {len(bundle.test)}, "
            f"time holdout {holdout_count}.",
            "",
            header,
            separator,
            *lines,
            "",
            "## Nhận xét",
            "",
            "### Logistic Regression bị giới hạn bởi quan hệ phi tuyến",
            "",
            "Logistic Regression là đường biên tuyến tính sau khi chuẩn hóa. "
            "Các dấu hiệu URL thường tương tác với nhau: một path dài chỉ đáng ngờ khi đi cùng TLD bất thường, "
            "từ khóa nhạy cảm hoặc entropy cao. Mô hình tuyến tính không tự tạo các giao cắt này, "
            f"nên F1 trên tập test là {_fmt(by_name.get('logistic_regression', {}).get('F1-Score', float('nan')))} "
            f"và ROC-AUC là {_fmt(by_name.get('logistic_regression', {}).get('ROC-AUC', float('nan')))}. "
            "Nó vẫn hữu ích làm baseline vì hệ số có thể đọc được và huấn luyện nhanh.",
            "",
            "### Decision Tree quá khớp hơn Random Forest",
            "",
            "Cây đơn tìm các luật nếu-thì rất sát dữ liệu huấn luyện. "
            f"Chênh F1 train trừ F1 test của Decision Tree là {_fmt(tree_gap)}, "
            f"trong khi Random Forest là {_fmt(forest_gap)}. "
            "Random Forest lấy trung bình nhiều cây huấn luyện trên mẫu con và tập đặc trưng con, "
            "nên phương sai giảm và khoảng cách giữa tập học với tập test thường hẹp hơn cây đơn.",
            "",
            "### XGBoost xử lý dữ liệu thưa và giữ FPR thấp",
            "",
            "Đặc trưng mạng thường khuyết khi DNS hoặc WHOIS lỗi. XGBoost giữ `NaN` và dùng "
            "sparsity-aware split finding để tự học hướng rẽ cho giá trị thiếu, thay vì ép một median "
            "cho mọi mô hình. Gradient boosting bậc hai cộng với regularize giúp dịch ngưỡng lên cao "
            "mà vẫn còn recall. "
            f"Recall @ FPR <= 0.1% của XGBoost là {_fmt(by_name.get('xgboost', {}).get('Recall @ FPR <= 0.1%', float('nan')))}. "
            f"Mô hình dẫn đầu theo chỉ số vận hành này trong lần chạy hiện tại là {champion['Model Name']}.",
            "",
            "Tập test không chứa registered domain đã xuất hiện ở train hoặc validation. "
            "Báo cáo rò rỉ đơn đặc trưng nằm ở `reports/leakage_audit.csv`.",
            "",
        ]
    )


def weekly_roc_auc(frame: pd.DataFrame, scores: np.ndarray, time_column: str = "collected_at") -> pd.DataFrame:
    """ROC-AUC theo tuần ISO. Dùng cho notebook phân tích concept drift."""
    if time_column not in frame.columns:
        raise ValueError(f"Thiếu cột thời gian {time_column}")
    table = frame[[time_column, "label"]].copy()
    table["score"] = np.asarray(scores)
    table[time_column] = pd.to_datetime(table[time_column], utc=True, errors="coerce")
    table = table.dropna(subset=[time_column])
    table["week"] = table[time_column].dt.strftime("%G-W%V")
    rows: list[dict[str, object]] = []
    for week, group in table.groupby("week"):
        y_true = group["label"].to_numpy(dtype=int)
        if len(np.unique(y_true)) < 2:
            auc = float("nan")
        else:
            auc = float(roc_auc_score(y_true, group["score"]))
        rows.append({"week": week, "samples": int(len(group)), "roc_auc": auc})
    return pd.DataFrame(rows)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = get_settings()
    evaluate_models(settings.processed_data_path, settings.model_path, settings.reports_path)


if __name__ == "__main__":
    main()
