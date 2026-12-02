# Phishing URL Defense

Hệ thống chấm điểm rủi ro URL lừa đảo cho học phần Phân tích dữ liệu trong an toàn thông tin. Pipeline gồm thu thập dữ liệu, trích xuất đặc trưng, huấn luyện bốn mô hình và API FastAPI.

Bốn mô hình:

- Logistic Regression: baseline tuyến tính, có median imputer và `StandardScaler`
- Decision Tree: cây CART diễn giải được
- Random Forest: bagging để giảm phương sai
- XGBoost: mô hình chủ đạo, giữ `NaN` để dùng sparsity-aware split

Tập train, validation và test được chia theo `registered_domain`. Một domain không xuất hiện ở hai tập.

Demo chạy trực tiếp trên Windows, không dùng Docker. Redis không bắt buộc: nếu không cài Redis, API vẫn chấm điểm và bỏ qua cache.

## Demo local

Từ thư mục `phishing-url-defense`:

```powershell
.\run_demo.ps1
```

Script tạo `.venv` nếu chưa có, cài thư viện, huấn luyện bộ dữ liệu giả lập khi chưa có mô hình, rồi mở giao diện demo tại http://127.0.0.1:8000/. Trang có dropdown để chọn XGBoost, Random Forest, Decision Tree hoặc Logistic Regression trước khi đánh giá URL.

## Cài đặt tay trên Windows

Cần Python 3.11 trở lên.

```powershell
cd phishing-url-defense
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
python -m src.modeling.trainer --synthetic
python -m src.modeling.evaluator
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

## Kiểm thử

```powershell
pytest tests/ -v
```

## Huấn luyện lại bộ giả lập

```powershell
python -m src.modeling.trainer --synthetic
python -m src.modeling.evaluator
```

`make setup`, `make test`, `make synthetic`, `make run` tương ứng với cài đặt, kiểm thử, huấn luyện bộ giả lập và chạy API. Trên PowerShell, nếu không có `make`, dùng `.\run_demo.ps1` hoặc các lệnh `python` ở trên.

## Thu thập dữ liệu thật

Đặt đường dẫn file hoặc URL feed trong `.env`:

- `PHISHTANK_FEED`: file JSON hoặc JSON.GZ đã tải từ PhishTank
- `OPENPHISH_FEED`: mặc định `https://openphish.com/feed.txt`
- `TRANCO_LIST`: CSV hoặc ZIP Top 1M của Tranco

```powershell
python -m src.data_collection.run_collection --top-n 50000 --deep-paths 3
python -m src.features.extractor --input data/raw/labeled_urls_latest.parquet --output data/processed/features.parquet
python -m src.modeling.trainer
python -m src.modeling.evaluator
```

`--network` của bước trích xuất bật DNS, RDAP và WHOIS. Mỗi host bị giới hạn 2 giây. Bỏ cờ này nếu chỉ muốn đặc trưng từ vựng.

Nhật ký thu thập nằm ở `data/logs/data_collection_log.csv`.

Deep path của domain lành được sinh tại chỗ, tối đa 3 path mỗi domain. Module không gửi HTTP GET/POST tới trang của URL đích. Nếu đã có HTML, `paths_from_html` chỉ lọc các thẻ `a href` nội bộ.

## API

```powershell
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Swagger UI: <http://127.0.0.1:8000/docs>

- `POST /api/v1/scan`: chấm điểm một URL. `model_override` nhận `xgboost`, `random_forest`, `decision_tree`, `logistic_regression`. Đặt `use_network_features` thành `false` khi chạy offline.
- `GET /api/v1/models/benchmark`: bảng so sánh đã xuất ở `reports/model_comparison_metrics.csv`
- `GET /api/v1/health`: trạng thái bốn mô hình và Redis

Điểm rủi ro từ 0 đến 100. Nhãn: `SAFE` dưới 30, `SUSPICIOUS` từ 30 đến dưới 75, `MALICIOUS` từ 75 trở lên. `threshold_used` là ngưỡng vận hành mặc định 0.75.

Redis cache 24 giờ nếu `REDIS_URL` trỏ tới một Redis đang chạy trên máy. Khóa là tên mô hình, cờ đặc trưng mạng và SHA-256 của URL. Khi Redis tắt, API bỏ qua cache và vẫn trả kết quả.

## Đọc kết quả

- `reports/model_comparison_report.md`: nhận xét bốn mô hình
- `reports/model_comparison_metrics.csv`: Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Recall tại FPR không quá 0.1%, thời gian huấn luyện, độ trễ suy luận
- `reports/comparison_roc_curve.png`, `comparison_pr_curve.png`, `comparison_metrics_bar.png`
- `reports/feature_importance_xgb.png`: 15 đặc trưng gain cao nhất của XGBoost
- `reports/leakage_audit.csv`: AUC của từng đặc trưng đơn. AUC trên 0.85 là cảnh báo rò rỉ nhãn

Accuracy, Precision, Recall và F1 tính ở ngưỡng 0.5. Độ trễ trong báo cáo là `predict_proba` theo lô, chưa gồm DNS.

## Notebook

- `notebooks/01_data_audit.ipynb`: phân bố đặc trưng và probe rò rỉ
- `notebooks/02_model_experiment.ipynb`: huấn luyện và đối chiếu bốn mô hình
- `notebooks/03_drift_analysis.ipynb`: ROC-AUC theo tuần trên time holdout
