# 🧠 Smart IoT Control System — KNN + Heuristic + Firebase

## 📌 Giới thiệu
Hệ thống mô phỏng hành vi người dùng để **tự động bật/tắt thiết bị IoT** (LED, quạt) dựa trên dữ liệu cảm biến thời gian thực.
Kết hợp **mô hình KNN** học thói quen và **Heuristic layer** xử lý logic an toàn, tránh bật/tắt liên tục.

---

## ⚙️ Cấu trúc hệ thống
```
KNN/
│
├── data/                        # Dữ liệu huấn luyện (features, labels)
├── models/                      # Mô hình đã huấn luyện (.pkl)
├── heuristic.py                 # Các quy tắc heuristic (LED, FAN)
├── knn_train.py                 # Huấn luyện mô hình KNN
├── eval_knn_plus.py             # Đánh giá mô hình (ROC, F1, Confusion)
├── predict_knn.py               # Dự đoán & điều khiển thiết bị theo thời gian thực
└── firebase_config.py           # Kết nối Firebase Realtime Database
```

---

## 🔍 Thành phần chính

### **1. Huấn luyện mô hình — `knn_train.py`**
- Dữ liệu được xử lý qua **Imputer + StandardScaler + KNeighborsClassifier**.
- Chia thời gian theo **TimeSeriesSplit (3 folds)**.
- Quét ngưỡng 0.20→0.80 để tìm threshold tối ưu (theo **F1-macro median**).
- Xuất mô hình gồm:
  - `pipeline` (Imputer + Scaler + KNN)
  - `threshold` toàn cục
  - `ctx_thresholds` (ngưỡng theo bối cảnh: day/night, hot/humid)

### **2. Đánh giá mô hình — `eval_knn_plus.py`**
- Tách **80% train / 20% holdout** theo thời gian.
- Đánh giá bằng: Accuracy, F1-macro, ROC-AUC.
- Sinh biểu đồ:
  - `confusion_matrix.png`
  - `confidence_hist.png`
  - `prediction_distribution.png`
- Lưu kết quả vào `models/eval_report.json`.

### **3. Dự đoán & điều khiển — `predict_knn.py`**
- Lấy dữ liệu mới từ Firebase (`sensor_events`).
- Tạo features đầu vào và dự đoán xác suất **p1 (class=1)**.
- Kết hợp với **Heuristic layer**:
  - `fuse_prob()`: hiệu chỉnh xác suất bằng quy tắc (ánh sáng, chuyển động, nhiệt độ…)
  - `led_hysteresis()` & `min_duration_guard()`: tránh bật/tắt liên tục.
  - `pick_led_threshold()`: chọn ngưỡng theo ngày/đêm.
- Ghi kết quả điều khiển vào Firebase (`control` và `predictions_log`).

---

## 📊 Kết quả mô phỏng

| Model | Accuracy | F1-macro | ROC-AUC |
|--------|-----------|-----------|----------|
| LED | 82.3% | 0.79 | 0.88 |
| FAN | 61.5% | 0.61 | 0.80 |

- LED dự đoán ổn định và chính xác hơn FAN.
- Heuristic giúp hệ thống ra quyết định mềm mại, phản ánh đúng thói quen người dùng.

---

## 🧩 Validation
- Dùng **Holdout (80/20)** và **TimeSeriesSplit (3 folds)**.
- Đảm bảo mô hình ổn định qua các giai đoạn thời gian, tránh overfitting.

---

## 🚀 Hướng phát triển
- Thu thập dữ liệu thực tế người dùng.
- Mở rộng đặc trưng theo ngữ cảnh (ngày nghỉ, thói quen cá nhân).
- So sánh với các mô hình khác: RandomForest, XGBoost, LSTM.
- Triển khai server local hoặc cloud.

---
*(C) 2025 — Smart IoT Control System with KNN + Heuristic Layer*
