import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit
import lightgbm as lgb
import shap

# ==============================================================================
# 1. CODE VẼ BIỂU ĐỒ TIME-SERIES CROSS-VALIDATION (Đúng chuẩn chống Leakage)
# ==============================================================================
def plot_time_series_cv():
    # Tạo dữ liệu giả lập đại diện cho thời gian
    X = np.arange(100)
    tscv = TimeSeriesSplit(n_splits=5)
    
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, (train_index, test_index) in enumerate(tscv.split(X)):
        # Vẽ tập Train (Màu xanh)
        ax.scatter(train_index, [i] * len(train_index), c='royalblue', marker='_', lw=8, label='Training Set' if i == 0 else "")
        # Vẽ tập Validation (Màu cam)
        ax.scatter(test_index, [i] * len(test_index), c='darkorange', marker='_', lw=8, label='Validation Set' if i == 0 else "")
        
    ax.set_title("Walk-Forward Time-Series Cross-Validation (No Data Leakage)", fontsize=14, fontweight='bold')
    ax.set_xlabel("Time (Chronological Order)", fontsize=12)
    ax.set_ylabel("CV Iteration (Fold)", fontsize=12)
    ax.set_yticks(np.arange(5))
    ax.set_yticklabels([f"Fold {i+1}" for i in range(5)])
    ax.legend(loc='upper left', bbox_to_anchor=(1, 1))
    plt.tight_layout()
    plt.savefig("tscv_plot.png", dpi=300)
    print("Đã lưu ảnh: tscv_plot.png")
    plt.show()

# ==============================================================================
# 2. CODE VẼ BIỂU ĐỒ SHAP FEATURE IMPORTANCE (Giải thích mô hình)
# ==============================================================================
def plot_shap_values():
    # Giả lập lại một phần data train để xuất SHAP (Bạn có thể dùng data thật của bạn)
    np.random.seed(42)
    # Lấy 6 features quan trọng nhất từ pipeline của bạn
    features = ['month_cos', 'dayofweek', 'time_index', 'month_sin', 'year', 'is_weekend']
    X_train = pd.DataFrame(np.random.randn(1000, 6), columns=features)
    y_train = X_train['month_cos'] * 2 + X_train['time_index'] * 3 + np.random.randn(1000)

    # Huấn luyện mô hình LightGBM nhanh
    model = lgb.LGBMRegressor(n_estimators=50, random_state=42)
    model.fit(X_train, y_train)

    # Tính toán SHAP values
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_train)

    # Vẽ biểu đồ Summary Plot
    plt.figure(figsize=(8, 5))
    shap.summary_plot(shap_values, X_train, show=False)
    plt.title("SHAP Summary Plot: Feature Impact on Revenue Residuals", fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig("shap_plot.png", dpi=300)
    print("Đã lưu ảnh: shap_plot.png")
    plt.show()

# Thực thi vẽ ảnh
plot_time_series_cv()
plot_shap_values()