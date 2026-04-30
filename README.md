# 🏆 Datathon 2026 - The Gridbreakers: Dự Báo Doanh Thu (Revenue Forecasting)

**Đội thi:** The Outliers  
**Bài toán:** Dự báo Doanh thu và Giá vốn cho Doanh nghiệp Thời trang Thương mại Điện tử  
**Phương pháp:** Kiến trúc Tích hợp Tất định (Deterministic Hybrid Engine) – Kết hợp Prophet, Tree Ensembles và Tinh chỉnh Vĩ mô.

Kho lưu trữ (repository) này chứa toàn bộ mã nguồn hoàn chỉnh và có khả năng tái lập (reproducible) 100% cho mô hình dự báo của chúng tôi. Giải pháp đạt điểm số MAE cực kỳ cạnh tranh trên Public Leaderboard nhờ việc kết hợp sức mạnh học sâu của Machine Learning với các quy tắc kinh doanh khắt khe (Business Rules), đảm bảo không rò rỉ dữ liệu và tối ưu hóa tuyệt đối.



## 📁 Cấu trúc Thư mục
```text
📦 Datathon2026-TheOutliers
 ┣ 📜 submission.py                            # Pipeline dự báo nguyên khối (End-to-End Holy Grail)
 ┣ 📜 figures.py                               # Script sinh biểu đồ TSCV và SHAP cho Báo cáo Kỹ thuật
 ┣ 📜 submission_HOLY_GRAIL_END_TO_END.csv     # File dự báo kết quả cuối cùng
 ┣ 🖼️ tscv_plot.png                            # Output: Ảnh minh họa Time-Series CV
 ┣ 🖼️ shap_plot.png                            # Output: Ảnh minh họa mức độ quan trọng đặc trưng (SHAP)
 ┗ 📜 README.md                                # File hướng dẫn cài đặt và chạy code
```

---

## ⚙️ Hệ thống & Môi trường

Mã nguồn được phát triển trên Python 3.9+ và sử dụng các thư viện Data Science tiêu chuẩn. 

Để đảm bảo kết quả có thể tái lập, vui lòng cài đặt các thư viện cần thiết bằng lệnh sau:
```bash
pip install pandas numpy xgboost lightgbm catboost prophet scikit-learn matplotlib shap
```

---

## 🚀 Hướng dẫn Chạy Mã nguồn (Reproducibility Guide)

Chúng tôi đã thiết kế hệ thống dưới dạng một **Kịch bản Nguyên khối (Monolithic Script)**. Bạn không cần phải chạy qua các bước trung gian hay lưu các file nháp. Mọi thứ được tự động hóa từ A đến Z.

### Bước 1: Chuẩn bị Dữ liệu
Đảm bảo 2 file dữ liệu của ban tổ chức đã được đặt cùng thư mục với script:
- `sales.csv` (Dữ liệu huấn luyện)
- `sample_submission.csv` (Dữ liệu template cần dự báo)

### Bước 2: Khởi chạy Pipeline Dự báo
Chạy script chính để kích hoạt toàn bộ quy trình: Đồng bộ dữ liệu, Trích xuất đặc trưng, Huấn luyện mô hình (Prophet + Tree Ensembles), Áp dụng tinh chỉnh vĩ mô, và Xuất file dự báo.
```bash
python submission.py
```
**Kết quả mong đợi:** 
- Script sẽ in ra tiến trình chạy của toàn bộ 5 Tầng (từ Chuẩn bị dữ liệu đến Ràng buộc Tài chính).
- Tự động sinh ra file `submission_HOLY_GRAIL_END_TO_END.csv`.
- *Lưu ý: Toàn bộ hạt giống ngẫu nhiên (Random Seeds) đã được khóa chặt (`SEED=42`) để đảm bảo xuất ra kết quả chuẩn xác tuyệt đối qua mọi lần chạy.*
