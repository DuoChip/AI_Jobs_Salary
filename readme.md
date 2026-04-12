# Phân tích và dự đoán mức lương việc làm AI bằng Decision Tree và XGBoost

## 1. Giới thiệu dự án

Dự án này được thực hiện במסגרת môn **Khai phá dữ liệu** với mục tiêu phân tích dữ liệu tuyển dụng trong lĩnh vực Trí tuệ nhân tạo (AI) và xây dựng mô hình **dự đoán mức lương (`salary_usd`)** dựa trên các đặc trưng của tin tuyển dụng.

Nhóm lựa chọn hai thuật toán chính để so sánh:

- **Decision Tree Regressor**
- **XGBoost Regressor**

Ngoài việc dự đoán mức lương, dự án còn tập trung vào việc khám phá dữ liệu, trực quan hóa các yếu tố ảnh hưởng đến lương, và rút ra các kết luận hỗ trợ ra quyết định.

---

## 2. Mục tiêu dự án

- Phân tích dữ liệu việc làm AI để tìm ra các yếu tố ảnh hưởng đến mức lương.
- Tiền xử lý dữ liệu và xây dựng pipeline phù hợp cho bài toán học máy.
- Xây dựng mô hình dự đoán mức lương bằng:
  - Decision Tree
  - XGBoost
- So sánh hiệu quả giữa hai mô hình bằng các chỉ số đánh giá phù hợp.
- Trực quan hóa kết quả để phục vụ báo cáo và dashboard.

---

## 3. Bài toán nghiên cứu

Bài toán được xác định là **hồi quy (regression)** vì biến mục tiêu `salary_usd` là một biến số liên tục.

### Câu hỏi nghiên cứu
- Có thể dự đoán mức lương AI từ thông tin tuyển dụng hay không?
- Những yếu tố nào ảnh hưởng mạnh nhất đến mức lương?
- Giữa Decision Tree và XGBoost, mô hình nào cho kết quả tốt hơn?

---

## 4. Dữ liệu sử dụng

Dự án sử dụng 2 file dữ liệu gốc:

- `ai_job_dataset.csv`
- `ai_job_dataset1.csv`

Hai file có cấu trúc gần giống nhau, được gộp lại để phục vụ phân tích và huấn luyện mô hình.

### Một số thuộc tính quan trọng
- `job_title`
- `salary_usd`
- `experience_level`
- `employment_type`
- `company_location`
- `company_size`
- `employee_residence`
- `remote_ratio`
- `required_skills`
- `education_required`
- `years_experience`
- `industry`
- `posting_date`
- `application_deadline`
- `job_description_length`
- `benefits_score`

### Biến mục tiêu
- `salary_usd`

---

## 5. Cấu trúc thư mục dự án

```text
.
├── data
│   ├── raw
│   │   ├── ai_job_dataset.csv
│   │   └── ai_job_dataset1.csv
│   ├── pre_processed
│   ├── results
│   └── visualize
├── notebook
│   ├── 01_eda_ai_salary.ipynb
│   ├── 02_preprocessing_and_split.ipynb
│   └── 03_train_validate_test.ipynb
└── dashboard
│   ├── dashboard.png
│   └── Link Tableau Dashboard
└── report
│   └── report_datamining.pdf
└── slides
    └── slides_dataming.pdf


```

### Ý nghĩa các thư mục
- `data/raw`: chứa dữ liệu gốc
- `data/pre_processed`: chứa dữ liệu sau tiền xử lý và chia train/valid/test
- `data/results`: chứa metrics, predictions, feature importance, model lưu lại
- `data/visualize`: chứa hình ảnh phục vụ báo cáo và dashboard
- `notebook`: chứa các notebook phân tích và huấn luyện mô hình
- `dashboard`: chứa mã nguồn dashboard trực quan hóa

---

## 6. Quy trình thực hiện

### Bước 1. Khám phá dữ liệu (EDA)
- Đọc và so sánh 2 file dữ liệu
- Kiểm tra số dòng, số cột, kiểu dữ liệu
- Kiểm tra missing values và duplicate
- Phân tích phân phối của `salary_usd`
- Phân tích lương theo:
  - cấp độ kinh nghiệm
  - loại hình làm việc
  - quốc gia
  - quy mô công ty
  - kỹ năng

### Bước 2. Tiền xử lý dữ liệu
- Gộp dữ liệu từ 2 file
- Chuyển đổi kiểu dữ liệu ngày tháng
- Tạo các đặc trưng mới:
  - `posting_year`, `posting_month`, `posting_dayofweek`
  - `deadline_year`, `deadline_month`, `deadline_dayofweek`
  - `days_to_deadline`
  - `skill_count`
  - các biến kỹ năng nhị phân như `has_python`, `has_sql`, ...
- Loại bỏ các cột không phù hợp hoặc có nguy cơ gây leakage:
  - `job_id`
  - `salary_local`
  - `salary_currency`

### Bước 3. Chia dữ liệu
Dữ liệu được chia theo tỉ lệ:

- **60% Train**
- **20% Validation**
- **20% Test**

Để đảm bảo các tập dữ liệu đều đại diện cho các mức lương thấp đến cao, nhóm sử dụng **stratified split theo các khoảng lương (`salary_bin`)** được tạo từ `salary_usd`.

### Bước 4. Xây dựng mô hình
- One-Hot Encoding cho các biến phân loại
- Huấn luyện hai mô hình:
  - Decision Tree Regressor
  - XGBoost Regressor
- Tối ưu tham số trên tập validation

### Bước 5. Đánh giá mô hình
Các chỉ số đánh giá được sử dụng:
- **MAE** (Mean Absolute Error)
- **RMSE** (Root Mean Squared Error)
- **R²**
- **MAPE**

### Bước 6. Phân tích kết quả
- So sánh kết quả giữa hai mô hình
- Trực quan hóa:
  - Actual vs Predicted
  - Residual distribution
  - Feature importance
- Rút ra nhận xét và kết luận

---

## 7. Phương pháp và mô hình sử dụng

### 7.1 Decision Tree Regressor
Decision Tree là mô hình cây quyết định dùng để dự đoán giá trị liên tục. Ưu điểm của mô hình này là:
- dễ hiểu
- dễ giải thích
- phù hợp với kiến thức cốt lõi của môn học

Tuy nhiên, Decision Tree đơn lẻ có thể bị overfitting nếu không kiểm soát tham số hợp lý.

### 7.2 XGBoost Regressor
XGBoost là thuật toán boosting mạnh trên dữ liệu dạng bảng (tabular data). Mô hình này có ưu điểm:
- học tốt các quan hệ phi tuyến
- cho hiệu quả dự đoán cao
- ổn định hơn so với cây quyết định đơn lẻ

Vì vậy, XGBoost được chọn làm mô hình nâng cao để so sánh với Decision Tree.

---

## 8. Kết quả thực nghiệm

### Kết quả tốt nhất trên tập validation

| Thuật toán | MAE | RMSE | R² | MAPE |
|---|---:|---:|---:|---:|
| XGBoost | 17123.07 | 23289.62 | 0.8583 | 15.17% |
| Decision Tree | 17303.62 | 23651.64 | 0.8539 | 15.31% |

### Kết quả cuối cùng trên tập test

| Thuật toán | MAE | RMSE | R² | MAPE |
|---|---:|---:|---:|---:|
| XGBoost | 17151.02 | 23210.77 | 0.8631 | 15.28% |
| Decision Tree | 17661.44 | 24040.47 | 0.8532 | 15.73% |

### Kết luận từ thực nghiệm
- **XGBoost** là mô hình cho kết quả tốt nhất.
- Mô hình XGBoost đạt độ chính xác cao hơn và ổn định hơn trên cả validation và test.
- Các yếu tố ảnh hưởng mạnh đến lương bao gồm:
  - số năm kinh nghiệm (`years_experience`)
  - cấp độ kinh nghiệm (`experience_level`)
  - vị trí công ty (`company_location`)

---

## 9. Cách chạy dự án

### Bước 1. Chuẩn bị dữ liệu
Chép 2 file dữ liệu vào thư mục:

```bash
data/raw/
```

Bao gồm:
- `ai_job_dataset.csv`
- `ai_job_dataset1.csv`

### Bước 2. Chạy notebook theo thứ tự
1. `01_eda_ai_salary.ipynb`
2. `02_preprocessing_and_split.ipynb`
3. `03_train_validate_test.ipynb`

### Bước 3. Kiểm tra kết quả
Sau khi chạy xong:
- hình ảnh sẽ nằm trong `data/visualize/`
- file kết quả sẽ nằm trong `data/results/`
- dữ liệu đã chia sẽ nằm trong `data/pre_processed/`

---

## 10. Đầu ra của dự án

Dự án sinh ra các đầu ra chính sau:

- Bảng thống kê mô tả dữ liệu
- Hình ảnh EDA
- Dữ liệu sau tiền xử lý
- Tập train / valid / test
- Bảng so sánh metrics giữa các mô hình
- File dự đoán trên tập test
- Feature importance
- Model đã huấn luyện và lưu lại

---

## 11. Ứng dụng của dự án

Kết quả của dự án có thể được sử dụng để:
- hỗ trợ phân tích thị trường việc làm AI
- hỗ trợ dự đoán mức lương từ thông tin tuyển dụng
- xác định các yếu tố ảnh hưởng mạnh đến thu nhập
- làm cơ sở xây dựng dashboard phân tích dữ liệu nghề nghiệp

---

## 12. Hạn chế và hướng phát triển

### Hạn chế
- Dữ liệu có thể mang tính mô phỏng hoặc tổng hợp
- Cột `required_skills` mới chỉ được xử lý ở mức tách kỹ năng cơ bản
- Chưa khai thác sâu NLP cho các trường văn bản

### Hướng phát triển
- Bổ sung thêm các mô hình khác như Random Forest, LightGBM
- Tối ưu tham số sâu hơn
- Khai thác text features nâng cao
- Xây dựng dashboard tương tác bằng Streamlit hoặc Power BI

---

## 13. Công nghệ sử dụng

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Joblib

---

## 14. Thành viên nhóm

- Sinh viên 1: Phạm Đình Được
- Sinh viên 2: Phạm Tấn Thành
- Sinh viên 3: Bùi Quang Huy

---

## 15. Ghi chú

Dự án được thực hiện cho mục đích học tập trong môn **Khai phá dữ liệu**.
Mọi kết quả phân tích và mô hình xây dựng trong dự án nhằm mục tiêu nghiên cứu, thực hành quy trình khai phá dữ liệu và so sánh mô hình học máy.
