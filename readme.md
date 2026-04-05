

1) Nhận xét nhanh từ EDA của bạn

Dữ liệu hiện tại rất sạch:

2 file đều có 15,000 dòng
Không có missing thực sự trong từng file
Không có duplicate full row
Không có salary_usd âm / 0 / quá bất thường
remote_ratio sạch: chỉ có 0, 50, 100
experience_level, employment_type, company_size đều đúng bộ mã chuẩn
Điểm cần xử lý ở bước tiếp theo
salary_local chỉ có trong file 2
Khi gộp 2 file thì cột này bị thiếu 50%. Quan trọng hơn, nó là biến rất gần với salary_usd nên dễ gây data leakage.
→ Nên bỏ
job_id không nên dùng làm feature
Đây là mã định danh, không mang ý nghĩa dự đoán.
→ Nên bỏ
salary_currency có thể gây leakage nhẹ / proxy mạnh cho target
Vì salary_usd là lương đã chuẩn hóa, còn salary_currency liên quan trực tiếp đến đơn vị tiền gốc.
→ Mình đề xuất bỏ luôn để mô hình sạch hơn.
job_category không có trong dữ liệu thật
→ Ta sẽ dùng các cột còn lại như job_title, company_location, required_skills, ...
Date columns nên chuyển thành feature số
posting_date
application_deadline
→ tạo days_to_deadline, posting_month, posting_dayofweek, ...
required_skills nên trích xuất thêm feature
Ví dụ:
skill_count
has_python
has_sql
has_tensorflow
...