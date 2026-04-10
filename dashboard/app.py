# =========================================================
# DASHBOARD STREAMLIT
# Dự án: Phân tích và dự đoán mức lương việc làm AI
# Thuật toán: Decision Tree Regressor và XGBoost Regressor
# Run by: streamlit run dashboard/app.py
# =========================================================

from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go


# =========================================================
# 1. CẤU HÌNH TRANG
# =========================================================
st.set_page_config(
    page_title="AI Salary Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Dashboard phân tích và dự đoán mức lương việc làm AI")
st.markdown("""
Dashboard này hỗ trợ:
- mô tả tổng quan tập dữ liệu
- phân tích các yếu tố ảnh hưởng đến mức lương AI
- hỗ trợ rút ra insight phục vụ ra quyết định
- so sánh 2 mô hình **Decision Tree** và **XGBoost**
""")

st.markdown("---")


# =========================================================
# 2. KHAI BÁO ĐƯỜNG DẪN
# =========================================================
# Giả sử file này nằm ở: dashboard/app.py
BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"
PRE_DIR = BASE_DIR / "data" / "pre_processed"
RESULT_DIR = BASE_DIR / "data" / "results"
MODEL_RESULT_DIR = RESULT_DIR / "model_03"


# =========================================================
# 3. HÀM TIỆN ÍCH
# =========================================================
def safe_read_csv(path: Path):
    """
    Đọc file CSV nếu tồn tại.
    Nếu không tồn tại thì trả về None.
    """
    if path.exists():
        return pd.read_csv(path)
    return None


def format_currency(x):
    """
    Format số thành chuỗi USD.
    """
    if pd.isna(x):
        return "-"
    return f"${x:,.2f}"


def format_number(x):
    """
    Format số thường.
    """
    if pd.isna(x):
        return "-"
    return f"{x:,.2f}"


def format_int(x):
    """
    Format số nguyên.
    """
    if pd.isna(x):
        return "-"
    return f"{int(x):,}"


def add_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tạo thêm một số feature cơ bản để phục vụ dashboard.
    Nếu cột đã tồn tại thì giữ nguyên.
    """
    df = df.copy()

    # Chuyển kiểu ngày tháng nếu có
    for col in ["posting_date", "application_deadline"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    # Tạo nhãn remote dễ đọc
    if "remote_ratio" in df.columns and "remote_label" not in df.columns:
        def map_remote(v):
            if pd.isna(v):
                return "Unknown"
            if v == 0:
                return "Onsite"
            elif v == 50:
                return "Hybrid"
            elif v == 100:
                return "Remote"
            return str(v)
        df["remote_label"] = df["remote_ratio"].apply(map_remote)

    # Tạo feature từ posting_date
    if "posting_date" in df.columns:
        if "posting_year" not in df.columns:
            df["posting_year"] = df["posting_date"].dt.year
        if "posting_month" not in df.columns:
            df["posting_month"] = df["posting_date"].dt.month
        if "posting_dayofweek" not in df.columns:
            df["posting_dayofweek"] = df["posting_date"].dt.dayofweek
        if "posting_month_period" not in df.columns:
            df["posting_month_period"] = df["posting_date"].dt.to_period("M").astype(str)

    # Tạo feature từ application_deadline
    if "application_deadline" in df.columns:
        if "deadline_year" not in df.columns:
            df["deadline_year"] = df["application_deadline"].dt.year
        if "deadline_month" not in df.columns:
            df["deadline_month"] = df["application_deadline"].dt.month

    # Số ngày từ ngày đăng đến deadline
    if "posting_date" in df.columns and "application_deadline" in df.columns and "days_to_deadline" not in df.columns:
        df["days_to_deadline"] = (df["application_deadline"] - df["posting_date"]).dt.days

    # Làm sạch required_skills
    if "required_skills" in df.columns and "required_skills_clean" not in df.columns:
        df["required_skills_clean"] = (
            df["required_skills"]
            .fillna("")
            .astype(str)
            .str.lower()
            .str.strip()
        )

    # Tạo skill_count nếu chưa có
    if "required_skills_clean" in df.columns and "skill_count" not in df.columns:
        df["skill_count"] = (
            df["required_skills_clean"]
            .str.split(",")
            .apply(lambda x: len([s.strip() for s in x if s.strip() != ""]))
        )

    # Tạo nhóm lương để tiện trực quan hóa
    if "salary_usd" in df.columns and "salary_band" not in df.columns:
        try:
            df["salary_band"] = pd.qcut(
                df["salary_usd"],
                q=4,
                labels=["Low", "Medium", "High", "Very High"],
                duplicates="drop"
            )
        except Exception:
            df["salary_band"] = "Unknown"

    return df


@st.cache_data
def load_main_data():
    """
    Ưu tiên đọc file modeling_dataset_before_split.csv.
    Nếu không có thì fallback về gộp 2 file raw.
    """
    modeling_path = PRE_DIR / "modeling_dataset_before_split.csv"

    if modeling_path.exists():
        df = pd.read_csv(modeling_path)
        df = add_basic_features(df)
        return df

    # Fallback: gộp 2 file raw
    file_1 = RAW_DIR / "ai_job_dataset.csv"
    file_2 = RAW_DIR / "ai_job_dataset1.csv"

    df1 = safe_read_csv(file_1)
    df2 = safe_read_csv(file_2)

    if df1 is None and df2 is None:
        return None

    dfs = []

    if df1 is not None:
        df1["source_file"] = "ai_job_dataset.csv"
        dfs.append(df1)

    if df2 is not None:
        df2["source_file"] = "ai_job_dataset1.csv"
        dfs.append(df2)

    df = pd.concat(dfs, ignore_index=True, sort=False)
    df = add_basic_features(df)

    return df


@st.cache_data
def load_model_results():
    """
    Đọc các file kết quả mô hình.
    """
    results = {
        "validation_compare": safe_read_csv(MODEL_RESULT_DIR / "best_validation_comparison.csv"),
        "final_test_compare": safe_read_csv(MODEL_RESULT_DIR / "final_test_comparison.csv"),
        "dt_validation_all": safe_read_csv(MODEL_RESULT_DIR / "decision_tree_validation_results.csv"),
        "xgb_validation_all": safe_read_csv(MODEL_RESULT_DIR / "xgboost_validation_results.csv"),
        "dt_pred": safe_read_csv(MODEL_RESULT_DIR / "decision_tree_test_predictions.csv"),
        "xgb_pred": safe_read_csv(MODEL_RESULT_DIR / "xgboost_test_predictions.csv"),
        "dt_fi": safe_read_csv(MODEL_RESULT_DIR / "decision_tree_feature_importance.csv"),
        "xgb_fi": safe_read_csv(MODEL_RESULT_DIR / "xgboost_feature_importance.csv"),
    }
    return results


def get_top_skills_from_required_skills(df: pd.DataFrame, top_n=15):
    """
    Tách cột required_skills để lấy top skill xuất hiện nhiều nhất.
    """
    if "required_skills" not in df.columns:
        return pd.DataFrame(columns=["skill", "count"])

    skills = (
        df["required_skills"]
        .dropna()
        .astype(str)
        .str.split(",")
        .explode()
        .str.strip()
        .str.lower()
    )

    skill_counts = skills.value_counts().head(top_n).reset_index()
    skill_counts.columns = ["skill", "count"]
    return skill_counts


def get_skill_columns(df: pd.DataFrame):
    """
    Lấy danh sách các cột dạng has_<skill>.
    """
    skill_cols = [col for col in df.columns if col.startswith("has_")]
    return sorted(skill_cols)


def salary_summary_by_group(df: pd.DataFrame, group_col: str):
    """
    Tóm tắt thống kê lương theo nhóm.
    """
    if group_col not in df.columns or "salary_usd" not in df.columns:
        return pd.DataFrame()

    temp = (
        df.groupby(group_col)["salary_usd"]
        .agg(["count", "mean", "median", "min", "max"])
        .reset_index()
        .sort_values(by="median", ascending=False)
    )
    return temp


def build_heatmap_from_pivot(pivot_df, title, x_title, y_title, z_title="Median Salary (USD)"):
    """
    Tạo heatmap từ bảng pivot.
    """
    fig = go.Figure(
        data=go.Heatmap(
            z=pivot_df.values,
            x=list(pivot_df.columns),
            y=list(pivot_df.index),
            colorscale="Blues",
            colorbar=dict(title=z_title)
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title=x_title,
        yaxis_title=y_title,
        height=450
    )
    return fig


def metric_bar_chart(df_metric: pd.DataFrame, title: str):
    """
    Vẽ grouped bar chart cho các metric mô hình.
    """
    metric_cols = [col for col in df_metric.columns if col not in ["model", "dataset", "algorithm"]]

    if not metric_cols:
        return None

    temp = df_metric.copy()
    if "algorithm" not in temp.columns and "model" in temp.columns:
        temp["algorithm"] = temp["model"]

    long_df = temp.melt(
        id_vars=["algorithm"],
        value_vars=metric_cols,
        var_name="metric",
        value_name="value"
    )

    fig = px.bar(
        long_df,
        x="metric",
        y="value",
        color="algorithm",
        barmode="group",
        title=title,
        text_auto=".4f"
    )
    fig.update_layout(height=450)
    return fig


def actual_vs_pred_plot(pred_df: pd.DataFrame, model_name: str):
    """
    Scatter plot Actual vs Predicted.
    """
    if pred_df is None or pred_df.empty:
        return None

    fig = px.scatter(
        pred_df,
        x="actual_salary_usd",
        y="predicted_salary_usd",
        opacity=0.5,
        title=f"Actual vs Predicted - {model_name}",
        labels={
            "actual_salary_usd": "Actual Salary (USD)",
            "predicted_salary_usd": "Predicted Salary (USD)"
        }
    )

    # Thêm đường tham chiếu y = x
    min_val = min(pred_df["actual_salary_usd"].min(), pred_df["predicted_salary_usd"].min())
    max_val = max(pred_df["actual_salary_usd"].max(), pred_df["predicted_salary_usd"].max())

    fig.add_trace(
        go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode="lines",
            name="Ideal Line",
            line=dict(dash="dash")
        )
    )

    fig.update_layout(height=450)
    return fig


def residual_hist_plot(pred_df: pd.DataFrame, model_name: str):
    """
    Histogram residual.
    """
    if pred_df is None or pred_df.empty or "residual" not in pred_df.columns:
        return None

    fig = px.histogram(
        pred_df,
        x="residual",
        nbins=50,
        title=f"Residual Distribution - {model_name}",
        labels={"residual": "Residual = Actual - Predicted"}
    )
    fig.update_layout(height=400)
    return fig


def feature_importance_plot(fi_df: pd.DataFrame, model_name: str, top_n=15):
    """
    Top feature importance.
    """
    if fi_df is None or fi_df.empty:
        return None

    temp = fi_df.head(top_n).copy()

    fig = px.bar(
        temp.sort_values("importance", ascending=True),
        x="importance",
        y="feature",
        orientation="h",
        title=f"Top {top_n} Feature Importance - {model_name}",
        text_auto=".4f"
    )
    fig.update_layout(height=500)
    return fig


def build_kpi_row(df: pd.DataFrame):
    """
    Hiển thị hàng KPI.
    """
    c1, c2, c3, c4 = st.columns(4)

    n_rows = len(df)
    avg_salary = df["salary_usd"].mean() if "salary_usd" in df.columns else np.nan
    median_salary = df["salary_usd"].median() if "salary_usd" in df.columns else np.nan
    n_countries = df["company_location"].nunique() if "company_location" in df.columns else np.nan

    with c1:
        st.metric("Số bản ghi", format_int(n_rows))
    with c2:
        st.metric("Lương trung bình", format_currency(avg_salary))
    with c3:
        st.metric("Lương trung vị", format_currency(median_salary))
    with c4:
        st.metric("Số quốc gia công ty", format_int(n_countries))

    c5, c6, c7, c8 = st.columns(4)

    n_job_titles = df["job_title"].nunique() if "job_title" in df.columns else np.nan
    avg_years_exp = df["years_experience"].mean() if "years_experience" in df.columns else np.nan
    avg_benefits = df["benefits_score"].mean() if "benefits_score" in df.columns else np.nan
    avg_remote = df["remote_ratio"].mean() if "remote_ratio" in df.columns else np.nan

    with c5:
        st.metric("Số job title", format_int(n_job_titles))
    with c6:
        st.metric("Kinh nghiệm TB", format_number(avg_years_exp))
    with c7:
        st.metric("Benefits Score TB", format_number(avg_benefits))
    with c8:
        st.metric("Remote Ratio TB", format_number(avg_remote))


# =========================================================
# 4. ĐỌC DỮ LIỆU
# =========================================================
df = load_main_data()
model_results = load_model_results()

if df is None:
    st.error("Không tìm thấy dữ liệu. Hãy kiểm tra lại thư mục data/raw hoặc data/pre_processed.")
    st.stop()

# Đảm bảo salary_usd là numeric nếu có
if "salary_usd" in df.columns:
    df["salary_usd"] = pd.to_numeric(df["salary_usd"], errors="coerce")

# =========================================================
# 5. SIDEBAR FILTER
# =========================================================
st.sidebar.header("🔎 Bộ lọc dữ liệu")

df_filtered = df.copy()

# Salary range
if "salary_usd" in df_filtered.columns:
    min_salary = int(np.nanmin(df_filtered["salary_usd"]))
    max_salary = int(np.nanmax(df_filtered["salary_usd"]))

    salary_range = st.sidebar.slider(
        "Khoảng lương (USD)",
        min_value=min_salary,
        max_value=max_salary,
        value=(min_salary, max_salary)
    )

    df_filtered = df_filtered[
        (df_filtered["salary_usd"] >= salary_range[0]) &
        (df_filtered["salary_usd"] <= salary_range[1])
    ]

# Experience level
if "experience_level" in df_filtered.columns:
    exp_options = sorted(df_filtered["experience_level"].dropna().astype(str).unique().tolist())
    selected_exp = st.sidebar.multiselect("Experience Level", exp_options, default=exp_options)
    if selected_exp:
        df_filtered = df_filtered[df_filtered["experience_level"].astype(str).isin(selected_exp)]

# Company size
if "company_size" in df_filtered.columns:
    company_size_options = sorted(df_filtered["company_size"].dropna().astype(str).unique().tolist())
    selected_company_size = st.sidebar.multiselect("Company Size", company_size_options, default=company_size_options)
    if selected_company_size:
        df_filtered = df_filtered[df_filtered["company_size"].astype(str).isin(selected_company_size)]

# Remote label
if "remote_label" in df_filtered.columns:
    remote_options = sorted(df_filtered["remote_label"].dropna().astype(str).unique().tolist())
    selected_remote = st.sidebar.multiselect("Remote Type", remote_options, default=remote_options)
    if selected_remote:
        df_filtered = df_filtered[df_filtered["remote_label"].astype(str).isin(selected_remote)]

# Education
if "education_required" in df_filtered.columns:
    edu_options = sorted(df_filtered["education_required"].dropna().astype(str).unique().tolist())
    selected_edu = st.sidebar.multiselect("Education Required", edu_options, default=edu_options)
    if selected_edu:
        df_filtered = df_filtered[df_filtered["education_required"].astype(str).isin(selected_edu)]

# Country
if "company_location" in df_filtered.columns:
    country_options = sorted(df_filtered["company_location"].dropna().astype(str).unique().tolist())
    selected_countries = st.sidebar.multiselect("Company Location", country_options)
    if selected_countries:
        df_filtered = df_filtered[df_filtered["company_location"].astype(str).isin(selected_countries)]

# Industry
if "industry" in df_filtered.columns:
    industry_options = sorted(df_filtered["industry"].dropna().astype(str).unique().tolist())
    selected_industries = st.sidebar.multiselect("Industry", industry_options)
    if selected_industries:
        df_filtered = df_filtered[df_filtered["industry"].astype(str).isin(selected_industries)]

st.sidebar.markdown("---")
st.sidebar.write(f"**Số bản ghi sau lọc:** {len(df_filtered):,}")

if len(df_filtered) == 0:
    st.warning("Không còn dữ liệu sau khi áp dụng bộ lọc. Hãy nới bộ lọc ở sidebar.")
    st.stop()

# =========================================================
# 6. TABS CHÍNH
# =========================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "1️⃣ Tổng quan dữ liệu",
    "2️⃣ Insight & Khai phá",
    "3️⃣ Hỗ trợ quyết định",
    "4️⃣ So sánh mô hình"
])


# =========================================================
# TAB 1 - TỔNG QUAN DỮ LIỆU
# =========================================================
with tab1:
    st.subheader("Tổng quan tập dữ liệu")
    build_kpi_row(df_filtered)

    st.markdown("---")
    st.subheader("Mô tả dữ liệu")

    info1, info2 = st.columns([1.2, 1])

    with info1:
        st.markdown("""
**Bài toán nghiên cứu**
- Phân tích dữ liệu việc làm AI
- Dự đoán mức lương `salary_usd`
- So sánh 2 mô hình:
  - Decision Tree Regressor
  - XGBoost Regressor

**Biến mục tiêu**
- `salary_usd`

**Một số đặc trưng quan trọng**
- `job_title`
- `experience_level`
- `company_location`
- `company_size`
- `remote_ratio`
- `education_required`
- `years_experience`
- `benefits_score`
- `job_description_length`
- `required_skills`
        """)

    with info2:
        missing_total = int(df_filtered.isna().sum().sum())
        st.markdown(f"""
**Thông tin nhanh**
- Số dòng hiện tại: **{len(df_filtered):,}**
- Số cột hiện tại: **{df_filtered.shape[1]:,}**
- Tổng giá trị rỗng: **{missing_total:,}**
- Tỷ lệ rỗng: **{(missing_total / (df_filtered.shape[0] * df_filtered.shape[1]) * 100):.4f}%**
        """)

    st.markdown("---")
    st.subheader("Phân phối mức lương")

    col1, col2 = st.columns(2)

    with col1:
        if "salary_usd" in df_filtered.columns:
            fig = px.histogram(
                df_filtered,
                x="salary_usd",
                nbins=50,
                title="Histogram của salary_usd",
                labels={"salary_usd": "Salary (USD)"}
            )
            fig.update_layout(height=420)
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        if "salary_usd" in df_filtered.columns:
            fig = px.box(
                df_filtered,
                y="salary_usd",
                points="outliers",
                title="Boxplot của salary_usd"
            )
            fig.update_layout(height=420)
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Lương theo các nhóm quan trọng")

    col3, col4 = st.columns(2)

    with col3:
        if "experience_level" in df_filtered.columns and "salary_usd" in df_filtered.columns:
            fig = px.box(
                df_filtered,
                x="experience_level",
                y="salary_usd",
                color="experience_level",
                title="Phân bố lương theo Experience Level"
            )
            fig.update_layout(height=450, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

    with col4:
        if "company_size" in df_filtered.columns and "salary_usd" in df_filtered.columns:
            temp = salary_summary_by_group(df_filtered, "company_size")
            if not temp.empty:
                fig = px.bar(
                    temp,
                    x="company_size",
                    y="median",
                    color="company_size",
                    text_auto=".2f",
                    title="Median Salary theo Company Size",
                    labels={"median": "Median Salary (USD)"}
                )
                fig.update_layout(height=450, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)

    col5, col6 = st.columns(2)

    with col5:
        if "remote_label" in df_filtered.columns and "salary_usd" in df_filtered.columns:
            temp = salary_summary_by_group(df_filtered, "remote_label")
            if not temp.empty:
                fig = px.bar(
                    temp,
                    x="remote_label",
                    y="median",
                    color="remote_label",
                    text_auto=".2f",
                    title="Median Salary theo hình thức làm việc",
                    labels={"median": "Median Salary (USD)"}
                )
                fig.update_layout(height=450, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)

    with col6:
        if "education_required" in df_filtered.columns and "salary_usd" in df_filtered.columns:
            temp = salary_summary_by_group(df_filtered, "education_required")
            if not temp.empty:
                fig = px.bar(
                    temp,
                    x="education_required",
                    y="median",
                    color="education_required",
                    text_auto=".2f",
                    title="Median Salary theo Education Required",
                    labels={"median": "Median Salary (USD)"}
                )
                fig.update_layout(height=450, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Tổng quan số lượng việc làm")

    col7, col8 = st.columns(2)

    with col7:
        if "company_location" in df_filtered.columns:
            top_country = (
                df_filtered["company_location"]
                .value_counts()
                .head(15)
                .reset_index()
            )
            top_country.columns = ["company_location", "count"]

            fig = px.bar(
                top_country.sort_values("count", ascending=True),
                x="count",
                y="company_location",
                orientation="h",
                title="Top 15 quốc gia có nhiều tin tuyển dụng nhất",
                text_auto=True
            )
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)

    with col8:
        if "posting_month_period" in df_filtered.columns:
            posting_trend = (
                df_filtered["posting_month_period"]
                .value_counts()
                .sort_index()
                .reset_index()
            )
            posting_trend.columns = ["posting_month_period", "count"]

            fig = px.line(
                posting_trend,
                x="posting_month_period",
                y="count",
                markers=True,
                title="Xu hướng số lượng tin tuyển dụng theo tháng đăng"
            )
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Xem trước dữ liệu")

    with st.expander("Mở bảng dữ liệu mẫu"):
        st.dataframe(df_filtered.head(50), use_container_width=True)


# =========================================================
# TAB 2 - INSIGHT & KHAI PHÁ
# =========================================================
with tab2:
    st.subheader("Phân tích insight và các mối quan hệ quan trọng")

    col1, col2 = st.columns(2)

    with col1:
        if "years_experience" in df_filtered.columns and "salary_usd" in df_filtered.columns:
            color_col = "experience_level" if "experience_level" in df_filtered.columns else None
            fig = px.scatter(
                df_filtered,
                x="years_experience",
                y="salary_usd",
                color=color_col,
                opacity=0.5,
                title="Mối quan hệ giữa Years Experience và Salary",
                labels={
                    "years_experience": "Years of Experience",
                    "salary_usd": "Salary (USD)"
                }
            )
            fig.update_layout(height=480)
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        if "benefits_score" in df_filtered.columns and "salary_usd" in df_filtered.columns:
            fig = px.scatter(
                df_filtered,
                x="benefits_score",
                y="salary_usd",
                opacity=0.5,
                title="Mối quan hệ giữa Benefits Score và Salary",
                labels={
                    "benefits_score": "Benefits Score",
                    "salary_usd": "Salary (USD)"
                }
            )
            fig.update_layout(height=480)
            st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        if "job_description_length" in df_filtered.columns and "salary_usd" in df_filtered.columns:
            fig = px.scatter(
                df_filtered,
                x="job_description_length",
                y="salary_usd",
                opacity=0.5,
                title="Job Description Length và Salary",
                labels={
                    "job_description_length": "Job Description Length",
                    "salary_usd": "Salary (USD)"
                }
            )
            fig.update_layout(height=480)
            st.plotly_chart(fig, use_container_width=True)

    with col4:
        if "days_to_deadline" in df_filtered.columns and "salary_usd" in df_filtered.columns:
            fig = px.scatter(
                df_filtered,
                x="days_to_deadline",
                y="salary_usd",
                opacity=0.5,
                title="Days to Deadline và Salary",
                labels={
                    "days_to_deadline": "Days to Deadline",
                    "salary_usd": "Salary (USD)"
                }
            )
            fig.update_layout(height=480)
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Heatmap các tổ hợp yếu tố")

    col5, col6 = st.columns(2)

    with col5:
        if all(col in df_filtered.columns for col in ["experience_level", "remote_label", "salary_usd"]):
            pivot = pd.pivot_table(
                df_filtered,
                index="experience_level",
                columns="remote_label",
                values="salary_usd",
                aggfunc="median"
            )
            fig = build_heatmap_from_pivot(
                pivot,
                title="Median Salary theo Experience Level × Remote Type",
                x_title="Remote Type",
                y_title="Experience Level"
            )
            st.plotly_chart(fig, use_container_width=True)

    with col6:
        if all(col in df_filtered.columns for col in ["experience_level", "company_size", "salary_usd"]):
            pivot = pd.pivot_table(
                df_filtered,
                index="experience_level",
                columns="company_size",
                values="salary_usd",
                aggfunc="median"
            )
            fig = build_heatmap_from_pivot(
                pivot,
                title="Median Salary theo Experience Level × Company Size",
                x_title="Company Size",
                y_title="Experience Level"
            )
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Quốc gia và kỹ năng nổi bật")

    col7, col8 = st.columns(2)

    with col7:
        if "company_location" in df_filtered.columns and "salary_usd" in df_filtered.columns:
            min_count = st.slider(
                "Ngưỡng số lượng mẫu tối thiểu để xét quốc gia",
                min_value=1,
                max_value=300,
                value=50,
                step=1
            )

            country_stat = (
                df_filtered.groupby("company_location")["salary_usd"]
                .agg(["count", "median", "mean"])
                .reset_index()
            )
            country_stat = country_stat[country_stat["count"] >= min_count]
            country_stat = country_stat.sort_values("median", ascending=False).head(15)

            if len(country_stat) > 0:
                fig = px.bar(
                    country_stat.sort_values("median", ascending=True),
                    x="median",
                    y="company_location",
                    orientation="h",
                    color="count",
                    title="Top quốc gia có Median Salary cao (lọc theo số mẫu tối thiểu)",
                    labels={"median": "Median Salary (USD)", "company_location": "Country"}
                )
                fig.update_layout(height=500)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Không có quốc gia nào đạt ngưỡng số mẫu hiện tại.")

    with col8:
        top_skills = get_top_skills_from_required_skills(df_filtered, top_n=15)
        if not top_skills.empty:
            fig = px.bar(
                top_skills.sort_values("count", ascending=True),
                x="count",
                y="skill",
                orientation="h",
                title="Top 15 skills xuất hiện nhiều nhất"
            )
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Không có dữ liệu required_skills để phân tích.")

    st.markdown("---")
    st.subheader("Bảng tóm tắt phục vụ khai phá")

    summary_options = []
    for col in ["experience_level", "company_size", "remote_label", "education_required", "industry", "company_location"]:
        if col in df_filtered.columns:
            summary_options.append(col)

    if summary_options:
        selected_summary_col = st.selectbox(
            "Chọn biến để tóm tắt lương theo nhóm",
            options=summary_options
        )

        temp = salary_summary_by_group(df_filtered, selected_summary_col)
        if not temp.empty:
            st.dataframe(temp, use_container_width=True)


# =========================================================
# TAB 3 - HỖ TRỢ QUYẾT ĐỊNH
# =========================================================
with tab3:
    st.subheader("Biểu đồ hỗ trợ quyết định")

    st.markdown("""
Phần này tập trung vào các câu hỏi ra quyết định như:
- ứng viên nên đầu tư kỹ năng nào?
- mức lương thay đổi thế nào theo kinh nghiệm và quốc gia?
- loại công ty hoặc hình thức làm việc nào có xu hướng trả lương cao hơn?
""")

    st.markdown("---")
    st.subheader("Skill premium: kỹ năng nào đi kèm mức lương tốt hơn?")

    skill_cols = get_skill_columns(df_filtered)

    if skill_cols:
        # Chuyển từ has_python -> python
        skill_names = [col.replace("has_", "") for col in skill_cols]
        display_skill_names = [s.replace("_", " ") for s in skill_names]

        selected_skill_display = st.selectbox(
            "Chọn một skill để so sánh",
            options=display_skill_names,
            index=0
        )

        selected_skill_col = "has_" + selected_skill_display.replace(" ", "_")

        if selected_skill_col in df_filtered.columns:
            temp = (
                df_filtered.groupby(selected_skill_col)["salary_usd"]
                .agg(["count", "mean", "median"])
                .reset_index()
            )
            temp[selected_skill_col] = temp[selected_skill_col].map({0: "Không có", 1: "Có"})

            col1, col2 = st.columns(2)

            with col1:
                fig = px.bar(
                    temp,
                    x=selected_skill_col,
                    y="median",
                    color=selected_skill_col,
                    text_auto=".2f",
                    title=f"Median Salary theo skill: {selected_skill_display}"
                )
                fig.update_layout(height=420, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                fig = px.bar(
                    temp,
                    x=selected_skill_col,
                    y="count",
                    color=selected_skill_col,
                    text_auto=True,
                    title=f"Số lượng bản ghi có/không có skill: {selected_skill_display}"
                )
                fig.update_layout(height=420, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Không tìm thấy các cột kỹ năng dạng has_<skill>.")

    st.markdown("---")
    st.subheader("So sánh lương theo nhóm hỗ trợ ra quyết định")

    col3, col4 = st.columns(2)

    with col3:
        if "company_location" in df_filtered.columns and "salary_usd" in df_filtered.columns:
            country_summary = (
                df_filtered.groupby("company_location")["salary_usd"]
                .agg(["count", "median"])
                .reset_index()
                .sort_values("median", ascending=False)
                .head(10)
            )

            fig = px.bar(
                country_summary.sort_values("median", ascending=True),
                x="median",
                y="company_location",
                orientation="h",
                color="count",
                title="Top 10 quốc gia theo median salary",
                labels={"median": "Median Salary (USD)"}
            )
            fig.update_layout(height=450)
            st.plotly_chart(fig, use_container_width=True)

    with col4:
        if "job_title" in df_filtered.columns and "salary_usd" in df_filtered.columns:
            job_summary = (
                df_filtered.groupby("job_title")["salary_usd"]
                .agg(["count", "median"])
                .reset_index()
            )
            # Lọc để tránh job có quá ít mẫu
            job_summary = job_summary[job_summary["count"] >= 20]
            job_summary = job_summary.sort_values("median", ascending=False).head(10)

            if len(job_summary) > 0:
                fig = px.bar(
                    job_summary.sort_values("median", ascending=True),
                    x="median",
                    y="job_title",
                    orientation="h",
                    color="count",
                    title="Top 10 job title theo median salary (ít nhất 20 mẫu)",
                    labels={"median": "Median Salary (USD)"}
                )
                fig.update_layout(height=450)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Không có đủ dữ liệu job_title theo ngưỡng lọc hiện tại.")

    st.markdown("---")
    st.subheader("Bảng gợi ý ra quyết định")

    decision_tables = []

    if "experience_level" in df_filtered.columns:
        temp = salary_summary_by_group(df_filtered, "experience_level")
        if not temp.empty:
            temp["group_type"] = "experience_level"
            temp.rename(columns={"experience_level": "group_value"}, inplace=True)
            decision_tables.append(temp)

    if "company_size" in df_filtered.columns:
        temp = salary_summary_by_group(df_filtered, "company_size")
        if not temp.empty:
            temp["group_type"] = "company_size"
            temp.rename(columns={"company_size": "group_value"}, inplace=True)
            decision_tables.append(temp)

    if "remote_label" in df_filtered.columns:
        temp = salary_summary_by_group(df_filtered, "remote_label")
        if not temp.empty:
            temp["group_type"] = "remote_label"
            temp.rename(columns={"remote_label": "group_value"}, inplace=True)
            decision_tables.append(temp)

    if decision_tables:
        decision_df = pd.concat(decision_tables, ignore_index=True)
        st.dataframe(decision_df, use_container_width=True)

    st.markdown("---")
    st.subheader("Nhận xét tự động theo dữ liệu đang lọc")

    auto_notes = []

    if "experience_level" in df_filtered.columns and "salary_usd" in df_filtered.columns:
        temp = salary_summary_by_group(df_filtered, "experience_level")
        if not temp.empty:
            top_exp = temp.iloc[0]
            auto_notes.append(
                f"- Nhóm **{top_exp['experience_level']}** đang có median salary cao nhất, khoảng **{format_currency(top_exp['median'])}**."
            )

    if "remote_label" in df_filtered.columns and "salary_usd" in df_filtered.columns:
        temp = salary_summary_by_group(df_filtered, "remote_label")
        if not temp.empty:
            top_remote = temp.iloc[0]
            auto_notes.append(
                f"- Hình thức làm việc **{top_remote['remote_label']}** đang có median salary cao nhất, khoảng **{format_currency(top_remote['median'])}**."
            )

    if "company_size" in df_filtered.columns and "salary_usd" in df_filtered.columns:
        temp = salary_summary_by_group(df_filtered, "company_size")
        if not temp.empty:
            top_size = temp.iloc[0]
            auto_notes.append(
                f"- Nhóm công ty **{top_size['company_size']}** có median salary cao nhất, khoảng **{format_currency(top_size['median'])}**."
            )

    if not auto_notes:
        auto_notes.append("- Chưa đủ dữ liệu để sinh nhận xét tự động.")

    for note in auto_notes:
        st.markdown(note)


# =========================================================
# TAB 4 - SO SÁNH MÔ HÌNH
# =========================================================
with tab4:
    st.subheader("So sánh 2 mô hình huấn luyện")

    validation_compare = model_results["validation_compare"]
    final_test_compare = model_results["final_test_compare"]
    dt_pred = model_results["dt_pred"]
    xgb_pred = model_results["xgb_pred"]
    dt_fi = model_results["dt_fi"]
    xgb_fi = model_results["xgb_fi"]

    # -----------------------------------------------------
    # Metrics summary
    # -----------------------------------------------------
    st.markdown("### Kết quả so sánh metric")

    if validation_compare is not None and not validation_compare.empty:
        st.markdown("**Validation Comparison**")
        st.dataframe(validation_compare, use_container_width=True)

        fig = metric_bar_chart(validation_compare, "So sánh metric trên Validation")
        if fig:
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Không tìm thấy file best_validation_comparison.csv")

    st.markdown("---")

    if final_test_compare is not None and not final_test_compare.empty:
        st.markdown("**Final Test Comparison**")
        st.dataframe(final_test_compare, use_container_width=True)

        fig = metric_bar_chart(final_test_compare, "So sánh metric trên Test")
        if fig:
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Không tìm thấy file final_test_comparison.csv")

    # -----------------------------------------------------
    # Highlight mô hình tốt nhất
    # -----------------------------------------------------
    st.markdown("---")
    st.markdown("### Mô hình tốt nhất")

    if final_test_compare is not None and not final_test_compare.empty:
        # Giả sử model đứng đầu là tốt nhất theo notebook của bạn
        best_model_name = final_test_compare.iloc[0]["model"] if "model" in final_test_compare.columns else "Unknown"

        col1, col2, col3, col4 = st.columns(4)

        best_row = final_test_compare.iloc[0]

        with col1:
            st.metric("Best Model", best_model_name)
        with col2:
            if "RMSE" in best_row.index:
                st.metric("RMSE", f"{best_row['RMSE']:,.2f}")
        with col3:
            if "MAE" in best_row.index:
                st.metric("MAE", f"{best_row['MAE']:,.2f}")
        with col4:
            if "R2" in best_row.index:
                st.metric("R²", f"{best_row['R2']:.4f}")

    # -----------------------------------------------------
    # Actual vs Predicted
    # -----------------------------------------------------
    st.markdown("---")
    st.markdown("### Actual vs Predicted")

    col1, col2 = st.columns(2)

    with col1:
        fig = actual_vs_pred_plot(dt_pred, "Decision Tree")
        if fig:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Không tìm thấy dữ liệu prediction của Decision Tree.")

    with col2:
        fig = actual_vs_pred_plot(xgb_pred, "XGBoost")
        if fig:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Không tìm thấy dữ liệu prediction của XGBoost.")

    # -----------------------------------------------------
    # Residual distribution
    # -----------------------------------------------------
    st.markdown("---")
    st.markdown("### Residual Distribution")

    col3, col4 = st.columns(2)

    with col3:
        fig = residual_hist_plot(dt_pred, "Decision Tree")
        if fig:
            st.plotly_chart(fig, use_container_width=True)

    with col4:
        fig = residual_hist_plot(xgb_pred, "XGBoost")
        if fig:
            st.plotly_chart(fig, use_container_width=True)

    # -----------------------------------------------------
    # Feature importance
    # -----------------------------------------------------
    st.markdown("---")
    st.markdown("### Feature Importance")

    col5, col6 = st.columns(2)

    with col5:
        fig = feature_importance_plot(dt_fi, "Decision Tree", top_n=15)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Không tìm thấy feature importance của Decision Tree.")

    with col6:
        fig = feature_importance_plot(xgb_fi, "XGBoost", top_n=15)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Không tìm thấy feature importance của XGBoost.")

    # -----------------------------------------------------
    # Prediction table
    # -----------------------------------------------------
    st.markdown("---")
    st.markdown("### Xem trước dữ liệu dự đoán")

    pred_option = st.radio(
        "Chọn mô hình để xem prediction sample",
        options=["Decision Tree", "XGBoost"],
        horizontal=True
    )

    if pred_option == "Decision Tree":
        if dt_pred is not None and not dt_pred.empty:
            st.dataframe(dt_pred.head(50), use_container_width=True)
        else:
            st.info("Không có dữ liệu prediction của Decision Tree.")
    else:
        if xgb_pred is not None and not xgb_pred.empty:
            st.dataframe(xgb_pred.head(50), use_container_width=True)
        else:
            st.info("Không có dữ liệu prediction của XGBoost.")


# =========================================================
# 7. FOOTER
# =========================================================
st.markdown("---")
st.caption("Dashboard phục vụ đồ án môn Khai phá dữ liệu: Phân tích và dự đoán mức lương việc làm AI bằng Decision Tree và XGBoost.")