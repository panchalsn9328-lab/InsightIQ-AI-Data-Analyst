
import streamlit as st
import hashlib
import pandas as pd
import numpy as np
import plotly.express as px
from datetime import date, timedelta
from modules.analytics import (
    generate_data_profile,
    generate_statistical_summary,
    detect_outliers,
    generate_correlation_matrix
)
from modules.ai_engine import generate_business_insights, answer_data_question, get_ai_status, get_chart_data


def render_ai_chart(chart_info: dict, widget_key: str) -> None:
    """Render an interactive AI-result chart with selectable chart types and PNG export."""
    chart_df = pd.DataFrame(chart_info.get("rows", []))
    if chart_df.empty or not {"group", "value"}.issubset(chart_df.columns):
        return

    chart_title = (
        f"{chart_info.get('operation', 'total').title()} "
        f"{chart_info.get('metric', 'Value')} by "
        f"{chart_info.get('group_column', 'Group')}"
    )

    chart_type = st.selectbox(
        "Chart type",
        options=["Bar", "Pie", "Line"],
        index=0,
        key=f"{widget_key}_chart_type",
        help="Choose how to view the verified grouped results.",
    )

    if chart_type == "Bar":
        fig = px.bar(
            chart_df, x="group", y="value",
            title=chart_title,
            labels={"group": chart_info.get("group_column", "Group"),
                    "value": chart_info.get("metric", "Value")},
            text_auto=".2s",
        )
    elif chart_type == "Pie":
        fig = px.pie(
            chart_df, names="group", values="value",
            title=chart_title,
            hole=0.38,
        )
    else:
        fig = px.line(
            chart_df, x="group", y="value",
            title=f"{chart_title} — line comparison",
            markers=True,
            labels={"group": chart_info.get("group_column", "Group"),
                    "value": chart_info.get("metric", "Value")},
        )

    fig.update_layout(
        template="plotly_white",
        margin=dict(l=18, r=18, t=58, b=18),
        font=dict(family="DM Sans, sans-serif", color="#263B3A"),
        title=dict(x=0.02, xanchor="left"),
        height=390,
    )
    fig.update_xaxes(showgrid=False)
    st.plotly_chart(
        fig,
        use_container_width=True,
        key=f"{widget_key}_plot",
        config={
            "displaylogo": False,
            "displayModeBar": True,
            "toImageButtonOptions": {
                "format": "png",
                "filename": "insightiq-chart",
                "height": 800,
                "width": 1200,
                "scale": 2,
            },
        },
    )
    st.caption("To export this chart as PNG, select the camera icon in the chart toolbar.")


st.set_page_config(
    page_title="InsightIQ | AI Data Analyst",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------- DESIGN SYSTEM --------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #F7F7F4;
    --surface: #FFFFFF;
    --ink: #263B3A;
    --muted: #788782;
    --teal: #54877D;
    --border: #E5E9E5;
    --amber: #D5A66B;
}

.stApp {
    background: var(--bg);
    color: var(--ink);
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] .block-container {
    padding-top: 2rem;
}

.block-container {
    padding-top: 2.2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

h1, h2, h3 {
    color: var(--ink) !important;
    letter-spacing: -0.6px;
    font-weight: 700 !important;
}

p, label, .stMarkdown {
    color: var(--ink);
}

.brand {
    font-size: 25px;
    font-weight: 800;
    letter-spacing: -1px;
    color: var(--ink);
    margin-bottom: 4px;
}

.brand span {
    color: var(--teal);
}

.brand-caption {
    color: var(--muted);
    font-size: 12px;
    margin-bottom: 30px;
}

.eyebrow {
    color: var(--teal);
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}

.hero {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 27px 30px;
    margin-bottom: 25px;
}

.hero-title {
    font-size: 28px;
    font-weight: 800;
    color: var(--ink);
    letter-spacing: -1px;
    margin: 8px 0;
}

.hero-description {
    color: var(--muted);
    font-size: 14px;
    line-height: 1.7;
}

.metric-card {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 15px;
    padding: 20px;
    min-height: 122px;
}

.metric-label {
    color: var(--muted);
    font-size: 12px;
    font-weight: 600;
    margin-bottom: 12px;
}

.metric-value {
    color: var(--ink);
    font-size: 28px;
    font-weight: 800;
    letter-spacing: -1px;
}

.metric-note {
    color: var(--teal);
    font-size: 11px;
    margin-top: 5px;
}

.section-heading {
    font-size: 19px;
    font-weight: 700;
    color: var(--ink);
    margin: 25px 0 14px;
}

.panel {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 15px;
    padding: 19px;
}

.stButton > button {
    background: var(--teal);
    color: white;
    border: none;
    border-radius: 9px;
    min-height: 42px;
    font-weight: 600;
}

.stButton > button:hover {
    background: #426F66;
    color: white;
    border: none;
}

.stDownloadButton > button {
    background: #FFFFFF;
    color: var(--ink);
    border: 1px solid var(--border);
    border-radius: 9px;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 18px;
    border-bottom: 1px solid var(--border);
}

.stTabs [data-baseweb="tab"] {
    color: var(--muted);
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    color: var(--teal) !important;
}

div[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
}

hr {
    border-color: var(--border);
}
</style>
""", unsafe_allow_html=True)


# -------------------- SAMPLE DATA --------------------

@st.cache_data
def create_sample_data():
    np.random.seed(42)
    rows = 180

    dates = [
        date.today() - timedelta(days=int(x))
        for x in np.random.randint(0, 365, rows)
    ]

    categories = np.random.choice(
        ["Technology", "Furniture", "Office Supplies", "Electronics"],
        rows
    )

    regions = np.random.choice(
        ["North", "South", "East", "West"],
        rows
    )

    units = np.random.randint(1, 20, rows)
    sales = units * np.random.randint(250, 1800, rows)
    profit = (sales * np.random.uniform(0.08, 0.35, rows)).round(2)

    return pd.DataFrame({
        "Date": dates,
        "Region": regions,
        "Category": categories,
        "Units": units,
        "Sales": sales,
        "Profit": profit,
        "Customer Segment": np.random.choice(
            ["Consumer", "Corporate", "Small Business"], rows
        )
    })


# -------------------- DATA LOADING --------------------

def load_uploaded_file(file):
    extension = file.name.split(".")[-1].lower()

    if extension == "csv":
        return pd.read_csv(file)

    if extension in ["xlsx", "xls"]:
        return pd.read_excel(file)

    raise ValueError("Unsupported file format. Upload CSV or Excel.")


# -------------------- SIDEBAR --------------------

with st.sidebar:
    st.markdown("""
    <div class="brand">Insight<span>IQ</span></div>
    <div class="brand-caption">Your intelligent data workspace</div>
    """, unsafe_allow_html=True)

    st.markdown("### Workspace")

    uploaded_file = st.file_uploader(
        "Upload your dataset",
        type=["csv", "xlsx", "xls"],
        help="Upload a CSV or Excel file to start analysing."
    )

    st.caption("Supported formats: CSV, XLSX, XLS")

    st.divider()

    st.markdown("### Data source")

    use_sample = st.toggle(
        "Use sample dataset",
        value=uploaded_file is None
    )

    st.divider()

    st.markdown("### Workspace status")
    st.success("Analysis engine ready")

    st.caption("InsightIQ · AI Data Analyst")


# -------------------- SELECT DATA --------------------

df = None
source_name = ""

if uploaded_file is not None and not use_sample:
    try:
        df = load_uploaded_file(uploaded_file)
        source_name = uploaded_file.name
    except Exception as error:
        st.error(f"Unable to read file: {error}")
        st.stop()

elif use_sample:
    df = create_sample_data()
    source_name = "InsightIQ Sample Dataset"

else:
    st.info("Upload a dataset or enable the sample dataset in the sidebar.")
    st.stop()

if df is None or df.empty:
    st.warning("The uploaded dataset is empty.")
    st.stop()

# Convert likely date columns so CSV/Excel date text can be used in trend charts.
for column in df.columns:
    if pd.api.types.is_object_dtype(df[column]) or pd.api.types.is_string_dtype(df[column]):
        column_name = str(column).lower()
        if "date" in column_name or "time" in column_name:
            parsed_dates = pd.to_datetime(df[column], errors="coerce")
            if len(df) and parsed_dates.notna().mean() >= 0.60:
                df[column] = parsed_dates

# Clear previous cleaning output whenever the active source changes.
# This prevents results from an older file appearing under a newly uploaded file.
if uploaded_file is not None and not use_sample:
    dataset_signature = hashlib.sha256(uploaded_file.getvalue()).hexdigest()
else:
    dataset_signature = f"sample:{source_name}:{df.shape}:{tuple(df.columns)}"

if st.session_state.get("active_dataset_signature") != dataset_signature:
    st.session_state.pop("cleaned_data", None)
    st.session_state.pop("cleaning_report", None)
    st.session_state.pop("insightiq_latest_insights", None)
    st.session_state["active_dataset_signature"] = dataset_signature

# -------------------- DATA OVERVIEW --------------------

row_count, col_count = df.shape
numeric_cols = df.select_dtypes(include="number").columns.tolist()
missing_count = int(df.isna().sum().sum())
duplicate_count = int(df.duplicated().sum())

st.markdown("""
<div class="hero">
    <div class="eyebrow">DATA INTELLIGENCE WORKSPACE</div>
    <div class="hero-title">Make better decisions with your data.</div>
    <div class="hero-description">
        Explore datasets, discover patterns and transform raw information
        into meaningful business insights.
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("### Overview")

st.caption(f"Currently analysing: {source_name}")

c1, c2, c3, c4 = st.columns(4)

metrics = [
    (c1, "Total Records", f"{row_count:,}", "Rows in your dataset"),
    (c2, "Total Columns", f"{col_count:,}", "Available attributes"),
    (c3, "Missing Values", f"{missing_count:,}", "Empty data cells"),
    (c4, "Duplicate Rows", f"{duplicate_count:,}", "Repeated records")
]

for col, label, value, note in metrics:
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """, unsafe_allow_html=True)

# -------------------- NAVIGATION TABS --------------------

st.markdown('<div class="section-heading">Explore your dataset</div>',
            unsafe_allow_html=True)

tab_overview, tab_profile, tab_visuals, tab_quality, tab_ai = st.tabs([
    "Data Preview",
    "Data Intelligence",
    "Visual Analytics",
    "Data Quality",
    "AI Analyst"
])

# -------------------- DATA PREVIEW --------------------

with tab_overview:
    st.markdown("#### Dataset preview")
    st.caption("Inspect the first records and understand your data structure.")

    st.dataframe(
        df.head(100),
        width="stretch",
        hide_index=True
    )

    st.markdown("#### Column information")

    info_df = pd.DataFrame({
        "Column": df.columns,
        "Data Type": [str(x) for x in df.dtypes],
        "Missing Values": df.isna().sum().values,
        "Unique Values": df.nunique().values
    })

    st.dataframe(info_df, width="stretch", hide_index=True)

    csv_data = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download current dataset",
        data=csv_data,
        file_name="insightiq_dataset.csv",
        mime="text/csv"
    )


# -------------------- DATA INTELLIGENCE --------------------

with tab_profile:
    st.markdown("#### Automated data intelligence")
    st.caption(
        "Automatically profile your dataset and discover "
        "statistical patterns, outliers and relationships."
    )

    profile = generate_data_profile(df)
    summary = generate_statistical_summary(df)
    outliers = detect_outliers(df)
    correlation = generate_correlation_matrix(df)

    st.markdown("##### Dataset health")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Memory usage",
        f"{profile['memory_usage_mb']:.2f} MB"
    )

    col2.metric(
        "Missing values",
        profile["missing_values"]
    )

    col3.metric(
        "Duplicate records",
        profile["duplicate_rows"]
    )

    st.divider()

    st.markdown("##### Column profiling")

    profile_df = pd.DataFrame(profile["columns"])
    st.dataframe(
        profile_df,
        width="stretch",
        hide_index=True
    )

    st.divider()

    st.markdown("##### Statistical analysis")

    if summary:
        summary_df = pd.DataFrame(summary).T
        st.dataframe(
            summary_df,
            width="stretch"
        )
    else:
        st.info("No numerical columns found.")

    st.divider()

    st.markdown("##### Outlier detection")

    if outliers:
        outlier_df = pd.DataFrame([
            {
                "Column": column,
                "Outliers": values["outlier_count"],
                "Lower Limit": values["lower_limit"],
                "Upper Limit": values["upper_limit"]
            }
            for column, values in outliers.items()
        ])

        st.dataframe(
            outlier_df,
            width="stretch",
            hide_index=True
        )
    else:
        st.info("Not enough numerical data for outlier detection.")

    st.divider()

    st.markdown("##### Correlation analysis")

    if correlation is not None:
        import plotly.express as px

        fig = px.imshow(
            correlation,
            text_auto=".2f",
            color_continuous_scale="Teal",
            aspect="auto",
            title="Numerical feature correlation"
        )

        fig.update_layout(
            template="plotly_white",
            height=450
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )
    else:
        st.info(
            "At least two numerical columns are required "
            "for correlation analysis."
        )


# -------------------- VISUAL ANALYTICS --------------------


with tab_visuals:
    st.markdown("#### Business intelligence")
    st.caption(
        "Explore performance, compare business segments and identify trends in your data."
    )

    if numeric_cols:

        categorical_cols = df.select_dtypes(
            include=["object", "category", "string"]
        ).columns.tolist()

        date_cols = df.select_dtypes(
            include=["datetime", "datetimetz"]
        ).columns.tolist()

        # BUSINESS METRIC CONTROLS
        st.markdown("### Analysis controls")

        c1, c2, c3 = st.columns(3)

        with c1:
            selected_metric = st.selectbox(
                "Business metric",
                numeric_cols,
                key="bi_metric"
            )

        with c2:
            aggregation = st.selectbox(
                "Aggregation",
                ["Sum", "Average", "Maximum", "Minimum", "Count"],
                key="bi_aggregation"
            )

        with c3:
            if categorical_cols:
                selected_dimension = st.selectbox(
                    "Business dimension",
                    categorical_cols,
                    key="bi_dimension"
                )
            else:
                selected_dimension = None

        # AGGREGATION FUNCTION
        if aggregation == "Sum":
            agg_func = "sum"
        elif aggregation == "Average":
            agg_func = "mean"
        elif aggregation == "Maximum":
            agg_func = "max"
        elif aggregation == "Minimum":
            agg_func = "min"
        else:
            agg_func = "count"

        # KPI SUMMARY
        st.markdown("### Performance snapshot")

        metric_value = df[selected_metric].agg(agg_func)

        k1, k2, k3 = st.columns(3)

        with k1:
            st.metric(
                "Selected metric",
                f"{metric_value:,.2f}"
            )

        with k2:
            st.metric(
                "Total records",
                f"{len(df):,}"
            )

        with k3:
            st.metric(
                "Unique values",
                f"{df[selected_metric].nunique():,}"
            )

        st.divider()

        # CATEGORY PERFORMANCE
        if selected_dimension:

            st.markdown("### Segment performance")

            grouped = (
                df.groupby(selected_dimension, dropna=False)[selected_metric]
                .agg(agg_func)
                .reset_index()
                .sort_values(selected_metric, ascending=False)
            )

            grouped[selected_dimension] = (
                grouped[selected_dimension].astype(str)
            )

            chart_left, chart_right = st.columns(2)

            with chart_left:
                st.markdown("**Category ranking**")

                fig_bar = px.bar(
                    grouped.head(10),
                    x=selected_metric,
                    y=selected_dimension,
                    orientation="h",
                    color=selected_metric,
                    color_continuous_scale=["#DCECE8", "#267A68"],
                    template="plotly_white"
                )

                fig_bar.update_layout(
                    height=400,
                    yaxis={"categoryorder": "total ascending"},
                    coloraxis_showscale=False,
                    margin=dict(l=10, r=10, t=20, b=10)
                )

                st.plotly_chart(
                    fig_bar,
                    width="stretch"
                )

            with chart_right:
                st.markdown("**Share by category**")

                fig_pie = px.pie(
                    grouped.head(8),
                    names=selected_dimension,
                    values=selected_metric,
                    hole=0.55,
                    color_discrete_sequence=px.colors.qualitative.Set2
                )

                fig_pie.update_layout(
                    height=400,
                    margin=dict(l=10, r=10, t=20, b=10),
                    legend_title_text="Category"
                )

                st.plotly_chart(
                    fig_pie,
                    width="stretch"
                )

            with st.expander("View detailed segment data"):
                st.dataframe(
                    grouped,
                    width="stretch",
                    hide_index=True
                )

        st.divider()

        # DISTRIBUTION AND RELATIONSHIP
        st.markdown("### Metric exploration")

        chart_left, chart_right = st.columns(2)

        with chart_left:
            st.markdown("**Value distribution**")

            fig_hist = px.histogram(
                df,
                x=selected_metric,
                nbins=30,
                marginal="box",
                color_discrete_sequence=["#267A68"],
                template="plotly_white"
            )

            fig_hist.update_layout(
                height=380,
                margin=dict(l=10, r=10, t=20, b=10)
            )

            st.plotly_chart(
                fig_hist,
                width="stretch"
            )

        with chart_right:
            st.markdown("**Metric relationship**")

            if len(numeric_cols) >= 2:
                second_metric = st.selectbox(
                    "Compare with",
                    [c for c in numeric_cols if c != selected_metric],
                    key="bi_second_metric"
                )

                fig_scatter = px.scatter(
                    df,
                    x=selected_metric,
                    y=second_metric,
                    color=selected_dimension if selected_dimension else None,
                    template="plotly_white",
                    opacity=0.75
                )

                fig_scatter.update_layout(
                    height=380,
                    margin=dict(l=10, r=10, t=20, b=10)
                )

                st.plotly_chart(
                    fig_scatter,
                    width="stretch"
                )
            else:
                st.info(
                    "At least two numerical columns are required for relationship analysis."
                )

        # TIME SERIES ANALYSIS
        if date_cols:
            st.divider()
            st.markdown("### Time-based performance")

            selected_date = st.selectbox(
                "Select date column",
                date_cols,
                key="bi_date"
            )

            trend_df = df[[selected_date, selected_metric]].copy()
            trend_df[selected_date] = pd.to_datetime(
                trend_df[selected_date],
                errors="coerce"
            )
            trend_df = trend_df.dropna()

            if not trend_df.empty:
                trend_df = (
                    trend_df.groupby(
                        pd.Grouper(key=selected_date, freq="ME")
                    )[selected_metric]
                    .agg(agg_func)
                    .reset_index()
                    .dropna()
                )

                fig_line = px.line(
                    trend_df,
                    x=selected_date,
                    y=selected_metric,
                    markers=True,
                    template="plotly_white",
                    color_discrete_sequence=["#267A68"]
                )

                fig_line.update_layout(
                    height=400,
                    xaxis_title="Period",
                    yaxis_title=selected_metric
                )

                st.plotly_chart(
                    fig_line,
                    width="stretch"
                )
            else:
                st.info("No valid date values found.")

    else:
        st.info(
            "This dataset does not contain numerical columns for business analysis."
        )


# -------------------- DATA QUALITY --------------------


with tab_quality:
    st.markdown("#### Data quality & cleaning")
    st.caption(
        "Inspect data issues, apply cleaning operations and export your refined dataset."
    )

    # ORIGINAL DATA QUALITY REPORT
    duplicate_count = int(df.duplicated().sum())
    missing_count = int(df.isna().sum().sum())

    quality_df = pd.DataFrame({
        "Column": df.columns,
        "Missing Values": df.isna().sum().values,
        "Missing %": (df.isna().mean().values * 100).round(2),
        "Data Type": [str(x) for x in df.dtypes],
        "Unique Values": df.nunique().values
    })

    st.markdown("### Dataset health")

    q1, q2, q3, q4 = st.columns(4)

    q1.metric("Total records", f"{len(df):,}")
    q2.metric("Missing cells", f"{missing_count:,}")
    q3.metric("Duplicate rows", f"{duplicate_count:,}")
    q4.metric("Total columns", f"{len(df.columns):,}")

    st.divider()

    st.markdown("### Column quality report")

    st.dataframe(
        quality_df,
        width="stretch",
        hide_index=True
    )

    # OUTLIER DETECTION
    st.divider()
    st.markdown("### Outlier inspection")

    numeric_quality_cols = df.select_dtypes(
        include="number"
    ).columns.tolist()

    outlier_counts = {}

    for col in numeric_quality_cols:
        series = df[col].dropna()

        if len(series) >= 4:
            q1_val = series.quantile(0.25)
            q3_val = series.quantile(0.75)
            iqr = q3_val - q1_val

            lower = q1_val - 1.5 * iqr
            upper = q3_val + 1.5 * iqr

            count = int(
                ((series < lower) | (series > upper)).sum()
            )

            outlier_counts[col] = count

    if outlier_counts:
        outlier_df = pd.DataFrame({
            "Column": list(outlier_counts.keys()),
            "Outlier Count": list(outlier_counts.values())
        })

        st.dataframe(
            outlier_df,
            width="stretch",
            hide_index=True
        )
    else:
        st.info("No suitable numerical columns for outlier detection.")

    # CLEANING CONTROLS
    st.divider()
    st.markdown("### Cleaning workspace")
    st.caption(
        "Choose the cleaning operations you want to apply to your dataset."
    )

    missing_strategy = st.selectbox(
        "Handle missing values",
        [
            "Keep missing values",
            "Remove rows with missing values",
            "Fill numerical with median and text with mode"
        ],
        index=2,
        key="quality_missing_strategy"
    )

    remove_duplicates = st.checkbox(
        "Remove duplicate rows",
        value=True,
        key="quality_remove_duplicates"
    )

    remove_outliers = st.checkbox(
        "Remove numerical outliers using IQR",
        value=False,
        key="quality_remove_outliers"
    )

    st.caption(
        "Outlier removal can discard valid extreme observations. "
        "Review the report before enabling it."
    )

    if st.button(
        "Apply cleaning operations",
        type="primary",
        width="stretch"
    ):

        cleaned_df = df.copy()
        original_rows = len(cleaned_df)

        # HANDLE MISSING VALUES
        if missing_strategy == "Remove rows with missing values":
            cleaned_df = cleaned_df.dropna()

        elif missing_strategy == "Fill numerical with median and text with mode":

            for col in cleaned_df.columns:

                if cleaned_df[col].isna().any():

                    if pd.api.types.is_numeric_dtype(cleaned_df[col]):
                        median_value = cleaned_df[col].median()

                        if pd.notna(median_value):
                            cleaned_df[col] = cleaned_df[col].fillna(
                                median_value
                            )

                    else:
                        mode_values = cleaned_df[col].mode(dropna=True)

                        if not mode_values.empty:
                            cleaned_df[col] = cleaned_df[col].fillna(
                                mode_values.iloc[0]
                            )

        # REMOVE DUPLICATES
        duplicates_removed = 0

        if remove_duplicates:
            before_duplicates = len(cleaned_df)
            cleaned_df = cleaned_df.drop_duplicates()
            duplicates_removed = before_duplicates - len(cleaned_df)

        # REMOVE OUTLIERS
        outliers_removed = 0

        if remove_outliers:

            for col in numeric_quality_cols:

                if col not in cleaned_df.columns:
                    continue

                series = cleaned_df[col].dropna()

                if len(series) < 4:
                    continue

                q1_val = series.quantile(0.25)
                q3_val = series.quantile(0.75)
                iqr = q3_val - q1_val

                lower = q1_val - 1.5 * iqr
                upper = q3_val + 1.5 * iqr

                before_outliers = len(cleaned_df)

                cleaned_df = cleaned_df[
                    cleaned_df[col].isna()
                    | (
                        cleaned_df[col].between(lower, upper)
                    )
                ]

                outliers_removed += before_outliers - len(cleaned_df)

        # SAVE CLEANED DATA
        st.session_state["cleaned_data"] = cleaned_df
        st.session_state["cleaning_report"] = {
            "original_rows": original_rows,
            "cleaned_rows": len(cleaned_df),
            "duplicates_removed": duplicates_removed,
            "outliers_removed": outliers_removed,
            "missing_remaining": int(cleaned_df.isna().sum().sum())
        }

        st.success("Data cleaning completed successfully!")
        if cleaned_df.isna().sum().sum() > 0:
            st.warning(
                f"Cleaning finished, but {int(cleaned_df.isna().sum().sum())} "
                "missing cell(s) remain. Check columns that contain only missing "
                "values or values that cannot be filled."
            )
        else:
            st.success("All missing cells have been handled.")

    # CLEANING RESULTS
    if "cleaned_data" in st.session_state:

        cleaned = st.session_state["cleaned_data"]
        report = st.session_state["cleaning_report"]

        st.divider()
        st.markdown("### Cleaning results")

        r1, r2, r3, r4 = st.columns(4)

        r1.metric(
            "Original rows",
            f"{report['original_rows']:,}"
        )

        r2.metric(
            "Cleaned rows",
            f"{report['cleaned_rows']:,}",
            delta=report["cleaned_rows"] - report["original_rows"],
            delta_color="normal"
        )

        r3.metric(
            "Duplicates removed",
            f"{report['duplicates_removed']:,}"
        )

        r4.metric(
            "Outliers removed",
            f"{report['outliers_removed']:,}"
        )

        st.metric(
            "Missing cells remaining",
            f"{report['missing_remaining']:,}"
        )

        st.markdown("**Cleaned dataset preview**")

        st.dataframe(
            cleaned.head(20),
            width="stretch",
            hide_index=True
        )

        st.download_button(
            "Download cleaned dataset (CSV)",
            data=cleaned.to_csv(index=False).encode("utf-8"),
            file_name="InsightIQ_Cleaned_Data.csv",
            mime="text/csv",
            width="stretch"
        )



# -------------------- AI ANALYST --------------------

with tab_ai:
    st.markdown("#### Meet your AI data analyst")
    st.caption(
        "Ask questions about the uploaded dataset or generate concise business insights "
        "using Gemini. Dataset summaries and a small sample are sent to the AI provider."
    )

    ai_ready, ai_message = get_ai_status()
    if not ai_ready:
        st.warning(ai_message)
        st.info(
            "Add your Gemini API key as GEMINI_API_KEY in a local .env file "
            "or Streamlit Cloud Secrets, then restart the app."
        )
    else:
        current_signature = st.session_state.get("active_dataset_signature", "default")
        chat_key = f"insightiq_chat_{current_signature}"
        if chat_key not in st.session_state:
            st.session_state[chat_key] = []

        left, right = st.columns([1, 1])
        with left:
            st.markdown("**Business insights**")
            st.write("Generate an executive-style summary of patterns, trends, and data-quality concerns.")
            if st.button("Generate AI insights", type="primary", use_container_width=True):
                with st.spinner("Gemini is analyzing your dataset..."):
                    try:
                        result = generate_business_insights(df)
                        st.session_state["insightiq_latest_insights"] = result
                    except Exception as exc:
                        st.error(f"Could not generate insights: {exc}")
            if st.session_state.get("insightiq_latest_insights"):
                st.markdown(st.session_state["insightiq_latest_insights"])

        with right:
            st.markdown("**Ask your dataset**")
            st.write("Ask questions such as “Which region has the highest sales?” or “What stands out?”")
            for message_index, item in enumerate(st.session_state[chat_key]):
                with st.chat_message(item["role"]):
                    st.markdown(item["content"])
                    if item.get("chart_data"):
                        render_ai_chart(
                            item["chart_data"],
                            widget_key=f"{current_signature}_{message_index}",
                        )

            question = st.chat_input("Ask a question about this dataset...", key=f"insightiq_question_{current_signature}")
            if question:
                st.session_state[chat_key].append({"role": "user", "content": question})
                with st.chat_message("user"):
                    st.markdown(question)
                with st.chat_message("assistant"):
                    with st.spinner("Analyzing your question..."):
                        try:
                            history = st.session_state[chat_key][:-1][-8:]
                            answer = answer_data_question(df, question, history=history)
                            chart_data = get_chart_data(df, question)
                            st.markdown(answer)
                            if chart_data:
                                render_ai_chart(
                                    chart_data,
                                    widget_key=f"{current_signature}_{len(st.session_state[chat_key])}",
                                )
                            st.session_state[chat_key].append({
                                "role": "assistant",
                                "content": answer,
                                "chart_data": chart_data,
                            })
                        except Exception as exc:
                            error_text = f"I couldn't answer that right now: {exc}"
                            st.error(error_text)
                            st.session_state[chat_key].append({"role": "assistant", "content": error_text})

            if st.button("Clear chat", key=f"clear_chat_{current_signature}"):
                st.session_state[chat_key] = []
                st.rerun()


# -------------------- FOOTER --------------------

st.divider()

st.markdown(
    "<div style='text-align:center;color:#788782;font-size:12px;'>"
    "InsightIQ · Intelligent Data Analysis Workspace"
    "</div>",
    unsafe_allow_html=True
)
