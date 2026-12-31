
import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="📊",
    layout="wide"
)

# --------------------------------------------------
# PROFESSIONAL THEME
# --------------------------------------------------

st.markdown("""
<style>
    .stApp {
        background-color: #F1F5F9;
        color: #142D4E;
    }

    [data-testid="stSidebar"] {
        background-color: #142D4E;
    }

    [data-testid="stSidebar"] * {
        color: #FFFFFF !important;
    }

    h1, h2, h3 {
        color: #142D4E !important;
        font-weight: 700 !important;
    }

    p, label {
        color: #334155;
    }

    [data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #DCE5EF;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(20,45,78,0.06);
    }

    [data-testid="stMetricLabel"] {
        color: #64748B !important;
        font-weight: 600;
    }

    [data-testid="stMetricValue"] {
        color: #142D4E !important;
        font-weight: 700;
    }

    div.stButton > button {
        background-color: #2563EB;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 8px 18px;
    }

    div.stButton > button:hover {
        background-color: #1D4ED8;
        color: white;
    }

    div[data-testid="stDownloadButton"] button {
        background-color: #0F766E;
        color: white;
        border-radius: 8px;
        border: none;
    }

    div[data-testid="stFileUploader"] {
        background-color: #FFFFFF;
        border: 1px dashed #94A3B8;
        border-radius: 10px;
        padding: 12px;
    }

    .insight-card {
        background-color: #FFFFFF;
        border-left: 5px solid #14B8A6;
        padding: 18px;
        border-radius: 10px;
        margin-bottom: 10px;
        box-shadow: 0 2px 8px rgba(20,45,78,0.05);
    }

    .insight-title {
        color: #64748B;
        font-size: 14px;
        font-weight: 600;
    }

    .insight-value {
        color: #142D4E;
        font-size: 21px;
        font-weight: 700;
        margin-top: 6px;
    }

    .main-header {
        background-color: #142D4E;
        padding: 24px;
        border-radius: 14px;
        margin-bottom: 22px;
    }

    .main-header h1 {
        color: #FFFFFF !important;
        margin-bottom: 5px;
    }

    .main-header p {
        color: #CBD5E1 !important;
        margin-bottom: 0;
    }

    .section-note {
        color: #64748B;
        font-size: 14px;
    }

    hr {
        border-color: #DCE5EF;
    }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="main-header">
    <h1>Customer Segmentation Dashboard</h1>
    <p>Analyze customer behaviour, purchasing patterns and customer groups.</p>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_data():
    return pd.read_csv("customers.csv")


# --------------------------------------------------
# DATA UPLOAD
# --------------------------------------------------

st.sidebar.title("Dashboard Controls")
st.sidebar.markdown("---")

st.sidebar.subheader("Upload Customer Data")

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV or Excel file",
    type=["csv", "xlsx"]
)

if uploaded_file is not None:
    try:
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
    except Exception as e:
        st.error(f"Unable to read the uploaded file: {e}")
        st.stop()
else:
    try:
        df = load_data()
    except FileNotFoundError:
        st.error("customers.csv not found. Please keep it in the project folder.")
        st.stop()

# --------------------------------------------------
# REQUIRED COLUMNS
# --------------------------------------------------

required_columns = [
    "CustomerID",
    "Age",
    "Gender",
    "AnnualIncome",
    "PurchaseFrequency",
    "AverageOrderValue",
    "TotalSpend",
    "RecencyDays",
    "PreferredCategory",
    "DiscountUsageRate"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    st.error("Missing required columns: " + ", ".join(missing_columns))
    st.stop()

df = df[required_columns].copy()

numeric_columns = [
    "Age",
    "AnnualIncome",
    "PurchaseFrequency",
    "AverageOrderValue",
    "TotalSpend",
    "RecencyDays",
    "DiscountUsageRate"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=numeric_columns + [
    "CustomerID", "Gender", "PreferredCategory"
])

if len(df) < 3:
    st.warning("At least 3 valid customer records are needed for clustering.")
    st.stop()

# --------------------------------------------------
# SIDEBAR FILTERS
# --------------------------------------------------

st.sidebar.subheader("Customer Filters")

gender_options = ["All"] + sorted(
    df["Gender"].astype(str).unique().tolist()
)

selected_gender = st.sidebar.selectbox(
    "Select Gender",
    gender_options
)

category_options = ["All"] + sorted(
    df["PreferredCategory"].astype(str).unique().tolist()
)

selected_category = st.sidebar.selectbox(
    "Select Preferred Category",
    category_options
)

filtered_df = df.copy()

if selected_gender != "All":
    filtered_df = filtered_df[
        filtered_df["Gender"] == selected_gender
    ]

if selected_category != "All":
    filtered_df = filtered_df[
        filtered_df["PreferredCategory"] == selected_category
    ]

if len(filtered_df) < 3:
    st.warning(
        "Select filters that include at least 3 customers for clustering."
    )
    st.stop()

st.sidebar.markdown("---")

cluster_count = st.sidebar.slider(
    "Number of Customer Segments",
    min_value=2,
    max_value=min(6, len(filtered_df)),
    value=min(3, len(filtered_df))
)

# --------------------------------------------------
# K-MEANS CLUSTERING
# --------------------------------------------------

features = [
    "Age",
    "AnnualIncome",
    "PurchaseFrequency",
    "AverageOrderValue",
    "TotalSpend",
    "RecencyDays",
    "DiscountUsageRate"
]

scaler = StandardScaler()
scaled_features = scaler.fit_transform(filtered_df[features])

kmeans = KMeans(
    n_clusters=cluster_count,
    random_state=42,
    n_init=10
)

filtered_df = filtered_df.copy()
filtered_df["Cluster"] = kmeans.fit_predict(scaled_features)

# --------------------------------------------------
# CUSTOMER SEGMENT NAMES
# --------------------------------------------------

segment_stats = filtered_df.groupby("Cluster").agg(
    Avg_Spend=("TotalSpend", "mean"),
    Avg_Frequency=("PurchaseFrequency", "mean"),
    Avg_Recency=("RecencyDays", "mean"),
    Avg_Discount=("DiscountUsageRate", "mean")
)

spend_median = segment_stats["Avg_Spend"].median()
frequency_median = segment_stats["Avg_Frequency"].median()
recency_median = segment_stats["Avg_Recency"].median()
discount_median = segment_stats["Avg_Discount"].median()


def get_segment_name(row):
    if (
        row["Avg_Spend"] >= spend_median
        and row["Avg_Frequency"] >= frequency_median
    ):
        return "High-Value Buyers"

    elif row["Avg_Recency"] >= recency_median:
        return "At-Risk Customers"

    elif row["Avg_Frequency"] >= frequency_median:
        return "Frequent Buyers"

    elif row["Avg_Discount"] >= discount_median:
        return "Discount-Driven Buyers"

    else:
        return "Occasional Buyers"


segment_names = {
    cluster: get_segment_name(row)
    for cluster, row in segment_stats.iterrows()
}

used_names = set()

for cluster in sorted(segment_names):
    name = segment_names[cluster]

    if name in used_names:
        segment_names[cluster] = f"{name} (Group {cluster + 1})"

    used_names.add(segment_names[cluster])

filtered_df["Segment"] = filtered_df["Cluster"].map(segment_names)

# --------------------------------------------------
# KPI SECTION
# --------------------------------------------------

st.subheader("Key Performance Indicators")

total_customers = len(filtered_df)
average_spend = filtered_df["TotalSpend"].mean()
average_order = filtered_df["AverageOrderValue"].mean()
total_segments = filtered_df["Cluster"].nunique()

kpi1, kpi2, kpi3, kpi4 = st.columns(4)

kpi1.metric("Total Customers", f"{total_customers:,}")
kpi2.metric("Average Customer Spend", f"₹{average_spend:,.0f}")
kpi3.metric("Average Order Value", f"₹{average_order:,.0f}")
kpi4.metric("Customer Segments", total_segments)

st.markdown("---")

# --------------------------------------------------
# CHART TEXT COLOUR SETTINGS
# --------------------------------------------------

color_sequence = [
    "#2563EB",
    "#14B8A6",
    "#F59E0B",
    "#8B5CF6",
    "#EC4899",
    "#64748B"
]


def style_chart(fig):
    fig.update_layout(
        font=dict(
            family="Arial",
            size=13,
            color="#142D4E"
        ),
        title_font=dict(
            family="Arial",
            size=18,
            color="#142D4E"
        ),
        legend=dict(
            font=dict(
                color="#142D4E",
                size=12
            ),
            title_font=dict(color="#142D4E")
        ),
        xaxis=dict(
            title_font=dict(color="#142D4E", size=13),
            tickfont=dict(color="#142D4E", size=11),
            showgrid=True,
            gridcolor="#E2E8F0"
        ),
        yaxis=dict(
            title_font=dict(color="#142D4E", size=13),
            tickfont=dict(color="#142D4E", size=11),
            showgrid=True,
            gridcolor="#E2E8F0"
        ),
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            font=dict(
                color="#142D4E",
                size=12
            )
        ),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF"
    )

    fig.update_traces(
        selector=dict(type="bar"),
        textfont=dict(color="#142D4E")
    )

    return fig


# --------------------------------------------------
# CUSTOMER SEGMENTATION CHARTS
# --------------------------------------------------

st.subheader("Customer Segmentation Analysis")

chart1, chart2 = st.columns(2)

with chart1:
    fig1 = px.scatter(
        filtered_df,
        x="AnnualIncome",
        y="TotalSpend",
        color="Segment",
        hover_data=["CustomerID", "Age", "Gender"],
        color_discrete_sequence=color_sequence,
        title="Customer Income vs Total Spending"
    )

    fig1 = style_chart(fig1)
    st.plotly_chart(fig1, use_container_width=True)

with chart2:
    segment_counts = (
        filtered_df["Segment"]
        .value_counts()
        .reset_index()
    )

    segment_counts.columns = ["Segment", "Customers"]

    fig2 = px.bar(
        segment_counts,
        x="Segment",
        y="Customers",
        color="Segment",
        color_discrete_sequence=color_sequence,
        title="Number of Customers in Each Segment"
    )

    fig2.update_layout(showlegend=False)
    fig2 = style_chart(fig2)

    st.plotly_chart(fig2, use_container_width=True)

chart3, chart4 = st.columns(2)

with chart3:
    fig3 = px.box(
        filtered_df,
        x="Segment",
        y="TotalSpend",
        color="Segment",
        color_discrete_sequence=color_sequence,
        title="Spending Distribution by Segment"
    )

    fig3.update_layout(showlegend=False)
    fig3 = style_chart(fig3)

    st.plotly_chart(fig3, use_container_width=True)

with chart4:
    category_data = (
        filtered_df.groupby(
            ["Segment", "PreferredCategory"]
        ).size().reset_index(name="Customers")
    )

    fig4 = px.bar(
        category_data,
        x="PreferredCategory",
        y="Customers",
        color="Segment",
        barmode="group",
        color_discrete_sequence=color_sequence,
        title="Category Preferences by Customer Segment"
    )

    fig4 = style_chart(fig4)
    st.plotly_chart(fig4, use_container_width=True)

st.markdown("---")

# --------------------------------------------------
# CUSTOMER SEGMENT PROFILES
# --------------------------------------------------

st.subheader("Customer Segment Profiles")

profile = filtered_df.groupby("Segment").agg(
    Customer_Count=("CustomerID", "count"),
    Average_Age=("Age", "mean"),
    Average_Annual_Income=("AnnualIncome", "mean"),
    Average_Purchase_Frequency=("PurchaseFrequency", "mean"),
    Average_Order_Value=("AverageOrderValue", "mean"),
    Average_Total_Spend=("TotalSpend", "mean"),
    Average_Recency=("RecencyDays", "mean"),
    Average_Discount_Usage=("DiscountUsageRate", "mean")
).reset_index()

profile = profile.round(2)

st.dataframe(
    profile,
    use_container_width=True,
    hide_index=True
)

st.markdown("---")

# --------------------------------------------------
# BUSINESS INSIGHTS
# --------------------------------------------------

st.subheader("Business Insights")

top_spending_segment = profile.loc[
    profile["Average_Total_Spend"].idxmax(),
    "Segment"
]

most_frequent_segment = profile.loc[
    profile["Average_Purchase_Frequency"].idxmax(),
    "Segment"
]

longest_recency_segment = profile.loc[
    profile["Average_Recency"].idxmax(),
    "Segment"
]

insight1, insight2, insight3 = st.columns(3)

with insight1:
    st.markdown(f"""
    <div class="insight-card">
        <div class="insight-title">Highest Average Spending</div>
        <div class="insight-value">{top_spending_segment}</div>
    </div>
    """, unsafe_allow_html=True)

with insight2:
    st.markdown(f"""
    <div class="insight-card">
        <div class="insight-title">Highest Purchase Frequency</div>
        <div class="insight-value">{most_frequent_segment}</div>
    </div>
    """, unsafe_allow_html=True)

with insight3:
    st.markdown(f"""
    <div class="insight-card">
        <div class="insight-title">Longest Time Since Purchase</div>
        <div class="insight-value">{longest_recency_segment}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# --------------------------------------------------
# CUSTOMER DETAILS
# --------------------------------------------------

st.subheader("Customer Segmentation Details")

st.markdown(
    '<p class="section-note">Explore each customer and their assigned segment.</p>',
    unsafe_allow_html=True
)

st.dataframe(
    filtered_df[
        [
            "CustomerID",
            "Age",
            "Gender",
            "AnnualIncome",
            "PurchaseFrequency",
            "AverageOrderValue",
            "TotalSpend",
            "RecencyDays",
            "PreferredCategory",
            "DiscountUsageRate",
            "Segment"
        ]
    ],
    use_container_width=True,
    hide_index=True
)

# --------------------------------------------------
# DOWNLOAD DATA
# --------------------------------------------------

st.markdown("---")

st.subheader("Download Segmentation Results")

csv_data = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Customer Segmentation CSV",
    data=csv_data,
    file_name="customer_segmentation_results.csv",
    mime="text/csv"
)

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.markdown(
    "<p style='text-align:center;color:#64748B;'>"
    "Customer Segmentation Dashboard | Python • Streamlit • Scikit-learn"
    "</p>",
    unsafe_allow_html=True
)
