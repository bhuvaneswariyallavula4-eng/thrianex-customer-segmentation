
# Customer Segmentation Dashboard

## Project Overview

The Customer Segmentation Dashboard is a Python-based data analytics project that groups customers based on their purchasing behaviour and demographic information.

It uses the K-Means Clustering algorithm to identify different customer segments and provides interactive visualizations to understand customer preferences, spending patterns and purchasing frequency.

The dashboard is developed using Streamlit and Plotly for interactive data analysis.

## Project Objectives

- Segment customers based on purchasing behaviour.
- Analyze customer demographics and preferences.
- Identify high-value and frequent buyers.
- Understand customer spending patterns.
- Generate useful business insights for better decision-making.

## Key Features

- Upload customer data using CSV or Excel files.
- Interactive gender and category filters.
- K-Means customer clustering.
- Adjustable number of customer segments.
- Customer segment identification.
- Key Performance Indicators (KPIs).
- Interactive charts and visualizations.
- Customer segment profile analysis.
- Automated business insights.
- Customer-level segmentation details.
- Download segmentation results as a CSV file.

## Dashboard Screenshots

### 1. Main Dashboard

![Main Dashboard](screenshots/dashboard-main.png)

### 2. Customer Segmentation Analysis

![Customer Segmentation Analysis](screenshots/customer-segmentation-analysis.png)

### 3. Segment Profiles and Business Insights

![Segment Profiles and Business Insights](screenshots/segment-profiles-insights-details.png)

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Plotly

## Machine Learning Methodology

The project uses the K-Means Clustering algorithm.

### Steps:

1. Load and prepare customer data.
2. Select relevant numerical features.
3. Apply StandardScaler for feature scaling.
4. Perform K-Means clustering.
5. Assign customers to different clusters.
6. Analyze cluster characteristics.
7. Display customer segments and business insights.

## Dataset Information

The project uses a sample customer dataset containing 500 synthetic customer records.

The dataset includes:

- Customer ID
- Age
- Gender
- Annual Income
- Purchase Frequency
- Average Order Value
- Total Spend
- Recency Days
- Preferred Category
- Discount Usage Rate

The sample dataset is generated using Python with NumPy and Pandas.

**Note:** The dataset contains synthetic sample data and does not represent real customers.

## Project Structure

```text
thrianex_customer_segmentation/
│
├── app.py
├── app_backup.py
├── generate_data.py
├── customers.csv
├── requirements.txt
├── README.md
│
└── screenshots/
    ├── dashboard-main.png
    ├── customer-segmentation-analysis.png
    └── segment-profiles-insights-details.png
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Folder

```bash
cd thrianex_customer_segmentation
```

### 3. Install Required Libraries

```bash
python -m pip install -r requirements.txt
```

### 4. Run the Application

```bash
python -m streamlit run app.py
```

The dashboard will open in your web browser.

## Expected Outcome

The dashboard helps understand customer behaviour, identify customer groups, analyze purchasing patterns and generate meaningful business insights using machine learning and data visualization.

## Author

Developed as part of the Thrianex Customer Segmentation Project.
