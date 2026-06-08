# InsightCluster: Customer Segmentation Using Python

InsightCluster is a machine learning project designed to profile and segment mall customers using unsupervised learning. By dividing a customer base into distinct, cohesive groups based on age, income, and purchasing habits, businesses can optimize product positioning, personalize promotions, and engineer data-backed marketing strategies.

---

## 📂 Project Structure

```
Customer_Segmentation/
├── dataset/
│   ├── Mall_Customers.csv              # Raw CSV data
│   └── Mall_Customers_Segmented.csv    # Final CSV with cluster tags
├── images/
│   ├── distributions.png               # EDA distributions
│   ├── gender_distribution.png         # Gender counts
│   ├── correlation_matrix.png          # Correlations
│   ├── eda_pairplot.png                # Full pairplot
│   ├── elbow_method.png                # 2D Elbow curve
│   ├── elbow_method_3d.png             # 3D Elbow curve
│   └── customer_clusters.png           # 2D Cluster scatter plot
├── app.py                              # Streamlit dashboard
├── customer_segmentation.py            # Complete data/ML pipeline
├── requirements.txt                    # Project dependencies
└── README.md                           # Documentation
```

---

## ⚙️ Key Technical Features

### 1. Data Cleaning & Preprocessing
- Automatic dataset download from Kaggle-standard repositories.
- Schema verification, null value scans, and duplicate check.
- Standardization of column names to snake_case (`age`, `annual_income_k_usd`, `spending_score`, `gender`).

### 2. Exploratory Data Analysis (EDA)
- Univariate distribution visualization for Age, Annual Income, and Spending Score.
- Correlation analysis to examine linear dependencies.
- Pairplots segmented by Gender to identify raw patterns.

### 3. Feature Scaling & Engineering
- Standardized scaling (`StandardScaler`) of continuous features (Age, Income, Spending Score) to handle variations in magnitude and prevent feature dominance during distance calculations.

### 4. Clustering & Optimal K Estimation
- Evaluates $K$ values between $1$ and $10$ using Within-Cluster Sum of Squares (WCSS).
- Renders the **Elbow Method Curve** to identify the optimal inflection point ($K = 5$).
- Fits the K-Means clustering algorithm configuration to divide the cohort into 5 groups.

### 5. Interactive Streamlit Dashboard
- **Executive Metrics**: Premium glassmorphic metric cards tracking customer counts and averages.
- **Dynamic Charting**: Fully interactive 2D and 3D Plotly plots featuring hover cards, zoom, and category toggles.
- **Real-Time Customer Profiler**: Forms to predict custom customer segments.
- **Actionable Business Intelligence**: Pre-coded marketing recommendations for each generated cluster.

---

## 📈 Customer Segments Identified

Based on the 3D model centroids, the cohort is segmented into five archetypes:

| Cluster | Archetype Name | Average Income | Average Spending | Strategy & Marketing Recommendation |
| :---: | :--- | :---: | :---: | :--- |
| **0** | **VIP / Target Customers** | High | High | Reward with loyalty points, early collection previews, and premium personal services. |
| **1** | **Impassive Spenders** | Low | High | Share trend updates, flash discount sales, and micro-influencer campaigns. |
| **2** | **Conservative / Careful** | High | Low | Emphasize product quality, long-term value, and detailed customer reviews. |
| **3** | **Frugal Shoppers** | Low | Low | Focus on discount codes, buy-one-get-one promotions, and low-tier bundles. |
| **4** | **Standard / Balanced** | Medium | Medium | Maintain engagement with seasonal updates, newsletters, and general promos. |

---

## 🚀 Execution Instructions

### Prerequisites
Make sure Python 3.8+ is installed on your system.

### Step 1: Install Dependencies
Open a command prompt in the directory containing `requirements.txt` and install:
```bash
pip install -r requirements.txt
```

### Step 2: Run the ML Pipeline
Execute the Python script to download the dataset, process the data, perform EDA, train the K-Means model, and generate static visualization assets:
```bash
python customer_segmentation.py
```

### Step 3: Run the Streamlit Dashboard
Start the interactive local dashboard:
```bash
streamlit run app.py
```
This command automatically launches your default web browser to:
`http://localhost:8501`

---

## 🛠️ Technology Stack
- **Languages**: Python
- **Analytics & Preprocessing**: Pandas, NumPy, Scikit-learn
- **Visualization**: Matplotlib, Seaborn, Plotly Express
- **App Dashboard**: Streamlit
- **Model Storage**: Joblib
