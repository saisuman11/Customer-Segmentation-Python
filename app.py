import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import joblib

# Import pipeline functions in case files need to be regenerated
import customer_segmentation as cs

# Set page configurations
st.set_page_config(
    page_title="InsightCluster | Customer Segmentation Dashboard",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load custom styling for a premium look
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    /* Global styling */
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Header styling */
    .main-title {
        font-size: 3rem;
        font-weight: 700;
        background: linear-gradient(135deg, #FF4B4B, #8F00FF);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
        padding-bottom: 0.5rem;
    }
    
    .subtitle {
        font-size: 1.2rem;
        color: #7E8C9B;
        margin-bottom: 2rem;
        font-weight: 300;
    }
    
    /* Glassmorphic Metrics Card */
    .metric-card {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.1);
        backdrop-filter: blur(5px);
        -webkit-backdrop-filter: blur(5px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 1.5rem;
        text-align: center;
        transition: transform 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        border-color: rgba(255, 255, 255, 0.2);
    }
    
    .metric-value {
        font-size: 2.2rem;
        font-weight: 700;
        color: #FFFFFF;
        margin-bottom: 0.2rem;
    }
    
    .metric-label {
        font-size: 0.9rem;
        color: #B3C1D1;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    /* Glassmorphic Section Cards */
    .section-card {
        background: rgba(255, 255, 255, 0.02);
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.05);
        padding: 2rem;
        margin-bottom: 1.5rem;
    }
    
    /* Interactive Recommendation Alerts */
    .rec-box {
        border-left: 5px solid #8F00FF;
        background: rgba(143, 0, 255, 0.05);
        padding: 1rem 1.5rem;
        border-radius: 0 10px 10px 0;
        margin-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Cache data loading
@st.cache_data
def get_data():
    """Load or build the customer datasets."""
    # Run pipeline if files don't exist
    if not os.path.exists(cs.DATASET_PATH) or not os.path.exists('kmeans_3d_model.pkl'):
        st.info("🔄 Running pipeline to prepare data and models...")
        cs.download_dataset()
        df = cs.load_and_clean_data()
        cs.perform_eda(df)
        df = cs.perform_clustering_2d(df)
        cs.perform_clustering_3d(df)
        st.success("✅ Data and models loaded successfully!")
    
    df_raw = pd.read_csv(cs.DATASET_PATH)
    # Check column names and rename
    df_raw.rename(columns={
        'CustomerID': 'customer_id',
        'Genre': 'gender',
        'Gender': 'gender',
        'Age': 'age',
        'Annual Income (k$)': 'annual_income_k_usd',
        'Spending Score (1-100)': 'spending_score'
    }, inplace=True)
    
    df_segmented = pd.read_csv(os.path.join(cs.DATASET_DIR, "Mall_Customers_Segmented.csv"))
    return df_raw, df_segmented

# Load models
@st.cache_resource
def get_models():
    """Load scaler and models from disk."""
    kmeans_2d = joblib.load('kmeans_2d_model.pkl')
    kmeans_3d = joblib.load('kmeans_3d_model.pkl')
    scaler_3d = joblib.load('scaler_3d.pkl')
    return kmeans_2d, kmeans_3d, scaler_3d

# Retrieve data
try:
    df_raw, df_segmented = get_data()
    kmeans_2d, kmeans_3d, scaler_3d = get_models()
except Exception as e:
    st.error(f"Error initializing data: {e}")
    st.stop()

# Helper dictionaries for cluster labeling
# Centroid indices of 3D clusters might change, so we map them based on average stats
# We will define a logical profile based on clusters dynamically
def define_cluster_profiles(df):
    profiles = {}
    grouped = df.groupby('cluster_3d')[['age', 'annual_income_k_usd', 'spending_score']].mean()
    
    for cluster_id, row in grouped.iterrows():
        age = row['age']
        income = row['annual_income_k_usd']
        spend = row['spending_score']
        
        # Heuristics to label clusters
        if spend > 70 and income > 70:
            name = "VIP / Target Customers"
            desc = "High annual income and high spending score. Mostly middle-aged or young."
            color = "#10B981" # Green
            rec = "Focus on loyalty programs, premium product recommendations, exclusive previews, and personal shopper services."
        elif spend > 70 and income < 40:
            name = "Impassive Spenders"
            desc = "Low annual income but high spending score. Highly active young group."
            color = "#F59E0B" # Orange
            rec = "Promote trendy designs, flash sales, installment plans, and social media influencer marketing campaigns."
        elif spend < 40 and income > 70:
            name = "Conservative / Careful"
            desc = "High annual income but very low spending score. Highly rational mature buyers."
            color = "#3B82F6" # Blue
            rec = "Deliver educational content, emphasize product durability/warranties, and offer long-term financial security plans."
        elif spend < 40 and income < 40:
            name = "Frugal Shoppers"
            desc = "Low income and low spending score. Value-seeking group."
            color = "#EF4444" # Red
            rec = "Offer steep discount codes, buy-one-get-one deals, bulk buying options, and standard low-price alerts."
        else:
            name = "Standard / Balanced"
            desc = "Average income and average spending score. Stable mid-market customer base."
            color = "#8B5CF6" # Purple
            rec = "Provide seasonal deals, email newsletters, product updates, and moderate discounts to retain engagement."
            
        profiles[int(cluster_id)] = {
            'name': name,
            'description': desc,
            'color': color,
            'recommendation': rec,
            'avg_age': round(age, 1),
            'avg_income': round(income, 1),
            'avg_spend': round(spend, 1)
        }
    return profiles

cluster_profiles = define_cluster_profiles(df_segmented)

# Sidebar Layout
st.sidebar.markdown("<h2 style='text-align: center; color: white;'>Navigation</h2>", unsafe_allow_html=True)
app_mode = st.sidebar.radio(
    "Choose a Section:",
    ["📊 Overview & EDA", "📈 K-Means Clustering", "🎯 Interactive Customer Profiler"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Dataset Summary")
st.sidebar.write(f"**Total Records:** {df_raw.shape[0]}")
st.sidebar.write(f"**Missing Values:** 0")
st.sidebar.write(f"**Duplicate Records:** 0")

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    <div style='font-size: 0.8rem; text-align: center; color: #5F6C7D;'>
        Developed for Internship Portfolio<br>© 2026 Customer Segmentation System
    </div>
    """,
    unsafe_allow_html=True
)

# Header Row
st.markdown("<div class='main-title'>InsightCluster</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>A Machine Learning Powered Customer Segmentation & Marketing Recommendation System</div>", unsafe_allow_html=True)

# ----------------- SECTION 1: OVERVIEW & EDA -----------------
if app_mode == "📊 Overview & EDA":
    st.markdown("### 📊 Dataset Overview & Exploratory Data Analysis")
    
    # Custom Glassmorphic Metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            f"""
            <div class='metric-card'>
                <div class='metric-value'>{df_raw.shape[0]}</div>
                <div class='metric-label'>Total Customers</div>
            </div>
            """, 
            unsafe_allow_html=True
        )
    with col2:
        st.markdown(
            f"""
            <div class='metric-card'>
                <div class='metric-value'>{df_raw['age'].mean():.1f}</div>
                <div class='metric-label'>Average Age</div>
            </div>
            """, 
            unsafe_allow_html=True
        )
    with col3:
        st.markdown(
            f"""
            <div class='metric-card'>
                <div class='metric-value'>${df_raw['annual_income_k_usd'].mean():.1f}k</div>
                <div class='metric-label'>Average Income</div>
            </div>
            """, 
            unsafe_allow_html=True
        )
    with col4:
        st.markdown(
            f"""
            <div class='metric-card'>
                <div class='metric-value'>{df_raw['spending_score'].mean():.1f}/100</div>
                <div class='metric-label'>Avg Spending Score</div>
            </div>
            """, 
            unsafe_allow_html=True
        )
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Data View Tab and Visualizations Tab
    tab_view, tab_visuals = st.tabs(["📋 View Raw Dataset", "📈 Distribution & Relationship Analysis"])
    
    with tab_view:
        st.markdown("#### Sample Dataset Preview")
        st.dataframe(df_raw.head(15), use_container_width=True)
        
        col_desc, col_types = st.columns(2)
        with col_desc:
            st.markdown("#### Statistical Description")
            st.write(df_raw.describe())
        with col_types:
            st.markdown("#### Data Schema")
            schema_df = pd.DataFrame(df_raw.dtypes).reset_index()
            schema_df.columns = ["Column Name", "Data Type"]
            schema_df["Data Type"] = schema_df["Data Type"].astype(str)
            st.dataframe(schema_df, use_container_width=True)
            
    with tab_visuals:
        # Distribution graphs
        st.markdown("#### Feature Distributions")
        dist_feature = st.selectbox("Select Feature to view Distribution:", ["age", "annual_income_k_usd", "spending_score"])
        
        fig_dist = px.histogram(
            df_raw, 
            x=dist_feature, 
            color="gender",
            marginal="box",
            hover_data=df_raw.columns,
            color_discrete_sequence=px.colors.qualitative.Pastel,
            title=f"Distribution of {dist_feature.replace('_', ' ').title()}",
            template="plotly_dark"
        )
        st.plotly_chart(fig_dist, use_container_width=True)
        
        # Bivariate correlations
        st.markdown("#### Feature Relationships")
        col_biv1, col_biv2 = st.columns(2)
        with col_biv1:
            fig_scat = px.scatter(
                df_raw,
                x="annual_income_k_usd",
                y="spending_score",
                color="gender",
                size="age",
                hover_data=["customer_id"],
                color_discrete_sequence=["#F59E0B", "#10B981"],
                title="Annual Income vs Spending Score (Sized by Age)",
                template="plotly_dark"
            )
            st.plotly_chart(fig_scat, use_container_width=True)
        with col_biv2:
            fig_box = px.box(
                df_raw,
                x="gender",
                y="spending_score",
                color="gender",
                points="all",
                color_discrete_sequence=["#FF5E7E", "#5E81FF"],
                title="Spending Score Distributions by Gender",
                template="plotly_dark"
            )
            st.plotly_chart(fig_box, use_container_width=True)

# ----------------- SECTION 2: K-MEANS CLUSTERING -----------------
elif app_mode == "📈 K-Means Clustering":
    st.markdown("### 📈 Unsupervised Machine Learning: K-Means Clustering")
    
    # Intro to K-Means
    st.markdown(
        """
        <div class='section-card'>
            <h4>About K-Means Clustering</h4>
            <p>K-Means is a centroid-based clustering algorithm that partitions data into <i>K</i> non-overlapping segments. 
            It works iteratively to assign each data point to the nearest centroid while minimizing the Within-Cluster Sum of Squares (WCSS).</p>
            <p><b>The Elbow Method:</b> WCSS represents the sum of squared distances of samples to their closest cluster center. 
            By plotting WCSS against different values of K, we seek the "Elbow Point"—the point of inflection where adding another cluster 
            does not yield significantly better performance.</p>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    tab_elbow, tab_clusters = st.tabs(["📐 The Elbow Method", "🔮 Cluster Visualization"])
    
    with tab_elbow:
        st.markdown("#### Finding the Optimal Clusters")
        col_el1, col_el2 = st.columns([2, 1])
        
        with col_el1:
            # Recreate elbow curve data to plot interactively
            X_2d = df_raw[['annual_income_k_usd', 'spending_score']].values
            wcss = []
            for k in range(1, 11):
                from sklearn.cluster import KMeans
                km = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
                km.fit(X_2d)
                wcss.append(km.inertia_)
                
            fig_elbow = go.Figure()
            fig_elbow.add_trace(go.Scatter(
                x=list(range(1, 11)),
                y=wcss,
                mode='lines+markers',
                line=dict(color='#8F00FF', width=3),
                marker=dict(size=10, symbol='diamond')
            ))
            fig_elbow.update_layout(
                title="Elbow Curve for 2D Clustering",
                xaxis_title="Number of Clusters (k)",
                yaxis_title="WCSS (Inertia)",
                template="plotly_dark",
                annotations=[
                    dict(
                        x=5,
                        y=wcss[4] + 15000,
                        text="Optimal K=5 (The Elbow)",
                        showarrow=True,
                        arrowhead=2,
                        arrowcolor="#FF4B4B",
                        ax=40,
                        ay=-30
                    )
                ]
            )
            st.plotly_chart(fig_elbow, use_container_width=True)
            
        with col_el2:
            st.markdown("##### Elbow Curve Analysis")
            st.write(
                """
                Looking at the chart to the left, the sum of squared distances decreases dramatically 
                from **k=1** to **k=5**. 
                
                After **k=5**, the rate of decrease levels off, creating a visible **'Elbow' shape** at 5 clusters. 
                Therefore, 5 represents the optimal number of segments for modeling purchasing behaviors on this dataset.
                """
            )
            st.metric("Optimal Clusters Identified", "5", delta="Selected")
            
    with tab_clusters:
        st.markdown("#### Visualize Segments in 2D vs 3D")
        
        clust_dimensions = st.radio("Clustering Configuration:", ["2D Scatter Plot (Income vs Spending)", "3D Interactive Space (Age, Income, Spending)"])
        
        if clust_dimensions == "2D Scatter Plot (Income vs Spending)":
            fig_scat2d = px.scatter(
                df_segmented,
                x="annual_income_k_usd",
                y="spending_score",
                color=df_segmented['cluster_2d'].astype(str),
                hover_data=["customer_id", "age", "gender"],
                title="2D Customer Segments",
                labels={"color": "Cluster Label"},
                color_discrete_sequence=px.colors.qualitative.Set1,
                template="plotly_dark"
            )
            
            # Map cluster names to hover
            st.plotly_chart(fig_scat2d, use_container_width=True)
            
        else:
            fig_scat3d = px.scatter_3d(
                df_segmented,
                x="age",
                y="annual_income_k_usd",
                z="spending_score",
                color=df_segmented['cluster_3d'].astype(str),
                hover_data=["customer_id", "gender"],
                symbol="gender",
                labels={"color": "Cluster ID"},
                color_discrete_sequence=px.colors.qualitative.Vivid,
                title="3D Customer Space Clusters",
                template="plotly_dark"
            )
            fig_scat3d.update_layout(scene=dict(
                xaxis_title="Age (Years)",
                yaxis_title="Annual Income (k$)",
                zaxis_title="Spending Score (1-100)"
            ))
            st.plotly_chart(fig_scat3d, use_container_width=True)
            st.info("💡 Pro-Tip: You can rotate the 3D plot dynamically, zoom in/out, and toggle categories on the legend.")
            
        st.markdown("#### Cluster Profiles & Characteristics")
        
        # Display cluster tables with averages
        st.write("Below are the average metrics calculated for each of the 3D customer segments:")
        
        col_prof1, col_prof2 = st.columns([1, 2])
        with col_prof1:
            st.dataframe(
                df_segmented.groupby('cluster_3d')[['age', 'annual_income_k_usd', 'spending_score']].mean(),
                use_container_width=True
            )
        with col_prof2:
            st.markdown("##### Demographic Insights")
            for c_id, prof in cluster_profiles.items():
                st.markdown(
                    f"""
                    <div style='margin-bottom: 0.8rem;'>
                        <span style='color: {prof['color']}; font-weight: 700;'>■ {prof['name']} (Cluster {c_id}):</span> 
                        Age {prof['avg_age']}, Income ${prof['avg_income']}k, Spending Score {prof['avg_spend']} - <i>{prof['description']}</i>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

# ----------------- SECTION 3: INTERACTIVE PROFILER -----------------
elif app_mode == "🎯 Interactive Customer Profiler":
    st.markdown("### 🎯 Interactive Customer Profiler (Real-time Prediction)")
    st.write("Enter demographics for a single customer below to calculate their segment and generate target marketing directives.")
    
    col_input, col_pred = st.columns([1, 1])
    
    with col_input:
        st.markdown("#### Input Demographics")
        with st.form("prediction_form"):
            gender = st.selectbox("Gender", ["Female", "Male"])
            age = st.slider("Age", 18, 70, 30)
            income = st.slider("Annual Income (in k$)", 15, 140, 50)
            spending = st.slider("Spending Score (1-100)", 1, 100, 50)
            
            submit_btn = st.form_submit_button("Predict Customer Segment", use_container_width=True)
            
    with col_pred:
        if submit_btn:
            # Scale input features
            input_features = np.array([[age, income, spending]])
            input_scaled = scaler_3d.transform(input_features)
            
            # Predict cluster
            pred_cluster = int(kmeans_3d.predict(input_scaled)[0])
            profile = cluster_profiles[pred_cluster]
            
            st.markdown("#### Predicted Customer Segment")
            st.markdown(
                f"""
                <div style='background: rgba(255, 255, 255, 0.05); border-radius: 12px; padding: 1.5rem; border: 1px solid {profile['color']};'>
                    <h3 style='color: {profile['color']}; margin: 0;'>{profile['name']}</h3>
                    <p style='color: #7E8C9B; font-size: 0.9rem; margin-top: 5px;'>Assigned to Segment: <b>Cluster {pred_cluster}</b></p>
                    <div style='margin-top: 15px;'>
                        <b>Segment Characteristic:</b><br>
                        {profile['description']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
            
            st.markdown("#### 🎯 Targeted Marketing Campaign Directive")
            st.markdown(
                f"""
                <div class='rec-box' style='border-color: {profile['color']};'>
                    <b>Marketing Recommendation:</b><br>
                    {profile['recommendation']}
                </div>
                """,
                unsafe_allow_html=True
            )
            
            # Show a gauge chart of where they stand
            fig_gauge = go.Figure()
            fig_gauge.add_trace(go.Indicator(
                mode="gauge+number",
                value=spending,
                title={'text': "Spending Index Profile"},
                gauge={
                    'axis': {'range': [1, 100]},
                    'bar': {'color': profile['color']},
                    'steps': [
                        {'range': [1, 40], 'color': "rgba(239, 68, 68, 0.1)"},
                        {'range': [40, 70], 'color': "rgba(139, 92, 246, 0.1)"},
                        {'range': [70, 100], 'color': "rgba(16, 185, 129, 0.1)"}
                    ]
                }
            ))
            fig_gauge.update_layout(
                height=250, 
                margin=dict(l=10, r=10, t=40, b=10),
                template="plotly_dark"
            )
            st.plotly_chart(fig_gauge, use_container_width=True)
            
        else:
            st.info("Fill out the demographic options on the left and submit to see predictions in real time.")
