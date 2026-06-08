import os
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import joblib

# Set visualization style
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 12

# Constants
DATASET_DIR = "dataset"
IMAGES_DIR = "images"
DATASET_PATH = os.path.join(DATASET_DIR, "Mall_Customers.csv")
DATASET_URL = "https://raw.githubusercontent.com/SteffiPeTaffy/machineLearningAZ/master/Machine%20Learning%20A-Z%20Template%20Folder/Part%204%20-%20Clustering/Section%2025%20-%20Hierarchical%20Clustering/Mall_Customers.csv"

def download_dataset():
    """Download the Mall Customers dataset if it doesn't exist locally."""
    if not os.path.exists(DATASET_DIR):
        os.makedirs(DATASET_DIR)
        print(f"Created directory: {DATASET_DIR}")
        
    if not os.path.exists(DATASET_PATH):
        print(f"Downloading dataset from {DATASET_URL}...")
        try:
            response = requests.get(DATASET_URL)
            response.raise_for_status()
            with open(DATASET_PATH, 'wb') as f:
                f.write(response.content)
            print("Dataset downloaded successfully.")
        except Exception as e:
            print(f"Error downloading dataset: {e}")
            raise e
    else:
        print("Dataset already exists locally.")

def load_and_clean_data():
    """Load the dataset and perform cleaning/preprocessing."""
    print("Loading data...")
    df = pd.read_csv(DATASET_PATH)
    
    print("\n--- Initial Data Info ---")
    print(df.info())
    print("\n--- Missing Values ---")
    print(df.isnull().sum())
    print("\n--- Duplicates ---")
    print(f"Number of duplicate rows: {df.duplicated().sum()}")
    
    # Clean and rename columns for convenience
    df.rename(columns={
        'CustomerID': 'customer_id',
        'Genre': 'gender',
        'Gender': 'gender', # Handles both 'Genre' or 'Gender' headers
        'Age': 'age',
        'Annual Income (k$)': 'annual_income_k_usd',
        'Spending Score (1-100)': 'spending_score'
    }, inplace=True)
    
    # Confirm standard columns
    if 'gender' not in df.columns and 'Genre' in df.columns:
        df.rename(columns={'Genre': 'gender'}, inplace=True)
        
    print("\nCleaned Columns:", df.columns.tolist())
    return df

def perform_eda(df):
    """Generate and save EDA plots."""
    if not os.path.exists(IMAGES_DIR):
        os.makedirs(IMAGES_DIR)
        print(f"Created directory: {IMAGES_DIR}")
        
    print("\nPerforming Exploratory Data Analysis (EDA)...")
    
    # 1. Distribution plots for numerical variables
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    sns.histplot(df['age'], kde=True, color='skyblue', ax=axes[0])
    axes[0].set_title('Age Distribution')
    axes[0].set_xlabel('Age')
    
    sns.histplot(df['annual_income_k_usd'], kde=True, color='salmon', ax=axes[1])
    axes[1].set_title('Annual Income Distribution')
    axes[1].set_xlabel('Annual Income (k$)')
    
    sns.histplot(df['spending_score'], kde=True, color='lightgreen', ax=axes[2])
    axes[2].set_title('Spending Score Distribution')
    axes[2].set_xlabel('Spending Score (1-100)')
    
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, "distributions.png"), dpi=300)
    plt.close()
    
    # 2. Gender distribution
    plt.figure(figsize=(6, 5))
    sns.countplot(x='gender', data=df, palette='pastel')
    plt.title('Gender Distribution')
    plt.xlabel('Gender')
    plt.ylabel('Count')
    plt.savefig(os.path.join(IMAGES_DIR, "gender_distribution.png"), dpi=300)
    plt.close()
    
    # 3. Correlation heatmap
    plt.figure(figsize=(6, 4))
    corr = df[['age', 'annual_income_k_usd', 'spending_score']].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
    plt.title('Correlation Matrix')
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, "correlation_matrix.png"), dpi=300)
    plt.close()
    
    # 4. Pairplot colored by gender
    plt.figure(figsize=(10, 8))
    pairplot = sns.pairplot(df[['gender', 'age', 'annual_income_k_usd', 'spending_score']], hue='gender', palette='husl')
    pairplot.fig.suptitle('Pair Plot of Customer Features by Gender', y=1.02)
    pairplot.savefig(os.path.join(IMAGES_DIR, "eda_pairplot.png"), dpi=300)
    plt.close()
    
    print("EDA visualization plots saved to 'images/' directory.")

def perform_clustering_2d(df):
    """Run K-Means clustering on 2 features (Annual Income and Spending Score) and save the outputs."""
    print("\nRunning 2D K-Means Clustering (Annual Income & Spending Score)...")
    
    # Extract features
    X_2d = df[['annual_income_k_usd', 'spending_score']].values
    
    # Find optimal clusters using Elbow Method
    wcss = []
    max_k = 11
    for k in range(1, max_k):
        kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
        kmeans.fit(X_2d)
        wcss.append(kmeans.inertia_)
        
    # Plot and save the Elbow Curve
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, max_k), wcss, marker='o', linestyle='--', color='purple')
    plt.title('Elbow Method (2D: Income & Spending)')
    plt.xlabel('Number of Clusters (k)')
    plt.ylabel('WCSS')
    plt.xticks(range(1, max_k))
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, "elbow_method.png"), dpi=300)
    plt.close()
    print("Elbow Curve saved as 'images/elbow_method.png'.")
    
    # Fit K-Means with optimal K=5 (standard for Mall Customers)
    optimal_k = 5
    kmeans_2d = KMeans(n_clusters=optimal_k, init='k-means++', random_state=42, n_init=10)
    cluster_labels = kmeans_2d.fit_predict(X_2d)
    
    # Add to dataframe for visualization
    df['cluster_2d'] = cluster_labels
    
    # Plot the clusters
    plt.figure(figsize=(10, 8))
    colors = ['red', 'blue', 'green', 'cyan', 'magenta']
    cluster_names = [
        "Frugal (Low Income, Low Spend)",
        "Balanced (Avg Income, Avg Spend)",
        "Spenders (Low Income, High Spend)",
        "Target / High Rollers (High Income, High Spend)",
        "Careful (High Income, Low Spend)"
    ]
    
    # We will map the clusters based on their centroids to align with names
    centroids = kmeans_2d.cluster_centers_
    # Sort centroids index to map them consistently:
    # 0: Low Income, Low Spend (Frugal)
    # 1: High Income, Low Spend (Careful)
    # 2: Mid Income, Mid Spend (Balanced)
    # 3: Low Income, High Spend (Spenders)
    # 4: High Income, High Spend (Target)
    
    sns.scatterplot(
        x='annual_income_k_usd', 
        y='spending_score', 
        hue='cluster_2d', 
        data=df, 
        palette='Set1', 
        s=100, 
        edgecolor='black', 
        alpha=0.8
    )
    
    plt.scatter(
        centroids[:, 0], 
        centroids[:, 1], 
        s=300, 
        c='black', 
        marker='*', 
        label='Centroids', 
        edgecolor='white', 
        linewidth=1.5
    )
    
    plt.title('Customer Segments (2D: Income vs Spending Score)')
    plt.xlabel('Annual Income (k$)')
    plt.ylabel('Spending Score (1-100)')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, "customer_clusters.png"), dpi=300)
    plt.close()
    print("Customer Segments plot saved as 'images/customer_clusters.png'.")
    
    # Save the 2D model
    joblib.dump(kmeans_2d, 'kmeans_2d_model.pkl')
    print("Saved 2D K-Means model to 'kmeans_2d_model.pkl'.")
    
    return df

def perform_clustering_3d(df):
    """Run K-Means clustering on 3 features (Age, Annual Income, Spending Score) and save the scaler & model."""
    print("\nRunning 3D K-Means Clustering (Age, Annual Income & Spending Score)...")
    
    # Select features
    features = ['age', 'annual_income_k_usd', 'spending_score']
    X_3d = df[features].values
    
    # Scale features (very important for distance-based clustering since Age is 18-70, Income is 15-137, Spend is 1-99)
    scaler = StandardScaler()
    X_3d_scaled = scaler.fit_transform(X_3d)
    
    # Save scaler for future predictions in Streamlit
    joblib.dump(scaler, 'scaler_3d.pkl')
    print("Saved 3D Scaler to 'scaler_3d.pkl'.")
    
    # Elbow method for 3D
    wcss = []
    max_k = 11
    for k in range(1, max_k):
        kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
        kmeans.fit(X_3d_scaled)
        wcss.append(kmeans.inertia_)
        
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, max_k), wcss, marker='s', linestyle='-', color='teal')
    plt.title('Elbow Method (3D: Age, Income, Spending)')
    plt.xlabel('Number of Clusters (k)')
    plt.ylabel('WCSS (Scaled)')
    plt.xticks(range(1, max_k))
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, "elbow_method_3d.png"), dpi=300)
    plt.close()
    print("3D Elbow Curve saved as 'images/elbow_method_3d.png'.")
    
    # Fit 3D K-Means (let's use 5 clusters as a highly interpretable structure)
    optimal_k = 5
    kmeans_3d = KMeans(n_clusters=optimal_k, init='k-means++', random_state=42, n_init=10)
    df['cluster_3d'] = kmeans_3d.fit_predict(X_3d_scaled)
    
    # Save model
    joblib.dump(kmeans_3d, 'kmeans_3d_model.pkl')
    print("Saved 3D K-Means model to 'kmeans_3d_model.pkl'.")
    
    # Analyze the clusters
    cluster_profiles = df.groupby('cluster_3d')[features].mean().reset_index()
    print("\n--- 3D Cluster Mean Profiles ---")
    print(cluster_profiles)
    
    # Save processed dataframe
    df.to_csv(os.path.join(DATASET_DIR, "Mall_Customers_Segmented.csv"), index=False)
    print("Saved final segmented dataset to 'dataset/Mall_Customers_Segmented.csv'.")
    
    return df

def main():
    print("=== CUSTOMER SEGMENTATION ML PIPELINE ===")
    download_dataset()
    df = load_and_clean_data()
    perform_eda(df)
    df = perform_clustering_2d(df)
    df = perform_clustering_3d(df)
    print("\n=== Pipeline finished successfully ===")

if __name__ == "__main__":
    main()
