from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import pandas as pd
import visualizer as viz

def run_kmeans(df_int, features):
    print("\n--- App. Non Supervisionato: K-Means ---")
    
    # Scaling
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    # K-Means
    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(features_scaled)

    # Analisi
    df_analysis = df_int.copy()
    df_analysis['Cluster'] = clusters

    print("Confronto Cluster vs Realta':")
    print(pd.crosstab(df_analysis['Prediction'], df_analysis['Cluster'],
                      rownames=['Reale'], colnames=['Cluster K-Means']))
    
    # Plot
    viz.plot_kmeans_results(df_analysis)