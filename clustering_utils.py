import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, silhouette_samples

# KMeans default parameters
KMEANS_INIT = 'k-means++'
KMEANS_N_INIT = 10
KMEANS_RANDOM_STATE = 42

def generate_data(n_samples=300, centers=4, cluster_std=0.60, random_state=42):
    """Generate synthetic blob data for clustering."""
    X, y = make_blobs(n_samples=n_samples, centers=centers, 
                      cluster_std=cluster_std, random_state=random_state)
    return X, y

def prepare_data(X):
    """Scale the data using StandardScaler."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler

def get_clustering_metrics(X, k_range=range(1, 11)):
    """Calculate WCSS and Silhouette scores for a range of K values."""
    wcss = []
    silhouette_avg_scores = []

    for k in k_range:
        kmeans = KMeans(n_clusters=k, init=KMEANS_INIT, n_init=KMEANS_N_INIT, random_state=KMEANS_RANDOM_STATE)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)

        if k > 1:
            score = silhouette_score(X, kmeans.labels_)
            silhouette_avg_scores.append(score)
        else:
            silhouette_avg_scores.append(0)

    return wcss, silhouette_avg_scores

def plot_elbow_method(k_range, wcss):
    """Plot the elbow method results."""
    plt.figure(figsize=(10, 5))
    plt.plot(k_range, wcss, marker='o', linestyle='--', color='b')
    plt.title('Elbow Method for Optimal K')
    plt.xlabel('Number of Clusters (k)')
    plt.ylabel('WCSS (Inertia)')
    plt.grid(True, alpha=0.3)
    return plt

def plot_clusters(X, labels, centers, title="Clustering Results"):
    """Plot the final clustered data with centroids."""
    plt.figure(figsize=(10, 7))
    sns.scatterplot(x=X[:, 0], y=X[:, 1], hue=labels, palette='viridis', s=60, alpha=0.8)
    
    if centers is not None:
        plt.scatter(centers[:, 0], centers[:, 1], c='red', s=250, 
                    marker='X', edgecolors='black', label='Centroids')
    
    plt.title(title, fontsize=15)
    plt.legend()
    plt.grid(True, alpha=0.2)
    return plt

def plot_silhouette_analysis(X, n_clusters):
    """Create a silhouette plot for a specific number of clusters."""
    # This is a bit more complex, standard practice for high-quality analysis
    kmeans = KMeans(n_clusters=n_clusters, init=KMEANS_INIT, n_init=KMEANS_N_INIT, random_state=KMEANS_RANDOM_STATE)
    cluster_labels = kmeans.fit_predict(X)
    
    silhouette_avg = silhouette_score(X, cluster_labels)
    sample_silhouette_values = silhouette_samples(X, cluster_labels)

    fig, ax1 = plt.subplots(1, 1)
    fig.set_size_inches(10, 7)

    y_lower = 10
    for i in range(n_clusters):
        ith_cluster_silhouette_values = sample_silhouette_values[cluster_labels == i]
        ith_cluster_silhouette_values.sort()

        size_cluster_i = ith_cluster_silhouette_values.shape[0]
        y_upper = y_lower + size_cluster_i

        color = plt.cm.nipy_spectral(float(i) / n_clusters)
        ax1.fill_betweenx(np.arange(y_lower, y_upper),
                          0, ith_cluster_silhouette_values,
                          facecolor=color, edgecolor=color, alpha=0.7)

        ax1.text(-0.05, y_lower + 0.5 * size_cluster_i, str(i))
        y_lower = y_upper + 10

    ax1.set_title(f"Silhouette Plot (k={n_clusters})")
    ax1.set_xlabel("Silhouette Coefficient Values")
    ax1.set_ylabel("Cluster Label")

    ax1.axvline(x=silhouette_avg, color="red", linestyle="--")
    ax1.set_yticks([])
    ax1.set_xticks([-0.1, 0, 0.2, 0.4, 0.6, 0.8, 1])

    return plt
