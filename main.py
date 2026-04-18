import argparse
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import clustering_utils as utils

def main():
    parser = argparse.ArgumentParser(description="K-means Clustering Analysis CLI")
    parser.add_argument("--clusters", type=int, default=4, help="Number of clusters (k)")
    parser.add_argument("--samples", type=int, default=300, help="Number of data samples")
    parser.add_argument("--std", type=float, default=0.6, help="Standard deviation of clusters")
    parser.add_argument("--plot", action="store_true", help="Display plots")
    
    args = parser.parse_args()
    
    print(f"--- K-means Analysis Configuration ---")
    print(f"Samples: {args.samples}")
    print(f"Centers (expected): 4")
    print(f"Standard Deviation: {args.std}")
    print(f"K-clusters to fit: {args.clusters}")
    print("---------------------------------------")

    # 1. Generate Data
    X, _ = utils.generate_data(n_samples=args.samples, cluster_std=args.std)
    
    # 2. Scale Data
    X_scaled, _ = utils.prepare_data(X)
    
    # 3. Fit K-means
    kmeans = KMeans(n_clusters=args.clusters, init=utils.KMEANS_INIT,
                    n_init=utils.KMEANS_N_INIT, random_state=utils.KMEANS_RANDOM_STATE)
    labels = kmeans.fit_predict(X_scaled)
    
    # 4. Calculate Scores
    score = silhouette_score(X_scaled, labels)
    print(f"\nFinal Silhouette Score for k={args.clusters}: {score:.4f}")
    print(f"WCSS (Inertia): {kmeans.inertia_:.2f}")

    if args.plot:
        print("\nGenerating clusters plot...")
        utils.plot_clusters(X_scaled, labels, kmeans.cluster_centers_, 
                           title=f"K-means Results (k={args.clusters})")
        plt.show()

if __name__ == "__main__":
    main()
