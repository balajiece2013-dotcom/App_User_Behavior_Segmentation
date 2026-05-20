import pandas as pd
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA

# -----------------------------------
# LOAD KMEANS CLUSTERED DATA
# -----------------------------------

df = pd.read_csv("data/kmeans_clustered_data.csv")

# -----------------------------------
# FEATURES & CLUSTERS
# -----------------------------------

X = df.drop("Cluster", axis=1)

clusters = df["Cluster"]

# -----------------------------------
# PCA TRANSFORMATION
# -----------------------------------

pca = PCA(n_components=2)

pca_result = pca.fit_transform(X)

# -----------------------------------
# CREATE PCA DATAFRAME
# -----------------------------------

pca_df = pd.DataFrame()

pca_df["PCA1"] = pca_result[:, 0]
pca_df["PCA2"] = pca_result[:, 1]
pca_df["Cluster"] = clusters

# -----------------------------------
# PLOT CLUSTERS
# -----------------------------------

plt.figure(figsize=(10, 6))

scatter = plt.scatter(
    pca_df["PCA1"],
    pca_df["PCA2"],
    c=pca_df["Cluster"]
)

plt.title("KMeans Clusters Visualization")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")

plt.colorbar(scatter)

plt.show()

print("\nPCA Visualization completed successfully!")