import pandas as pd
import matplotlib.pyplot as plt

from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

# -----------------------------------
# LOAD SCALED DATA
# -----------------------------------

df = pd.read_csv("data/scaled_user_data.csv")

# Take sample data for faster processing
df = df.sample(5000, random_state=42)
# -----------------------------------
# DENDROGRAM
# -----------------------------------

linked = linkage(df, method='ward')

plt.figure(figsize=(10, 6))

dendrogram(
    linked,
    truncate_mode='level',
    p=5
)

plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Data Points")
plt.ylabel("Distance")

plt.show()

# -----------------------------------
# HIERARCHICAL CLUSTERING MODEL
# -----------------------------------

hc = AgglomerativeClustering(
    n_clusters=3
)

clusters = hc.fit_predict(df)

# -----------------------------------
# ADD CLUSTER COLUMN
# -----------------------------------

df["Cluster"] = clusters

print(df.head())

# -----------------------------------
# SILHOUETTE SCORE
# -----------------------------------

score = silhouette_score(
    df.drop("Cluster", axis=1),
    clusters
)

print("\nSilhouette Score:")
print(score)

# -----------------------------------
# CLUSTER DISTRIBUTION
# -----------------------------------

print("\nCluster Distribution:\n")
print(df["Cluster"].value_counts())

# -----------------------------------
# SAVE OUTPUT
# -----------------------------------

df.to_csv(
    "data/hierarchical_clustered_data.csv",
    index=False
)

print("\nHierarchical clustering completed successfully!")