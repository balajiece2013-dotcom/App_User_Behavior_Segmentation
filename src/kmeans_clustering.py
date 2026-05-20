import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# -----------------------------
# LOAD SCALED DATA
# -----------------------------
df = pd.read_csv("data/scaled_user_data.csv")

# -----------------------------
# ELBOW METHOD
# -----------------------------
inertia = []

K = range(1, 11)

for k in K:
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    kmeans.fit(df)

    inertia.append(kmeans.inertia_)

# -----------------------------
# PLOT ELBOW GRAPH
# -----------------------------
plt.figure(figsize=(8,5))

plt.plot(K, inertia, marker="o")

plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")

plt.grid(True)

plt.show()

# -----------------------------
# FINAL KMEANS MODEL
# -----------------------------
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(df)

# -----------------------------
# ADD CLUSTER COLUMN
# -----------------------------
df["Cluster"] = clusters

print(df.head())

# -----------------------------
# SILHOUETTE SCORE
# -----------------------------
score = silhouette_score(
    df.drop("Cluster", axis=1),
    clusters
)

print("\nSilhouette Score:")
print(score)

# -----------------------------
# CLUSTER DISTRIBUTION
# -----------------------------
print("\nCluster Distribution:\n")

print(df["Cluster"].value_counts())

# -----------------------------
# SAVE OUTPUT
# -----------------------------
df.to_csv(
    "data/kmeans_clustered_data.csv",
    index=False
)

print("\nKMeans clustering completed successfully!")