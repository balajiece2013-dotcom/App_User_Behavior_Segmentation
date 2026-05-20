import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score

# -----------------------------------
# LOAD SCALED DATA
# -----------------------------------

df = pd.read_csv("data/scaled_user_data.csv")

# -----------------------------------
# SAMPLE DATA
# -----------------------------------

df = df.sample(5000, random_state=42)

# -----------------------------------
# DBSCAN MODEL
# -----------------------------------

dbscan = DBSCAN(
    eps=1.5,
    min_samples=10
)

clusters = dbscan.fit_predict(df)

# -----------------------------------
# ADD CLUSTER COLUMN
# -----------------------------------

df["Cluster"] = clusters

print(df.head())

# -----------------------------------
# NUMBER OF CLUSTERS
# -----------------------------------

n_clusters = len(set(clusters)) - (1 if -1 in clusters else 0)

print("\nNumber of Clusters:")
print(n_clusters)

# -----------------------------------
# SILHOUETTE SCORE
# -----------------------------------

if n_clusters > 1:

    score = silhouette_score(
        df.drop("Cluster", axis=1),
        clusters
    )

    print("\nSilhouette Score:")
    print(score)

else:
    print("\nSilhouette Score cannot be calculated.")

# -----------------------------------
# CLUSTER DISTRIBUTION
# -----------------------------------

print("\nCluster Distribution:\n")
print(df["Cluster"].value_counts())

# -----------------------------------
# SAVE OUTPUT
# -----------------------------------

df.to_csv(
    "data/dbscan_clustered_data.csv",
    index=False
)

print("\nDBSCAN clustering completed successfully!")