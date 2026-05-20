import pandas as pd

# -----------------------------------
# LOAD ORIGINAL CLEANED DATA
# -----------------------------------

original_df = pd.read_csv(
    "data/cleaned_app_user_behavior.csv"
)

# -----------------------------------
# LOAD KMEANS CLUSTERED DATA
# -----------------------------------

cluster_df = pd.read_csv(
    "data/kmeans_clustered_data.csv"
)

# -----------------------------------
# ADD CLUSTER COLUMN
# -----------------------------------

original_df["Cluster"] = cluster_df["Cluster"]

# -----------------------------------
# CLUSTER SUMMARY
# -----------------------------------

cluster_summary = original_df.groupby("Cluster")[[
    "sessions_per_week",
    "avg_session_duration_min",
    "daily_active_minutes",
    "engagement_score",
    "churn_risk_score"
]].mean()

print("\nCluster Summary:\n")

print(cluster_summary)

# -----------------------------------
# CLUSTER COUNTS
# -----------------------------------

print("\nCluster Counts:\n")

print(
    original_df["Cluster"].value_counts()
)

# -----------------------------------
# CLUSTER LABEL MAPPING
# -----------------------------------

cluster_labels = {
    0: "Moderate Engagement Users",
    1: "Low Engagement / At-Risk Users",
    2: "High Engagement Users"
}

original_df["Cluster_Label"] = (
    original_df["Cluster"]
    .map(cluster_labels)
)

# -----------------------------------
# SAMPLE USERS FROM EACH CLUSTER
# -----------------------------------

print("\nSample Users From Each Cluster:\n")

for cluster in sorted(original_df["Cluster"].unique()):

    print(f"\nCluster {cluster} Users:\n")

    sample_users = original_df[
        original_df["Cluster"] == cluster
    ][[
        "user_id",
        "engagement_score",
        "sessions_per_week",
        "Cluster_Label"
    ]].head(5)

    print(sample_users)

# -----------------------------------
# SAVE FINAL PROFILED DATA
# -----------------------------------

original_df.to_csv(
    "data/final_clustered_users.csv",
    index=False
)

print("\nCluster profiling completed successfully!")