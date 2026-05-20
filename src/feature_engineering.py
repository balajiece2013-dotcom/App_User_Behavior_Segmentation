import pandas as pd
from sklearn.preprocessing import StandardScaler

# -----------------------------
# LOAD CLEANED DATA
# -----------------------------
df = pd.read_csv("data/cleaned_app_user_behavior.csv")

# -----------------------------
# SELECT FEATURES
# -----------------------------
features = [
    "sessions_per_week",
    "avg_session_duration_min",
    "daily_active_minutes",
    "feature_clicks_per_session",
    "notifications_opened_per_week",
    "in_app_search_count",
    "pages_viewed_per_session",
    "content_downloads",
    "social_shares",
    "engagement_score"
]

X = df[features]

print("Selected Features:\n")
print(X.head())

# -----------------------------
# FEATURE SCALING
# -----------------------------
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# -----------------------------
# CONVERT BACK TO DATAFRAME
# -----------------------------
X_scaled_df = pd.DataFrame(
    X_scaled,
    columns=features
)

print("\nScaled Data:\n")
print(X_scaled_df.head())

# -----------------------------
# SAVE SCALED DATA
# -----------------------------
X_scaled_df.to_csv(
    "data/scaled_user_data.csv",
    index=False
)

print("\nFeature scaling completed successfully!")
