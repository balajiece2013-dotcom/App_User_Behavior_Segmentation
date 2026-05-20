import pandas as pd

# -----------------------------
# LOAD CLEANED DATA
# -----------------------------
df = pd.read_csv("data/cleaned_app_user_behavior.csv")

# -----------------------------
# DESCRIPTIVE STATISTICS
# -----------------------------
print("\nDataset Statistics:\n")
print(df.describe())

# -----------------------------
# AVERAGE ENGAGEMENT SCORE
# -----------------------------
print("\nAverage Engagement Score:")
print(df["engagement_score"].mean())

# -----------------------------
# TOP COUNTRIES
# -----------------------------
print("\nTop Countries:\n")
print(df["country"].value_counts())

# -----------------------------
# DEVICE TYPE DISTRIBUTION
# -----------------------------
print("\nDevice Type Distribution:\n")
print(df["device_type"].value_counts())

# -----------------------------
# SUBSCRIPTION TYPE
# -----------------------------
print("\nSubscription Type Distribution:\n")
print(df["subscription_type"].value_counts())

# -----------------------------
# CORRELATION
# -----------------------------
print("\nCorrelation Matrix:\n")

numeric_df = df.select_dtypes(include=["int64", "float64"])

print(numeric_df.corr())