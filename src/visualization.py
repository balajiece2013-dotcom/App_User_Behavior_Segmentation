import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# LOAD DATA
# -----------------------------
df = pd.read_csv("data/cleaned_app_user_behavior.csv")

# Style
sns.set_style("whitegrid")

# -----------------------------
# 1. COUNTRY DISTRIBUTION
# -----------------------------
plt.figure(figsize=(8,5))

sns.countplot(
    data=df,
    x="country",
    order=df["country"].value_counts().index
)

plt.title("User Distribution by Country")
plt.xticks(rotation=45)

plt.show()

# -----------------------------
# 2. DEVICE TYPE
# -----------------------------
plt.figure(figsize=(6,4))

sns.countplot(
    data=df,
    x="device_type"
)

plt.title("Device Type Distribution")

plt.show()

# -----------------------------
# 3. ENGAGEMENT SCORE
# -----------------------------
plt.figure(figsize=(8,5))

sns.histplot(
    df["engagement_score"],
    bins=30,
    kde=True
)

plt.title("Engagement Score Distribution")

plt.show()

# -----------------------------
# 4. SUBSCRIPTION TYPE
# -----------------------------
plt.figure(figsize=(6,4))

sns.countplot(
    data=df,
    x="subscription_type"
)

plt.title("Subscription Type Distribution")

plt.show()

# -----------------------------
# 5. CORRELATION HEATMAP
# -----------------------------
plt.figure(figsize=(14,10))

numeric_df = df.select_dtypes(include=["int64", "float64"])

sns.heatmap(
    numeric_df.corr(),
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.show()