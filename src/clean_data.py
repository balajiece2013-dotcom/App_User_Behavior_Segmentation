import pandas as pd

# -----------------------------
# LOAD DATASET
# -----------------------------
df = pd.read_csv("data/app_user_behavior.csv")

# -----------------------------
# BASIC INFO
# -----------------------------
print("Missing Values:\n")
print(df.isnull().sum())

# -----------------------------
# HANDLE MISSING VALUES
# -----------------------------

# Fill missing ratings with median
df["rating_given"] = df["rating_given"].fillna(df["rating_given"].median())

# -----------------------------
# REMOVE DUPLICATES
# -----------------------------
df.drop_duplicates(inplace=True)

# -----------------------------
# CHECK AFTER CLEANING
# -----------------------------
print("\nMissing Values After Cleaning:\n")
print(df.isnull().sum())

print("\nDataset Shape After Cleaning:")
print(df.shape)

# -----------------------------
# SAVE CLEANED DATA
# -----------------------------
df.to_csv("data/cleaned_app_user_behavior.csv", index=False)

print("\nCleaned dataset saved successfully!")