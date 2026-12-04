import os
import pandas as pd

# 1. Official UCI Parkinson's dataset URL
DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/parkinsons/parkinsons.data"
LOCAL_CSV_PATH = os.path.join("ml", "parkinsons.csv")
SAMPLE_CSV_PATH = os.path.join("ml", "five_sample_records.csv")

# 2. Download the dataset once and save it locally
if not os.path.exists(LOCAL_CSV_PATH):
    print("Downloading dataset from UCI Machine Learning Repository...")
    df = pd.read_csv(DATA_URL)
    df.to_csv(LOCAL_CSV_PATH, index=False)
    print(f"Saved dataset to: {LOCAL_CSV_PATH}\n")
else:
    print(f"Loading local dataset from: {LOCAL_CSV_PATH}\n")
    df = pd.read_csv(LOCAL_CSV_PATH)

# 3. Print verified dataset summary (for Report Section 4)
print("=== VERIFIED DATASET SUMMARY ===")
print(f"Total rows (voice recordings): {df.shape[0]}")
print(f"Total columns: {df.shape[1]}")

feature_cols = [col for col in df.columns if col not in ("name", "status")]
print(f"Number of ML input features: {len(feature_cols)}")
print(f"Total missing values: {df.isnull().sum().sum()}")

print("\n=== TARGET DISTRIBUTION (status) ===")
counts = df["status"].value_counts()
percentages = df["status"].value_counts(normalize=True) * 100
print(f"Parkinson's (1): {counts[1]} ({percentages[1]:.2f}%)")
print(f"Healthy     (0): {counts[0]} ({percentages[0]:.2f}%)")

print("\n=== FEATURE NAMES ===")
for i, col in enumerate(feature_cols, start=1):
    print(f"{i:2d}. {col}")

# 4. Save 5 real sample records (for Report Section 4 & Appendix)
sample_five = df.head(5)
sample_five.to_csv(SAMPLE_CSV_PATH, index=False)
print(f"\nSaved 5 sample records to: {SAMPLE_CSV_PATH}")
