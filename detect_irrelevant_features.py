import pandas as pd

# --- Load dataset ---
df = pd.read_csv("dataset_with_future_anomaly.csv")  # or your latest dataset

# --- Identify columns by type ---
numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
datetime_cols = [col for col in df.columns if 'time' in col.lower() or 'date' in col.lower()]

# --- Manually exclude labels / identifiers ---
to_exclude = ['anomaly', 'anomaly_will_occur', 'Timestamp']  # adjust if needed
numeric_cols = [c for c in numeric_cols if c not in to_exclude]
categorical_cols = [c for c in categorical_cols if c not in to_exclude]
datetime_cols = [c for c in datetime_cols if c not in to_exclude]

# --- Summary ---
print("📊 Dataset summary")
print(f"Total columns: {len(df.columns)}")
print(f"Numeric columns ({len(numeric_cols)}): {numeric_cols}")
print(f"Categorical columns ({len(categorical_cols)}): {categorical_cols}")
print(f"Datetime columns ({len(datetime_cols)}): {datetime_cols}")
print(f"Excluded columns: {to_exclude}")

# --- Optional: save to text file ---
with open("feature_type_summary.txt", "w", encoding="utf-8") as f:
    f.write("📊 Feature Type Summary\n\n")
    f.write(f"Numeric columns ({len(numeric_cols)}): {numeric_cols}\n\n")
    f.write(f"Categorical columns ({len(categorical_cols)}): {categorical_cols}\n\n")
    f.write(f"Datetime columns ({len(datetime_cols)}): {datetime_cols}\n\n")
    f.write(f"Excluded columns: {to_exclude}\n")
