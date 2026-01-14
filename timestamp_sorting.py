import pandas as pd

# Load CSV
df = pd.read_csv("merged_dataset_with_distance.csv", low_memory=False)

# Convert Timestamp to datetime
df['Timestamp'] = pd.to_datetime(df['Timestamp'], format='%Y.%m.%d_%H.%M.%S')

# Sort chronologically
df = df.sort_values('Timestamp').reset_index(drop=True)

print("Timestamp conversion done. Dataset sorted by time.")
print(df[['Timestamp']].head())
