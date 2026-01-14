import pandas as pd

# --- Load dataset ---
df = pd.read_csv("dataset_with_future_anomaly.csv")
df['Timestamp'] = pd.to_datetime(df['Timestamp'])

# --- Compute time since previous anomaly ---
df['prev_anomaly_time'] = df.loc[df['anomaly_will_occur']==1, 'Timestamp'].shift(1)
df['time_since_last_anomaly'] = (df['Timestamp'] - df['prev_anomaly_time']).dt.total_seconds().fillna(0)

# --- Choose threshold for "informative" anomalies ---
threshold = 90  # seconds, can adjust to 60–120s as discussed
informative_anomalies = df[(df['anomaly_will_occur']==1) & (df['time_since_last_anomaly'] > threshold)]

print(f"Original anomalies: {df['anomaly_will_occur'].sum()}")
print(f"Informative anomalies (> {threshold}s): {len(informative_anomalies)}")

# --- Oversample informative anomalies ---
oversample_factor = 3  # duplicate 3 times
df_balanced = pd.concat([df, pd.concat([informative_anomalies]*oversample_factor, ignore_index=True)])

# --- Shuffle if using standard train/test split ---
df_balanced = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"Total rows after oversampling: {len(df_balanced)}")
print(f"New anomaly proportion: {df_balanced['anomaly_will_occur'].mean():.3f}")

# --- Save balanced dataset ---
df_balanced.to_csv("dataset_oversampled.csv", index=False)
print("✅ Balanced dataset saved as 'dataset_balanced.csv'")
