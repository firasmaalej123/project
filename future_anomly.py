import pandas as pd

# Load your dataset
df = pd.read_csv("dataset_with_anomalies.csv")

# Ensure timestamps are in datetime format
df['Timestamp'] = pd.to_datetime(df['Timestamp'], format='%Y.%m.%d_%H.%M.%S')

# Sort by time (important)
df = df.sort_values('Timestamp').reset_index(drop=True)

# Define horizon (example: 10 seconds)
horizon = pd.Timedelta(seconds=5)

# Create the target: 1 if an anomaly occurs within the next 10 seconds
df['anomaly_will_occur'] = 0
anomaly_times = df.loc[df['anomaly'] == 1, 'Timestamp']

for anomaly_time in anomaly_times:
    window_start = anomaly_time - horizon
    df.loc[(df['Timestamp'] >= window_start) & (df['Timestamp'] < anomaly_time), 'anomaly_will_occur'] = 1

# Optional sanity check
print(df[['Timestamp', 'anomaly', 'anomaly_will_occur']].head(30))
print(df['anomaly_will_occur'].value_counts(normalize=True))
df.to_csv("dataset_with_future_anomaly.csv", index=False)
