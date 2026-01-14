import pandas as pd
import matplotlib.pyplot as plt

# --- Load dataset ---
df = pd.read_csv("dataset_with_future_anomaly.csv")  # or your dataset_with_anomalies.csv
df['Timestamp'] = pd.to_datetime(df['Timestamp'])

# --- Compute time since previous anomaly ---
anomaly_times = df.loc[df['anomaly_will_occur']==1, 'Timestamp']
time_diffs = anomaly_times.diff().dt.total_seconds().dropna()
df['time_since_last_anomaly'] = df['Timestamp'].diff().dt.total_seconds().fillna(0)

# --- Plot histogram of inter-anomaly times ---
plt.figure(figsize=(10,5))
plt.hist(time_diffs, bins=100, log=True, color='skyblue', edgecolor='black')
plt.xlabel("Seconds since previous anomaly")
plt.ylabel("Count (log scale)")
plt.title("Distribution of Time Gaps Between Anomalies")
plt.grid(True, alpha=0.5)
plt.show()

# --- Evaluate candidate thresholds ---
candidate_thresholds = [30, 60, 120, 300]  # seconds
print("Threshold analysis for informative anomalies:")
for thresh in candidate_thresholds:
    informative = df[(df['anomaly_will_occur']==1) & (df['time_since_last_anomaly'] > thresh)]
    print(f"Threshold {thresh:>3}s → {len(informative)} informative anomalies")
