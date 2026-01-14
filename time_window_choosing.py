import pandas as pd

df = pd.read_csv("dataset_with_anomalies.csv")
df['Timestamp'] = pd.to_datetime(df['Timestamp'], format='%Y.%m.%d_%H.%M.%S')
df = df.sort_values('Timestamp').reset_index(drop=True)

# Compute time until next anomaly for each row
df['time_to_next_anomaly'] = (df[df['anomaly']==1]['Timestamp'].searchsorted(df['Timestamp'], side='right') - df.index)
df['time_to_next_anomaly'] = df['Timestamp'].shift(-1) - df['Timestamp']  # approximate difference

# Inspect distribution
print(df['time_to_next_anomaly'].describe())
