import pandas as pd
import numpy as np

# --- Load CSV safely ---
df = pd.read_csv("merged_dataset_with_distance.csv", low_memory=False)

# --- Clean numeric columns ---
numeric_cols = ['RSRP', 'RSRQ', 'SNR', 'DL_bitrate', 'UL_bitrate', 'CQI', 'RSSI']

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')  # convert to float, set invalid to NaN

# --- Drop rows where critical fields are missing ---
df = df.dropna(subset=['RSRP', 'RSRQ', 'SNR', 'DL_bitrate', 'UL_bitrate', 'CQI', 'RSSI'])

# --- 1️⃣ Signal-based anomalies --- source:https://www.telcoantennas.com.au/blog/guide-to-mobile-networks/4g-lte-signal-strength-reference-guide/?srsltid=AfmBOopg8KbMKfDALGC3Ru3fdYlgEJq1wE_hnmqeHHFdAtkMr3XE35TR
df['rsrp_moderate_anomaly'] = (df['RSRP'] < -110).astype(int)  
df['rsrp_anomaly'] = (df['RSRP'] < -120).astype(int) 
df['rsrq_moderate_anomaly'] = (df['RSRQ'] < -10).astype(int)
df['rsrq_anomaly'] = (df['RSRQ'] < -20).astype(int)
df['snr_moderate_anomaly']  = (df['SNR'] < 0).astype(int)
df['snr_anomaly']  = (df['SNR'] < 0).astype(int)


# --- 2️⃣ Throughput-based anomalies ---
mean_dl = df['DL_bitrate'].mean()
mean_ul = df['UL_bitrate'].mean()

df['dl_anomaly'] = (df['DL_bitrate'] < 0.05 * mean_dl).astype(int)
df['ul_anomaly'] = (df['UL_bitrate'] < 0.05 * mean_ul).astype(int)

# Low throughput despite good signal
df['low_tp_good_signal_anomaly'] = (
    (df['DL_bitrate'] < 0.05 * mean_dl) &
    (df['RSRP'] > -90) &
    (df['SNR'] > 10)
).astype(int)

# --- 3️⃣ QoS anomalies ---
df['cqi_anomaly'] = (df['CQI'] < 5).astype(int)
df['interference_anomaly'] = ((df['RSSI'] - df['RSRP']) > 25).astype(int) #RSSI threeshold set to -90 (85-95 in multiple sources)

# --- Combine all anomalies ---
anomaly_cols = [
    'rsrp_anomaly', 'rsrq_anomaly', 'snr_anomaly',
    'dl_anomaly', 'ul_anomaly', 'low_tp_good_signal_anomaly',
    'cqi_anomaly', 'interference_anomaly'
]

df['anomaly'] = df[anomaly_cols].max(axis=1)

# --- Summary ---
print("✅ Anomalies detected:")
print(df[anomaly_cols + ['anomaly']].sum())

# --- Save cleaned dataset with anomaly labels ---
df.to_csv("dataset_with_anomalies.csv", index=False)
print("\n💾 Saved as dataset_with_anomalies.csv")
