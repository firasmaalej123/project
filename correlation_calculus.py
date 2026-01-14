import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# --- Load dataset ---
df = pd.read_csv("dataset_with_anomalies.csv")

# --- Define anomaly columns ---
anomaly_cols = [
    'rsrp_anomaly', 'rsrq_anomaly', 'snr_anomaly',
    'dl_anomaly', 'ul_anomaly', 'low_tp_good_signal_anomaly',
    'cqi_anomaly', 'interference_anomaly'
]

# --- Select numeric parameter columns only ---
param_cols = df.select_dtypes(include=['number']).columns.tolist()
# Remove anomaly columns if present
param_cols = [col for col in param_cols if col not in anomaly_cols + ['anomaly', 'snr_moderate_anomaly', 'rsrp_moderate_anomaly', 'rsrq_moderate_anomaly']]

# --- Compute correlation matrix ---
correlation_results = pd.DataFrame(index=param_cols, columns=anomaly_cols)

for anomaly in anomaly_cols:
    for param in param_cols:
        correlation_results.loc[param, anomaly] = df[param].corr(df[anomaly])

correlation_results = correlation_results.astype(float)

# --- Save results ---
correlation_results.to_csv("anomaly_parameter_correlation.csv")
print("✅ Correlation matrix saved as 'anomaly_parameter_correlation.csv'")

# --- Heatmap ---
plt.figure(figsize=(12, 8))
sns.heatmap(correlation_results, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation Between Numeric Parameters and Anomalies")
plt.tight_layout()
plt.savefig("anomaly_parameter_correlation_heatmap.png")
plt.show()