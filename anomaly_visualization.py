import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# --- Setup ---
output_dir = "anomaly_visualisation"
os.makedirs(output_dir, exist_ok=True)

# --- Load dataset ---
df = pd.read_csv("dataset_with_anomalies.csv")

# --- Define anomaly columns ---
anomaly_cols = [
    'rsrp_anomaly', 'rsrq_anomaly', 'snr_anomaly',
    'dl_anomaly', 'ul_anomaly', 'low_tp_good_signal_anomaly',
    'cqi_anomaly', 'interference_anomaly'
]

# --- 1️⃣ Count bar chart ---
anomaly_counts = df[anomaly_cols].sum().sort_values(ascending=False)
plt.figure(figsize=(10, 5))
sns.barplot(x=anomaly_counts.index, y=anomaly_counts.values)
plt.title("Anomaly Counts per Type")
plt.ylabel("Count")
plt.xticks(rotation=45)
plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "anomaly_counts.png"))
plt.close()

# --- 2️⃣ Correlation heatmap ---
corr = df[anomaly_cols].corr()
plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Between Anomaly Types")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "anomaly_correlation_heatmap.png"))
plt.close()

# --- 3️⃣ Overlap matrix ---
overlap = df[anomaly_cols].T.dot(df[anomaly_cols])
plt.figure(figsize=(8, 6))
sns.heatmap(overlap, annot=True, fmt="d", cmap="viridis")
plt.title("Overlap of Anomalies (Counts of Shared Occurrence)")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "anomaly_overlap_matrix.png"))
plt.close()

# --- 4️⃣ Basic statistics and proportions ---
total_rows = len(df)
total_anomalies = df['anomaly'].sum() if 'anomaly' in df else anomaly_counts.max()
portion_anomalies = total_anomalies / total_rows * 100

# --- Compute portion per type ---
anomaly_ratios = (anomaly_counts / total_rows * 100).round(2)

# --- Summary text file ---
report_path = os.path.join(output_dir, "anomaly_summary.txt")
with open(report_path, "w", encoding="utf-8") as f:
    f.write("=== Anomaly Detection Summary ===\n\n")
    f.write(f"Total samples in dataset: {total_rows}\n")
    f.write(f"Total anomalies detected: {int(total_anomalies)} ({portion_anomalies:.2f}% of dataset)\n\n")

    f.write("Anomaly counts and ratios (% of dataset):\n")
    for col, count in anomaly_counts.items():
        f.write(f"  {col:<30} {count:>8} ({anomaly_ratios[col]:>5.2f}%)\n")

    f.write("\nCorrelation between anomaly types (top pairs > 0.5):\n")
    for i in corr.columns:
        for j in corr.columns:
            if i != j and corr.loc[i, j] > 0.5:
                f.write(f"  {i:<30} ↔ {j:<30} Corr: {corr.loc[i, j]:.2f}\n")

    f.write("\nOverlap matrix saved as: anomaly_overlap_matrix.png\n")
    f.write("Bar chart saved as: anomaly_counts.png\n")
    f.write("Correlation heatmap saved as: anomaly_correlation_heatmap.png\n")

print(f"✅ All visuals and report saved in '{output_dir}/'")
