import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ---------------- Load CSV ----------------
df = pd.read_csv("merged_dataset_with_distance.csv", low_memory=False)

# Convert relevant columns to numeric
numeric_cols = [
    "RSRP", "RSRQ", "SNR", "CQI", "RSSI", 
    "DL_bitrate", "UL_bitrate", "NRxRSRP", "NRxRSRQ",
    "distance_to_cell_km", "Speed"
]
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# ---------------- Process each mobility mode ----------------
mobility_types = df["mobility"].dropna().unique()

for m in mobility_types:
    subset = df[df["mobility"] == m]

    # Create folder
    folder_name = f"{m}_kpis"
    os.makedirs(folder_name, exist_ok=True)

    # --- Radio Signal KPIs ---
    radio_signal_kpis = {
        "Average RSRP": subset["RSRP"].mean(),
        "Average RSRQ": subset["RSRQ"].mean(),
        "Average SNR": subset["SNR"].mean(),
        "RSRP Variance": subset["RSRP"].var(),
        "RSRQ Variance": subset["RSRQ"].var(),
        "Coverage Quality Index (%)": (subset["RSRP"] > -100).mean() * 100,
        "Cell Edge Ratio (%)": (subset["RSRP"] < -110).mean() * 100
    }

    # SINR histogram
    plt.figure(figsize=(6,4))
    sns.histplot(subset["SNR"].dropna(), bins=10, kde=False, color='skyblue')
    plt.title(f"SINR Distribution ({m})")
    plt.xlabel("SNR (dB)")
    plt.ylabel("Frequency")
    plt.savefig(os.path.join(folder_name, "SINR_histogram.png"))
    plt.close()

    # --- Throughput KPIs ---
    throughput_kpis = {
        "Average DL Bitrate": subset["DL_bitrate"].mean(),
        "Average UL Bitrate": subset["UL_bitrate"].mean(),
        "DL Throughput Variability": subset["DL_bitrate"].std(),
        "UL Throughput Variability": subset["UL_bitrate"].std(),
        "Peak DL Rate": subset["DL_bitrate"].max(),
        "Peak UL Rate": subset["UL_bitrate"].max()
    }

    # --- Mobility & Coverage KPIs ---
    mobility_coverage_kpis = {
        "Distance vs RSRP Correlation": subset[["distance_to_cell_km","RSRP"]].corr().iloc[0,1],
        "Average Distance to Cell": subset["distance_to_cell_km"].mean(),
        "Speed vs RSRP Correlation": subset[["Speed","RSRP"]].corr().iloc[0,1]
    }

    # Coverage heatmap
    plt.figure(figsize=(6,6))
    sns.scatterplot(x="Longitude", y="Latitude", hue="RSRP", data=subset, palette="coolwarm", s=50)
    plt.title(f"Coverage Heatmap (RSRP) - {m}")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.legend(title="RSRP (dBm)")
    plt.savefig(os.path.join(folder_name, "coverage_heatmap.png"))
    plt.close()

    # --- QoS KPIs ---
    qos_kpis = {
        "RSRQ-to-DL Bitrate Correlation": subset[["RSRQ","DL_bitrate"]].corr().iloc[0,1],
        "RSSI-RSRP Gap Avg": (subset["RSSI"] - subset["RSRP"]).mean()
    }

    # CQI histogram
    plt.figure(figsize=(6,4))
    sns.histplot(subset["CQI"].dropna(), bins=10, kde=False, color='lightgreen')
    plt.title(f"CQI Distribution ({m})")
    plt.xlabel("CQI")
    plt.ylabel("Frequency")
    plt.savefig(os.path.join(folder_name, "CQI_histogram.png"))
    plt.close()

    # --- Network Mode KPIs ---
    network_mode_kpis = {
        "Time in LTE (%)": (subset["NetworkMode"]=="LTE").mean()*100,
        "Time in NR (%)": (subset["NetworkMode"]=="NR").mean()*100,
        "Time in HSPA (%)": (subset["NetworkMode"]=="HSPA").mean()*100,
        "NRxRSRP Average": subset["NRxRSRP"].mean(),
        "NRxRSRQ Average": subset["NRxRSRQ"].mean()
    }

    dl_nr = subset[subset["NetworkMode"]=="NR"]["DL_bitrate"].mean()
    dl_lte = subset[subset["NetworkMode"]=="LTE"]["DL_bitrate"].mean()
    network_mode_kpis["NR vs LTE Throughput Gain"] = dl_nr/dl_lte if dl_lte != 0 else np.nan

    # --- Save KPIs to file ---
    with open(os.path.join(folder_name,"kpis.txt"),"w", encoding="utf-8") as f:
        f.write(f" Radio Signal KPIs ({m})\n")
        for k,v in radio_signal_kpis.items():
            f.write(f"{k}: {v}\n")
        f.write("SINR histogram saved as SINR_histogram.png\n\n")

        f.write(f" Throughput KPIs ({m})\n")
        for k,v in throughput_kpis.items():
            f.write(f"{k}: {v}\n\n")

        f.write(f" Mobility & Coverage KPIs ({m})\n")
        for k,v in mobility_coverage_kpis.items():
            f.write(f"{k}: {v}\n")
        f.write("Coverage heatmap saved as coverage_heatmap.png\n\n")

        f.write(f" QoS KPIs ({m})\n")
        for k,v in qos_kpis.items():
            f.write(f"{k}: {v}\n")
        f.write("CQI histogram saved as CQI_histogram.png\n\n")

        f.write(f" Network Mode KPIs ({m})\n")
        for k,v in network_mode_kpis.items():
            f.write(f"{k}: {v}\n")

print("KPIs calculated for each mobility mode, folders created with plots and text files.")
