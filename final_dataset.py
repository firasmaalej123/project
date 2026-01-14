import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder

# --- Load dataset ---
df = pd.read_csv("dataset_oversampled.csv")
print(df.columns.tolist())

# --- Columns to drop (leaky or irrelevant) ---
drop_cols = [
    'Timestamp', 'anomaly',
    'rsrp_moderate_anomaly', 'rsrp_anomaly',
    'rsrq_moderate_anomaly', 'rsrq_anomaly',
    'snr_moderate_anomaly', 'snr_anomaly',
    'dl_anomaly', 'ul_anomaly',
    'low_tp_good_signal_anomaly', 'cqi_anomaly',
    'interference_anomaly', 'prev_anomaly_time', 'time_since_last_anomaly'
]
df = df.drop(columns=[c for c in drop_cols if c in df.columns])

# --- Convert numeric-like strings to float (if any) ---
numeric_like_strings = ['NRxRSRP', 'NRxRSRQ']
for col in numeric_like_strings:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

# --- Identify categorical and numeric columns ---
categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
numeric_cols.remove('anomaly_will_occur')  # exclude target

# --- Encode categorical columns ---
for col in categorical_cols:
    if df[col].nunique() <= 10:  # few categories -> one-hot
        df = pd.get_dummies(df, columns=[col], drop_first=True)
    else:  # many categories -> label encoding
        df[col] = LabelEncoder().fit_transform(df[col])

# --- Scale numeric columns (optional) ---
scaler = StandardScaler()
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

# --- Save preprocessed dataset ---
df.to_csv("dataset_preprocessed_oversampled.csv", index=False)
print("✅ Preprocessed dataset saved as 'dataset_preprocessed.csv'")
print("Columns ready for training:", df.columns.tolist())
