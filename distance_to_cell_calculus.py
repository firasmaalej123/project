'''
this code calculate the distance between the user equipment and the cell
then generate the new dataset with the column distance_to_cell_km
'''
import pandas as pd
import numpy as np

grand_df = pd.read_csv("merged_dataset.csv")

# Strip column names
grand_df.columns = grand_df.columns.str.strip()

# Fix comma decimal separators if present
for col in ['Latitude', 'Longitude', 'ServingCell_Lat', 'ServingCell_Lon']:
    grand_df[col] = grand_df[col].astype(str).str.replace(',', '.')
    grand_df[col] = pd.to_numeric(grand_df[col], errors='coerce')

# Drop rows with invalid coordinates
grand_df = grand_df.dropna(subset=['Latitude', 'Longitude', 'ServingCell_Lat', 'ServingCell_Lon'])

# Haversine function
def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    r = 6371
    return c * r

# Add distance column
grand_df['distance_to_cell_km'] = haversine(
    grand_df['Latitude'], grand_df['Longitude'],
    grand_df['ServingCell_Lat'], grand_df['ServingCell_Lon']
)

# Optional: check some rows
print(grand_df[['Latitude', 'Longitude', 'ServingCell_Lat', 'ServingCell_Lon', 'distance_to_cell_km']].head())

# Save updated CSV
grand_df.to_csv("merged_file_with_distance1.csv", index=False)
print("Distance column added and file saved.")
