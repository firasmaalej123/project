'''
this code merge all the csv files into one csv file adding the column mobility which could be
one of the following : bus, car, pedestrian, static, and train

'''

import pandas as pd
import os
from pathlib import Path

# Define the paths to your folders
folders = ["bus", "car", "pedestrian", "static", "train"]

# List to store DataFrames
dfs = []

for folder in folders:
    folder_path = Path(folder)
    # Iterate over CSV files in the folder
    for csv_file in folder_path.glob("*.csv"):
        df = pd.read_csv(csv_file)
        # Add a column with the parent folder name
        df['mobility'] = folder_path.name
        dfs.append(df)

# Concatenate all DataFrames
grand_df = pd.concat(dfs, ignore_index=True)

# Save the combined DataFrame to a CSV
grand_df.to_csv("merged_file.csv", index=False)

print("All files merged successfully into merged_file.csv")
