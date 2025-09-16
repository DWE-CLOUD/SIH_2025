"""
Quick script to copy first 30 days of data for hackathon
"""
import os
import shutil
from pathlib import Path
import pandas as pd

# Paths
source_dir = Path("railops/backend/data/synth_1year")
target_dir = Path("railops/backend/data/synth_30days")
target_dir.mkdir(exist_ok=True)

print("Copying first 30 days of synthetic data...")

# Copy first 30 day directories
for i in range(1, 31):
    day_folder = f"day_{i:03d}_202001{i:02d}" if i <= 31 else f"day_{i:03d}_202002{i-31:02d}"
    
    source_day = source_dir / day_folder
    target_day = target_dir / day_folder
    
    if source_day.exists():
        print(f"Copying {day_folder}...")
        shutil.copytree(source_day, target_day, dirs_exist_ok=True)
    else:
        print(f"Source {day_folder} not found, skipping...")

# Create consolidated files for 30 days
print("Creating consolidated files for 30 days...")

consolidated_files = [
    "consolidated_train_positions.parquet",
    "consolidated_platform_occupancy.parquet", 
    "consolidated_signal_states.parquet",
    "consolidated_kpis.parquet"
]

for file_name in consolidated_files:
    source_file = source_dir / file_name
    if source_file.exists():
        print(f"Reading {file_name}...")
        df = pd.read_parquet(source_file)
        
        # Filter to first 30 days only
        if 'timestamp' in df.columns:
            df['date'] = pd.to_datetime(df['timestamp']).dt.date
            start_date = pd.to_datetime('2020-01-01').date()
            end_date = pd.to_datetime('2020-01-30').date()
            
            df_30days = df[(df['date'] >= start_date) & (df['date'] <= end_date)]
            print(f"  Original: {len(df):,} records")
            print(f"  30 days:  {len(df_30days):,} records")
            
            # Save 30-day version
            target_file = target_dir / file_name
            df_30days.drop('date', axis=1).to_parquet(target_file)
            print(f"  Saved: {target_file}")
        else:
            # Copy as-is if no timestamp
            shutil.copy2(source_file, target_dir / file_name)

# Copy topology
shutil.copy2("railops/backend/data/topology.json", target_dir / "topology.json")

print(f"\n30-day dataset created in: {target_dir}")
print("Ready for fast training!")