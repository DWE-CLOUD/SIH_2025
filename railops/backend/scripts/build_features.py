"""
Feature Engineering Pipeline for Railway Operations ML Models
Transforms raw synthetic data into training-ready datasets for ETA and conflict prediction.
OPTIMIZED FOR PERFORMANCE using vectorization and parallel processing.
"""

import os
import sys
import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Any, Optional
from pathlib import Path
import argparse
from tqdm import tqdm
import warnings
from joblib import Parallel, delayed

warnings.filterwarnings('ignore')

# Add parent directory to path to import backend modules
# sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
# from backend.config import FEATURE_CONFIG


class FeatureEngineer:
    """
    Extract and engineer features from raw railway operations data.
    Optimized for speed using vectorized operations and parallel processing.
    """

    def __init__(self, data_dir: str, topology_file: str, output_dir: str, n_jobs: int = -1):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.n_jobs = n_jobs  # Number of CPU cores to use (-1 means all)

        with open(topology_file, 'r') as f:
            self.topology = json.load(f)

        # Precompute mappings for vectorization
        self.block_info_df = pd.DataFrame.from_dict(self.topology["blocks"], orient='index')
        self.block_info_df['block_id'] = self.block_info_df.index
        self.block_info_df['distance_from_origin_km'] = self.block_info_df['length_km'].cumsum()

        # Precompute junction block set for fast lookups
        self.junction_block_set = {
            block for junction in self.topology["junctions"].values() for block in junction["blocks"]
        }

        # Precompute major station block numbers
        self.major_station_nums = {int(b.split('-')[1]) for b in ['BL-01', 'BL-10', 'BL-18']}

    def _process_eta_chunk(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """
        Vectorized feature and target extraction for a single train's data.
        This function is designed to be run in parallel on chunks of the main DataFrame.
        """
        train_df = train_df.sort_values('timestamp')

        # === Feature Engineering (Vectorized) ===

        # Historical / Lag Features
        train_df['avg_speed_last_3_positions'] = train_df['speed_kmh'].rolling(window=3, min_periods=1).mean()

        # Speed trend (slope of speed over last 3 points)
        # Using numpy polyfit on a rolling window is more complex, here's a simpler diff-based trend
        train_df['speed_trend'] = train_df['speed_kmh'].diff().fillna(0)

        # Time since last checkpoint (block change)
        # Create groups based on consecutive blocks
        block_change = train_df['block_id'] != train_df['block_id'].shift()
        checkpoint_group = block_change.cumsum()
        # Calculate time diff from the start of each group
        group_start_time = train_df.groupby(checkpoint_group)['timestamp'].transform('first')
        train_df['time_since_last_checkpoint_min'] = (train_df['timestamp'] - group_start_time).dt.total_seconds() / 60

        # === Target Variable (ETA to next checkpoint) ===

        # Identify the start time of the next block
        next_block_start_time = train_df.groupby(checkpoint_group)['timestamp'].transform('max').shift(-1)

        # Calculate ETA in seconds
        train_df['eta_next_checkpoint_sec'] = (next_block_start_time - train_df['timestamp']).dt.total_seconds()

        # For the last block, estimate ETA based on current speed
        last_block_mask = train_df['eta_next_checkpoint_sec'].isna()
        if 'distance_to_checkpoint_km' in train_df.columns and 'current_speed_kmh' in train_df.columns:
            # Avoid division by zero
            speed_for_estimation = train_df.loc[last_block_mask, 'current_speed_kmh'].clip(lower=10)
            estimated_eta = (train_df.loc[last_block_mask, 'distance_to_checkpoint_km'] / speed_for_estimation) * 3600
            train_df.loc[last_block_mask, 'eta_next_checkpoint_sec'] = estimated_eta

        return train_df.dropna(subset=['eta_next_checkpoint_sec'])

    def build_eta_features(self, train_positions_file: str) -> pd.DataFrame:
        """Build features for ETA prediction model using vectorized and parallel processing."""
        print("Building ETA prediction features...")
        df = pd.read_parquet(train_positions_file)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values(['train_id', 'timestamp'])

        # === 1. Pre-computation & Merging (Vectorized) ===
        # Map block characteristics using a fast merge instead of row-wise lookups
        df = pd.merge(df, self.block_info_df, on='block_id', how='left')
        df.rename(columns={'position_km': 'position_in_block_km', 'length_km': 'block_length_km'}, inplace=True)

        # === 2. Direct Feature Creation (Vectorized) ===
        df['distance_to_checkpoint_km'] = df['block_length_km'] - df['position_in_block_km']

        # Time-based features
        df['hour_of_day'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.weekday
        df['day_of_year'] = df['timestamp'].dt.dayofyear
        df['month_of_year'] = df['timestamp'].dt.month
        df['is_peak_hour'] = df['hour_of_day'].isin([7, 8, 9, 18, 19, 20]).astype(int)
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)

        # Seasonal features
        season_map = {1:0, 2:0, 3:1, 4:1, 5:1, 6:2, 7:2, 8:2, 9:2, 10:3, 11:3, 12:0} # W, S, M, PM
        df['season_encoded'] = df['month_of_year'].map(season_map)
        df['is_monsoon'] = (df['season_encoded'] == 2).astype(int)

        # Categorical Encodings
        df['train_type_encoded'] = df['train_id'].str[0].map({'E': 0, 'P': 1, 'F': 2, 'M': 3}).fillna(0).astype(int)
        df['track_type_encoded'] = df['track_type'].map({'MAIN': 0, 'LOOP': 1, 'SIDING': 2}).fillna(0).astype(int)
        df['is_electrified'] = df['electrified'].astype(int)

        # Network Features
        df['is_near_junction'] = df['block_id'].isin(self.junction_block_set).astype(int)
        block_nums = pd.to_numeric(df['block_id'].str.split('-').str[1], errors='coerce')
        df['blocks_to_major_station'] = block_nums.apply(
            lambda x: min([abs(x - s) for s in self.major_station_nums]) if pd.notna(x) else 999
        )

        # Fill missing passenger count
        if 'passenger_count' not in df.columns: df['passenger_count'] = 0
        df['passenger_count'] = df['passenger_count'].fillna(0)

        # === 3. Parallel Processing for Sequential Features & Targets ===
        # Group data by train_id. `groups` returns indices, which is memory-efficient.
        train_groups = [df.iloc[indices] for _, indices in df.groupby('train_id').groups.items()]

        print(f"Processing {len(train_groups)} trains in parallel using {self.n_jobs if self.n_jobs > 0 else os.cpu_count()} cores...")

        # The core parallelization step
        results_list = Parallel(n_jobs=self.n_jobs)(
            delayed(self._process_eta_chunk)(group) for group in tqdm(train_groups, desc="Processing trains")
        )

        eta_features_df = pd.concat(results_list)

        # Final cleanup
        eta_features_df = eta_features_df[
            (eta_features_df['eta_next_checkpoint_sec'] > 0) &
            (eta_features_df['eta_next_checkpoint_sec'] < 7200) # Less than 2 hours
            ]

        print(f"ETA features shape: {eta_features_df.shape}")
        return eta_features_df

    def _process_conflict_chunk(self, timestamp_group: pd.DataFrame) -> Optional[pd.DataFrame]:
        """Vectorized conflict identification for a single timestamp."""
        if len(timestamp_group) < 2:
            return None # No potential conflict if fewer than 2 trains

        # --- Same Block Conflicts ---
        # A self-merge is a highly efficient way to create all pairs of trains in the same block
        same_block_pairs = pd.merge(
            timestamp_group, timestamp_group, on='block_id', suffixes=('_1', '_2')
        )
        # Filter out self-pairs and duplicates (train1_id < train2_id)
        same_block_pairs = same_block_pairs[same_block_pairs['train_id_1'] < same_block_pairs['train_id_2']]

        if same_block_pairs.empty:
            return None # No conflicts at this timestamp

        # --- Feature Extraction for Conflicts ---
        df = same_block_pairs
        df['timestamp'] = timestamp_group['timestamp'].iloc[0]
        df['conflict_type'] = 'same_block'

        # Train characteristics
        df['speed_diff_kmh'] = abs(df['speed_kmh_1'] - df['speed_kmh_2'])
        df['relative_speed_kmh'] = df['speed_kmh_1'] - df['speed_kmh_2']
        df['position_diff_km'] = abs(df['position_km_1'] - df['position_km_2'])

        # Delays and priorities
        df['total_delay_min'] = df['delay_min_1'] + df['delay_min_2']
        priority_map = {'E': 1, 'P': 2, 'M': 2, 'F': 3}
        p1 = df['train_id_1'].str[0].map(priority_map).fillna(3)
        p2 = df['train_id_2'].str[0].map(priority_map).fillna(3)
        df['priority_diff'] = p1 - p2

        # Block characteristics (already present from ETA merge if run prior, else add here)
        df = pd.merge(df, self.block_info_df[['block_id', 'length_km', 'speed_limit_kmh', 'gradient_pct']], on='block_id', how='left')

        # Time features
        df['hour_of_day'] = df['timestamp'].dt.hour
        df['is_peak_hour'] = df['hour_of_day'].isin([7, 8, 9, 18, 19, 20]).astype(int)

        # Network position
        df['is_junction_block'] = df['block_id'].isin(self.junction_block_set).astype(int)
        df['distance_from_origin_km'] = df['block_id'].map(self.block_info_df.set_index('block_id')['distance_from_origin_km'])

        # Target variable
        df['is_conflict'] = 1 # By definition, two trains in the same block is a conflict

        # Select and rename columns
        feature_cols = {
            'timestamp': 'timestamp', 'train_id_1': 'train1_id', 'train_id_2': 'train2_id',
            'block_id': 'conflict_block', 'conflict_type': 'conflict_type',
            'speed_diff_kmh': 'speed_diff_kmh', 'relative_speed_kmh': 'relative_speed_kmh',
            'position_diff_km': 'position_diff_km', 'delay_min_1': 'delay1_min',
            'delay_min_2': 'delay2_min', 'total_delay_min': 'total_delay_min',
            'priority_diff': 'priority_diff', 'length_km': 'block_length_km',
            'speed_limit_kmh': 'speed_limit_kmh', 'gradient_pct': 'track_gradient_pct',
            'hour_of_day': 'hour_of_day', 'is_peak_hour': 'is_peak_hour',
            'is_junction_block': 'is_junction_block', 'distance_from_origin_km': 'distance_from_origin_km',
            'is_conflict': 'is_conflict'
        }
        return df[list(feature_cols.keys())].rename(columns=feature_cols)

    def build_conflict_features(self, train_positions_file: str) -> pd.DataFrame:
        """Build features for conflict prediction model."""
        print("Building conflict prediction features...")
        positions_df = pd.read_parquet(train_positions_file)
        positions_df['timestamp'] = pd.to_datetime(positions_df['timestamp'])

        # Group by timestamp for parallel processing
        timestamp_groups = [group for _, group in positions_df.groupby('timestamp')]

        print(f"Analyzing {len(timestamp_groups)} timestamps in parallel...")

        results_list = Parallel(n_jobs=self.n_jobs)(
            delayed(self._process_conflict_chunk)(group) for group in tqdm(timestamp_groups, desc="Analyzing conflicts")
        )

        # Filter out None results and concatenate
        conflict_features = pd.concat([res for res in results_list if res is not None], ignore_index=True)

        print(f"Conflict features shape: {conflict_features.shape}")
        return conflict_features

    def create_training_datasets(self, data_dir: str) -> Dict[str, str]:
        """Create complete training datasets from consolidated data."""
        print(f"Creating training datasets from {data_dir}")
        data_path = Path(data_dir)
        datasets_created = {}

        positions_file = data_path / "consolidated_train_positions.parquet"
        if positions_file.exists():
            # Build ETA features
            eta_features = self.build_eta_features(str(positions_file))
            eta_output = self.output_dir / "eta_features.parquet"
            eta_features.to_parquet(eta_output, index=False)
            datasets_created["eta_features"] = str(eta_output)
            print(f"ETA features saved: {eta_output}")

            # Build conflict features
            conflict_features = self.build_conflict_features(str(positions_file))
            conflict_output = self.output_dir / "conflict_features.parquet"
            conflict_features.to_parquet(conflict_output, index=False)
            datasets_created["conflict_features"] = str(conflict_output)
            print(f"Conflict features saved: {conflict_output}")

        return datasets_created

def main():
    """Main entry point for feature engineering"""
    parser = argparse.ArgumentParser(description="Build ML features from synthetic railway data")
    parser.add_argument("--data-dir", default="C:\\Users\\Akshit\\PycharmProjects\\SIH\\railops\\backend\\data\\synth_30days", help="Directory containing consolidated data files")
    parser.add_argument("--topology", default="C:\\Users\\Akshit\\PycharmProjects\\SIH\\railops\\backend\\data\\topology.json", help="Topology file")
    parser.add_argument("--output-dir", default="C:\\Users\\Akshit\\PycharmProjects\\SIH\\railops\\backend\\data\\features", help="Output directory for features")
    # ADDED: Argument to control parallelization
    parser.add_argument("--n-jobs", type=int, default=-1, help="Number of CPU cores to use (-1 for all)")

    args = parser.parse_args()

    # Validate inputs
    if not os.path.exists(args.data_dir):
        print(f"Error: Data directory not found: {args.data_dir}")
        return
    if not os.path.exists(args.topology):
        print(f"Error: Topology file not found: {args.topology}")
        return

    # Create feature engineer with parallelization setting
    engineer = FeatureEngineer(args.data_dir, args.topology, args.output_dir, n_jobs=args.n_jobs)

    print(f"Feature Engineering Configuration:")
    print(f"  Data directory:   {args.data_dir}")
    print(f"  Topology file:    {args.topology}")
    print(f"  Output directory: {args.output_dir}")
    print(f"  Parallel jobs:    {args.n_jobs if args.n_jobs > 0 else os.cpu_count()}")

    # Build training datasets
    datasets = engineer.create_training_datasets(args.data_dir)

    print(f"\n{'='*50}")
    print("FEATURE ENGINEERING COMPLETE")
    print(f"{'='*50}")
    print(f"Datasets created: {len(datasets)}")
    for name, path in datasets.items():
        print(f"  {name}: {path}")

if __name__ == "__main__":
    main()