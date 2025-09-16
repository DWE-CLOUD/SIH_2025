"""
Synthetic Data Generator for Railway Operations
Generates months/years of realistic train operations data for ML model training
"""

import os
import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any
from pathlib import Path
import argparse
from tqdm import tqdm

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import os
import sys
import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any
from pathlib import Path
import argparse
from tqdm import tqdm

# Add parent directory to path to import backend modules
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from backend.core.twin import Twin, TrainStatus, PlatformStatus, SignalStatus


class SyntheticDataGenerator:
    """Generate comprehensive synthetic railway operations data"""
    
    def __init__(self, topology_file: str, output_dir: str):
        self.topology_file = topology_file
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Seasonal patterns
        self.seasonal_patterns = {
            "summer": {"delay_factor": 1.2, "disturbance_rate": 1.1},  # Heat affects equipment
            "monsoon": {"delay_factor": 1.8, "disturbance_rate": 2.0},  # Weather delays
            "winter": {"delay_factor": 0.9, "disturbance_rate": 0.8},   # Better conditions
            "spring": {"delay_factor": 1.0, "disturbance_rate": 1.0}    # Baseline
        }
        
        # Day-of-week patterns
        self.dow_patterns = {
            0: {"load_factor": 1.2, "delay_factor": 1.1},  # Monday
            1: {"load_factor": 1.1, "delay_factor": 1.0},  # Tuesday
            2: {"load_factor": 1.0, "delay_factor": 1.0},  # Wednesday
            3: {"load_factor": 1.0, "delay_factor": 1.0},  # Thursday
            4: {"load_factor": 1.3, "delay_factor": 1.2},  # Friday
            5: {"load_factor": 0.7, "delay_factor": 0.9},  # Saturday
            6: {"load_factor": 0.5, "delay_factor": 0.8}   # Sunday
        }
        
    def generate_multi_month_data(self, start_date: str, num_months: int = 6, 
                                 time_step_sec: int = 10) -> Dict[str, Any]:
        """Generate multiple months of operational data"""
        
        start_dt = datetime.strptime(start_date, "%Y-%m-%d")
        end_dt = start_dt + timedelta(days=30 * num_months)
        
        print(f"Generating {num_months} months of data from {start_date}")
        print(f"Time range: {start_dt.strftime('%Y-%m-%d')} to {end_dt.strftime('%Y-%m-%d')}")
        
        all_snapshots = []
        summary_stats = {
            "total_trains": 0,
            "total_delays_min": 0,
            "total_disturbances": 0,
            "daily_stats": []
        }
        
        current_date = start_dt
        day_count = 0
        
        while current_date < end_dt:
            day_count += 1
            print(f"\\nGenerating day {day_count}: {current_date.strftime('%Y-%m-%d')}")
            
            # Initialize twin for this day
            twin = Twin(self.topology_file, rng_seed=day_count)
            twin.current_time = current_date.replace(hour=5, minute=0, second=0)
            
            # Apply seasonal and day-of-week patterns
            season = self._get_season(current_date)
            dow = current_date.weekday()
            
            season_config = self.seasonal_patterns[season]
            dow_config = self.dow_patterns[dow]
            
            day_snapshots = []
            day_stats = {
                "date": current_date.strftime('%Y-%m-%d'),
                "season": season,
                "day_of_week": dow,
                "trains_spawned": 0,
                "disturbances": 0,
                "peak_delay": 0,
                "peak_utilization": 0
            }
            
            # Simulate 24 hours
            steps_per_day = int(24 * 3600 / time_step_sec)
            
            for step in tqdm(range(steps_per_day), desc=f"Day {day_count}", leave=False):
                # Apply patterns and step simulation
                self._apply_patterns(twin, season_config, dow_config)
                twin.step(time_step_sec)
                
                # Record snapshot every minute (6 steps at 10-sec intervals)
                if step % 6 == 0:
                    snapshot = twin.snapshot()
                    snapshot["day"] = day_count
                    snapshot["season"] = season
                    snapshot["day_of_week"] = dow
                    day_snapshots.append(snapshot)
                    
                    # Update day stats
                    kpis = twin.get_kpis()
                    day_stats["peak_delay"] = max(day_stats["peak_delay"], kpis["avg_delay_min"])
                    day_stats["peak_utilization"] = max(day_stats["peak_utilization"], kpis["utilization_pct"])
                    
            # Daily summary
            day_stats["trains_spawned"] = twin.total_trains_served
            day_stats["disturbances"] = len([d for d in twin.active_disturbances.values()])
            summary_stats["daily_stats"].append(day_stats)
            summary_stats["total_trains"] += twin.total_trains_served
            summary_stats["total_delays_min"] += twin.total_delays_min
            
            all_snapshots.extend(day_snapshots)
            
            # Save daily data
            self._save_daily_data(day_snapshots, current_date, day_count)
            
            current_date += timedelta(days=1)
            
        # Save complete dataset summary
        summary_stats["total_days"] = day_count
        summary_stats["avg_trains_per_day"] = summary_stats["total_trains"] / day_count
        summary_stats["avg_delays_per_day"] = summary_stats["total_delays_min"] / day_count
        
        with open(self.output_dir / "summary_stats.json", 'w') as f:
            json.dump(summary_stats, f, indent=2, default=str)
            
        print(f"\\nGeneration complete!")
        print(f"Total days: {day_count}")
        print(f"Total trains: {summary_stats['total_trains']}")
        print(f"Total snapshots: {len(all_snapshots)}")
        print(f"Data saved to: {self.output_dir}")
        
        return summary_stats
        
    def _get_season(self, date: datetime) -> str:
        """Determine season for Indian conditions"""
        month = date.month
        if month in [12, 1, 2]:
            return "winter"
        elif month in [3, 4, 5]:
            return "summer"
        elif month in [6, 7, 8, 9]:
            return "monsoon"
        else:
            return "spring"
            
    def _apply_patterns(self, twin: Twin, season_config: Dict, dow_config: Dict):
        """Apply seasonal and day-of-week patterns to simulation"""
        
        hour = twin.current_time.hour
        
        # Adjust disturbance probability
        base_disturbance_rate = 0.001  # 0.1% per step
        adjusted_rate = (base_disturbance_rate * 
                        season_config["disturbance_rate"] * 
                        dow_config["delay_factor"])
        
        if np.random.random() < adjusted_rate:
            # Introduce contextual disturbances
            if season_config == self.seasonal_patterns["monsoon"]:
                disturbance_type = np.random.choice(
                    ["WEATHER", "SIGNAL_FAILURE", "TRACK_ISSUE"],
                    p=[0.6, 0.3, 0.1]
                )
            elif season_config == self.seasonal_patterns["summer"]:
                disturbance_type = np.random.choice(
                    ["EQUIPMENT", "SIGNAL_FAILURE", "TRACK_ISSUE"],
                    p=[0.5, 0.3, 0.2]
                )
            else:
                disturbance_type = np.random.choice(
                    ["PASSENGER", "EQUIPMENT", "SIGNAL_FAILURE"],
                    p=[0.4, 0.3, 0.3]
                )
                
            twin.introduce_disturbance(disturbance_type)
            
        # Adjust train delays based on patterns
        for train_id, position in twin.train_positions.items():
            if season_config["delay_factor"] > 1.0:
                # Increase delays during challenging conditions
                additional_delay = np.random.exponential(
                    (season_config["delay_factor"] - 1.0) * 2
                )
                position.delay_min += additional_delay
                
    def _save_daily_data(self, snapshots: List[Dict], date: datetime, day_num: int):
        """Save daily data in organized format"""
        
        day_dir = self.output_dir / f"day_{day_num:03d}_{date.strftime('%Y%m%d')}"
        day_dir.mkdir(exist_ok=True)
        
        # Extract different data types
        positions_data = []
        platform_data = []
        signal_data = []
        disturbance_data = []
        kpi_data = []
        
        for snapshot in snapshots:
            timestamp = snapshot["timestamp"]
            
            # Train positions
            for train_id, pos_data in snapshot["trains"].items():
                # Convert enum values to strings for serialization
                clean_pos_data = {}
                for key, value in pos_data.items():
                    if hasattr(value, 'value'):  # Enum object
                        clean_pos_data[key] = value.value
                    else:
                        clean_pos_data[key] = value
                        
                positions_data.append({
                    "timestamp": timestamp,
                    "day": day_num,
                    "train_id": train_id,
                    **clean_pos_data
                })
                
            # Platform occupancy
            for platform_id, occ_data in snapshot["platforms"].items():
                # Convert enum values to strings for serialization
                clean_occ_data = {}
                for key, value in occ_data.items():
                    if hasattr(value, 'value'):  # Enum object
                        clean_occ_data[key] = value.value
                    else:
                        clean_occ_data[key] = value
                        
                platform_data.append({
                    "timestamp": timestamp,
                    "day": day_num,
                    "platform_id": platform_id,
                    **clean_occ_data
                })
                
            # Signal states
            for signal_id, sig_data in snapshot["signals"].items():
                # Convert enum values to strings for serialization
                clean_sig_data = {}
                for key, value in sig_data.items():
                    if hasattr(value, 'value'):  # Enum object
                        clean_sig_data[key] = value.value
                    else:
                        clean_sig_data[key] = value
                        
                signal_data.append({
                    "timestamp": timestamp,
                    "day": day_num,
                    "signal_id": signal_id,
                    **clean_sig_data
                })
                
            # Disturbances
            for dist_id, dist_data in snapshot["disturbances"].items():
                disturbance_data.append({
                    "timestamp": timestamp,
                    "day": day_num,
                    "disturbance_id": dist_id,
                    **dist_data
                })
                
            # KPI snapshots
            kpi_data.append({
                "timestamp": timestamp,
                "day": day_num,
                **snapshot["stats"]
            })
            
        # Save as parquet files for efficient processing
        if positions_data:
            pd.DataFrame(positions_data).to_parquet(
                day_dir / "train_positions.parquet",
                index=False
            )
            
        if platform_data:
            pd.DataFrame(platform_data).to_parquet(
                day_dir / "platform_occupancy.parquet",
                index=False
            )
            
        if signal_data:
            pd.DataFrame(signal_data).to_parquet(
                day_dir / "signal_states.parquet",
                index=False
            )
            
        if disturbance_data:
            pd.DataFrame(disturbance_data).to_parquet(
                day_dir / "disturbances.parquet",
                index=False
            )
            
        if kpi_data:
            pd.DataFrame(kpi_data).to_parquet(
                day_dir / "kpis.parquet",
                index=False
            )
            
    def create_consolidated_datasets(self) -> Dict[str, str]:
        """Consolidate daily files into training datasets"""
        
        print("\\nConsolidating datasets for ML training...")
        
        # Collect all daily files
        all_positions = []
        all_platforms = []
        all_signals = []
        all_disturbances = []
        all_kpis = []
        
        day_dirs = [d for d in self.output_dir.iterdir() if d.is_dir() and d.name.startswith("day_")]
        
        for day_dir in tqdm(day_dirs, desc="Consolidating"):
            # Read each data type
            for file_name, data_list in [
                ("train_positions.parquet", all_positions),
                ("platform_occupancy.parquet", all_platforms),
                ("signal_states.parquet", all_signals),
                ("disturbances.parquet", all_disturbances),
                ("kpis.parquet", all_kpis)
            ]:
                file_path = day_dir / file_name
                if file_path.exists():
                    df = pd.read_parquet(file_path)
                    data_list.append(df)
                    
        # Combine and save consolidated datasets
        datasets_created = {}
        
        if all_positions:
            consolidated_positions = pd.concat(all_positions, ignore_index=True)
            output_file = self.output_dir / "consolidated_train_positions.parquet"
            consolidated_positions.to_parquet(output_file, index=False)
            datasets_created["positions"] = str(output_file)
            print(f"Train positions: {len(consolidated_positions):,} records")
            
        if all_platforms:
            consolidated_platforms = pd.concat(all_platforms, ignore_index=True)
            output_file = self.output_dir / "consolidated_platform_occupancy.parquet"
            consolidated_platforms.to_parquet(output_file, index=False)
            datasets_created["platforms"] = str(output_file)
            print(f"Platform occupancy: {len(consolidated_platforms):,} records")
            
        if all_signals:
            consolidated_signals = pd.concat(all_signals, ignore_index=True)
            output_file = self.output_dir / "consolidated_signal_states.parquet"
            consolidated_signals.to_parquet(output_file, index=False)
            datasets_created["signals"] = str(output_file)
            print(f"Signal states: {len(consolidated_signals):,} records")
            
        if all_disturbances:
            consolidated_disturbances = pd.concat(all_disturbances, ignore_index=True)
            output_file = self.output_dir / "consolidated_disturbances.parquet"
            consolidated_disturbances.to_parquet(output_file, index=False)
            datasets_created["disturbances"] = str(output_file)
            print(f"Disturbances: {len(consolidated_disturbances):,} records")
            
        if all_kpis:
            consolidated_kpis = pd.concat(all_kpis, ignore_index=True)
            output_file = self.output_dir / "consolidated_kpis.parquet"
            consolidated_kpis.to_parquet(output_file, index=False)
            datasets_created["kpis"] = str(output_file)
            print(f"KPI snapshots: {len(consolidated_kpis):,} records")
            
        return datasets_created
        
    def generate_data_quality_report(self) -> Dict[str, Any]:
        """Generate data quality and distribution report"""
        
        print("\\nGenerating data quality report...")
        
        report = {
            "generation_timestamp": datetime.now().isoformat(),
            "datasets": {},
            "quality_checks": {},
            "distributions": {}
        }
        
        # Check consolidated datasets
        dataset_files = {
            "positions": "consolidated_train_positions.parquet",
            "platforms": "consolidated_platform_occupancy.parquet", 
            "signals": "consolidated_signal_states.parquet",
            "disturbances": "consolidated_disturbances.parquet",
            "kpis": "consolidated_kpis.parquet"
        }
        
        for dataset_name, filename in dataset_files.items():
            file_path = self.output_dir / filename
            if file_path.exists():
                df = pd.read_parquet(file_path)
                
                report["datasets"][dataset_name] = {
                    "total_records": len(df),
                    "columns": list(df.columns),
                    "date_range": {
                        "start": df["timestamp"].min() if "timestamp" in df.columns else None,
                        "end": df["timestamp"].max() if "timestamp" in df.columns else None
                    },
                    "memory_usage_mb": round(df.memory_usage(deep=True).sum() / (1024*1024), 2)
                }
                
                # Data quality checks
                if dataset_name == "positions":
                    report["quality_checks"]["positions"] = {
                        "null_train_ids": df["train_id"].isnull().sum(),
                        "negative_speeds": (df["speed_kmh"] < 0).sum(),
                        "unrealistic_delays": (df["delay_min"] > 180).sum(),  # > 3 hours
                        "unique_trains": df["train_id"].nunique(),
                        "train_types": df["train_id"].str[0].value_counts().to_dict()
                    }
                    
                elif dataset_name == "disturbances":
                    report["distributions"]["disturbances"] = {
                        "by_type": df["type"].value_counts().to_dict(),
                        "by_severity": df["severity"].value_counts().to_dict(),
                        "avg_duration_min": df["estimated_duration_min"].mean()
                    }
                    
        # Save report
        with open(self.output_dir / "data_quality_report.json", 'w') as f:
            json.dump(report, f, indent=2, default=str)
            
        print(f"Data quality report saved to: {self.output_dir / 'data_quality_report.json'}")
        return report


def main():
    """Main entry point for data generation"""
    
    parser = argparse.ArgumentParser(description="Generate synthetic railway operations data")
    parser.add_argument("--start-date", default="2025-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--months", type=int, default=6, help="Number of months to generate")
    parser.add_argument("--time-step", type=int, default=10, help="Time step in seconds")
    parser.add_argument("--output-dir", default="backend/data/synth", help="Output directory")
    parser.add_argument("--topology", default="railops/backend/data/topology.json", help="Topology file")
    
    args = parser.parse_args()
    
    # Validate inputs
    try:
        datetime.strptime(args.start_date, "%Y-%m-%d")
    except ValueError:
        print("Error: Invalid start date format. Use YYYY-MM-DD")
        return
        
    if not os.path.exists(args.topology):
        print(f"Error: Topology file not found: {args.topology}")
        return
        
    # Generate data
    generator = SyntheticDataGenerator(args.topology, args.output_dir)
    
    print(f"Starting synthetic data generation...")
    print(f"Configuration:")
    print(f"  Start date: {args.start_date}")
    print(f"  Duration: {args.months} months")
    print(f"  Time step: {args.time_step} seconds")
    print(f"  Output: {args.output_dir}")
    
    # Generate multi-month data
    summary = generator.generate_multi_month_data(
        args.start_date, 
        args.months, 
        args.time_step
    )
    
    # Consolidate datasets
    datasets = generator.create_consolidated_datasets()
    
    # Generate quality report
    quality_report = generator.generate_data_quality_report()
    
    print(f"\\n{'='*50}")
    print("GENERATION COMPLETE")
    print(f"{'='*50}")
    print(f"Total trains simulated: {summary['total_trains']:,}")
    print(f"Total days: {summary['total_days']}")
    print(f"Datasets created: {len(datasets)}")
    print(f"\\nDataset files:")
    for name, path in datasets.items():
        print(f"  {name}: {path}")
        
    print(f"\\nQuality report: {args.output_dir}/data_quality_report.json")
    print(f"Summary stats: {args.output_dir}/summary_stats.json")


if __name__ == "__main__":
    main()