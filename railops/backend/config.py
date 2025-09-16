# Default configuration for Indian Railway Operations
DEFAULTS = {
    # Train types and priorities
    "TRAIN_TYPES": {
        "EXPRESS": {"priority": 1, "avg_speed_kmh": 85, "dwell_time_sec": 120},
        "PASSENGER": {"priority": 2, "avg_speed_kmh": 55, "dwell_time_sec": 180},
        "FREIGHT": {"priority": 3, "avg_speed_kmh": 45, "dwell_time_sec": 300},
        "EMU": {"priority": 1, "avg_speed_kmh": 70, "dwell_time_sec": 90},
        "MEMU": {"priority": 2, "avg_speed_kmh": 65, "dwell_time_sec": 100}
    },
    
    # Safety parameters
    "SAFETY": {
        "min_headway_sec": 180,
        "headway_buffer_sec": 30,
        "signal_clearing_time_sec": 45,
        "emergency_brake_distance_m": 1200
    },
    
    # Platform specifications
    "PLATFORMS": {
        "lengths_m": [200, 350, 400, 500, 650],  # Common Indian platform lengths
        "max_utilization_pct": 85
    },
    
    # Operational windows
    "OPERATIONS": {
        "peak_hours": [(6, 10), (17, 21)],  # Morning and evening peak
        "maintenance_window": (23, 5),      # Night maintenance window
        "freight_priority_hours": (22, 6)   # Off-peak freight movement
    },
    
    # KPI targets
    "TARGETS": {
        "on_time_pct": 95.0,
        "avg_delay_min": 3.0,
        "utilization_pct": 75.0,
        "throughput_trains_per_hour": 12
    },
    
    # Simulation parameters
    "SIMULATION": {
        "time_step_sec": 10,
        "horizon_hours": 2,
        "monte_carlo_runs": 100,
        "confidence_threshold": 0.8
    }
}

# Feature engineering configuration
FEATURE_CONFIG = {
    "ETA_FEATURES": [
        "distance_to_checkpoint_km",
        "current_speed_kmh", 
        "scheduled_speed_kmh",
        "time_since_last_checkpoint_min",
        "train_type_encoded",
        "priority_level",
        "current_delay_min",
        "weather_impact_factor",
        "track_gradient_pct",
        "congestion_ahead_count",
        "day_of_week",
        "hour_of_day",
        "is_peak_hour",
        "season_encoded"
    ],
    
    "CONFLICT_FEATURES": [
        "overlap_duration_sec",
        "relative_speed_diff_kmh",
        "distance_to_junction_km",
        "priority_diff",
        "current_delays_sum_min",
        "headway_available_sec",
        "alternative_routes_count",
        "peak_hour_factor",
        "historical_conflict_rate",
        "signal_status_encoded",
        "weather_severity",
        "maintenance_nearby_flag"
    ]
}

# Model parameters
MODEL_CONFIG = {
    "ETA_LGBM": {
        "num_leaves": 64,
        "n_estimators": 300,
        "learning_rate": 0.1,
        "max_depth": 8,
        "min_child_samples": 20,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42
    },
    
    "CONFLICT_XGB": {
        "max_depth": 6,
        "n_estimators": 200,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "scale_pos_weight": 3,  # Handle class imbalance
        "random_state": 42
    }
}