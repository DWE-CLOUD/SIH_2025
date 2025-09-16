"""
Deep Learning Model Configuration
Hyperparameters and settings for advanced neural network models
"""

# Deep Learning ETA Models Configuration
DEEP_ETA_MODELS = {
    "LSTM": {
        "model_params": {
            "hidden_size": 128,
            "num_layers": 2,
            "dropout": 0.2,
            "bidirectional": True
        },
        "training_params": {
            "epochs": 100,
            "batch_size": 64,
            "learning_rate": 0.001,
            "sequence_length": 10,
            "weight_decay": 1e-5
        },
        "data_params": {
            "scaler_type": "StandardScaler",
            "sequence_based": True,
            "train_test_split": 0.8
        }
    },
    
    "TRANSFORMER": {
        "model_params": {
            "d_model": 128,
            "nhead": 8,
            "num_layers": 4,
            "dropout": 0.1,
            "dim_feedforward": 512
        },
        "training_params": {
            "epochs": 100,
            "batch_size": 32,
            "learning_rate": 0.0001,
            "sequence_length": 15,
            "weight_decay": 1e-5,
            "warmup_steps": 1000
        },
        "data_params": {
            "scaler_type": "StandardScaler", 
            "sequence_based": True,
            "train_test_split": 0.8
        }
    },
    
    "CNN_LSTM": {
        "model_params": {
            "cnn_channels": [32, 64, 128],
            "lstm_hidden": 128,
            "dropout": 0.2,
            "kernel_size": 3
        },
        "training_params": {
            "epochs": 80,
            "batch_size": 48,
            "learning_rate": 0.001,
            "sequence_length": 12,
            "weight_decay": 1e-5
        },
        "data_params": {
            "scaler_type": "MinMaxScaler",
            "sequence_based": True,
            "train_test_split": 0.8
        }
    }
}

# Deep Learning Conflict Detection Models Configuration
DEEP_CONFLICT_MODELS = {
    "ATTENTION": {
        "model_params": {
            "d_model": 128,
            "num_heads": 8,
            "num_layers": 4,
            "dropout": 0.1,
            "dim_feedforward": 512
        },
        "training_params": {
            "epochs": 100,
            "batch_size": 32,
            "learning_rate": 0.001,
            "sequence_length": 10,
            "weight_decay": 1e-5,
            "class_weights": [1.0, 10.0]  # Higher weight for conflicts
        },
        "data_params": {
            "scaler_type": "StandardScaler",
            "sequence_based": True,
            "train_test_split": 0.8,
            "stratify": True
        }
    },
    
    "GNN": {
        "model_params": {
            "hidden_size": 128,
            "num_layers": 3,
            "dropout": 0.2,
            "attention_heads": 4,
            "graph_conv_type": "GCN"  # GCN, GAT, GraphSAGE
        },
        "training_params": {
            "epochs": 80,
            "batch_size": 16,  # Smaller for graph data
            "learning_rate": 0.001,
            "weight_decay": 1e-4,
            "class_weights": [1.0, 15.0]
        },
        "data_params": {
            "scaler_type": "StandardScaler",
            "graph_based": True,
            "train_test_split": 0.8,
            "stratify": True,
            "edge_threshold": 0.5  # For creating graph edges
        }
    },
    
    "MULTITASK": {
        "model_params": {
            "hidden_size": 128,
            "dropout": 0.2,
            "shared_layers": 2,
            "task_specific_layers": 2
        },
        "training_params": {
            "epochs": 100,
            "batch_size": 64,
            "learning_rate": 0.001,
            "weight_decay": 1e-5,
            "task_weights": {
                "conflict": 1.0,
                "severity": 0.5,
                "time_to_conflict": 0.3
            }
        },
        "data_params": {
            "scaler_type": "StandardScaler",
            "multi_target": True,
            "train_test_split": 0.8,
            "stratify": True
        }
    },
    
    "SPATIAL_TEMPORAL": {
        "model_params": {
            "spatial_channels": [32, 64],
            "temporal_channels": [128, 256], 
            "spatial_kernel": 3,
            "temporal_kernel": 3,
            "dropout": 0.2
        },
        "training_params": {
            "epochs": 80,
            "batch_size": 24,
            "learning_rate": 0.0005,
            "weight_decay": 1e-5,
            "class_weights": [1.0, 12.0]
        },
        "data_params": {
            "scaler_type": "MinMaxScaler",
            "spatial_temporal": True,
            "train_test_split": 0.8,
            "stratify": True,
            "grid_size": 10  # For spatial representation
        }
    }
}

# Ensemble Configuration
ENSEMBLE_CONFIG = {
    "ETA_ENSEMBLE": {
        "voting": {
            "models": ["lgb", "xgb", "lstm"],
            "weights": "uniform"  # or specific weights
        },
        "stacking": {
            "base_models": ["lgb", "xgb", "lstm", "transformer"],
            "meta_model": "LinearRegression",
            "cv_folds": 5
        },
        "weighted": {
            "models": ["lgb", "xgb", "lstm"],
            "optimization_metric": "mae",
            "weight_bounds": (0.1, 0.9)
        }
    },
    
    "CONFLICT_ENSEMBLE": {
        "voting": {
            "models": ["xgb", "lgb", "attention"],
            "voting_type": "soft"  # Use probabilities
        },
        "stacking": {
            "base_models": ["xgb", "lgb", "attention", "multitask"],
            "meta_model": "LogisticRegression",
            "cv_folds": 5
        },
        "weighted": {
            "models": ["xgb", "attention", "multitask"],
            "optimization_metric": "f1",
            "weight_bounds": (0.1, 0.9)
        }
    }
}

# Training Optimization Configuration
TRAINING_CONFIG = {
    "early_stopping": {
        "patience": 20,
        "min_delta": 1e-4,
        "restore_best_weights": True
    },
    
    "learning_rate_scheduling": {
        "type": "ReduceLROnPlateau",  # StepLR, CosineAnnealingLR, etc.
        "patience": 10,
        "factor": 0.5,
        "min_lr": 1e-6
    },
    
    "gradient_clipping": {
        "enabled": True,
        "max_norm": 1.0
    },
    
    "regularization": {
        "dropout": 0.2,
        "weight_decay": 1e-5,
        "batch_norm": True
    },
    
    "data_augmentation": {
        "noise_injection": {
            "enabled": True,
            "noise_level": 0.01
        },
        "sequence_jittering": {
            "enabled": True,
            "jitter_amount": 0.1
        }
    }
}

# Hardware Configuration
HARDWARE_CONFIG = {
    "device": "auto",  # auto, cpu, cuda, mps
    "mixed_precision": {
        "enabled": True,
        "loss_scale": "dynamic"
    },
    "distributed_training": {
        "enabled": False,
        "backend": "nccl"
    },
    "memory_optimization": {
        "gradient_checkpointing": False,
        "accumulate_gradients": 1
    }
}

# Hyperparameter Search Configuration
HYPERPARAMETER_SEARCH = {
    "enabled": False,
    "method": "optuna",  # optuna, hyperopt, random, grid
    "n_trials": 100,
    "pruning": True,
    
    "search_spaces": {
        "lstm_eta": {
            "hidden_size": [64, 128, 256],
            "num_layers": [1, 2, 3, 4],
            "dropout": [0.1, 0.2, 0.3, 0.4],
            "learning_rate": [1e-4, 1e-3, 1e-2],
            "batch_size": [16, 32, 64, 128]
        },
        
        "attention_conflict": {
            "d_model": [64, 128, 256],
            "num_heads": [4, 8, 12, 16],
            "num_layers": [2, 4, 6, 8],
            "dropout": [0.05, 0.1, 0.15, 0.2],
            "learning_rate": [5e-5, 1e-4, 5e-4, 1e-3]
        }
    }
}

# Model Evaluation Configuration
EVALUATION_CONFIG = {
    "cross_validation": {
        "enabled": True,
        "cv_type": "TimeSeriesSplit",  # For temporal data
        "n_splits": 5,
        "test_size": 0.2
    },
    
    "metrics": {
        "eta_models": ["mae", "rmse", "mape", "r2"],
        "conflict_models": ["accuracy", "precision", "recall", "f1", "auc", "pr_auc"]
    },
    
    "visualization": {
        "training_curves": True,
        "feature_importance": True,
        "prediction_plots": True,
        "confusion_matrix": True,
        "roc_curve": True
    },
    
    "model_interpretability": {
        "enabled": True,
        "methods": ["shap", "lime", "attention_weights"],
        "sample_size": 1000
    }
}

# Export Configuration for Production
PRODUCTION_CONFIG = {
    "model_optimization": {
        "quantization": {
            "enabled": False,
            "bits": 8
        },
        "pruning": {
            "enabled": False,
            "sparsity": 0.5
        },
        "knowledge_distillation": {
            "enabled": False,
            "temperature": 3.0
        }
    },
    
    "inference_optimization": {
        "batch_inference": True,
        "max_batch_size": 1000,
        "torch_script": False,
        "onnx_export": False
    },
    
    "monitoring": {
        "model_drift_detection": True,
        "performance_degradation_threshold": 0.1,
        "prediction_confidence_threshold": 0.8
    }
}

# Feature Engineering for Deep Learning
DEEP_LEARNING_FEATURES = {
    "ETA_FEATURES": [
        # Temporal features
        "hour_of_day", "day_of_week", "month_of_year", "is_peak_hour", "is_weekend",
        
        # Train state features
        "current_speed_kmh", "position_in_block_km", "distance_to_checkpoint_km",
        "passenger_count", "consist_length_m",
        
        # Network features
        "block_length_km", "speed_limit_kmh", "track_gradient_pct",
        "is_electrified", "track_type_encoded",
        
        # Historical features
        "avg_speed_last_3_positions", "speed_trend", "time_since_last_checkpoint_min",
        
        # Environmental features
        "weather_impact_factor", "season_encoded", "is_monsoon",
        
        # Network topology features
        "distance_from_origin_km", "is_near_junction", "blocks_to_major_station",
        
        # Sequence-specific features (for RNNs/Transformers)
        "sequence_position", "time_delta", "speed_change_rate"
    ],
    
    "CONFLICT_FEATURES": [
        # Multi-train interaction features
        "relative_distance", "relative_speed", "approach_angle",
        "time_to_potential_conflict", "conflict_severity_score",
        
        # Signal and control features
        "signal_state", "signal_change_frequency", "control_system_active",
        
        # Network congestion features
        "block_occupancy_rate", "platform_congestion_level", "junction_traffic_density",
        
        # Historical conflict patterns
        "historical_conflict_rate", "time_since_last_conflict", "conflict_pattern_match",
        
        # Spatial features (for GNNs)
        "node_degree", "centrality_score", "shortest_path_length",
        
        # Temporal patterns
        "peak_hour_indicator", "seasonal_conflict_risk", "weather_conflict_multiplier"
    ]
}

# Model Comparison Framework
MODEL_COMPARISON = {
    "baseline_models": ["lgb", "xgb"],
    "deep_learning_models": ["lstm", "transformer", "attention", "gnn"],
    "ensemble_models": ["voting", "stacking", "weighted"],
    
    "comparison_metrics": {
        "eta": ["mae", "rmse", "mape", "training_time", "inference_time"],
        "conflict": ["f1", "auc", "precision", "recall", "training_time", "inference_time"]
    },
    
    "statistical_tests": {
        "enabled": True,
        "significance_level": 0.05,
        "tests": ["wilcoxon", "mcnemar"]
    }
}