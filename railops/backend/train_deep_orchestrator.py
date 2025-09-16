"""
Deep Learning Training Orchestrator
Comprehensive training pipeline for all advanced neural network models
"""

import os
import sys
import json
import time
import logging
import warnings
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# Try importing deep learning modules
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("PyTorch not available. Install with: pip install torch torchvision")

# Import configuration
from deep_learning_config import (
    DEEP_ETA_MODELS, DEEP_CONFLICT_MODELS, ENSEMBLE_CONFIG,
    TRAINING_CONFIG, HARDWARE_CONFIG, EVALUATION_CONFIG
)

# Import existing components
from topology import MumbaiRailwayNetwork
from twin import DigitalTwin
from build_features import build_eta_features, build_conflict_features
from registry import ModelRegistry

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('deep_learning_training.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

warnings.filterwarnings('ignore', category=FutureWarning)


class DeepLearningOrchestrator:
    """Orchestrates training of all deep learning models"""
    
    def __init__(self, data_dir: str = "data", models_dir: str = "models"):
        self.data_dir = Path(data_dir)
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(exist_ok=True)
        
        # Initialize components
        self.network = MumbaiRailwayNetwork()
        self.digital_twin = DigitalTwin(self.network)
        self.registry = ModelRegistry(str(self.models_dir))
        
        # Setup device
        self.device = self._setup_device()
        
        # Training history
        self.training_history = {}
        
        logger.info(f"Deep Learning Orchestrator initialized")
        logger.info(f"Device: {self.device}")
        logger.info(f"PyTorch available: {TORCH_AVAILABLE}")
    
    def _setup_device(self) -> str:
        """Setup computation device"""
        if not TORCH_AVAILABLE:
            return "cpu"
        
        device_config = HARDWARE_CONFIG.get("device", "auto")
        
        if device_config == "auto":
            if torch.cuda.is_available():
                device = f"cuda:{torch.cuda.current_device()}"
                logger.info(f"CUDA available: {torch.cuda.get_device_name()}")
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                device = "mps"
                logger.info("Apple MPS available")
            else:
                device = "cpu"
                logger.info("Using CPU")
        else:
            device = device_config
        
        return device
    
    def check_gpu_availability(self) -> Dict[str, Any]:
        """Check GPU availability and specifications"""
        gpu_info = {
            "torch_available": TORCH_AVAILABLE,
            "cuda_available": False,
            "mps_available": False,
            "device_count": 0,
            "current_device": "cpu",
            "memory_info": {}
        }
        
        if TORCH_AVAILABLE:
            gpu_info["cuda_available"] = torch.cuda.is_available()
            if torch.cuda.is_available():
                gpu_info["device_count"] = torch.cuda.device_count()
                gpu_info["current_device"] = f"cuda:{torch.cuda.current_device()}"
                gpu_info["device_name"] = torch.cuda.get_device_name()
                gpu_info["memory_info"] = {
                    "allocated": torch.cuda.memory_allocated(),
                    "reserved": torch.cuda.memory_reserved(),
                    "max_memory": torch.cuda.max_memory_allocated()
                }
            
            if hasattr(torch.backends, 'mps'):
                gpu_info["mps_available"] = torch.backends.mps.is_available()
        
        return gpu_info
    
    def load_training_data(self, task: str = "both") -> Dict[str, pd.DataFrame]:
        """Load training data for specified task"""
        logger.info(f"Loading training data for task: {task}")
        
        # Load synthetic data
        data_files = {
            "trains": self.data_dir / "synthetic_trains.parquet",
            "positions": self.data_dir / "synthetic_positions.parquet",
            "events": self.data_dir / "synthetic_events.parquet"
        }
        
        data = {}
        for key, file_path in data_files.items():
            if file_path.exists():
                data[key] = pd.read_parquet(file_path)
                logger.info(f"Loaded {key}: {len(data[key]):,} records")
            else:
                logger.warning(f"Data file not found: {file_path}")
        
        return data
    
    def prepare_deep_learning_features(self, data: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
        """Prepare features for deep learning models"""
        logger.info("Preparing deep learning features")
        
        features = {}
        
        # ETA features
        if "eta" in self.target_tasks:
            eta_features = build_eta_features(
                data["trains"], data["positions"], 
                self.network, include_sequences=True
            )
            features["eta"] = eta_features
            logger.info(f"ETA features prepared: {eta_features['X'].shape}")
        
        # Conflict features
        if "conflict" in self.target_tasks:
            conflict_features = build_conflict_features(
                data["trains"], data["positions"], data["events"],
                self.network, include_spatial=True
            )
            features["conflict"] = conflict_features
            logger.info(f"Conflict features prepared: {conflict_features['X'].shape}")
        
        return features
    
    def train_eta_models(self, features: Dict[str, Any]) -> Dict[str, Any]:
        """Train all ETA prediction models"""
        if not TORCH_AVAILABLE:
            logger.error("PyTorch not available for deep learning models")
            return {}
        
        logger.info("Training ETA deep learning models")
        
        # Import ETA models
        from train_deep_eta import LSTMETAModel, TransformerETAModel, CNNLSTMETAModel
        from train_deep_eta import prepare_sequence_data, train_model, evaluate_model
        
        eta_features = features["eta"]
        X, y = eta_features["X"], eta_features["y"]
        
        # Prepare sequence data
        X_seq, y_seq = prepare_sequence_data(X, y, sequence_length=10)
        
        results = {}
        
        # Train LSTM model
        try:
            logger.info("Training LSTM ETA model")
            lstm_config = DEEP_ETA_MODELS["LSTM"]
            
            model = LSTMETAModel(
                input_size=X_seq.shape[-1],
                **lstm_config["model_params"]
            ).to(self.device)
            
            train_results = train_model(
                model, X_seq, y_seq, 
                config=lstm_config["training_params"],
                device=self.device
            )
            
            # Save model
            model_path = self.models_dir / "lstm_eta_model.pth"
            torch.save(model.state_dict(), model_path)
            
            results["lstm"] = {
                "model_path": str(model_path),
                "performance": train_results,
                "config": lstm_config
            }
            
            logger.info(f"LSTM ETA model trained - MAE: {train_results.get('val_mae', 'N/A'):.4f}")
            
        except Exception as e:
            logger.error(f"Error training LSTM ETA model: {e}")
        
        # Train Transformer model
        try:
            logger.info("Training Transformer ETA model")
            transformer_config = DEEP_ETA_MODELS["TRANSFORMER"]
            
            model = TransformerETAModel(
                input_size=X_seq.shape[-1],
                **transformer_config["model_params"]
            ).to(self.device)
            
            train_results = train_model(
                model, X_seq, y_seq,
                config=transformer_config["training_params"],
                device=self.device
            )
            
            # Save model
            model_path = self.models_dir / "transformer_eta_model.pth"
            torch.save(model.state_dict(), model_path)
            
            results["transformer"] = {
                "model_path": str(model_path),
                "performance": train_results,
                "config": transformer_config
            }
            
            logger.info(f"Transformer ETA model trained - MAE: {train_results.get('val_mae', 'N/A'):.4f}")
            
        except Exception as e:
            logger.error(f"Error training Transformer ETA model: {e}")
        
        # Train CNN-LSTM model
        try:
            logger.info("Training CNN-LSTM ETA model")
            cnn_lstm_config = DEEP_ETA_MODELS["CNN_LSTM"]
            
            model = CNNLSTMETAModel(
                input_size=X_seq.shape[-1],
                **cnn_lstm_config["model_params"]
            ).to(self.device)
            
            train_results = train_model(
                model, X_seq, y_seq,
                config=cnn_lstm_config["training_params"],
                device=self.device
            )
            
            # Save model
            model_path = self.models_dir / "cnn_lstm_eta_model.pth"
            torch.save(model.state_dict(), model_path)
            
            results["cnn_lstm"] = {
                "model_path": str(model_path),
                "performance": train_results,
                "config": cnn_lstm_config
            }
            
            logger.info(f"CNN-LSTM ETA model trained - MAE: {train_results.get('val_mae', 'N/A'):.4f}")
            
        except Exception as e:
            logger.error(f"Error training CNN-LSTM ETA model: {e}")
        
        return results
    
    def train_conflict_models(self, features: Dict[str, Any]) -> Dict[str, Any]:
        """Train all conflict detection models"""
        if not TORCH_AVAILABLE:
            logger.error("PyTorch not available for deep learning models")
            return {}
        
        logger.info("Training conflict detection deep learning models")
        
        # Import conflict models
        from train_deep_conflict import (
            MultiHeadAttentionConflictModel, GraphNeuralNetworkModel, 
            MultiTaskConflictModel, SpatialTemporalCNNModel
        )
        from train_deep_conflict import prepare_attention_data, train_conflict_model
        
        conflict_features = features["conflict"]
        X, y = conflict_features["X"], conflict_features["y"]
        
        results = {}
        
        # Train Multi-Head Attention model
        try:
            logger.info("Training Multi-Head Attention conflict model")
            attention_config = DEEP_CONFLICT_MODELS["ATTENTION"]
            
            # Prepare sequence data for attention
            X_seq, y_seq = prepare_attention_data(X, y, sequence_length=10)
            
            model = MultiHeadAttentionConflictModel(
                input_size=X_seq.shape[-1],
                **attention_config["model_params"]
            ).to(self.device)
            
            train_results = train_conflict_model(
                model, X_seq, y_seq,
                config=attention_config["training_params"],
                device=self.device
            )
            
            # Save model
            model_path = self.models_dir / "attention_conflict_model.pth"
            torch.save(model.state_dict(), model_path)
            
            results["attention"] = {
                "model_path": str(model_path),
                "performance": train_results,
                "config": attention_config
            }
            
            logger.info(f"Attention conflict model trained - F1: {train_results.get('val_f1', 'N/A'):.4f}")
            
        except Exception as e:
            logger.error(f"Error training Attention conflict model: {e}")
        
        # Train Multi-Task model
        try:
            logger.info("Training Multi-Task conflict model")
            multitask_config = DEEP_CONFLICT_MODELS["MULTITASK"]
            
            model = MultiTaskConflictModel(
                input_size=X.shape[1],
                **multitask_config["model_params"]
            ).to(self.device)
            
            train_results = train_conflict_model(
                model, X, y,
                config=multitask_config["training_params"],
                device=self.device
            )
            
            # Save model
            model_path = self.models_dir / "multitask_conflict_model.pth"
            torch.save(model.state_dict(), model_path)
            
            results["multitask"] = {
                "model_path": str(model_path),
                "performance": train_results,
                "config": multitask_config
            }
            
            logger.info(f"Multi-Task conflict model trained - F1: {train_results.get('val_f1', 'N/A'):.4f}")
            
        except Exception as e:
            logger.error(f"Error training Multi-Task conflict model: {e}")
        
        return results
    
    def train_ensemble_models(self, eta_results: Dict[str, Any], conflict_results: Dict[str, Any]) -> Dict[str, Any]:
        """Train ensemble models combining traditional ML and deep learning"""
        logger.info("Training ensemble models")
        
        # Import ensemble framework
        from train_ensemble import ETAEnsemble, ConflictEnsemble, HybridEnsembleFramework
        
        results = {}
        
        # ETA Ensemble
        try:
            logger.info("Training ETA ensemble")
            eta_ensemble = ETAEnsemble()
            
            # Load traditional ML models
            traditional_models = self.registry.load_models_for_task("eta")
            
            # Combine with deep learning models
            ensemble_results = eta_ensemble.train_voting_ensemble(
                traditional_models=traditional_models,
                deep_learning_results=eta_results
            )
            
            results["eta_ensemble"] = ensemble_results
            logger.info("ETA ensemble trained successfully")
            
        except Exception as e:
            logger.error(f"Error training ETA ensemble: {e}")
        
        # Conflict Ensemble
        try:
            logger.info("Training conflict ensemble")
            conflict_ensemble = ConflictEnsemble()
            
            # Load traditional ML models
            traditional_models = self.registry.load_models_for_task("conflict")
            
            # Combine with deep learning models
            ensemble_results = conflict_ensemble.train_voting_ensemble(
                traditional_models=traditional_models,
                deep_learning_results=conflict_results
            )
            
            results["conflict_ensemble"] = ensemble_results
            logger.info("Conflict ensemble trained successfully")
            
        except Exception as e:
            logger.error(f"Error training conflict ensemble: {e}")
        
        return results
    
    def evaluate_all_models(self, features: Dict[str, Any]) -> Dict[str, Any]:
        """Comprehensive evaluation of all models"""
        logger.info("Evaluating all models")
        
        evaluation_results = {
            "timestamp": datetime.now().isoformat(),
            "models": {},
            "comparisons": {},
            "recommendations": {}
        }
        
        # Evaluate traditional ML models
        traditional_models = self.registry.list_models()
        for model_info in traditional_models:
            try:
                model = self.registry.load_model(model_info["name"], model_info["version"])
                # Add evaluation logic here
                pass
            except Exception as e:
                logger.error(f"Error evaluating {model_info['name']}: {e}")
        
        # Add deep learning model evaluation
        # Add ensemble model evaluation
        
        return evaluation_results
    
    def generate_training_report(self) -> str:
        """Generate comprehensive training report"""
        logger.info("Generating training report")
        
        report = {
            "timestamp": datetime.now().isoformat(),
            "system_info": {
                "device": self.device,
                "pytorch_available": TORCH_AVAILABLE,
                "gpu_info": self.check_gpu_availability()
            },
            "training_history": self.training_history,
            "model_registry": self.registry.list_models(),
            "recommendations": self._generate_recommendations()
        }
        
        # Save report
        report_path = self.models_dir / f"training_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        logger.info(f"Training report saved: {report_path}")
        return str(report_path)
    
    def _generate_recommendations(self) -> List[str]:
        """Generate model recommendations based on performance"""
        recommendations = []
        
        if not TORCH_AVAILABLE:
            recommendations.append("Install PyTorch for deep learning models: pip install torch torchvision")
        
        if self.device == "cpu":
            recommendations.append("Consider using GPU for faster training of deep learning models")
        
        # Add more intelligent recommendations based on performance metrics
        recommendations.append("Compare traditional ML vs deep learning performance for your specific use case")
        recommendations.append("Consider ensemble methods for improved performance")
        
        return recommendations
    
    def run_full_training_pipeline(self, tasks: List[str] = ["eta", "conflict"]) -> Dict[str, Any]:
        """Run the complete deep learning training pipeline"""
        logger.info("Starting full deep learning training pipeline")
        
        self.target_tasks = tasks
        start_time = time.time()
        
        try:
            # Load data
            data = self.load_training_data()
            if not data:
                raise ValueError("No training data available")
            
            # Prepare features
            features = self.prepare_deep_learning_features(data)
            
            # Train models
            results = {}
            
            if "eta" in tasks:
                eta_results = self.train_eta_models(features)
                results["eta_models"] = eta_results
            
            if "conflict" in tasks:
                conflict_results = self.train_conflict_models(features)
                results["conflict_models"] = conflict_results
            
            # Train ensembles
            if "eta" in tasks and "conflict" in tasks:
                ensemble_results = self.train_ensemble_models(
                    eta_results, conflict_results
                )
                results["ensemble_models"] = ensemble_results
            
            # Evaluate all models
            evaluation_results = self.evaluate_all_models(features)
            results["evaluation"] = evaluation_results
            
            # Generate report
            report_path = self.generate_training_report()
            results["report_path"] = report_path
            
            training_time = time.time() - start_time
            results["training_time_seconds"] = training_time
            
            logger.info(f"Full training pipeline completed in {training_time:.2f} seconds")
            return results
            
        except Exception as e:
            logger.error(f"Error in training pipeline: {e}")
            raise


def main():
    """Main training function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Deep Learning Training Orchestrator")
    parser.add_argument("--tasks", nargs="+", default=["eta", "conflict"],
                       choices=["eta", "conflict"], help="Tasks to train")
    parser.add_argument("--data-dir", default="data", help="Data directory")
    parser.add_argument("--models-dir", default="models", help="Models directory")
    parser.add_argument("--gpu-check", action="store_true", help="Check GPU availability")
    
    args = parser.parse_args()
    
    # Initialize orchestrator
    orchestrator = DeepLearningOrchestrator(
        data_dir=args.data_dir,
        models_dir=args.models_dir
    )
    
    if args.gpu_check:
        gpu_info = orchestrator.check_gpu_availability()
        print("GPU Availability Check:")
        for key, value in gpu_info.items():
            print(f"  {key}: {value}")
        return
    
    # Run training pipeline
    try:
        results = orchestrator.run_full_training_pipeline(args.tasks)
        print(f"\nTraining completed successfully!")
        print(f"Results saved in: {results.get('report_path', 'N/A')}")
        
    except Exception as e:
        print(f"Training failed: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())