"""
Model Registry - Loading and management of trained ML models
Provides versioned model loading, caching, and inference services
"""

import os
import json
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
import logging
from dataclasses import dataclass
import hashlib

import lightgbm as lgb
import xgboost as xgb

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ModelMetadata:
    """Model metadata structure"""
    model_type: str
    version: str
    trained_on: str
    features_used: List[str]
    performance_metrics: Dict[str, float]
    model_params: Dict[str, Any]
    file_path: str
    checksum: str


class ModelRegistry:
    """Registry for managing trained ML models"""
    
    def __init__(self, models_dir: str):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        
        # Model cache
        self._model_cache: Dict[str, Any] = {}
        self._metadata_cache: Dict[str, ModelMetadata] = {}
        
        # Load available models
        self._scan_models()
        
    def _scan_models(self) -> None:
        """Scan models directory and load metadata"""
        
        logger.info(f"Scanning models directory: {self.models_dir}")
        
        # Look for model files
        model_files = list(self.models_dir.glob("*.pkl")) + list(self.models_dir.glob("*.json"))
        
        for model_file in model_files:
            try:
                metadata_file = model_file.with_name(f"{model_file.stem}_metadata.json")
                
                if metadata_file.exists():
                    with open(metadata_file, 'r') as f:
                        metadata_dict = json.load(f)
                        
                    # Calculate file checksum
                    checksum = self._calculate_checksum(model_file)
                    
                    metadata = ModelMetadata(
                        model_type=metadata_dict.get('model_type', 'unknown'),
                        version=metadata_dict.get('version', '1.0'),
                        trained_on=metadata_dict.get('trained_on', ''),
                        features_used=metadata_dict.get('features_used', []),
                        performance_metrics=metadata_dict.get('training_history', {}).get('metrics', {}),
                        model_params=metadata_dict.get('model_params', {}),
                        file_path=str(model_file),
                        checksum=checksum
                    )
                    
                    model_key = model_file.stem
                    self._metadata_cache[model_key] = metadata
                    
                    logger.info(f"Registered model: {model_key} ({metadata.model_type})")
                    
            except Exception as e:
                logger.warning(f"Failed to load metadata for {model_file}: {e}")
                
        logger.info(f"Registered {len(self._metadata_cache)} models")
        
    def _calculate_checksum(self, file_path: Path) -> str:
        """Calculate MD5 checksum of model file"""
        
        hash_md5 = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
        
    def list_models(self) -> Dict[str, ModelMetadata]:
        """List all available models"""
        return self._metadata_cache.copy()
        
    def get_model_info(self, model_name: str) -> Optional[ModelMetadata]:
        """Get metadata for a specific model"""
        return self._metadata_cache.get(model_name)
        
    def load_model(self, model_name: str, force_reload: bool = False) -> Any:
        """Load a model into memory with caching"""
        
        if model_name not in self._metadata_cache:
            raise ValueError(f"Model '{model_name}' not found in registry")
            
        # Check cache first
        if not force_reload and model_name in self._model_cache:
            logger.debug(f"Using cached model: {model_name}")
            return self._model_cache[model_name]
            
        metadata = self._metadata_cache[model_name]
        model_path = Path(metadata.file_path)
        
        # Verify file exists and checksum matches
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
            
        current_checksum = self._calculate_checksum(model_path)
        if current_checksum != metadata.checksum:
            logger.warning(f"Model file checksum mismatch for {model_name}. Model may have been modified.")
            
        try:
            # Load model based on type
            if metadata.model_type == "LightGBM_ETA_Predictor":
                model = joblib.load(model_path)
            elif metadata.model_type == "XGBoost_Conflict_Detector":
                if model_path.suffix == '.json':
                    model = xgb.Booster()
                    model.load_model(str(model_path))
                else:
                    model = joblib.load(model_path)
            else:
                # Generic joblib loading
                model = joblib.load(model_path)
                
            # Cache the model
            self._model_cache[model_name] = model
            
            logger.info(f"Loaded model: {model_name} from {model_path}")
            return model
            
        except Exception as e:
            logger.error(f"Failed to load model {model_name}: {e}")
            raise
            
    def predict_eta(self, features: pd.DataFrame, model_name: str = "eta_lgbm") -> np.ndarray:
        """Predict ETA using the specified model"""
        
        model = self.load_model(model_name)
        metadata = self._metadata_cache[model_name]
        
        # Validate features
        expected_features = metadata.features_used
        available_features = [col for col in expected_features if col in features.columns]
        
        if len(available_features) != len(expected_features):
            missing_features = set(expected_features) - set(available_features)
            logger.warning(f"Missing features for ETA prediction: {missing_features}")
            
        # Use available features
        X = features[available_features].fillna(0)
        
        # Make predictions
        try:
            if hasattr(model, 'predict'):
                predictions = model.predict(X)
            else:
                # XGBoost Booster case
                dtest = xgb.DMatrix(X)
                predictions = model.predict(dtest)
                
            logger.debug(f"ETA predictions: {len(predictions)} samples")
            return predictions
            
        except Exception as e:
            logger.error(f"ETA prediction failed: {e}")
            raise
            
    def predict_conflicts(self, features: pd.DataFrame, 
                         model_name: str = "conflict_xgb",
                         threshold: float = None) -> Tuple[np.ndarray, np.ndarray]:
        """Predict conflicts using the specified model"""
        
        model = self.load_model(model_name)
        metadata = self._metadata_cache[model_name]
        
        # Get threshold from metadata if not provided
        if threshold is None:
            with open(str(Path(metadata.file_path).with_name(f"{model_name}_metadata.json")), 'r') as f:
                meta_dict = json.load(f)
                threshold = meta_dict.get('optimized_threshold', 0.5)
                
        # Validate features
        expected_features = metadata.features_used
        available_features = [col for col in expected_features if col in features.columns]
        
        if len(available_features) != len(expected_features):
            missing_features = set(expected_features) - set(available_features)
            logger.warning(f"Missing features for conflict prediction: {missing_features}")
            
        # Use available features
        X = features[available_features].fillna(0)
        
        # Make predictions
        try:
            if hasattr(model, 'predict_proba'):
                # Sklearn-style model
                probabilities = model.predict_proba(X)[:, 1]
            elif hasattr(model, 'predict'):
                # XGBoost Booster case - returns probabilities for binary classification
                dtest = xgb.DMatrix(X)
                probabilities = model.predict(dtest)
            else:
                raise ValueError(f"Unsupported model type for conflict prediction")
                
            # Convert to binary predictions
            binary_predictions = (probabilities >= threshold).astype(int)
            
            logger.debug(f"Conflict predictions: {len(binary_predictions)} samples, "
                        f"{binary_predictions.sum()} conflicts detected")
            
            return binary_predictions, probabilities
            
        except Exception as e:
            logger.error(f"Conflict prediction failed: {e}")
            raise
            
    def validate_model_performance(self, model_name: str, 
                                 test_features: pd.DataFrame,
                                 test_targets: pd.Series) -> Dict[str, float]:
        """Validate model performance on test data"""
        
        if model_name not in self._metadata_cache:
            raise ValueError(f"Model '{model_name}' not found")
            
        metadata = self._metadata_cache[model_name]
        
        try:
            if "ETA" in metadata.model_type:
                # ETA model validation
                predictions = self.predict_eta(test_features, model_name)
                
                from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
                
                metrics = {
                    'mae': mean_absolute_error(test_targets, predictions),
                    'rmse': np.sqrt(mean_squared_error(test_targets, predictions)),
                    'r2': r2_score(test_targets, predictions)
                }
                
            elif "Conflict" in metadata.model_type:
                # Conflict model validation
                binary_pred, proba_pred = self.predict_conflicts(test_features, model_name)
                
                from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
                
                metrics = {
                    'accuracy': accuracy_score(test_targets, binary_pred),
                    'precision': precision_score(test_targets, binary_pred),
                    'recall': recall_score(test_targets, binary_pred),
                    'f1': f1_score(test_targets, binary_pred),
                    'auc': roc_auc_score(test_targets, proba_pred)
                }
            else:
                raise ValueError(f"Unknown model type: {metadata.model_type}")
                
            logger.info(f"Model validation complete for {model_name}: {metrics}")
            return metrics
            
        except Exception as e:
            logger.error(f"Model validation failed for {model_name}: {e}")
            raise
            
    def get_model_health_status(self) -> Dict[str, Dict[str, Any]]:
        """Get health status of all registered models"""
        
        health_status = {}
        
        for model_name, metadata in self._metadata_cache.items():
            try:
                # Check file exists
                model_path = Path(metadata.file_path)
                file_exists = model_path.exists()
                
                # Check if model loads successfully
                load_success = False
                load_error = None
                
                if file_exists:
                    try:
                        self.load_model(model_name, force_reload=True)
                        load_success = True
                    except Exception as e:
                        load_error = str(e)
                        
                # Check file integrity
                file_integrity = False
                if file_exists:
                    current_checksum = self._calculate_checksum(model_path)
                    file_integrity = (current_checksum == metadata.checksum)
                    
                health_status[model_name] = {
                    'model_type': metadata.model_type,
                    'version': metadata.version,
                    'file_exists': file_exists,
                    'file_integrity': file_integrity,
                    'load_success': load_success,
                    'load_error': load_error,
                    'trained_on': metadata.trained_on,
                    'features_count': len(metadata.features_used),
                    'file_path': metadata.file_path
                }
                
            except Exception as e:
                health_status[model_name] = {
                    'error': str(e),
                    'healthy': False
                }
                
        return health_status
        
    def export_model_info(self, output_path: str = None) -> str:
        """Export model registry information to JSON"""
        
        if output_path is None:
            output_path = self.models_dir / "model_registry.json"
        else:
            output_path = Path(output_path)
            
        registry_info = {
            'registry_updated': datetime.now().isoformat(),
            'models_directory': str(self.models_dir),
            'total_models': len(self._metadata_cache),
            'models': {}
        }
        
        for model_name, metadata in self._metadata_cache.items():
            registry_info['models'][model_name] = {
                'model_type': metadata.model_type,
                'version': metadata.version,
                'trained_on': metadata.trained_on,
                'features_count': len(metadata.features_used),
                'performance_metrics': metadata.performance_metrics,
                'file_path': metadata.file_path,
                'checksum': metadata.checksum
            }
            
        with open(output_path, 'w') as f:
            json.dump(registry_info, f, indent=2)
            
        logger.info(f"Model registry exported to: {output_path}")
        return str(output_path)


# Global registry instance
_registry_instance: Optional[ModelRegistry] = None


def get_registry(models_dir: str = "railops/backend/models") -> ModelRegistry:
    """Get global model registry instance"""
    global _registry_instance
    
    if _registry_instance is None:
        _registry_instance = ModelRegistry(models_dir)
    
    return _registry_instance


def main():
    """CLI interface for model registry management"""
    
    import argparse
    
    parser = argparse.ArgumentParser(description="Model Registry Management")
    parser.add_argument("--models-dir", default="railops/backend/models",
                       help="Models directory")
    
    subparsers = parser.add_subparsers(dest='command', help='Commands')
    
    # List models
    list_parser = subparsers.add_parser('list', help='List all models')
    
    # Model info
    info_parser = subparsers.add_parser('info', help='Show model information')
    info_parser.add_argument('model_name', help='Model name')
    
    # Health check
    health_parser = subparsers.add_parser('health', help='Check model health')
    
    # Export registry
    export_parser = subparsers.add_parser('export', help='Export registry info')
    export_parser.add_argument('--output', help='Output file path')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
        
    # Create registry
    registry = ModelRegistry(args.models_dir)
    
    if args.command == 'list':
        models = registry.list_models()
        print(f"\\nRegistered Models ({len(models)}):")
        print("-" * 60)
        for name, metadata in models.items():
            print(f"{name:<25} {metadata.model_type:<30} v{metadata.version}")
            
    elif args.command == 'info':
        metadata = registry.get_model_info(args.model_name)
        if metadata:
            print(f"\\nModel Information: {args.model_name}")
            print("-" * 50)
            print(f"Type: {metadata.model_type}")
            print(f"Version: {metadata.version}")
            print(f"Trained: {metadata.trained_on}")
            print(f"Features: {len(metadata.features_used)}")
            print(f"File: {metadata.file_path}")
            print(f"Performance: {metadata.performance_metrics}")
        else:
            print(f"Model '{args.model_name}' not found")
            
    elif args.command == 'health':
        health = registry.get_model_health_status()
        print(f"\\nModel Health Status:")
        print("-" * 60)
        for name, status in health.items():
            if 'error' in status:
                print(f"{name:<25} ERROR: {status['error']}")
            else:
                health_str = "✓" if all([
                    status['file_exists'],
                    status['file_integrity'], 
                    status['load_success']
                ]) else "✗"
                print(f"{name:<25} {health_str} {status['model_type']}")
                
    elif args.command == 'export':
        output_path = registry.export_model_info(args.output)
        print(f"Registry exported to: {output_path}")


if __name__ == "__main__":
    main()