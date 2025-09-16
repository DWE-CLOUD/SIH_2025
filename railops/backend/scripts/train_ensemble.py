"""
Model Ensemble Framework
Combines traditional ML and deep learning models for robust predictions
Supports voting, stacking, and weighted ensemble approaches
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional, Union
from pathlib import Path
import argparse

import joblib
import torch
import torch.nn as nn
from sklearn.ensemble import VotingRegressor, VotingClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

import lightgbm as lgb
import xgboost as xgb

warnings.filterwarnings('ignore')

# Add parent directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from backend.config import MODEL_CONFIG


class ETAEnsemble:
    """Ensemble for ETA prediction combining multiple models"""
    
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Model storage
        self.base_models = {}
        self.meta_model = None
        self.ensemble_weights = None
        self.training_history = {}
        
    def add_base_model(self, name: str, model: Any, predictions: np.ndarray = None):
        """Add a base model to the ensemble"""
        self.base_models[name] = {
            'model': model,
            'predictions': predictions
        }
        
    def train_voting_ensemble(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Train voting ensemble"""
        
        print("Training voting ensemble for ETA prediction...")
        
        # Train individual models
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Remove non-numeric columns
        feature_cols = X_train.select_dtypes(include=[np.number]).columns
        X_train_num = X_train[feature_cols]
        X_val_num = X_val[feature_cols]
        
        # LightGBM
        lgb_model = lgb.LGBMRegressor(**MODEL_CONFIG["ETA_LGBM"], verbosity=-1)
        lgb_model.fit(X_train_num, y_train)
        
        # XGBoost
        xgb_model = xgb.XGBRegressor(**MODEL_CONFIG.get("ETA_XGB", {
            'n_estimators': 100, 'max_depth': 6, 'learning_rate': 0.1
        }), verbosity=0)
        xgb_model.fit(X_train_num, y_train)
        
        # Create voting ensemble
        self.voting_ensemble = VotingRegressor([
            ('lgb', lgb_model),
            ('xgb', xgb_model)
        ])
        
        self.voting_ensemble.fit(X_train_num, y_train)
        
        # Evaluate
        train_pred = self.voting_ensemble.predict(X_train_num)
        val_pred = self.voting_ensemble.predict(X_val_num)
        
        metrics = {
            'train_mae': mean_absolute_error(y_train, train_pred),
            'train_rmse': np.sqrt(mean_squared_error(y_train, train_pred)),
            'train_r2': r2_score(y_train, train_pred),
            'val_mae': mean_absolute_error(y_val, val_pred),
            'val_rmse': np.sqrt(mean_squared_error(y_val, val_pred)),
            'val_r2': r2_score(y_val, val_pred)
        }
        
        print(f"Voting Ensemble Results:")
        print(f"  Validation MAE: {metrics['val_mae']:.1f} seconds")
        print(f"  Validation RMSE: {metrics['val_rmse']:.1f} seconds")
        print(f"  Validation R²: {metrics['val_r2']:.3f}")
        
        return metrics
        
    def train_stacking_ensemble(self, X: pd.DataFrame, y: pd.Series, 
                              deep_predictions: np.ndarray = None) -> Dict[str, float]:
        """Train stacking ensemble with meta-learner"""
        
        print("Training stacking ensemble for ETA prediction...")
        
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Remove non-numeric columns
        feature_cols = X_train.select_dtypes(include=[np.number]).columns
        X_train_num = X_train[feature_cols]
        X_val_num = X_val[feature_cols]
        
        # Train base models and collect predictions
        base_train_predictions = []
        base_val_predictions = []
        
        # LightGBM
        lgb_model = lgb.LGBMRegressor(**MODEL_CONFIG["ETA_LGBM"], verbosity=-1)
        lgb_model.fit(X_train_num, y_train)
        base_train_predictions.append(lgb_model.predict(X_train_num))
        base_val_predictions.append(lgb_model.predict(X_val_num))
        
        # XGBoost
        xgb_model = xgb.XGBRegressor(**MODEL_CONFIG.get("ETA_XGB", {
            'n_estimators': 100, 'max_depth': 6, 'learning_rate': 0.1
        }), verbosity=0)
        xgb_model.fit(X_train_num, y_train)
        base_train_predictions.append(xgb_model.predict(X_train_num))
        base_val_predictions.append(xgb_model.predict(X_val_num))
        
        # Add deep learning predictions if available
        if deep_predictions is not None:
            if len(deep_predictions) == len(y_train) + len(y_val):
                base_train_predictions.append(deep_predictions[:len(y_train)])
                base_val_predictions.append(deep_predictions[len(y_train):])
            
        # Create meta-features
        meta_train_X = np.column_stack(base_train_predictions)
        meta_val_X = np.column_stack(base_val_predictions)
        
        # Train meta-model
        self.meta_model = LinearRegression()
        self.meta_model.fit(meta_train_X, y_train)
        
        # Store base models
        self.stacking_base_models = {
            'lgb': lgb_model,
            'xgb': xgb_model
        }
        
        # Evaluate
        train_pred = self.meta_model.predict(meta_train_X)
        val_pred = self.meta_model.predict(meta_val_X)
        
        metrics = {
            'train_mae': mean_absolute_error(y_train, train_pred),
            'train_rmse': np.sqrt(mean_squared_error(y_train, train_pred)),
            'train_r2': r2_score(y_train, train_pred),
            'val_mae': mean_absolute_error(y_val, val_pred),
            'val_rmse': np.sqrt(mean_squared_error(y_val, val_pred)),
            'val_r2': r2_score(y_val, val_pred)
        }
        
        print(f"Stacking Ensemble Results:")
        print(f"  Validation MAE: {metrics['val_mae']:.1f} seconds")
        print(f"  Validation RMSE: {metrics['val_rmse']:.1f} seconds")
        print(f"  Validation R²: {metrics['val_r2']:.3f}")
        print(f"  Meta-model weights: {self.meta_model.coef_}")
        
        return metrics
        
    def train_weighted_ensemble(self, X: pd.DataFrame, y: pd.Series, 
                              weights: List[float] = None) -> Dict[str, float]:
        """Train weighted ensemble"""
        
        print("Training weighted ensemble for ETA prediction...")
        
        if weights is None:
            weights = [0.4, 0.4, 0.2]  # LGB, XGB, Deep Learning
            
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Remove non-numeric columns
        feature_cols = X_train.select_dtypes(include=[np.number]).columns
        X_train_num = X_train[feature_cols]
        X_val_num = X_val[feature_cols]
        
        # Train base models
        models_predictions = []
        
        # LightGBM
        lgb_model = lgb.LGBMRegressor(**MODEL_CONFIG["ETA_LGBM"], verbosity=-1)
        lgb_model.fit(X_train_num, y_train)
        models_predictions.append(lgb_model.predict(X_val_num))
        
        # XGBoost
        xgb_model = xgb.XGBRegressor(**MODEL_CONFIG.get("ETA_XGB", {
            'n_estimators': 100, 'max_depth': 6, 'learning_rate': 0.1
        }), verbosity=0)
        xgb_model.fit(X_train_num, y_train)
        models_predictions.append(xgb_model.predict(X_val_num))
        
        # Weighted average
        ensemble_pred = np.average(models_predictions[:2], axis=0, weights=weights[:2])
        
        # Store models and weights
        self.weighted_models = {
            'lgb': lgb_model,
            'xgb': xgb_model
        }
        self.ensemble_weights = weights
        
        # Evaluate
        metrics = {
            'val_mae': mean_absolute_error(y_val, ensemble_pred),
            'val_rmse': np.sqrt(mean_squared_error(y_val, ensemble_pred)),
            'val_r2': r2_score(y_val, ensemble_pred)
        }
        
        print(f"Weighted Ensemble Results:")
        print(f"  Validation MAE: {metrics['val_mae']:.1f} seconds")
        print(f"  Validation RMSE: {metrics['val_rmse']:.1f} seconds")
        print(f"  Validation R²: {metrics['val_r2']:.3f}")
        print(f"  Weights: {weights}")
        
        return metrics
        
    def save_ensemble(self, ensemble_type: str = "stacking") -> str:
        """Save the ensemble model"""
        
        ensemble_path = self.output_dir / f"eta_ensemble_{ensemble_type}.pkl"
        
        ensemble_data = {
            'ensemble_type': ensemble_type,
            'meta_model': self.meta_model,
            'base_models': getattr(self, f"{ensemble_type}_base_models", self.weighted_models),
            'weights': self.ensemble_weights,
            'training_history': self.training_history,
            'created_on': datetime.now().isoformat()
        }
        
        joblib.dump(ensemble_data, ensemble_path)
        
        print(f"Ensemble saved to: {ensemble_path}")
        return str(ensemble_path)


class ConflictEnsemble:
    """Ensemble for conflict detection combining multiple models"""
    
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.base_models = {}
        self.meta_model = None
        self.ensemble_weights = None
        self.training_history = {}
        
    def train_voting_ensemble(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Train voting ensemble for conflict detection"""
        
        print("Training voting ensemble for conflict detection...")
        
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )
        
        # Remove non-numeric columns
        feature_cols = X_train.select_dtypes(include=[np.number]).columns
        X_train_num = X_train[feature_cols]
        X_val_num = X_val[feature_cols]
        
        # XGBoost
        xgb_model = xgb.XGBClassifier(**MODEL_CONFIG["CONFLICT_XGB"], verbosity=0)
        xgb_model.fit(X_train_num, y_train)
        
        # LightGBM
        lgb_model = lgb.LGBMClassifier(**MODEL_CONFIG.get("CONFLICT_LGB", {
            'n_estimators': 100, 'max_depth': 6, 'learning_rate': 0.1
        }), verbosity=-1)
        lgb_model.fit(X_train_num, y_train)
        
        # Create voting ensemble
        self.voting_ensemble = VotingClassifier([
            ('xgb', xgb_model),
            ('lgb', lgb_model)
        ], voting='soft')  # Use probabilities
        
        self.voting_ensemble.fit(X_train_num, y_train)
        
        # Evaluate
        train_pred = self.voting_ensemble.predict(X_train_num)
        val_pred = self.voting_ensemble.predict(X_val_num)
        val_pred_proba = self.voting_ensemble.predict_proba(X_val_num)[:, 1]
        
        metrics = {
            'train_accuracy': accuracy_score(y_train, train_pred),
            'train_f1': f1_score(y_train, train_pred),
            'val_accuracy': accuracy_score(y_val, val_pred),
            'val_precision': precision_score(y_val, val_pred),
            'val_recall': recall_score(y_val, val_pred),
            'val_f1': f1_score(y_val, val_pred),
            'val_auc': roc_auc_score(y_val, val_pred_proba)
        }
        
        print(f"Voting Ensemble Results:")
        print(f"  Validation Accuracy: {metrics['val_accuracy']:.3f}")
        print(f"  Validation F1: {metrics['val_f1']:.3f}")
        print(f"  Validation AUC: {metrics['val_auc']:.3f}")
        
        return metrics
        
    def train_stacking_ensemble(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Train stacking ensemble for conflict detection"""
        
        print("Training stacking ensemble for conflict detection...")
        
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )
        
        # Remove non-numeric columns
        feature_cols = X_train.select_dtypes(include=[np.number]).columns
        X_train_num = X_train[feature_cols]
        X_val_num = X_val[feature_cols]
        
        # Train base models and collect predictions
        base_train_predictions = []
        base_val_predictions = []
        
        # XGBoost
        xgb_model = xgb.XGBClassifier(**MODEL_CONFIG["CONFLICT_XGB"], verbosity=0)
        xgb_model.fit(X_train_num, y_train)
        base_train_predictions.append(xgb_model.predict_proba(X_train_num)[:, 1])
        base_val_predictions.append(xgb_model.predict_proba(X_val_num)[:, 1])
        
        # LightGBM
        lgb_model = lgb.LGBMClassifier(**MODEL_CONFIG.get("CONFLICT_LGB", {
            'n_estimators': 100, 'max_depth': 6, 'learning_rate': 0.1
        }), verbosity=-1)
        lgb_model.fit(X_train_num, y_train)
        base_train_predictions.append(lgb_model.predict_proba(X_train_num)[:, 1])
        base_val_predictions.append(lgb_model.predict_proba(X_val_num)[:, 1])
        
        # Create meta-features
        meta_train_X = np.column_stack(base_train_predictions)
        meta_val_X = np.column_stack(base_val_predictions)
        
        # Train meta-model
        self.meta_model = LogisticRegression()
        self.meta_model.fit(meta_train_X, y_train)
        
        # Store base models
        self.stacking_base_models = {
            'xgb': xgb_model,
            'lgb': lgb_model
        }
        
        # Evaluate
        train_pred = self.meta_model.predict(meta_train_X)
        val_pred = self.meta_model.predict(meta_val_X)
        val_pred_proba = self.meta_model.predict_proba(meta_val_X)[:, 1]
        
        metrics = {
            'train_accuracy': accuracy_score(y_train, train_pred),
            'train_f1': f1_score(y_train, train_pred),
            'val_accuracy': accuracy_score(y_val, val_pred),
            'val_precision': precision_score(y_val, val_pred),
            'val_recall': recall_score(y_val, val_pred),
            'val_f1': f1_score(y_val, val_pred),
            'val_auc': roc_auc_score(y_val, val_pred_proba)
        }
        
        print(f"Stacking Ensemble Results:")
        print(f"  Validation Accuracy: {metrics['val_accuracy']:.3f}")
        print(f"  Validation F1: {metrics['val_f1']:.3f}")
        print(f"  Validation AUC: {metrics['val_auc']:.3f}")
        print(f"  Meta-model weights: {self.meta_model.coef_[0]}")
        
        return metrics
        
    def save_ensemble(self, ensemble_type: str = "stacking") -> str:
        """Save the ensemble model"""
        
        ensemble_path = self.output_dir / f"conflict_ensemble_{ensemble_type}.pkl"
        
        ensemble_data = {
            'ensemble_type': ensemble_type,
            'meta_model': self.meta_model,
            'base_models': getattr(self, f"{ensemble_type}_base_models", {}),
            'weights': self.ensemble_weights,
            'training_history': self.training_history,
            'created_on': datetime.now().isoformat()
        }
        
        joblib.dump(ensemble_data, ensemble_path)
        
        print(f"Ensemble saved to: {ensemble_path}")
        return str(ensemble_path)


class HybridEnsembleFramework:
    """Framework for combining traditional ML and deep learning models"""
    
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.eta_ensemble = ETAEnsemble(output_dir)
        self.conflict_ensemble = ConflictEnsemble(output_dir)
        
    def train_eta_ensemble(self, features_file: str, ensemble_types: List[str] = None) -> Dict[str, Dict]:
        """Train ETA prediction ensemble"""
        
        if ensemble_types is None:
            ensemble_types = ["voting", "stacking", "weighted"]
            
        print(f"Training ETA ensemble with methods: {ensemble_types}")
        
        # Load data
        df = pd.read_parquet(features_file)
        
        # Prepare features and target
        feature_cols = [col for col in df.columns if col in FEATURE_CONFIG["ETA_FEATURES"]]
        available_features = [col for col in feature_cols if col in df.columns]
        
        X = df[available_features]
        y = df['eta_next_checkpoint_sec']
        
        # Remove outliers
        q99 = y.quantile(0.99)
        q01 = y.quantile(0.01)
        mask = (y >= q01) & (y <= q99)
        X, y = X[mask], y[mask]
        
        # Handle missing values
        X = X.fillna(X.median())
        
        print(f"Training data: {X.shape[0]:,} samples, {X.shape[1]} features")
        
        results = {}
        
        # Train different ensemble types
        if "voting" in ensemble_types:
            results["voting"] = self.eta_ensemble.train_voting_ensemble(X, y)
            
        if "stacking" in ensemble_types:
            results["stacking"] = self.eta_ensemble.train_stacking_ensemble(X, y)
            
        if "weighted" in ensemble_types:
            results["weighted"] = self.eta_ensemble.train_weighted_ensemble(X, y)
            
        return results
        
    def train_conflict_ensemble(self, features_file: str, ensemble_types: List[str] = None) -> Dict[str, Dict]:
        """Train conflict detection ensemble"""
        
        if ensemble_types is None:
            ensemble_types = ["voting", "stacking"]
            
        print(f"Training conflict ensemble with methods: {ensemble_types}")
        
        # Load data
        df = pd.read_parquet(features_file)
        
        # Prepare features and target
        if 'is_conflict' in df.columns:
            X = df.drop('is_conflict', axis=1)
            y = df['is_conflict']
        else:
            # Create synthetic targets for demo
            X = df
            y = pd.Series(np.random.choice([0, 1], size=len(df), p=[0.9, 0.1]))
            
        # Handle missing values
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            X[col] = X[col].fillna(X[col].median())
            
        print(f"Training data: {X.shape[0]:,} samples, {len(numeric_cols)} features")
        print(f"Class distribution: {y.value_counts().to_dict()}")
        
        results = {}
        
        # Train different ensemble types
        if "voting" in ensemble_types:
            results["voting"] = self.conflict_ensemble.train_voting_ensemble(X, y)
            
        if "stacking" in ensemble_types:
            results["stacking"] = self.conflict_ensemble.train_stacking_ensemble(X, y)
            
        return results
        
    def compare_ensemble_performance(self, results: Dict[str, Dict]) -> None:
        """Compare performance of different ensemble methods"""
        
        print("\\n" + "="*60)
        print("ENSEMBLE PERFORMANCE COMPARISON")
        print("="*60)
        
        for ensemble_type, metrics in results.items():
            print(f"\\n{ensemble_type.upper()} Ensemble:")
            print("-" * 30)
            
            for metric_name, value in metrics.items():
                if isinstance(value, float):
                    if 'mae' in metric_name.lower() or 'rmse' in metric_name.lower():
                        print(f"  {metric_name}: {value:.1f} seconds")
                    else:
                        print(f"  {metric_name}: {value:.3f}")
                        
    def generate_ensemble_report(self, eta_results: Dict = None, 
                               conflict_results: Dict = None) -> str:
        """Generate comprehensive ensemble report"""
        
        report = {
            'framework': 'Hybrid Ensemble Framework',
            'created_on': datetime.now().isoformat(),
            'eta_ensembles': eta_results or {},
            'conflict_ensembles': conflict_results or {},
            'summary': {
                'total_ensembles_trained': len((eta_results or {}).keys()) + len((conflict_results or {}).keys()),
                'best_eta_method': None,
                'best_conflict_method': None
            }
        }
        
        # Find best methods
        if eta_results:
            best_eta = min(eta_results.items(), key=lambda x: x[1].get('val_mae', float('inf')))
            report['summary']['best_eta_method'] = best_eta[0]
            
        if conflict_results:
            best_conflict = max(conflict_results.items(), key=lambda x: x[1].get('val_f1', 0))
            report['summary']['best_conflict_method'] = best_conflict[0]
            
        # Save report
        report_path = self.output_dir / "ensemble_report.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
            
        print(f"Ensemble report saved: {report_path}")
        return str(report_path)


def main():
    """Main entry point for ensemble training"""
    
    parser = argparse.ArgumentParser(description="Train ensemble models")
    parser.add_argument("--eta-features", default="railops/backend/data/features/eta_features.parquet",
                       help="ETA features file")
    parser.add_argument("--conflict-features", default="railops/backend/data/features/conflict_features.parquet",
                       help="Conflict features file")
    parser.add_argument("--output-dir", default="railops/backend/models",
                       help="Output directory for ensemble models")
    parser.add_argument("--ensemble-types", nargs='+', 
                       choices=['voting', 'stacking', 'weighted'],
                       default=['voting', 'stacking'], help="Ensemble methods to train")
    parser.add_argument("--train-eta", action="store_true", help="Train ETA ensembles")
    parser.add_argument("--train-conflict", action="store_true", help="Train conflict ensembles")
    
    args = parser.parse_args()
    
    # Create framework
    framework = HybridEnsembleFramework(args.output_dir)
    
    print(f"Hybrid Ensemble Training Configuration:")
    print(f"  Output directory: {args.output_dir}")
    print(f"  Ensemble types: {args.ensemble_types}")
    print(f"  Train ETA: {args.train_eta}")
    print(f"  Train Conflict: {args.train_conflict}")
    
    eta_results = {}
    conflict_results = {}
    
    # Train ETA ensembles
    if args.train_eta and os.path.exists(args.eta_features):
        eta_results = framework.train_eta_ensemble(args.eta_features, args.ensemble_types)
        framework.compare_ensemble_performance(eta_results)
        
        # Save best ensemble
        best_eta_method = min(eta_results.items(), key=lambda x: x[1].get('val_mae', float('inf')))[0]
        framework.eta_ensemble.save_ensemble(best_eta_method)
        
    # Train conflict ensembles
    if args.train_conflict and os.path.exists(args.conflict_features):
        conflict_results = framework.train_conflict_ensemble(args.conflict_features, args.ensemble_types)
        framework.compare_ensemble_performance(conflict_results)
        
        # Save best ensemble
        best_conflict_method = max(conflict_results.items(), key=lambda x: x[1].get('val_f1', 0))[0]
        framework.conflict_ensemble.save_ensemble(best_conflict_method)
        
    # Generate report
    report_path = framework.generate_ensemble_report(eta_results, conflict_results)
    
    print(f"\\n{'='*60}")
    print("ENSEMBLE TRAINING COMPLETE")
    print(f"{'='*60}")
    print(f"Report saved: {report_path}")
    
    if eta_results:
        best_eta = min(eta_results.items(), key=lambda x: x[1].get('val_mae', float('inf')))
        print(f"Best ETA ensemble: {best_eta[0]} (MAE: {best_eta[1]['val_mae']:.1f}s)")
        
    if conflict_results:
        best_conflict = max(conflict_results.items(), key=lambda x: x[1].get('val_f1', 0))
        print(f"Best conflict ensemble: {best_conflict[0]} (F1: {best_conflict[1]['val_f1']:.3f})")


if __name__ == "__main__":
    main()