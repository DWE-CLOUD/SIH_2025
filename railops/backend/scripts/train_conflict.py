"""
Conflict Detection Model Training
Trains XGBoost model to predict potential train conflicts at junctions and blocks
"""

import os
import sys
import json
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Tuple, Any
from pathlib import Path
import argparse
import joblib
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix
)
from sklearn.utils.class_weight import compute_class_weight
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns

# Add parent directory to path to import backend modules
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from backend.config import MODEL_CONFIG, FEATURE_CONFIG


class ConflictModelTrainer:
    """Train and evaluate conflict detection model"""
    
    def __init__(self, features_file: str, output_dir: str):
        self.features_file = features_file
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.model = None
        self.feature_importance = None
        self.training_history = {}
        self.class_weights = None
        
    def load_and_prepare_data(self) -> Tuple[pd.DataFrame, pd.Series]:
        """Load features and prepare training data"""
        
        print("Loading conflict detection training data...")
        df = pd.read_parquet(self.features_file)
        
        print(f"Loaded {len(df):,} records")
        print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
        
        # Analyze class distribution
        class_counts = df['is_conflict'].value_counts()
        print(f"\\nClass distribution:")
        print(f"  No conflict (0): {class_counts[0]:,} ({class_counts[0]/len(df)*100:.1f}%)")
        print(f"  Conflict (1): {class_counts[1]:,} ({class_counts[1]/len(df)*100:.1f}%)")
        
        # Handle class imbalance
        conflict_ratio = class_counts[1] / class_counts[0]
        if conflict_ratio < 0.1:
            print(f"\\nHighly imbalanced dataset (conflict ratio: {conflict_ratio:.3f})")
            print("Applying balancing strategies...")
            
            # Option 1: Undersample majority class
            # Option 2: Use class weights (implemented in model)
            # Option 3: SMOTE (could be added)
            
        # Prepare features
        feature_cols = [col for col in df.columns if col in FEATURE_CONFIG["CONFLICT_FEATURES"]]
        available_features = [col for col in feature_cols if col in df.columns]
        
        print(f"\\nUsing {len(available_features)} features: {available_features}")
        
        X = df[available_features]
        y = df['is_conflict']
        
        # Handle missing values
        X = X.fillna(X.median())
        
        # Calculate class weights for handling imbalance
        self.class_weights = compute_class_weight(
            'balanced',
            classes=np.unique(y),
            y=y
        )
        class_weight_dict = {0: self.class_weights[0], 1: self.class_weights[1]}
        print(f"\\nClass weights: {class_weight_dict}")
        
        print(f"Final training data shape: {X.shape}")
        
        return X, y
        
    def train_model(self, X: pd.DataFrame, y: pd.Series, 
                   use_time_split: bool = True) -> Dict[str, float]:
        """Train XGBoost model with proper validation"""
        
        print("\\nTraining conflict detection model...")
        
        # Time-based split to avoid data leakage
        if use_time_split and 'timestamp' in X.columns:
            # Sort by timestamp and split chronologically
            sort_idx = pd.to_datetime(X['timestamp']).argsort()
            X_sorted = X.iloc[sort_idx]
            y_sorted = y.iloc[sort_idx]
            
            split_point = int(len(X_sorted) * 0.8)
            X_train, X_val = X_sorted.iloc[:split_point], X_sorted.iloc[split_point:]
            y_train, y_val = y_sorted.iloc[:split_point], y_sorted.iloc[split_point:]
            
            # Remove timestamp from features
            if 'timestamp' in X_train.columns:
                X_train = X_train.drop('timestamp', axis=1)
                X_val = X_val.drop('timestamp', axis=1)
                
        else:
            # Stratified split to maintain class balance
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
        print(f"Training set: {X_train.shape[0]:,} records")
        print(f"Validation set: {X_val.shape[0]:,} records")
        
        # Check class distribution in splits
        train_conflicts = y_train.sum()
        val_conflicts = y_val.sum()
        print(f"Training conflicts: {train_conflicts} ({train_conflicts/len(y_train)*100:.1f}%)")
        print(f"Validation conflicts: {val_conflicts} ({val_conflicts/len(y_val)*100:.1f}%)")
        
        # Configure XGBoost
        xgb_params = MODEL_CONFIG["CONFLICT_XGB"].copy()
        xgb_params.update({
            'objective': 'binary:logistic',
            'eval_metric': ['auc', 'logloss'],
            'scale_pos_weight': self.class_weights[1] / self.class_weights[0],  # Handle imbalance
            'tree_method': 'hist',  # Faster training
            'verbosity': 1
        })
        
        # Create DMatrix for XGBoost
        dtrain = xgb.DMatrix(X_train, label=y_train)
        dval = xgb.DMatrix(X_val, label=y_val)
        
        # Training with early stopping
        evals = [(dtrain, 'train'), (dval, 'valid')]
        
        self.model = xgb.train(
            xgb_params,
            dtrain,
            num_boost_round=1000,
            evals=evals,
            early_stopping_rounds=50,
            verbose_eval=100
        )
        
        # Make predictions
        y_train_pred_proba = self.model.predict(dtrain)
        y_val_pred_proba = self.model.predict(dval)
        
        # Convert probabilities to binary predictions
        threshold = 0.5  # Can be optimized
        y_train_pred = (y_train_pred_proba >= threshold).astype(int)
        y_val_pred = (y_val_pred_proba >= threshold).astype(int)
        
        # Calculate metrics
        metrics = {
            'train_accuracy': accuracy_score(y_train, y_train_pred),
            'train_precision': precision_score(y_train, y_train_pred),
            'train_recall': recall_score(y_train, y_train_pred),
            'train_f1': f1_score(y_train, y_train_pred),
            'train_auc': roc_auc_score(y_train, y_train_pred_proba),
            
            'val_accuracy': accuracy_score(y_val, y_val_pred),
            'val_precision': precision_score(y_val, y_val_pred),
            'val_recall': recall_score(y_val, y_val_pred),
            'val_f1': f1_score(y_val, y_val_pred),
            'val_auc': roc_auc_score(y_val, y_val_pred_proba),
            
            'threshold': threshold
        }
        
        # Store feature importance
        importance_dict = self.model.get_score(importance_type='gain')
        self.feature_importance = pd.DataFrame([
            {'feature': feature, 'importance': importance_dict.get(feature, 0)}
            for feature in X_train.columns
        ]).sort_values('importance', ascending=False)
        
        # Store training history
        self.training_history = {
            'metrics': metrics,
            'feature_count': len(X_train.columns),
            'training_samples': len(X_train),
            'validation_samples': len(X_val),
            'best_iteration': self.model.best_iteration,
            'class_weights': {0: float(self.class_weights[0]), 1: float(self.class_weights[1])}
        }
        
        print(f"\\nTraining Results:")
        print(f"  Training Accuracy: {metrics['train_accuracy']:.3f}")
        print(f"  Validation Accuracy: {metrics['val_accuracy']:.3f}")
        print(f"  Training F1: {metrics['train_f1']:.3f}")
        print(f"  Validation F1: {metrics['val_f1']:.3f}")
        print(f"  Training AUC: {metrics['train_auc']:.3f}")
        print(f"  Validation AUC: {metrics['val_auc']:.3f}")
        print(f"  Best iteration: {self.model.best_iteration}")
        
        # Print detailed classification report
        print(f"\\nValidation Classification Report:")
        print(classification_report(y_val, y_val_pred, target_names=['No Conflict', 'Conflict']))
        
        return metrics
        
    def optimize_threshold(self, X: pd.DataFrame, y: pd.Series) -> float:
        """Optimize classification threshold for best F1 score"""
        
        if self.model is None:
            print("No trained model available for threshold optimization")
            return 0.5
            
        print("\\nOptimizing classification threshold...")
        
        # Remove timestamp if present
        X_test = X.drop('timestamp', axis=1) if 'timestamp' in X.columns else X
        
        # Get prediction probabilities
        dtest = xgb.DMatrix(X_test)
        y_pred_proba = self.model.predict(dtest)
        
        # Test different thresholds
        thresholds = np.arange(0.1, 0.9, 0.05)
        f1_scores = []
        
        for threshold in thresholds:
            y_pred_thresh = (y_pred_proba >= threshold).astype(int)
            f1 = f1_score(y, y_pred_thresh)
            f1_scores.append(f1)
            
        # Find best threshold
        best_idx = np.argmax(f1_scores)
        best_threshold = thresholds[best_idx]
        best_f1 = f1_scores[best_idx]
        
        print(f"Best threshold: {best_threshold:.2f} (F1: {best_f1:.3f})")
        
        # Plot threshold optimization
        plt.figure(figsize=(10, 6))
        plt.plot(thresholds, f1_scores, 'b-', linewidth=2)
        plt.axvline(x=best_threshold, color='r', linestyle='--', 
                   label=f'Best: {best_threshold:.2f}')
        plt.xlabel('Classification Threshold')
        plt.ylabel('F1 Score')
        plt.title('Threshold Optimization for Conflict Detection')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        threshold_plot_path = self.output_dir / "conflict_threshold_optimization.png"
        plt.savefig(threshold_plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Threshold optimization plot saved: {threshold_plot_path}")
        
        return best_threshold
        
    def cross_validate_model(self, X: pd.DataFrame, y: pd.Series, cv_folds: int = 5) -> Dict[str, float]:
        """Perform stratified cross-validation"""
        
        print(f"\\nPerforming {cv_folds}-fold stratified cross-validation...")
        
        # Remove timestamp if present
        X_cv = X.drop('timestamp', axis=1) if 'timestamp' in X.columns else X
        
        # Use StratifiedKFold to maintain class balance
        cv_splitter = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        
        # Create XGBoost model for CV
        xgb_params = MODEL_CONFIG["CONFLICT_XGB"].copy()
        xgb_params.update({
            'objective': 'binary:logistic',
            'eval_metric': 'auc',
            'scale_pos_weight': self.class_weights[1] / self.class_weights[0],
            'verbosity': 0
        })
        
        cv_model = xgb.XGBClassifier(**xgb_params)
        
        # Perform cross-validation
        cv_scores_auc = cross_val_score(cv_model, X_cv, y, cv=cv_splitter, scoring='roc_auc')
        cv_scores_f1 = cross_val_score(cv_model, X_cv, y, cv=cv_splitter, scoring='f1')
        cv_scores_precision = cross_val_score(cv_model, X_cv, y, cv=cv_splitter, scoring='precision')
        cv_scores_recall = cross_val_score(cv_model, X_cv, y, cv=cv_splitter, scoring='recall')
        
        cv_results = {
            'cv_auc_mean': cv_scores_auc.mean(),
            'cv_auc_std': cv_scores_auc.std(),
            'cv_f1_mean': cv_scores_f1.mean(),
            'cv_f1_std': cv_scores_f1.std(),
            'cv_precision_mean': cv_scores_precision.mean(),
            'cv_precision_std': cv_scores_precision.std(),
            'cv_recall_mean': cv_scores_recall.mean(),
            'cv_recall_std': cv_scores_recall.std()
        }
        
        print(f"Cross-validation Results:")
        print(f"  AUC: {cv_results['cv_auc_mean']:.3f} ± {cv_results['cv_auc_std']:.3f}")
        print(f"  F1: {cv_results['cv_f1_mean']:.3f} ± {cv_results['cv_f1_std']:.3f}")
        print(f"  Precision: {cv_results['cv_precision_mean']:.3f} ± {cv_results['cv_precision_std']:.3f}")
        print(f"  Recall: {cv_results['cv_recall_mean']:.3f} ± {cv_results['cv_recall_std']:.3f}")
        
        return cv_results
        
    def save_model(self, model_path: str = None, optimized_threshold: float = 0.5) -> str:
        """Save trained model"""
        
        if model_path is None:
            model_path = self.output_dir / "conflict_xgb.pkl"
            
        # Save XGBoost model
        self.model.save_model(str(model_path).replace('.pkl', '.json'))
        
        # Save sklearn-compatible version
        joblib.dump(self.model, model_path)
        
        # Save metadata
        metadata = {
            'model_type': 'XGBoost_Conflict_Detector',
            'trained_on': datetime.now().isoformat(),
            'features_used': list(self.feature_importance['feature']),
            'training_history': self.training_history,
            'model_params': MODEL_CONFIG["CONFLICT_XGB"],
            'optimized_threshold': optimized_threshold,
            'class_weights': {0: float(self.class_weights[0]), 1: float(self.class_weights[1])},
            'version': '1.0'
        }
        
        metadata_path = str(model_path).replace('.pkl', '_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
            
        print(f"Model saved to: {model_path}")
        print(f"XGBoost native format: {str(model_path).replace('.pkl', '.json')}")
        print(f"Metadata saved to: {metadata_path}")
        
        return str(model_path)
        
    def analyze_feature_importance(self) -> None:
        """Analyze and visualize feature importance"""
        
        if self.feature_importance is None:
            print("No feature importance data available")
            return
            
        print(f"\\nTop 15 Most Important Features:")
        top_features = self.feature_importance.head(15)
        for idx, row in top_features.iterrows():
            print(f"  {row['feature']:<30} {row['importance']:>8.0f}")
            
        # Save feature importance plot
        plt.figure(figsize=(10, 8))
        top_20 = self.feature_importance.head(20)
        sns.barplot(data=top_20, y='feature', x='importance')
        plt.title('Top 20 Feature Importance - Conflict Detection Model')
        plt.xlabel('Feature Importance (Gain)')
        plt.tight_layout()
        
        importance_plot_path = self.output_dir / "conflict_feature_importance.png"
        plt.savefig(importance_plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Feature importance plot saved: {importance_plot_path}")
        
        # Save feature importance as CSV
        importance_csv_path = self.output_dir / "conflict_feature_importance.csv"
        self.feature_importance.to_csv(importance_csv_path, index=False)
        
    def generate_model_report(self, optimized_threshold: float = 0.5) -> Dict[str, Any]:
        """Generate comprehensive model evaluation report"""
        
        report = {
            'model_info': {
                'type': 'XGBoost Conflict Detector',
                'version': '1.0',
                'trained_on': datetime.now().isoformat(),
                'feature_count': len(self.feature_importance),
                'training_samples': self.training_history.get('training_samples', 0),
                'validation_samples': self.training_history.get('validation_samples', 0),
                'optimized_threshold': optimized_threshold
            },
            'performance_metrics': self.training_history.get('metrics', {}),
            'class_weights': self.training_history.get('class_weights', {}),
            'top_features': self.feature_importance.head(10).to_dict('records'),
            'model_parameters': MODEL_CONFIG["CONFLICT_XGB"]
        }
        
        # Save report
        report_path = self.output_dir / "conflict_model_report.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
            
        print(f"Model report saved: {report_path}")
        return report
        
    def test_model_predictions(self, X: pd.DataFrame, y: pd.Series, 
                             threshold: float = 0.5, n_samples: int = 10) -> None:
        """Test model with sample predictions"""
        
        if self.model is None:
            print("No trained model available")
            return
            
        print(f"\\nSample Predictions (showing {n_samples} examples, threshold={threshold:.2f}):")
        print("-" * 100)
        
        # Remove timestamp if present
        X_test = X.drop('timestamp', axis=1) if 'timestamp' in X.columns else X
        
        # Get random samples with mix of classes
        conflict_indices = y[y == 1].index
        no_conflict_indices = y[y == 0].index
        
        # Sample equal numbers if possible
        n_conflicts = min(n_samples // 2, len(conflict_indices))
        n_no_conflicts = min(n_samples - n_conflicts, len(no_conflict_indices))
        
        sample_conflicts = np.random.choice(conflict_indices, n_conflicts, replace=False)
        sample_no_conflicts = np.random.choice(no_conflict_indices, n_no_conflicts, replace=False)
        sample_idx = np.concatenate([sample_conflicts, sample_no_conflicts])
        
        # Make predictions
        dtest = xgb.DMatrix(X_test.iloc[sample_idx])
        predictions_proba = self.model.predict(dtest)
        predictions_binary = (predictions_proba >= threshold).astype(int)
        
        print(f"{'Index':<8} {'Actual':<8} {'Pred':<8} {'Prob':<8} {'Correct':<8}")
        print("-" * 50)
        
        for i, idx in enumerate(sample_idx):
            actual = y.iloc[idx]
            pred_binary = predictions_binary[i]
            pred_proba = predictions_proba[i]
            correct = "✓" if actual == pred_binary else "✗"
            
            print(f"{idx:<8} {actual:<8} {pred_binary:<8} {pred_proba:<8.3f} {correct:<8}")


def main():
    """Main entry point for conflict model training"""
    
    parser = argparse.ArgumentParser(description="Train conflict detection model")
    parser.add_argument("--features", default="railops/backend/data/features/conflict_features.parquet",
                       help="Conflict features file")
    parser.add_argument("--output-dir", default="railops/backend/models",
                       help="Output directory for trained model")
    parser.add_argument("--cv-folds", type=int, default=5,
                       help="Number of cross-validation folds")
    parser.add_argument("--skip-cv", action="store_true",
                       help="Skip cross-validation")
    parser.add_argument("--optimize-threshold", action="store_true",
                       help="Optimize classification threshold")
    
    args = parser.parse_args()
    
    # Validate inputs
    if not os.path.exists(args.features):
        print(f"Error: Features file not found: {args.features}")
        return
        
    # Create trainer
    trainer = ConflictModelTrainer(args.features, args.output_dir)
    
    print(f"Conflict Model Training Configuration:")
    print(f"  Features file: {args.features}")
    print(f"  Output directory: {args.output_dir}")
    print(f"  CV folds: {args.cv_folds}")
    print(f"  Optimize threshold: {args.optimize_threshold}")
    
    # Load data
    X, y = trainer.load_and_prepare_data()
    
    # Train model
    metrics = trainer.train_model(X, y)
    
    # Optimize threshold (optional)
    optimized_threshold = 0.5
    if args.optimize_threshold:
        optimized_threshold = trainer.optimize_threshold(X, y)
        
    # Cross-validation (optional)
    if not args.skip_cv:
        cv_results = trainer.cross_validate_model(X, y, args.cv_folds)
        
    # Save model
    model_path = trainer.save_model(optimized_threshold=optimized_threshold)
    
    # Analysis
    trainer.analyze_feature_importance()
    trainer.test_model_predictions(X, y, threshold=optimized_threshold)
    
    # Generate report
    report = trainer.generate_model_report(optimized_threshold)
    
    print(f"\\n{'='*60}")
    print("CONFLICT MODEL TRAINING COMPLETE")
    print(f"{'='*60}")
    print(f"Model saved: {model_path}")
    print(f"Validation AUC: {metrics['val_auc']:.3f}")
    print(f"Validation F1: {metrics['val_f1']:.3f}")
    print(f"Optimized threshold: {optimized_threshold:.2f}")
    print(f"Feature importance analysis saved to output directory")


if __name__ == "__main__":
    main()