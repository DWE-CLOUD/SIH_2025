"""
ETA Prediction Model Training
Trains LightGBM model to predict train Estimated Time of Arrival at checkpoints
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
from sklearn.model_selection import train_test_split, cross_val_score, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import lightgbm as lgb
import matplotlib.pyplot as plt
import seaborn as sns

# Add parent directory to path to import backend modules
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from backend.config import MODEL_CONFIG, FEATURE_CONFIG


class ETAModelTrainer:
    """Train and evaluate ETA prediction model"""
    
    def __init__(self, features_file: str, output_dir: str):
        self.features_file = features_file
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.model = None
        self.feature_importance = None
        self.training_history = {}
        
    def load_and_prepare_data(self) -> Tuple[pd.DataFrame, pd.Series]:
        """Load features and prepare training data"""
        
        print("Loading ETA training data...")
        df = pd.read_parquet(self.features_file)
        
        print(f"Loaded {len(df):,} records")
        print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
        
        # Remove outliers in target variable
        eta_target = df['eta_next_checkpoint_sec']
        q99 = eta_target.quantile(0.99)
        q01 = eta_target.quantile(0.01)
        
        before_outlier_removal = len(df)
        df = df[(eta_target >= q01) & (eta_target <= q99)]
        print(f"Removed {before_outlier_removal - len(df):,} outliers")
        
        # Prepare features
        feature_cols = [col for col in df.columns if col in FEATURE_CONFIG["ETA_FEATURES"]]
        available_features = [col for col in feature_cols if col in df.columns]
        
        print(f"Using {len(available_features)} features: {available_features}")
        
        X = df[available_features]
        y = df['eta_next_checkpoint_sec']
        
        # Handle missing values
        X = X.fillna(X.median())
        
        print(f"Final training data shape: {X.shape}")
        print(f"Target statistics:")
        print(f"  Mean ETA: {y.mean():.1f} seconds ({y.mean()/60:.1f} minutes)")
        print(f"  Std ETA: {y.std():.1f} seconds ({y.std()/60:.1f} minutes)")
        print(f"  Min ETA: {y.min():.1f} seconds")
        print(f"  Max ETA: {y.max():.1f} seconds ({y.max()/60:.1f} minutes)")
        
        return X, y
        
    def train_model(self, X: pd.DataFrame, y: pd.Series, 
                   use_time_split: bool = True) -> Dict[str, float]:
        """Train LightGBM model with proper validation"""
        
        print("\\nTraining ETA prediction model...")
        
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
            # Random split
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            
        print(f"Training set: {X_train.shape[0]:,} records")
        print(f"Validation set: {X_val.shape[0]:,} records")
        
        # Configure LightGBM
        lgb_params = MODEL_CONFIG["ETA_LGBM"].copy()
        lgb_params.update({
            'objective': 'regression',
            'metric': 'mae',
            'boosting_type': 'gbdt',
            'verbose': -1
        })
        
        # Create datasets
        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
        
        # Train model with early stopping
        callbacks = [
            lgb.early_stopping(stopping_rounds=50, verbose=False),
            lgb.log_evaluation(period=100)
        ]
        
        self.model = lgb.train(
            lgb_params,
            train_data,
            valid_sets=[train_data, val_data],
            valid_names=['train', 'valid'],
            callbacks=callbacks
        )
        
        # Make predictions
        y_train_pred = self.model.predict(X_train)
        y_val_pred = self.model.predict(X_val)
        
        # Calculate metrics
        metrics = {
            'train_mae': mean_absolute_error(y_train, y_train_pred),
            'train_rmse': np.sqrt(mean_squared_error(y_train, y_train_pred)),
            'train_r2': r2_score(y_train, y_train_pred),
            'val_mae': mean_absolute_error(y_val, y_val_pred),
            'val_rmse': np.sqrt(mean_squared_error(y_val, y_val_pred)),
            'val_r2': r2_score(y_val, y_val_pred)
        }
        
        # Store feature importance
        self.feature_importance = pd.DataFrame({
            'feature': X_train.columns,
            'importance': self.model.feature_importance(importance_type='gain')
        }).sort_values('importance', ascending=False)
        
        # Store training history
        self.training_history = {
            'metrics': metrics,
            'feature_count': len(X_train.columns),
            'training_samples': len(X_train),
            'validation_samples': len(X_val),
            'best_iteration': self.model.best_iteration
        }
        
        print(f"\\nTraining Results:")
        print(f"  Training MAE: {metrics['train_mae']:.1f} seconds ({metrics['train_mae']/60:.1f} min)")
        print(f"  Validation MAE: {metrics['val_mae']:.1f} seconds ({metrics['val_mae']/60:.1f} min)")
        print(f"  Training RMSE: {metrics['train_rmse']:.1f} seconds")
        print(f"  Validation RMSE: {metrics['val_rmse']:.1f} seconds")
        print(f"  Validation R²: {metrics['val_r2']:.3f}")
        print(f"  Best iteration: {self.model.best_iteration}")
        
        return metrics
        
    def cross_validate_model(self, X: pd.DataFrame, y: pd.Series, cv_folds: int = 5) -> Dict[str, float]:
        """Perform cross-validation"""
        
        print(f"\\nPerforming {cv_folds}-fold cross-validation...")
        
        # Remove timestamp if present
        X_cv = X.drop('timestamp', axis=1) if 'timestamp' in X.columns else X
        
        # Use TimeSeriesSplit for temporal data
        cv_splitter = TimeSeriesSplit(n_splits=cv_folds)
        
        # Create a LightGBM model for CV
        lgb_params = MODEL_CONFIG["ETA_LGBM"].copy()
        lgb_params.update({
            'objective': 'regression',
            'metric': 'mae',
            'verbose': -1
        })
        
        cv_model = lgb.LGBMRegressor(**lgb_params)
        
        # Perform cross-validation
        cv_scores_mae = cross_val_score(cv_model, X_cv, y, cv=cv_splitter, 
                                       scoring='neg_mean_absolute_error')
        cv_scores_r2 = cross_val_score(cv_model, X_cv, y, cv=cv_splitter, 
                                      scoring='r2')
        
        cv_results = {
            'cv_mae_mean': -cv_scores_mae.mean(),
            'cv_mae_std': cv_scores_mae.std(),
            'cv_r2_mean': cv_scores_r2.mean(),
            'cv_r2_std': cv_scores_r2.std()
        }
        
        print(f"Cross-validation Results:")
        print(f"  MAE: {cv_results['cv_mae_mean']:.1f} ± {cv_results['cv_mae_std']:.1f} seconds")
        print(f"  R²: {cv_results['cv_r2_mean']:.3f} ± {cv_results['cv_r2_std']:.3f}")
        
        return cv_results
        
    def save_model(self, model_path: str = None) -> str:
        """Save trained model"""
        
        if model_path is None:
            model_path = self.output_dir / "eta_lgbm.pkl"
            
        # Save model
        joblib.dump(self.model, model_path)
        
        # Save metadata
        metadata = {
            'model_type': 'LightGBM_ETA_Predictor',
            'trained_on': datetime.now().isoformat(),
            'features_used': list(self.feature_importance['feature']),
            'training_history': self.training_history,
            'model_params': MODEL_CONFIG["ETA_LGBM"],
            'version': '1.0'
        }
        
        metadata_path = str(model_path).replace('.pkl', '_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
            
        print(f"Model saved to: {model_path}")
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
        plt.title('Top 20 Feature Importance - ETA Prediction Model')
        plt.xlabel('Feature Importance (Gain)')
        plt.tight_layout()
        
        importance_plot_path = self.output_dir / "eta_feature_importance.png"
        plt.savefig(importance_plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Feature importance plot saved: {importance_plot_path}")
        
        # Save feature importance as CSV
        importance_csv_path = self.output_dir / "eta_feature_importance.csv"
        self.feature_importance.to_csv(importance_csv_path, index=False)
        
    def generate_model_report(self) -> Dict[str, Any]:
        """Generate comprehensive model evaluation report"""
        
        report = {
            'model_info': {
                'type': 'LightGBM ETA Predictor',
                'version': '1.0',
                'trained_on': datetime.now().isoformat(),
                'feature_count': len(self.feature_importance),
                'training_samples': self.training_history.get('training_samples', 0),
                'validation_samples': self.training_history.get('validation_samples', 0)
            },
            'performance_metrics': self.training_history.get('metrics', {}),
            'top_features': self.feature_importance.head(10).to_dict('records'),
            'model_parameters': MODEL_CONFIG["ETA_LGBM"]
        }
        
        # Save report
        report_path = self.output_dir / "eta_model_report.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
            
        print(f"Model report saved: {report_path}")
        return report
        
    def test_model_predictions(self, X: pd.DataFrame, y: pd.Series, n_samples: int = 10) -> None:
        """Test model with sample predictions"""
        
        if self.model is None:
            print("No trained model available")
            return
            
        print(f"\\nSample Predictions (showing {n_samples} examples):")
        print("-" * 80)
        
        # Remove timestamp if present
        X_test = X.drop('timestamp', axis=1) if 'timestamp' in X.columns else X
        
        # Get random samples
        sample_idx = np.random.choice(len(X_test), min(n_samples, len(X_test)), replace=False)
        
        predictions = self.model.predict(X_test.iloc[sample_idx])
        
        for i, idx in enumerate(sample_idx):
            actual = y.iloc[idx] / 60  # Convert to minutes
            predicted = predictions[i] / 60
            error = abs(actual - predicted)
            error_pct = (error / actual) * 100 if actual > 0 else 0
            
            print(f"Sample {i+1:2d}: Actual={actual:5.1f}min, Predicted={predicted:5.1f}min, "
                  f"Error={error:5.1f}min ({error_pct:4.1f}%)")


def main():
    """Main entry point for ETA model training"""
    
    parser = argparse.ArgumentParser(description="Train ETA prediction model")
    parser.add_argument("--features", default="railops/backend/data/features/eta_features.parquet",
                       help="ETA features file")
    parser.add_argument("--output-dir", default="railops/backend/models",
                       help="Output directory for trained model")
    parser.add_argument("--cv-folds", type=int, default=5,
                       help="Number of cross-validation folds")
    parser.add_argument("--skip-cv", action="store_true",
                       help="Skip cross-validation")
    
    args = parser.parse_args()
    
    # Validate inputs
    if not os.path.exists(args.features):
        print(f"Error: Features file not found: {args.features}")
        return
        
    # Create trainer
    trainer = ETAModelTrainer(args.features, args.output_dir)
    
    print(f"ETA Model Training Configuration:")
    print(f"  Features file: {args.features}")
    print(f"  Output directory: {args.output_dir}")
    print(f"  CV folds: {args.cv_folds}")
    
    # Load data
    X, y = trainer.load_and_prepare_data()
    
    # Train model
    metrics = trainer.train_model(X, y)
    
    # Cross-validation (optional)
    if not args.skip_cv:
        cv_results = trainer.cross_validate_model(X, y, args.cv_folds)
        
    # Save model
    model_path = trainer.save_model()
    
    # Analysis
    trainer.analyze_feature_importance()
    trainer.test_model_predictions(X, y)
    
    # Generate report
    report = trainer.generate_model_report()
    
    print(f"\\n{'='*60}")
    print("ETA MODEL TRAINING COMPLETE")
    print(f"{'='*60}")
    print(f"Model saved: {model_path}")
    print(f"Validation MAE: {metrics['val_mae']:.1f} seconds ({metrics['val_mae']/60:.1f} minutes)")
    print(f"Validation R²: {metrics['val_r2']:.3f}")
    print(f"Feature importance analysis saved to output directory")


if __name__ == "__main__":
    main()