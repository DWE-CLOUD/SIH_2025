"""
Deep Learning ETA Prediction Model Training
Advanced neural network models for railway Estimated Time of Arrival prediction
Supports LSTM, Transformer, CNN-LSTM, and ensemble approaches
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional
from pathlib import Path
import argparse

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
from torch.nn.utils.rnn import pad_sequence
import torch.nn.functional as F

from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import joblib

warnings.filterwarnings('ignore')

# Add parent directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from backend.config import MODEL_CONFIG, FEATURE_CONFIG


class SequenceDataset(Dataset):
    """Dataset for sequence-based ETA prediction"""
    
    def __init__(self, sequences: np.ndarray, targets: np.ndarray, sequence_length: int = 10):
        self.sequences = torch.FloatTensor(sequences)
        self.targets = torch.FloatTensor(targets)
        self.sequence_length = sequence_length
        
    def __len__(self):
        return len(self.sequences)
        
    def __getitem__(self, idx):
        return self.sequences[idx], self.targets[idx]


class LSTMETAModel(nn.Module):
    """LSTM-based ETA prediction model"""
    
    def __init__(self, input_size: int, hidden_size: int = 128, num_layers: int = 2, 
                 dropout: float = 0.2, bidirectional: bool = True):
        super(LSTMETAModel, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True
        )
        
        # Output layers
        lstm_output_size = hidden_size * 2 if bidirectional else hidden_size
        self.fc_layers = nn.Sequential(
            nn.Linear(lstm_output_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )
        
    def forward(self, x):
        # x shape: (batch_size, sequence_length, input_size)
        lstm_out, _ = self.lstm(x)
        
        # Use last output
        if self.bidirectional:
            last_output = lstm_out[:, -1, :]
        else:
            last_output = lstm_out[:, -1, :]
            
        output = self.fc_layers(last_output)
        return output.squeeze()


class TransformerETAModel(nn.Module):
    """Transformer-based ETA prediction model"""
    
    def __init__(self, input_size: int, d_model: int = 128, nhead: int = 8, 
                 num_layers: int = 6, dropout: float = 0.1):
        super(TransformerETAModel, self).__init__()
        
        self.d_model = d_model
        self.input_projection = nn.Linear(input_size, d_model)
        
        # Positional encoding
        self.pos_encoding = nn.Parameter(torch.randn(1000, d_model))
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output layers
        self.fc_layers = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )
        
    def forward(self, x):
        # x shape: (batch_size, sequence_length, input_size)
        batch_size, seq_len, _ = x.shape
        
        # Project to d_model
        x = self.input_projection(x)
        
        # Add positional encoding
        x = x + self.pos_encoding[:seq_len, :].unsqueeze(0)
        
        # Transformer encoding
        x = self.transformer(x)
        
        # Use mean pooling over sequence
        x = x.mean(dim=1)
        
        output = self.fc_layers(x)
        return output.squeeze()


class CNNLSTMETAModel(nn.Module):
    """CNN-LSTM hybrid model for ETA prediction"""
    
    def __init__(self, input_size: int, cnn_channels: List[int] = [32, 64], 
                 lstm_hidden: int = 128, dropout: float = 0.2):
        super(CNNLSTMETAModel, self).__init__()
        
        # CNN feature extraction
        self.cnn_layers = nn.ModuleList()
        in_channels = 1
        
        for out_channels in cnn_channels:
            self.cnn_layers.append(
                nn.Sequential(
                    nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1),
                    nn.ReLU(),
                    nn.BatchNorm1d(out_channels),
                    nn.Dropout(dropout)
                )
            )
            in_channels = out_channels
            
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=cnn_channels[-1],
            hidden_size=lstm_hidden,
            num_layers=2,
            dropout=dropout,
            bidirectional=True,
            batch_first=True
        )
        
        # Output layers
        self.fc_layers = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )
        
    def forward(self, x):
        # x shape: (batch_size, sequence_length, input_size)
        batch_size, seq_len, input_size = x.shape
        
        # Reshape for CNN: (batch_size, channels=1, sequence_length * input_size)
        x = x.view(batch_size, 1, -1)
        
        # CNN feature extraction
        for cnn_layer in self.cnn_layers:
            x = cnn_layer(x)
            
        # Reshape back for LSTM: (batch_size, new_seq_len, channels)
        x = x.transpose(1, 2)  # (batch_size, new_seq_len, channels)
        
        # LSTM processing
        lstm_out, _ = self.lstm(x)
        
        # Use last output
        last_output = lstm_out[:, -1, :]
        
        output = self.fc_layers(last_output)
        return output.squeeze()


class DeepETAModelTrainer:
    """Advanced deep learning trainer for ETA prediction"""
    
    def __init__(self, features_file: str, output_dir: str, model_type: str = "lstm"):
        self.features_file = features_file
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.model_type = model_type.lower()
        
        # Device configuration
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Model and training components
        self.model = None
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self.training_history = {}
        
    def prepare_sequence_data(self, X: pd.DataFrame, y: pd.Series, 
                            sequence_length: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare sequential data for time-series models"""
        
        print(f"Preparing sequence data with length {sequence_length}...")
        
        # Sort by train_id and timestamp
        if 'train_id' in X.columns and 'timestamp' in X.columns:
            X_with_target = X.copy()
            X_with_target['target'] = y
            X_with_target = X_with_target.sort_values(['train_id', 'timestamp'])
            
            sequences = []
            targets = []
            
            for train_id, train_data in X_with_target.groupby('train_id'):
                train_data = train_data.drop(['train_id', 'timestamp'], axis=1, errors='ignore')
                
                # Create sequences for this train
                for i in range(len(train_data) - sequence_length + 1):
                    seq_X = train_data.iloc[i:i+sequence_length].drop('target', axis=1).values
                    seq_y = train_data.iloc[i+sequence_length-1]['target']
                    
                    sequences.append(seq_X)
                    targets.append(seq_y)
                    
            sequences = np.array(sequences)
            targets = np.array(targets)
            
        else:
            # Simple sequential approach
            X_vals = X.drop(['train_id', 'timestamp'], axis=1, errors='ignore').values
            y_vals = y.values
            
            sequences = []
            targets = []
            
            for i in range(len(X_vals) - sequence_length + 1):
                sequences.append(X_vals[i:i+sequence_length])
                targets.append(y_vals[i+sequence_length-1])
                
            sequences = np.array(sequences)
            targets = np.array(targets)
            
        print(f"Created {len(sequences)} sequences of shape {sequences.shape}")
        return sequences, targets
        
    def create_model(self, input_size: int) -> nn.Module:
        """Create the specified model architecture"""
        
        if self.model_type == "lstm":
            model = LSTMETAModel(
                input_size=input_size,
                hidden_size=128,
                num_layers=2,
                dropout=0.2,
                bidirectional=True
            )
        elif self.model_type == "transformer":
            model = TransformerETAModel(
                input_size=input_size,
                d_model=128,
                nhead=8,
                num_layers=4,
                dropout=0.1
            )
        elif self.model_type == "cnn_lstm":
            model = CNNLSTMETAModel(
                input_size=input_size,
                cnn_channels=[32, 64],
                lstm_hidden=128,
                dropout=0.2
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
            
        return model.to(self.device)
        
    def train_model(self, X: pd.DataFrame, y: pd.Series, 
                   sequence_length: int = 10, epochs: int = 100, 
                   batch_size: int = 32, learning_rate: float = 0.001) -> Dict[str, float]:
        """Train the deep learning model"""
        
        print(f"Training {self.model_type.upper()} model...")
        
        # Prepare sequence data
        sequences, targets = self.prepare_sequence_data(X, y, sequence_length)
        
        # Scale features and targets
        seq_shape = sequences.shape
        sequences_flat = sequences.reshape(-1, seq_shape[-1])
        sequences_scaled = self.scaler_X.fit_transform(sequences_flat)
        sequences_scaled = sequences_scaled.reshape(seq_shape)
        
        targets_scaled = self.scaler_y.fit_transform(targets.reshape(-1, 1)).flatten()
        
        # Train-validation split
        train_size = int(0.8 * len(sequences))
        X_train = sequences_scaled[:train_size]
        X_val = sequences_scaled[train_size:]
        y_train = targets_scaled[:train_size]
        y_val = targets_scaled[train_size:]
        
        print(f"Training sequences: {X_train.shape}")
        print(f"Validation sequences: {X_val.shape}")
        
        # Create data loaders
        train_dataset = SequenceDataset(X_train, y_train)
        val_dataset = SequenceDataset(X_val, y_val)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # Create model
        input_size = X_train.shape[-1]
        self.model = self.create_model(input_size)
        
        # Loss function and optimizer
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
        
        # Training loop
        train_losses = []
        val_losses = []
        best_val_loss = float('inf')
        patience = 20
        patience_counter = 0
        
        for epoch in range(epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                optimizer.step()
                train_loss += loss.item()
                
            train_loss /= len(train_loader)
            
            # Validation phase
            self.model.eval()
            val_loss = 0.0
            
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                    outputs = self.model(batch_X)
                    loss = criterion(outputs, batch_y)
                    val_loss += loss.item()
                    
            val_loss /= len(val_loader)
            
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            
            # Learning rate scheduling
            scheduler.step(val_loss)
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model
                torch.save(self.model.state_dict(), self.output_dir / f"best_{self.model_type}_model.pt")
            else:
                patience_counter += 1
                
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch}")
                break
                
            if epoch % 10 == 0:
                print(f"Epoch {epoch}/{epochs} - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
                
        # Load best model
        self.model.load_state_dict(torch.load(self.output_dir / f"best_{self.model_type}_model.pt"))
        
        # Calculate final metrics
        self.model.eval()
        with torch.no_grad():
            # Training predictions
            train_preds = []
            for batch_X, _ in DataLoader(train_dataset, batch_size=batch_size):
                batch_X = batch_X.to(self.device)
                outputs = self.model(batch_X)
                train_preds.extend(outputs.cpu().numpy())
                
            # Validation predictions
            val_preds = []
            for batch_X, _ in DataLoader(val_dataset, batch_size=batch_size):
                batch_X = batch_X.to(self.device)
                outputs = self.model(batch_X)
                val_preds.extend(outputs.cpu().numpy())
                
        # Inverse transform predictions and targets
        train_preds = self.scaler_y.inverse_transform(np.array(train_preds).reshape(-1, 1)).flatten()
        val_preds = self.scaler_y.inverse_transform(np.array(val_preds).reshape(-1, 1)).flatten()
        y_train_orig = self.scaler_y.inverse_transform(y_train.reshape(-1, 1)).flatten()
        y_val_orig = self.scaler_y.inverse_transform(y_val.reshape(-1, 1)).flatten()
        
        # Calculate metrics
        metrics = {
            'train_mae': mean_absolute_error(y_train_orig, train_preds),
            'train_rmse': np.sqrt(mean_squared_error(y_train_orig, train_preds)),
            'train_r2': r2_score(y_train_orig, train_preds),
            'val_mae': mean_absolute_error(y_val_orig, val_preds),
            'val_rmse': np.sqrt(mean_squared_error(y_val_orig, val_preds)),
            'val_r2': r2_score(y_val_orig, val_preds),
            'epochs_trained': len(train_losses),
            'best_val_loss': best_val_loss
        }
        
        # Store training history
        self.training_history = {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'metrics': metrics,
            'model_type': self.model_type,
            'sequence_length': sequence_length,
            'epochs': epochs,
            'batch_size': batch_size,
            'learning_rate': learning_rate
        }
        
        print(f"\\nTraining Results:")
        print(f"  Training MAE: {metrics['train_mae']:.1f} seconds ({metrics['train_mae']/60:.1f} min)")
        print(f"  Validation MAE: {metrics['val_mae']:.1f} seconds ({metrics['val_mae']/60:.1f} min)")
        print(f"  Training RMSE: {metrics['train_rmse']:.1f} seconds")
        print(f"  Validation RMSE: {metrics['val_rmse']:.1f} seconds")
        print(f"  Validation R²: {metrics['val_r2']:.3f}")
        print(f"  Epochs trained: {metrics['epochs_trained']}")
        
        return metrics
        
    def save_model(self, model_path: str = None) -> str:
        """Save the trained model and metadata"""
        
        if model_path is None:
            model_path = self.output_dir / f"deep_eta_{self.model_type}.pt"
            
        # Save model state dict
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'scaler_X': self.scaler_X,
            'scaler_y': self.scaler_y,
            'model_type': self.model_type,
            'input_size': list(self.model.parameters())[0].shape[1] if self.model_type == "transformer" else None
        }, model_path)
        
        # Save metadata
        metadata = {
            'model_type': f'Deep_{self.model_type.upper()}_ETA_Predictor',
            'framework': 'PyTorch',
            'trained_on': datetime.now().isoformat(),
            'training_history': self.training_history,
            'device_used': str(self.device),
            'version': '1.0'
        }
        
        metadata_path = str(model_path).replace('.pt', '_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
            
        print(f"Model saved to: {model_path}")
        print(f"Metadata saved to: {metadata_path}")
        
        return str(model_path)
        
    def plot_training_history(self):
        """Plot training curves"""
        
        if not self.training_history:
            return
            
        plt.figure(figsize=(12, 4))
        
        # Loss curves
        plt.subplot(1, 2, 1)
        plt.plot(self.training_history['train_losses'], label='Training Loss')
        plt.plot(self.training_history['val_losses'], label='Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title(f'{self.model_type.upper()} Training Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Metrics comparison
        plt.subplot(1, 2, 2)
        metrics = self.training_history['metrics']
        train_metrics = [metrics['train_mae'], metrics['train_rmse'], metrics['train_r2']]
        val_metrics = [metrics['val_mae'], metrics['val_rmse'], metrics['val_r2']]
        metric_names = ['MAE', 'RMSE', 'R²']
        
        x = np.arange(len(metric_names))
        width = 0.35
        
        plt.bar(x - width/2, train_metrics, width, label='Training')
        plt.bar(x + width/2, val_metrics, width, label='Validation')
        plt.xlabel('Metrics')
        plt.ylabel('Value')
        plt.title('Training vs Validation Metrics')
        plt.xticks(x, metric_names)
        plt.legend()
        
        plt.tight_layout()
        
        plot_path = self.output_dir / f"deep_eta_{self.model_type}_training.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Training plots saved: {plot_path}")


def load_and_prepare_data(features_file: str) -> Tuple[pd.DataFrame, pd.Series]:
    """Load and prepare data for deep learning"""
    
    print("Loading ETA training data for deep learning...")
    df = pd.read_parquet(features_file)
    
    print(f"Loaded {len(df):,} records")
    print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    
    # Remove outliers
    eta_target = df['eta_next_checkpoint_sec']
    q99 = eta_target.quantile(0.99)
    q01 = eta_target.quantile(0.01)
    
    before_outlier_removal = len(df)
    df = df[(eta_target >= q01) & (eta_target <= q99)]
    print(f"Removed {before_outlier_removal - len(df):,} outliers")
    
    # Prepare features (use all available numeric features)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    exclude_cols = ['eta_next_checkpoint_sec']
    feature_cols = [col for col in numeric_cols if col not in exclude_cols]
    
    X = df[feature_cols + ['train_id', 'timestamp']].copy()
    y = df['eta_next_checkpoint_sec']
    
    # Handle missing values
    for col in feature_cols:
        X[col] = X[col].fillna(X[col].median())
        
    print(f"Using {len(feature_cols)} features for deep learning")
    print(f"Target statistics: mean={y.mean():.1f}s, std={y.std():.1f}s")
    
    return X, y


def main():
    """Main entry point for deep learning ETA model training"""
    
    parser = argparse.ArgumentParser(description="Train deep learning ETA prediction model")
    parser.add_argument("--features", default="railops/backend/data/features/eta_features.parquet",
                       help="ETA features file")
    parser.add_argument("--output-dir", default="railops/backend/models",
                       help="Output directory for trained model")
    parser.add_argument("--model-type", choices=['lstm', 'transformer', 'cnn_lstm'], 
                       default='lstm', help="Model architecture")
    parser.add_argument("--sequence-length", type=int, default=10,
                       help="Sequence length for time-series modeling")
    parser.add_argument("--epochs", type=int, default=100,
                       help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32,
                       help="Training batch size")
    parser.add_argument("--learning-rate", type=float, default=0.001,
                       help="Learning rate")
    
    args = parser.parse_args()
    
    # Validate inputs
    if not os.path.exists(args.features):
        print(f"Error: Features file not found: {args.features}")
        return
        
    # Create trainer
    trainer = DeepETAModelTrainer(args.features, args.output_dir, args.model_type)
    
    print(f"Deep Learning ETA Model Training Configuration:")
    print(f"  Features file: {args.features}")
    print(f"  Output directory: {args.output_dir}")
    print(f"  Model type: {args.model_type}")
    print(f"  Sequence length: {args.sequence_length}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.learning_rate}")
    
    # Load data
    X, y = load_and_prepare_data(args.features)
    
    # Train model
    metrics = trainer.train_model(
        X, y,
        sequence_length=args.sequence_length,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate
    )
    
    # Save model
    model_path = trainer.save_model()
    
    # Generate training plots
    trainer.plot_training_history()
    
    print(f"\\n{'='*60}")
    print(f"DEEP LEARNING {args.model_type.upper()} ETA MODEL TRAINING COMPLETE")
    print(f"{'='*60}")
    print(f"Model saved: {model_path}")
    print(f"Validation MAE: {metrics['val_mae']:.1f} seconds ({metrics['val_mae']/60:.1f} minutes)")
    print(f"Validation RMSE: {metrics['val_rmse']:.1f} seconds")
    print(f"Validation R²: {metrics['val_r2']:.3f}")
    print(f"Epochs trained: {metrics['epochs_trained']}")


if __name__ == "__main__":
    main()