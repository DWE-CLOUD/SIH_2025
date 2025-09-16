# Railway Operations ML Pipeline Makefile
# Automates data generation, feature engineering, model training, and serving

.PHONY: help clean install data features models serve registry health test all install-dl install-all models-dl models-ensemble models-all models-comprehensive train-orchestrator system-check pipeline-dl pipeline-eta pipeline-conflict compare-models benchmark train-lstm-eta train-transformer-eta train-attention-conflict check-gpu topology monitor-data test-eta-models test-conflict-models serve-dev

# Default target
help:
	@echo "Railway Operations ML Pipeline"
	@echo ""
	@echo "Available targets:"
	@echo "  install-dl  - Install deep learning dependencies (PyTorch, etc.)"
	@echo "  install-all - Install all dependencies including deep learning"
	@echo "  data        - Generate synthetic training data"
	@echo "  features    - Build feature datasets from raw data"
	@echo "  models      - Train traditional ML models (LightGBM, XGBoost)"
	@echo "  models-dl   - Train deep learning models (LSTM, Transformer, etc.)"
	@echo "  models-ensemble - Train ensemble models (voting, stacking)"
	@echo "  models-all  - Train all model types"
	@echo "  models-comprehensive - Train all approaches comprehensively"
	@echo "  registry    - Manage model registry"
	@echo "  serve       - Start API server"
	@echo "  health      - Check system health"
	@echo "  test        - Run API tests"
	@echo "  clean       - Clean generated files"
	@echo "  all         - Run complete pipeline"
	@echo ""
	@echo "Deep Learning Pipelines:"
	@echo "  train-orchestrator   - Run deep learning orchestrator"
	@echo "  pipeline-dl          - Full deep learning pipeline (ETA + Conflict)"
	@echo "  pipeline-eta         - ETA-only deep learning pipeline"
	@echo "  pipeline-conflict    - Conflict-only deep learning pipeline"
	@echo "  system-check         - Complete system and GPU check"
	@echo ""
	@echo "Individual Model Training:"
	@echo "  train-lstm-eta        - Train LSTM ETA model"
	@echo "  train-transformer-eta - Train Transformer ETA model"
	@echo "  train-attention-conflict - Train Attention conflict model"
	@echo "  check-gpu            - Check GPU availability"
	@echo ""
	@echo "Model Comparison & Testing:"
	@echo "  compare-models       - Generate model comparison report"
	@echo "  benchmark           - Run comprehensive model benchmark"
	@echo "  test-eta-models     - Test ETA model availability"
	@echo "  test-conflict-models - Test conflict model availability"
	@echo ""

# Configuration
PYTHON = .venv/Scripts/python.exe
DATA_DIR = railops/backend/data
MODELS_DIR = railops/backend/models
START_DATE = 2020-01-01
MONTHS = 12
API_HOST = 127.0.0.1
API_PORT = 8000

# Install dependencies
install:
	@echo "Setting up virtual environment and installing dependencies..."
	python -m venv .venv
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install pandas numpy scikit-learn lightgbm xgboost fastapi uvicorn pyarrow pydantic
	@echo "Dependencies installed successfully"

# Install deep learning dependencies
install-dl:
	@echo "Installing deep learning dependencies..."
	$(PYTHON) -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
	$(PYTHON) -m pip install torch-geometric
	$(PYTHON) -m pip install matplotlib seaborn
	@echo "Deep learning dependencies installed successfully"

# Install all dependencies
install-all: install install-dl

# Generate synthetic data
data:
	@echo "Generating synthetic training data..."
	$(PYTHON) railops/backend/scripts/generate_synth.py \
		--start-date $(START_DATE) \
		--months $(MONTHS) \
		--time-step 60 \
		--output-dir $(DATA_DIR)/synth_$(MONTHS)month
	@echo "Synthetic data generation complete"

# Build feature datasets
features: data
	@echo "Building feature datasets..."
	$(PYTHON) railops/backend/scripts/build_features.py \
		--data-dir $(DATA_DIR)/synth_$(MONTHS)month \
		--output-dir $(DATA_DIR)/features
	@echo "Feature engineering complete"

# Train ML models
models: features
	@echo "Training ML models..."
	mkdir -p $(MODELS_DIR)
	$(PYTHON) railops/backend/scripts/train_eta.py \
		--features-file $(DATA_DIR)/features/eta_features.parquet \
		--output-dir $(MODELS_DIR)
	$(PYTHON) railops/backend/scripts/train_conflict.py \
		--features-file $(DATA_DIR)/features/conflict_features.parquet \
		--output-dir $(MODELS_DIR)
	@echo "Model training complete"

# Train deep learning models
models-dl: features
	@echo "Training deep learning models..."
	mkdir -p $(MODELS_DIR)
	$(PYTHON) railops/backend/scripts/train_deep_eta.py \
		--features $(DATA_DIR)/features/eta_features.parquet \
		--output-dir $(MODELS_DIR) \
		--model-type lstm \
		--epochs 50
	$(PYTHON) railops/backend/scripts/train_deep_conflict.py \
		--features $(DATA_DIR)/features/conflict_features.parquet \
		--output-dir $(MODELS_DIR) \
		--model-type attention \
		--epochs 50
	@echo "Deep learning model training complete"

# Train ensemble models
models-ensemble: features
	@echo "Training ensemble models..."
	mkdir -p $(MODELS_DIR)
	$(PYTHON) railops/backend/scripts/train_ensemble.py \
		--eta-features $(DATA_DIR)/features/eta_features.parquet \
		--conflict-features $(DATA_DIR)/features/conflict_features.parquet \
		--output-dir $(MODELS_DIR) \
		--train-eta --train-conflict
	@echo "Ensemble model training complete"

# Train all model types
models-all: models models-dl models-ensemble

# Manage model registry
registry:
	@echo "Model Registry Management:"
	@echo "  List models:    make registry-list"
	@echo "  Model health:   make registry-health"
	@echo "  Export info:    make registry-export"

registry-list: models
	@echo "Listing registered models..."
	$(PYTHON) $(MODELS_DIR)/registry.py --models-dir $(MODELS_DIR) list

registry-health: models
	@echo "Checking model health..."
	$(PYTHON) $(MODELS_DIR)/registry.py --models-dir $(MODELS_DIR) health

registry-export: models
	@echo "Exporting registry information..."
	$(PYTHON) $(MODELS_DIR)/registry.py --models-dir $(MODELS_DIR) export

# Start API server
serve: models
	@echo "Starting API server on $(API_HOST):$(API_PORT)..."
	$(PYTHON) railops/backend/api.py --host $(API_HOST) --port $(API_PORT)

# Start development server with auto-reload
serve-dev: models
	@echo "Starting development API server with auto-reload..."
	$(PYTHON) railops/backend/api.py --host $(API_HOST) --port $(API_PORT) --reload

# Check system health
health:
	@echo "Checking system health..."
	@echo "1. Checking Python environment..."
	$(PYTHON) --version
	@echo "2. Checking data directory..."
	@if exist "$(DATA_DIR)" (echo "Data directory exists") else (echo "Data directory missing")
	@echo "3. Checking models directory..."
	@if exist "$(MODELS_DIR)" (echo "Models directory exists") else (echo "Models directory missing")
	@echo "4. Testing model registry..."
	$(PYTHON) -c "from railops.backend.models.registry import get_registry; r = get_registry('$(MODELS_DIR)'); print(f'Registry loaded: {len(r.list_models())} models')"

# Test specific models
test-eta-models:
	@echo "Testing ETA prediction models..."
	@if exist "$(MODELS_DIR)\eta_lgbm.pkl" (echo "✓ Traditional LightGBM ETA model available") else (echo "✗ LightGBM ETA model missing")
	@if exist "$(MODELS_DIR)\deep_eta_lstm.pt" (echo "✓ Deep Learning LSTM ETA model available") else (echo "✗ LSTM ETA model missing")
	@if exist "$(MODELS_DIR)\eta_ensemble_stacking.pkl" (echo "✓ Ensemble ETA model available") else (echo "✗ Ensemble ETA model missing")

test-conflict-models:
	@echo "Testing conflict detection models..."
	@if exist "$(MODELS_DIR)\conflict_xgb.pkl" (echo "✓ Traditional XGBoost conflict model available") else (echo "✗ XGBoost conflict model missing")
	@if exist "$(MODELS_DIR)\deep_conflict_attention.pt" (echo "✓ Deep Learning attention conflict model available") else (echo "✗ Attention conflict model missing")
	@if exist "$(MODELS_DIR)\conflict_ensemble_stacking.pkl" (echo "✓ Ensemble conflict model available") else (echo "✗ Ensemble conflict model missing")

# Check GPU availability
check-gpu:
	@echo "Checking GPU availability for deep learning..."
	$(PYTHON) -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')" || echo "PyTorch not installed"

# Train specific model types
train-lstm-eta:
	@echo "Training LSTM ETA model..."
	$(PYTHON) railops/backend/scripts/train_deep_eta.py \
		--features $(DATA_DIR)/features/eta_features.parquet \
		--output-dir $(MODELS_DIR) \
		--model-type lstm \
		--epochs 100 \
		--batch-size 64

train-transformer-eta:
	@echo "Training Transformer ETA model..."
	$(PYTHON) railops/backend/scripts/train_deep_eta.py \
		--features $(DATA_DIR)/features/eta_features.parquet \
		--output-dir $(MODELS_DIR) \
		--model-type transformer \
		--epochs 100 \
		--batch-size 32

train-attention-conflict:
	@echo "Training Attention conflict model..."
	$(PYTHON) railops/backend/scripts/train_deep_conflict.py \
		--features $(DATA_DIR)/features/conflict_features.parquet \
		--output-dir $(MODELS_DIR) \
		--model-type attention \
		--epochs 100 \
		--batch-size 32

# Monitor data generation
monitor-data:
	@echo "Monitoring data generation progress..."
	@if exist "$(DATA_DIR)\synth_$(MONTHS)month" (
		for /f %%i in ('dir /b "$(DATA_DIR)\synth_$(MONTHS)month\*.parquet" 2^>nul ^| find /c ".parquet"') do echo Data files generated: %%i
	) else (
		echo "No data generation in progress"
	)

# Quick topology generation
topology:
	@echo "Generating network topology..."
	$(PYTHON) -c "from railops.backend.core.topology import TopologyGenerator; g = TopologyGenerator(); print('Topology generated:', len(g.generate_topology()['blocks']), 'blocks')"

# Clean generated files
clean:
	@echo "Cleaning generated files..."
	rmdir /s /q $(DATA_DIR)\synth_* 2>nul || echo "No synthetic data directories to clean"
	rmdir /s /q $(DATA_DIR)\features 2>nul || echo "No features directory to clean"
	del /q $(MODELS_DIR)\*.pkl $(MODELS_DIR)\*.json 2>nul || echo "No model files to clean"
	@echo "Cleanup complete"

# Run complete pipeline
all: install data features models registry-health
	@echo "Complete pipeline execution finished"
	@echo "Ready to serve API with: make serve"

# Run complete pipeline with deep learning
all-dl: install-all data features models-all registry-health
	@echo "Complete deep learning pipeline execution finished"
	@echo "Ready to serve API with: make serve"

# Deep learning orchestrator
train-orchestrator:
	@echo "Running deep learning orchestrator..."
	cd railops/backend && $(PYTHON) train_deep_orchestrator.py

# GPU and system check
system-check:
	@echo "Complete system and GPU check..."
	cd railops/backend && $(PYTHON) train_deep_orchestrator.py --gpu-check

# Full deep learning pipeline
pipeline-dl:
	@echo "Running full deep learning pipeline (ETA + Conflict)..."
	cd railops/backend && $(PYTHON) train_deep_orchestrator.py --tasks eta conflict

# ETA-only deep learning pipeline
pipeline-eta:
	@echo "Running ETA-only deep learning pipeline..."
	cd railops/backend && $(PYTHON) train_deep_orchestrator.py --tasks eta

# Conflict-only deep learning pipeline
pipeline-conflict:
	@echo "Running conflict-only deep learning pipeline..."
	cd railops/backend && $(PYTHON) train_deep_orchestrator.py --tasks conflict

# Comprehensive model training (all approaches)
models-comprehensive: models models-dl models-ensemble
	@echo "All model approaches trained successfully"

# Performance comparison
compare-models:
	@echo "Generating model comparison report..."
	cd railops/backend && $(PYTHON) -c "from train_deep_orchestrator import DeepLearningOrchestrator; orch = DeepLearningOrchestrator(); print('Report:', orch.generate_training_report())"

# Model benchmarking
benchmark:
	@echo "Running comprehensive model benchmark..."
	$(MAKE) models
	$(MAKE) models-dl
	$(MAKE) models-ensemble
	$(MAKE) compare-models
	@echo "Benchmark complete"