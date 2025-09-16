# Railway Operations ML Pipeline Makefile
# Automates data generation, feature engineering, model training, and deployment

.PHONY: help clean data features models serve test all

# Python executable (configured for virtual environment)
PYTHON := D:/WORKSPACE/PYTHON/AIRAIL/.venv/Scripts/python.exe

# Directories
DATA_DIR := railops/backend/data
FEATURES_DIR := $(DATA_DIR)/features
MODELS_DIR := railops/backend/models
SYNTH_DIR := $(DATA_DIR)/synth_1year

# Configuration
TOPOLOGY_FILE := $(DATA_DIR)/topology.json
START_DATE := 2020-01-01
MONTHS := 12
TIME_STEP := 60

help:
	@echo "Railway Operations ML Pipeline"
	@echo "=============================="
	@echo ""
	@echo "Available targets:"
	@echo "  data        - Generate synthetic railway operations data (1 year)"
	@echo "  features    - Build ML features from synthetic data"
	@echo "  eta-model   - Train ETA prediction model (LightGBM)"
	@echo "  conflict-model - Train conflict detection model (XGBoost)"
	@echo "  models      - Train both ETA and conflict models"
	@echo "  serve       - Start FastAPI backend server"
	@echo "  test        - Run model validation tests"
	@echo "  clean       - Clean generated data and models"
	@echo "  all         - Complete pipeline (data + features + models)"
	@echo ""
	@echo "Quick start:"
	@echo "  make data     # Generate synthetic data (takes ~2-3 hours)"
	@echo "  make features # Extract ML features (takes ~30 minutes)"
	@echo "  make models   # Train both models (takes ~15 minutes)"
	@echo ""

# Generate synthetic data
data:
	@echo "Generating $(MONTHS) months of synthetic railway data..."
	@echo "This may take 2-3 hours depending on your system"
	$(PYTHON) railops/backend/scripts/generate_synth.py \
		--start-date $(START_DATE) \
		--months $(MONTHS) \
		--time-step $(TIME_STEP) \
		--output-dir $(SYNTH_DIR) \
		--topology $(TOPOLOGY_FILE)
	@echo "Data generation complete!"

# Check if synthetic data exists
check-data:
	@if [ ! -d "$(SYNTH_DIR)" ]; then \
		echo "Error: Synthetic data not found. Run 'make data' first."; \
		exit 1; \
	fi
	@if [ ! -f "$(SYNTH_DIR)/consolidated_train_positions.parquet" ]; then \
		echo "Error: Consolidated data files not found. Data generation may have failed."; \
		exit 1; \
	fi
	@echo "Synthetic data found: $(SYNTH_DIR)"

# Build ML features
features: check-data
	@echo "Building ML features from synthetic data..."
	@mkdir -p $(FEATURES_DIR)
	$(PYTHON) railops/backend/scripts/build_features.py \
		--data-dir $(SYNTH_DIR) \
		--topology $(TOPOLOGY_FILE) \
		--output-dir $(FEATURES_DIR)
	@echo "Feature engineering complete!"

# Check if features exist
check-features:
	@if [ ! -f "$(FEATURES_DIR)/eta_features.parquet" ]; then \
		echo "Error: ETA features not found. Run 'make features' first."; \
		exit 1; \
	fi
	@if [ ! -f "$(FEATURES_DIR)/conflict_features.parquet" ]; then \
		echo "Error: Conflict features not found. Run 'make features' first."; \
		exit 1; \
	fi
	@echo "Features found: $(FEATURES_DIR)"

# Train ETA prediction model
eta-model: check-features
	@echo "Training ETA prediction model (LightGBM)..."
	@mkdir -p $(MODELS_DIR)
	$(PYTHON) railops/backend/scripts/train_eta.py \
		--features $(FEATURES_DIR)/eta_features.parquet \
		--output-dir $(MODELS_DIR) \
		--cv-folds 5
	@echo "ETA model training complete!"

# Train conflict detection model
conflict-model: check-features
	@echo "Training conflict detection model (XGBoost)..."
	@mkdir -p $(MODELS_DIR)
	$(PYTHON) railops/backend/scripts/train_conflict.py \
		--features $(FEATURES_DIR)/conflict_features.parquet \
		--output-dir $(MODELS_DIR) \
		--cv-folds 5 \
		--optimize-threshold
	@echo "Conflict model training complete!"

# Train both models
models: eta-model conflict-model
	@echo "All models trained successfully!"
	@echo "Model files:"
	@ls -la $(MODELS_DIR)/*.pkl || echo "No .pkl files found"
	@ls -la $(MODELS_DIR)/*.json || echo "No .json files found"

# Check if models exist
check-models:
	@if [ ! -f "$(MODELS_DIR)/eta_lgbm.pkl" ]; then \
		echo "Error: ETA model not found. Run 'make eta-model' first."; \
		exit 1; \
	fi
	@if [ ! -f "$(MODELS_DIR)/conflict_xgb.pkl" ]; then \
		echo "Error: Conflict model not found. Run 'make conflict-model' first."; \
		exit 1; \
	fi
	@echo "Models found: $(MODELS_DIR)"

# Start FastAPI server
serve: check-models
	@echo "Starting FastAPI backend server..."
	$(PYTHON) -m uvicorn railops.backend.api.main:app --reload --port 8000

# Run tests
test:
	@echo "Running model validation tests..."
	$(PYTHON) -m pytest railops/backend/tests/ -v

# Generate small test dataset (for quick testing)
test-data:
	@echo "Generating small test dataset (3 days)..."
	$(PYTHON) railops/backend/scripts/generate_synth.py \
		--start-date 2020-01-01 \
		--months 1 \
		--time-step 120 \
		--output-dir $(DATA_DIR)/synth_test

# Complete pipeline
all: data features models
	@echo ""
	@echo "=========================================="
	@echo "COMPLETE PIPELINE EXECUTION FINISHED!"
	@echo "=========================================="
	@echo ""
	@echo "Generated:"
	@echo "  ✓ $(MONTHS) months of synthetic data"
	@echo "  ✓ ML features for training"
	@echo "  ✓ ETA prediction model (LightGBM)"
	@echo "  ✓ Conflict detection model (XGBoost)"
	@echo ""
	@echo "Next steps:"
	@echo "  make serve    # Start the API server"
	@echo "  make test     # Run validation tests"
	@echo ""

# Clean generated files
clean:
	@echo "Cleaning generated data and models..."
	rm -rf $(DATA_DIR)/synth_*
	rm -rf $(FEATURES_DIR)
	rm -rf $(MODELS_DIR)/*.pkl
	rm -rf $(MODELS_DIR)/*.json
	rm -rf $(MODELS_DIR)/*.png
	rm -rf $(MODELS_DIR)/*.csv
	@echo "Clean complete!"

# Show data statistics
stats:
	@echo "Data Statistics:"
	@echo "================"
	@if [ -d "$(SYNTH_DIR)" ]; then \
		echo "Synthetic data directory: $(SYNTH_DIR)"; \
		du -sh $(SYNTH_DIR) 2>/dev/null || echo "Could not calculate size"; \
		find $(SYNTH_DIR) -name "*.parquet" -type f | wc -l | xargs echo "Parquet files:"; \
	else \
		echo "No synthetic data found"; \
	fi
	@echo ""
	@if [ -d "$(FEATURES_DIR)" ]; then \
		echo "Features directory: $(FEATURES_DIR)"; \
		ls -lh $(FEATURES_DIR)/*.parquet 2>/dev/null || echo "No feature files found"; \
	else \
		echo "No features found"; \
	fi
	@echo ""
	@if [ -d "$(MODELS_DIR)" ]; then \
		echo "Models directory: $(MODELS_DIR)"; \
		ls -lh $(MODELS_DIR)/*.pkl 2>/dev/null || echo "No model files found"; \
	else \
		echo "No models found"; \
	fi

# Development helpers
install-deps:
	@echo "Installing Python dependencies..."
	$(PYTHON) -m pip install -r requirements.txt

dev-setup: install-deps
	@echo "Setting up development environment..."
	@mkdir -p $(DATA_DIR) $(FEATURES_DIR) $(MODELS_DIR)
	@echo "Development environment ready!"