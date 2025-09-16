"""
FastAPI Web Service - REST API for Railway Operations ML
Provides real-time ETA predictions and conflict detection
"""

import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import logging
from pydantic import BaseModel, Field
import asyncio

from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn

from backend.models.registry import get_registry, ModelRegistry
from backend.core.twin import Twin
from backend.core.topology import TopologyGenerator

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Railway Operations ML API",
    description="Real-time ETA predictions and conflict detection for railway operations",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global instances
model_registry: Optional[ModelRegistry] = None
digital_twin: Optional[Twin] = None
topology_data: Optional[Dict] = None


# Pydantic models for request/response
class TrainState(BaseModel):
    """Train state information"""
    train_id: str
    block_id: str
    position: float = Field(..., ge=0.0, le=1.0, description="Position in block (0-1)")
    speed: float = Field(..., ge=0.0, description="Current speed")
    destination: str
    passenger_count: int = Field(..., ge=0)
    

class ETARequest(BaseModel):
    """ETA prediction request"""
    train_states: List[TrainState]
    target_stations: List[str]
    current_time: Optional[str] = None  # ISO format
    weather_conditions: str = "clear"
    

class ConflictRequest(BaseModel):
    """Conflict detection request"""
    train_states: List[TrainState]
    time_horizon: int = Field(default=30, ge=1, le=120, description="Minutes to look ahead")
    current_time: Optional[str] = None


class PredictionResponse(BaseModel):
    """Base prediction response"""
    timestamp: str
    model_used: str
    success: bool
    message: Optional[str] = None


class ETAResponse(PredictionResponse):
    """ETA prediction response"""
    predictions: List[Dict[str, Any]]


class ConflictResponse(PredictionResponse):
    """Conflict detection response"""
    conflicts: List[Dict[str, Any]]
    total_conflicts: int


class ModelHealth(BaseModel):
    """Model health status"""
    healthy: bool
    models_status: Dict[str, Any]
    last_checked: str


async def get_model_registry() -> ModelRegistry:
    """Dependency to get model registry"""
    global model_registry
    if model_registry is None:
        model_registry = get_registry()
    return model_registry


async def get_digital_twin() -> Twin:
    """Dependency to get digital twin"""
    global digital_twin, topology_data
    
    if digital_twin is None:
        # Load topology
        topology_file = project_root / "railops/data/topology.json"
        if topology_file.exists():
            with open(topology_file, 'r') as f:
                topology_data = json.load(f)
        else:
            # Generate topology if not exists
            logger.info("Generating topology data...")
            generator = TopologyGenerator()
            topology_data = generator.generate_topology()
            
        # Initialize digital twin
        digital_twin = Twin(topology_data)
        logger.info("Digital twin initialized")
        
    return digital_twin


def extract_features_from_states(train_states: List[TrainState], 
                                current_time: datetime,
                                topology: Dict) -> pd.DataFrame:
    """Extract features from train states for ML prediction"""
    
    features = []
    
    for state in train_states:
        # Time features
        hour = current_time.hour
        day_of_week = current_time.weekday()
        month = current_time.month
        
        # Network position features
        block_info = next((b for b in topology['blocks'] if b['id'] == state.block_id), {})
        
        feature_row = {
            # Time features
            'hour': hour,
            'day_of_week': day_of_week,
            'month': month,
            'is_weekend': 1 if day_of_week >= 5 else 0,
            'is_rush_hour': 1 if hour in [7, 8, 9, 17, 18, 19] else 0,
            
            # Train features
            'speed': state.speed,
            'passenger_count': state.passenger_count,
            'position_in_block': state.position,
            
            # Block features
            'block_length': block_info.get('length', 1000),
            'block_max_speed': block_info.get('max_speed', 80),
            'block_type': 1 if block_info.get('type') == 'junction' else 0,
            
            # Derived features
            'speed_ratio': state.speed / max(block_info.get('max_speed', 80), 1),
            'occupancy_level': min(state.passenger_count / 1000, 1.0),  # Normalize
            'distance_to_block_end': (1.0 - state.position) * block_info.get('length', 1000),
            
            # Additional features for compatibility
            'avg_speed_last_5min': state.speed,  # Simplified
            'platform_dwell_time': 60 if block_info.get('type') == 'platform' else 0,
            'signal_delays': 0,  # Would be calculated from real data
            'weekend': 1 if day_of_week >= 5 else 0,
        }
        
        features.append(feature_row)
        
    return pd.DataFrame(features)


@app.on_event("startup")
async def startup_event():
    """Initialize services on startup"""
    logger.info("Initializing Railway Operations ML API...")
    
    # Initialize model registry
    await get_model_registry()
    
    # Initialize digital twin
    await get_digital_twin()
    
    logger.info("API startup complete")


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Railway Operations ML API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "eta": "/predict/eta",
            "conflicts": "/predict/conflicts", 
            "health": "/health",
            "models": "/models"
        }
    }


@app.get("/health", response_model=ModelHealth)
async def health_check(registry: ModelRegistry = Depends(get_model_registry)):
    """Health check endpoint"""
    
    try:
        # Check model registry health
        models_status = registry.get_model_health_status()
        healthy_models = sum(1 for status in models_status.values() 
                           if not status.get('error') and status.get('load_success', False))
        
        is_healthy = healthy_models > 0 and digital_twin is not None
        
        return ModelHealth(
            healthy=is_healthy,
            models_status=models_status,
            last_checked=datetime.now().isoformat()
        )
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return ModelHealth(
            healthy=False,
            models_status={"error": str(e)},
            last_checked=datetime.now().isoformat()
        )


@app.get("/models")
async def list_models(registry: ModelRegistry = Depends(get_model_registry)):
    """List available models"""
    
    try:
        models = registry.list_models()
        
        model_info = {}
        for name, metadata in models.items():
            model_info[name] = {
                "type": metadata.model_type,
                "version": metadata.version,
                "trained_on": metadata.trained_on,
                "features_count": len(metadata.features_used),
                "performance": metadata.performance_metrics
            }
            
        return {
            "total_models": len(models),
            "models": model_info
        }
        
    except Exception as e:
        logger.error(f"Failed to list models: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/eta", response_model=ETAResponse)
async def predict_eta(
    request: ETARequest,
    registry: ModelRegistry = Depends(get_model_registry),
    twin: Twin = Depends(get_digital_twin)
):
    """Predict estimated time of arrival"""
    
    try:
        # Parse current time
        if request.current_time:
            current_time = datetime.fromisoformat(request.current_time.replace('Z', '+00:00'))
        else:
            current_time = datetime.now()
            
        # Extract features
        features_df = extract_features_from_states(
            request.train_states, 
            current_time,
            topology_data
        )
        
        # Make predictions
        predictions = registry.predict_eta(features_df, model_name="eta_lgbm")
        
        # Format response
        prediction_results = []
        for i, (state, eta) in enumerate(zip(request.train_states, predictions)):
            prediction_results.append({
                "train_id": state.train_id,
                "current_block": state.block_id,
                "destination": state.destination,
                "eta_minutes": float(eta),
                "eta_timestamp": (current_time + timedelta(minutes=float(eta))).isoformat(),
                "confidence": 0.85  # Would be calculated from model uncertainty
            })
            
        return ETAResponse(
            timestamp=current_time.isoformat(),
            model_used="eta_lgbm",
            success=True,
            predictions=prediction_results
        )
        
    except Exception as e:
        logger.error(f"ETA prediction failed: {e}")
        return ETAResponse(
            timestamp=datetime.now().isoformat(),
            model_used="eta_lgbm",
            success=False,
            message=str(e),
            predictions=[]
        )


@app.post("/predict/conflicts", response_model=ConflictResponse)
async def predict_conflicts(
    request: ConflictRequest,
    registry: ModelRegistry = Depends(get_model_registry),
    twin: Twin = Depends(get_digital_twin)
):
    """Predict potential conflicts"""
    
    try:
        # Parse current time
        if request.current_time:
            current_time = datetime.fromisoformat(request.current_time.replace('Z', '+00:00'))
        else:
            current_time = datetime.now()
            
        # Extract features
        features_df = extract_features_from_states(
            request.train_states,
            current_time, 
            topology_data
        )
        
        # Make predictions
        binary_pred, probabilities = registry.predict_conflicts(features_df, model_name="conflict_xgb")
        
        # Format response
        conflicts = []
        for i, (state, is_conflict, prob) in enumerate(zip(request.train_states, binary_pred, probabilities)):
            if is_conflict:
                conflicts.append({
                    "train_id": state.train_id,
                    "block_id": state.block_id,
                    "conflict_probability": float(prob),
                    "estimated_time": (current_time + timedelta(minutes=np.random.randint(1, request.time_horizon))).isoformat(),
                    "severity": "high" if prob > 0.8 else "medium" if prob > 0.6 else "low",
                    "recommended_action": "reduce_speed" if prob > 0.7 else "monitor"
                })
                
        return ConflictResponse(
            timestamp=current_time.isoformat(),
            model_used="conflict_xgb",
            success=True,
            conflicts=conflicts,
            total_conflicts=len(conflicts)
        )
        
    except Exception as e:
        logger.error(f"Conflict prediction failed: {e}")
        return ConflictResponse(
            timestamp=datetime.now().isoformat(),
            model_used="conflict_xgb", 
            success=False,
            message=str(e),
            conflicts=[],
            total_conflicts=0
        )


@app.post("/simulate/step")
async def simulate_step(
    steps: int = 1,
    twin: Twin = Depends(get_digital_twin)
):
    """Advance digital twin simulation"""
    
    try:
        # Run simulation steps
        for _ in range(steps):
            twin.step()
            
        # Get current state
        trains = [
            {
                "train_id": train_id,
                "block_id": train_data["block_id"],
                "position": train_data["position"],
                "speed": train_data["speed"],
                "destination": train_data["destination"],
                "passenger_count": train_data["passenger_count"]
            }
            for train_id, train_data in twin.trains.items()
        ]
        
        return {
            "current_time": twin.current_time,
            "trains": trains,
            "total_trains": len(trains),
            "steps_executed": steps
        }
        
    except Exception as e:
        logger.error(f"Simulation step failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/simulation/state")
async def get_simulation_state(twin: Twin = Depends(get_digital_twin)):
    """Get current simulation state"""
    
    try:
        trains = [
            {
                "train_id": train_id,
                "block_id": train_data["block_id"],
                "position": train_data["position"], 
                "speed": train_data["speed"],
                "destination": train_data["destination"],
                "passenger_count": train_data["passenger_count"]
            }
            for train_id, train_data in twin.trains.items()
        ]
        
        return {
            "current_time": twin.current_time,
            "trains": trains,
            "total_trains": len(trains),
            "network_status": "operational"
        }
        
    except Exception as e:
        logger.error(f"Failed to get simulation state: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def main():
    """Run the FastAPI server"""
    
    import argparse
    
    parser = argparse.ArgumentParser(description="Railway Operations ML API Server")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    parser.add_argument("--workers", type=int, default=1, help="Number of worker processes")
    
    args = parser.parse_args()
    
    logger.info(f"Starting Railway Operations ML API on {args.host}:{args.port}")
    
    uvicorn.run(
        "api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        workers=args.workers,
        log_level="info"
    )


if __name__ == "__main__":
    main()