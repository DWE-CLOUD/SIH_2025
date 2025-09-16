"""
Test Client for Railway Operations ML API
Demonstrates API functionality with example requests
"""

import requests
import json
import time
from datetime import datetime, timedelta
from typing import List, Dict, Any


class RailwayAPIClient:
    """Client for interacting with Railway Operations ML API"""
    
    def __init__(self, base_url: str = "http://127.0.0.1:8000"):
        self.base_url = base_url.rstrip('/')
        self.session = requests.Session()
        
    def check_health(self) -> Dict[str, Any]:
        """Check API health status"""
        try:
            response = self.session.get(f"{self.base_url}/health")
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            return {"error": str(e), "healthy": False}
            
    def list_models(self) -> Dict[str, Any]:
        """List available models"""
        try:
            response = self.session.get(f"{self.base_url}/models")
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            return {"error": str(e)}
            
    def predict_eta(self, train_states: List[Dict], target_stations: List[str]) -> Dict[str, Any]:
        """Predict ETA for trains"""
        
        payload = {
            "train_states": train_states,
            "target_stations": target_stations,
            "current_time": datetime.now().isoformat(),
            "weather_conditions": "clear"
        }
        
        try:
            response = self.session.post(
                f"{self.base_url}/predict/eta",
                json=payload,
                headers={"Content-Type": "application/json"}
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            return {"error": str(e), "success": False}
            
    def predict_conflicts(self, train_states: List[Dict], time_horizon: int = 30) -> Dict[str, Any]:
        """Predict potential conflicts"""
        
        payload = {
            "train_states": train_states,
            "time_horizon": time_horizon,
            "current_time": datetime.now().isoformat()
        }
        
        try:
            response = self.session.post(
                f"{self.base_url}/predict/conflicts",
                json=payload,
                headers={"Content-Type": "application/json"}
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            return {"error": str(e), "success": False}
            
    def get_simulation_state(self) -> Dict[str, Any]:
        """Get current digital twin simulation state"""
        try:
            response = self.session.get(f"{self.base_url}/simulation/state")
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            return {"error": str(e)}
            
    def simulate_step(self, steps: int = 1) -> Dict[str, Any]:
        """Advance simulation by specified steps"""
        try:
            response = self.session.post(f"{self.base_url}/simulate/step?steps={steps}")
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            return {"error": str(e)}


def create_sample_train_states() -> List[Dict]:
    """Create sample train states for testing"""
    
    sample_trains = [
        {
            "train_id": "T001",
            "block_id": "BLK_001",
            "position": 0.3,
            "speed": 65.0,
            "destination": "Mumbai CSMT",
            "passenger_count": 450
        },
        {
            "train_id": "T002", 
            "block_id": "BLK_003",
            "position": 0.7,
            "speed": 40.0,
            "destination": "Thane",
            "passenger_count": 320
        },
        {
            "train_id": "T003",
            "block_id": "BLK_007",
            "position": 0.1,
            "speed": 80.0,
            "destination": "Kalyan",
            "passenger_count": 600
        }
    ]
    
    return sample_trains


def run_api_tests():
    """Run comprehensive API tests"""
    
    print("=" * 60)
    print("Railway Operations ML API - Test Client")
    print("=" * 60)
    
    client = RailwayAPIClient()
    
    # Test 1: Check API health
    print("\\n1. Checking API Health...")
    health = client.check_health()
    print(f"Health Status: {'✓ Healthy' if health.get('healthy') else '✗ Unhealthy'}")
    if 'models_status' in health:
        models_count = len(health['models_status'])
        print(f"Models Registered: {models_count}")
        
    # Test 2: List available models
    print("\\n2. Listing Available Models...")
    models = client.list_models()
    if 'models' in models:
        print(f"Total Models: {models['total_models']}")
        for name, info in models['models'].items():
            print(f"  - {name}: {info['type']} (v{info['version']})")
    else:
        print(f"Error: {models.get('error', 'Unknown error')}")
        
    # Test 3: Get simulation state
    print("\\n3. Getting Simulation State...")
    sim_state = client.get_simulation_state()
    if 'error' not in sim_state:
        print(f"Current Time: {sim_state.get('current_time')}")
        print(f"Active Trains: {sim_state.get('total_trains', 0)}")
    else:
        print(f"Error: {sim_state['error']}")
        
    # Test 4: Create sample data and predict ETA
    print("\\n4. Testing ETA Prediction...")
    train_states = create_sample_train_states()
    target_stations = ["Mumbai CSMT", "Thane", "Kalyan"]
    
    eta_result = client.predict_eta(train_states, target_stations)
    if eta_result.get('success'):
        print(f"ETA Predictions (Model: {eta_result['model_used']}):")
        for pred in eta_result['predictions']:
            print(f"  Train {pred['train_id']}: {pred['eta_minutes']:.1f} min to {pred['destination']}")
    else:
        print(f"ETA Prediction Error: {eta_result.get('message', 'Unknown error')}")
        
    # Test 5: Predict conflicts
    print("\\n5. Testing Conflict Detection...")
    conflict_result = client.predict_conflicts(train_states, time_horizon=45)
    if conflict_result.get('success'):
        print(f"Conflict Analysis (Model: {conflict_result['model_used']}):")
        print(f"Total Conflicts: {conflict_result['total_conflicts']}")
        
        if conflict_result['total_conflicts'] > 0:
            for conflict in conflict_result['conflicts']:
                print(f"  Train {conflict['train_id']}: {conflict['severity']} risk "
                      f"({conflict['conflict_probability']:.3f}) - {conflict['recommended_action']}")
        else:
            print("  No conflicts detected in time horizon")
    else:
        print(f"Conflict Detection Error: {conflict_result.get('message', 'Unknown error')}")
        
    # Test 6: Advance simulation
    print("\\n6. Testing Simulation Step...")
    step_result = client.simulate_step(steps=5)
    if 'error' not in step_result:
        print(f"Simulation advanced by {step_result.get('steps_executed', 0)} steps")
        print(f"New time: {step_result.get('current_time')}")
        print(f"Active trains: {step_result.get('total_trains', 0)}")
    else:
        print(f"Simulation Error: {step_result['error']}")
        
    print("\\n" + "=" * 60)
    print("API Test Suite Complete")
    print("=" * 60)


def interactive_mode():
    """Interactive mode for manual API testing"""
    
    client = RailwayAPIClient()
    
    print("\\nRailway Operations ML API - Interactive Mode")
    print("Commands: health, models, eta, conflicts, sim, step, quit")
    
    while True:
        try:
            command = input("\\n> ").strip().lower()
            
            if command == 'quit':
                break
                
            elif command == 'health':
                result = client.check_health()
                print(json.dumps(result, indent=2))
                
            elif command == 'models':
                result = client.list_models()
                print(json.dumps(result, indent=2))
                
            elif command == 'eta':
                trains = create_sample_train_states()
                result = client.predict_eta(trains, ["Mumbai CSMT", "Thane"])
                print(json.dumps(result, indent=2))
                
            elif command == 'conflicts':
                trains = create_sample_train_states()
                result = client.predict_conflicts(trains)
                print(json.dumps(result, indent=2))
                
            elif command == 'sim':
                result = client.get_simulation_state()
                print(json.dumps(result, indent=2))
                
            elif command == 'step':
                steps = input("Steps to advance (default 1): ").strip()
                steps = int(steps) if steps.isdigit() else 1
                result = client.simulate_step(steps)
                print(json.dumps(result, indent=2))
                
            else:
                print("Unknown command. Try: health, models, eta, conflicts, sim, step, quit")
                
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error: {e}")
            
    print("Goodbye!")


def performance_test():
    """Test API performance with multiple requests"""
    
    client = RailwayAPIClient()
    train_states = create_sample_train_states()
    
    print("\\nRunning Performance Test...")
    
    # Test ETA prediction performance
    eta_times = []
    for i in range(10):
        start_time = time.time()
        result = client.predict_eta(train_states, ["Mumbai CSMT"])
        end_time = time.time()
        
        if result.get('success'):
            eta_times.append(end_time - start_time)
            
    if eta_times:
        avg_eta_time = sum(eta_times) / len(eta_times)
        print(f"ETA Prediction: {avg_eta_time:.3f}s average ({len(eta_times)} requests)")
        
    # Test conflict detection performance
    conflict_times = []
    for i in range(10):
        start_time = time.time()
        result = client.predict_conflicts(train_states)
        end_time = time.time()
        
        if result.get('success'):
            conflict_times.append(end_time - start_time)
            
    if conflict_times:
        avg_conflict_time = sum(conflict_times) / len(conflict_times)
        print(f"Conflict Detection: {avg_conflict_time:.3f}s average ({len(conflict_times)} requests)")
        
    print("Performance test complete")


def main():
    """Main function with command line interface"""
    
    import argparse
    
    parser = argparse.ArgumentParser(description="Railway Operations ML API Test Client")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="API base URL")
    parser.add_argument("--mode", choices=['test', 'interactive', 'performance'], 
                       default='test', help="Test mode")
    
    args = parser.parse_args()
    
    # Update client URL
    global client
    client = RailwayAPIClient(args.url)
    
    if args.mode == 'test':
        run_api_tests()
    elif args.mode == 'interactive':
        interactive_mode()
    elif args.mode == 'performance':
        performance_test()


if __name__ == "__main__":
    main()