"""
Digital Twin - Real-time state management for railway operations
Maintains current state of all trains, platforms, signals, and infrastructure
"""

import json
import random
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, asdict
from enum import Enum

class TrainStatus(Enum):
    SCHEDULED = "scheduled"
    RUNNING = "running"
    DELAYED = "delayed"
    STOPPED = "stopped"
    TERMINATED = "terminated"

class PlatformStatus(Enum):
    FREE = "free"
    OCCUPIED = "occupied"
    RESERVED = "reserved"
    MAINTENANCE = "maintenance"

class SignalStatus(Enum):
    GREEN = "green"
    YELLOW = "yellow"  
    RED = "red"
    FAULTY = "faulty"

@dataclass
class TrainPosition:
    train_id: str
    block_id: str
    position_km: float  # Position within the block
    speed_kmh: float
    direction: str  # "UP" or "DOWN"
    status: TrainStatus
    next_checkpoint: str
    eta_next_checkpoint: datetime
    delay_min: float
    consist_length_m: int
    passenger_count: Optional[int] = None
    
@dataclass
class PlatformOccupancy:
    platform_id: str
    train_id: Optional[str]
    status: PlatformStatus
    occupied_since: Optional[datetime]
    estimated_departure: Optional[datetime]
    passenger_boarding: bool = False
    
@dataclass
class SignalState:
    signal_id: str
    block_id: str
    status: SignalStatus
    next_clear_time: Optional[datetime]
    
@dataclass
class Disturbance:
    id: str
    type: str  # "SIGNAL_FAILURE", "TRACK_ISSUE", "WEATHER", "EQUIPMENT", "PASSENGER"
    severity: int  # 1-5 scale
    affected_blocks: List[str]
    start_time: datetime
    estimated_duration_min: int
    description: str
    impact_factor: float  # Speed reduction multiplier
    
class Twin:
    """Digital twin of railway operations"""
    
    def __init__(self, topology_file: str, rng_seed: int = None):
        if rng_seed:
            random.seed(rng_seed)
            np.random.seed(rng_seed)
            
        with open(topology_file, 'r') as f:
            self.topology = json.load(f)
            
        # Current state
        self.train_positions: Dict[str, TrainPosition] = {}
        self.platform_occupancy: Dict[str, PlatformOccupancy] = {}
        self.signal_states: Dict[str, SignalState] = {}
        self.active_disturbances: Dict[str, Disturbance] = {}
        
        # Time tracking
        self.current_time = datetime(2025, 9, 14, 5, 0, 0)  # Start at 5 AM
        self.time_step_sec = 10
        
        # Statistics
        self.total_trains_served = 0
        self.total_delays_min = 0
        self.conflict_count = 0
        
        self._initialize_infrastructure()
        
    def _initialize_infrastructure(self):
        """Initialize platform and signal states"""
        
        # Initialize all platforms as free
        for platform_id in self.topology["platforms"]:
            self.platform_occupancy[platform_id] = PlatformOccupancy(
                platform_id=platform_id,
                train_id=None,
                status=PlatformStatus.FREE,
                occupied_since=None,
                estimated_departure=None
            )
            
        # Initialize signals - mostly green with some realistic failures
        for block_id in self.topology["blocks"]:
            signal_status = SignalStatus.GREEN
            next_clear = None
            
            # 5% chance of initial signal issues
            if random.random() < 0.05:
                signal_status = random.choice([SignalStatus.YELLOW, SignalStatus.RED])
                next_clear = self.current_time + timedelta(minutes=random.randint(2, 15))
                
            self.signal_states[f"SIG-{block_id}"] = SignalState(
                signal_id=f"SIG-{block_id}",
                block_id=block_id,
                status=signal_status,
                next_clear_time=next_clear
            )
            
    def spawn_train(self, train_type: str = "EXPRESS") -> str:
        """Spawn a new train with realistic characteristics"""
        
        train_id = f"{train_type[0]}{random.randint(1000, 9999)}"
        
        # Choose random starting block and route
        main_blocks = [bid for bid, block in self.topology["blocks"].items() 
                      if block["track_type"] == "MAIN"]
        start_block = random.choice(main_blocks)
        
        # Train characteristics based on type
        type_configs = {
            "EXPRESS": {"speed": 85, "length": 200, "passengers": random.randint(800, 1200)},
            "PASSENGER": {"speed": 55, "length": 160, "passengers": random.randint(400, 800)},
            "FREIGHT": {"speed": 45, "length": 500, "passengers": None},
            "EMU": {"speed": 70, "length": 120, "passengers": random.randint(600, 1000)},
        }
        
        config = type_configs.get(train_type, type_configs["EXPRESS"])
        
        # Add realistic speed variations
        base_speed = config["speed"]
        current_speed = max(0, np.random.normal(base_speed, base_speed * 0.1))
        
        # Random initial delay (0-15 minutes)
        initial_delay = max(0, np.random.exponential(3))  # Exponential distribution
        
        # Calculate next checkpoint
        next_checkpoint, eta = self._calculate_next_checkpoint(start_block, current_speed)
        
        position = TrainPosition(
            train_id=train_id,
            block_id=start_block,
            position_km=random.uniform(0, 0.5),  # Start of block
            speed_kmh=current_speed,
            direction=random.choice(["UP", "DOWN"]),
            status=TrainStatus.RUNNING,
            next_checkpoint=next_checkpoint,
            eta_next_checkpoint=eta,
            delay_min=initial_delay,
            consist_length_m=config["length"],
            passenger_count=config["passengers"]
        )
        
        self.train_positions[train_id] = position
        return train_id
        
    def _calculate_next_checkpoint(self, current_block: str, speed_kmh: float) -> Tuple[str, datetime]:
        """Calculate next checkpoint and ETA"""
        
        block_data = self.topology["blocks"][current_block]
        remaining_distance = block_data["length_km"]
        
        # Find next block in route (simplified)
        # In real implementation, this would follow the actual route
        all_blocks = list(self.topology["blocks"].keys())
        current_idx = all_blocks.index(current_block)
        next_block = all_blocks[(current_idx + 1) % len(all_blocks)]
        
        # Calculate ETA considering speed limits and gradients
        effective_speed = min(speed_kmh, block_data["speed_limit_kmh"])
        
        # Adjust for gradient (uphill reduces speed, downhill increases)
        gradient_factor = 1.0 - (block_data["gradient_pct"] * 0.1)
        effective_speed *= gradient_factor
        
        travel_time_hours = remaining_distance / max(effective_speed, 10)  # Minimum 10 kmh
        eta = self.current_time + timedelta(hours=travel_time_hours)
        
        return next_block, eta
        
    def introduce_disturbance(self, disturbance_type: str = None) -> str:
        """Introduce a realistic operational disturbance"""
        
        if disturbance_type is None:
            disturbance_type = random.choice([
                "SIGNAL_FAILURE", "TRACK_ISSUE", "WEATHER", 
                "EQUIPMENT", "PASSENGER", "MAINTENANCE"
            ])
            
        # Select affected blocks
        all_blocks = list(self.topology["blocks"].keys())
        if disturbance_type == "WEATHER":
            # Weather affects larger areas
            num_blocks = random.randint(3, 8)
        else:
            # Other issues are more localized
            num_blocks = random.randint(1, 3)
            
        affected_blocks = random.sample(all_blocks, min(num_blocks, len(all_blocks)))
        
        # Severity and duration based on type
        severity_config = {
            "SIGNAL_FAILURE": {"severity": (2, 4), "duration": (10, 45), "impact": 0.3},
            "TRACK_ISSUE": {"severity": (3, 5), "duration": (30, 120), "impact": 0.1},
            "WEATHER": {"severity": (1, 3), "duration": (60, 240), "impact": 0.5},
            "EQUIPMENT": {"severity": (2, 4), "duration": (15, 60), "impact": 0.4},
            "PASSENGER": {"severity": (1, 2), "duration": (5, 20), "impact": 0.8},
            "MAINTENANCE": {"severity": (3, 4), "duration": (120, 480), "impact": 0.0}
        }
        
        config = severity_config[disturbance_type]
        severity = random.randint(*config["severity"])
        duration = random.randint(*config["duration"])
        impact = config["impact"]
        
        disturbance_id = f"DIST-{len(self.active_disturbances):04d}"
        
        disturbance = Disturbance(
            id=disturbance_id,
            type=disturbance_type,
            severity=severity,
            affected_blocks=affected_blocks,
            start_time=self.current_time,
            estimated_duration_min=duration,
            description=f"{disturbance_type.replace('_', ' ').title()} affecting {len(affected_blocks)} blocks",
            impact_factor=impact
        )
        
        self.active_disturbances[disturbance_id] = disturbance
        
        # Update signal states for affected blocks
        for block_id in affected_blocks:
            signal_id = f"SIG-{block_id}"
            if signal_id in self.signal_states:
                if disturbance_type == "SIGNAL_FAILURE":
                    self.signal_states[signal_id].status = SignalStatus.RED
                elif severity >= 3:
                    self.signal_states[signal_id].status = SignalStatus.YELLOW
                    
        return disturbance_id
        
    def step(self, time_step_sec: int = None):
        """Advance simulation by one time step"""
        
        if time_step_sec is None:
            time_step_sec = self.time_step_sec
            
        self.current_time += timedelta(seconds=time_step_sec)
        
        # Update train positions
        self._update_train_positions(time_step_sec)
        
        # Update signal states
        self._update_signals()
        
        # Update disturbances
        self._update_disturbances()
        
        # Handle platform operations
        self._update_platforms()
        
        # Spawn new trains periodically
        self._maybe_spawn_trains()
        
    def _update_train_positions(self, time_step_sec: int):
        """Update positions of all trains"""
        
        trains_to_remove = []
        
        for train_id, position in self.train_positions.items():
            if position.status == TrainStatus.TERMINATED:
                trains_to_remove.append(train_id)
                continue
                
            # Get current block info
            block_data = self.topology["blocks"][position.block_id]
            
            # Check for disturbances affecting this block
            speed_factor = 1.0
            for dist in self.active_disturbances.values():
                if position.block_id in dist.affected_blocks:
                    speed_factor *= (1.0 - dist.impact_factor)
                    
            # Calculate movement
            effective_speed = position.speed_kmh * speed_factor
            distance_moved = (effective_speed / 3600) * time_step_sec  # Convert to km
            
            new_position = position.position_km + distance_moved
            
            # Check if train has reached end of block
            if new_position >= block_data["length_km"]:
                # Move to next block or platform
                self._handle_block_transition(train_id, position)
            else:
                # Update position within block
                position.position_km = new_position
                
            # Update ETA and delay calculations
            self._update_eta_and_delay(position)
            
        # Remove terminated trains
        for train_id in trains_to_remove:
            del self.train_positions[train_id]
            self.total_trains_served += 1
            
    def _handle_block_transition(self, train_id: str, position: TrainPosition):
        """Handle train moving from one block to another"""
        
        # Try to find an available platform at major stations
        current_block_data = self.topology["blocks"][position.block_id]
        
        # Check if this is a major station with platforms
        available_platforms = []
        for platform_id, platform_data in self.topology["platforms"].items():
            if (position.block_id in platform_data["tracks"] and 
                self.platform_occupancy[platform_id].status == PlatformStatus.FREE):
                available_platforms.append(platform_id)
                
        # If passenger train and platform available, occupy platform
        if (available_platforms and position.passenger_count is not None):
            platform_id = random.choice(available_platforms)
            self._occupy_platform(train_id, platform_id)
            position.status = TrainStatus.STOPPED
        else:
            # Continue to next block
            next_checkpoint, eta = self._calculate_next_checkpoint(
                position.block_id, position.speed_kmh
            )
            position.next_checkpoint = next_checkpoint
            position.eta_next_checkpoint = eta
            position.position_km = 0.0  # Start of new block
            
        # Add some realistic speed variation
        position.speed_kmh = max(10, np.random.normal(position.speed_kmh, 5))
        
    def _occupy_platform(self, train_id: str, platform_id: str):
        """Train occupies a platform"""
        
        occupancy = self.platform_occupancy[platform_id]
        occupancy.train_id = train_id
        occupancy.status = PlatformStatus.OCCUPIED
        occupancy.occupied_since = self.current_time
        
        # Calculate departure time based on train type and passenger load
        position = self.train_positions[train_id]
        if position.passenger_count:
            # Passenger service - longer dwell time
            dwell_minutes = random.randint(2, 8)
        else:
            # Freight - shorter stop
            dwell_minutes = random.randint(1, 3)
            
        occupancy.estimated_departure = self.current_time + timedelta(minutes=dwell_minutes)
        occupancy.passenger_boarding = True
        
    def _update_signals(self):
        """Update signal states"""
        
        for signal in self.signal_states.values():
            if (signal.status != SignalStatus.GREEN and 
                signal.next_clear_time and 
                self.current_time >= signal.next_clear_time):
                signal.status = SignalStatus.GREEN
                signal.next_clear_time = None
                
    def _update_disturbances(self):
        """Update and resolve disturbances"""
        
        disturbances_to_remove = []
        
        for dist_id, disturbance in self.active_disturbances.items():
            duration = (self.current_time - disturbance.start_time).total_seconds() / 60
            
            if duration >= disturbance.estimated_duration_min:
                # Resolve disturbance
                disturbances_to_remove.append(dist_id)
                
                # Clear affected signals
                for block_id in disturbance.affected_blocks:
                    signal_id = f"SIG-{block_id}"
                    if signal_id in self.signal_states:
                        self.signal_states[signal_id].status = SignalStatus.GREEN
                        self.signal_states[signal_id].next_clear_time = None
                        
        for dist_id in disturbances_to_remove:
            del self.active_disturbances[dist_id]
            
    def _update_platforms(self):
        """Update platform occupancy and handle departures"""
        
        for platform_id, occupancy in self.platform_occupancy.items():
            if (occupancy.status == PlatformStatus.OCCUPIED and
                occupancy.estimated_departure and
                self.current_time >= occupancy.estimated_departure):
                
                # Train departs
                train_id = occupancy.train_id
                if train_id in self.train_positions:
                    # Move train to next block
                    position = self.train_positions[train_id]
                    next_checkpoint, eta = self._calculate_next_checkpoint(
                        position.block_id, position.speed_kmh
                    )
                    position.next_checkpoint = next_checkpoint
                    position.eta_next_checkpoint = eta
                    position.status = TrainStatus.RUNNING
                    
                # Free platform
                occupancy.train_id = None
                occupancy.status = PlatformStatus.FREE
                occupancy.occupied_since = None
                occupancy.estimated_departure = None
                occupancy.passenger_boarding = False
                
    def _update_eta_and_delay(self, position: TrainPosition):
        """Update ETA calculations and delay tracking"""
        
        # Simple delay accumulation based on current vs scheduled speed
        block_data = self.topology["blocks"][position.block_id]
        scheduled_speed = block_data["speed_limit_kmh"] * 0.9  # 90% of speed limit
        
        if position.speed_kmh < scheduled_speed:
            # Accumulating delay
            delay_factor = (scheduled_speed - position.speed_kmh) / scheduled_speed
            position.delay_min += delay_factor * (self.time_step_sec / 60)
            
        self.total_delays_min += position.delay_min
        
    def _maybe_spawn_trains(self):
        """Periodically spawn new trains based on time of day"""
        
        hour = self.current_time.hour
        
        # Higher frequency during peak hours
        if 6 <= hour <= 10 or 17 <= hour <= 21:  # Peak hours
            spawn_probability = 0.8  # Much higher for realistic traffic
        elif 22 <= hour or hour <= 5:  # Night hours
            spawn_probability = 0.1
        else:  # Off-peak
            spawn_probability = 0.4
            
        # Also ensure minimum train count
        if len(self.train_positions) < 5:  # Always maintain at least 5 trains
            spawn_probability = 1.0
            
        if random.random() < spawn_probability:
            train_type = random.choices(
                ["EXPRESS", "PASSENGER", "EMU", "FREIGHT"],
                weights=[0.3, 0.4, 0.25, 0.05],
                k=1
            )[0]
            self.spawn_train(train_type)
            
    def snapshot(self) -> Dict[str, Any]:
        """Get current state snapshot for logging"""
        
        return {
            "timestamp": self.current_time.isoformat(),
            "trains": {tid: asdict(pos) for tid, pos in self.train_positions.items()},
            "platforms": {pid: asdict(occ) for pid, occ in self.platform_occupancy.items()},
            "signals": {sid: asdict(sig) for sid, sig in self.signal_states.items()},
            "disturbances": {did: asdict(dist) for did, dist in self.active_disturbances.items()},
            "stats": {
                "active_trains": len(self.train_positions),
                "total_served": self.total_trains_served,
                "avg_delay_min": self.total_delays_min / max(len(self.train_positions), 1),
                "active_disturbances": len(self.active_disturbances)
            }
        }
        
    def get_kpis(self) -> Dict[str, float]:
        """Calculate current KPIs"""
        
        if not self.train_positions:
            return {
                "on_time_pct": 100.0,
                "avg_delay_min": 0.0,
                "throughput_per_hr": 0.0,
                "utilization_pct": 0.0
            }
            
        # On-time performance (≤ 3 min delay)
        on_time_trains = sum(1 for pos in self.train_positions.values() 
                            if pos.delay_min <= 3.0)
        on_time_pct = (on_time_trains / len(self.train_positions)) * 100
        
        # Average delay
        avg_delay = sum(pos.delay_min for pos in self.train_positions.values()) / len(self.train_positions)
        
        # Platform utilization
        occupied_platforms = sum(1 for occ in self.platform_occupancy.values() 
                               if occ.status == PlatformStatus.OCCUPIED)
        utilization_pct = (occupied_platforms / len(self.platform_occupancy)) * 100
        
        # Throughput (trains per hour) - simplified
        throughput = len(self.train_positions) * (3600 / max(self.time_step_sec, 1))
        
        return {
            "on_time_pct": round(on_time_pct, 1),
            "avg_delay_min": round(avg_delay, 1),
            "throughput_per_hr": round(throughput, 1),
            "utilization_pct": round(utilization_pct, 1)
        }