"""
Indian Railway Network Topology Generator
Creates a realistic railway network with blocks, junctions, platforms, and routes
"""

import json
import numpy as np
from typing import Dict, List, Any
from dataclasses import dataclass, asdict

@dataclass
class Block:
    id: str
    name: str
    length_km: float
    speed_limit_kmh: int
    gradient_pct: float
    track_type: str  # "MAIN", "LOOP", "SIDING"
    electrified: bool
    
@dataclass  
class Platform:
    id: str
    name: str
    length_m: int
    tracks: List[str]
    passenger_only: bool
    
@dataclass
class Junction:
    id: str
    name: str
    blocks: List[str]  # Connected blocks
    signal_type: str   # "AUTO", "MANUAL", "STATION"
    avg_crossing_time_sec: int
    
@dataclass
class Route:
    id: str
    name: str
    blocks: List[str]
    platforms: List[str]
    total_distance_km: float
    
class TopologyGenerator:
    def __init__(self):
        self.blocks = {}
        self.platforms = {}
        self.junctions = {}
        self.routes = {}
        
    def create_mumbai_csmt_topology(self):
        """
        Create a realistic Mumbai CSMT suburban network topology
        Based on actual Central Railway suburban section
        """
        
        # Main line blocks from CSMT to Kalyan
        main_blocks = [
            Block("BL-01", "CSMT-Masjid", 2.1, 60, 0.2, "MAIN", True),
            Block("BL-02", "Masjid-Sandhurst", 1.8, 60, 0.1, "MAIN", True),
            Block("BL-03", "Sandhurst-Dockyard", 2.3, 55, -0.3, "MAIN", True),
            Block("BL-04", "Dockyard-Reay Road", 1.9, 55, 0.0, "MAIN", True),
            Block("BL-05", "Reay Road-Cotton Green", 2.1, 60, 0.1, "MAIN", True),
            Block("BL-06", "Cotton Green-Sewri", 1.7, 60, 0.2, "MAIN", True),
            Block("BL-07", "Sewri-Wadala", 2.4, 65, 0.1, "MAIN", True),
            Block("BL-08", "Wadala-GTB Nagar", 1.6, 65, 0.0, "MAIN", True),
            Block("BL-09", "GTB Nagar-Chunabhatti", 2.0, 70, 0.2, "MAIN", True),
            Block("BL-10", "Chunabhatti-Kurla", 2.8, 70, 0.1, "MAIN", True),
            Block("BL-11", "Kurla-Vidyavihar", 2.2, 75, 0.3, "MAIN", True),
            Block("BL-12", "Vidyavihar-Ghatkopar", 1.9, 75, 0.1, "MAIN", True),
            Block("BL-13", "Ghatkopar-Vikhroli", 3.1, 80, 0.2, "MAIN", True),
            Block("BL-14", "Vikhroli-Kanjurmarg", 2.5, 80, 0.1, "MAIN", True),
            Block("BL-15", "Kanjurmarg-Bhandup", 2.7, 85, 0.3, "MAIN", True),
            Block("BL-16", "Bhandup-Nahur", 2.1, 85, 0.2, "MAIN", True),
            Block("BL-17", "Nahur-Mulund", 2.4, 90, 0.1, "MAIN", True),
            Block("BL-18", "Mulund-Thane", 3.8, 90, 0.2, "MAIN", True),
            Block("BL-19", "Thane-Kalwa", 2.6, 85, 0.1, "MAIN", True),
            Block("BL-20", "Kalwa-Mumbra", 2.9, 85, 0.3, "MAIN", True),
        ]
        
        # Harbour line blocks
        harbour_blocks = [
            Block("HB-01", "CSMT-Dockyard", 3.2, 50, -0.2, "MAIN", True),
            Block("HB-02", "Dockyard-Cotton Green", 2.8, 55, 0.1, "MAIN", True),
            Block("HB-03", "Cotton Green-Sewri", 1.9, 55, 0.2, "MAIN", True),
            Block("HB-04", "Sewri-Wadala Road", 2.1, 60, 0.1, "MAIN", True),
            Block("HB-05", "Wadala Road-GTB Nagar", 1.8, 60, 0.0, "MAIN", True),
            Block("HB-06", "GTB Nagar-Chunabhatti", 2.3, 65, 0.2, "MAIN", True),
            Block("HB-07", "Chunabhatti-Kurla", 2.5, 65, 0.1, "MAIN", True),
            Block("HB-08", "Kurla-Tilak Nagar", 1.7, 70, 0.2, "MAIN", True),
            Block("HB-09", "Tilak Nagar-Chembur", 2.9, 70, 0.1, "MAIN", True),
            Block("HB-10", "Chembur-Govandi", 2.2, 75, 0.3, "MAIN", True),
        ]
        
        # Junction blocks and loops
        junction_blocks = [
            Block("JN-01", "CSMT Junction", 0.8, 25, 0.0, "LOOP", True),
            Block("JN-02", "Kurla Junction", 1.2, 30, 0.1, "LOOP", True),
            Block("JN-03", "Thane Junction", 1.5, 35, 0.0, "LOOP", True),
            Block("LP-01", "Kurla Loop 1", 0.6, 20, 0.0, "LOOP", True),
            Block("LP-02", "Kurla Loop 2", 0.6, 20, 0.0, "LOOP", True),
            Block("SD-01", "Kurla Yard Siding", 0.4, 15, 0.0, "SIDING", True),
            Block("SD-02", "Thane Yard Siding", 0.5, 15, 0.0, "SIDING", True),
        ]
        
        all_blocks = main_blocks + harbour_blocks + junction_blocks
        for block in all_blocks:
            self.blocks[block.id] = block
            
        # Create platforms
        platforms = [
            # CSMT - Major terminus
            Platform("P-CSMT-01", "CSMT Platform 1", 350, ["BL-01", "HB-01"], True),
            Platform("P-CSMT-02", "CSMT Platform 2", 350, ["BL-01", "HB-01"], True),
            Platform("P-CSMT-03", "CSMT Platform 3", 350, ["BL-01"], True),
            Platform("P-CSMT-04", "CSMT Platform 4", 350, ["BL-01"], True),
            Platform("P-CSMT-05", "CSMT Platform 5", 400, ["BL-01"], True),
            Platform("P-CSMT-06", "CSMT Platform 6", 400, ["BL-01"], True),
            
            # Kurla Junction - Major interchange
            Platform("P-KUR-01", "Kurla Platform 1", 350, ["BL-10", "HB-07"], True),
            Platform("P-KUR-02", "Kurla Platform 2", 350, ["BL-10", "HB-07"], True),
            Platform("P-KUR-03", "Kurla Platform 3", 300, ["BL-10"], True),
            Platform("P-KUR-04", "Kurla Platform 4", 300, ["HB-07"], True),
            
            # Thane - Major station
            Platform("P-THN-01", "Thane Platform 1", 400, ["BL-18"], True),
            Platform("P-THN-02", "Thane Platform 2", 400, ["BL-18"], True),
            Platform("P-THN-03", "Thane Platform 3", 350, ["BL-18"], True),
            Platform("P-THN-04", "Thane Platform 4", 350, ["BL-18"], True),
            
            # Other major stations
            Platform("P-GHK-01", "Ghatkopar Platform 1", 300, ["BL-12"], True),
            Platform("P-GHK-02", "Ghatkopar Platform 2", 300, ["BL-12"], True),
            Platform("P-VDH-01", "Vidyavihar Platform 1", 250, ["BL-11"], True),
            Platform("P-VDH-02", "Vidyavihar Platform 2", 250, ["BL-11"], True),
            
            # Freight/Goods platforms
            Platform("P-KUR-F1", "Kurla Goods Platform 1", 650, ["SD-01"], False),
            Platform("P-THN-F1", "Thane Goods Platform 1", 500, ["SD-02"], False),
        ]
        
        for platform in platforms:
            self.platforms[platform.id] = platform
            
        # Create junctions with signal logic
        junctions = [
            Junction("JN-CSMT", "CSMT Junction", 
                    ["BL-01", "HB-01", "JN-01"], "MANUAL", 90),
            Junction("JN-KURLA", "Kurla Junction", 
                    ["BL-10", "HB-07", "JN-02", "LP-01", "LP-02"], "AUTO", 120),
            Junction("JN-THANE", "Thane Junction", 
                    ["BL-18", "BL-19", "JN-03"], "AUTO", 75),
            Junction("JN-WADALA", "Wadala Junction", 
                    ["BL-07", "HB-04"], "AUTO", 60),
        ]
        
        for junction in junctions:
            self.junctions[junction.id] = junction
            
        # Create routes
        routes = [
            Route("RT-MAIN-UP", "Main Line Up", 
                 [f"BL-{i:02d}" for i in range(1, 21)], 
                 ["P-CSMT-01", "P-KUR-01", "P-GHK-01", "P-VDH-01", "P-THN-01"],
                 sum(self.blocks[f"BL-{i:02d}"].length_km for i in range(1, 21))),
                 
            Route("RT-MAIN-DN", "Main Line Down", 
                 [f"BL-{i:02d}" for i in range(20, 0, -1)], 
                 ["P-THN-02", "P-VDH-02", "P-GHK-02", "P-KUR-02", "P-CSMT-02"],
                 sum(self.blocks[f"BL-{i:02d}"].length_km for i in range(1, 21))),
                 
            Route("RT-HARBOUR-UP", "Harbour Line Up",
                 [f"HB-{i:02d}" for i in range(1, 11)],
                 ["P-CSMT-03", "P-KUR-03"],
                 sum(self.blocks[f"HB-{i:02d}"].length_km for i in range(1, 11))),
                 
            Route("RT-HARBOUR-DN", "Harbour Line Down",
                 [f"HB-{i:02d}" for i in range(10, 0, -1)],
                 ["P-KUR-04", "P-CSMT-04"],
                 sum(self.blocks[f"HB-{i:02d}"].length_km for i in range(1, 11))),
        ]
        
        for route in routes:
            self.routes[route.id] = route
            
    def add_realistic_variations(self):
        """Add realistic variations like speed restrictions, gradient changes"""
        
        # Add temporary speed restrictions (common in Indian railways)
        speed_restrictions = [
            ("BL-03", 30),  # Bridge work
            ("BL-08", 40),  # Track maintenance
            ("BL-15", 50),  # Signal issues
        ]
        
        for block_id, restricted_speed in speed_restrictions:
            if block_id in self.blocks:
                self.blocks[block_id].speed_limit_kmh = min(
                    self.blocks[block_id].speed_limit_kmh, 
                    restricted_speed
                )
        
        # Add gradient variations (Mumbai's terrain)
        gradient_adjustments = [
            ("BL-05", 0.8),   # Slight climb
            ("BL-13", -0.5),  # Descent
            ("HB-09", 1.2),   # Steeper section
        ]
        
        for block_id, new_gradient in gradient_adjustments:
            if block_id in self.blocks:
                self.blocks[block_id].gradient_pct = new_gradient
                
    def save_topology(self, filename: str):
        """Save topology to JSON file"""
        topology = {
            "blocks": {k: asdict(v) for k, v in self.blocks.items()},
            "platforms": {k: asdict(v) for k, v in self.platforms.items()},
            "junctions": {k: asdict(v) for k, v in self.junctions.items()},
            "routes": {k: asdict(v) for k, v in self.routes.items()},
            "metadata": {
                "network_name": "Mumbai Central Railway Suburban",
                "total_blocks": len(self.blocks),
                "total_platforms": len(self.platforms),
                "total_route_km": sum(r.total_distance_km for r in self.routes.values()),
                "generated_date": "2025-09-14",
                "version": "1.0"
            }
        }
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(topology, f, indent=2, ensure_ascii=False)
            
    def get_network_stats(self):
        """Get network statistics"""
        total_blocks = len(self.blocks)
        total_platforms = len(self.platforms)
        total_length = sum(block.length_km for block in self.blocks.values())
        avg_speed = np.mean([block.speed_limit_kmh for block in self.blocks.values()])
        
        electrified_pct = sum(1 for b in self.blocks.values() if b.electrified) / total_blocks * 100
        
        return {
            "total_blocks": total_blocks,
            "total_platforms": total_platforms, 
            "total_length_km": round(total_length, 2),
            "avg_speed_kmh": round(avg_speed, 1),
            "electrified_pct": round(electrified_pct, 1),
            "main_tracks": sum(1 for b in self.blocks.values() if b.track_type == "MAIN"),
            "loop_tracks": sum(1 for b in self.blocks.values() if b.track_type == "LOOP"),
            "siding_tracks": sum(1 for b in self.blocks.values() if b.track_type == "SIDING"),
        }

def main():
    """Generate and save the railway topology"""
    generator = TopologyGenerator()
    
    print("Generating Mumbai Central Railway topology...")
    generator.create_mumbai_csmt_topology()
    generator.add_realistic_variations()
    
    stats = generator.get_network_stats()
    print(f"Network statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    # Save topology
    output_file = "backend/data/topology.json"
    generator.save_topology(output_file)
    print(f"\nTopology saved to {output_file}")

if __name__ == "__main__":
    main()