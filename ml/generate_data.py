import numpy as np
import pandas as pd
import os

def generate_road_data(num_samples_per_class=400, output_path="road_telemetry_dataset.csv"):
    np.random.seed(42)
    
    classes = [
        "Smooth (Dry)",
        "Smooth (Wet)",
        "Potholes",
        "Rough / Gravel",
        "Icy / Snow"
    ]
    
    data = []
    
    for cls in classes:
        for _ in range(num_samples_per_class):
            if cls == "Smooth (Dry)":
                # Safe, normal driving
                vibration_z = np.random.normal(1.0, 0.05)   # Centered around 1G (gravity)
                vibration_x = np.random.normal(0.05, 0.02)  # Low lateral movement
                vibration_y = np.random.normal(0.05, 0.02)  # Low longitudinal movement
                speed = np.random.uniform(50, 110)          # Normal highway speeds
                wetness = np.random.uniform(0, 15)          # Dry road
                temperature = np.random.uniform(5, 35)      # Mild to warm temperature
                roughness_index = np.random.uniform(0.05, 0.20) # Smooth road
                
            elif cls == "Smooth (Wet)":
                # Wet but smooth road, moderate traction hazard
                vibration_z = np.random.normal(1.02, 0.06)
                vibration_x = np.random.normal(0.08, 0.03)  # Slightly more sway on wet road
                vibration_y = np.random.normal(0.07, 0.03)
                speed = np.random.uniform(40, 90)           # Drivers slow down slightly
                wetness = np.random.uniform(55, 100)        # High wetness
                temperature = np.random.uniform(2, 30)      # Above freezing
                roughness_index = np.random.uniform(0.08, 0.25)
                
            elif cls == "Potholes":
                # High impact hazard, sharp vertical vibration spikes
                vibration_z = np.random.normal(1.4, 0.35)   # Higher average and high variance
                vibration_x = np.random.normal(0.25, 0.12)  # Swerving / lateral shocks
                vibration_y = np.random.normal(0.20, 0.10)  # Brake/accelerate shocks
                speed = np.random.uniform(20, 60)           # Slower speed due to bad road
                wetness = np.random.uniform(5, 80)          # Can be dry or water-filled
                temperature = np.random.uniform(-5, 35)
                roughness_index = np.random.uniform(0.55, 0.85) # High roughness
                
            elif cls == "Rough / Gravel":
                # Consistent high-frequency vibration
                vibration_z = np.random.normal(1.25, 0.15)  # Constantly bumpy
                vibration_x = np.random.normal(0.35, 0.08)  # High lateral vibration
                vibration_y = np.random.normal(0.30, 0.08)  # High longitudinal vibration
                speed = np.random.uniform(20, 50)           # Slow driving on unpaved roads
                wetness = np.random.uniform(0, 90)
                temperature = np.random.uniform(-5, 35)
                roughness_index = np.random.uniform(0.60, 0.95) # Very high roughness
                
            elif cls == "Icy / Snow":
                # Slippery hazard, low temperature, high wetness
                vibration_z = np.random.normal(1.02, 0.04)  # Snow can fill bumps, making it feel "flat"
                vibration_x = np.random.normal(0.12, 0.05)  # Micro-slips create lateral drift
                vibration_y = np.random.normal(0.10, 0.04)
                speed = np.random.uniform(20, 45)           # Very slow speeds for safety
                wetness = np.random.uniform(80, 100)        # Ice/snow melt causes high moisture
                temperature = np.random.uniform(-15, 1.5)   # Below freezing
                roughness_index = np.random.uniform(0.15, 0.45) # Packed snow/ice texture
                
            data.append([
                vibration_x,
                vibration_y,
                vibration_z,
                speed,
                wetness,
                temperature,
                roughness_index,
                cls
            ])
            
    columns = [
        "vibration_x", "vibration_y", "vibration_z", 
        "speed", "wetness", "temperature", "roughness_index", 
        "road_condition"
    ]
    
    df = pd.DataFrame(data, columns=columns)
    
    # Shuffle the dataset
    df = df.sample(frac=1).reset_index(drop=True)
    
    df.to_csv(output_path, index=False)
    print(f"Dataset successfully generated with {len(df)} samples and saved to {output_path}")
    return df

if __name__ == "__main__":
    generate_road_data()
