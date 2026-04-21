# Copyright (c) 2026 Christian Hayes <ceh303@gmail.com>
"""
YAML Configuration Loader for dronewarp Navigation Filter
Enables parameter tuning without code changes; enables reproducible research
"""

import yaml
import numpy as np
from pathlib import Path
from typing import Dict, Any

# ═════════════════════════════════════════════════════════════════════════════
# Configuration Schema & Defaults
# ═════════════════════════════════════════════════════════════════════════════

DEFAULT_CONFIG = {
    'navigation': {
        'initial_state': {
            'position_ned': [0.0, 0.0, -50.0],  # [N, E, D] in meters
            'velocity_ned': [10.0, 0.0, 0.0],   # [vN, vE, vD] in m/s
        },
        'initial_uncertainty': {
            'position_m': 20.0,         # Cold-start position uncertainty (m)
            'velocity_ms': 4.0,         # Cold-start velocity uncertainty (m/s)
            'attitude_rad': 0.1,        # Cold-start attitude uncertainty (rad)
            'accel_bias_ms2': 0.1,      # Accelerometer bias uncertainty (m/s²)
            'gyro_bias_rads': 0.01,     # Gyroscope bias uncertainty (rad/s)
        },
    },
    'imu': {
        'type': 'mpu6000',
        'interface': 'spi',
        'sample_rate_hz': 100,
        'accel_scale_mg': 16000,        # ±16g range
        'gyro_scale_dps': 2000,         # ±2000 °/s range
        'accel_noise_density': 0.5e-3,  # m/s/√Hz (from datasheet)
        'gyro_noise_density': 30e-3,    # °/hr converted to appropriate units
        'calibration': {
            'accel_bias_ms2': [0.0, 0.0, 0.0],
            'gyro_bias_rads': [0.0, 0.0, 0.0],
        },
        'simulate': True,               # Use simulated data
    },
    'gps': {
        'type': 'ubx',
        'manufacturer': 'ublox',
        'model': 'M9N',
        'interface': 'uart',
        'baudrate': 38400,
        'sample_rate_hz': 5,
        'position_accuracy_m': 2.5,     # Horizontal 1σ
        'position_accuracy_vertical_m': 5.0,  # Vertical 1σ
        'velocity_accuracy_ms': 0.1,    # 1σ
        'simulate': True,               # Use simulated data
    },
    'sensor_fusion': {
        'process_noise_inflation': 1.0,  # Q scale factor (≥1 increases process noise)
        'measurement_noise_inflation': 1.0,  # R scale factor
        'covariance_update_method': 'joseph',  # joseph | simple
    },
    'output': {
        'csv_file': 'navigation_log.csv',
        'csv_full_covariance': True,     # Log entire P matrix (vs. diagonal only)
        'mavlink': {
            'enabled': True,
            'transport': 'udp',          # udp | serial
            'udp_host': '127.0.0.1',
            'udp_port': 14550,           # QGroundControl default
            'serial_port': '/dev/ttyUSB0',
            'serial_baudrate': 115200,
            'message_rate_hz': 10,       # How often to send position updates
        },
        'verbose': True,                 # Print to console
    },
    'simulation': {
        'duration_sec': 250,
        'gps_update_rate_hz': 5,
        'imu_samples_per_gps': 20,
        'trajectory': 'circular_orbit',
        'random_seed': 42,
    },
}

# ═════════════════════════════════════════════════════════════════════════════
# Configuration Manager
# ═════════════════════════════════════════════════════════════════════════════

class ConfigManager:
    """Load, validate, and access configuration"""
    
    def __init__(self, config_file: str = None):
        """
        Initialize configuration
        
        Args:
            config_file: Path to YAML configuration file
                        If None, uses DEFAULT_CONFIG
        """
        import copy
        self.config = copy.deepcopy(DEFAULT_CONFIG)  # deep copy prevents mutating the module-level default
        
        if config_file:
            self.load_yaml(config_file)
    
    def load_yaml(self, config_file: str):
        """Load YAML configuration file and merge with defaults"""
        path = Path(config_file)
        
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_file}")
        
        with open(path, 'r') as f:
            user_config = yaml.safe_load(f) or {}
        
        # Recursive merge
        self._merge_dicts(self.config, user_config)
    
    @staticmethod
    def _merge_dicts(base: Dict, override: Dict):
        """Recursively merge override dict into base dict"""
        for key, value in override.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                ConfigManager._merge_dicts(base[key], value)
            else:
                base[key] = value
    
    def get(self, *keys: str, default: Any = None) -> Any:
        """
        Get configuration value by nested key
        
        Example:
            config.get('imu', 'accel_noise_density')
            config.get('output', 'csv_file')
        """
        value = self.config
        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default
        
        return value
    
    def to_dict(self) -> Dict:
        """Return configuration as dictionary"""
        import copy
        return copy.deepcopy(self.config)
    
    def to_yaml(self, output_file: str = None) -> str:
        """Export configuration as YAML string or file"""
        yaml_str = yaml.dump(self.config, default_flow_style=False, sort_keys=False)
        
        if output_file:
            with open(output_file, 'w') as f:
                f.write(yaml_str)
        
        return yaml_str

# ═════════════════════════════════════════════════════════════════════════════
# Create Default Configuration File
# ═════════════════════════════════════════════════════════════════════════════

def create_default_config_file(output_file: str = "dronewarp_config.yaml"):
    """Generate default YAML configuration file
    
    Useful for first-time setup or documentation
    """
    manager = ConfigManager()
    yaml_content = manager.to_yaml()
    
    with open(output_file, 'w') as f:
        f.write("""# dronewarp Navigation Filter Configuration
# 
# This file configures:
# - IMU (MPU-6000) sensor parameters
# - GPS (u-blox M9N) sensor parameters
# - Kalman filter tuning (covariance matrices)
# - Input/output interfaces (UART, SPI, MAVLink, CSV)
# - Simulation parameters (for testing without hardware)

""")
        f.write(yaml_content)
    
    print(f"✓ Created default configuration: {output_file}")

# ═════════════════════════════════════════════════════════════════════════════
# Configuration Validation
# ═════════════════════════════════════════════════════════════════════════════

def validate_config(config: Dict) -> bool:
    """
    Validate configuration for common errors
    
    Returns:
        True if valid, raises exception otherwise
    """
    # Required sections
    required = ['imu', 'gps', 'output']
    for section in required:
        if section not in config:
            raise ValueError(f"Missing required section: {section}")
    
    # IMU validation
    imu_cfg = config['imu']
    if imu_cfg.get('accel_noise_density', 0) >= 1.0:
        raise ValueError("IMU accel_noise_density seems too high (should be << 1.0)")
    
    # GPS validation
    gps_cfg = config['gps']
    if gps_cfg.get('position_accuracy_m', 0) < 0.1 or gps_cfg.get('position_accuracy_m', 100) > 100:
        raise ValueError("GPS position_accuracy_m out of realistic range (0.1–100 m)")
    
    # Simulation validation
    sim_cfg = config.get('simulation', {})
    if sim_cfg.get('duration_sec', 0) <= 0:
        raise ValueError("simulation.duration_sec must be positive")
    
    return True

# ═════════════════════════════════════════════════════════════════════════════
# Example Configuration Files (In-Code Templates)
# ═════════════════════════════════════════════════════════════════════════════

EXAMPLE_CONFIGS = {
    'realistic_hardware': """
# Realistic Hardware Configuration
# For actual MPU-6000 + u-blox M9N on a DJI or custom drone

navigation:
  initial_uncertainty:
    position_m: 20.0      # Cold-start 20m error
    velocity_ms: 4.0      # Cold-start velocity error

imu:
  type: mpu6000
  simulate: false         # Use real hardware
  interface: spi
  sample_rate_hz: 100
  # Empirically measured under propeller vibration
  accel_noise_density: 1.5e-3    # Multiplied by ~3 from datasheet
  gyro_noise_density: 1.0e-3     # Empirical propeller effect
  calibration:
    accel_bias_ms2: [0.01, -0.02, 0.05]  # From calibration procedure
    gyro_bias_rads: [0.001, -0.001, 0.0]

gps:
  type: ubx
  simulate: false         # Use real hardware
  position_accuracy_m: 5.0  # Realistic multipath in suburbs
  position_accuracy_vertical_m: 10.0

sensor_fusion:
  process_noise_inflation: 2.0    # Increase Q for harder environment
  measurement_noise_inflation: 1.5  # GPS more noisy than nominal

output:
  csv_file: flight_data.csv
  mavlink:
    enabled: true
    transport: udp
    udp_host: 127.0.0.1   # QGroundControl
    udp_port: 14550
    message_rate_hz: 10

simulation:
  duration_sec: 600
  """,
    
    'simulation_clean': """
# Clean Simulation (Idealized Conditions)
# For algorithm validation, not hardware comparison

imu:
  simulate: true          # Synthetic data
  accel_noise_density: 0.5e-3    # Datasheet ideal
  gyro_noise_density: 30e-3      # Datasheet ideal

gps:
  simulate: true
  position_accuracy_m: 2.5       # Open sky
  position_accuracy_vertical_m: 5.0

sensor_fusion:
  process_noise_inflation: 1.0   # No inflation
  measurement_noise_inflation: 1.0

output:
  csv_file: simulation_log.csv
  mavlink:
    enabled: false     # No GCS in pure simulation

simulation:
  duration_sec: 250
  random_seed: 42
  """,
    
    'production_drone': """
# Production Drone Configuration
# For deployed systems (DJI, ArduPilot, etc.)

imu:
  simulate: false
  interface: spi
  accel_noise_density: 2.0e-3    # Conservative w/ vibration
  gyro_noise_density: 1.5e-3

gps:
  simulate: false
  model: M9N
  position_accuracy_m: 3.0       # With multipath model
  position_accuracy_vertical_m: 8.0

sensor_fusion:
  process_noise_inflation: 1.5    # Robust tuning
  measurement_noise_inflation: 2.0
  covariance_update_method: joseph  # Numerically stable

output:
  csv_full_covariance: true      # Full 15×15 for analysis
  mavlink:
    enabled: true
    transport: serial            # Onboard autopilot link
    serial_port: /dev/ttyS1
    serial_baudrate: 115200
    message_rate_hz: 20

simulation:
  duration_sec: 0  # 0 = disable, use real sensors
  """,
}

def save_example_config(example_name: str, output_file: str):
    """Save an example configuration to file"""
    if example_name not in EXAMPLE_CONFIGS:
        raise ValueError(f"Unknown example: {example_name}")
    
    with open(output_file, 'w') as f:
        f.write(EXAMPLE_CONFIGS[example_name])
    
    print(f"✓ Saved example config '{example_name}' to {output_file}")

# ═════════════════════════════════════════════════════════════════════════════
# Example Usage
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("dronewarp Configuration System")
    print("=" * 50)
    
    # Create example configs
    save_example_config('realistic_hardware', 'config_hardware.yaml')
    save_example_config('simulation_clean', 'config_simulation.yaml')
    save_example_config('production_drone', 'config_production.yaml')
    
    # Test config manager
    config = ConfigManager('config_simulation.yaml')
    
    print(f"\nLoaded configuration:")
    print(f"  IMU type: {config.get('imu', 'type')}")
    print(f"  GPS accuracy: {config.get('gps', 'position_accuracy_m')} m")
    print(f"  Simulation duration: {config.get('simulation', 'duration_sec')} sec")
    print(f"  CSV output: {config.get('output', 'csv_file')}")
    
    # Validate
    validate_config(config.to_dict())
    print("\n✓ Configuration valid")
