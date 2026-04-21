# Copyright (c) 2026 Christian Hayes <ceh303@gmail.com>
"""
MPU-6000 SPI Interface Driver
3-axis accelerometer and gyroscope data acquisition
Reference: InvenSense MPU-6000 Product Specification Revision 3.4
"""

import struct
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple
from enum import IntEnum

# ═════════════════════════════════════════════════════════════════════════════
# Register Addresses & Configuration
# ═════════════════════════════════════════════════════════════════════════════

class MPU6000Register(IntEnum):
    """MPU-6000 Register Map"""
    SELF_TEST_X = 0x0D
    SELF_TEST_Y = 0x0E
    SELF_TEST_Z = 0x0F
    SELF_TEST_A = 0x10
    SMPLRT_DIV = 0x19      # Sample Rate Divider
    CONFIG = 0x1A           # Configuration
    GYRO_CONFIG = 0x1B      # Gyroscope Configuration
    ACCEL_CONFIG = 0x1C     # Accelerometer Configuration
    FIFO_EN = 0x23          # FIFO Enable
    I2C_MST_CTRL = 0x24     # I2C Master Control
    INT_PIN_CFG = 0x37      # Interrupt Pin Configuration
    INT_ENABLE = 0x38       # Interrupt Enable
    INT_STATUS = 0x3A       # Interrupt Status
    ACCEL_XOUT_H = 0x3B     # Accelerometer X-axis High Byte
    ACCEL_XOUT_L = 0x3C
    ACCEL_YOUT_H = 0x3D
    ACCEL_YOUT_L = 0x3E
    ACCEL_ZOUT_H = 0x3F
    ACCEL_ZOUT_L = 0x40
    TEMP_OUT_H = 0x41       # Temperature High Byte
    TEMP_OUT_L = 0x42
    GYRO_XOUT_H = 0x43      # Gyroscope X-axis High Byte
    GYRO_XOUT_L = 0x44
    GYRO_YOUT_H = 0x45
    GYRO_YOUT_L = 0x46
    GYRO_ZOUT_H = 0x47
    GYRO_ZOUT_L = 0x48
    USER_CTRL = 0x6A        # User Control
    PWR_MGMT_1 = 0x6B       # Power Management 1
    PWR_MGMT_2 = 0x6C       # Power Management 2
    WHO_AM_I = 0x75         # Who Am I (should return 0x68)
    FIFO_COUNTH = 0x72      # FIFO Count High Byte
    FIFO_COUNTL = 0x73
    FIFO_R_W = 0x74         # FIFO Read/Write

# ═════════════════════════════════════════════════════════════════════════════
# Data Structures
# ═════════════════════════════════════════════════════════════════════════════

@dataclass
class IMUMeasurement:
    """Single IMU measurement from MPU-6000"""
    timestamp_ms: float
    accel_raw: np.ndarray       # [ax, ay, az] in raw counts (±32768 @ ±16g)
    gyro_raw: np.ndarray        # [gx, gy, gz] in raw counts (±32768 @ ±2000 °/s)
    temp_raw: int               # Temperature in raw counts
    
    # Calibration parameters
    accel_scale: float = 9.81 / 2048.0    # m/s² per count (±16g range, 16-bit)
    gyro_scale: float = 2000 / 32768.0    # °/s per count (±2000 °/s range, 16-bit)
    
    def to_physical_units(self, accel_bias: np.ndarray = None, 
                         gyro_bias: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray]:
        """Convert raw counts to physical units (m/s², rad/s) and apply bias correction
        
        Args:
            accel_bias: Bias in m/s² (shape 3)
            gyro_bias: Bias in rad/s (shape 3)
        
        Returns:
            accel_calibrated: [ax, ay, az] in m/s²
            gyro_calibrated: [gx, gy, gz] in rad/s
        """
        accel_calib = self.accel_raw.astype(float) * self.accel_scale
        gyro_calib = self.gyro_raw.astype(float) * self.gyro_scale * np.pi / 180.0  # °/s → rad/s
        
        if accel_bias is not None:
            accel_calib -= accel_bias
        if gyro_bias is not None:
            gyro_calib -= gyro_bias
        
        return accel_calib, gyro_calib

# ═════════════════════════════════════════════════════════════════════════════
# MPU-6000 Driver (Simulated & Real)
# ═════════════════════════════════════════════════════════════════════════════

class MPU6000Driver:
    """
    MPU-6000 SPI Interface
    Can operate in two modes:
    1. Simulate mode: Generate synthetic IMU data with realistic noise
    2. Hardware mode: Interface with real SPI device (requires pysmbus or pigpio)
    """
    
    def __init__(self, chip_select_pin: int = 8, device: str = None, simulate: bool = True):
        """
        Initialize MPU-6000 driver
        
        Args:
            chip_select_pin: GPIO pin for SPI chip select
            device: SPI device path (e.g., '/dev/spidev0.0')
            simulate: If True, generate synthetic data; else try real hardware
        """
        self.chip_select_pin = chip_select_pin
        self.device = device
        self.simulate = simulate
        
        # Calibration parameters (from datasheet / empirical calibration)
        self.accel_bias = np.array([0.0, 0.0, 0.0])  # m/s²
        self.gyro_bias = np.array([0.0, 0.0, 0.0])   # rad/s
        self.accel_scale = np.eye(3)  # Misalignment correction matrix
        
        # IMU noise model (Allan variance based)
        self.accel_noise_density = 0.5e-3   # m/s/√Hz
        self.gyro_noise_density = 30 * np.pi / 180 / 3600  # rad/s/√Hz
        
        # State for simulation
        self.sample_count = 0
        self.true_accel = np.array([0.0, 0.0, -9.81])  # Start at rest (gravity)
        self.true_gyro = np.array([0.0, 0.0, 0.0])
        
        if not self.simulate:
            self._init_hardware()
    
    def _init_hardware(self):
        """Initialize real SPI hardware (not implemented for simulation)"""
        try:
            import spidev
            self.spi = spidev.SpiDev()
            self.spi.open(0, 0)  # Bus 0, device 0
            self.spi.max_speed_hz = 1000000  # 1 MHz SPI clock
            self.spi.mode = 3  # SPI mode 3 (CPOL=1, CPHA=1)
        except ImportError:
            print("Warning: spidev not available; falling back to simulation")
            self.simulate = True
    
    def read_registers(self, start_addr: int, length: int) -> bytes:
        """Read one or more registers via SPI
        
        UBX Format: [READ_FLAG(1) | ADDR(7)] [dummy bytes...]
        """
        if self.simulate:
            return self._read_registers_simulated(start_addr, length)
        else:
            return self._read_registers_hardware(start_addr, length)
    
    def _read_registers_simulated(self, start_addr: int, length: int) -> bytes:
        """Simulate register read (for testing without hardware)"""
        # Synthetic data: create IMU readings with realistic noise
        data = bytearray()
        
        if start_addr == MPU6000Register.ACCEL_XOUT_H:
            # Read accelerometer + gyroscope + temperature (14 bytes total)
            accel_raw = self._add_measurement_noise(self.true_accel)
            gyro_raw = self._add_measurement_noise(self.true_gyro, self.gyro_noise_density)
            temp_raw = 0  # Arbitrary temperature
            
            # Pack as 16-bit signed integers (big-endian)
            # Sensitivity: 9.81/2048 m/s² per count (±16g range, 2048 LSB/g).
            # Input true_accel is in m/s², so divide by the per-count value to get counts.
            _a_scale = 9.81 / 2048.0
            data.extend(struct.pack('>h', max(-32768, min(32767, int(accel_raw[0] / _a_scale)))))
            data.extend(struct.pack('>h', max(-32768, min(32767, int(accel_raw[1] / _a_scale)))))
            data.extend(struct.pack('>h', max(-32768, min(32767, int(accel_raw[2] / _a_scale)))))
            data.extend(struct.pack('>h', int(temp_raw)))
            _g_scale = 2000.0 / 32768.0 * np.pi / 180.0   # rad/s per count  (±2000 °/s, 16-bit)
            data.extend(struct.pack('>h', max(-32768, min(32767, int(gyro_raw[0] / _g_scale)))))  # ±2000°/s
            data.extend(struct.pack('>h', max(-32768, min(32767, int(gyro_raw[1] / _g_scale)))))
            data.extend(struct.pack('>h', max(-32768, min(32767, int(gyro_raw[2] / _g_scale)))))
        
        elif start_addr == MPU6000Register.WHO_AM_I:
            data.append(0x68)  # MPU-6000 WHO_AM_I value
        
        return bytes(data[:length])
    
    def _read_registers_hardware(self, start_addr: int, length: int) -> bytes:
        """Read from real hardware via SPI"""
        # SPI read: MSB=1 for read operation
        cmd = [(start_addr | 0x80)] + [0x00] * length
        return bytes(self.spi.xfer2(cmd)[1:])
    
    @staticmethod
    def _add_measurement_noise(true_value: np.ndarray, noise_density: float = 0.5e-3) -> np.ndarray:
        """Add white Gaussian noise to measurement
        
        noise_density: Standard deviation in physical units (m/s² or rad/s per √Hz)
        Sample rate: 100 Hz → Δt = 0.01 s → √Δt ≈ 0.1
        Noise std per sample = noise_density * √Δt
        """
        dt = 0.01  # 100 Hz
        noise_std = noise_density * np.sqrt(dt)
        noise = np.random.randn(3) * noise_std
        return true_value + noise
    
    def get_measurement(self, timestamp_ms: float = None) -> IMUMeasurement:
        """Read one complete IMU measurement
        
        Returns:
            IMUMeasurement object with accel, gyro, and temperature
        """
        if timestamp_ms is None:
            timestamp_ms = self.sample_count * 10.0  # 100 Hz
        
        # Read 14 bytes: 6 accel + 2 temp + 6 gyro
        raw_data = self.read_registers(MPU6000Register.ACCEL_XOUT_H, 14)
        
        # Unpack: 7 signed 16-bit values (big-endian)
        values = struct.unpack('>7h', raw_data)
        
        accel_raw = np.array(values[0:3], dtype=np.int16)
        temp_raw = values[3]
        gyro_raw = np.array(values[4:7], dtype=np.int16)
        
        self.sample_count += 1
        
        return IMUMeasurement(
            timestamp_ms=timestamp_ms,
            accel_raw=accel_raw,
            gyro_raw=gyro_raw,
            temp_raw=temp_raw
        )
    
    def set_bias(self, accel_bias: np.ndarray, gyro_bias: np.ndarray):
        """Set calibration bias (from previous calibration routine)"""
        self.accel_bias = accel_bias.copy()
        self.gyro_bias = gyro_bias.copy()

# ═════════════════════════════════════════════════════════════════════════════
# Factory Function for Easy Integration
# ═════════════════════════════════════════════════════════════════════════════

def create_imu_driver(config: dict) -> MPU6000Driver:
    """Create IMU driver from configuration dictionary
    
    Example config:
        {
            'type': 'mpu6000',
            'interface': 'spi',
            'chip_select': 8,
            'simulate': True,
            'accel_bias': [0.01, -0.02, 0.05],  # m/s²
            'gyro_bias': [0.001, -0.001, 0.0]   # rad/s
        }
    """
    simulate = config.get('simulate', True)
    driver = MPU6000Driver(
        chip_select_pin=config.get('chip_select', 8),
        device=config.get('device'),
        simulate=simulate
    )
    
    if 'accel_bias' in config:
        accel_bias = np.array(config['accel_bias'])
        gyro_bias = np.array(config['gyro_bias']) if 'gyro_bias' in config else np.zeros(3)
        driver.set_bias(accel_bias, gyro_bias)
    
    return driver

# ═════════════════════════════════════════════════════════════════════════════
# Self-Test & Calibration Routines
# ═════════════════════════════════════════════════════════════════════════════

def calibrate_mpu6000(driver: MPU6000Driver, duration_sec: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    """
    Self-calibration: Collect samples while device is stationary
    
    Assumes device is on level surface, at rest
    Returns:
        accel_bias: Accelerometer bias in m/s²
        gyro_bias: Gyroscope bias in rad/s
    """
    n_samples = int(100 * duration_sec)  # 100 Hz sample rate
    accel_samples = np.zeros((n_samples, 3))
    gyro_samples = np.zeros((n_samples, 3))
    
    print(f"Calibrating MPU-6000 for {duration_sec} seconds (keep device stationary)...")
    
    for i in range(n_samples):
        meas = driver.get_measurement()
        accel_calib, gyro_calib = meas.to_physical_units()
        accel_samples[i] = accel_calib
        gyro_samples[i] = gyro_calib
        
        if (i + 1) % 100 == 0:
            print(f"  [{i+1}/{n_samples}]")
    
    # Compute mean bias
    accel_bias = np.mean(accel_samples, axis=0)
    accel_bias[2] += 9.81  # Remove gravity from Z-axis (Z-down: at rest reads -9.81, so bias = mean + 9.81)
    gyro_bias = np.mean(gyro_samples, axis=0)
    
    print(f"\nCalibration Results:")
    print(f"  Accel bias: {accel_bias}")
    print(f"  Gyro bias: {gyro_bias}")
    
    driver.set_bias(accel_bias, gyro_bias)
    return accel_bias, gyro_bias

# ═════════════════════════════════════════════════════════════════════════════
# Example Usage
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Test: Create simulated IMU driver
    config = {
        'type': 'mpu6000',
        'interface': 'spi',
        'simulate': True,
        'accel_bias': [0.0, 0.0, 0.0],
        'gyro_bias': [0.0, 0.0, 0.0]
    }
    
    imu = create_imu_driver(config)
    
    print("MPU-6000 Simulated IMU Test")
    print("=" * 50)
    
    # Read 10 samples
    for i in range(10):
        meas = imu.get_measurement()
        accel, gyro = meas.to_physical_units(imu.accel_bias, imu.gyro_bias)
        print(f"[{i:2d}] Accel: {accel}, Gyro: {gyro}")
    
    print("\n✓ IMU driver test complete")
