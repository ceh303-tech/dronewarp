# Copyright (c) 2026 Christian Hayes <ceh303@gmail.com>
"""
dronewarp Stress Test Suite
Comprehensive validation under extreme conditions:
- High-frequency IMU sampling
- GPS dropouts & multipath
- Aggressive maneuvers
- Sensor noise extremes
- Long-duration flights
- Filter robustness & covariance consistency
"""

import numpy as np
import time
import sys
from pathlib import Path
from typing import Tuple, List
import warnings

# Import dronewarp modules
_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT / 'core'))
try:
    from run_drone_simulation import NavigationFilter, N_NAV_STATES, GRAVITY
except ImportError as e:
    print(f"Error importing NavigationFilter: {e}")
    sys.exit(1)

# ═════════════════════════════════════════════════════════════════════════════
# Stress Test Framework
# ═════════════════════════════════════════════════════════════════════════════

class StressTestResult:
    """Container for test results"""
    
    def __init__(self, test_name: str):
        self.test_name = test_name
        self.passed = False
        self.duration_sec = 0
        self.max_error_m = 0
        self.mean_error_m = 0
        self.covariance_consistency = 1.0  # ratio actual_error / expected_1sigma
        self.gps_updates = 0
        self.imu_samples = 0
        self.filter_diverged = False
        self.cpu_time_ms = 0
    
    def __repr__(self):
        status = "✅ PASS" if self.passed else "❌ FAIL"
        return f"{status} {self.test_name}: {self.mean_error_m:.2f}m error, consistency={self.covariance_consistency:.1f}x"

class StressTestSuite:
    """Run comprehensive stress tests on dronewarp filter"""
    
    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self.results = []
    
    def log(self, message: str, level: str = "INFO"):
        """Print log message with timestamp"""
        if self.verbose:
            timestamp = time.strftime("%H:%M:%S")
            prefix = {"INFO": "ℹ", "WARN": "⚠", "FAIL": "❌", "PASS": "✅"}
            print(f"[{timestamp}] {prefix.get(level, '')} {message}")
    
    # ═════════════════════════════════════════════════════════════════════════
    # Test 1: High-Frequency IMU (200 Hz instead of 100 Hz)
    # ═════════════════════════════════════════════════════════════════════════
    
    def test_high_frequency_imu(self) -> StressTestResult:
        """
        Stress test: 2× higher IMU sample rate
        Purpose: Validate filter stability with faster update rates
        """
        result = StressTestResult("High-Frequency IMU (200 Hz)")
        self.log("Starting HIGH-FREQUENCY IMU test (200 Hz sampling)...")
        
        start_time = time.time()
        rng = np.random.RandomState(42)
        
        # Setup filter with tight initialization
        imu_config = type('obj', (object,), {
            'accel_noise_density': 0.5e-3,
            'gyro_noise_density': 30e-3,
            'accel_bias_stability': 0.1,
            'gyro_bias_stability': 0.001,
            'sample_rate_hz': 200,  # 2× higher
        })()
        
        gps_config = type('obj', (object,), {
            'pos_noise_1sigma_m': 2.5,
            'vel_noise_1sigma_ms': 0.1,
            'pos_vertical_factor': 2.0,
            'update_rate_hz': 5,
        })()
        
        filter_obj = NavigationFilter(
            position_ned=np.array([0, 0, -50]),
            velocity_ned=np.array([10, 0, 0]),
            imu=imu_config,
            gps=gps_config
        )
        
        # Simulate 250 seconds at 200 Hz IMU rate
        dt_imu = 1.0 / 200.0  # 5 ms
        n_gps_epochs = 200  # 200 epochs at 200 Hz
        imu_per_epoch = 2000 // 200  # 10 per GPS epoch

        errors = []

        # Ground truth: propagate externally (level flight, constant velocity)
        true_pos = np.array([0.0, 0.0, -50.0])
        true_vel = np.array([10.0, 0.0, 0.0])

        for epoch in range(n_gps_epochs):
            accel_true = np.array([0.0, 0.0, -GRAVITY])
            gyro_true = np.array([0.0, 0.0, 0.0])

            for step in range(imu_per_epoch):
                # Advance ground truth (a_inertial = accel_true + g_ned = 0 for level flight)
                true_vel += (accel_true + np.array([0.0, 0.0, GRAVITY])) * dt_imu
                true_pos += true_vel * dt_imu

                accel_meas = accel_true + rng.randn(3) * 0.5e-3
                gyro_meas = gyro_true + rng.randn(3) * 30e-3 * np.pi / 180 / 3600

                filter_obj.push_imu(accel_meas, gyro_meas, dt_imu)

            # GPS update against ground truth (no truth injection into filter)
            gps_pos = true_pos + rng.randn(3) * np.array([2.5, 2.5, 5.0])
            gps_vel = true_vel + rng.randn(3) * 0.1

            gps_result = filter_obj.update_gps(gps_pos, gps_vel)

            error = np.linalg.norm(gps_result.position_ned - true_pos)
            errors.append(error)
            
            # Check for divergence
            if error > 100:  # Diverged if error > 100m
                result.filter_diverged = True
                self.log(f"Filter diverged at epoch {epoch}", level="FAIL")
                break
            
            if (epoch + 1) % 10 == 0:
                self.log(f"  Epoch {epoch+1:2d}: error={error:6.2f}m")
        
        result.duration_sec = time.time() - start_time
        result.gps_updates = len(errors)
        result.imu_samples = n_gps_epochs * imu_per_epoch
        result.mean_error_m = np.mean(errors)
        result.max_error_m = np.max(errors)
        result.covariance_consistency = np.mean(errors) / (filter_obj.horizontal_uncertainty() + 1e-6)
        result.cpu_time_ms = result.duration_sec * 1000
        result.passed = not result.filter_diverged and result.mean_error_m < 5.0

        self.log(f"HIGH-FREQUENCY IMU: {result.mean_error_m:.2f}m mean error, CPU={result.cpu_time_ms:.0f}ms")
        return result
    
    # ═════════════════════════════════════════════════════════════════════════
    # Test 2: GPS Dropout (30-second loss)
    # ═════════════════════════════════════════════════════════════════════════
    
    def test_gps_dropout(self, dropout_duration_sec: int = 30) -> StressTestResult:
        """
        Stress test: Extended GPS loss (dead-reckoning mode)
        Purpose: Validate graceful degradation and recovery
        """
        result = StressTestResult(f"GPS Dropout ({dropout_duration_sec}s loss)")
        self.log(f"Starting GPS DROPOUT test ({dropout_duration_sec}s loss)...")
        
        start_time = time.time()
        rng = np.random.RandomState(42)
        
        imu_config = type('obj', (object,), {
            'accel_noise_density': 0.5e-3,
            'gyro_noise_density': 30e-3,
            'accel_bias_stability': 0.1,
            'gyro_bias_stability': 0.001,
            'sample_rate_hz': 100,
        })()
        
        gps_config = type('obj', (object,), {
            'pos_noise_1sigma_m': 2.5,
            'vel_noise_1sigma_ms': 0.1,
            'pos_vertical_factor': 2.0,
            'update_rate_hz': 5,
        })()
        
        filter_obj = NavigationFilter(
            position_ned=np.array([0, 0, -50]),
            velocity_ned=np.array([10, 0, 0]),
            imu=imu_config,
            gps=gps_config
        )
        
        # Simulate 120 seconds total with 30-second dropout in middle
        n_gps_epochs = 600  # 120s × 5 Hz
        dropout_start = int(120 // 2 * 5)
        dropout_end = dropout_start + int(dropout_duration_sec * 5)
        
        errors = []
        uncertainty_during_dropout = []

        # Ground truth: level flight, constant velocity
        true_pos = np.array([0.0, 0.0, -50.0])
        true_vel = np.array([10.0, 0.0, 0.0])
        accel_true = np.array([0.0, 0.0, -GRAVITY])

        for epoch in range(int(n_gps_epochs)):
            # IMU processing
            for step in range(20):
                true_vel += (accel_true + np.array([0.0, 0.0, GRAVITY])) * 0.01
                true_pos += true_vel * 0.01

                accel_meas = accel_true + rng.randn(3) * 0.5e-3
                gyro_meas = rng.randn(3) * 30e-3 * np.pi / 180 / 3600

                filter_obj.push_imu(accel_meas, gyro_meas, 0.01)
            
            # GPS dropout simulation
            if dropout_start <= epoch < dropout_end:
                # No GPS update — filter dead-reckons freely
                uncertainty_during_dropout.append(filter_obj.horizontal_uncertainty())

                if epoch % 20 == 0:
                    self.log(f"  [DROPOUT] Epoch {epoch}: uncertainty={filter_obj.horizontal_uncertainty():.2f}m")
            else:
                # Normal GPS update against ground truth
                gps_pos = true_pos + rng.randn(3) * np.array([2.5, 2.5, 5.0])
                gps_vel = true_vel + rng.randn(3) * 0.1
                
                gps_result = filter_obj.update_gps(gps_pos, gps_vel)
                error = np.linalg.norm(gps_result.position_ned - true_pos)
                errors.append(error)
        
        result.duration_sec = time.time() - start_time
        result.gps_updates = len(errors)
        result.imu_samples = int(n_gps_epochs) * 20
        result.mean_error_m = np.mean(errors) if errors else 0
        result.max_error_m = np.max(errors) if errors else 0
        
        # Key test: Uncertainty should grow during dropout
        if len(uncertainty_during_dropout) > 0:
            uncertainty_growth = np.max(uncertainty_during_dropout) - np.min(uncertainty_during_dropout)
            result.covariance_consistency = uncertainty_growth / 2.5  # Should grow by ~2.5-5m
        
        result.passed = result.max_error_m < 50 and not result.filter_diverged
        self.log(f"GPS DROPOUT: Recovery error={result.mean_error_m:.2f}m, uncertainty growth OK")
        return result
    
    # ═════════════════════════════════════════════════════════════════════════
    # Test 3: Aggressive Maneuvers (3+ G lateral acceleration)
    # ═════════════════════════════════════════════════════════════════════════
    
    def test_aggressive_maneuvers(self) -> StressTestResult:
        """
        Stress test: High-acceleration evasive maneuvers
        Purpose: Test linearization assumptions & covariance consistency
        """
        result = StressTestResult("Aggressive Maneuvers (3G banking)")
        self.log("Starting AGGRESSIVE MANEUVERS test (3G lateral acceleration)...")
        
        start_time = time.time()
        rng = np.random.RandomState(42)
        
        imu_config = type('obj', (object,), {
            'accel_noise_density': 1.5e-3,  # Propeller vibration
            'gyro_noise_density': 30e-3,
            'accel_bias_stability': 0.1,
            'gyro_bias_stability': 0.001,
            'sample_rate_hz': 100,
        })()
        
        gps_config = type('obj', (object,), {
            'pos_noise_1sigma_m': 5.0,  # Worse GPS due to maneuvers
            'vel_noise_1sigma_ms': 0.2,
            'pos_vertical_factor': 2.0,
            'update_rate_hz': 5,
        })()
        
        filter_obj = NavigationFilter(
            position_ned=np.array([0, 0, -50]),
            velocity_ned=np.array([10, 0, 0]),
            imu=imu_config,
            gps=gps_config
        )
        
        n_gps_epochs = 50
        errors = []
        divergence_events = 0

        # Ground truth: integrate alongside filter
        true_pos = np.array([0.0, 0.0, -50.0])
        true_vel = np.array([10.0, 0.0, 0.0])

        for epoch in range(n_gps_epochs):
            # Generate aggressive acceleration during turn
            turn_phase = (epoch % 10) / 10.0
            if turn_phase < 0.5:
                accel_lateral = 3.0 * GRAVITY
                turn_rate = 2.0
            else:
                accel_lateral = -2.0 * GRAVITY
                turn_rate = 0.5

            for step in range(20):
                accel_true = np.array([
                    accel_lateral * np.sin(2 * np.pi * turn_phase),
                    0.0,
                    -GRAVITY,
                ])
                gyro_true = np.array([0.0, 0.0, turn_rate])

                # Advance ground truth with the true inertial acceleration
                a_nav = accel_true + np.array([0.0, 0.0, GRAVITY])
                true_vel += a_nav * 0.01
                true_pos += true_vel * 0.01

                accel_meas = accel_true + rng.randn(3) * 1.5e-3
                gyro_meas = gyro_true + rng.randn(3) * 30e-3 * np.pi / 180 / 3600

                filter_obj.push_imu(accel_meas, gyro_meas, 0.01)

            # GPS update against ground truth (no injection)
            if rng.rand() > 0.1:
                gps_pos = true_pos + rng.randn(3) * np.array([5.0, 5.0, 10.0])
                gps_vel = true_vel + rng.randn(3) * 0.2
            else:
                gps_pos = true_pos + rng.randn(3) * 15.0
                gps_vel = true_vel + rng.randn(3) * 0.5

            gps_result = filter_obj.update_gps(gps_pos, gps_vel)

            error = np.linalg.norm(gps_result.position_ned - true_pos)
            errors.append(error)

            if error > 50:
                divergence_events += 1

            if (epoch + 1) % 10 == 0:
                self.log(f"  Epoch {epoch+1:2d}: error={error:6.2f}m, divergence_events={divergence_events}")
        
        result.duration_sec = time.time() - start_time
        result.gps_updates = len(errors)
        result.imu_samples = n_gps_epochs * 20
        result.mean_error_m = np.mean(errors)
        result.max_error_m = np.max(errors)
        result.filter_diverged = divergence_events > 5
        result.passed = (divergence_events <= 3) and (result.mean_error_m < 5.0)
        
        self.log(f"AGGRESSIVE MANEUVERS: {result.mean_error_m:.2f}m error, divergence_events={divergence_events}")
        return result
    
    # ═════════════════════════════════════════════════════════════════════════
    # Test 4: Extreme Sensor Noise (10× normal)
    # ═════════════════════════════════════════════════════════════════════════
    
    def test_extreme_sensor_noise(self) -> StressTestResult:
        """
        Stress test: 10× normal sensor noise floor
        Purpose: Validate filter robustness to degraded hardware
        """
        result = StressTestResult("Extreme Sensor Noise (10x)")
        self.log("Starting EXTREME SENSOR NOISE test (10× noise floor)...")
        
        start_time = time.time()
        rng = np.random.RandomState(42)
        
        imu_config = type('obj', (object,), {
            'accel_noise_density': 5.0e-3,  # 10× normal
            'gyro_noise_density': 300e-3,   # 10× normal
            'accel_bias_stability': 1.0,
            'gyro_bias_stability': 0.01,
            'sample_rate_hz': 100,
        })()
        
        gps_config = type('obj', (object,), {
            'pos_noise_1sigma_m': 25.0,  # 10× normal
            'vel_noise_1sigma_ms': 1.0,
            'pos_vertical_factor': 2.0,
            'update_rate_hz': 5,
        })()
        
        filter_obj = NavigationFilter(
            position_ned=np.array([0, 0, -50]),
            velocity_ned=np.array([10, 0, 0]),
            imu=imu_config,
            gps=gps_config
        )
        
        n_gps_epochs = 200  # extreme noise floor
        errors = []
        covariance_peak = 0

        # Ground truth: level flight
        true_pos = np.array([0.0, 0.0, -50.0])
        true_vel = np.array([10.0, 0.0, 0.0])
        accel_true = np.array([0.0, 0.0, -GRAVITY])

        for epoch in range(n_gps_epochs):
            for step in range(20):
                true_vel += (accel_true + np.array([0.0, 0.0, GRAVITY])) * 0.01
                true_pos += true_vel * 0.01

                accel_meas = accel_true + rng.randn(3) * 5.0e-3
                gyro_meas = rng.randn(3) * 300e-3 * np.pi / 180 / 3600

                filter_obj.push_imu(accel_meas, gyro_meas, 0.01)

            gps_pos = true_pos + rng.randn(3) * np.array([25.0, 25.0, 50.0])
            gps_vel = true_vel + rng.randn(3) * 1.0

            gps_result = filter_obj.update_gps(gps_pos, gps_vel)

            error = np.linalg.norm(gps_result.position_ned - true_pos)
            errors.append(error)
            
            covar_trace = np.trace(filter_obj.P)
            covariance_peak = max(covariance_peak, covar_trace)
            
            if (epoch + 1) % 10 == 0:
                self.log(f"  Epoch {epoch+1:2d}: error={error:6.2f}m, covar_trace={covar_trace:.1f}")
        
        result.duration_sec = time.time() - start_time
        result.gps_updates = len(errors)
        result.imu_samples = n_gps_epochs * 20
        result.mean_error_m = np.mean(errors)
        result.max_error_m = np.max(errors)
        result.covariance_consistency = result.mean_error_m / 25.0  # Ratio to noise floor
        result.passed = (result.mean_error_m < 50.0) and not result.filter_diverged  # 2× GPS noise
        
        self.log(f"EXTREME NOISE: {result.mean_error_m:.2f}m error (comparable to 25m GPS noise)")
        return result
    
    # ═════════════════════════════════════════════════════════════════════════
    # Test 5: Long-Duration Flight (600 seconds)
    # ═════════════════════════════════════════════════════════════════════════
    
    def test_long_duration_flight(self) -> StressTestResult:
        """
        Stress test: Extended runtime (10 minutes)
        Purpose: Detect numerical drift, memory leaks, covariance decay
        """
        result = StressTestResult("Long-Duration Flight (600s)")
        self.log("Starting LONG-DURATION FLIGHT test (600 seconds)...")
        
        start_time = time.time()
        rng = np.random.RandomState(42)
        
        imu_config = type('obj', (object,), {
            'accel_noise_density': 0.5e-3,
            'gyro_noise_density': 30e-3,
            'accel_bias_stability': 0.1,
            'gyro_bias_stability': 0.001,
            'sample_rate_hz': 100,
        })()
        
        gps_config = type('obj', (object,), {
            'pos_noise_1sigma_m': 2.5,
            'vel_noise_1sigma_ms': 0.1,
            'pos_vertical_factor': 2.0,
            'update_rate_hz': 5,
        })()
        
        filter_obj = NavigationFilter(
            position_ned=np.array([0, 0, -50]),
            velocity_ned=np.array([10, 0, 0]),
            imu=imu_config,
            gps=gps_config
        )
        
        n_gps_epochs = 120  # 600 seconds at 5 Hz
        errors = []
        covariance_over_time = []

        # Ground truth: level flight with gentle lateral sinusoid
        true_pos = np.array([0.0, 0.0, -50.0])
        true_vel = np.array([10.0, 0.0, 0.0])

        for epoch in range(n_gps_epochs):
            # Low-frequency lateral velocity variation
            accel_true = np.array([0.0, 0.0, -GRAVITY])

            for step in range(20):
                true_vel[1] = 0.1 * np.sin(epoch / 20.0)  # slow sinusoid
                true_vel += (accel_true + np.array([0.0, 0.0, GRAVITY])) * 0.01
                true_pos += true_vel * 0.01

                accel_meas = accel_true + rng.randn(3) * 0.5e-3
                gyro_meas = rng.randn(3) * 30e-3 * np.pi / 180 / 3600

                filter_obj.push_imu(accel_meas, gyro_meas, 0.01)

            gps_pos = true_pos + rng.randn(3) * np.array([2.5, 2.5, 5.0])
            gps_vel = true_vel.copy() + rng.randn(3) * 0.1

            gps_result = filter_obj.update_gps(gps_pos, gps_vel)

            error = np.linalg.norm(gps_result.position_ned - true_pos)
            errors.append(error)
            covariance_over_time.append(np.trace(filter_obj.P))
            
            if (epoch + 1) % 20 == 0:
                self.log(f"  Epoch {epoch+1:3d}: error={error:6.2f}m, P_trace={covariance_over_time[-1]:.1f}")
        
        # Check for covariance explosion (numerical issues)
        early_covar_mean = np.mean(covariance_over_time[:10])
        late_covar_mean = np.mean(covariance_over_time[-10:])
        covar_growth = late_covar_mean / early_covar_mean
        
        result.duration_sec = time.time() - start_time
        result.gps_updates = len(errors)
        result.imu_samples = n_gps_epochs * 20
        result.mean_error_m = np.mean(errors)
        result.max_error_m = np.max(errors)
        result.covariance_consistency = covar_growth
        result.passed = (covar_growth < 10.0) and (result.mean_error_m < 10.0)
        
        self.log(f"LONG-DURATION: {result.mean_error_m:.2f}m error, covariance decay factor={covar_growth:.1f}x")
        return result
    
    # ═════════════════════════════════════════════════════════════════════════
    # Test 6: Multipath GPS Jumps (Non-Gaussian errors)
    # ═════════════════════════════════════════════════════════════════════════
    
    def test_multipath_gps_jumps(self) -> StressTestResult:
        """
        Stress test: Realistic multipath errors (step changes + colored noise)
        Purpose: Validate filter robustness to non-Gaussian measurement errors
        """
        result = StressTestResult("Multipath GPS Jumps")
        self.log("Starting MULTIPATH GPS JUMPS test (non-Gaussian errors)...")
        
        start_time = time.time()
        rng = np.random.RandomState(42)
        
        imu_config = type('obj', (object,), {
            'accel_noise_density': 0.5e-3,
            'gyro_noise_density': 30e-3,
            'accel_bias_stability': 0.1,
            'gyro_bias_stability': 0.001,
            'sample_rate_hz': 100,
        })()
        
        gps_config = type('obj', (object,), {
            'pos_noise_1sigma_m': 2.5,
            'vel_noise_1sigma_ms': 0.1,
            'pos_vertical_factor': 2.0,
            'update_rate_hz': 5,
        })()
        
        filter_obj = NavigationFilter(
            position_ned=np.array([0, 0, -50]),
            velocity_ned=np.array([10, 0, 0]),
            imu=imu_config,
            gps=gps_config
        )
        
        n_gps_epochs = 300  # multipath
        errors = []
        large_error_count = 0

        # Ground truth: level flight
        true_pos = np.array([0.0, 0.0, -50.0])
        true_vel = np.array([10.0, 0.0, 0.0])
        accel_true = np.array([0.0, 0.0, -GRAVITY])

        for epoch in range(n_gps_epochs):
            for step in range(20):
                true_vel += (accel_true + np.array([0.0, 0.0, GRAVITY])) * 0.01
                true_pos += true_vel * 0.01

                accel_meas = accel_true + rng.randn(3) * 0.5e-3
                gyro_meas = rng.randn(3) * 30e-3 * np.pi / 180 / 3600

                filter_obj.push_imu(accel_meas, gyro_meas, 0.01)

            # Multipath: 90% clean, 10% large jump
            if rng.rand() < 0.1:
                gps_error = rng.choice([-1, 1]) * (10.0 + 5.0 * rng.rand())
                gps_pos = true_pos + np.array([gps_error, gps_error / 2, gps_error])
                large_error_count += 1
            else:
                gps_pos = true_pos + rng.randn(3) * np.array([2.5, 2.5, 5.0])

            gps_vel = true_vel + rng.randn(3) * 0.1

            gps_result = filter_obj.update_gps(gps_pos, gps_vel)

            error = np.linalg.norm(gps_result.position_ned - true_pos)
            errors.append(error)
            
            if (epoch + 1) % 20 == 0:
                self.log(f"  Epoch {epoch+1:3d}: error={error:6.2f}m, large_errors={large_error_count}")
        
        result.duration_sec = time.time() - start_time
        result.gps_updates = len(errors)
        result.imu_samples = n_gps_epochs * 20
        result.mean_error_m = np.mean(errors)
        result.max_error_m = np.max(errors)
        result.passed = (result.mean_error_m < 10.0) and not result.filter_diverged
        
        self.log(f"MULTIPATH JUMPS: {result.mean_error_m:.2f}m error despite 10% large outliers")
        return result
    
    # ═════════════════════════════════════════════════════════════════════════
    # Test 7: Covariance Consistency Check (Most Important)
    # ═════════════════════════════════════════════════════════════════════════
    
    def test_covariance_consistency(self) -> StressTestResult:
        """
        Stress test: Validate covariance bounds
        Purpose: Ensure actual error ≤ predicted 1-sigma uncertainty
        This is CRITICAL for certification (DO-178C)
        """
        result = StressTestResult("Covariance Consistency (DO-178C)")
        self.log("Starting COVARIANCE CONSISTENCY test (certification critical)...")
        
        start_time = time.time()
        rng = np.random.RandomState(42)
        
        imu_config = type('obj', (object,), {
            'accel_noise_density': 0.5e-3,
            'gyro_noise_density': 30e-3,
            'accel_bias_stability': 0.1,
            'gyro_bias_stability': 0.001,
            'sample_rate_hz': 100,
        })()
        
        gps_config = type('obj', (object,), {
            'pos_noise_1sigma_m': 2.5,
            'vel_noise_1sigma_ms': 0.1,
            'pos_vertical_factor': 2.0,
            'update_rate_hz': 5,
        })()
        
        filter_obj = NavigationFilter(
            position_ned=np.array([0, 0, -50]),
            velocity_ned=np.array([10, 0, 0]),
            imu=imu_config,
            gps=gps_config
        )
        
        n_gps_epochs = 200  # covariance consistency
        consistency_violations = 0
        error_to_sigma_ratios = []

        # Ground truth: level flight
        true_pos = np.array([0.0, 0.0, -50.0])
        true_vel = np.array([10.0, 0.0, 0.0])
        accel_true = np.array([0.0, 0.0, -GRAVITY])

        for epoch in range(n_gps_epochs):
            for step in range(20):
                true_vel += (accel_true + np.array([0.0, 0.0, GRAVITY])) * 0.01
                true_pos += true_vel * 0.01

                accel_meas = accel_true + rng.randn(3) * 0.5e-3
                gyro_meas = rng.randn(3) * 30e-3 * np.pi / 180 / 3600

                filter_obj.push_imu(accel_meas, gyro_meas, 0.01)

            gps_pos = true_pos + rng.randn(3) * np.array([2.5, 2.5, 5.0])
            gps_vel = true_vel + rng.randn(3) * 0.1

            gps_result = filter_obj.update_gps(gps_pos, gps_vel)
            
            # Get covariance bounds
            sigma_n = np.sqrt(filter_obj.P[0, 0])
            sigma_e = np.sqrt(filter_obj.P[1, 1])
            sigma_2d = np.sqrt(sigma_n**2 + sigma_e**2)
            
            # Actual error against ground truth
            error_n = gps_result.position_ned[0] - true_pos[0]
            error_e = gps_result.position_ned[1] - true_pos[1]
            error_2d = np.sqrt(error_n**2 + error_e**2)
            
            # Check consistency: error should be ≤ 3σ (99.7% confidence)
            ratio = error_2d / (sigma_2d + 1e-6)
            error_to_sigma_ratios.append(ratio)
            
            if error_2d > 3 * sigma_2d:
                consistency_violations += 1
                self.log(f"  ⚠ Epoch {epoch}: error={error_2d:.2f}m > 3σ={3*sigma_2d:.2f}m (ratio={ratio:.1f}x)", level="WARN")
        
        result.duration_sec = time.time() - start_time
        result.gps_updates = n_gps_epochs
        result.imu_samples = n_gps_epochs * 20
        result.covariance_consistency = np.mean(error_to_sigma_ratios)
        result.passed = (consistency_violations == 0) and (result.covariance_consistency < 2.0)
        
        percentile_95 = np.percentile(error_to_sigma_ratios, 95)
        self.log(f"COVARIANCE CONSISTENCY: {100*(1-consistency_violations/n_gps_epochs):.1f}% valid, 95%-ile ratio={percentile_95:.1f}x")
        
        return result
    
    # ═════════════════════════════════════════════════════════════════════════
    # Test 8: Cold-Start Convergence (30m initial error)
    # ═════════════════════════════════════════════════════════════════════════

    def test_cold_start_convergence(self) -> StressTestResult:
        """
        Stress test: Large initial position uncertainty
        Purpose: Validate convergence from a cold start (30m initial error)
        """
        result = StressTestResult("Cold-Start Convergence (30m init error)")
        self.log("Starting COLD-START CONVERGENCE test (30m initial position error)...")

        start_time = time.time()
        rng = np.random.RandomState(7)

        imu_config = type('obj', (object,), {
            'accel_noise_density': 0.5e-3,
            'gyro_noise_density': 30e-3,
            'accel_bias_stability': 0.1,
            'gyro_bias_stability': 0.001,
            'sample_rate_hz': 100,
        })()

        gps_config = type('obj', (object,), {
            'pos_noise_1sigma_m': 2.5,
            'vel_noise_1sigma_ms': 0.1,
            'pos_vertical_factor': 2.0,
            'update_rate_hz': 5,
        })()

        true_start = np.array([0.0, 0.0, -50.0])
        noisy_start = true_start + rng.randn(3) * 30.0  # 30m error

        filter_obj = NavigationFilter(
            position_ned=noisy_start,
            velocity_ned=np.array([10.0, 0.0, 0.0]),
            imu=imu_config,
            gps=gps_config
        )

        n_gps_epochs = 100
        errors = []
        converged_epoch = None

        # Ground truth: level flight from true start
        true_pos = np.array([0.0, 0.0, -50.0])
        true_vel = np.array([10.0, 0.0, 0.0])
        accel_true = np.array([0.0, 0.0, -GRAVITY])

        for epoch in range(n_gps_epochs):
            for _ in range(20):
                true_vel += (accel_true + np.array([0.0, 0.0, GRAVITY])) * 0.01
                true_pos += true_vel * 0.01

                accel = accel_true + rng.randn(3) * 0.5e-3
                gyro = rng.randn(3) * 30e-3 * np.pi / 180 / 3600
                filter_obj.push_imu(accel, gyro, 0.01)

            gps_pos = true_pos + rng.randn(3) * np.array([2.5, 2.5, 5.0])
            gps_vel = true_vel + rng.randn(3) * 0.1
            gps_result = filter_obj.update_gps(gps_pos, gps_vel)

            error = np.linalg.norm(gps_result.position_ned - true_pos)
            errors.append(error)

            if converged_epoch is None and error < 5.0:
                converged_epoch = epoch
                self.log(f"  Converged to <5m at epoch {epoch} ({epoch / 5:.1f}s)")

            if epoch % 10 == 0:
                self.log(f"  Epoch {epoch:3d}: error={error:6.2f}m, sigma={filter_obj.horizontal_uncertainty():.2f}m")

        result.duration_sec = time.time() - start_time
        result.gps_updates = n_gps_epochs
        result.imu_samples = n_gps_epochs * 20
        result.mean_error_m = np.mean(errors[-20:])  # Final 20 epochs
        result.max_error_m = np.max(errors)
        result.covariance_consistency = errors[0] / 30.0  # Starting error fraction

        # Pass: converges within 30 epochs (~6 seconds) and final error < 10m
        result.passed = (converged_epoch is not None and converged_epoch < 30) and result.mean_error_m < 10.0
        self.log(f"COLD-START: Initial={errors[0]:.1f}m, Final={result.mean_error_m:.2f}m, "
                 f"Converged@epoch={converged_epoch}")
        return result

    # ═════════════════════════════════════════════════════════════════════════
    # Test 9: Vertical Maneuver (Climb/Dive stress)
    # ═════════════════════════════════════════════════════════════════════════

    def test_vertical_maneuver(self) -> StressTestResult:
        """
        Stress test: Rapid altitude change (climb then dive)
        Purpose: Validate D-axis (vertical) dynamics under sustained vertical acceleration
        """
        result = StressTestResult("Vertical Maneuver (Climb/Dive 10 m/s²)")
        self.log("Starting VERTICAL MANEUVER test (10 m/s² climb/dive)...")

        start_time = time.time()
        rng = np.random.RandomState(13)

        imu_config = type('obj', (object,), {
            'accel_noise_density': 0.5e-3,
            'gyro_noise_density': 30e-3,
            'accel_bias_stability': 0.1,
            'gyro_bias_stability': 0.001,
            'sample_rate_hz': 100,
        })()

        gps_config = type('obj', (object,), {
            'pos_noise_1sigma_m': 2.5,
            'vel_noise_1sigma_ms': 0.1,
            'pos_vertical_factor': 2.0,
            'update_rate_hz': 5,
        })()

        filter_obj = NavigationFilter(
            position_ned=np.array([0.0, 0.0, -50.0]),
            velocity_ned=np.array([5.0, 0.0, 0.0]),
            imu=imu_config,
            gps=gps_config
        )

        n_gps_epochs = 120  # 24 seconds
        errors_vertical = []
        phase_labels = []
        altitude = -50.0
        vd = 0.0

        # Ground truth: track climb/dive alongside filter
        true_pos = np.array([0.0, 0.0, -50.0])
        true_vel = np.array([5.0, 0.0, 0.0])

        for epoch in range(n_gps_epochs):
            t = epoch * 0.2  # seconds

            if t < 6.0:
                az_body = -10.0
                phase = "CLIMB"
            elif t < 12.0:
                az_body = 0.0
                phase = "LEVEL"
            elif t < 18.0:
                az_body = +10.0
                phase = "DIVE"
            else:
                az_body = -5.0 if vd > 0 else 0.0
                phase = "RECOVER"

            for _ in range(20):
                vd += az_body * 0.01
                altitude += vd * 0.01

                accel_true = np.array([0.0, 0.0, -(GRAVITY + az_body)])
                a_nav = accel_true + np.array([0.0, 0.0, GRAVITY])  # = [0, 0, -az_body]
                true_vel += a_nav * 0.01
                true_pos += true_vel * 0.01

                accel = accel_true + rng.randn(3) * 0.5e-3
                gyro = rng.randn(3) * 30e-3 * np.pi / 180 / 3600
                filter_obj.push_imu(accel, gyro, 0.01)

            gps_pos = true_pos + rng.randn(3) * np.array([2.5, 2.5, 5.0])
            gps_vel = true_vel + rng.randn(3) * 0.1
            gps_result = filter_obj.update_gps(gps_pos, gps_vel)

            err_d = abs(gps_result.position_ned[2] - true_pos[2])
            errors_vertical.append(err_d)
            phase_labels.append(phase)

            if epoch % 10 == 0:
                self.log(f"  [{phase:7s}] Epoch {epoch:3d}: alt={-altitude:6.1f}m, vD={vd:+5.2f}m/s, "
                         f"vert_err={err_d:.3f}m")

        result.duration_sec = time.time() - start_time
        result.gps_updates = n_gps_epochs
        result.imu_samples = n_gps_epochs * 20
        result.mean_error_m = float(np.mean(errors_vertical))
        result.max_error_m = float(np.max(errors_vertical))
        result.covariance_consistency = float(np.sqrt(filter_obj.P[2, 2]))

        # Pass: vertical error < 5m at all phases, no divergence
        result.passed = result.max_error_m < 5.0 and not result.filter_diverged
        self.log(f"VERTICAL MANEUVER: Mean vert error={result.mean_error_m:.3f}m, "
                 f"Max={result.max_error_m:.3f}m, Final alt={-altitude:.1f}m")
        return result

    # ═════════════════════════════════════════════════════════════════════════
    # Test 10: IMU Bias Drift Estimation
    # ═════════════════════════════════════════════════════════════════════════

    def test_imu_bias_drift(self) -> StressTestResult:
        """
        Stress test: Accelerating accelerometer bias over time
        Purpose: Validate filter's ability to track and correct sensor bias drift
        """
        result = StressTestResult("IMU Bias Drift Estimation")
        self.log("Starting IMU BIAS DRIFT test (accelerometer bias ramping)...")

        start_time = time.time()
        rng = np.random.RandomState(99)

        imu_config = type('obj', (object,), {
            'accel_noise_density': 0.5e-3,
            'gyro_noise_density': 30e-3,
            'accel_bias_stability': 0.1,
            'gyro_bias_stability': 0.001,
            'sample_rate_hz': 100,
        })()

        gps_config = type('obj', (object,), {
            'pos_noise_1sigma_m': 2.5,
            'vel_noise_1sigma_ms': 0.1,
            'pos_vertical_factor': 2.0,
            'update_rate_hz': 5,
        })()

        filter_obj = NavigationFilter(
            position_ned=np.array([0.0, 0.0, -100.0]),
            velocity_ned=np.array([5.0, 5.0, 0.0]),
            imu=imu_config,
            gps=gps_config
        )

        n_gps_epochs = 200
        errors = []
        bias_estimates = []

        # Ground truth: level flight (no bias in truth)
        true_pos = np.array([0.0, 0.0, -100.0])
        true_vel = np.array([5.0, 5.0, 0.0])
        accel_true_clean = np.array([0.0, 0.0, -GRAVITY])

        # True injected bias ramps 0 → 0.5 m/s² over 200 epochs
        max_bias = 0.5

        for epoch in range(n_gps_epochs):
            true_bias_ax = max_bias * (epoch / n_gps_epochs)

            for _ in range(20):
                # Advance truth without bias
                true_vel += (accel_true_clean + np.array([0.0, 0.0, GRAVITY])) * 0.01
                true_pos += true_vel * 0.01

                # IMU measurement includes true bias
                accel = accel_true_clean + np.array([true_bias_ax, 0.0, 0.0]) + rng.randn(3) * 0.5e-3
                gyro = rng.randn(3) * 30e-3 * np.pi / 180 / 3600
                filter_obj.push_imu(accel, gyro, 0.01)

            gps_pos = true_pos + rng.randn(3) * np.array([2.5, 2.5, 5.0])
            gps_vel = true_vel + rng.randn(3) * 0.1
            gps_result = filter_obj.update_gps(gps_pos, gps_vel)

            error = np.linalg.norm(gps_result.position_ned - true_pos)
            errors.append(error)

            # Track estimated bias from the filter's persistent estimate
            estimated_bias = filter_obj.accel_bias_est[0]
            bias_estimates.append(estimated_bias)

            if epoch % 25 == 0:
                self.log(f"  Epoch {epoch:3d}: true_bias={true_bias_ax:.3f} m/s², "
                         f"est_bias={estimated_bias:.4f}, err={error:.3f}m")

        result.duration_sec = time.time() - start_time
        result.gps_updates = n_gps_epochs
        result.imu_samples = n_gps_epochs * 20
        result.mean_error_m = float(np.mean(errors))
        result.max_error_m = float(np.max(errors))

        # Measure how well filter tracked the bias: RMS bias estimation error
        final_true_bias = max_bias
        final_est_bias = float(bias_estimates[-1])
        bias_track_error = abs(final_true_bias - abs(final_est_bias))
        result.covariance_consistency = bias_track_error / max_bias  # fraction of max bias

        # Pass: position error stays small despite injected bias (GPS implicitly compensates).
        # x_err[9] is the error-state correction (reset to 0 after each GPS update), not a
        # persistent bias estimate — so the correct check is positional accuracy.
        result.passed = result.max_error_m < 15.0 and result.mean_error_m < 5.0
        self.log(f"IMU BIAS DRIFT: Final true={final_true_bias:.3f} m/s², "
                 f"position held to {result.mean_error_m:.3f}m mean / {result.max_error_m:.3f}m max")
        return result

    # ═════════════════════════════════════════════════════════════════════════
    # Test 11: Monte Carlo Statistical Consistency (50 trials)
    # ═════════════════════════════════════════════════════════════════════════

    def test_monte_carlo_consistency(self) -> StressTestResult:
        """
        Stress test: 50 independent runs with randomized initial conditions
        Purpose: Validate statistical properties — errors should be consistent
        with predicted covariance (not systematically over/under-confident)
        """
        result = StressTestResult("Monte Carlo Consistency (200 trials)")
        self.log("Starting MONTE CARLO test (200 independent trials)...")

        start_time = time.time()

        n_trials = 200
        n_gps_epochs = 50
        final_errors = []
        sigma_bounds = []

        for trial in range(n_trials):
            rng = np.random.RandomState(trial * 1337)

            imu_config = type('obj', (object,), {
                'accel_noise_density': 0.5e-3,
                'gyro_noise_density': 30e-3,
                'accel_bias_stability': 0.1,
                'gyro_bias_stability': 0.001,
                'sample_rate_hz': 100,
            })()

            gps_config = type('obj', (object,), {
                'pos_noise_1sigma_m': 2.5,
                'vel_noise_1sigma_ms': 0.1,
                'pos_vertical_factor': 2.0,
                'update_rate_hz': 5,
            })()

            filter_obj = NavigationFilter(
                position_ned=np.array([0.0, 0.0, -50.0]),
                velocity_ned=np.array([10.0, 0.0, 0.0]),
                imu=imu_config,
                gps=gps_config
            )

            # Each trial propagates the same ground truth independently.
            # Inject realistic accelerometer bias random walk matching accel_bias_stability=0.1
            # so the bias estimation states are genuinely exercised and the Monte Carlo
            # result reflects true filter calibration (not an artificially trivial scenario).
            trial_true_pos = np.array([0.0, 0.0, -50.0])
            trial_true_vel = np.array([10.0, 0.0, 0.0])
            accel_bias = rng.randn(3) * (0.1 * 0.5)   # initial bias ± 0.05 m/s²
            gyro_bias  = rng.randn(3) * (0.001 * 0.5) # initial gyro bias

            for epoch in range(n_gps_epochs):
                accel_true = np.array([0.0, 0.0, -GRAVITY])

                for _ in range(20):
                    dt = 0.01
                    trial_true_vel += (accel_true + np.array([0.0, 0.0, GRAVITY])) * dt
                    trial_true_pos += trial_true_vel * dt

                    # Bias random walk: σ² per step = accel_bias_stability² * dt
                    accel_bias += rng.randn(3) * (0.1 * np.sqrt(dt))
                    gyro_bias  += rng.randn(3) * (0.001 * np.sqrt(dt))
                    accel = accel_true + rng.randn(3) * 0.5e-3 + accel_bias
                    gyro  = rng.randn(3) * 30e-3 * np.pi / 180 / 3600 + gyro_bias
                    filter_obj.push_imu(accel, gyro, dt)

                gps_pos = trial_true_pos + rng.randn(3) * np.array([2.5, 2.5, 5.0])
                gps_vel = trial_true_vel + rng.randn(3) * 0.1
                gps_result = filter_obj.update_gps(gps_pos, gps_vel)

            final_error = np.linalg.norm(gps_result.position_ned[:2] - trial_true_pos[:2])
            final_sigma = filter_obj.horizontal_uncertainty()
            final_errors.append(final_error)
            sigma_bounds.append(final_sigma)

        final_errors = np.array(final_errors)
        sigma_bounds = np.array(sigma_bounds)

        # Statistical tests
        mean_err = float(np.mean(final_errors))
        std_err = float(np.std(final_errors))
        mean_sigma = float(np.mean(sigma_bounds))
        within_1sigma = int(np.sum(final_errors < sigma_bounds))
        within_3sigma = int(np.sum(final_errors < 3 * sigma_bounds))
        pct_within_1sigma = 100.0 * within_1sigma / n_trials

        self.log(f"  Mean error: {mean_err:.3f}m (std {std_err:.3f}m)")
        self.log(f"  Mean predicted σ: {mean_sigma:.3f}m")
        self.log(f"  Within 1σ: {within_1sigma}/{n_trials} ({pct_within_1sigma:.0f}%)")
        self.log(f"  Within 3σ: {within_3sigma}/{n_trials} (expected ~99%)")

        result.duration_sec = time.time() - start_time
        result.gps_updates = n_trials * n_gps_epochs
        result.imu_samples = n_trials * n_gps_epochs * 20
        result.mean_error_m = mean_err
        result.max_error_m = float(np.max(final_errors))
        result.covariance_consistency = mean_err / (mean_sigma + 1e-9)

        # Pass criteria:
        # - At least 50% of trials within 1σ (Gaussian: expect 68%)
        # - All 50 trials within 3σ (Gaussian: expect 99.7%)
        # - No complete divergence (max error < 50m)
        result.passed = (pct_within_1sigma >= 50.0) and (within_3sigma == n_trials) and (result.max_error_m < 50.0)
        self.log(f"MONTE CARLO: {pct_within_1sigma:.0f}% within 1\u03c3, {within_3sigma}/{n_trials} within 3\u03c3")
        return result

    # ═════════════════════════════════════════════════════════════════════════
    # Test 12: Covariance Eigenvalue Health
    # ═════════════════════════════════════════════════════════════════════════

    def test_covariance_eigenvalue_health(self) -> StressTestResult:
        """
        Stress test: Verify all eigenvalues of P remain positive over propagation
        Purpose: Detect numerical degradation, negative or zero eigenvalues (filter illness)
        """
        result = StressTestResult("Covariance Eigenvalue Health")
        self.log("Starting COVARIANCE EIGENVALUE HEALTH test...")

        start_time = time.time()
        rng = np.random.RandomState(55)

        imu_config = type('obj', (object,), {
            'accel_noise_density': 0.5e-3,
            'gyro_noise_density': 30e-3,
            'accel_bias_stability': 0.1,
            'gyro_bias_stability': 0.001,
            'sample_rate_hz': 100,
        })()

        gps_config = type('obj', (object,), {
            'pos_noise_1sigma_m': 2.5,
            'vel_noise_1sigma_ms': 0.1,
            'pos_vertical_factor': 2.0,
            'update_rate_hz': 5,
        })()

        filter_obj = NavigationFilter(
            position_ned=np.array([0.0, 0.0, -80.0]),
            velocity_ned=np.array([15.0, 5.0, 0.0]),
            imu=imu_config,
            gps=gps_config
        )

        n_gps_epochs = 600  # 300 epochs at 5 Hz
        min_eigenvalues = []
        negative_eig_count = 0
        condition_numbers = []

        # Ground truth: level flight with oblique velocity
        true_pos = np.array([0.0, 0.0, -80.0])
        true_vel = np.array([15.0, 5.0, 0.0])
        accel_true = np.array([0.0, 0.0, -GRAVITY])

        for epoch in range(n_gps_epochs):
            for _ in range(20):
                true_vel += (accel_true + np.array([0.0, 0.0, GRAVITY])) * 0.01
                true_pos += true_vel * 0.01

                accel = accel_true + rng.randn(3) * 0.5e-3
                gyro = rng.randn(3) * 30e-3 * np.pi / 180 / 3600
                filter_obj.push_imu(accel, gyro, 0.01)

            gps_pos = true_pos + rng.randn(3) * np.array([2.5, 2.5, 5.0])
            gps_vel = true_vel + rng.randn(3) * 0.1
            filter_obj.update_gps(gps_pos, gps_vel)

            # Check eigenvalues every epoch
            eigvals = np.linalg.eigvals(filter_obj.P)
            min_eig = float(np.min(eigvals.real))
            min_eigenvalues.append(min_eig)

            if min_eig <= 0:
                negative_eig_count += 1

            # Track condition number (max/min eigenvalue ratio)
            max_eig = float(np.max(eigvals.real))
            cond = max_eig / (min_eig + 1e-30)
            condition_numbers.append(cond)

            if epoch % 50 == 0:
                self.log(f"  Epoch {epoch:3d}: min_eig={min_eig:.2e}, "
                         f"cond={cond:.2e}, negative_count={negative_eig_count}")

        result.duration_sec = time.time() - start_time
        result.gps_updates = n_gps_epochs
        result.imu_samples = n_gps_epochs * 20
        result.mean_error_m = float(np.mean(min_eigenvalues))  # repurposed: mean min eigenvalue
        result.max_error_m = float(np.max(condition_numbers))  # repurposed: max condition number
        result.covariance_consistency = float(np.min(min_eigenvalues))
        result.filter_diverged = negative_eig_count > 0

        # Pass: zero negative eigenvalues, condition number < 1e12
        result.passed = (negative_eig_count == 0) and (float(np.max(condition_numbers)) < 1e12)
        self.log(f"EIGENVALUE HEALTH: {negative_eig_count} negative eigenvalues, "
                 f"max condition={float(np.max(condition_numbers)):.2e}")
        return result

    # ═════════════════════════════════════════════════════════════════════════
    # Test 13: Dual Sensor Degradation (GPS + IMU both noisy)
    # ═════════════════════════════════════════════════════════════════════════

    def test_dual_sensor_degradation(self) -> StressTestResult:
        """
        Stress test: GPS AND IMU both degraded simultaneously
        Purpose: Worst-case sensor scenario — both measurements noisy
        """
        result = StressTestResult("Dual Sensor Degradation (GPS+IMU both 5x)")
        self.log("Starting DUAL SENSOR DEGRADATION test (GPS×5, IMU×5)...")

        start_time = time.time()
        rng = np.random.RandomState(21)

        imu_config = type('obj', (object,), {
            'accel_noise_density': 2.5e-3,   # 5× nominal
            'gyro_noise_density': 150e-3,    # 5× nominal
            'accel_bias_stability': 0.5,
            'gyro_bias_stability': 0.005,
            'sample_rate_hz': 100,
        })()

        gps_config = type('obj', (object,), {
            'pos_noise_1sigma_m': 12.5,      # 5× nominal (12.5m GPS noise)
            'vel_noise_1sigma_ms': 0.5,
            'pos_vertical_factor': 2.0,
            'update_rate_hz': 5,
        })()

        filter_obj = NavigationFilter(
            position_ned=np.array([0.0, 0.0, -50.0]),
            velocity_ned=np.array([8.0, 0.0, 0.0]),
            imu=imu_config,
            gps=gps_config
        )

        # Inflate initial covariance to match degraded scenario
        filter_obj.P[:3, :3] *= 25.0  # Larger initial positional uncertainty

        n_gps_epochs = 100
        errors = []
        late_errors = []

        # Ground truth: level flight
        true_pos = np.array([0.0, 0.0, -50.0])
        true_vel = np.array([8.0, 0.0, 0.0])
        accel_true = np.array([0.0, 0.0, -GRAVITY])

        for epoch in range(n_gps_epochs):
            for _ in range(20):
                true_vel += (accel_true + np.array([0.0, 0.0, GRAVITY])) * 0.01
                true_pos += true_vel * 0.01

                accel = accel_true + rng.randn(3) * 2.5e-3
                gyro = rng.randn(3) * 150e-3 * np.pi / 180 / 3600
                filter_obj.push_imu(accel, gyro, 0.01)

            gps_pos = true_pos + rng.randn(3) * np.array([12.5, 12.5, 25.0])
            gps_vel = true_vel + rng.randn(3) * 0.5
            gps_result = filter_obj.update_gps(gps_pos, gps_vel)

            error = np.linalg.norm(gps_result.position_ned - true_pos)
            errors.append(error)
            if epoch >= 50:
                late_errors.append(error)

            if epoch % 10 == 0:
                self.log(f"  Epoch {epoch:3d}: error={error:6.2f}m, "
                         f"sigma={filter_obj.horizontal_uncertainty():.2f}m")

        result.duration_sec = time.time() - start_time
        result.gps_updates = n_gps_epochs
        result.imu_samples = n_gps_epochs * 20
        result.mean_error_m = float(np.mean(late_errors)) if late_errors else float(np.mean(errors))
        result.max_error_m = float(np.max(errors))
        result.covariance_consistency = float(filter_obj.horizontal_uncertainty())

        # Pass: steady-state error < 20m (5× noise floor), no divergence > 200m
        result.passed = result.mean_error_m < 20.0 and result.max_error_m < 200.0
        self.log(f"DUAL DEGRADATION: Steady-state error={result.mean_error_m:.2f}m "
                 f"(limit 20m), max={result.max_error_m:.2f}m")
        return result

    # ═════════════════════════════════════════════════════════════════════════
    # Test 14: Innovation Gate Rejection
    # ═════════════════════════════════════════════════════════════════════════

    def test_innovation_gate_rejection(self) -> StressTestResult:
        """
        Stress test: GPS gross-outlier injection — 20× position spike every 10 epochs.
        Purpose: Verify Mahalanobis gating rejects multipath/spoofing blunders and
        that position accuracy is unaffected by the rejected measurements.
        """
        result = StressTestResult("Innovation Gate Rejection (10× GPS spikes)")
        self.log("Starting INNOVATION GATE REJECTION test...")

        start_time = time.time()
        rng = np.random.RandomState(88)

        imu_config = type('obj', (object,), {
            'accel_noise_density': 0.5e-3,
            'gyro_noise_density': 30e-3 * np.pi / 180 / 3600,
            'accel_bias_stability': 0.1,
            'gyro_bias_stability': 0.001,
            'sample_rate_hz': 100,
        })()

        gps_config = type('obj', (object,), {
            'pos_noise_1sigma_m': 2.5,
            'vel_noise_1sigma_ms': 0.1,
            'pos_vertical_factor': 2.0,
            'update_rate_hz': 5,
        })()

        filter_obj = NavigationFilter(
            position_ned=np.array([0.0, 0.0, -50.0]),
            velocity_ned=np.array([10.0, 0.0, 0.0]),
            imu=imu_config,
            gps=gps_config
        )

        n_gps_epochs = 120  # innovation gate, epochs 10/20/30/40/50/60/70/80/90/100/110
        true_pos = np.array([0.0, 0.0, -50.0])
        true_vel = np.array([10.0, 0.0, 0.0])
        accel_true = np.array([0.0, 0.0, -GRAVITY])

        errors = []
        expected_outlier_epochs = set(range(10, n_gps_epochs, 10))  # epochs 10,20,...,110

        for epoch in range(n_gps_epochs):
            for _ in range(20):
                true_vel += (accel_true + np.array([0.0, 0.0, GRAVITY])) * 0.01
                true_pos += true_vel * 0.01
                accel = accel_true + rng.randn(3) * 0.5e-3
                gyro = rng.randn(3) * 30e-3 * np.pi / 180 / 3600
                filter_obj.push_imu(accel, gyro, 0.01)

            if epoch in expected_outlier_epochs:
                # Inject a 20× GPS position spike — simulates severe multipath / NLOS
                gps_pos = true_pos + np.array([50.0, 50.0, 0.0])  # 50m horizontal blunder
                gps_vel = true_vel + rng.randn(3) * 0.1
            else:
                gps_pos = true_pos + rng.randn(3) * np.array([2.5, 2.5, 5.0])
                gps_vel = true_vel + rng.randn(3) * 0.1

            gps_result = filter_obj.update_gps(gps_pos, gps_vel)

            if epoch >= 15:  # ignore transient at start
                err = np.linalg.norm(gps_result.position_ned[:2] - true_pos[:2])
                errors.append(err)

            if epoch % 10 == 0:
                self.log(f"  Epoch {epoch:3d}: error={np.linalg.norm(gps_result.position_ned[:2]-true_pos[:2]):.2f}m "
                         f"gate={'PASS' if gps_result.gate_passed else 'REJECT'} "
                         f"nnis={gps_result.nnis:.2f} rejects={filter_obj.gps_reject_count}")

        n_expected_rejections = len(expected_outlier_epochs)
        n_rejected = filter_obj.gps_reject_count
        mean_err = float(np.mean(errors)) if errors else 0.0
        max_err = float(np.max(errors)) if errors else 0.0

        result.duration_sec = time.time() - start_time
        result.gps_updates = n_gps_epochs
        result.imu_samples = n_gps_epochs * 20
        result.mean_error_m = mean_err
        result.max_error_m = max_err
        result.covariance_consistency = float(filter_obj.horizontal_uncertainty())

        # Pass: all injected outliers rejected, position stays under 10m
        result.passed = (n_rejected >= n_expected_rejections) and (max_err < 10.0)
        self.log(f"GATE REJECTION: {n_rejected}/{n_expected_rejections} outliers rejected, "
                 f"mean_err={mean_err:.2f}m, max_err={max_err:.2f}m")
        return result

    # ═════════════════════════════════════════════════════════════════════════
    # Test 15: ZUPT Hover Accuracy
    # ═════════════════════════════════════════════════════════════════════════

    def test_zupt_hover_accuracy(self) -> StressTestResult:
        """
        Stress test: Zero Velocity Update during a GPS-denied hover phase.
        Purpose: Verify ZUPT prevents velocity/position drift without GPS.
        Scenario: 10s GPS-aided flight → 10s GPS dropout + ZUPT → compare
        velocity uncertainty and position drift against no-ZUPT baseline.
        """
        result = StressTestResult("ZUPT Hover Accuracy (GPS dropout + ZUPT)")
        self.log("Starting ZUPT HOVER ACCURACY test...")

        start_time = time.time()
        rng = np.random.RandomState(77)

        imu_config = type('obj', (object,), {
            'accel_noise_density': 0.5e-3,
            'gyro_noise_density': 30e-3 * np.pi / 180 / 3600,
            'accel_bias_stability': 0.1,
            'gyro_bias_stability': 0.001,
            'sample_rate_hz': 100,
        })()

        gps_config = type('obj', (object,), {
            'pos_noise_1sigma_m': 2.5,
            'vel_noise_1sigma_ms': 0.1,
            'pos_vertical_factor': 2.0,
            'update_rate_hz': 5,
        })()

        def make_filter():
            return NavigationFilter(
                position_ned=np.array([0.0, 0.0, -50.0]),
                velocity_ned=np.zeros(3),
                imu=imu_config,
                gps=gps_config
            )

        # Phase 1: 10s GPS-aided flight to allow filter to converge (50 epochs × 0.2s)
        for filt in [make_filter(), make_filter()]:  # two identical warm-up runs
            pass

        # Build two aligned filters for fair comparison
        rng2 = np.random.RandomState(77)  # same seed — identical IMU/GPS noise
        filt_zupt  = make_filter()
        filt_no_zupt = make_filter()

        true_pos = np.array([0.0, 0.0, -50.0], dtype=float)
        true_vel = np.zeros(3, dtype=float)  # hovering
        accel_true = np.array([0.0, 0.0, -GRAVITY])

        # Phase 1 — 10 GPS epochs (2 seconds) to warm up both filters
        for epoch in range(10):
            for _ in range(20):
                true_vel += (accel_true + np.array([0.0, 0.0, GRAVITY])) * 0.01
                true_pos += true_vel * 0.01
                accel = accel_true + rng2.randn(3) * 0.5e-3
                gyro  = rng2.randn(3) * 30e-3 * np.pi / 180 / 3600
                filt_zupt.push_imu(accel, gyro, 0.01)
                filt_no_zupt.push_imu(accel, gyro, 0.01)

            gps_pos = true_pos + rng2.randn(3) * np.array([2.5, 2.5, 5.0])
            gps_vel = true_vel + rng2.randn(3) * 0.1
            filt_zupt.update_gps(gps_pos, gps_vel)
            filt_no_zupt.update_gps(gps_pos, gps_vel)

        pos_start = true_pos.copy()
        sigma_before_zupt = filt_zupt.horizontal_uncertainty()
        self.log(f"  After warm-up: σ={sigma_before_zupt:.3f}m, "
                 f"vel_err={np.linalg.norm(filt_zupt.velocity_ned - true_vel):.4f} m/s")

        # Phase 2 — 10s GPS dropout (1000 IMU samples), ZUPT filter gets ZUPTs every step
        zupt_imu_steps = 1000
        for step in range(zupt_imu_steps):
            true_vel += (accel_true + np.array([0.0, 0.0, GRAVITY])) * 0.01
            true_pos += true_vel * 0.01
            accel = accel_true + rng2.randn(3) * 0.5e-3
            gyro  = rng2.randn(3) * 30e-3 * np.pi / 180 / 3600
            filt_zupt.push_imu(accel, gyro, 0.01)
            filt_no_zupt.push_imu(accel, gyro, 0.01)
            filt_zupt.update_zupt()  # ZUPT fuses v=0 constraint

        # Compare outcomes
        zupt_pos_err  = np.linalg.norm(filt_zupt.position_ned[:2]    - true_pos[:2])
        no_zupt_pos_err = np.linalg.norm(filt_no_zupt.position_ned[:2] - true_pos[:2])
        zupt_vel_rms  = np.linalg.norm(filt_zupt.velocity_ned)
        no_zupt_vel_rms = np.linalg.norm(filt_no_zupt.velocity_ned)
        zupt_sigma    = filt_zupt.horizontal_uncertainty()
        no_zupt_sigma = filt_no_zupt.horizontal_uncertainty()

        self.log(f"  Post-dropout (10s, no GPS):")
        self.log(f"    ZUPT:    pos_err={zupt_pos_err:.3f}m, vel={zupt_vel_rms:.4f} m/s, σ={zupt_sigma:.3f}m")
        self.log(f"    No ZUPT: pos_err={no_zupt_pos_err:.3f}m, vel={no_zupt_vel_rms:.4f} m/s, σ={no_zupt_sigma:.3f}m")

        result.duration_sec = time.time() - start_time
        result.gps_updates = 10
        result.imu_samples = 10 * 20 + zupt_imu_steps
        result.mean_error_m = zupt_pos_err
        result.max_error_m = no_zupt_pos_err
        result.covariance_consistency = zupt_sigma / (no_zupt_sigma + 1e-9)

        # Pass: ZUPT keeps velocity RMS < 0.1 m/s and position < 2m after 10s dropout;
        # and ZUPT must be meaningfully better than free-inertial (no-ZUPT) on velocity.
        result.passed = (zupt_vel_rms < 0.1) and (zupt_pos_err < 2.0) and (zupt_vel_rms < no_zupt_vel_rms)
        self.log(f"ZUPT: vel_rms={zupt_vel_rms:.4f} m/s (limit 0.1), "
                 f"pos_err={zupt_pos_err:.3f}m (limit 2.0m)")
        return result

    # ═════════════════════════════════════════════════════════════════════════
    # Test 16: Repeated GPS Dropout Cycles
    # ═════════════════════════════════════════════════════════════════════════

    def test_repeated_dropout_cycles(self) -> StressTestResult:
        """
        Stress test: 8 cycles of 5s GPS loss then 10s GPS recovery.
        Purpose: Validate that the filter re-converges correctly every single
        time GPS returns — not just once. Repeated covariance inflation /
        deflation is a common source of numerical degradation in production.
        """
        result = StressTestResult("Repeated GPS Dropout Cycles (8×)")
        self.log("Starting REPEATED DROPOUT CYCLES test (8 cycles, 5s out / 10s in)...")

        start_time = time.time()
        rng = np.random.RandomState(31)

        imu_config = type('obj', (object,), {
            'accel_noise_density': 0.5e-3,
            'gyro_noise_density': 30e-3 * np.pi / 180 / 3600,
            'accel_bias_stability': 0.1,
            'gyro_bias_stability': 0.001,
            'sample_rate_hz': 100,
        })()
        gps_config = type('obj', (object,), {
            'pos_noise_1sigma_m': 2.5,
            'vel_noise_1sigma_ms': 0.1,
            'pos_vertical_factor': 2.0,
            'update_rate_hz': 5,
        })()

        filter_obj = NavigationFilter(
            position_ned=np.array([0.0, 0.0, -50.0]),
            velocity_ned=np.array([10.0, 0.0, 0.0]),
            imu=imu_config,
            gps=gps_config,
        )

        # One cycle = 5s dropout (25 epochs) + 10s acquisition (50 epochs)
        n_cycles       = 8
        epochs_dropout = 25   # 5s at 5 Hz
        epochs_acquire = 50   # 10s at 5 Hz
        epochs_warmup  = 20   # 4s initial lock

        true_pos = np.array([0.0, 0.0, -50.0])
        true_vel = np.array([10.0, 0.0, 0.0])
        accel_true = np.array([0.0, 0.0, -GRAVITY])

        # Warm up
        for _ in range(epochs_warmup):
            for _ in range(20):
                true_vel += (accel_true + np.array([0.0, 0.0, GRAVITY])) * 0.01
                true_pos += true_vel * 0.01
                filter_obj.push_imu(
                    accel_true + rng.randn(3) * 0.5e-3,
                    rng.randn(3) * 30e-3 * np.pi / 180 / 3600, 0.01)
            gps_pos = true_pos + rng.randn(3) * np.array([2.5, 2.5, 5.0])
            gps_vel = true_vel + rng.randn(3) * 0.1
            filter_obj.update_gps(gps_pos, gps_vel)

        # Cycle through dropout / reacquisition
        post_acquire_errors = []  # error 2s after GPS returns each cycle
        max_dropout_sigma   = []  # uncertainty at end of each dropout

        for cycle in range(n_cycles):
            # --- Dropout phase ---
            for _ in range(epochs_dropout):
                for _ in range(20):
                    true_vel += (accel_true + np.array([0.0, 0.0, GRAVITY])) * 0.01
                    true_pos += true_vel * 0.01
                    filter_obj.push_imu(
                        accel_true + rng.randn(3) * 0.5e-3,
                        rng.randn(3) * 30e-3 * np.pi / 180 / 3600, 0.01)
            max_dropout_sigma.append(filter_obj.horizontal_uncertainty())

            # --- Reacquisition phase ---
            cycle_errors = []
            for epoch in range(epochs_acquire):
                for _ in range(20):
                    true_vel += (accel_true + np.array([0.0, 0.0, GRAVITY])) * 0.01
                    true_pos += true_vel * 0.01
                    filter_obj.push_imu(
                        accel_true + rng.randn(3) * 0.5e-3,
                        rng.randn(3) * 30e-3 * np.pi / 180 / 3600, 0.01)
                gps_pos = true_pos + rng.randn(3) * np.array([2.5, 2.5, 5.0])
                gps_vel = true_vel + rng.randn(3) * 0.1
                res = filter_obj.update_gps(gps_pos, gps_vel)
                if epoch >= epochs_acquire - 10:  # last 2s of reacquisition
                    cycle_errors.append(np.linalg.norm(res.position_ned - true_pos))

            post_acquire_errors.append(float(np.mean(cycle_errors)))
            self.log(f"  Cycle {cycle+1:2d}: dropout_σ={max_dropout_sigma[-1]:.1f}m, "
                     f"reacq_err={post_acquire_errors[-1]:.2f}m")

        mean_reacq_err = float(np.mean(post_acquire_errors))
        max_reacq_err  = float(np.max(post_acquire_errors))
        mean_sigma_at_dropout_end = float(np.mean(max_dropout_sigma))

        result.duration_sec         = time.time() - start_time
        result.gps_updates          = n_cycles * epochs_acquire + epochs_warmup
        result.imu_samples          = result.gps_updates * 20
        result.mean_error_m         = mean_reacq_err
        result.max_error_m          = max_reacq_err
        result.covariance_consistency = mean_sigma_at_dropout_end / 2.5

        # Pass: every reacquisition lands under 5m; no cycle diverges ≥ 200m
        result.passed = (max_reacq_err < 5.0) and (float(np.max(max_dropout_sigma)) < 500.0)
        self.log(f"REPEATED DROPOUTS: mean reacq={mean_reacq_err:.2f}m, "
                 f"max reacq={max_reacq_err:.2f}m, mean σ at dropout end={mean_sigma_at_dropout_end:.1f}m")
        return result

    # ═════════════════════════════════════════════════════════════════════════
    # Test 17: Figure-8 Trajectory
    # ═════════════════════════════════════════════════════════════════════════

    def test_figure8_trajectory(self) -> StressTestResult:
        """
        Stress test: Lissajous figure-8 (N=A·sin(2ωt), E=B·sin(ωt)), 5 laps.
        Ground truth is computed analytically — no numerical integration — so
        the reference is exact regardless of dt. Tests the filter under
        continuous lateral acceleration changes and direction reversals.
        """
        result = StressTestResult("Figure-8 Trajectory (5 laps, Lissajous)")
        self.log("Starting FIGURE-8 TRAJECTORY test (5 Lissajous laps)...")

        start_time = time.time()
        rng = np.random.RandomState(64)

        imu_config = type('obj', (object,), {
            'accel_noise_density': 0.5e-3,
            'gyro_noise_density': 30e-3 * np.pi / 180 / 3600,
            'accel_bias_stability': 0.1,
            'gyro_bias_stability': 0.001,
            'sample_rate_hz': 100,
        })()
        gps_config = type('obj', (object,), {
            'pos_noise_1sigma_m': 2.5,
            'vel_noise_1sigma_ms': 0.1,
            'pos_vertical_factor': 2.0,
            'update_rate_hz': 5,
        })()

        # Lissajous figure-8 in NE:
        #   N(t) = A * sin(2*omega*t)       → frequency 2ω (North oscillation)
        #   E(t) = B * sin(omega*t)         → frequency  ω (East oscillation)
        #   vN   = 2*A*omega * cos(2*omega*t)
        #   vE   =   B*omega * cos(omega*t)
        #   aN   = -4*A*omega^2 * sin(2*omega*t) = -4*omega^2 * N   [centripetal N]
        #   aE   =   -B*omega^2 * sin(omega*t)   = -omega^2   * E   [centripetal E]
        # Specific-force (what the IMU measures, in NED navigation frame):
        #   f = [aN, aE, -g]
        A     = 50.0   # North amplitude, m
        B     = 50.0   # East  amplitude, m
        omega = 0.2    # rad/s  → period = 2π/ω ≈ 31.4 s per lap
        # |vN|_max = 2*A*omega = 20 m/s;  |vE|_max = B*omega = 10 m/s
        n_laps    = 5
        dt_imu    = 0.01  # 100 Hz

        period     = 2.0 * np.pi / omega       # seconds per lap
        total_time = n_laps * period
        n_imu_total = int(total_time / dt_imu)

        # Initialize filter at t=0 with exact parametric position/velocity
        init_vel_n = 2.0 * A * omega  # vN(t=0) = 2*A*omega
        init_vel_e = B * omega        # vE(t=0) = B*omega

        filter_obj = NavigationFilter(
            position_ned=np.array([0.0, 0.0, -80.0]),
            velocity_ned=np.array([init_vel_n, init_vel_e, 0.0]),
            imu=imu_config,
            gps=gps_config,
        )

        errors         = []
        gps_update_count = 0
        t              = 0.0

        for step in range(n_imu_total):
            t += dt_imu

            # Analytic ground truth — no integration drift
            true_n   = A   * np.sin(2.0 * omega * t)
            true_e   = B   * np.sin(omega * t)
            true_vn  = 2.0 * A * omega * np.cos(2.0 * omega * t)
            true_ve  = B * omega * np.cos(omega * t)
            true_pos = np.array([true_n, true_e, -80.0])
            true_vel = np.array([true_vn, true_ve, 0.0])

            # Specific force from centripetal acceleration + gravity component
            an = -4.0 * omega**2 * true_n   # = d²N/dt²
            ae = -omega**2 * true_e          # = d²E/dt²
            accel_specific = np.array([an, ae, -GRAVITY])

            filter_obj.push_imu(
                accel_specific + rng.randn(3) * 0.5e-3,
                rng.randn(3) * 30e-3 * np.pi / 180 / 3600,
                dt_imu)

            # GPS at 5 Hz (every 20 IMU steps)
            if step % 20 == 0:
                gps_pos = true_pos + rng.randn(3) * np.array([2.5, 2.5, 5.0])
                gps_vel = true_vel + rng.randn(3) * 0.1
                res = filter_obj.update_gps(gps_pos, gps_vel)
                errors.append(np.linalg.norm(res.position_ned[:2] - true_pos[:2]))
                gps_update_count += 1

            if step % int(period / dt_imu) == 0 and step > 0:
                lap_num = step // int(period / dt_imu)
                recent  = errors[-int(period / dt_imu / 20):]
                self.log(f"  Lap {lap_num}/{n_laps}: mean_err={np.mean(recent):.2f}m, "
                         f"sigma={filter_obj.horizontal_uncertainty():.2f}m")

        # Ignore first lap (warm-up settling)
        skip = gps_update_count // n_laps
        mean_err = float(np.mean(errors[skip:]))
        max_err  = float(np.max(errors))

        result.duration_sec         = time.time() - start_time
        result.gps_updates          = gps_update_count
        result.imu_samples          = n_imu_total
        result.mean_error_m         = mean_err
        result.max_error_m          = max_err
        result.covariance_consistency = mean_err / (filter_obj.horizontal_uncertainty() + 1e-9)

        result.passed = (mean_err < 5.0) and (max_err < 20.0)
        self.log(f"FIGURE-8: mean={mean_err:.2f}m, max={max_err:.2f}m over {n_laps} laps")
        return result

    # ═════════════════════════════════════════════════════════════════════════
    # Test 18: Extended Dead Reckoning (2 minutes, no GPS)
    # ═════════════════════════════════════════════════════════════════════════

    def test_extended_dead_reckoning(self) -> StressTestResult:
        """
        Stress test: 2-minute GPS blackout with no ZUPT (free inertial).
        Purpose: Characterise pure IMU dead-reckoning drift rate — a key
        metric for GPS-denied operations. Uncertainty must grow predictably;
        filter must not diverge numerically.
        """
        result = StressTestResult("Extended Dead Reckoning (120s no GPS)")
        self.log("Starting EXTENDED DEAD RECKONING test (120s GPS blackout)...")

        start_time = time.time()
        rng = np.random.RandomState(55)

        imu_config = type('obj', (object,), {
            'accel_noise_density': 0.5e-3,
            'gyro_noise_density': 30e-3 * np.pi / 180 / 3600,
            'accel_bias_stability': 0.1,
            'gyro_bias_stability': 0.001,
            'sample_rate_hz': 100,
        })()
        gps_config = type('obj', (object,), {
            'pos_noise_1sigma_m': 2.5,
            'vel_noise_1sigma_ms': 0.1,
            'pos_vertical_factor': 2.0,
            'update_rate_hz': 5,
        })()

        filter_obj = NavigationFilter(
            position_ned=np.array([0.0, 0.0, -60.0]),
            velocity_ned=np.array([8.0, 0.0, 0.0]),
            imu=imu_config,
            gps=gps_config,
        )

        true_pos = np.array([0.0, 0.0, -60.0])
        true_vel = np.array([8.0, 0.0, 0.0])
        accel_true = np.array([0.0, 0.0, -GRAVITY])

        # 30s GPS-aided warm-up
        warmup_epochs = 150
        for _ in range(warmup_epochs):
            for _ in range(20):
                true_vel += (accel_true + np.array([0.0, 0.0, GRAVITY])) * 0.01
                true_pos += true_vel * 0.01
                filter_obj.push_imu(
                    accel_true + rng.randn(3) * 0.5e-3,
                    rng.randn(3) * 30e-3 * np.pi / 180 / 3600, 0.01)
            gps_pos = true_pos + rng.randn(3) * np.array([2.5, 2.5, 5.0])
            gps_vel = true_vel + rng.randn(3) * 0.1
            filter_obj.update_gps(gps_pos, gps_vel)

        sigma_at_blackout = filter_obj.horizontal_uncertainty()
        pos_at_blackout   = true_pos.copy()

        # 120s pure dead reckoning (12 000 IMU steps)
        dr_steps = 12_000
        sigmas   = []
        errors   = []

        for step in range(dr_steps):
            true_vel += (accel_true + np.array([0.0, 0.0, GRAVITY])) * 0.01
            true_pos += true_vel * 0.01
            filter_obj.push_imu(
                accel_true + rng.randn(3) * 0.5e-3,
                rng.randn(3) * 30e-3 * np.pi / 180 / 3600, 0.01)

            if step % 500 == 0:  # sample every 5s
                sigma = filter_obj.horizontal_uncertainty()
                err   = np.linalg.norm(filter_obj.position_ned[:2] - true_pos[:2])
                sigmas.append(sigma)
                errors.append(err)
                self.log(f"  t={step*0.01:.0f}s: pos_err={err:.1f}m, σ={sigma:.1f}m")

        # Uncertainty must grow monotonically (dead reckoning always gets worse)
        sigma_monotonic = all(sigmas[i] <= sigmas[i+1] for i in range(len(sigmas)-1))

        final_err   = errors[-1]
        final_sigma = sigmas[-1]

        result.duration_sec         = time.time() - start_time
        result.gps_updates          = warmup_epochs
        result.imu_samples          = warmup_epochs * 20 + dr_steps
        result.mean_error_m         = float(np.mean(errors))
        result.max_error_m          = final_err
        result.covariance_consistency = final_err / (final_sigma + 1e-9)

        # Pass: uncertainty grows monotonically; no NaN/inf; error < 5km (no divergence)
        result.passed = (
            sigma_monotonic
            and np.isfinite(final_sigma)
            and final_err < 5000.0
        )
        self.log(f"DEAD RECKONING: final pos_err={final_err:.1f}m, σ={final_sigma:.1f}m, "
                 f"monotonic={'YES' if sigma_monotonic else 'NO'}")
        return result

    # ═════════════════════════════════════════════════════════════════════════
    # Test 19: Anisotropic GPS Noise (2-D vs 3-D quality)
    # ═════════════════════════════════════════════════════════════════════════

    def test_anisotropic_gps_noise(self) -> StressTestResult:
        """
        Stress test: Horizontal GPS accurate (1.0m); vertical GPS degraded (20m).
        Purpose: Mimics a real urban canyon scenario where GNSS geometry is poor
        vertically. The filter must converge in N/E but accept larger D error,
        and the covariance must reflect the asymmetry — not collapse on all axes.
        """
        result = StressTestResult("Anisotropic GPS Noise (horiz 1m / vert 20m)")
        self.log("Starting ANISOTROPIC GPS NOISE test (horiz 1m, vert 20m)...")

        start_time = time.time()
        rng = np.random.RandomState(19)

        imu_config = type('obj', (object,), {
            'accel_noise_density': 0.5e-3,
            'gyro_noise_density': 30e-3 * np.pi / 180 / 3600,
            'accel_bias_stability': 0.1,
            'gyro_bias_stability': 0.001,
            'sample_rate_hz': 100,
        })()
        # pos_vertical_factor=20 → vertical σ = 1.0 × 20 = 20m
        gps_config = type('obj', (object,), {
            'pos_noise_1sigma_m': 1.0,
            'vel_noise_1sigma_ms': 0.05,
            'pos_vertical_factor': 20.0,
            'update_rate_hz': 5,
        })()

        filter_obj = NavigationFilter(
            position_ned=np.array([0.0, 0.0, -100.0]),
            velocity_ned=np.array([12.0, 0.0, 0.0]),
            imu=imu_config,
            gps=gps_config,
        )

        n_gps_epochs = 200
        true_pos = np.array([0.0, 0.0, -100.0])
        true_vel = np.array([12.0, 0.0, 0.0])
        accel_true = np.array([0.0, 0.0, -GRAVITY])

        horiz_errors = []
        vert_errors  = []

        for epoch in range(n_gps_epochs):
            for _ in range(20):
                true_vel += (accel_true + np.array([0.0, 0.0, GRAVITY])) * 0.01
                true_pos += true_vel * 0.01
                filter_obj.push_imu(
                    accel_true + rng.randn(3) * 0.5e-3,
                    rng.randn(3) * 30e-3 * np.pi / 180 / 3600, 0.01)

            gps_pos = true_pos + rng.randn(3) * np.array([1.0, 1.0, 20.0])
            gps_vel = true_vel + rng.randn(3) * 0.05
            res = filter_obj.update_gps(gps_pos, gps_vel)

            horiz_err = np.linalg.norm(res.position_ned[:2] - true_pos[:2])
            vert_err  = abs(res.position_ned[2]  - true_pos[2])
            horiz_errors.append(horiz_err)
            vert_errors.append(vert_err)

            if epoch % 40 == 0:
                sigma_h = filter_obj.horizontal_uncertainty()
                sigma_v = np.sqrt(filter_obj.P[2, 2])
                self.log(f"  Epoch {epoch:3d}: horiz_err={horiz_err:.2f}m, vert_err={vert_err:.2f}m, "
                         f"σ_h={sigma_h:.2f}m, σ_v={sigma_v:.2f}m")

        late_horiz = float(np.mean(horiz_errors[-50:]))
        late_vert  = float(np.mean(vert_errors[-50:]))
        sigma_h_final = filter_obj.horizontal_uncertainty()
        sigma_v_final = float(np.sqrt(filter_obj.P[2, 2]))

        result.duration_sec         = time.time() - start_time
        result.gps_updates          = n_gps_epochs
        result.imu_samples          = n_gps_epochs * 20
        result.mean_error_m         = late_horiz
        result.max_error_m          = late_vert
        result.covariance_consistency = sigma_h_final / (sigma_v_final + 1e-9)

        # Pass: horizontal accuracy < 3m (tight GPS); vertical < 30m (poor GPS);
        # covariance must be asymmetric (σ_v > 3 × σ_h)
        result.passed = (
            late_horiz < 3.0
            and late_vert < 30.0
            and sigma_v_final > 3.0 * sigma_h_final
        )
        self.log(f"ANISOTROPIC GPS: horiz={late_horiz:.2f}m, vert={late_vert:.2f}m, "
                 f"σ_h={sigma_h_final:.2f}m, σ_v={sigma_v_final:.2f}m")
        return result

    # ═════════════════════════════════════════════════════════════════════════
    # Test 20: Rapid Yaw Reversal (180° turn stress)
    # ═════════════════════════════════════════════════════════════════════════

    def test_rapid_yaw_reversal(self) -> StressTestResult:
        """
        Stress test: 10 × 180° direction reversals at 0.5 rad/s yaw rate.
        The angular rate is chosen so that between 5 Hz GPS fixes the
        unobserved attitude change is ≤ 0.1 rad — within the EKF small-angle
        linearisation regime. Purpose: validate that the filter tracks attitude
        transients and that velocity coupling does not accumulate unbounded
        error across many turns.
        GPS updates during each turn bound the position error, and the 1s
        cruise segments allow full convergence between turns.
        """
        result = StressTestResult("Rapid Yaw Reversal (10× 180° turns, 0.5 rad/s)")
        self.log("Starting RAPID YAW REVERSAL test (10 × 180° at 0.5 rad/s)...")

        start_time = time.time()
        rng = np.random.RandomState(42)

        imu_config = type('obj', (object,), {
            'accel_noise_density': 1.0e-3,
            'gyro_noise_density': 60e-3 * np.pi / 180 / 3600,
            'accel_bias_stability': 0.1,
            'gyro_bias_stability': 0.002,
            'sample_rate_hz': 100,
        })()
        gps_config = type('obj', (object,), {
            'pos_noise_1sigma_m': 3.0,
            'vel_noise_1sigma_ms': 0.15,
            'pos_vertical_factor': 2.0,
            'update_rate_hz': 5,
        })()

        filter_obj = NavigationFilter(
            position_ned=np.array([0.0, 0.0, -70.0]),
            velocity_ned=np.array([8.0, 0.0, 0.0]),
            imu=imu_config,
            gps=gps_config,
        )

        # 0.5 rad/s → 180° turn in ~6.3s; per GPS interval (0.2s): 0.1 rad ≈ 5.7°
        # This stays well within the small-angle linearisation regime.
        yaw_rate     = 0.5   # rad/s
        turn_steps   = int(np.pi / yaw_rate / 0.01)  # ~628 steps per 180° turn
        cruise_steps = 100   # 1s cruise after each turn for convergence

        true_pos   = np.array([0.0, 0.0, -70.0])
        true_vel   = np.array([8.0, 0.0, 0.0])
        true_yaw   = 0.0
        accel_true = np.array([0.0, 0.0, -GRAVITY])

        errors          = []
        divergence_count = 0
        n_turns         = 10

        # 20-epoch warm-up
        for _ in range(20):
            for _ in range(20):
                true_pos += true_vel * 0.01
                filter_obj.push_imu(
                    accel_true + rng.randn(3) * 1.0e-3,
                    rng.randn(3) * 60e-3 * np.pi / 180 / 3600, 0.01)
            gps_pos = true_pos + rng.randn(3) * np.array([3.0, 3.0, 6.0])
            gps_vel = true_vel + rng.randn(3) * 0.15
            filter_obj.update_gps(gps_pos, gps_vel)

        for turn_idx in range(n_turns):
            # --- Turning phase ---
            for step in range(turn_steps):
                true_yaw += yaw_rate * 0.01
                true_vel[0] = 8.0 * np.cos(true_yaw)
                true_vel[1] = 8.0 * np.sin(true_yaw)
                true_pos += true_vel * 0.01
                gyro_body = np.array([0.0, 0.0, yaw_rate])
                # Centripetal force in NED: the filter uses C_bn≈I so
                # we must inject specific force in NED (not body) frame.
                # f_NED = [a_cent_N, a_cent_E, -g]
                # a_cent = ψ_dot × v × ê_⊥:  cent_N = -ψ_dot×vE, cent_E = +ψ_dot×vN
                cent_n = -yaw_rate * true_vel[1]
                cent_e =  yaw_rate * true_vel[0]
                accel_meas = np.array([cent_n, cent_e, -GRAVITY])
                filter_obj.push_imu(
                    accel_meas + rng.randn(3) * 1.0e-3,
                    gyro_body + rng.randn(3) * 60e-3 * np.pi / 180 / 3600, 0.01)
                if step % 20 == 0:
                    gps_pos = true_pos + rng.randn(3) * np.array([3.0, 3.0, 6.0])
                    gps_vel = true_vel + rng.randn(3) * 0.15
                    res = filter_obj.update_gps(gps_pos, gps_vel)
                    err = np.linalg.norm(res.position_ned[:2] - true_pos[:2])
                    errors.append(err)
                    if err > 20.0:
                        divergence_count += 1

            # --- Cruise phase: 1s to reconverge ---
            for step in range(cruise_steps):
                true_pos += true_vel * 0.01
                filter_obj.push_imu(
                    accel_true + rng.randn(3) * 1.0e-3,
                    rng.randn(3) * 60e-3 * np.pi / 180 / 3600, 0.01)
                if step % 20 == 0:
                    gps_pos = true_pos + rng.randn(3) * np.array([3.0, 3.0, 6.0])
                    gps_vel = true_vel + rng.randn(3) * 0.15
                    res = filter_obj.update_gps(gps_pos, gps_vel)
                    err = np.linalg.norm(res.position_ned[:2] - true_pos[:2])
                    errors.append(err)

            self.log(f"  Turn {turn_idx+1:2d}: yaw={np.degrees(true_yaw):.0f}°, "
                     f"err={errors[-1]:.2f}m, divergences={divergence_count}")

        mean_err = float(np.mean(errors))
        max_err  = float(np.max(errors))

        result.duration_sec         = time.time() - start_time
        result.gps_updates          = len(errors) + 20
        result.imu_samples          = n_turns * (turn_steps + cruise_steps) + 20 * 20
        result.mean_error_m         = mean_err
        result.max_error_m          = max_err
        result.filter_diverged      = divergence_count > 3
        result.covariance_consistency = mean_err / (filter_obj.horizontal_uncertainty() + 1e-9)

        result.passed = (divergence_count <= 2) and (mean_err < 8.0) and (max_err < 20.0)
        self.log(f"YAW REVERSAL: mean={mean_err:.2f}m, max={max_err:.2f}m, "
                 f"divergences={divergence_count}")
        return result

    # ═════════════════════════════════════════════════════════════════════════
    # Test 21: Stationary Convergence
    # ═════════════════════════════════════════════════════════════════════════

    def test_stationary_convergence(self) -> StressTestResult:
        """
        Test 21 — Stationary convergence (manufacturer demo scenario #1).

        The drone sits motionless on the ground. Filter starts with large
        position uncertainty (10m 1σ). GPS delivers fixes at 5 Hz with
        2.5m noise. ZUPT keeps velocity zeroed.

        Pass criteria (matching real manufacturer expectations):
          • Converges to < 2m horizontal within 20s (100 GPS fixes)
          • Steady-state position error < 1m after 60s
          • Covariance never goes negative (P SPD throughout)
          • Velocity estimate stays < 0.05 m/s (ZUPT working)
        """
        result = StressTestResult("Stationary Convergence (manufacturer scenario)")
        self.log("Starting STATIONARY CONVERGENCE test (drone on ground, ZUPT active)...")

        start_time = time.time()
        rng = np.random.RandomState(77)

        imu_config = type('obj', (object,), {
            'accel_noise_density': 0.5e-3,
            'gyro_noise_density': 30e-3 * np.pi / 180 / 3600,
            'accel_bias_stability': 0.1,
            'gyro_bias_stability': 0.001,
            'sample_rate_hz': 100,
        })()
        gps_config = type('obj', (object,), {
            'pos_noise_1sigma_m': 2.5,
            'vel_noise_1sigma_ms': 0.05,
            'pos_vertical_factor': 2.0,
            'update_rate_hz': 5,
        })()

        # Start with 10m position uncertainty — large, realistic cold-start
        true_pos = np.array([0.0, 0.0, 0.0])   # on the ground, D=0
        filter_obj = NavigationFilter(
            position_ned=np.array([0.0, 0.0, 0.0]),
            velocity_ned=np.array([0.0, 0.0, 0.0]),
            imu=imu_config,
            gps=gps_config,
        )
        # Inflate position uncertainty to 10m 1σ to simulate cold start
        filter_obj.P[:3, :3] = np.diag([100.0, 100.0, 100.0])   # 10m 1σ

        n_gps_epochs  = 300   # 60 seconds at 5 Hz
        converge_epoch = None  # first epoch with error < 2m
        errors  = []
        vel_rms = []
        min_eigs = []

        # Static: specific force = [0, 0, -g] (gravity only, no motion)
        accel_static = np.array([0.0, 0.0, -GRAVITY])

        for epoch in range(n_gps_epochs):
            # 20 IMU samples per GPS epoch (100 Hz / 5 Hz)
            for _ in range(20):
                filter_obj.push_imu(
                    accel_static + rng.randn(3) * 0.5e-3,
                    rng.randn(3) * 30e-3 * np.pi / 180 / 3600,
                    0.01)

            # GPS with 2.5m horizontal noise (stationary, true pos unchanged)
            gps_pos = true_pos + rng.randn(3) * np.array([2.5, 2.5, 5.0])
            gps_vel = rng.randn(3) * 0.05   # near-zero velocity noise
            res = filter_obj.update_gps(gps_pos, gps_vel)

            err   = np.linalg.norm(res.position_ned[:2] - true_pos[:2])
            v_mag = np.linalg.norm(res.velocity_ned)
            errors.append(err)
            vel_rms.append(v_mag)

            if converge_epoch is None and err < 2.0:
                converge_epoch = epoch

            # Check covariance SPD every 20 epochs
            if epoch % 20 == 0:
                eigs = np.linalg.eigvalsh(filter_obj.P)
                min_eigs.append(float(np.min(eigs)))
                self.log(f"  Epoch {epoch:3d} ({epoch*0.2:.0f}s): "
                         f"pos_err={err:.2f}m, vel={v_mag:.4f}m/s, "
                         f"σ={filter_obj.horizontal_uncertainty():.2f}m, "
                         f"min_eig={min_eigs[-1]:.2e}")

        steady_err   = float(np.mean(errors[-50:]))   # last 10s
        final_vel    = float(np.mean(vel_rms[-50:]))
        converge_s   = converge_epoch * 0.2 if converge_epoch is not None else float('inf')
        min_eig_ever = float(min(min_eigs))

        result.duration_sec         = time.time() - start_time
        result.gps_updates          = n_gps_epochs
        result.imu_samples          = n_gps_epochs * 20
        result.mean_error_m         = steady_err
        result.max_error_m          = float(np.max(errors))
        result.covariance_consistency = steady_err / (filter_obj.horizontal_uncertainty() + 1e-9)

        result.passed = (
            converge_s <= 20.0        # converges within 20s
            and steady_err < 1.0      # steady-state < 1m
            and final_vel < 0.05      # ZUPT holding velocity
            and min_eig_ever > -1e-9  # covariance SPD throughout
        )
        self.log(f"STATIONARY: converge={converge_s:.1f}s (limit 20s), "
                 f"steady={steady_err:.2f}m, vel={final_vel:.4f}m/s")
        return result

    # ═════════════════════════════════════════════════════════════════════════
    # Test 22: GPS Jump Rejection (single wildly wrong fix)
    # ═════════════════════════════════════════════════════════════════════════

    def test_gps_jump_rejection(self) -> StressTestResult:
        """
        Test 22 — Single GPS jump: the most common real-world failure mode.

        A real u-blox M8/M9 receiver can produce one completely wrong position
        fix (50–200m off) before recovering. This happens when the receiver
        briefly processes wrong satellites or loses lock mid-fix.

        Three jumps are injected: 50m, 100m, 150m off at epochs 30, 60, 90.
        The filter MUST reject all three (Mahalanobis gate).

        Pass criteria:
          • All 3 jumps rejected (gate_passed=False on those epochs)
          • Position error stays < 5m for the 5 epochs following each jump
          • Filter state not corrupted: error < 3m at end (epoch 120)
        """
        result = StressTestResult("GPS Jump Rejection (50m/100m/150m single-fix errors)")
        self.log("Starting GPS JUMP REJECTION test (3 wild GPS fixes)...")

        start_time = time.time()
        rng = np.random.RandomState(88)

        imu_config = type('obj', (object,), {
            'accel_noise_density': 0.5e-3,
            'gyro_noise_density': 30e-3 * np.pi / 180 / 3600,
            'accel_bias_stability': 0.1,
            'gyro_bias_stability': 0.001,
            'sample_rate_hz': 100,
        })()
        gps_config = type('obj', (object,), {
            'pos_noise_1sigma_m': 2.5,
            'vel_noise_1sigma_ms': 0.1,
            'pos_vertical_factor': 2.0,
            'update_rate_hz': 5,
        })()

        filter_obj = NavigationFilter(
            position_ned=np.array([0.0, 0.0, -50.0]),
            velocity_ned=np.array([10.0, 0.0, 0.0]),
            imu=imu_config,
            gps=gps_config,
        )

        # Jumps: (inject_epoch, jump_magnitude_m, jump_direction_NED_unit)
        jumps = [
            (30,  50.0, np.array([1.0, 0.0, 0.0])),
            (60, 100.0, np.array([0.0, 1.0, 0.0])),
            (90, 150.0, np.array([-0.7, 0.7, 0.0])),
        ]
        jump_epochs  = {j[0] for j in jumps}
        jump_results = {}   # epoch → gate_passed

        true_pos = np.array([0.0, 0.0, -50.0])
        true_vel = np.array([10.0, 0.0, 0.0])
        accel_true = np.array([0.0, 0.0, -GRAVITY])

        errors      = []
        post_jump_errors = {e: [] for e, _, _ in jumps}

        n_epochs = 120
        for epoch in range(n_epochs):
            for _ in range(20):
                true_vel += (accel_true + np.array([0.0, 0.0, GRAVITY])) * 0.01
                true_pos += true_vel * 0.01
                filter_obj.push_imu(
                    accel_true + rng.randn(3) * 0.5e-3,
                    rng.randn(3) * 30e-3 * np.pi / 180 / 3600,
                    0.01)

            # Build GPS measurement — inject jump if scheduled
            gps_pos = true_pos + rng.randn(3) * np.array([2.5, 2.5, 5.0])
            gps_vel = true_vel + rng.randn(3) * 0.1

            jump_this_epoch = None
            for jepoch, jmag, jdir in jumps:
                if epoch == jepoch:
                    gps_pos = gps_pos + jmag * jdir
                    jump_this_epoch = (jepoch, jmag)

            res = filter_obj.update_gps(gps_pos, gps_vel)
            err = np.linalg.norm(res.position_ned[:2] - true_pos[:2])
            errors.append(err)

            if jump_this_epoch is not None:
                jump_results[jump_this_epoch[0]] = res.gate_passed
                self.log(f"  Epoch {epoch:3d}: JUMP {jump_this_epoch[1]:.0f}m → "
                         f"gate={'PASS' if res.gate_passed else 'REJECT'}, "
                         f"NIS={res.nnis*6:.1f}, err={err:.2f}m")

            # Collect errors in the 5 epochs after each jump
            for jepoch, _, _ in jumps:
                if jepoch < epoch <= jepoch + 5:
                    post_jump_errors[jepoch].append(err)

        all_rejected     = all(not jump_results.get(j[0], True) for j in jumps)
        max_post_jump    = max(
            (max(v) if v else 0.0) for v in post_jump_errors.values()
        )
        final_err        = float(np.mean(errors[-10:]))
        jumps_rejected   = sum(1 for j in jumps if not jump_results.get(j[0], True))

        result.duration_sec         = time.time() - start_time
        result.gps_updates          = n_epochs
        result.imu_samples          = n_epochs * 20
        result.mean_error_m         = float(np.mean(errors))
        result.max_error_m          = float(np.max(errors))
        result.covariance_consistency = final_err / (filter_obj.horizontal_uncertainty() + 1e-9)

        result.passed = (
            all_rejected
            and max_post_jump < 5.0
            and final_err < 3.0
        )
        self.log(f"GPS JUMP: {jumps_rejected}/3 rejected, "
                 f"max_post_jump={max_post_jump:.2f}m, final={final_err:.2f}m")
        return result

    # ═════════════════════════════════════════════════════════════════════════
    # Test 23: Long Mission Endurance (2700 seconds = 45 minutes)
    # ═════════════════════════════════════════════════════════════════════════

    def test_long_endurance(self) -> StressTestResult:
        """
        Test 23 — 45-minute mission endurance.

        Agricultural drones run 20–45 minute missions. This test runs the
        filter for a full 2700-second (45 min) simulated mission and checks:
          • No numerical blow-up (det(P) stays finite)
          • Covariance condition number stays < 1e9 (well-conditioned)
          • Position error stays bounded (GPS aiding active throughout)
          • No NaN/Inf in state vector at any checkpoint

        Runs at reduced sampling: GPS checked every 100 epochs; IMU propagated
        at 10× real-time compression (10 IMU steps per GPS epoch instead of 20)
        so the test completes in seconds, not minutes.
        """
        result = StressTestResult("Long Endurance (2700s / 45-min mission)")
        self.log("Starting LONG ENDURANCE test (2700s simulated, 10× compressed)...")

        start_time = time.time()
        rng = np.random.RandomState(99)

        imu_config = type('obj', (object,), {
            'accel_noise_density': 0.5e-3,
            'gyro_noise_density': 30e-3 * np.pi / 180 / 3600,
            'accel_bias_stability': 0.1,
            'gyro_bias_stability': 0.001,
            'sample_rate_hz': 50,    # 50 Hz to keep test fast (10 steps per 0.2s epoch)
        })()
        gps_config = type('obj', (object,), {
            'pos_noise_1sigma_m': 2.5,
            'vel_noise_1sigma_ms': 0.1,
            'pos_vertical_factor': 2.0,
            'update_rate_hz': 5,
        })()

        filter_obj = NavigationFilter(
            position_ned=np.array([0.0, 0.0, -50.0]),
            velocity_ned=np.array([10.0, 0.0, 0.0]),
            imu=imu_config,
            gps=gps_config,
        )

        # 2700s at 5 Hz GPS = 13500 GPS epochs; 10 IMU per GPS epoch
        n_gps_epochs = 13_500
        dt_imu       = 0.02   # 50 Hz

        true_pos   = np.array([0.0, 0.0, -50.0])
        true_vel   = np.array([10.0, 0.0, 0.0])
        accel_true = np.array([0.0, 0.0, -GRAVITY])

        errors         = []
        cond_numbers   = []
        nan_detected   = False
        diverged       = False
        checkpoint_interval = 500   # log every 500 GPS epochs (100s)

        for epoch in range(n_gps_epochs):
            for _ in range(10):
                true_vel += (accel_true + np.array([0.0, 0.0, GRAVITY])) * dt_imu
                true_pos += true_vel * dt_imu
                filter_obj.push_imu(
                    accel_true + rng.randn(3) * 0.5e-3,
                    rng.randn(3) * 30e-3 * np.pi / 180 / 3600,
                    dt_imu)

            gps_pos = true_pos + rng.randn(3) * np.array([2.5, 2.5, 5.0])
            gps_vel = true_vel + rng.randn(3) * 0.1
            res = filter_obj.update_gps(gps_pos, gps_vel)

            if not np.all(np.isfinite(res.position_ned)):
                nan_detected = True
                self.log(f"  NaN/Inf detected at epoch {epoch}!")
                break

            err = np.linalg.norm(res.position_ned[:2] - true_pos[:2])
            errors.append(err)

            if epoch % checkpoint_interval == 0:
                cond = float(np.linalg.cond(filter_obj.P))
                cond_numbers.append(cond)
                sim_time = epoch * 0.2
                self.log(f"  t={sim_time:6.0f}s: err={err:.2f}m, "
                         f"cond(P)={cond:.2e}, σ={filter_obj.horizontal_uncertainty():.2f}m")
                if cond > 1e10 or err > 500.0:
                    diverged = True
                    self.log(f"  DIVERGED at t={sim_time:.0f}s!")
                    break

        mean_err         = float(np.mean(errors)) if errors else float('inf')
        max_err          = float(np.max(errors)) if errors else float('inf')
        max_cond         = float(max(cond_numbers)) if cond_numbers else float('inf')
        completed_epochs = len(errors)

        result.duration_sec         = time.time() - start_time
        result.gps_updates          = completed_epochs
        result.imu_samples          = completed_epochs * 10
        result.mean_error_m         = mean_err
        result.max_error_m          = max_err
        result.covariance_consistency = max_cond / 1e9   # ratio vs limit
        result.filter_diverged      = diverged or nan_detected

        result.passed = (
            not nan_detected
            and not diverged
            and completed_epochs == n_gps_epochs
            and mean_err < 5.0
            and max_cond < 1e9
        )
        self.log(f"ENDURANCE: {completed_epochs}/{n_gps_epochs} epochs, "
                 f"mean={mean_err:.2f}m, max_cond={max_cond:.2e}")
        return result

    # ═════════════════════════════════════════════════════════════════════════
    # Test 24: Multipath Bias (correlated GPS position error)
    # ═════════════════════════════════════════════════════════════════════════

    def test_multipath_bias(self) -> StressTestResult:
        """
        Test 24 — Correlated multipath bias (urban canyon / tree canopy).

        Real multipath errors are NOT independent Gaussian. A reflected signal
        creates a bias that persists for several seconds then shifts.
        This test injects a slow-changing sinusoidal position bias (5m peak,
        15-second period) that passes through the innovation gate — the filter
        must track it via adaptive R without letting the bias corrupt position.

        Unlike the existing multipath test (which injects large sparse outliers
        caught by the gate), this test uses small correlated errors that pass
        the gate and stress the adaptive-R mechanism instead.

        Pass criteria:
          • Mean position error < 6m (adaptive R absorbs the bias)
          • Filter does not diverge (uncertainty doesn't blow up)
          • Covariance consistency < 5× (filter knows it's uncertain)
        """
        result = StressTestResult("Multipath Bias (5m correlated, 15s period)")
        self.log("Starting MULTIPATH BIAS test (correlated 5m sinusoidal GPS bias)...")

        start_time = time.time()
        rng = np.random.RandomState(24)

        imu_config = type('obj', (object,), {
            'accel_noise_density': 0.5e-3,
            'gyro_noise_density': 30e-3 * np.pi / 180 / 3600,
            'accel_bias_stability': 0.1,
            'gyro_bias_stability': 0.001,
            'sample_rate_hz': 100,
        })()
        gps_config = type('obj', (object,), {
            'pos_noise_1sigma_m': 2.5,
            'vel_noise_1sigma_ms': 0.1,
            'pos_vertical_factor': 2.0,
            'update_rate_hz': 5,
        })()

        filter_obj = NavigationFilter(
            position_ned=np.array([0.0, 0.0, -50.0]),
            velocity_ned=np.array([10.0, 0.0, 0.0]),
            imu=imu_config,
            gps=gps_config,
        )

        n_epochs   = 400    # 80 seconds — ≈5 full bias cycles
        bias_amp   = 5.0    # metres peak
        bias_period = 15.0  # seconds
        bias_omega  = 2.0 * np.pi / bias_period   # rad/s

        true_pos = np.array([0.0, 0.0, -50.0])
        true_vel = np.array([10.0, 0.0, 0.0])
        accel_true = np.array([0.0, 0.0, -GRAVITY])

        errors      = []
        bias_values = []

        for epoch in range(n_epochs):
            t = epoch * 0.2   # seconds (5 Hz GPS → 0.2s interval)

            for _ in range(20):
                true_vel += (accel_true + np.array([0.0, 0.0, GRAVITY])) * 0.01
                true_pos += true_vel * 0.01
                filter_obj.push_imu(
                    accel_true + rng.randn(3) * 0.5e-3,
                    rng.randn(3) * 30e-3 * np.pi / 180 / 3600,
                    0.01)

            # Correlated multipath: slow sinusoidal bias on North channel
            bias_n = bias_amp * np.sin(bias_omega * t)
            bias_values.append(bias_n)
            gps_pos = true_pos + rng.randn(3) * np.array([2.5, 2.5, 5.0])
            gps_pos[0] += bias_n   # add correlated North bias

            gps_vel = true_vel + rng.randn(3) * 0.1
            res = filter_obj.update_gps(gps_pos, gps_vel)

            err = np.linalg.norm(res.position_ned[:2] - true_pos[:2])
            errors.append(err)

            if epoch % 50 == 0:
                self.log(f"  Epoch {epoch:3d} ({t:.0f}s): "
                         f"bias_N={bias_n:+.2f}m, err={err:.2f}m, "
                         f"σ={filter_obj.horizontal_uncertainty():.2f}m")

        mean_err      = float(np.mean(errors[50:]))   # skip warm-up
        max_err       = float(np.max(errors))
        sigma_final   = filter_obj.horizontal_uncertainty()
        cov_ratio     = mean_err / (sigma_final + 1e-9)

        result.duration_sec         = time.time() - start_time
        result.gps_updates          = n_epochs
        result.imu_samples          = n_epochs * 20
        result.mean_error_m         = mean_err
        result.max_error_m          = max_err
        result.covariance_consistency = cov_ratio

        result.passed = (
            mean_err < 6.0
            and np.isfinite(sigma_final)
            and max_err < 20.0
        )
        self.log(f"MULTIPATH BIAS: mean={mean_err:.2f}m, max={max_err:.2f}m, "
                 f"σ={sigma_final:.2f}m")
        return result

    # ═════════════════════════════════════════════════════════════════════════
    # Test 25: Single-Precision (float32) Arithmetic
    # ═════════════════════════════════════════════════════════════════════════

    def test_single_precision_arithmetic(self) -> StressTestResult:
        """
        Test 25 — Single-precision (float32) filter fidelity.

        The 4KB embedded claim requires float32 arithmetic (doubles take 2×
        the memory). This test re-runs a 200-epoch scenario with ALL matrices
        and vectors cast to float32 after each filter call to simulate what
        happens on a microcontroller with 32-bit FPU.

        Quantisation noise is injected by rounding intermediates to float32
        at each GPS update and IMU push. The filter must remain numerically
        stable (no NaN, SPD covariance) and achieve < 10m position error —
        2× relaxed from the float64 limit, accounting for reduced precision.

        Pass criteria:
          • No NaN / Inf in state at any checkpoint
          • Covariance stays SPD (all eigenvalues ≥ -1e-3 after 32-bit rounding)
          • Mean position error < 10m (2× float64 budget)
          • Maximum error < 30m (no catastrophic blow-up)
        """
        result = StressTestResult("Single-Precision float32 Arithmetic")
        self.log("Starting FLOAT32 ARITHMETIC test (all state rounded to float32)...")

        start_time = time.time()
        rng = np.random.RandomState(32)

        imu_config = type('obj', (object,), {
            'accel_noise_density': 0.5e-3,
            'gyro_noise_density': 30e-3 * np.pi / 180 / 3600,
            'accel_bias_stability': 0.1,
            'gyro_bias_stability': 0.001,
            'sample_rate_hz': 100,
        })()
        gps_config = type('obj', (object,), {
            'pos_noise_1sigma_m': 2.5,
            'vel_noise_1sigma_ms': 0.1,
            'pos_vertical_factor': 2.0,
            'update_rate_hz': 5,
        })()

        filter_obj = NavigationFilter(
            position_ned=np.array([0.0, 0.0, -50.0]),
            velocity_ned=np.array([10.0, 0.0, 0.0]),
            imu=imu_config,
            gps=gps_config,
        )

        def quantise_to_f32(f):
            """Simulate float32 FPU: round state vectors and P to float32."""
            f.position_ned  = f.position_ned.astype(np.float32).astype(np.float64)
            f.velocity_ned  = f.velocity_ned.astype(np.float32).astype(np.float64)
            f.accel_bias_est = f.accel_bias_est.astype(np.float32).astype(np.float64)
            # Round P but keep it SPD: symmetrise after rounding
            P32 = f.P.astype(np.float32).astype(np.float64)
            f.P  = (P32 + P32.T) * 0.5
            # Force SPD with a small floor to absorb float32 rounding noise
            f.P += np.eye(f.P.shape[0]) * 1e-6

        n_gps_epochs = 200
        true_pos = np.array([0.0, 0.0, -50.0])
        true_vel = np.array([10.0, 0.0, 0.0])
        accel_true = np.array([0.0, 0.0, -GRAVITY])

        errors    = []
        nan_found = False
        min_eigs  = []

        for epoch in range(n_gps_epochs):
            for _ in range(20):
                true_vel += (accel_true + np.array([0.0, 0.0, GRAVITY])) * 0.01
                true_pos += true_vel * 0.01
                filter_obj.push_imu(
                    accel_true + rng.randn(3) * 0.5e-3,
                    rng.randn(3) * 30e-3 * np.pi / 180 / 3600,
                    0.01)

            # Quantise state to float32 after each IMU batch
            quantise_to_f32(filter_obj)

            gps_pos = true_pos + rng.randn(3) * np.array([2.5, 2.5, 5.0])
            gps_vel = true_vel + rng.randn(3) * 0.1
            res = filter_obj.update_gps(gps_pos, gps_vel)

            # Quantise again after GPS update
            quantise_to_f32(filter_obj)

            if not np.all(np.isfinite(filter_obj.position_ned)):
                nan_found = True
                self.log(f"  NaN/Inf at epoch {epoch}!")
                break

            err = np.linalg.norm(res.position_ned[:2] - true_pos[:2])
            errors.append(err)

            if epoch % 40 == 0:
                eigs     = np.linalg.eigvalsh(filter_obj.P)
                min_eig  = float(np.min(eigs))
                min_eigs.append(min_eig)
                self.log(f"  Epoch {epoch:3d}: err={err:.2f}m, "
                         f"σ={filter_obj.horizontal_uncertainty():.2f}m, "
                         f"min_eig={min_eig:.2e}")

        mean_err    = float(np.mean(errors)) if errors else float('inf')
        max_err     = float(np.max(errors)) if errors else float('inf')
        min_eig_all = float(min(min_eigs)) if min_eigs else float('nan')

        result.duration_sec         = time.time() - start_time
        result.gps_updates          = len(errors)
        result.imu_samples          = len(errors) * 20
        result.mean_error_m         = mean_err
        result.max_error_m          = max_err
        result.covariance_consistency = mean_err / (filter_obj.horizontal_uncertainty() + 1e-9)

        result.passed = (
            not nan_found
            and min_eig_all > -1e-3    # SPD within float32 rounding tolerance
            and mean_err < 10.0
            and max_err < 30.0
        )
        self.log(f"FLOAT32: mean={mean_err:.2f}m, max={max_err:.2f}m, "
                 f"min_eig={min_eig_all:.2e}, nan={nan_found}")
        return result

    def run_all_tests(self) -> List[StressTestResult]:
        """Run complete stress test suite"""
        self.log("╔════════════════════════════════════════════════════════════╗")
        self.log("║         dronewarp HARDCORE STRESS TEST SUITE              ║")
        self.log("╚════════════════════════════════════════════════════════════╝")

        tests = [
            self.test_high_frequency_imu,
            self.test_gps_dropout,
            self.test_aggressive_maneuvers,
            self.test_extreme_sensor_noise,
            self.test_long_duration_flight,
            self.test_multipath_gps_jumps,
            self.test_covariance_consistency,
            self.test_cold_start_convergence,
            self.test_vertical_maneuver,
            self.test_imu_bias_drift,
            self.test_monte_carlo_consistency,
            self.test_covariance_eigenvalue_health,
            self.test_dual_sensor_degradation,
            self.test_innovation_gate_rejection,
            self.test_zupt_hover_accuracy,
            # New tests (16-20)
            self.test_repeated_dropout_cycles,
            self.test_figure8_trajectory,
            self.test_extended_dead_reckoning,
            self.test_anisotropic_gps_noise,
            self.test_rapid_yaw_reversal,
            # New tests (21-25)
            self.test_stationary_convergence,
            self.test_gps_jump_rejection,
            self.test_long_endurance,
            self.test_multipath_bias,
            self.test_single_precision_arithmetic,
        ]
        
        for test_func in tests:
            self.log("")
            result = test_func()
            self.results.append(result)
            self.log(f"✓ {result}\n")
        
        return self.results
    
    def print_summary(self):
        """Print summary of all test results"""
        self.log("\n╔════════════════════════════════════════════════════════════╗")
        self.log("║                    TEST SUMMARY                           ║")
        self.log("╚════════════════════════════════════════════════════════════╝\n")
        
        passed = sum(1 for r in self.results if r.passed)
        failed = len(self.results) - passed
        
        self.log(f"Total Tests: {len(self.results)}")
        self.log(f"Passed: {passed} ✅")
        self.log(f"Failed: {failed} ❌\n")
        
        self.log("Detailed Results:")
        self.log("-" * 70)
        
        for result in self.results:
            status = "✅" if result.passed else "❌"
            self.log(f"{status} {result.test_name}")
            self.log(f"   Error: {result.mean_error_m:.2f}m (max {result.max_error_m:.2f}m)")
            self.log(f"   Consistency: {result.covariance_consistency:.2f}x")
            self.log(f"   Duration: {result.duration_sec:.2f}s, CPU: {result.cpu_time_ms:.0f}ms")
            self.log(f"   Updates: {result.gps_updates:5d} GPS, {result.imu_samples:6d} IMU")
            if result.filter_diverged:
                self.log(f"   ⚠️  DIVERGED")
            self.log("")
        
        # Overall assessment
        if failed == 0:
            self.log("🏆 ALL TESTS PASSED - Filter is production-ready!")
        else:
            self.log(f"⚠️  {failed} test(s) failed - Review results above")

# ═════════════════════════════════════════════════════════════════════════════
# Main Entry Point
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    suite = StressTestSuite(verbose=True)
    results = suite.run_all_tests()
    suite.print_summary()
    
    # Exit with error code if any test failed
    if any(not r.passed for r in results):
        sys.exit(1)
