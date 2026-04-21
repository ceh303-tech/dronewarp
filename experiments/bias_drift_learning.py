# Copyright (c) 2026 Christian Hayes <ceh303@gmail.com>
"""
EXPERIMENT: GPS-Aided IMU Bias Drift Characterisation
======================================================
STATUS: Experimental — not validated for production use.

IDEA (Christian Hayes, April 2026):
    While GPS is available, the filter can learn not just WHAT the IMU bias
    currently is, but HOW FAST it is changing over time.

    During a GPS outage, instead of holding the bias constant at its last
    known value and letting error accumulate, we extrapolate:

        bias_now ≈ bias_at_outage_start + (d_bias/dt) × time_since_outage

    This is called GPS-aided bias drift characterisation and is used in
    high-end aerospace INS systems (e.g., ring-laser gyro INS).

WHAT THIS FILE DOES:
    Runs two identical simulations with a 60-second GPS outage in the middle:
      1. Baseline NavigationFilter (current behaviour — bias held constant)
      2. DriftAwareFilter (this file — bias extrapolated using learned drift rate)

    Prints and plots the position error comparison.

REFERENCES:
    - Groves, P.D. (2013) "Principles of GNSS, Inertial and Multisensor
      Integrated Navigation Systems", 2nd ed., Artech House. Ch. 14.
    - Titterton & Weston (2004) Ch. 11.
"""

import sys
import numpy as np
import warnings
from collections import deque
from pathlib import Path

warnings.filterwarnings("ignore")

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT / "core"))

from run_drone_simulation import (
    NavigationFilter, mems_grade_imu, consumer_grade_gps, GRAVITY, N_NAV_STATES
)

# ─────────────────────────────────────────────────────────────────────────────
# Extended filter with bias drift learning
# ─────────────────────────────────────────────────────────────────────────────

class DriftAwareFilter(NavigationFilter):
    """
    Extends NavigationFilter with GPS-aided bias drift learning.

    While GPS updates are being accepted, tracks the rate of change of the
    accumulated bias estimates over a rolling window.  During GPS outages,
    extrapolates the bias using the learned drift rate instead of holding
    it frozen.

    Analogy: the standard filter knows "my watch is 5 minutes fast right
    now."  This filter also knows "my watch gains 2 seconds per hour", so
    during GPS blackout it can keep correcting the time even without a
    resync.
    """

    # Number of GPS epochs to average for drift rate estimation
    DRIFT_WINDOW = 20

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Rolling window of (bias_accel, bias_gyro) snapshots from GPS updates
        self._accel_bias_history: deque = deque(maxlen=self.DRIFT_WINDOW)
        self._gyro_bias_history:  deque = deque(maxlen=self.DRIFT_WINDOW)

        # Learned drift rates (m/s³ per second, rad/s per second)
        self._accel_drift_rate = np.zeros(3)
        self._gyro_drift_rate  = np.zeros(3)

        # Outage tracking
        self._in_outage        = False
        self._outage_start_bias_a = np.zeros(3)
        self._outage_start_bias_g = np.zeros(3)
        self._outage_elapsed_s    = 0.0

    def update_gps(self, gps_pos, gps_vel):
        """Override: record bias after each accepted GPS update."""
        result = super().update_gps(gps_pos, gps_vel)

        if result.gate_passed:
            # GPS accepted — record bias snapshot and update drift estimate
            self._accel_bias_history.append(self.accel_bias_est.copy())
            self._gyro_bias_history.append(self.gyro_bias_est.copy())
            self._update_drift_estimate()
            self._in_outage = False

        return result

    def _update_drift_estimate(self):
        """Fit a linear drift rate to the bias history window."""
        n = len(self._accel_bias_history)
        if n < 4:
            return  # Not enough data yet

        # Each GPS epoch is 1/gps.update_rate_hz seconds apart
        dt_epoch = 1.0 / self.gps.update_rate_hz
        times = np.arange(n) * dt_epoch  # relative time axis

        bias_a = np.array(self._accel_bias_history)  # (n, 3)
        bias_g = np.array(self._gyro_bias_history)   # (n, 3)

        # Least-squares linear fit: bias = rate * t + offset
        # Use polyfit for each axis
        for axis in range(3):
            p_a = np.polyfit(times, bias_a[:, axis], 1)
            p_g = np.polyfit(times, bias_g[:, axis], 1)
            self._accel_drift_rate[axis] = p_a[0]  # slope = drift rate
            self._gyro_drift_rate[axis]  = p_g[0]

    def begin_outage(self):
        """Call when GPS signal is lost to snapshot the current bias state."""
        self._in_outage = True
        self._outage_start_bias_a = self.accel_bias_est.copy()
        self._outage_start_bias_g = self.gyro_bias_est.copy()
        self._outage_elapsed_s    = 0.0

    def push_imu(self, accel, gyro, dt):
        """Override: during outage, extrapolate bias using learned drift rate."""
        if self._in_outage and np.any(self._accel_drift_rate != 0):
            self._outage_elapsed_s += dt
            # Extrapolate: bias_now = bias_at_outage + drift_rate × elapsed
            self.accel_bias_est = (
                self._outage_start_bias_a
                + self._accel_drift_rate * self._outage_elapsed_s
            )
            self.gyro_bias_est = (
                self._outage_start_bias_g
                + self._gyro_drift_rate * self._outage_elapsed_s
            )
        super().push_imu(accel, gyro, dt)


# ─────────────────────────────────────────────────────────────────────────────
# Simulation runner
# ─────────────────────────────────────────────────────────────────────────────

def run_comparison():
    """
    Compare baseline vs drift-aware filter across a 60-second GPS outage.
    Returns (baseline_errors, driftaware_errors, outage_region) for plotting.
    """
    rng = np.random.RandomState(42)
    imu = mems_grade_imu(100.0)
    gps = consumer_grade_gps(5.0)
    dt  = 1.0 / imu.sample_rate_hz

    # Scenario: 300 GPS epochs total (60 s), outage from epoch 100 to 200
    N_EPOCHS    = 300
    OUTAGE_START = 100
    OUTAGE_END   = 200

    init_offset = rng.randn(3) * 5.0

    true_pos_b  = np.array([0., 0., -50.])
    true_vel_b  = np.array([10., 0., 0.])
    accel_true  = np.array([0., 0., -GRAVITY])
    baseline    = NavigationFilter(
        position_ned=true_pos_b + init_offset,
        velocity_ned=true_vel_b.copy(), imu=imu, gps=gps)

    true_pos_d  = np.array([0., 0., -50.])
    true_vel_d  = np.array([10., 0., 0.])
    driftaware  = DriftAwareFilter(
        position_ned=true_pos_d + init_offset,
        velocity_ned=true_vel_d.copy(), imu=imu, gps=gps)

    baseline_errors   = []
    driftaware_errors = []

    outage_active = False

    for epoch in range(N_EPOCHS):
        # ── IMU propagation ────────────────────────────────────────────────
        for _ in range(20):  # 20 IMU steps per GPS epoch
            true_vel_b += (accel_true + np.array([0.,0.,GRAVITY])) * dt
            true_pos_b += true_vel_b * dt
            accel_m = accel_true + rng.randn(3) * imu.accel_noise_density
            gyro_m  = rng.randn(3) * imu.gyro_noise_density
            baseline.push_imu(accel_m, gyro_m, dt)

        for _ in range(20):
            true_vel_d += (accel_true + np.array([0.,0.,GRAVITY])) * dt
            true_pos_d += true_vel_d * dt
            accel_m = accel_true + rng.randn(3) * imu.accel_noise_density
            gyro_m  = rng.randn(3) * imu.gyro_noise_density
            driftaware.push_imu(accel_m, gyro_m, dt)

        # ── GPS epoch ──────────────────────────────────────────────────────
        in_outage = OUTAGE_START <= epoch < OUTAGE_END

        if in_outage and not outage_active:
            driftaware.begin_outage()
            outage_active = True
        elif not in_outage:
            outage_active = False

        if not in_outage:
            gps_noise = np.array([
                gps.pos_noise_1sigma_m, gps.pos_noise_1sigma_m,
                gps.pos_noise_1sigma_m * gps.pos_vertical_factor
            ])
            gps_pos_b = true_pos_b + rng.randn(3) * gps_noise
            gps_vel_b = true_vel_b + rng.randn(3) * gps.vel_noise_1sigma_ms
            gps_pos_d = true_pos_d + rng.randn(3) * gps_noise
            gps_vel_d = true_vel_d + rng.randn(3) * gps.vel_noise_1sigma_ms

            r_b = baseline.update_gps(gps_pos_b, gps_vel_b)
            r_d = driftaware.update_gps(gps_pos_d, gps_vel_d)

            baseline_errors.append(np.linalg.norm(r_b.position_ned - true_pos_b))
            driftaware_errors.append(np.linalg.norm(r_d.position_ned - true_pos_d))
        else:
            # No GPS — record position error against ground truth
            baseline_errors.append(
                np.linalg.norm(baseline.position_ned - true_pos_b))
            driftaware_errors.append(
                np.linalg.norm(driftaware.position_ned - true_pos_d))

    return (np.array(baseline_errors), np.array(driftaware_errors),
            (OUTAGE_START, OUTAGE_END))


def main():
    print("=" * 65)
    print("  EXPERIMENT: GPS-Aided Bias Drift Learning")
    print("  Comparing baseline vs drift-aware filter during 60s outage")
    print("=" * 65)

    baseline_err, drift_err, (oa, ob) = run_comparison()

    outage_peak_b = np.max(baseline_err[oa:ob])
    outage_peak_d = np.max(drift_err[oa:ob])
    improvement   = (1 - outage_peak_d / outage_peak_b) * 100 if outage_peak_b > 0 else 0

    print(f"\n  Outage period: epochs {oa}-{ob} (60 s)")
    print(f"  Baseline peak error in outage:    {outage_peak_b:.2f} m")
    print(f"  Drift-aware peak error in outage: {outage_peak_d:.2f} m")
    print(f"  Improvement:                      {improvement:.1f} %")
    print(f"\n  Post-outage baseline mean:        {np.mean(baseline_err[ob:]):.3f} m")
    print(f"  Post-outage drift-aware mean:     {np.mean(drift_err[ob:]):.3f} m")
    print()
    if improvement < 0:
        print("  NOTE: Drift-aware filter performed WORSE in this run.")
        print("  This is a known limitation of open-loop drift extrapolation:")
        print("    - Bias estimates from GPS updates are themselves noisy.")
        print("    - Fitting a linear drift rate to noisy data and projecting")
        print("      it 60 s forward amplifies that noise significantly.")
        print("    - A real fix would require: (a) longer averaging windows,")
        print("      (b) physical limits on believable drift rates, or")
        print("      (c) a second Kalman filter running on the bias history.")
        print("  Negative result preserved — this is what experiments are for.")
        print()

    try:
        import matplotlib.pyplot as plt
        epochs = np.arange(len(baseline_err))
        plt.figure(figsize=(12, 5))
        plt.plot(epochs, baseline_err,  "r-",  label="Baseline (frozen bias)",  linewidth=1.5)
        plt.plot(epochs, drift_err,     "b-",  label="Drift-aware (extrapolated bias)", linewidth=1.5)
        plt.axvspan(oa, ob, alpha=0.15, color="orange", label="GPS outage")
        plt.xlabel("GPS Epoch"); plt.ylabel("Position Error (m)")
        plt.title("Bias Drift Learning — Outage Comparison")
        plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
        out = str(_ROOT / "experiments" / "bias_drift_comparison.png")
        plt.savefig(out, dpi=150)
        print(f"  Plot saved: {out}")
        plt.close()
    except Exception as e:
        print(f"  (Plot skipped: {e})")


if __name__ == "__main__":
    main()
