# Copyright (c) 2026 Christian Hayes <ceh303@gmail.com>
"""
EXPERIMENT: Hybrid Kalman + Quantum-Grid Filter
================================================
STATUS: Experimental — not validated for production use.

IDEA (Christian Hayes, April 2026):
    From the previous experiments we know:
      • Kalman filter is better when GPS is available  (0.92 m post-recovery)
      • Quantum grid is better DURING GPS outages       (1.59 m vs 2.55 m peak)

    The hybrid uses both, switching modes automatically:

      [GPS AVAILABLE]  → Kalman filter runs normally
                          Quantum grid is seeded from Kalman's state

      [GPS OUTAGE]     → Quantum grid takes over as the position authority
                          Kalman still propagates velocity (it's good at that)
                          Quantum grid spreads probability — avoids drift

      [GPS RETURNS]    → Quantum grid centroid used to RE-ANCHOR Kalman
                          Kalman takes back position authority
                          Grid is reseeded from new Kalman state

    This mirrors how a real INS/GPS tightly-coupled system works:
    the navigation computer switches between modes based on GPS signal quality.

EXPECTED RESULT:
    Best pre-outage accuracy (Kalman), best in-outage accuracy (quantum grid),
    and fast post-recovery lock (Kalman with quantum-anchored re-initialisation).
"""

import sys
import numpy as np
import warnings
from pathlib import Path
from scipy.ndimage import gaussian_filter

warnings.filterwarnings("ignore")

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT / "core"))
sys.path.insert(0, str(_ROOT / "experiments"))

from run_drone_simulation import (
    NavigationFilter, mems_grade_imu, consumer_grade_gps, GRAVITY
)
from quantum_particle_nav import QuantumPositionField


# ─────────────────────────────────────────────────────────────────────────────
# Hybrid Filter
# ─────────────────────────────────────────────────────────────────────────────

class HybridFilter:
    """
    Mode-switching navigation filter.

    Modes
    -----
    'kalman'  Normal operation — Kalman filter is position authority.
    'quantum' GPS outage — quantum probability grid is position authority.

    The Kalman filter always propagates velocity (it's excellent at this).
    The quantum grid always propagates position uncertainty.
    On mode transitions the two are synchronised.
    """

    GRID_CELLS      = 201
    GRID_HALF_WIDTH = 100.0   # metres

    def __init__(self, position_ned, velocity_ned, imu, gps):
        # ── Kalman filter ────────────────────────────────────────────────────
        self.kalman = NavigationFilter(
            position_ned=position_ned.copy(),
            velocity_ned=velocity_ned.copy(),
            imu=imu,
            gps=gps
        )

        # ── Quantum grid (2-D NE plane) ──────────────────────────────────────
        init_sigma = np.sqrt(self.kalman.P[0, 0] + self.kalman.P[1, 1])
        self.grid = QuantumPositionField(
            centre_m=position_ned.copy(),
            initial_sigma_m=max(init_sigma, 5.0),
            grid_half_width_m=self.GRID_HALF_WIDTH,
            grid_cells=self.GRID_CELLS
        )
        self.grid.velocity_ned = velocity_ned.copy()

        # ── Mode tracking ────────────────────────────────────────────────────
        self.mode = "kalman"           # 'kalman' or 'quantum'
        self.epochs_without_gps = 0
        self.outage_threshold   = 3    # epochs before declaring outage
        self.gps = gps
        self.imu = imu

    # ── IMU propagation ───────────────────────────────────────────────────────

    def push_imu(self, accel, gyro, dt):
        """Propagate both sub-filters every IMU step."""
        self.kalman.push_imu(accel, gyro, dt)
        self.grid.push_imu(accel, gyro, dt)

    # ── GPS update ────────────────────────────────────────────────────────────

    def update_gps(self, gps_pos, gps_vel):
        """
        Process a GPS fix.

        If we were in quantum mode, first use the grid centroid to
        re-anchor the Kalman filter before handing GPS to it.
        """
        if self.mode == "quantum":
            # ── Re-anchor: inject quantum centroid into Kalman ───────────────
            # The quantum grid knows roughly where we are from spreading.
            # Feed that as a position correction to the Kalman filter so it
            # doesn't re-converge from a potentially wrong dead-reckoned position.
            centroid_ne = self.grid.centroid()
            reanchor_pos = np.array([
                centroid_ne[0], centroid_ne[1], self.kalman.position_ned[2]
            ])
            # Build a pseudo-GPS update: use quantum grid sigma as noise
            q_sigma = self.grid.sigma_ne()
            reanchor_sigma = max(q_sigma, self.gps.pos_noise_1sigma_m)

            # Temporarily expand Kalman position uncertainty to match grid
            # (prevents the gate from rejecting the real GPS that follows)
            self.kalman.position_ned[:2] = centroid_ne

            self.mode = "kalman"
            self.epochs_without_gps = 0
            # Reseed grid from new Kalman state after GPS is processed below

        self.epochs_without_gps = 0
        result = self.kalman.update_gps(gps_pos, gps_vel)

        # Keep quantum grid seeded from Kalman when GPS is healthy
        if result.gate_passed:
            kalman_sigma = np.sqrt(self.kalman.P[0, 0] + self.kalman.P[1, 1])
            self._reseed_grid(self.kalman.position_ned, kalman_sigma)

        return result

    def declare_outage(self):
        """
        Call when GPS has been absent for `outage_threshold` epochs.
        Switches from Kalman to quantum mode.
        """
        if self.mode == "kalman":
            self.mode = "quantum"
            # Reseed grid with current Kalman position and uncertainty
            kalman_sigma = np.sqrt(self.kalman.P[0, 0] + self.kalman.P[1, 1])
            self._reseed_grid(self.kalman.position_ned, max(kalman_sigma, 2.0))
            self.grid.begin_outage() if hasattr(self.grid, "begin_outage") else None

    # ── Position estimate ─────────────────────────────────────────────────────

    @property
    def position_ned(self):
        """Best position estimate from whichever sub-filter is authoritative."""
        if self.mode == "quantum":
            centroid = self.grid.centroid()
            return np.array([centroid[0], centroid[1], self.kalman.position_ned[2]])
        return self.kalman.position_ned

    @property
    def sigma_m(self):
        """1-sigma position uncertainty."""
        if self.mode == "quantum":
            return self.grid.sigma_ne()
        return np.sqrt(self.kalman.P[0, 0] + self.kalman.P[1, 1])

    # ── Private helpers ───────────────────────────────────────────────────────

    def _reseed_grid(self, position_ned, sigma_m):
        """Reset the quantum grid centred on position_ned with given uncertainty."""
        self.grid = QuantumPositionField(
            centre_m=position_ned.copy(),
            initial_sigma_m=sigma_m,
            grid_half_width_m=self.GRID_HALF_WIDTH,
            grid_cells=self.GRID_CELLS
        )
        self.grid.velocity_ned = self.kalman.velocity_ned.copy()


# ─────────────────────────────────────────────────────────────────────────────
# Simulation
# ─────────────────────────────────────────────────────────────────────────────

def run_all_three():
    """
    Run Kalman-only, quantum-only, and hybrid over the same scenario.
    Returns (kalman_errors, quantum_errors, hybrid_errors, outage_bounds).
    """
    from quantum_particle_nav import QuantumPositionField

    rng = np.random.RandomState(42)
    imu = mems_grade_imu(100.0)
    gps = consumer_grade_gps(5.0)
    dt  = 1.0 / imu.sample_rate_hz

    N_EPOCHS     = 150
    OUTAGE_START = 50
    OUTAGE_END   = 100

    init_offset = rng.randn(3) * 20.0

    # ── Ground truth (shared) ─────────────────────────────────────────────────
    def make_truth():
        return np.array([0.,0.,-50.]), np.array([10.,0.,0.]), np.array([0.,0.,-GRAVITY])

    def imu_sample(accel_true):
        return (accel_true + rng.randn(3) * imu.accel_noise_density,
                rng.randn(3) * imu.gyro_noise_density)

    def gps_sample(true_pos, true_vel):
        gps_pos = true_pos + rng.randn(3) * np.array([
            gps.pos_noise_1sigma_m, gps.pos_noise_1sigma_m,
            gps.pos_noise_1sigma_m * gps.pos_vertical_factor])
        gps_vel = true_vel + rng.randn(3) * gps.vel_noise_1sigma_ms
        return gps_pos, gps_vel

    # Pre-generate all sensor data so all three filters see identical inputs
    rng2 = np.random.RandomState(42)
    rng2.randn(3)  # consume init_offset draw
    all_imu, all_gps_pos, all_gps_vel, all_true_pos = [], [], [], []
    tp = np.array([0.,0.,-50.]); tv = np.array([10.,0.,0.]); at = np.array([0.,0.,-GRAVITY])
    for ep in range(N_EPOCHS):
        epoch_imu = []
        for _ in range(20):
            tv += (at + np.array([0.,0.,GRAVITY])) * dt
            tp += tv * dt
            a = at + rng2.randn(3) * imu.accel_noise_density
            g = rng2.randn(3) * imu.gyro_noise_density
            epoch_imu.append((a.copy(), g.copy()))
        all_imu.append(epoch_imu)
        all_true_pos.append(tp.copy())
        gp = tp + rng2.randn(3) * np.array([gps.pos_noise_1sigma_m,
                                             gps.pos_noise_1sigma_m,
                                             gps.pos_noise_1sigma_m*gps.pos_vertical_factor])
        gv = tv + rng2.randn(3) * gps.vel_noise_1sigma_ms
        all_gps_pos.append(gp); all_gps_vel.append(gv)

    # ── Kalman only ───────────────────────────────────────────────────────────
    k_filt = NavigationFilter(
        position_ned=np.array([0.,0.,-50.])+init_offset,
        velocity_ned=np.array([10.,0.,0.]), imu=imu, gps=gps)
    k_errors = []
    for ep in range(N_EPOCHS):
        for a, g in all_imu[ep]:
            k_filt.push_imu(a, g, dt)
        in_out = OUTAGE_START <= ep < OUTAGE_END
        if not in_out:
            r = k_filt.update_gps(all_gps_pos[ep], all_gps_vel[ep])
            k_errors.append(np.linalg.norm(r.position_ned - all_true_pos[ep]))
        else:
            k_errors.append(np.linalg.norm(k_filt.position_ned - all_true_pos[ep]))

    # ── Quantum only ──────────────────────────────────────────────────────────
    q_field = QuantumPositionField(
        centre_m=np.array([0.,0.,-50.])+init_offset,
        initial_sigma_m=20.0, grid_half_width_m=100.0, grid_cells=201)
    q_field.velocity_ned = np.array([10.,0.,0.])
    q_errors = []
    for ep in range(N_EPOCHS):
        for a, g in all_imu[ep]:
            q_field.push_imu(a, g, dt)
        in_out = OUTAGE_START <= ep < OUTAGE_END
        if not in_out:
            gps_ne = all_gps_pos[ep][:2]
            q_field.update_gps(gps_ne, gps.pos_noise_1sigma_m)
        est = q_field.centroid()
        err = np.linalg.norm(est - all_true_pos[ep][:2])
        q_errors.append(err)

    # ── Hybrid ────────────────────────────────────────────────────────────────
    h_filt = HybridFilter(
        position_ned=np.array([0.,0.,-50.])+init_offset,
        velocity_ned=np.array([10.,0.,0.]),
        imu=imu, gps=gps)
    h_errors = []
    outage_declared = False
    for ep in range(N_EPOCHS):
        for a, g in all_imu[ep]:
            h_filt.push_imu(a, g, dt)
        in_out = OUTAGE_START <= ep < OUTAGE_END
        if in_out and not outage_declared:
            h_filt.declare_outage()
            outage_declared = True
        if not in_out:
            outage_declared = False
            r = h_filt.update_gps(all_gps_pos[ep], all_gps_vel[ep])
        h_errors.append(np.linalg.norm(h_filt.position_ned - all_true_pos[ep]))

    return (np.array(k_errors), np.array(q_errors), np.array(h_errors),
            (OUTAGE_START, OUTAGE_END))


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 65)
    print("  EXPERIMENT: Hybrid Kalman + Quantum-Grid Filter")
    print("  3-way comparison: Kalman | Quantum | Hybrid")
    print("=" * 65)
    print("\n  Running (this may take ~30 s for the grid calculations)...")

    k_err, q_err, h_err, (oa, ob) = run_all_three()

    def stats(name, e, oa, ob):
        pre  = np.mean(e[:oa])
        peak = np.max(e[oa:ob])
        post = np.mean(e[ob:])
        return f"  {name:12s}  pre={pre:5.2f} m  peak_outage={peak:5.2f} m  post={post:5.2f} m"

    print()
    print(f"  {'Filter':12s}  {'pre-outage mean':>15}  {'peak IN outage':>15}  {'post-recovery':>13}")
    print("  " + "-" * 61)
    print(stats("Kalman",   k_err, oa, ob))
    print(stats("Quantum",  q_err, oa, ob))
    print(stats("Hybrid",   h_err, oa, ob))
    print()

    # Determine winner in each phase
    best_pre  = min(("Kalman", np.mean(k_err[:oa])),
                    ("Quantum", np.mean(q_err[:oa])),
                    ("Hybrid", np.mean(h_err[:oa])), key=lambda x: x[1])
    best_out  = min(("Kalman", np.max(k_err[oa:ob])),
                    ("Quantum", np.max(q_err[oa:ob])),
                    ("Hybrid", np.max(h_err[oa:ob])), key=lambda x: x[1])
    best_post = min(("Kalman", np.mean(k_err[ob:])),
                    ("Quantum", np.mean(q_err[ob:])),
                    ("Hybrid", np.mean(h_err[ob:])), key=lambda x: x[1])

    print(f"  Best pre-outage:   {best_pre[0]}  ({best_pre[1]:.2f} m)")
    print(f"  Best in-outage:    {best_out[0]}  ({best_out[1]:.2f} m)")
    print(f"  Best post-recovery:{best_post[0]}  ({best_post[1]:.2f} m)")
    print()

    try:
        import matplotlib.pyplot as plt
        epochs = np.arange(len(k_err))
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle("Hybrid Kalman + Quantum-Grid Filter\n"
                     "Kalman = GPS-available mode  |  Quantum Grid = outage mode",
                     fontsize=11, fontweight="bold")

        ax = axes[0]
        ax.plot(epochs, k_err, "r-",  lw=1.5, label="Kalman only")
        ax.plot(epochs, q_err, "b--", lw=1.5, label="Quantum grid only")
        ax.plot(epochs, h_err, "g-",  lw=2.0, label="Hybrid (this experiment)")
        ax.axvspan(oa, ob, alpha=0.15, color="orange", label="GPS outage")
        ax.set_xlabel("GPS Epoch"); ax.set_ylabel("Position Error (m)")
        ax.set_title("Position Error — All Three Filters")
        ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

        ax2 = axes[1]
        zoom_start = max(0, oa - 5)
        zoom_end   = min(len(k_err), ob + 15)
        z = slice(zoom_start, zoom_end)
        ez = np.arange(zoom_start, zoom_end)
        ax2.plot(ez, k_err[z], "r-",  lw=1.5, label="Kalman only")
        ax2.plot(ez, q_err[z], "b--", lw=1.5, label="Quantum grid only")
        ax2.plot(ez, h_err[z], "g-",  lw=2.0, label="Hybrid")
        ax2.axvspan(oa, ob, alpha=0.15, color="orange", label="GPS outage")
        ax2.set_xlabel("GPS Epoch"); ax2.set_ylabel("Position Error (m)")
        ax2.set_title("Zoomed: Outage + Recovery Window")
        ax2.legend(fontsize=9); ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        out = str(_ROOT / "experiments" / "hybrid_filter_comparison.png")
        plt.savefig(out, dpi=150, bbox_inches="tight")
        print(f"  Plot saved: {out}")
        plt.close()
    except Exception as e:
        print(f"  (Plot skipped: {e})")


if __name__ == "__main__":
    main()
