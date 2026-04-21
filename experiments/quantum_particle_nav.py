# Copyright (c) 2026 Christian Hayes <ceh303@gmail.com>
"""
EXPERIMENT: Quantum-Inspired Position Probability Field
========================================================
STATUS: Experimental — theoretical exploration, not validated for navigation.

IDEA (Christian Hayes, April 2026):
    If we treat the drone as a particle, its true position is unknown until
    observed.  In quantum mechanics a particle exists as a probability wave
    (wavefunction ψ) that spreads over time.  When an observer measures it,
    the wave "collapses" to a point.

    The analogy to GPS/IMU navigation:

      Quantum mechanics           │  GPS/IMU navigation
      ──────────────────────────────────────────────────
      Wavefunction ψ(x,y)         │  2-D position probability density P(x,y)
      |ψ|² = probability density  │  P(x,y) = same thing
      Free-particle spreading     │  IMU dead-reckoning uncertainty growth
      Measurement / collapse      │  GPS fix narrows the distribution
      Schrödinger diffusion       │  Kalman process noise covariance growth
      Heisenberg uncertainty      │  P × V uncertainty trade-off in P matrix
      Superposition               │  Multimodal uncertainty (two possible paths)

    The standard Kalman filter already IS a quantum-inspired filter in this
    sense — but it restricts the probability density to a single Gaussian
    (unimodal, symmetric).

    This experiment represents the position distribution as a full 2-D
    probability density GRID instead.  This allows:
      • Non-Gaussian distributions (e.g., the drone might be here OR there)
      • Multimodal uncertainty after GPS outages in complex environments
      • Visual "wavefunction" plots that make the maths intuitive

HOW IT WORKS:
    1.  Initialise a 2-D probability grid centred on best known position.
    2.  Each IMU step: SPREAD the grid using a 2-D Gaussian blur kernel.
        (This mirrors how a quantum wavepacket spreads under free propagation.)
    3.  Each GPS fix: MULTIPLY the grid by the GPS likelihood function
        (a 2-D Gaussian centred on the fix) and renormalise.
        (This mirrors wavefunction collapse on measurement.)
    4.  Best estimate = grid centroid.  Uncertainty = grid variance.

THE QUANTUM WAVEPACKET ANALOGY:
    For a free quantum particle, the position uncertainty grows as:

        σ(t) = σ₀ × sqrt(1 + (ℏ·t / m·σ₀²)²)

    In our classical analogue:
        σ₀   →  initial position uncertainty (metres)
        ℏ/m  →  sqrt(process_noise_spectral_density)  [m²/s per √s]
        t    →  time since last GPS fix

    The shape of the growth curve is identical.  The only difference is the
    physical scale and that ℏ is replaced by sensor noise.

REFERENCES:
    - Thrun, Burgard & Fox (2005) "Probabilistic Robotics", MIT Press.
      Chapter 2: Recursive State Estimation; Chapter 4: Nonparametric Filters
    - Dirac, P.A.M. (1930) "The Principles of Quantum Mechanics"
      (The original treatment of state, measurement and collapse)
    - Nielsen & Chuang (2000) "Quantum Computation and Quantum Information"
      (Density matrix = classical analogue of Kalman covariance matrix)

NOTE ON PHYSICAL VALIDITY:
    The Schrödinger equation uses Planck's constant (ℏ ≈ 1.05 × 10⁻³⁴ J·s).
    For a 250g drone the quantum positional uncertainty is ~10⁻³² metres —
    physically real but completely negligible.  This code uses the MATHEMATICAL
    STRUCTURE of quantum probability without the quantum constants.  The drone
    is not literally in superposition — but its *known* position is.
"""

import sys
import numpy as np
import warnings
from pathlib import Path
from scipy.ndimage import gaussian_filter

warnings.filterwarnings("ignore")

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT / "core"))
from run_drone_simulation import mems_grade_imu, consumer_grade_gps, GRAVITY

# ─────────────────────────────────────────────────────────────────────────────
# Quantum-Inspired Position Probability Field
# ─────────────────────────────────────────────────────────────────────────────

class QuantumPositionField:
    """
    2-D position probability density grid.

    Think of this as the |ψ(x,y)|² from quantum mechanics:
      • The grid holds a probability for every possible position.
      • Spreading = free-particle quantum evolution (uncertainty grows).
      • GPS update = measurement / wavefunction collapse (uncertainty shrinks).

    The grid covers a square region around the best current estimate.
    Grid resolution trades computation for accuracy.
    """

    def __init__(self,
                 centre_m: np.ndarray,
                 initial_sigma_m: float = 20.0,
                 grid_half_width_m: float = 80.0,
                 grid_cells: int = 161):
        """
        Parameters
        ----------
        centre_m          Initial position [North, East] in metres.
        initial_sigma_m   1-sigma initial uncertainty radius (metres).
        grid_half_width_m Half-width of the probability grid (metres).
        grid_cells        Number of cells per axis (odd for centred grid).
        """
        self.cells      = grid_cells
        self.half_width = grid_half_width_m
        self.cell_size  = (2 * grid_half_width_m) / (grid_cells - 1)

        # Grid axes in metres (North = axis 0, East = axis 1)
        axis = np.linspace(-grid_half_width_m, grid_half_width_m, grid_cells)
        self._ne, self._ee = np.meshgrid(axis, axis, indexing="ij")

        # Offset: grid centre tracks current best estimate
        self.origin = centre_m[:2].copy()  # [N, E]

        # Initialise probability field as a Gaussian
        self._field = self._gaussian_blob(np.zeros(2), initial_sigma_m)

        # Velocity estimate (m/s) — propagated from IMU, not on the grid
        self.velocity_ned = np.zeros(3)
        self.position_down = centre_m[2] if len(centre_m) > 2 else -50.0

        # Track time since last GPS update
        self._time_since_gps = 0.0

        # Process noise spectral density (m²/s) — equivalent to ℏ/m
        # Derived from accelerometer integration over time
        self._process_sigma_per_sec = 0.5  # metres of 1-sigma spread per second

        self.epoch = 0

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _gaussian_blob(self, centre_local: np.ndarray, sigma_m: float) -> np.ndarray:
        """Return a normalised 2-D Gaussian centred at centre_local in grid coords."""
        dist_sq = ((self._ne - centre_local[0]) ** 2
                   + (self._ee - centre_local[1]) ** 2)
        field = np.exp(-0.5 * dist_sq / (sigma_m ** 2 + 1e-12))
        total = field.sum()
        return field / total if total > 0 else field

    def _renormalise(self):
        total = self._field.sum()
        if total > 1e-30:
            self._field /= total
        else:
            # Field has collapsed to nothing — reset with wide uncertainty
            self._field = self._gaussian_blob(np.zeros(2), 10.0)

    # ── Public interface ───────────────────────────────────────────────────────

    def push_imu(self, accel: np.ndarray, gyro: np.ndarray, dt: float):
        """
        Propagate the probability field forward by one IMU step.

        Two effects:
          1. SHIFT  — move the grid origin by velocity × dt
                      (the particle moves — probability cloud moves with it)
          2. DIFFUSE — blur the field with a Gaussian kernel
                      (uncertain acceleration = growing positional uncertainty)
                      This is the quantum free-particle spreading step.
        """
        # Update velocity via strapdown integration (D axis only, NE are constant)
        a_ned = accel + np.array([0., 0., GRAVITY])
        self.velocity_ned += a_ned * dt
        delta_ne = self.velocity_ned[:2] * dt  # North/East displacement

        # SHIFT: move the origin (no need to shift every cell — just offset)
        self.origin += delta_ne
        self.position_down += self.velocity_ned[2] * dt
        self._time_since_gps += dt

        # DIFFUSE: spread uncertainty proportional to acceleration noise and dt
        # σ_spread per step = process_sigma_per_sec × sqrt(dt) × cells/metre
        sigma_cells = (self._process_sigma_per_sec * np.sqrt(dt)) / self.cell_size
        if sigma_cells > 0.01:
            self._field = gaussian_filter(self._field, sigma=sigma_cells)
        self._renormalise()

    def update_gps(self, gps_pos_ne: np.ndarray, gps_sigma_m: float):
        """
        GPS measurement update — wavefunction collapse.

        Multiply the current probability field by the GPS likelihood:
            P_new(x,y) ∝ P_old(x,y) × L_gps(x,y)
        where L_gps is a Gaussian centred on the GPS fix.

        In quantum terms: after measurement the wavefunction collapses to
        the overlap between old state and measurement eigenstate.
        """
        # GPS position in local grid coordinates
        gps_local = gps_pos_ne - self.origin

        # Build GPS likelihood field (2-D Gaussian)
        likelihood = self._gaussian_blob(gps_local, gps_sigma_m)

        # Bayesian update: multiply prior by likelihood
        self._field = self._field * likelihood
        self._renormalise()

        # Update origin to GPS best estimate (shifts grid to stay centred)
        centroid = self.centroid()
        self.origin = centroid
        self._time_since_gps = 0.0
        self.epoch += 1

        return centroid

    def centroid(self) -> np.ndarray:
        """Best estimate of position = probability-weighted centroid. [N, E] metres."""
        total = self._field.sum()
        if total < 1e-30:
            return self.origin.copy()
        n_mean = np.sum(self._field * self._ne) / total
        e_mean = np.sum(self._field * self._ee) / total
        return self.origin + np.array([n_mean, e_mean])

    def sigma_ne(self) -> float:
        """1-sigma positional uncertainty radius in metres."""
        centroid_local = self.centroid() - self.origin
        total = self._field.sum()
        if total < 1e-30:
            return 999.0
        var_n = np.sum(self._field * (self._ne - centroid_local[0]) ** 2) / total
        var_e = np.sum(self._field * (self._ee - centroid_local[1]) ** 2) / total
        return np.sqrt(var_n + var_e)

    def field_copy(self) -> np.ndarray:
        """Return a copy of the probability grid for plotting."""
        return self._field.copy()


# ─────────────────────────────────────────────────────────────────────────────
# Simulation
# ─────────────────────────────────────────────────────────────────────────────

def run_quantum_sim():
    """Run the quantum-inspired filter alongside the true trajectory."""
    rng = np.random.RandomState(42)
    imu = mems_grade_imu(100.0)
    gps = consumer_grade_gps(5.0)
    dt  = 1.0 / imu.sample_rate_hz

    N_EPOCHS     = 150
    OUTAGE_START = 50
    OUTAGE_END   = 100

    true_pos = np.array([0., 0., -50.])
    true_vel = np.array([10., 0., 0.])
    accel_true = np.array([0., 0., -GRAVITY])

    init_offset = rng.randn(3) * 20.0
    qfield = QuantumPositionField(
        centre_m=true_pos + init_offset,
        initial_sigma_m=20.0,
        grid_half_width_m=100.0,
        grid_cells=201
    )
    qfield.velocity_ned = true_vel.copy()

    errors   = []
    sigmas   = []
    snapshots = {}  # epoch -> (field, true_pos_ne, estimate_ne) for plotting

    for epoch in range(N_EPOCHS):
        for _ in range(20):
            true_vel += (accel_true + np.array([0.,0.,GRAVITY])) * dt
            true_pos += true_vel * dt
            a_m = accel_true + rng.randn(3) * imu.accel_noise_density
            g_m = rng.randn(3) * imu.gyro_noise_density
            qfield.push_imu(a_m, g_m, dt)

        in_outage = OUTAGE_START <= epoch < OUTAGE_END
        est_ne = qfield.centroid()
        err    = np.linalg.norm(est_ne - true_pos[:2])
        sig    = qfield.sigma_ne()
        errors.append(err)
        sigmas.append(sig)

        # Save snapshots at key epochs for plotting
        if epoch in (0, OUTAGE_START - 1, OUTAGE_START + 10,
                     OUTAGE_END - 1, OUTAGE_END + 5, N_EPOCHS - 1):
            snapshots[epoch] = (qfield.field_copy(),
                                true_pos[:2].copy(),
                                est_ne.copy(),
                                qfield.origin.copy())

        if not in_outage:
            gps_ne = true_pos[:2] + rng.randn(2) * gps.pos_noise_1sigma_m
            qfield.update_gps(gps_ne, gps.pos_noise_1sigma_m)

    return (np.array(errors), np.array(sigmas),
            (OUTAGE_START, OUTAGE_END), snapshots)


def main():
    print("=" * 65)
    print("  EXPERIMENT: Quantum-Inspired Position Probability Field")
    print("=" * 65)
    print()
    print("  Treating the drone as a particle whose position is a")
    print("  probability wave until observed by GPS.")
    print()
    print("  Running simulation...")

    errors, sigmas, (oa, ob), snapshots = run_quantum_sim()

    print(f"  Outage period: epochs {oa}–{ob}")
    print(f"  Pre-outage mean error:    {np.mean(errors[:oa]):.2f} m")
    print(f"  Peak error in outage:     {np.max(errors[oa:ob]):.2f} m")
    print(f"  Post-recovery mean error: {np.mean(errors[ob:]):.2f} m")
    print(f"  Max uncertainty (1σ):     {np.max(sigmas):.2f} m")
    print()

    # ── Plot ──────────────────────────────────────────────────────────────────
    try:
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec

        fig = plt.figure(figsize=(16, 10))
        fig.suptitle(
            "Quantum-Inspired Navigation — Drone as Probability Particle\n"
            "(Position field = |ψ(N,E)|²  |  GPS = wavefunction collapse)",
            fontsize=12, fontweight="bold"
        )
        gs = gridspec.GridSpec(2, len(snapshots), figure=fig,
                               hspace=0.4, wspace=0.3)

        snap_items = sorted(snapshots.items())

        for col, (epoch, (field, true_ne, est_ne, origin)) in enumerate(snap_items):
            ax = fig.add_subplot(gs[0, col])
            # field is in local grid coords — display centred on origin
            hw = 100.0  # grid_half_width_m
            extent = [origin[1]-hw, origin[1]+hw, origin[0]-hw, origin[0]+hw]
            im = ax.imshow(field, origin="lower", extent=extent,
                           cmap="plasma", aspect="equal")
            ax.plot(true_ne[1], true_ne[0], "w+", ms=10, mew=2, label="True pos")
            ax.plot(est_ne[1],  est_ne[0],  "cx", ms=8,  mew=2, label="Estimate")
            in_out = oa <= epoch < ob
            ax.set_title(f"Epoch {epoch}\n{'[OUTAGE]' if in_out else '[GPS OK]'}",
                         fontsize=8, color="red" if in_out else "green")
            ax.set_xlabel("East (m)", fontsize=7)
            ax.set_ylabel("North (m)", fontsize=7)
            ax.tick_params(labelsize=6)
            if col == 0:
                ax.legend(fontsize=6, loc="upper right")

        # Bottom row: error and uncertainty over time
        epochs = np.arange(len(errors))
        ax_err = fig.add_subplot(gs[1, :len(snapshots)//2 + 1])
        ax_sig = fig.add_subplot(gs[1, len(snapshots)//2 + 1:])

        ax_err.plot(epochs, errors, "b-", linewidth=1.5, label="Position error")
        ax_err.axvspan(oa, ob, alpha=0.2, color="red", label="GPS outage")
        ax_err.set_xlabel("Epoch"); ax_err.set_ylabel("Error (m)")
        ax_err.set_title("Position Error"); ax_err.legend(fontsize=8)
        ax_err.grid(True, alpha=0.3)

        ax_sig.plot(epochs, sigmas, "r-", linewidth=1.5, label="1σ uncertainty")
        ax_sig.axvspan(oa, ob, alpha=0.2, color="red", label="GPS outage")
        ax_sig.set_xlabel("Epoch"); ax_sig.set_ylabel("1σ (m)")
        ax_sig.set_title("Probability Field Spread (wavepacket width)")
        ax_sig.legend(fontsize=8); ax_sig.grid(True, alpha=0.3)

        out = str(_ROOT / "experiments" / "quantum_field_simulation.png")
        plt.savefig(out, dpi=130, bbox_inches="tight")
        print(f"  Plot saved: {out}")
        plt.close()

    except Exception as e:
        print(f"  (Plot skipped: {e})")

    print()
    print("  Key insight:")
    print("  The probability field obeys exactly the same mathematical")
    print("  structure as a quantum wavefunction:")
    print("    • Spreads freely between GPS fixes  (free-particle diffusion)")
    print("    • Collapses on GPS reception         (measurement / observation)")
    print("    • Best estimate = probability centroid, not a fixed point")
    print()
    print("  The Kalman filter IS this — restricted to Gaussian shapes only.")
    print("  This grid version handles any shape, including multimodal")
    print("  uncertainty (two equally probable locations simultaneously).")


if __name__ == "__main__":
    main()
