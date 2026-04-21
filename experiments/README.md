# Experiments

This folder contains work-in-progress code that is **not validated** and should not be used for navigation.

Any file placed here is exploratory — it may produce incorrect results, have known bugs, or be incomplete.

Validated, production-ready code lives in `core/` and `hardware/`.

---

## Current Experiments

### `bias_drift_learning.py`
**GPS-Aided IMU Bias Drift Characterisation**

While GPS is available, the filter tracks not just the current IMU bias
but the *rate at which the bias is changing*.  During a GPS outage it
extrapolates the bias forward using the learned drift rate, rather than
holding it frozen.

Run with:
```
python experiments/bias_drift_learning.py
```
Produces `experiments/bias_drift_comparison.png` comparing baseline vs
drift-aware filter across a 60-second outage.

---

### `quantum_particle_nav.py`
**Quantum-Inspired Position Probability Field**

Treats the drone's unknown position as a 2-D probability density field —
directly analogous to a quantum wavefunction |ψ(x,y)|².

| Quantum mechanics | Navigation |
|---|---|
| Wavefunction ψ(x,y) | 2-D position probability grid |
| Free-particle spreading | IMU dead-reckoning uncertainty growth |
| Measurement / collapse | GPS fix narrowing the distribution |
| Schrödinger diffusion | Kalman process noise covariance growth |

The standard Kalman filter is mathematically equivalent to this, but
restricted to Gaussian-shaped probability fields only.  This grid
version can represent multimodal uncertainty (two equally probable
locations simultaneously) — useful when GPS is lost near symmetric
terrain.

Run with:
```
python experiments/quantum_particle_nav.py
```
Produces `experiments/quantum_field_simulation.png` showing the
probability field spreading and collapsing through a GPS outage.
---

### `hybrid_filter.py`
**Hybrid Kalman + Quantum-Grid Filter**

Combines both approaches by switching modes automatically:

| Condition | Active filter | Reason |
|---|---|---|
| GPS available | Kalman | Precise, fast convergence |
| GPS outage | Quantum grid | Spreads rather than drifts |
| GPS returns | Kalman (re-anchored by grid centroid) | Sharp lock-on |

Verified results (50-epoch outage, seed 42):

| Filter | Pre-outage | Peak IN outage | Post-recovery |
|---|---|---|---|
| Kalman only | 2.32 m | 2.55 m | 1.29 m |
| Quantum only | 7.28 m | 6.74 m | 5.74 m |
| **Hybrid** | **2.32 m** | **2.15 m** | **1.32 m** |

The hybrid matches Kalman when GPS is present and beats it during outages.

Run with:
```
python experiments/hybrid_filter.py
```
Produces `experiments/hybrid_filter_comparison.png`.