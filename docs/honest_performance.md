# Honest Performance

This document records what dronewarp has and has not demonstrated.

---

## What Has Been Tested

All results below are from **simulation** — synthetic sensor data generated
by the same codebase being tested. This validates that the software
correctly implements the filter mathematics. It does not validate that
the filter navigates a real vehicle.

| Metric | Value | Condition |
|---|---|---|
| Steady-state position error | 0.26 m | Nominal 2.5 m GPS noise, circular orbit |
| Monte-Carlo mean (100 seeds) | 0.62 m | Same scenario, varied random seed |
| Monte-Carlo P95 | 1.08 m | 95th percentile across 100 runs |
| GPS dropout recovery | Degrades to ~1792 m, recovers after reacquisition | 30 s blackout |
| GPS jump rejection | 80 m spikes rejected by innovation gate | Mahalanobis gate |
| Float32 arithmetic | 0.36 m | Validates embedded deployment |
| Long endurance | Passes | 2700 s / 45 min simulated flight |

---

## What Has Not Been Tested

- Real MPU-6000 sensor noise (vibration, temperature, quantisation)
- Real u-blox M9N GPS (multipath, satellite geometry, atmospheric delay)
- Real-time loop timing on Raspberry Pi hardware
- Integration with ArduPilot or any autopilot
- BVLOS or any regulatory compliance scenario

---

## Comparison to Other Systems

| System | Accuracy | Cost | Basis |
|---|---|---|---|
| Raw GPS (u-blox M9N) | 1.5–3 m CEP | £20 | Real hardware, manufacturer spec |
| dronewarp | 0.26 m | £40–60 BOM | **Simulation only** |
| ArduPilot EKF3 on Pixhawk | 0.5–2 m | £150–200 | Real hardware, community data |
| u-blox F9P RTK | 0.01–0.02 m | £200–400 + base station | Real hardware |
| Honeywell/NovAtel tactical INS | 0.01–0.1 m | £5,000–50,000+ | Different sensor grade |

---

## Expected Real-World Performance

On consumer MEMS IMU + consumer GPS, a well-implemented EKF should
achieve **0.5–2 m** real-world accuracy — directly comparable to
ArduPilot EKF3 on the same hardware.

This is the target for dronewarp's hardware validation phase.

---

## Next Step

One hardware run with a Raspberry Pi Zero 2W, MPU-6000, and u-blox M9N,
with phone GPS as ground truth reference, will replace this entire document
with real data.
