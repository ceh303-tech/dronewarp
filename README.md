# dronewarp

A 4KB GPS/IMU navigation filter achieving sub-metre accuracy on inexpensive hardware. Built for students and researchers.

![Tests](https://img.shields.io/badge/tests-76%2F76%20passing-brightgreen)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Licence](https://img.shields.io/badge/licence-MIT-green)
![Hardware](https://img.shields.io/badge/hardware-%C2%A340--60-orange)

---

## What It Does

dronewarp fuses GPS and IMU measurements using a 15-state error-state Extended Kalman Filter to produce accurate position, velocity, and attitude estimates.

- **4KB memory footprint** — runs on hardware ArduPilot cannot
- **Sub-metre accuracy** in simulation on consumer-grade sensors
- **Complete I/O stack** — UBX parser, MPU-6000 driver, MAVLink output
- **25-scenario stress test suite** — Monte Carlo, sensor degradation, long endurance, all passing
- **Readable Python** — trace from GPS measurement to MAVLink output in one sitting

---

## Why It Exists

Existing navigation systems are either too expensive for student projects (£800–3000 commercial modules) or too complex to learn from (ArduPilot EKF3 is thousands of lines of C++).

dronewarp sits in the gap — complex enough to be real, simple enough to understand.

---

## Quick Start (Simulation — No Hardware Required)

```bash
git clone https://github.com/ceh303-tech/dronewarp
cd dronewarp
pip install -r requirements.txt
python core/run_drone_simulation.py
```

You should see the filter converge from ~20 m cold-start error to sub-metre accuracy within 50 epochs.

---

## Repository Structure

```
dronewarp/
├── core/                   ← Navigation filter and integration
│   ├── run_drone_simulation.py
│   ├── dronewarp_integrated.py
│   └── config_loader.py
├── hardware/               ← Real sensor drivers
│   ├── ubx_parser.py
│   ├── mpu6000_driver.py
│   └── mavlink_output.py
├── tests/                  ← Full validation suite
│   ├── stress_test.py
│   └── io_test.py
├── config/                 ← YAML configuration files
├── docs/                   ← Performance notes and student projects
└── experiments/            ← Work in progress (not validated)
```

---

## Hardware Target

| Component | Cost |
|---|---|
| Raspberry Pi Zero 2W | £15 |
| MPU-6000 IMU breakout | £5–10 |
| u-blox M9N GPS | £15–20 |
| MS5611 barometer | £5 |
| **Total** | **£40–60** |

---

## Honest Performance

> **All results below are from simulation.** Hardware validation on real sensors is the next step. Expected real-world accuracy: 0.5–2 m, directly comparable to ArduPilot on identical hardware.

| System | Accuracy | Cost | Notes |
|---|---|---|---|
| Raw GPS (u-blox M9N) | 1.5–3 m | £20 | No fusion |
| dronewarp (simulation) | 0.26 m | £40–60 BOM | Simulation only |
| ArduPilot EKF3 | 0.5–2 m | £150–200 | Real hardware tested |
| RTK GPS | 0.01–0.02 m | £400+ | Needs base station |

---

## Test Suite

```bash
python tests/stress_test.py   # 25 scenarios
python tests/io_test.py       # 51 I/O tests
```

25/25 and 51/51 passing. Covers Monte Carlo consistency, long endurance (2700 s), sensor degradation, float32 arithmetic, GPS jump rejection, and stationary convergence.

---

## For Students

See [docs/PROJECTS.md](docs/PROJECTS.md) for suggested dissertation topics at beginner, intermediate, and advanced levels.

If you're working on UAV navigation, sensor fusion, embedded systems, autonomous vehicles, or Kalman filtering — dronewarp gives you a working, tested starting point rather than months of infrastructure building.

---

## Mathematics

Implements standard INS/GPS fusion theory from:

- Titterton & Weston — *Strapdown Inertial Navigation Technology* (3rd ed.)
- Bierman (1977) — Joseph-form covariance update
- Mehra (1972) — Adaptive measurement noise estimation
- Foxlin (2005) — Zero velocity update (ZUPT)

The filter mathematics is not novel — the contribution is a complete, tested, readable implementation with real hardware drivers. See [CREDITS.md](CREDITS.md).

---

## Author

Christian Hayes — ceh303@gmail.com

## Licence

MIT — free to use, modify, and build on. See [LICENSE](LICENSE).

