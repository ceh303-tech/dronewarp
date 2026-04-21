# Student Projects

Suggested extensions to dronewarp, ordered by complexity. Each builds directly
on the existing filter, driver, and test infrastructure — no rewriting from scratch.

---

## Beginner

### Add barometer support
Fuse a barometric altimeter (e.g. BMP388) into the existing `NavigationFilter` as a
scalar-measurement update. The filter already handles heterogeneous sensor updates;
barometer just adds a Z-position correction at its own rate.  
**Files to study:** `run_drone_simulation.py` → `update_gps()`, `mpu6000_driver.py`  
**Deliverable:** `baro_driver.py` + new `update_baro()` method + barometer stress test

### GPS quality monitoring
Parse the UBX-NAV-PVT `fixType`, `numSV`, `hAcc`, and `vAcc` fields that `ubx_parser.py`
already reads but ignores. Map them to a dynamic GPS noise covariance that widens when
satellite count is low or fix quality is poor.  
**Files to study:** `ubx_parser.py`, `run_drone_simulation.py` → `consumer_grade_gps`  
**Deliverable:** adaptive R matrix, new `io_test.py` cases for degraded-fix behaviour

### Simulation replay from CSV
Write a `replay.py` script that reads `navigation_log.csv` and re-runs the filter
epoch-by-epoch, producing a new CSV and a comparison plot (replayed vs original).
Good for debugging and demonstrating reproducibility.  
**Files to study:** `generate_test_report.py` → `run_scenario()`, `navigation_log.csv`  
**Deliverable:** `replay.py`, reproducibility test asserting <1 mm difference

---

## Intermediate

### Compare EKF vs UKF performance
Implement a Sigma-Point (Unscented) Kalman Filter alongside the existing Error-State EKF.
Run both through `stress_test.py` and add a comparison panel to `generate_test_report.py`.
The UKF handles nonlinear IMU propagation more gracefully during aggressive maneuvers.  
**Files to study:** `run_drone_simulation.py` → `NavigationFilter`, `stress_test.py`  
**Deliverable:** `ukf_filter.py`, comparison chart, summary table of mean error per test

### Magnetometer fusion
Add a tri-axis magnetometer (e.g. QMC5883L) as a heading-correction measurement update.
Implement hard-iron and soft-iron calibration via ellipsoid fitting. Test with `stress_test.py`
Test 20 (Rapid Yaw Reversal) — it should converge faster with mag fusion.  
**Files to study:** `mpu6000_driver.py`, `run_drone_simulation.py`  
**Deliverable:** `mag_driver.py`, `update_mag()` method, yaw-reversal comparison plot

### Terrain-following mode
Use barometer + range-finder fusion to maintain constant AGL (above-ground-level) altitude
while the GPS/IMU filter tracks NED position. Implement as a separate outer control loop
that commands the filter's altitude setpoint.  
**Files to study:** `dronewarp_integrated.py`, `run_drone_simulation.py`  
**Deliverable:** `terrain_follow.py`, simulation scenario with synthetic DTM profile

---

## Advanced

### Port filter to C for STM32 deployment
Translate `NavigationFilter` to fixed-width C (no dynamic allocation, no stdlib math beyond
`<math.h>`) targeting a Cortex-M4 at 168 MHz. Validate bit-for-bit against the Python
implementation using the `navigation_log.csv` replay approach.  
**Files to study:** `run_drone_simulation.py` (all matrix ops), `navigation_log.csv`  
**Deliverable:** `filter/filter.c`, `filter/filter.h`, HIL test harness, latency benchmarks

### Implement Active Inference alternative
Replace the Kalman update rule with a Variational Free-Energy minimisation step using
Active Inference (Friston et al.). Compare steady-state error and covariance consistency
against the EKF on the full `stress_test.py` suite. This is a research-grade project.  
**Files to study:** `run_drone_simulation.py`, `stress_test.py` → `StressTestSuite`  
**Deliverable:** `aif_filter.py`, side-by-side benchmark report, writeup of failure cases

### Build a certification monitoring layer
Implement a runtime integrity monitor that checks filter health metrics required by
DO-178C / ARP-4754A: innovation sequence whiteness, covariance positive-definiteness,
RAIM-style GPS consistency checks, and FDE (Fault Detection and Exclusion) logic.
`stress_test.py` Test 7 (Covariance Consistency) and Test 14 (Innovation Gate) are the
starting baselines.  
**Files to study:** `stress_test.py`, `run_drone_simulation.py` → `update_gps()`  
**Deliverable:** `integrity_monitor.py`, automated alert log, updated `stress_test.py`
with FDE test cases

---

## Notes for lecturers

- All projects can be assessed against the existing `stress_test.py` suite — add new
  test cases for your deliverable and confirm 25/25 (or better) still passes.
- `generate_test_report.py` produces the benchmark chart automatically; extend the
  6-panel figure with a 7th panel for your project's key metric.
- The `navigation_log.csv` file provides a deterministic 200-epoch flight trajectory
  for reproducible comparison across implementations.
