# Credits and References

dronewarp implements established theory from the following sources.
The filter mathematics is not original — the contribution is a complete,
tested, readable Python implementation with real hardware drivers.

---

## Primary References

**Titterton, D. H. & Weston, J. L. (2004)**
*Strapdown Inertial Navigation Technology* (2nd ed.)
IEE Radar, Sonar, Navigation and Avionics Series 17.
— Basis for the 15-state error-state EKF formulation and IMU strapdown equations.

**Bierman, G. J. (1977)**
*Factorization Methods for Discrete Sequential Estimation*
Academic Press.
— Joseph-form covariance update used in `update_gps()` for numerical stability.

**Mehra, R. K. (1972)**
"Approaches to adaptive filtering"
*IEEE Transactions on Automatic Control*, 17(5), 693–698.
— Adaptive measurement noise estimation (sliding innovation window) in `update_gps()`.

**Foxlin, E. (2005)**
"Pedestrian tracking with shoe-mounted inertial sensors"
*IEEE Computer Graphics and Applications*, 25(6), 38–46.
— Zero Velocity Update (ZUPT) implementation in `update_zupt()`.

---

## Standards

**RTCA DO-178C** — Software Considerations in Airborne Systems
— Referenced in the certification monitoring stress test (Test 25).

**EUROCAE ED-12C** — European equivalent of DO-178C.

---

## Open Source

No external navigation libraries were used. All filter mathematics
is implemented from scratch in `core/run_drone_simulation.py`.

Third-party Python packages (numpy, matplotlib, pyyaml) are used
only for numerical computation, plotting, and configuration loading.
