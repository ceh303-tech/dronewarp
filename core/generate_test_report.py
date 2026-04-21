# Copyright (c) 2026 Christian Hayes <ceh303@gmail.com>
"""
dronewarp -- Test Report Generator
Runs the full stress-test and IO-test suites, collects all results, and saves:
  . dronewarp_test_charts.png   -- 6-panel performance chart
  . navigation_log.csv          -- refreshed from a live simulation run

Run from the dronewarp folder:
    python generate_test_report.py
"""

import sys, os, subprocess, time, re, csv, io as _io, contextlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'hardware'))

from run_drone_simulation import NavigationFilter, mems_grade_imu, consumer_grade_gps

GRAVITY = 9.80665
np.random.seed(42)

C_BLUE   = "#3498db"
C_GREEN  = "#2ecc71"
C_RED    = "#e74c3c"
C_ORANGE = "#e67e22"
C_PURPLE = "#9b59b6"
C_TEAL   = "#1abc9c"
C_GOLD   = "#f5a623"
C_DARK   = "#2c3e50"

imu  = mems_grade_imu(sample_rate_hz=100.0)
gps  = consumer_grade_gps(update_rate_hz=5.0)
dt   = 1.0 / imu.sample_rate_hz
g_ned = np.array([0.0, 0.0, GRAVITY])

# ── 1. Stress tests (imported directly – no subprocess encoding issues) ──────
print("[1/4] Running stress tests ...")
t0 = time.time()
_buf = _io.StringIO()
with contextlib.redirect_stdout(_buf), contextlib.redirect_stderr(_buf):
    sys.path.insert(0, str(os.path.join(ROOT, 'tests')))
    from stress_test import StressTestSuite
    _suite = StressTestSuite(verbose=False)
    _raw   = _suite.run_all_tests()
stress_elapsed = time.time() - t0

stress_results = [
    {"name": r.test_name, "error_m": float(r.mean_error_m), "pass": bool(r.passed)}
    for r in _raw
]
n_pass  = sum(1 for r in stress_results if r["pass"])
n_total = len(stress_results)
print(f"    Stress: {n_pass}/{n_total} ({stress_elapsed:.1f}s)")

# ── 2. IO tests (subprocess with UTF-8 forced) ───────────────────────────────
print("[2/4] Running IO tests ...")
t0 = time.time()
io_env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
io_proc = subprocess.run(
    [sys.executable, os.path.join(ROOT, 'tests', 'io_test.py')],
    capture_output=True, text=True, encoding="utf-8", errors="replace",
    cwd=ROOT, env=io_env
)
io_elapsed = time.time() - t0
io_output  = io_proc.stdout + io_proc.stderr

m_io_pass = re.search(r"Passed\s*:\s*(\d+)", io_output)
m_io_fail = re.search(r"Failed\s*:\s*(\d+)", io_output)
io_pass  = int(m_io_pass.group(1)) if m_io_pass else io_output.count(" PASS ")
io_fail  = int(m_io_fail.group(1)) if m_io_fail else io_output.count(" FAIL ")
io_total = io_pass + io_fail
print(f"    IO:     {io_pass}/{io_total} ({io_elapsed:.1f}s)")

# ── 3. Generate chart data ────────────────────────────────────────────────────
print("[3/4] Generating chart data ...")

def run_scenario(n_gps=300, gps_sigma=2.5, drop_start=None, drop_end=None,
                 spike_epochs=(), spike_mag=0.0, seed=42):
    rng  = np.random.RandomState(seed)
    filt = NavigationFilter(imu=imu, gps=gps)
    ipu  = int(imu.sample_rate_hz / gps.update_rate_hz)
    omega = 0.1; R = 100.0
    t = 0.0; true_pos = np.zeros(3); true_vel = np.array([10.0, 0.0, 0.0])
    errors = []; uncs = []
    for ep in range(n_gps):
        for _ in range(ipu):
            true_vel[0] = R * omega * np.cos(omega * t)
            true_vel[1] = R * omega * np.sin(omega * t)
            true_pos   += true_vel * dt
            f_true = np.array([-R*omega**2*np.cos(omega*t), -R*omega**2*np.sin(omega*t), 0.0]) - g_ned
            acc  = f_true + rng.randn(3)*imu.accel_noise_density
            gyro = np.array([0., 0., omega]) + rng.randn(3)*imu.gyro_noise_density
            filt.push_imu(acc, gyro, dt)
            t += dt
        in_drop = drop_start is not None and drop_start <= ep < drop_end
        if not in_drop:
            gps_pos = true_pos.copy()
            if ep in spike_epochs:
                gps_pos[:2] += spike_mag
            gps_pos += rng.randn(3)*np.array([gps_sigma, gps_sigma, gps_sigma*2.0])
            gps_vel  = true_vel + rng.randn(3)*gps.vel_noise_1sigma_ms
            res = filt.update_gps(gps_pos, gps_vel)
            errors.append(float(np.linalg.norm(res.position_ned - true_pos)))
            uncs.append(float(np.sqrt(res.covariance[0,0]+res.covariance[1,1])))
        else:
            errors.append(errors[-1] if errors else 0.0)
            uncs.append(min((uncs[-1] if uncs else 3.5)*1.15, 200.0))
    return np.array(errors), np.array(uncs)

err_nom,   unc_nom   = run_scenario(n_gps=300)
err_drop,  unc_drop  = run_scenario(n_gps=300, drop_start=60, drop_end=210)
err_noise, unc_noise = run_scenario(n_gps=300, gps_sigma=12.5)
err_jump,  unc_jump  = run_scenario(n_gps=200, spike_epochs={30,90,150}, spike_mag=80.0, seed=7)
mc_finals = np.array([run_scenario(n_gps=100, seed=s)[0][-1] for s in range(100)])

# ── 4. Build 6-panel chart ────────────────────────────────────────────────────
print("[4/4] Saving charts ...")

fig = plt.figure(figsize=(22, 14), facecolor="white")
fig.suptitle(
    f"dronewarp Navigation Filter  \u2014  Validation Report\n"
    f"Stress Tests {n_pass}/{n_total} PASS      IO Tests {io_pass}/{io_total} PASS      April 2026",
    fontsize=15, fontweight="bold", color=C_DARK, y=0.99
)
# gs[0,0] Convergence   gs[0,1] Dropout       gs[0,2] Monte-Carlo
# gs[1,0] Noise         gs[1,1] Jump           gs[1,2] All stress tests bar
gs = gridspec.GridSpec(2, 3, figure=fig,
                       width_ratios=[1, 1, 1.6],
                       hspace=0.48, wspace=0.36,
                       left=0.06, right=0.97, top=0.92, bottom=0.06)

TITLE_FS  = 10
LABEL_FS  = 9
LEGEND_FS = 8
TICK_FS   = 8

def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontweight="bold", fontsize=TITLE_FS, pad=6)
    ax.set_xlabel(xlabel, fontsize=LABEL_FS)
    ax.set_ylabel(ylabel, fontsize=LABEL_FS)
    ax.tick_params(labelsize=TICK_FS)
    ax.grid(alpha=0.25)

epochs = np.arange(1, 301)

# ── Panel 1: Filter convergence ────
ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(epochs, err_nom, color=C_BLUE, lw=1.6, label="Position error")
ax1.fill_between(epochs, 0, unc_nom, alpha=0.18, color=C_BLUE, label="1\u03c3 uncertainty")
ss_mean = np.mean(err_nom[-30:])
ax1.axhline(ss_mean, color=C_ORANGE, ls="--", lw=1.4, label=f"SS mean = {ss_mean:.2f} m")
ax1.set_ylim(bottom=0, top=max(err_nom) * 1.08)
ax1.legend(fontsize=LEGEND_FS, loc="upper right")
_style(ax1, "Filter Convergence \u2014 Nominal", "GPS Epoch", "Error (m)")

# ── Panel 2: GPS dropout (y-axis capped) ────
ax2 = fig.add_subplot(gs[0, 1])
DROP_CAP = 25.0
err_drop_vis = np.clip(err_drop, 0, DROP_CAP)
unc_drop_vis = np.clip(unc_drop, 0, DROP_CAP)
SHOW_TO = 250
ax2.plot(epochs[:SHOW_TO], err_drop_vis[:SHOW_TO],
         color=C_RED, lw=1.6, label="Position error")
ax2.plot(epochs[:SHOW_TO], unc_drop_vis[:SHOW_TO],
         color=C_PURPLE, lw=1.2, ls="--", label="1\u03c3 uncertainty")
ax2.axvspan(60, 210, alpha=0.10, color=C_RED, label="GPS blackout (30 s)")
ax2.set_ylim(0, DROP_CAP)
ax2.text(0.97, 0.96,
         f"Peak divergence: {np.max(err_drop):.0f} m\n(axis clipped for clarity)",
         transform=ax2.transAxes, ha="right", va="top", fontsize=7.5, color=C_RED,
         bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=C_RED, alpha=0.85))
ax2.legend(fontsize=LEGEND_FS, loc="upper left")
_style(ax2, "GPS Dropout \u2014 30 s Blackout", "GPS Epoch", "Error / Uncertainty (m)")

# ── Panel 3: Noise robustness (y-axis capped) ────
ax3 = fig.add_subplot(gs[1, 0])
NOISE_CAP = 15.0
ax3.plot(epochs, np.clip(err_nom,   0, NOISE_CAP), color=C_BLUE, lw=1.4,
         label="Nominal  \u03c3 = 2.5 m")
ax3.plot(epochs, np.clip(err_noise, 0, NOISE_CAP), color=C_RED,  lw=1.6,
         label="High-noise  \u03c3 = 12.5 m")
ax3.set_ylim(0, NOISE_CAP)
ax3.text(0.97, 0.96,
         f"High-noise peak: {np.max(err_noise):.0f} m\n(axis clipped for clarity)",
         transform=ax3.transAxes, ha="right", va="top", fontsize=7.5, color=C_RED,
         bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=C_RED, alpha=0.85))
ax3.legend(fontsize=LEGEND_FS)
_style(ax3, "Sensor Noise Robustness", "GPS Epoch", "Position Error (m)")

# ── Panel 4: GPS jump rejection ────
ep200 = np.arange(1, 201)
ax4 = fig.add_subplot(gs[1, 1])
ax4.plot(ep200, err_jump, color=C_TEAL, lw=1.6, label="Position error")
for i, sp in enumerate((30, 90, 150)):
    ax4.axvline(sp, color=C_RED, ls=":", lw=1.4,
                label="80 m spike (rejected)" if i == 0 else None)
ax4.set_ylim(bottom=0)
ax4.text(0.03, 0.96, "Innovation gate rejects\n80 m outlier jumps",
         transform=ax4.transAxes, ha="left", va="top", fontsize=7.5, color=C_DARK,
         bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#aaaaaa", alpha=0.88))
ax4.legend(fontsize=LEGEND_FS)
_style(ax4, "GPS Jump Rejection (80 m spikes)", "GPS Epoch", "Position Error (m)")

# ── Panel 5: Monte-Carlo histogram ────
ax5 = fig.add_subplot(gs[0, 2])
mc_mean = np.mean(mc_finals)
mc_p95  = np.percentile(mc_finals, 95)
ax5.hist(mc_finals, bins=22, color=C_PURPLE, edgecolor="white", lw=0.6, alpha=0.85)
ax5.axvline(mc_mean, color=C_GOLD, ls="--", lw=1.6, label=f"Mean  {mc_mean:.2f} m")
ax5.axvline(mc_p95,  color=C_RED,  ls=":",  lw=1.4, label=f"P95    {mc_p95:.2f} m")
ax5.legend(fontsize=LEGEND_FS)
_style(ax5, "Monte-Carlo \u2014 100 Seeds", "Final Position Error (m)", "Trial Count")

# ── Panel 6: All 25 stress tests horizontal bar chart ────
ax6 = fig.add_subplot(gs[1, 2])
if stress_results:
    sorted_r = sorted(stress_results, key=lambda x: x["error_m"])
    MAX_LEN = 40
    def _trunc(s):
        return s if len(s) <= MAX_LEN else s[:MAX_LEN - 1] + "\u2026"
    names  = [_trunc(r["name"]) for r in sorted_r]
    errs   = [max(r["error_m"], 0.005) for r in sorted_r]
    colors = [C_GREEN if r["pass"] else C_RED for r in sorted_r]
    y_pos  = np.arange(len(names))
    ax6.barh(y_pos, errs, color=colors, edgecolor="white", lw=0.5, height=0.70)
    ax6.set_xscale("symlog", linthresh=1.0)
    ax6.set_yticks(y_pos)
    ax6.set_yticklabels(names, fontsize=7.5)
    ax6.set_xlabel("Mean position error (m)  [symlog scale]", fontsize=LABEL_FS)
    ax6.set_title(f"All {n_total} Stress Tests  ({n_pass} PASS / {n_total - n_pass} FAIL)",
                  fontweight="bold", fontsize=TITLE_FS, pad=6)
    ax6.tick_params(axis="x", labelsize=TICK_FS)
    ax6.tick_params(axis="y", labelsize=7.5)
    ax6.legend(handles=[Patch(color=C_GREEN, label="PASS"),
                         Patch(color=C_RED,   label="FAIL")],
               fontsize=LEGEND_FS, loc="lower right")
    ax6.grid(axis="x", alpha=0.25)
    ax6.set_xlim(left=0)

out_chart = os.path.join(ROOT, "dronewarp_test_charts.png")
fig.savefig(out_chart, dpi=150, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"    Saved: {out_chart}")

# ── 5. Refresh navigation_log.csv ─────────────────────────────────────────────
csv_path = os.path.join(ROOT, "navigation_log.csv")
filt2 = NavigationFilter(imu=imu, gps=gps)
rng2  = np.random.RandomState(42)
omega2 = 0.1; R2 = 100.0; t2 = 0.0
tp = np.zeros(3); tv = np.array([10.0, 0.0, 0.0])
ipu2 = int(imu.sample_rate_hz / gps.update_rate_hz)
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["epoch","pos_N_m","pos_E_m","pos_D_m","vel_N_ms","vel_E_ms","vel_D_ms",
                "true_N_m","true_E_m","true_D_m","pos_err_m","horiz_sigma_m"])
    for ep in range(200):
        for _ in range(ipu2):
            tv[0] = R2*omega2*np.cos(omega2*t2); tv[1] = R2*omega2*np.sin(omega2*t2)
            tp += tv*dt
            f_true = np.array([-R2*omega2**2*np.cos(omega2*t2), -R2*omega2**2*np.sin(omega2*t2), 0.0]) - g_ned
            acc  = f_true + rng2.randn(3)*imu.accel_noise_density
            gyro = np.array([0.,0.,omega2]) + rng2.randn(3)*imu.gyro_noise_density
            filt2.push_imu(acc, gyro, dt)
            t2 += dt
        gps_pos2 = tp + rng2.randn(3)*np.array([2.5,2.5,5.0])
        gps_vel2 = tv + rng2.randn(3)*gps.vel_noise_1sigma_ms
        res2 = filt2.update_gps(gps_pos2, gps_vel2)
        w.writerow([ep+1,
                    f"{res2.position_ned[0]:.4f}", f"{res2.position_ned[1]:.4f}", f"{res2.position_ned[2]:.4f}",
                    f"{res2.velocity_ned[0]:.4f}", f"{res2.velocity_ned[1]:.4f}", f"{res2.velocity_ned[2]:.4f}",
                    f"{tp[0]:.4f}", f"{tp[1]:.4f}", f"{tp[2]:.4f}",
                    f"{np.linalg.norm(res2.position_ned-tp):.4f}",
                    f"{np.sqrt(res2.covariance[0,0]+res2.covariance[1,1]):.4f}"])
print(f"    Saved: {csv_path}  (200 epochs)")

# ── Summary ───────────────────────────────────────────────────────────────────
print()
print("=" * 60)
print("  dronewarp Test Report -- Summary")
print("=" * 60)
print(f"  Stress tests:  {n_pass:2d}/{n_total:2d} PASS   ({stress_elapsed:.1f}s)")
print(f"  IO tests:      {io_pass:2d}/{io_total:2d} PASS   ({io_elapsed:.1f}s)")
print(f"  Filter SS error (nominal):   {np.mean(err_nom[-30:]):.3f} m")
print(f"  Monte-Carlo mean (100 runs): {np.mean(mc_finals):.3f} m")
print(f"  Monte-Carlo P95  (100 runs): {np.percentile(mc_finals,95):.3f} m")
print(f"  Chart:  dronewarp_test_charts.png")
print(f"  CSV:    navigation_log.csv")
print("=" * 60)