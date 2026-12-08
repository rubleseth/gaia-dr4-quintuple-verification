#!/usr/bin/env python3
"""Generate v2 reconciled verification figures for SDSS J023012.18-010106.8."""
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "legend.fontsize": 8.0, "figure.dpi": 180, "axes.grid": True, "grid.alpha": 0.25,
})

def solve_kepler(M, e):
    E = np.array(M, dtype=float)
    for _ in range(15):
        E = E - (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
    return E

def kepler_rv(t, P, T0, e, omega_rad, K):
    M = 2.0 * np.pi * (t - T0) / P
    E = solve_kepler(M, e)
    nu = 2.0 * np.arctan2(np.sqrt(1.0 + e) * np.sin(E / 2.0), np.sqrt(1.0 - e) * np.cos(E / 2.0))
    return K * (np.cos(nu + omega_rad) + e * np.cos(omega_rad))

def parse_first(val):
    s = str(val).strip()
    if s.startswith("(") or s.startswith("["):
        toks = [x.strip() for x in s[1:-1].split(",") if x.strip() not in ("", "null", "NaN", "nan")]
        return float(toks[0]) if toks else np.nan
    try:
        return float(s)
    except Exception:
        return np.nan

df_rv = pd.read_csv("work/data/gaia_EPOCH_RVS_SINGLE_DATAMODEL_GAIA.bin")
df_astA = pd.read_csv("work/data/gaia_EPOCH_ASTROMETRY_A.bin")
df_astA["scan_pa_deg"] = df_astA["scan_pos_angle"].apply(parse_first)
T_REF = 2739.375
dfA = df_rv[(df_rv["source_id"] == 2499706292378631040) & (df_rv["rv_validity_flag"] == True)].merge(
    df_astA[["transit_id", "scan_pa_deg"]], on="transit_id", how="left"
).sort_values("obs_time_rv").reset_index(drop=True)
stA = dfA["radial_velocity_status"].values.astype(np.int64)
debA = ((stA >> 56) & 1) == 1
ambA = (((stA >> 2) & 1) | ((stA >> 8) & 1) | ((stA >> 11) & 1)) == 1
acA = np.abs(3.4507 * np.sin(np.radians(dfA["scan_pa_deg"].values - 154.88)))
cleanA = (~debA) & (~ambA) & (acA > 1.8)

# --- FIGURE 1 v2: RV Fit Sensitivity Forest Plot ---
fig, ax = plt.subplots(figsize=(9.5, 5.2))
labels = [
    "All epochs (26/27), 7p free K_out (1394 d)",
    "All epochs (26/27), 1427 d OrbAltMult",
    "All epochs (26/27), K_out = 4.13 fixed",
    "All epochs (26/27), circular inner (e_in=0)",
    "All epochs (26/27), robust soft_l1 loss",
    "All epochs + 0.5 km/s diff. sys. floor",
    "All epochs + 0.5 km/s per-star sys. floor",
    "bit56=0 (12/13), fixed shape (v1)",
    "bit56=0 (12/13), MC shape-propagated",
    "bit56=0 (12/13), FREE 7p fit",
    "bit56=0 & no ambiguity bits (11/13)",
    "Demonstrably clean (bit56=0, no ambig, |AC|>1.8\", 9/10)",
]
vals = [3.79, 3.77, 3.33, 3.60, 3.98, 3.79, 3.79, 3.22, 3.31, 2.64, 2.81, 2.64]
errs = [0.57, 0.57, 0.55, 0.53, 0.77, 0.76, 0.91, 0.66, 0.78, 1.23, 0.61, 0.68]
cols = ["#d62728"]*7 + ["#ff7f0e"]*2 + ["#1f77b4"]*3
y = np.arange(len(labels))[::-1]

ax.axvspan(0, 2.208, color="#1b9e77", alpha=0.14, label="Bound region at $z=0$ ($|\\Delta v_r| < 2.21$ km/s)")
ax.axvline(2.208, color="#1b9e77", lw=2.0, ls="-")
ax.axvline(1.418, color="#7570b3", lw=1.4, ls="--", label="Bound limit at $z = r_\\perp$ ($1.42$ km/s)")
for yi, v, e, c in zip(y, vals, errs, cols):
    ax.errorbar(v, yi, xerr=e, fmt="o", color=c, ms=6.5, capsize=3.5, lw=1.6)
ax.set_yticks(y)
ax.set_yticklabels(labels)
ax.set_xlim(0.5, 5.2)
ax.set_xlabel("Differential Systemic Radial Velocity $\\Delta\\gamma = \\gamma_A - \\gamma_B$ (km/s)")
ax.set_title("Fit & Deblending Sensitivity of $\\Delta\\gamma = \\gamma_A - \\gamma_B$ (Gaia DR4 Epoch RVs)")
ax.legend(loc="lower right", framealpha=0.92)
plt.tight_layout()
plt.savefig("work/figures/fig1_v2_rv_sensitivity_forest.png", dpi=180)
plt.close()

# --- FIGURE 2 v2: Reconciled Velocity Budget with Demonstrably Clean Point ---
fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
GM_AU_KMS2 = 887.128397
M_tot, r_proj, dv_tan = 2.501, 453.75, 2.2144
v_esc_proj = math.sqrt(2 * GM_AU_KMS2 * M_tot / r_proj)
theta = np.linspace(0, np.pi/2, 200)

ax = axes[0]
for zr, ls, col, lbl in [
    (0.0, "-", "#1b9e77", "$z = 0$ ($r=454$ AU, $v_{esc}=3.13$ km/s)"),
    (0.5, "--", "#386cb0", "$z = 0.5 r_\\perp$ ($r=507$ AU, $v_{esc}=2.96$ km/s)"),
    (1.0, "-.", "#7570b3", "$z = 1.0 r_\\perp$ ($r=642$ AU, $v_{esc}=2.63$ km/s)"),
    (1.5, ":", "#e7298a", "$z = 1.5 r_\\perp$ ($r=818$ AU, $v_{esc}=2.33$ km/s)"),
]:
    ve = math.sqrt(2 * GM_AU_KMS2 * M_tot / (r_proj * math.sqrt(1 + zr**2)))
    ax.plot(ve * np.cos(theta), ve * np.sin(theta), ls=ls, color=col, lw=1.8, label=lbl)
ax.fill_between(v_esc_proj * np.cos(theta), 0, v_esc_proj * np.sin(theta), color="#1b9e77", alpha=0.08)
ax.errorbar(dv_tan, 3.79, xerr=0.023, yerr=0.57, fmt="D", color="#d62728", ms=6.5, capsize=3.5, lw=1.5,
            label="All epochs ($\\Delta\\gamma=+3.79\\pm0.57$ km/s)")
ax.errorbar(dv_tan + 0.05, 3.31, xerr=0.023, yerr=0.78, fmt="s", color="#ff7f0e", ms=6.0, capsize=3.5, lw=1.5,
            label="bit56=0, shape-prop. ($+3.31\\pm0.78$ km/s)")
ax.errorbar(dv_tan + 0.10, 2.64, xerr=0.023, yerr=0.68, fmt="o", color="#1f77b4", ms=6.5, capsize=3.5, lw=1.6,
            label="Demonstrably clean 9/10 ($+2.64\\pm0.68$ km/s)")
ax.set_xlim(0, 3.6); ax.set_ylim(0, 5.0)
ax.set_xlabel("Tangential Relative Speed $\\Delta v_{\\mathrm{tan}}$ (km/s)")
ax.set_ylabel("Differential Systemic RV $\\Delta\\gamma = \\gamma_A - \\gamma_B$ (km/s)")
ax.set_title("Outer Pair Velocity Budget vs. Escape Speed (v2)")
ax.legend(loc="upper left", fontsize=7.6, framealpha=0.92)

ax = axes[1]
z_grid = np.linspace(0, 900, 300)
ve_grid = np.sqrt(2 * GM_AU_KMS2 * M_tot / np.sqrt(r_proj**2 + z_grid**2))
dvr_max_grid = np.sqrt(np.maximum(0.0, ve_grid**2 - dv_tan**2))
ax.plot(z_grid, ve_grid, "--", color="#386cb0", lw=1.8, label="$v_{\\mathrm{esc}}(r)$")
ax.plot(z_grid, dvr_max_grid, "-", color="#1b9e77", lw=2.2, label="Max bound $|\\Delta v_r|_{\\max}(z)$")
ax.fill_between(z_grid, 0, dvr_max_grid, color="#1b9e77", alpha=0.12, label="Bound region ($E_{\\mathrm{tot}} < 0$)")
ax.axhspan(3.79 - 0.57, 3.79 + 0.57, color="#d62728", alpha=0.12)
ax.axhline(3.79, color="#d62728", lw=1.5, label="All epochs ($+3.79 \\pm 0.57$ km/s)")
ax.axhspan(2.64 - 0.68, 2.64 + 0.68, color="#1f77b4", alpha=0.12)
ax.axhline(2.64, color="#1f77b4", lw=1.5, ls="--", label="Demonstrably clean ($+2.64 \\pm 0.68$ km/s)")
ax.axvline(783.2, color="gray", ls=":", lw=1.2, label="$|z|_{\\max} = 783$ AU")
ax.set_xlim(0, 900); ax.set_ylim(0, 5.0)
ax.set_xlabel("Unknown Line-of-Sight Separation $|z|$ (AU)")
ax.set_ylabel("Speed (km/s)")
ax.set_title("Bounded Sensitivity to Line-of-Sight Separation (v2)")
ax.legend(loc="upper right", fontsize=7.6, framealpha=0.92)
plt.tight_layout()
plt.savefig("work/figures/fig2_v2_velocity_budget_reconciled.png", dpi=180)
plt.close()

# --- FIGURE 3 v2: 2MASS Exact Uncertainty + Sky Geometry ---
fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
ax = axes[0]
ep_arr = np.array([1998.748, 2000.000, 2015.500, 2016.000, 2017.500])
dra_arr = np.array([1.5298, 1.5002, 1.4720, 1.4711, 1.4647])
err_arr = np.array([0.1414, 0.2466, 0.002, 0.002, 0.0005])
t_line = np.linspace(1997, 2020, 100)
ax.plot(t_line, 1.4647 + (-3.5266) * 1e-3 * (t_line - 2017.5), "-", color="#1f77b4", lw=1.6,
        label="Gaia DR4 $\\Delta\\mu_{\\alpha}^*(B-A) = -3.53$ mas/yr")
ax.plot(t_line, np.full_like(t_line, 1.4647), "--", color="gray", lw=1.2, label="Zero relative motion ($\\Delta\\mu = 0$)")
ax.errorbar(ep_arr, dra_arr, yerr=err_arr, fmt="o", color="#1f77b4", ms=6, capsize=3.5,
            label="Observed $\\Delta\\alpha^*(B-A)$ (2MASS $\\pm 141$ mas)")
ax.set_xlabel("Observation Epoch (Year)")
ax.set_ylabel("Relative RA Separation $\\Delta\\alpha^* (B - A)$ (arcsec)")
ax.set_title("19-Year Relative Astrometry (Exact 2MASS Error = $\\pm 7.54$ mas/yr)")
ax.legend(loc="lower left", fontsize=7.8, framealpha=0.9)

ax = axes[1]
ax.plot(0, 0, "*", color="#1f77b4", ms=14, label="Component A ($G=11.74$, triple, bit54=0)")
ax.plot(1.4647, -3.1244, "*", color="#2ca02c", ms=13, label="Component B ($G=12.04$, binary, bit54=1)")
ang = np.linspace(0, 2*np.pi, 200)
ax.plot(1.4647 + 1.65*np.cos(ang), -3.1244 + 1.65*np.sin(ang), "--", color="#ff7f0e", lw=1.6, label="LAMOST fiber (3.3\" dia, ObsID 381113065)")
ax.errorbar((37.550791-37.551057)*math.cos(math.radians(-1.019))*3600, (-1.017906-(-1.018565))*3600,
            xerr=2.0, yerr=2.0, fmt="x", color="#9467bd", ms=8, capsize=3, label="4XMM J023012.1-010104 (~2\" pos err)")
ax.annotate("3.451\" (453.8 AU)\nPA = 154.88°", xy=(0.73, -1.56), xytext=(2.2, -0.8),
            arrowprops=dict(arrowstyle="->", color="gray"), fontsize=8.5)
ax.set_xlim(4.5, -3.5); ax.set_ylim(-5.5, 5.2); ax.set_aspect("equal")
ax.set_xlabel("$\\Delta\\alpha^*$ (arcsec, East left)"); ax.set_ylabel("$\\Delta\\delta$ (arcsec, North up)")
ax.set_title("Sky Geometry & Spectroscopic Blending Risk")
ax.legend(loc="lower left", fontsize=7.6, framealpha=0.9)
plt.tight_layout()
plt.savefig("work/figures/fig3_v2_twomass_uncertainty_and_geometry.png", dpi=180)
plt.close()
print("Generated all 3 v2 figures cleanly.")
