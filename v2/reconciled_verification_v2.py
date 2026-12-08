#!/usr/bin/env python3
"""
Reconciled Independent Verification Script (v2) for SDSS J023012.18-010106.8
Gaia DR4 Candidate Hierarchical Quintuple (A: 2499706292378631040, B: 2499706288084200832)

Addresses all audit items:
  1. Official Gaia DR4 radial_velocity_status bit audit (bits 54, 55, 56 + ambiguity bits 2, 8, 11)
     and distinction between deblended/reblended vs. demonstrably clean transits.
  2. Full orbital-shape uncertainty propagation (MC over full-sample covariance + outer orbit errors),
     free-parameter subset refits, phase coverage diagnostics, robust loss, circular inner orbit,
     fixed K_out=4.13 km/s, 1427.2 d ephemeris, and leave-one-out jackknife.
  3. Explicit distinction between residual offset and subset-fitted systemic-velocity offset.
  4. Explicit Δγ = γ_A - γ_B sign convention and consistent 0.5 km/s systematic floor propagation
     (both differential 0.5 km/s and per-star 0.5 km/s -> 0.707 km/s on Δγ).
  5. Exact 2MASS PSC astrometric error propagation (err_maj=0.10", err_min=0.06", err_ang=90 deg).
  6. Strictly model-conditional Monte Carlo bound fractions (no unconditioned physical probabilities).
  7. Exact reconciliation against primary Gaia DR4 rows (point sum M_tot = 2.491 vs. asymmetric MC median 2.501).
"""

import json
import math
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy import stats

# IAU 2015 constants
GM_SUN_M3_S2 = 1.3271244e20
AU_M = 149597870700.0
YR_S = 365.25 * 86400.0
AU_YR_TO_KMS = AU_M / YR_S / 1000.0          # 4.740470463533349
GM_SUN_AU_KMS2 = GM_SUN_M3_S2 / AU_M / 1e6   # 887.128397... AU * (km/s)^2
T_REF_DR4 = 2739.375                          # J2017.5 in Gaia TCB days (JD - 2455197.5)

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

def largest_phase_gap(t, P, T0):
    ph = np.sort(((t - T0) / P) % 1.0)
    if len(ph) < 2:
        return 1.0
    gaps = np.diff(np.append(ph, ph[0] + 1.0))
    return float(np.max(gaps))

# Load primary raw data
with open("work/data/gaia_live_query.json") as f:
    gaia_live = json.load(f)

df_rv = pd.read_csv("work/data/gaia_EPOCH_RVS_SINGLE_DATAMODEL_GAIA.bin")
df_astA = pd.read_csv("work/data/gaia_EPOCH_ASTROMETRY_A.bin")
df_astB = pd.read_csv("work/data/gaia_EPOCH_ASTROMETRY_B.bin")
df_astA["scan_pa_deg"] = df_astA["scan_pos_angle"].apply(parse_first)
df_astB["scan_pa_deg"] = df_astB["scan_pos_angle"].apply(parse_first)

# Primary Gaia DR4 rows
gs_A = [r for r in gaia_live["gaiadr4.gaia_source"] if r["source_id"] == 2499706292378631040][0]
gs_B = [r for r in gaia_live["gaiadr4.gaia_source"] if r["source_id"] == 2499706288084200832][0]
orb_A = [r for r in gaia_live["gaiadr4.nss_two_body_orbit"] if r["source_id"] == 2499706292378631040 and r["solution_type"] == "Orbital"][0]
sb1_A = [r for r in gaia_live["gaiadr4.nss_two_body_orbit"] if r["source_id"] == 2499706292378631040 and r["solution_type"] == "SB1"][0]
mult_A = gaia_live["gaiadr4.nss_multiple_orbits"][0]
orb_B = [r for r in gaia_live["gaiadr4.nss_two_body_orbit"] if r["source_id"] == 2499706288084200832 and r["solution_type"] == "OrbitalAlternative"][0]
sb1_B = [r for r in gaia_live["gaiadr4.nss_two_body_orbit"] if r["source_id"] == 2499706288084200832 and r["solution_type"] == "SB1"][0]

# Sky geometry (orbital-corrected J2017.5)
cosd = math.cos(math.radians(0.5 * (gs_A["dec"] + orb_B["dec"])))
d_ra_arcsec = (orb_B["ra"] - gs_A["ra"]) * cosd * 3600.0
d_dec_arcsec = (orb_B["dec"] - gs_A["dec"]) * 3600.0
sep_arcsec = math.hypot(d_ra_arcsec, d_dec_arcsec)
pa_AB_deg = math.degrees(math.atan2(d_ra_arcsec, d_dec_arcsec)) % 360.0

# Merge epoch RVs with epoch astrometry scan angles
dfA = df_rv[(df_rv["source_id"] == 2499706292378631040) & (df_rv["rv_validity_flag"] == True)].merge(
    df_astA[["transit_id", "scan_pa_deg"]], on="transit_id", how="left"
).sort_values("obs_time_rv").reset_index(drop=True)

dfB = df_rv[(df_rv["source_id"] == 2499706288084200832) & (df_rv["rv_validity_flag"] == True)].merge(
    df_astB[["transit_id", "scan_pa_deg"]], on="transit_id", how="left"
).sort_values("obs_time_rv").reset_index(drop=True)

for d in (dfA, dfB):
    st = d["radial_velocity_status"].values.astype(np.int64)
    d["bit54_ast_corr"] = ((st >> 54) & 1) == 1
    d["bit55_reblended"] = ((st >> 55) & 1) == 1
    d["bit56_deblended"] = ((st >> 56) & 1) == 1
    d["ambig_any"] = (((st >> 2) & 1) | ((st >> 5) & 1) | ((st >> 8) & 1) | ((st >> 11) & 1) | ((st >> 20) & 1)) == 1
    ang = np.radians(d["scan_pa_deg"] - pa_AB_deg)
    d["ac_sep_arcsec"] = np.abs(sep_arcsec * np.sin(ang))
    # Demonstrably clean: not reblended (bit55=0), not deblended (bit56=0), no ambiguity bits, AND |AC_sep| > 1.8"
    d["clean_strict"] = (~d["bit55_reblended"]) & (~d["bit56_deblended"]) & (~d["ambig_any"]) & (d["ac_sep_arcsec"] > 1.8)
    d["clean_noambig"] = (~d["bit55_reblended"]) & (~d["bit56_deblended"]) & (~d["ambig_any"])

print("=== 1. OFFICIAL GAIA DR4 radial_velocity_status BIT AUDIT ===")
for lbl, d in [("A", dfA), ("B", dfB)]:
    print(f"Component {lbl} (n={len(d)} valid):")
    print(f"  bit54 (hasAstrometricMotionCorrected): {d['bit54_ast_corr'].sum()}/{len(d)}")
    print(f"  bit55 (IsAtLeastOneStripReblended):    {d['bit55_reblended'].sum()}/{len(d)}")
    print(f"  bit56 (IsAtLeastOneStripDeblended):    {d['bit56_deblended'].sum()}/{len(d)}")
    print(f"  ambiguous RV bits (2,5,8,11,20):       {d['ambig_any'].sum()}/{len(d)} (of which bit56=0: {(d['ambig_any'] & ~d['bit56_deblended']).sum()})")
    print(f"  bit56=0 & no ambiguity bits:           {d['clean_noambig'].sum()}/{len(d)}")
    print(f"  demonstrably clean (bit56=0, no ambig, |AC|>1.8\"): {d['clean_strict'].sum()}/{len(d)}")
    print(f"  missing scan_pa_deg (NaN):             {d['scan_pa_deg'].isna().sum()}/{len(d)}")

tA, rvA, errA = dfA["obs_time_rv"].values - T_REF_DR4, dfA["radial_velocity"].values, dfA["radial_velocity_error"].values
tB, rvB, errB = dfB["obs_time_rv"].values - T_REF_DR4, dfB["radial_velocity"].values, dfB["radial_velocity_error"].values

# Outer orbit ephemeris (Orbital)
P_out, eP_out = orb_A["period"], orb_A["period_error"]
T0_out, eT0_out = orb_A["t_periastron"], orb_A["t_periastron_error"]
e_out, ee_out = orb_A["eccentricity"], orb_A["eccentricity_error"]
w_out, ew_out = math.radians(orb_A["arg_periastron"]), math.radians(orb_A["arg_periastron_error"])

# --- 2. FULL-SAMPLE FITS FOR A AND B ---
def fit_A_7p(t, rv, err, P_o=P_out, T0_o=T0_out, e_o=e_out, w_o=w_out, loss="linear", unweighted=False):
    w_err = np.ones_like(err) if unweighted else err
    def res(p):
        g, Kin, T0in, ein, win, Pin, Kout = p
        return (rv - (g + kepler_rv(t, Pin, T0in, ein, win, Kin) + kepler_rv(t, P_o, T0_o, e_o, w_o, Kout))) / w_err
    f = least_squares(res, [38.0, 11.0, 4.68, 0.13, math.radians(303.8), 15.064, 3.0],
                      bounds=([0, 0, -20, 0, -2*np.pi, 14.9, 0.0], [100, 30, 20, 0.85, 2*np.pi, 15.2, 20.0]),
                      loss=loss)
    chi2 = float(np.sum(((rv - (f.x[0] + kepler_rv(t, f.x[5], f.x[2], f.x[3], f.x[4], f.x[1]) + kepler_rv(t, P_o, T0_o, e_o, w_o, f.x[6]))) / err)**2))
    dof = len(t) - 7
    J = f.jac
    try:
        cov_raw = np.linalg.inv(J.T @ J)
        scale = max(1.0, chi2 / dof) if dof > 0 else 1.0
        cov = cov_raw * scale
        sig = np.sqrt(np.diag(cov))
    except Exception:
        cov = np.full((7, 7), np.nan)
        sig = np.full(7, np.nan)
    return f.x, sig, cov, chi2, dof

def fit_B_6p(t, rv, err):
    def res(p):
        g, K, T0, e, w, P = p
        return (rv - (g + kepler_rv(t, P, T0, e, w, K))) / err
    f = least_squares(res, [34.22, 5.53, -63.72, 0.585, math.radians(11.56), 307.33],
                      bounds=([0, 0, -200, 0, -2*np.pi, 300], [100, 30, 200, 0.95, 2*np.pi, 315]))
    chi2 = float(np.sum(f.fun**2))
    dof = len(t) - 6
    cov = np.linalg.inv(f.jac.T @ f.jac) * max(1.0, chi2 / dof)
    sig = np.sqrt(np.diag(cov))
    return f.x, sig, cov, chi2, dof

xA_full, sA_full, covA_full, cA_full, dA_full = fit_A_7p(tA, rvA, errA)
xB_full, sB_full, covB_full, cB_full, dB_full = fit_B_6p(tB, rvB, errB)

# Fit B with fixed astrometric (P, T0, e)
def fit_B_3p(t, rv, err):
    def res(p):
        g, K, w = p
        return (rv - (g + kepler_rv(t, orb_B["period"], orb_B["t_periastron"], orb_B["eccentricity"], w, K))) / err
    f = least_squares(res, [34.22, 5.4, math.radians(10.0)])
    chi2 = float(np.sum(f.fun**2))
    dof = len(t) - 3
    cov = np.linalg.inv(f.jac.T @ f.jac) * max(1.0, chi2 / dof)
    return f.x, np.sqrt(np.diag(cov)), chi2, dof

xB_ast, sB_ast, cB_ast, dB_ast = fit_B_3p(tB, rvB, errB)

print("\n=== 2. FULL-SAMPLE FITS & PHASE COVERAGE DIAGNOSTICS ===")
print(f"A (all 26, 7p): gamma_A = {xA_full[0]:.3f} +/- {sA_full[0]:.3f}, K_in = {xA_full[1]:.2f}, K_out = {xA_full[6]:.2f} +/- {sA_full[6]:.2f}, chi2 = {cA_full:.2f}/{dA_full}")
print(f"B (all 27, 6p): gamma_B = {xB_full[0]:.3f} +/- {sB_full[0]:.3f}, K_B  = {xB_full[1]:.2f} +/- {sB_full[1]:.2f}, chi2 = {cB_full:.2f}/{dB_full}")
print(f"Delta_gamma (A - B, all epochs) = {xA_full[0] - xB_full[0]:+.3f} +/- {math.hypot(sA_full[0], sB_full[0]):.3f} km/s")

# Phase coverage of subsets
for lbl, mask in [
    ("A all (n=26)", np.ones(len(tA), dtype=bool)),
    ("A bit56=0 (n=12)", ~dfA["bit56_deblended"].values),
    ("A bit56=1 (n=14)", dfA["bit56_deblended"].values),
    ("A bit56=0 & no_ambig (n=11)", dfA["clean_noambig"].values),
    ("A strict clean |AC|>1.8\" (n=9)", dfA["clean_strict"].values),
]:
    gap_in = largest_phase_gap(tA[mask], xA_full[5], xA_full[2])
    gap_out = largest_phase_gap(tA[mask], P_out, T0_out)
    print(f"  Phase gap {lbl:32s}: inner 15d max_gap={gap_in:.3f}, outer 1394d max_gap={gap_out:.3f}")

# --- 3. DISTINGUISH RESIDUAL OFFSET VS SUBSET-FITTED SYSTEMIC-VELOCITY OFFSET ---
modA_full = xA_full[0] + kepler_rv(tA, xA_full[5], xA_full[2], xA_full[3], xA_full[4], xA_full[1]) + kepler_rv(tA, P_out, T0_out, e_out, w_out, xA_full[6])
residA = rvA - modA_full
m_debA = dfA["bit56_deblended"].values
w_u, w_d = 1.0 / errA[~m_debA]**2, 1.0 / errA[m_debA]**2
res_u = np.sum(w_u * residA[~m_debA]) / np.sum(w_u)
eres_u = 1.0 / math.sqrt(np.sum(w_u))
res_d = np.sum(w_d * residA[m_debA]) / np.sum(w_d)
eres_d = 1.0 / math.sqrt(np.sum(w_d))
print("\n=== 3. RESIDUAL OFFSET vs. SUBSET-FITTED SYSTEMIC-VELOCITY OFFSET ===")
print(f"  Quantity 1 (Full-model residual offset, bit56=1 minus bit56=0): {res_d - res_u:+.3f} +/- {math.hypot(eres_d, eres_u):.3f} km/s")
print(f"    (bit56=0 weighted mean resid = {res_u:+.3f} +/- {eres_u:.3f}; bit56=1 = {res_d:+.3f} +/- {eres_d:.3f})")

# --- 4. DOES 3.22 +/- 0.66 SURVIVE? FULL FIT SENSITIVITY & ORBITAL-SHAPE UNCERTAINTY PROPAGATION ---
print("\n=== 4. SENSITIVITY MATRIX & ORBITAL-SHAPE UNCERTAINTY PROPAGATION ===")

# 4a. Naive fixed-shape 3-param subset fit (reproducing v1's 3.22 +/- 0.66)
def fit_A_3p_fixed(t, rv, err, Pin, T0in, ein, win, Po=P_out, T0o=T0_out, eo=e_out, wo=w_out):
    def res(p):
        g, Kin, Kout = p
        return (rv - (g + kepler_rv(t, Pin, T0in, ein, win, Kin) + kepler_rv(t, Po, T0o, eo, wo, Kout))) / err
    f = least_squares(res, [38.0, 11.0, 2.8], bounds=([0, 0, 0], [100, 30, 20]))
    chi2 = float(np.sum(f.fun**2))
    dof = len(t) - 3
    cov = np.linalg.inv(f.jac.T @ f.jac) * max(1.0, chi2 / dof)
    return f.x, np.sqrt(np.diag(cov)), chi2, dof

xAu_3p, sAu_3p, cAu_3p, dAu_3p = fit_A_3p_fixed(tA[~m_debA], rvA[~m_debA], errA[~m_debA], xA_full[5], xA_full[2], xA_full[3], xA_full[4])
xAd_3p, sAd_3p, cAd_3p, dAd_3p = fit_A_3p_fixed(tA[m_debA], rvA[m_debA], errA[m_debA], xA_full[5], xA_full[2], xA_full[3], xA_full[4])
m_debB = dfB["bit56_deblended"].values
xBu_3p, sBu_3p, cBu_3p, dBu_3p = fit_B_3p(tB[~m_debB], rvB[~m_debB], errB[~m_debB])
xBd_3p, sBd_3p, cBd_3p, dBd_3p = fit_B_3p(tB[m_debB], rvB[m_debB], errB[m_debB])

print(f"  Quantity 2 (Subset-fitted gamma_A offset, bit56=1 minus bit56=0): {xAd_3p[0] - xAu_3p[0]:+.3f} +/- {math.hypot(sAd_3p[0], sAu_3p[0]):.3f} km/s")
print(f"  Quantity 3 (Subset-fitted Delta_gamma offset, bit56=1 minus bit56=0): {(xAd_3p[0]-xBd_3p[0]) - (xAu_3p[0]-xBu_3p[0]):+.3f} km/s")

# 4b. Propagate FULL-SAMPLE orbital-shape covariance + outer astrometric orbit uncertainty into bit56=0 subset!
rng = np.random.default_rng(2026)
N_shape = 1000
gA_u_draws = []
for _ in range(N_shape):
    p_draw = rng.multivariate_normal(xA_full, covA_full)
    # Clamp eccentricity to physical [0, 0.85]
    ein_d = float(np.clip(p_draw[3], 0.0, 0.85))
    Po_d = rng.normal(P_out, eP_out)
    T0o_d = rng.normal(T0_out, eT0_out)
    eo_d = float(np.clip(rng.normal(e_out, ee_out), 0.0, 0.8))
    wo_d = rng.normal(w_out, ew_out)
    xf, sf, _, _ = fit_A_3p_fixed(tA[~m_debA], rvA[~m_debA], errA[~m_debA], p_draw[5], p_draw[2], ein_d, p_draw[4], Po_d, T0o_d, eo_d, wo_d)
    # Also add conditional statistical draw
    gA_u_draws.append(rng.normal(xf[0], sf[0]))
gA_u_draws = np.array(gA_u_draws)
gA_u_prop_med = float(np.median(gA_u_draws))
gA_u_prop_std = float(np.std(gA_u_draws))
dg_u_prop = gA_u_prop_med - xBu_3p[0]
edg_u_prop = math.hypot(gA_u_prop_std, sBu_3p[0])

# 4c. Completely FREE 7-parameter fit on bit56=0 subset alone (n=12, dof=5)
xAu_7p, sAu_7p, _, cAu_7p, dAu_7p = fit_A_7p(tA[~m_debA], rvA[~m_debA], errA[~m_debA])

# 4d. Strictly clean subset (bit56=0 & no ambiguity bits, n=11) with shape-propagated uncertainty
m_noamb = dfA["clean_noambig"].values
xA_na, sA_na, cA_na, dA_na = fit_A_3p_fixed(tA[m_noamb], rvA[m_noamb], errA[m_noamb], xA_full[5], xA_full[2], xA_full[3], xA_full[4])

# 4e. Demonstrably clean subset (bit56=0, no ambig, |AC|>1.8", n=9 for A, n=10 for B)
m_strA = dfA["clean_strict"].values
m_strB = dfB["clean_strict"].values
xA_str, sA_str, cA_str, dA_str = fit_A_3p_fixed(tA[m_strA], rvA[m_strA], errA[m_strA], xA_full[5], xA_full[2], xA_full[3], xA_full[4])
xB_str, sB_str, cB_str, dB_str = fit_B_3p(tB[m_strB], rvB[m_strB], errB[m_strB])

# 4f. Circular inner orbit (e_in = 0) on all 26 epochs of A
def fit_A_circ(t, rv, err):
    def res(p):
        g, Kin, T0in, Pin, Kout = p
        return (rv - (g + kepler_rv(t, Pin, T0in, 0.0, 0.0, Kin) + kepler_rv(t, P_out, T0_out, e_out, w_out, Kout))) / err
    f = least_squares(res, [38.0, 11.0, 4.0, 15.064, 3.0], bounds=([0, 0, -20, 14.9, 0.0], [100, 30, 20, 15.2, 20.0]))
    chi2 = float(np.sum(f.fun**2))
    dof = len(t) - 5
    sig = np.sqrt(np.diag(np.linalg.inv(f.jac.T @ f.jac) * max(1.0, chi2 / dof)))
    return f.x, sig, chi2, dof

xA_circ, sA_circ, cA_circ, dA_circ = fit_A_circ(tA, rvA, errA)

# 4g. Robust (soft_l1) 7p fit on all 26 epochs
xA_rob, sA_rob, _, cA_rob, dA_rob = fit_A_7p(tA, rvA, errA, loss="soft_l1")

# 4h. Unweighted 7p fit on all 26 epochs
xA_unw, sA_unw, _, cA_unw, dA_unw = fit_A_7p(tA, rvA, errA, unweighted=True)

# 4i. 1427.2 d OrbitalAlternativeMultiple ephemeris on all 26 epochs
xA_1427, sA_1427, _, cA_1427, dA_1427 = fit_A_7p(
    tA, rvA, errA, P_o=mult_A["period"], T0_o=mult_A["t_periastron"], e_o=mult_A["eccentricity"], w_o=math.radians(mult_A["arg_periastron"])
)

# 4j. Fixed K_out = 4.13 km/s on all 26 epochs
def fit_A_fixK(t, rv, err, Kfix=4.13):
    def res(p):
        g, Kin, T0in, ein, win, Pin = p
        return (rv - (g + kepler_rv(t, Pin, T0in, ein, win, Kin) + kepler_rv(t, P_out, T0_out, e_out, w_out, Kfix))) / err
    f = least_squares(res, [38.0, 11.0, 4.68, 0.13, math.radians(303.8), 15.064],
                      bounds=([0, 0, -20, 0, -2*np.pi, 14.9], [100, 30, 20, 0.85, 2*np.pi, 15.2]))
    chi2 = float(np.sum(f.fun**2))
    dof = len(t) - 6
    sig = np.sqrt(np.diag(np.linalg.inv(f.jac.T @ f.jac) * max(1.0, chi2 / dof)))
    return f.x, sig, chi2, dof

xA_fixK, sA_fixK, cA_fixK, dA_fixK = fit_A_fixK(tA, rvA, errA, 4.13)

# 4k. Leave-one-out jackknife on all 26 epochs of A
loo_gA = []
for i in range(len(tA)):
    mask = np.ones(len(tA), dtype=bool)
    mask[i] = False
    xi, _, _, _, _ = fit_A_7p(tA[mask], rvA[mask], errA[mask])
    loo_gA.append(xi[0])
loo_gA = np.array(loo_gA)

rows_sens = [
    ("All epochs (26/27), 7p free K_out (1394.4 d)", xA_full[0], sA_full[0], xB_full[0], sB_full[0], cA_full, dA_full),
    ("All epochs (26/27), 1427.2 d OrbAltMult", xA_1427[0], sA_1427[0], xB_full[0], sB_full[0], cA_1427, dA_1427),
    ("All epochs (26/27), K_out=4.13 fixed", xA_fixK[0], sA_fixK[0], xB_full[0], sB_full[0], cA_fixK, dA_fixK),
    ("All epochs (26/27), circular inner (e_in=0)", xA_circ[0], sA_circ[0], xB_full[0], sB_full[0], cA_circ, dA_circ),
    ("All epochs (26/27), robust soft_l1 loss", xA_rob[0], sA_rob[0], xB_full[0], sB_full[0], cA_rob, dA_rob),
    ("All epochs (26/27), unweighted", xA_unw[0], sA_unw[0], xB_full[0], sB_full[0], cA_unw, dA_unw),
    ("bit56=0 (12/13), fixed full-sample shape (v1)", xAu_3p[0], sAu_3p[0], xBu_3p[0], sBu_3p[0], cAu_3p, dAu_3p),
    ("bit56=0 (12/13), MC-propagated shape uncert.", gA_u_prop_med, gA_u_prop_std, xBu_3p[0], sBu_3p[0], cAu_3p, dAu_3p),
    ("bit56=0 (12/13), completely FREE 7p fit", xAu_7p[0], sAu_7p[0], xBu_3p[0], sBu_3p[0], cAu_7p, dAu_7p),
    ("bit56=0 & no ambiguity bits (11/13)", xA_na[0], sA_na[0], xBu_3p[0], sBu_3p[0], cA_na, dA_na),
    ("Demonstrably clean (bit56=0, no ambig, |AC|>1.8\", 9/10)", xA_str[0], sA_str[0], xB_str[0], sB_str[0], cA_str, dA_str),
]
for name, gA, egA, gB, egB, c2, df_i in rows_sens:
    dg = gA - gB
    edg = math.hypot(egA, egB)
    print(f"  {name:56s} | gA={gA:6.2f}+/-{egA:4.2f} | gB={gB:6.2f}+/-{egB:4.2f} | dG={dg:+5.2f}+/-{edg:4.2f} | chi2={c2:5.1f}/{df_i}")
print(f"  Leave-one-out jackknife on A (26 fits): gamma_A range [{loo_gA.min():.2f}, {loo_gA.max():.2f}], median={np.median(loo_gA):.2f} km/s")

# --- 5. MODEL-CONDITIONAL MONTE CARLO BOUND FRACTIONS & SYSTEMATIC FLOOR ---
print("\n=== 5. MODEL-CONDITIONAL MONTE CARLO BOUND FRACTIONS (N=200,000) ===")
N = 200000
rng2 = np.random.default_rng(42)

# Exact point-sum mass vs asymmetric MC mass
M_point = 0.90210426 + 0.2054041 + 0.5*(0.25850207 + 0.27329347) + 0.79261816 + 0.32463852
def draw_asym(med, lo, hi, n):
    z = rng2.standard_normal(n)
    return np.where(z < 0, med + z * (med - lo), med + z * (hi - med))

m_Aa = draw_asym(0.90210426, 0.88549495, 0.9190208, N)
m_Ab = draw_asym(0.2054041, 0.17179804, 0.2671527, N)
m_Ac = rng2.normal(0.5*(0.25850207 + 0.27329347), 0.015, N)
m_Ba = draw_asym(0.79261816, 0.78178513, 0.80362374, N)
m_Bb = draw_asym(0.32463852, 0.27358314, 0.3800248, N)
M_tot = m_Aa + m_Ab + m_Ac + m_Ba + m_Bb

# Weighted parallax of pair (orbital-corrected)
wA = 1.0 / gs_A["parallax_error"]**2
wB = 1.0 / orb_B["parallax_error"]**2
plx_sys = (wA * gs_A["parallax"] + wB * orb_B["parallax"]) / (wA + wB)
e_plx_sys = 1.0 / math.sqrt(wA + wB)
plx_draw = rng2.normal(plx_sys, math.hypot(e_plx_sys, 0.02), N)
d_draw = 1000.0 / plx_draw
r_proj_draw = sep_arcsec * d_draw

cov_pmA = [[gs_A["pmra_error"]**2, gs_A["pmra_pmdec_corr"]*gs_A["pmra_error"]*gs_A["pmdec_error"]],
           [gs_A["pmra_pmdec_corr"]*gs_A["pmra_error"]*gs_A["pmdec_error"], gs_A["pmdec_error"]**2]]
pmA_draw = rng2.multivariate_normal([gs_A["pmra"], gs_A["pmdec"]], cov_pmA, N)
pmB_draw = np.column_stack([rng2.normal(orb_B["pmra"], orb_B["pmra_error"], N),
                            rng2.normal(orb_B["pmdec"], orb_B["pmdec_error"], N)])
dv_tan_draw = np.hypot(pmA_draw[:,0] - pmB_draw[:,0], pmA_draw[:,1] - pmB_draw[:,1]) * 1e-3 * d_draw * AU_YR_TO_KMS
v_esc_proj_draw = np.sqrt(2.0 * GM_SUN_AU_KMS2 * M_tot / r_proj_draw)
dvr_max_z0_draw = np.sqrt(np.maximum(0.0, v_esc_proj_draw**2 - dv_tan_draw**2))

# Isotropic orientation prior: cos(theta) ~ U(0,1) -> sin(theta) = sqrt(1 - u^2) -> r = r_proj / sqrt(1 - u^2)
u = rng2.uniform(0.0, 1.0, N)
v_esc_iso_draw = v_esc_proj_draw * (1.0 - u**2)**0.25

print(f"Point-sum M_tot = {M_point:.4f} M_sun | Asymmetric-MC M_tot median = {np.median(M_tot):.4f} +{np.percentile(M_tot,84)-np.median(M_tot):.4f}/-{np.median(M_tot)-np.percentile(M_tot,16):.4f} M_sun")
print(f"v_esc_proj (point M=2.4907, r=453.75) = {math.sqrt(2*GM_SUN_AU_KMS2*M_point/453.75):.4f} km/s | MC median = {np.median(v_esc_proj_draw):.4f} +/- {np.std(v_esc_proj_draw):.4f} km/s")
print(f"dv_tan (orbital-corrected)            = {np.median(dv_tan_draw):.4f} +/- {np.std(dv_tan_draw):.4f} km/s")
print(f"|dvr|_max (z=0)                       = {np.median(dvr_max_z0_draw):.4f} +/- {np.std(dvr_max_z0_draw):.4f} km/s")

mc_scenarios = [
    ("All epochs (26/27), stat only", xA_full[0] - xB_full[0], math.hypot(sA_full[0], sB_full[0])),
    ("All epochs + 0.5 km/s differential sys floor on dG", xA_full[0] - xB_full[0], math.hypot(sA_full[0], sB_full[0], 0.5)),
    ("All epochs + 0.5 km/s per-star sys floor (0.707 on dG)", xA_full[0] - xB_full[0], math.hypot(sA_full[0], sB_full[0], math.sqrt(2)*0.5)),
    ("bit56=0 (12/13), fixed shape (v1)", xAu_3p[0] - xBu_3p[0], math.hypot(sAu_3p[0], sBu_3p[0])),
    ("bit56=0 (12/13), MC shape-propagated", dg_u_prop, edg_u_prop),
    ("bit56=0 (12/13), MC shape-prop + 0.5 km/s diff sys", dg_u_prop, math.hypot(edg_u_prop, 0.5)),
    ("bit56=0 (12/13), completely FREE 7p fit", xAu_7p[0] - xBu_3p[0], math.hypot(sAu_7p[0], sBu_3p[0])),
    ("Demonstrably clean (bit56=0, no ambig, |AC|>1.8\", 9/10)", xA_str[0] - xB_str[0], math.hypot(sA_str[0], sB_str[0])),
]

mc_out = []
for lbl, dg, edg in mc_scenarios:
    dvr_d = rng2.normal(dg, edg, N)
    v3d_d = np.sqrt(dv_tan_draw**2 + dvr_d**2)
    f_z0 = float(np.mean(v3d_d < v_esc_proj_draw))
    f_iso = float(np.mean(v3d_d < v_esc_iso_draw))
    mc_out.append({"scenario": lbl, "delta_gamma": dg, "e_delta_gamma": edg,
                   "v3d_med": float(np.median(v3d_d)), "v3d_std": float(np.std(v3d_d)),
                   "f_bound_z0": f_z0, "f_bound_iso": f_iso})
    print(f"  {lbl:55s} | dG={dg:+5.2f}+/-{edg:4.2f} | v3D={np.median(v3d_d):4.2f}+/-{np.std(v3d_d):4.2f} | f_bound(z=0)={100*f_z0:5.2f}% | f_bound(iso)={100*f_iso:5.2f}%")

# --- 6. EXACT 2MASS HISTORICAL ASTROMETRY UNCERTAINTY ---
print("\n=== 6. EXACT 2MASS PSC RELATIVE ASTROMETRY UNCERTAINTY ===")
dt_2m = 2017.500 - 1998.748
sig_ra_2m = math.hypot(0.10, 0.10)  # 0.1414" = 141.4 mas (err_maj=0.10" along PA=90 deg = East-West!)
sig_dec_2m = math.hypot(0.06, 0.06) # 0.0849" = 84.9 mas (err_min=0.06" along North-South!)
dra_2m = (37.551143 - 37.550718) * cosd * 3600.0
ddec_2m = (-1.019426 - (-1.018556)) * 3600.0
dpmra_2m = (d_ra_arcsec - dra_2m) * 1000.0 / dt_2m
e_dpmra_2m = (sig_ra_2m * 1000.0) / dt_2m
dpmdec_2m = (d_dec_arcsec - ddec_2m) * 1000.0 / dt_2m
e_dpmdec_2m = (sig_dec_2m * 1000.0) / dt_2m
print(f"  2MASS (1998.748) dRA*(B-A) = {dra_2m:+.4f} +/- {sig_ra_2m:.4f}\", dDec(B-A) = {ddec_2m:+.4f} +/- {sig_dec_2m:.4f}\"")
print(f"  2MASS->Gaia DR4 (18.752 yr) relative PM (B-A):")
print(f"    dpmRA* = {dpmra_2m:+.2f} +/- {e_dpmra_2m:.2f} mas/yr (Gaia DR4 = {orb_B['pmra']-gs_A['pmra']:+.2f} +/- {math.hypot(orb_B['pmra_error'], gs_A['pmra_error']):.2f} mas/yr)")
print(f"    dpmDec = {dpmdec_2m:+.2f} +/- {e_dpmdec_2m:.2f} mas/yr (Gaia DR4 = {orb_B['pmdec']-gs_A['pmdec']:+.2f} +/- {math.hypot(orb_B['pmdec_error'], gs_A['pmdec_error']):.2f} mas/yr)")
print(f"  Conclusion: 2MASS relative-PM precision ({e_dpmra_2m:.2f} mas/yr ~ {e_dpmra_2m*1e-3*131.5*AU_YR_TO_KMS:.2f} km/s) is >2x larger than the signal (3.53 mas/yr); consistent with Gaia DR4 but NOT an independent high-precision confirmation of Delta_v_tan.")

out_json = {
    "point_sum_M_tot": M_point,
    "mc_median_M_tot": float(np.median(M_tot)),
    "sep_arcsec": sep_arcsec,
    "pa_AB_deg": pa_AB_deg,
    "plx_sys": plx_sys,
    "e_plx_sys": e_plx_sys,
    "dv_tan_med": float(np.median(dv_tan_draw)),
    "dv_tan_std": float(np.std(dv_tan_draw)),
    "v_esc_proj_med": float(np.median(v_esc_proj_draw)),
    "v_esc_proj_std": float(np.std(v_esc_proj_draw)),
    "dvr_max_z0_med": float(np.median(dvr_max_z0_draw)),
    "dvr_max_z0_std": float(np.std(dvr_max_z0_draw)),
    "residual_offset_bit56": {"value": float(res_d - res_u), "err": float(math.hypot(eres_d, eres_u))},
    "subset_gammaA_offset_bit56": {"value": float(xAd_3p[0] - xAu_3p[0]), "err": float(math.hypot(sAd_3p[0], sAu_3p[0]))},
    "mc_scenarios": mc_out,
    "twomass_rel_pm": {"dpmra": dpmra_2m, "e_dpmra": e_dpmra_2m, "dpmdec": dpmdec_2m, "e_dpmdec": e_dpmdec_2m},
}
with open("work/data/reconciled_v2_results.json", "w") as f:
    json.dump(out_json, f, indent=2)
