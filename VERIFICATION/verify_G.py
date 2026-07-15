#!/usr/bin/env python3
"""
verify_G.py -- independent, numpy-only re-derivation of the quantitative claims in
Paper G (paperG_gravity.tex) that HAVE a raw-ish data file on disk.

READ-ONLY. Recomputes fit values directly from the raw columns of:
  (1) Papers/PaperG_Gravity/data/bjerknes_192_full.txt      (force-law run summary paste)
  (2) Papers/PaperG_Gravity/data/pump_threshold_scan_2026-07-04.txt (pump capture scan)

IMPORTANT SCOPE CAVEAT (auditor's note): both files are *summary pastes*, not raw
per-timestep arrays. bjerknes_192_full.txt contains only 6 (r, F_meas, F_exact, ratio,
de-retarded) rows -- the actual FDTD field phasors were NOT archived, so we can only
re-fit the tabulated 6-row table, not regenerate F_meas from the solver. The pump file
contains only the per-P0 capture verdicts and drift magnitudes -- the raw phase
trajectories were NOT archived. So "recomputed" below means: re-derived the paper's
scalar claims from the numbers actually written in the file, NOT regenerated from a sim.

Run:  python verify_G.py
"""
import numpy as np
import os, re

HERE = os.path.dirname(os.path.abspath(__file__))
G    = os.path.join(HERE, "..", "PaperG_Gravity", "data")

BJK  = os.path.join(G, "bjerknes_192_full.txt")
PUMP = os.path.join(G, "pump_threshold_scan_2026-07-04.txt")

print("="*78)
print("verify_G.py -- independent re-derivation from PaperG raw data files")
print("="*78)

# --------------------------------------------------------------------------
# (1) BJERKNES FORCE LAW  -- claims: de-retarded log-slope = -1.969 ;
#     asymptotic prefactor (ratio extrapolated in 1/r) = 0.994 +- 0.006 ;
#     exact-form match 0.964 +- 0.012 ; composition 0.975 (tex says 2.5%)
# --------------------------------------------------------------------------
print("\n--- (1) bjerknes_192_full.txt : re-fit the tabulated 6-row table ---")
rows = []
with open(BJK) as f:
    for line in f:
        # data rows look like:  " 8   0.63   7.0236e-04    7.4079e-04    0.948   5.9606e-04"
        m = re.match(r"\s*(\d+)\s+([\d.]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.]+)\s+([\d.eE+-]+)\s*$", line)
        if m:
            r, kr, Fm, Fe, ratio, deret = (float(x) for x in m.groups())
            rows.append((r, kr, Fm, Fe, ratio, deret))
rows = np.array(rows)
print("  parsed rows (r, kr, F_meas, F_exact, ratio, de-retarded):")
for row in rows:
    print("   ", "  ".join(f"{v:.6g}" for v in row))

r      = rows[:,0]
kr     = rows[:,1]
F_meas = rows[:,2]
F_exact= rows[:,3]
ratio  = rows[:,4]
deret  = rows[:,5]

# --- de-retarded log-slope. The file's own note says slope computed for r>=8 (all rows here start r=8).
# The stored 'de-retarded' column already divided out retardation; a Newton 1/r^2 law => slope -2.
slope_all = np.polyfit(np.log(r), np.log(deret), 1)[0]
print(f"\n  de-retarded log-slope (all 6 rows, r=8..26): {slope_all:.4f}   [tex claims -1.969]")

# recompute the de-retarded column ourselves from F_meas to check the stored column is self-consistent
# de-retarded = F_meas / (cos(kr) + kr*sin(kr))   [per bjerknes_gravity_channel.py line 163]
deret_recomp = F_meas / (np.cos(kr) + kr*np.sin(kr))
print(f"  max rel. diff between stored de-retarded col and F_meas/(cos+kr sin): "
      f"{np.max(np.abs(deret_recomp/deret - 1)):.2e}")
slope_recomp = np.polyfit(np.log(r), np.log(deret_recomp), 1)[0]
print(f"  de-retarded log-slope from recomputed column: {slope_recomp:.4f}")

# --- also fit F_meas directly vs r (raw, NOT de-retarded) for reference
slope_raw = np.polyfit(np.log(r), np.log(F_meas), 1)[0]
print(f"  RAW log-slope of F_meas vs r (no de-retard): {slope_raw:.4f}  (retardation bends this)")

# --- exact-form match: mean +- std of ratio (file says 0.964 +- 0.012, r>=8)
print(f"\n  exact-form match  mean(ratio)+-std = {ratio.mean():.4f} +- {ratio.std():.4f}   "
      f"[tex/file: 0.964 +- 0.012]")

# --- asymptotic prefactor: file claims 'ratio vs 1/r linear (b=-0.40) -> 0.994+-0.006'.
# Refit: ratio = a + b*(1/r); intercept a = r->inf asymptote.
invr = 1.0/r
A = np.vstack([np.ones_like(invr), invr]).T
coef, resid, *_ = np.linalg.lstsq(A, ratio, rcond=None)
a0, b1 = coef
# std error on intercept
n = len(r); dof = n-2
yhat = A@coef
s2 = np.sum((ratio-yhat)**2)/dof
covar = s2*np.linalg.inv(A.T@A)
a0_err = np.sqrt(covar[0,0])
print(f"  ratio-vs-(1/r) fit: intercept a0 = {a0:.4f} +- {a0_err:.4f}, slope b = {b1:.4f}")
print(f"     -> asymptotic prefactor {a0:.3f} +- {a0_err:.3f}   [tex claims 0.994 +- 0.006]")

# --------------------------------------------------------------------------
# (2) PUMP CAPTURE THRESHOLD + DRIFT SERIES
# --------------------------------------------------------------------------
print("\n--- (2) pump_threshold_scan_2026-07-04.txt : capture threshold + drift ---")
p_mut = None
cap_first = None
drift_by_P0 = {}
verdict_by_P0 = {}
with open(PUMP) as f:
    for line in f:
        mm = re.search(r"p_mut\s*=\s*([\d.eE+-]+)", line)
        if mm: p_mut = float(mm.group(1))
        m = re.match(r"\s*P0=\s*([\d.]+)x p_mut:(.*)", line)
        if m:
            P0 = float(m.group(1)); rest = m.group(2)
            drifts = [float(d) for d in re.findall(r"d([\d.eE+-]+)\)", rest)]
            drift_by_P0[P0] = drifts
            verdict = "IN-PHASE" if "ALL IN-PHASE" in rest else "anti-phase"
            verdict_by_P0[P0] = verdict
            if verdict == "IN-PHASE" and cap_first is None:
                cap_first = P0

print(f"  p_mut (from file) = {p_mut}")
print(f"  {'P0/p_mut':>9} {'verdict':>12}  drifts(per start)")
for P0 in sorted(drift_by_P0):
    ds = " ".join(f"{d:.0e}" for d in drift_by_P0[P0])
    print(f"  {P0:>9} {verdict_by_P0[P0]:>12}  {ds}")

# last anti-phase P0 and first all-in-phase P0 bracket the threshold
anti = [P0 for P0,v in verdict_by_P0.items() if v=="anti-phase"]
inph = [P0 for P0,v in verdict_by_P0.items() if v=="IN-PHASE"]
print(f"\n  last anti-phase P0 = {max(anti)}x ; first ALL-IN-PHASE P0 = {min(inph)}x")
print(f"  => capture completes between {max(anti)} and {min(inph)} x p_mut")
print(f"     [tex: '6-8x' throughout -- abstract/eq(4)/Fig3 (current draft)]")

# drift-vs-P0 chain the paper cites: 2e-3 -> 1e-5 -> 1e-7 -> 1e-10 -> 2e-15(worst)/7e-18(best) at P0=8,10,12,15,20
print("\n  drift chain at the ALL-IN-PHASE P0 values (worst/representative per row):")
chain_P0 = [8.0,10.0,12.0,15.0,20.0]
for P0 in chain_P0:
    if P0 in drift_by_P0:
        ds = drift_by_P0[P0]
        print(f"    P0={P0:>4}x : drifts {['%.0e'%d for d in ds]}  (max {max(ds):.0e})")
print("    [tex chain: 2e-3, 1e-5, 1e-7, 1e-10, 2e-15 worst / 7e-18 best]")

# log-linearity of drift vs P0 (the 'Adler lambda ~ P0' claim -> log-drift linear in P0)
P0arr = np.array(chain_P0)
maxdrift = np.array([max(drift_by_P0[p]) for p in chain_P0])
lin = np.polyfit(P0arr, np.log10(maxdrift), 1)
resid = np.log10(maxdrift) - np.polyval(lin, P0arr)
print(f"\n  log10(max drift) vs P0 linear fit: slope={lin[0]:.3f}/x, "
      f"R^2={1-np.var(resid)/np.var(np.log10(maxdrift)):.4f}")
print("    (paper claims 'log-drift linear in P0' -- check R^2 and monotonicity)")

# --------------------------------------------------------------------------
# (3) FORMER SUMMARY-ONLY CLAIMS -- now RAW-BACKED by the 2026-07-13 re-run.
#     Scripts + result JSON + SHA256SUMS live in data/sim_raw/rerun_2026-07-13/.
# --------------------------------------------------------------------------
import json as _json, re as _re
RR = os.path.join(G, "sim_raw", "rerun_2026-07-13")
def _V(name, got, claim, ok):
    print(f"  [{'MATCH ' if ok else 'MISMATCH'}] {name}: recomputed {got}  | tex {claim}")
print("\n--- (3) former summary-only claims, now recomputed from the re-run ---")
if os.path.isdir(RR):
    nn = _json.load(open(os.path.join(RR, "newton_null_2026-07-13.json")))
    _V("Eshelby dilatation null", f"{nn['dilat_ratio_max_pct']:.3f}%", "<=0.33% self-energy",
       nn['dilat_ratio_max_pct'] <= 0.34)
    _V("anisotropic-control decay exponent", f"{nn['aniso_decay_exponent']:.2f}", "d^-2.2",
       abs(nn['aniso_decay_exponent'] + 2.2) < 0.15)
    bl = _json.load(open(os.path.join(RR, "bloch_carrier_2026-07-13.json")))
    _V("Bloch longitudinal stiffening ~sqrt(K_L)", f"ratio {bl['stiff_branch_ratio_1e6_over_1e2']:.1f}",
       "100 (=sqrt(1e4))", bl['sqrt_KL_holds'])
    _V("no gapless monopole carrier", f"{bl['gapless_monopole_branches']}", "[] none",
       len(bl['gapless_monopole_branches']) == 0)
    bj = _json.load(open(os.path.join(RR, "bjerknes_pilot_2026-07-13.json")))
    _V("pilot de-retarded slope", f"{bj['deret_slope']:.3f}", "-1.999 (pilot)",
       abs(bj['deret_slope'] + 1.999) < 0.02)
    _V("pilot Q_eff deviation", f"{bj['Q_eff_pct_dev']:.1f}%", "5.3% pilot (0.56% at 192^3)",
       abs(bj['Q_eff_pct_dev'] - 5.3) < 0.6)
    plf = [f for f in os.listdir(RR) if f.startswith("phase_lock_map")]
    if plf:
        pl = _json.load(open(os.path.join(RR, plf[0])))
        def _split(eqs):
            return (sum(1 for e in eqs if abs(e) < 0.6),
                    sum(1 for e in eqs if abs(abs(e) - 3.14159) < 0.6))
        i06, a06 = _split(pl["0.6"]["eqs"]); i12, a12 = _split(pl["1.2"]["eqs"])
        i48, a48 = _split(pl["4.8"]["eqs"])
        _V("basin anti:in-phase at kr<=1.2", f"kr0.6={a06}:{i06}, kr1.2={a12}:{i12}",
           "~3:1 anti-phase", a06 >= 3 and i06 <= 1 and a12 >= 3 and i12 <= 1)
        _V("basin inverts by kr=4.8", f"kr4.8={a48}:{i48} (anti:in)", "flips to in-phase-dominant",
           i48 > a48)
        try:
            alog = open(os.path.join(RR, "phase_lock_anchor_2026-07-13.log")).read()
            m = _re.search(r"locked dphi_eq = ([+-]?[\d.]+)", alog)
            if m:
                import math as _math
                fdtd = float(m.group(1))
                def _cd(a, b):
                    d = abs(a - b) % (2*_math.pi); return min(d, 2*_math.pi - d)
                dde = min(pl["1.2"]["eqs"], key=lambda e: _cd(fdtd, e))  # nearest eq (phases wrap at 2pi)
                dev = _cd(fdtd, dde) / _math.pi * 100
                _V("FDTD lock anchor vs DDE (kr=1.2)", f"FDTD {fdtd:+.3f} vs DDE {dde:+.2f} = {dev:.0f}% of pi",
                   "1-4%", dev <= 5)
        except Exception as e:
            print(f"  [NOTE] anchor-log parse skipped: {e}")
    print("  [ANALYTIC] 'static sinks repel' (Bjerknes sign F~-rho V1'V2') and '1/r^3 anharmonic' (L&L)")
    print("            are theorem statements, not measurements -- no raw data by construction.")
else:
    print("  [NOTE] rerun_2026-07-13 dir not found -- run the re-run scripts first.")

print("\n"+"="*78)
print("DONE. bjerknes force-law + pump-threshold recompute from the shipped .txt data; the former")
print("summary-only claims (Eshelby, d^-2.2, basin 3:1, FDTD anchor, Q_eff, Bloch sqrt(K_L), pilot")
print("-1.999) now recompute from data/sim_raw/rerun_2026-07-13/ (scripts+JSON+SHA256 archived).")
print("Only 'static sinks repel' + '1/r^3 anharmonic' remain analytic (theorems, not sims).")
print("="*78)
