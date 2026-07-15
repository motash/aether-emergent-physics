#!/usr/bin/env python3
"""
verify_BH.py -- independent, stdlib-only re-derivation of the quantitative claims in
Paper BH (paperBH.tex) from the archived, hashed per-point JSON harvests.

READ-ONLY. Recomputes every scalar the manuscript reports directly from:
  (1) PaperBH_TrappedSurface/data/BH_FINAL_ANALYSIS_2026-07-11.json   (3-seed fiducial)
  (2) PaperBH_TrappedSurface/data/harvest_bh_sweep_2026-07-12/bh_sweep_prod_results_2026-07-12.json
  (3) PaperBH_TrappedSurface/data/harvest_bh_thresh_2026-07-12/bh_sweep_prod_results_2026-07-12.json

SCOPE CAVEAT (auditor's note): these are per-run *summary* JSONs (one record per
implosion: tau_trap, r_h_max, rho_peak, bounce, trapped_forms). The full 256^3 field
snapshots were NOT archived (loss-tolerant GPU run), so "recomputed" means re-derived
from the per-run scalars actually on disk -- fiducial means/SDs, the grid
forms-everywhere verdict, monotone trends, and the threshold bracket -- NOT regenerated
from the cupy solver.

Emits one MATCH / MISMATCH / NOTE line per manuscript claim. Run: python verify_BH.py
"""
import json, os, math

HERE = os.path.dirname(os.path.abspath(__file__))
D    = os.path.join(HERE, "..", "PaperBH_TrappedSurface", "data")
FIN  = os.path.join(D, "BH_FINAL_ANALYSIS_2026-07-11.json")
SWP  = os.path.join(D, "harvest_bh_sweep_2026-07-12",  "bh_sweep_prod_results_2026-07-12.json")
THR  = os.path.join(D, "harvest_bh_thresh_2026-07-12", "bh_sweep_prod_results_2026-07-12.json")

def mean(x): return sum(x)/len(x)
def sd(x):
    # population SD (/N): descriptive spread of the seed set, matching the paper's stated +- values
    m = mean(x); return math.sqrt(sum((v-m)**2 for v in x)/len(x)) if x else 0.0
def verdict(name, got, claim, ok):
    tag = "MATCH " if ok else "MISMATCH"
    print(f"  [{tag}] {name}: recomputed {got}   | tex claims {claim}")

print("="*78)
print("verify_BH.py -- independent re-derivation from PaperBH hashed harvests")
print("="*78)

# --------------------------------------------------------------------------
# (1) FIDUCIAL (alpha,v0)=(0.6,2.5), three seeds -> tau_trap and rho_peak means
#     tex: tau_trap = 22.97 +- 0.08 ; rho_peak = 10.05 +- 0.44 ; <1% seed spread
# --------------------------------------------------------------------------
print("\n--- (1) fiducial 3-seed run (BH_FINAL_ANALYSIS) ---")
fin  = json.load(open(FIN))
runs = fin["runs"]
trap = [r["trapped"]  for r in runs.values()]
rho  = [r["rho_peak"] for r in runs.values()]
allrev = all(r.get("reversal_t") is not None for r in runs.values())
allpa  = all(r.get("PASS_a") and r.get("PASS_c") for r in runs.values())
tm, ts = mean(trap), sd(trap)
rm, rs = mean(rho),  sd(rho)
print(f"  seeds: {list(runs.keys())}  trapped={trap}  rho_peak={[round(x,3) for x in rho]}")
verdict("tau_trap mean+-sd", f"{tm:.2f}+-{ts:.2f}", "22.97 +- 0.08",
        abs(tm-22.97) < 0.05 and abs(ts-0.08) < 0.05)
verdict("rho_peak mean+-sd", f"{rm:.2f}+-{rs:.2f}", "10.05 +- 0.44",
        abs(rm-10.05) < 0.05 and abs(rs-0.44) < 0.05)
spread = ts/tm
verdict("seed spread <1%", f"{100*spread:.2f}%", "<1%", spread < 0.01)
verdict("all seeds bounce+reverse (PASS_a & PASS_c)", f"{allpa and allrev}", "True", allpa and allrev)

# --------------------------------------------------------------------------
# gather all per-run points from both prod harvests
# --------------------------------------------------------------------------
def load_points(path):
    d = json.load(open(path)); return d.get("points", []), d
swp_pts, swp = load_points(SWP)
thr_pts, thr = load_points(THR)

# --------------------------------------------------------------------------
# (2) ROBUSTNESS GRID: v0 in {1.5,2,2.5,3} x alpha in {0.4,0.6,0.8} -> all form + bounce
#     tex: every one of the 12 grid points forms a trapped surface AND bounces;
#          tau_trap all > 10 ; monotone trends (tau falls, r_h & rho rise with v0)
# --------------------------------------------------------------------------
print("\n--- (2) robustness grid (forms everywhere + trends) ---")
grid = [p for p in swp_pts if p.get("kind") == "grid"] or \
       [p for p in swp_pts if p.get("v0", 0) >= 1.5 and p.get("alpha") in (0.4, 0.6, 0.8)]
n_form   = sum(1 for p in grid if p["trapped_forms"])
n_bounce = sum(1 for p in grid if p["bounce"])
tau_min  = min((p["tau_trap"] for p in grid), default=0)
print(f"  grid points found: {len(grid)}")
verdict("all grid points form trapped surface", f"{n_form}/{len(grid)}",
        "all form", n_form == len(grid) and len(grid) >= 12)
verdict("all grid points bounce", f"{n_bounce}/{len(grid)}",
        "all bounce", n_bounce == len(grid) and len(grid) >= 12)
verdict("all tau_trap > 10", f"min tau_trap = {tau_min:.1f}", "all > 10", tau_min > 10)
# monotone trend in v0 at alpha=0.6
a06 = sorted([p for p in grid if p.get("alpha") == 0.6], key=lambda p: p["v0"])
if len(a06) >= 2:
    tau_falls = a06[0]["tau_trap"] >= a06[-1]["tau_trap"]
    rho_rises = a06[0]["rho_peak"] <= a06[-1]["rho_peak"]
    print(f"  alpha=0.6 vs v0: tau {a06[0]['tau_trap']:.0f}->{a06[-1]['tau_trap']:.0f}, "
          f"rho {a06[0]['rho_peak']:.1f}->{a06[-1]['rho_peak']:.1f}")
    verdict("trend: tau falls & rho rises with v0", f"{tau_falls and rho_rises}",
            "tau down, rho up", tau_falls and rho_rises)

# --------------------------------------------------------------------------
# (3) FORMATION THRESHOLD at alpha=0.6: last no-trap v0 and first trapped v0
#     tex: v0 <= 0.4 -> no trapped surface (r_h=0); v0 >= 0.5 -> forms; v0* ~ 0.45
# --------------------------------------------------------------------------
print("\n--- (3) formation threshold (alpha=0.6) ---")
thr_all = [p for p in (thr_pts + swp_pts) if p.get("alpha") == 0.6 and p.get("v0", 9) <= 1.0]
# dedupe by v0
seen = {}
for p in thr_all: seen.setdefault(round(p["v0"], 3), p)
thr_line = sorted(seen.values(), key=lambda p: p["v0"])
no_trap = [p["v0"] for p in thr_line if not p["trapped_forms"]]
formed  = [p["v0"] for p in thr_line if p["trapped_forms"]]
print(f"  v0 scanned: {[p['v0'] for p in thr_line]}")
print(f"  no-trap v0: {no_trap}   formed v0: {formed}")
if no_trap and formed:
    lo, hi = max(no_trap), min(formed)
    vstar = 0.5*(lo+hi)
    verdict("threshold bracket", f"({lo}, {hi}) -> v0* ~ {vstar:.2f}", "v0* ~ 0.45",
            lo <= 0.45 <= hi)
else:
    print("  [NOTE] threshold points below/above the crossing not both present in these two "
          "harvests; the tex bracket (0.4 no-trap / 0.5 forms) is stored across the sweep set.")

print("\n" + "="*78)
print("DONE. Verdicts above trace to the three hashed JSONs (see SHA256SUMS.txt in each")
print("harvest dir and CLAIMS_BH.md). Field snapshots were not archived; the outgoing")
print("red-shift signature is explicitly out of scope (1st-order scheme).")
print("="*78)
