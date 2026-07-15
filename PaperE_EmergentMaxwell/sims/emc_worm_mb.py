#!/usr/bin/env python3
"""Machine-B worker: one dimer-worm seed at (L, meas), saves RAW histogram (.npy) + per-seed fit.
Companion to dimer_worm_stage2.py (imports its njit worm). Multiple seeds -> histograms ADD ->
combined high-statistics fit via emc_aggregate.py. Purpose: settle Gemini RED FLAG #1 (is the
emergent-Coulomb 1/R real, or shell-noise?) by driving shell noise (~1/sqrt(counts)) well below
the predicted 1/R swing, and by extending the fit lever arm at larger L."""
import numpy as np, time, json, argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dimer_worm_stage2 import build_neighbors, init_matching, run_worms, analyze, fit_mu, fit_pervector

ap = argparse.ArgumentParser()
ap.add_argument("--L", type=int, default=48)
ap.add_argument("--equil", type=int, default=500000)
ap.add_argument("--meas", type=int, default=20000000)
ap.add_argument("--Rlo", type=int, default=6)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--outdir", default="out_mb")
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)
L = a.L; Rhi = L // 2
t0 = time.time()
nbr = build_neighbors(L); match = init_matching(L)
assert (match >= 0).all(), "init matching invalid"
hist = np.zeros(L * L * L, np.float64)
completed, tot = run_worms(match, nbr, L, a.equil, a.meas, hist, 200 * L * L, a.seed)
valid = bool((match >= 0).all())
wall = time.time() - t0
np.save(os.path.join(a.outdir, "hist_L%d_seed%d.npy" % (L, a.seed)), hist)
G = analyze(hist, L, Rhi)
mu, c, r2c, r2d, Rs, F = fit_mu(G, a.Rlo, Rhi)
mu_pv, c_pv, r2_pv, npts = fit_pervector(hist, L, a.Rlo, Rhi)
json.dump({"L": L, "seed": a.seed, "equil": a.equil, "meas": a.meas, "completed": completed,
           "avg_worm_steps": tot / max(a.equil + a.meas, 1), "matching_valid": valid,
           "mu_shell": mu, "R2_coulomb": r2c, "R2_diffusion": r2d, "mu_pv": mu_pv, "R2_pv": r2_pv,
           "n_vectors": npts, "wall_s": wall},
          open(os.path.join(a.outdir, "res_L%d_seed%d.json" % (L, a.seed)), "w"), indent=1)
print("DONE L=%d seed=%d completed=%d mu_shell=%.3f R2c=%.4f R2d=%.4f mu_pv=%.3f R2pv=%.4f wall=%.0fs"
      % (L, a.seed, completed, mu, r2c, r2d, mu_pv, r2_pv, wall), flush=True)
print("WORKER_DONE", flush=True)
