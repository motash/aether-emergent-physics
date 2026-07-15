#!/usr/bin/env python3
"""Aggregate dimer-worm seeds: SUM the per-seed raw histograms (independent chains -> counts add ->
effective meas = sum of per-seed meas), then run the SAME shell + per-vector fits on the combined
histogram. This is the high-statistics answer to Gemini RED FLAG #1. Also reports the shell-noise
std vs the predicted 1/R swing so the 'signal buried in noise?' question is answered numerically.
Usage:  python emc_aggregate.py <outdir> <L> [Rlo]"""
import numpy as np, json, sys, os, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dimer_worm_stage2 import analyze, fit_mu, fit_pervector, _fitline

outdir = sys.argv[1]; L = int(sys.argv[2]); Rlo = int(sys.argv[3]) if len(sys.argv) > 3 else 6
Rhi = L // 2
files = sorted(glob.glob(os.path.join(outdir, "hist_L%d_seed*.npy" % L)))
assert files, "no hist files in %s" % outdir
hist = None
seeds, meas_tot = [], 0
for f in files:
    h = np.load(f)
    hist = h.copy() if hist is None else hist + h
    s = int(f.split("seed")[1].split(".")[0]); seeds.append(s)
    rj = os.path.join(outdir, "res_L%d_seed%d.json" % (L, s))
    if os.path.exists(rj):
        meas_tot += json.load(open(rj)).get("meas", 0)
G = analyze(hist, L, Rhi)
mu, c, r2c, r2d, Rs, F = fit_mu(G, Rlo, Rhi)
mu_pv, c_pv, r2_pv, npts = fit_pervector(hist, L, Rlo, Rhi)
# shell noise vs predicted swing: std of residual of the -lnG shell points about the 1/R fit line,
# compared to the Coulomb swing mu*(1/Rlo - 1/Rhi) the fit implies.
Fa = np.array(F); xa = 1.0 / np.array(Rs)
pred = (-mu) * xa + c
resid_std = float(np.std(Fa - pred))
swing = float(abs(mu) * (1.0 / Rlo - 1.0 / Rhi))
verdict = "EMERGENT-COULOMB" if (r2c > 0.9 and r2c > r2d and 1.0 < abs(mu) < 4.0) else \
          ("PER-VECTOR-ONLY" if (r2_pv > 0.9 and r2_pv > r2d) else "NULL/INCONCLUSIVE")
out = {"L": L, "seeds": seeds, "n_seeds": len(seeds), "meas_total": meas_tot,
       "mu_shell": mu, "R2_coulomb_shell": r2c, "R2_diffusion_shell": r2d,
       "mu_pervector": mu_pv, "R2_pervector": r2_pv, "n_vectors": npts,
       "shell_resid_std": resid_std, "predicted_1overR_swing": swing,
       "signal_beats_noise": bool(swing > 2 * resid_std),
       "Rs": Rs, "F_of_R": F, "verdict": verdict}
json.dump(out, open(os.path.join(outdir, "combined_L%d.json" % L), "w"), indent=1)
print("=== COMBINED  L=%d  seeds=%s  meas_total=%.2e ===" % (L, seeds, meas_tot))
print("shell   : mu=%.4f  R2_coulomb=%.4f  R2_diffusion=%.4f" % (mu, r2c, r2d))
print("pervec  : mu=%.4f  R2=%.4f  (%d vectors)" % (mu_pv, r2_pv, npts))
print("noise   : shell resid std=%.4f  vs predicted 1/R swing=%.4f  -> signal>2sigma? %s"
      % (resid_std, swing, out["signal_beats_noise"]))
print("VERDICT :", verdict)
