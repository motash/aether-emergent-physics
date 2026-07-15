#!/usr/bin/env python3
"""make_figs_A_a4a46.py -- A4/A46 figure for Paper A from the hashed AMD recording analysis
(a4_born/harvest_amd_2026-07-12/a4_born_v2_results.json; state sha b24978...). READ-ONLY.
(a) per-mode canonical uncertainty product Dq*Dp vs its OWN empirical-commutator floor
    |c_m|/2 -- the trace-sector slow modes clear the floor by 48-143x (NO sub-floor
    violation); the global hbar_eff/2 is shown only as the ensemble scale, not the per-mode
    floor (the earlier "sub-floor crisis" was that normalization mismatch).
(b) A46 temporal +/-omega counter-rotor cross-correlation per mode (~1e-3..1e-5, incoherent),
    which is why the two independent sectors add in variance -> amplitude sqrt(2).
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "sims", "a4_born", "harvest_amd_2026-07-12", "a4_born_v2_results.json")
d = json.load(open(RES))
modes = sorted(d["modes"].keys(), key=int)
m = np.array([int(x) for x in modes])
UP    = np.array([d["modes"][k]["min_uncertainty_product"] for k in modes])
floor = np.array([d["modes"][k]["floor_|c_m|/2"] for k in modes])
ratio = np.array([d["modes"][k]["ratio_min_to_floor"] for k in modes])
cc    = np.array([d["A46"][k]["mean_cross_corr_pm_omega"] for k in modes])
hbar2 = d["hbar_eff_over2_floor"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.6))

w = 0.36
ax1.bar(m - w/2, UP,    w, label=r"$\Delta q_m\,\Delta p_m$ (measured)", color="#1f4e79")
ax1.bar(m + w/2, floor, w, label=r"floor $|c_m|/2=|{\rm Im}\langle q_m^* p_m\rangle|$", color="#c55a11")
ax1.set_yscale("log")
ax1.set_xlabel("trace-sector mode $m$"); ax1.set_ylabel("action (sim units)")
ax1.set_title("(a) A4: uncertainty product clears its floor", fontsize=9)
for xi, up, r in zip(m, UP, ratio):
    ax1.annotate(fr"${r:.0f}\times$", xy=(xi, up), xytext=(xi-0.15, up*1.5), fontsize=7.5)
ax1.legend(fontsize=7, loc="upper right")
ax1.margins(y=0.35)

ax2.bar(m, cc, 0.6, color="#7030a0")
ax2.axhline(1e-2, ls=":", color="gray", lw=0.8)
ax2.text(m[0]-0.3, 1.2e-2, "incoherence ceiling", fontsize=7.5, color="gray")
ax2.set_yscale("log")
ax2.set_xlabel(r"mode $m$"); ax2.set_ylabel(r"$|{\rm corr}(a_{+\omega},a_{-\omega})|$")
ax2.set_title(r"(b) A46: $\pm\omega$ counter-rotors incoherent $\Rightarrow\sqrt{2}$", fontsize=9)
ax2.set_ylim(1e-6, 3e-2)

plt.tight_layout()
out = os.path.join(HERE, "figA_a4a46.pdf")
plt.savefig(out); print("wrote", out)
print(f"  hbar_eff_measured={d['hbar_eff_measured']:.4f} (global scale, hbar/2={hbar2:.4f})")
print(f"  ratios min->floor: {[round(float(x),1) for x in ratio]} (all>1 => no sub-floor)")
print(f"  A46 cross-corr: {[f'{x:.1e}' for x in cc]} (all << 1 => incoherent)")
