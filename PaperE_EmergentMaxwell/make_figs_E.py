#!/usr/bin/env python3
"""make_figs_E.py -- Paper E stage-II pinch-point figure from the hashed emergent-EM run
(Claude/Phase6_Derivations/sim/emergent_em/stage2_pinch_L48.json). READ-ONLY.
The transverse structure factor S_perp is flat around the pinch point (a plateau), the
real-space signature of the emergent divergence-free (Coulomb-phase) flux -> the Gauss-law
constraint that seeds the emergent Maxwell sector. Plateau = 0.390 +- 0.005 (flatness 1.4%),
with the monomer charge^2 = 4*pi*mu*K = 22.68 read off from the plateau + flux stiffness.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CAND = [
    r"F:/AetherResearch/Papers/PaperE_EmergentMaxwell/data/stage2_pinch_L48.json",
    r"F:/AetherResearch/Claude/Phase6_Derivations/sim/emergent_em/stage2_pinch_L48.json",
]
SRC = next(p for p in CAND if os.path.exists(p))
d = json.load(open(SRC))
plateau, sd = d["Sperp_plateau"], d["Sperp_sd"]
mu, K, q2 = d["mu_used"], d["K_flux_stiffness"], d["monomer_charge_sq"]
p100 = np.array(d["prof_100"]); p110 = np.array(d["prof_110"])

HERE = os.path.dirname(os.path.abspath(__file__))
fig, ax = plt.subplots(figsize=(5.2, 3.8))
ax.axhspan(plateau - sd, plateau + sd, color="#cfe2f3", alpha=0.7,
           label=fr"plateau ${plateau:.3f}\pm{sd:.3f}$")
ax.axhline(plateau, color="#1f4e79", lw=1.0, ls="--")
ax.plot(p100[:, 0], p100[:, 1], "o-", ms=3, lw=0.8, color="#c00000", label=r"$\langle100\rangle$ cut")
ax.plot(p110[:, 0], p110[:, 1], "s-", ms=3, lw=0.8, color="#2e7d32", label=r"$\langle110\rangle$ cut")
ax.set_xlabel(r"azimuthal angle around pinch point $\theta$ (rad)")
ax.set_ylabel(r"transverse structure factor $S_\perp$")
ax.set_title(r"Stage-II pinch-point plateau (emergent Coulomb phase)", fontsize=9.5)
ax.text(0.03, 0.05,
        fr"flatness ${100*d['flatness']:.1f}\%$;  $\mu={mu}$,  $K={K:.2f}$" + "\n" +
        fr"$q_m^2=4\pi\mu K={q2:.2f}$",
        transform=ax.transAxes, fontsize=8,
        bbox=dict(boxstyle="round", fc="white", ec="0.7"))
ax.legend(fontsize=8, loc="upper right")
ax.margins(y=0.15)
plt.tight_layout()
out = os.path.join(HERE, "figE_pinch.pdf")
plt.savefig(out); print("wrote", out)
print(f"  source: {SRC}")
print(f"  plateau={plateau:.4f}+-{sd:.4f} flatness={d['flatness']:.4f} q_m^2={q2:.3f}")
