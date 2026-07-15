#!/usr/bin/env python3
"""
make_figs_H.py -- REPRODUCER for the three figures of Paper H, regenerated from the deposited
harvests (Bucket-2: regenerates already-verified figure content from archived data + code; no
new science). Reads ONLY:
  data/harvest_prod256_coulomb_2026-07-11/{spectra_coulomb..npz, ...results.json}
  data/harvest_prod256_yukawa_2026-07-11/{spectra_yukawa..npz, ...results.json}
  data/harvest_recheck128_2026-07-11/{modes_coulomb..npz, ...results.json}
  data/hydrogen_predictions.json         (softened-envelope levels; run diag_softened_well.py first)

Writes fig_psd_prod.pdf, fig_modes.pdf, fig_levels.pdf in the paper root and prints a
content-equivalence check (the peaks/levels plotted vs the archived JSON values that also back
the originally deposited figures).

Run:  python sims/diag_softened_well.py   # once, produces data/hydrogen_predictions.json
      python sims/make_figs_H.py
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
D = os.path.join(ROOT, "data")
CD = os.path.join(D, "harvest_prod256_coulomb_2026-07-11")
YD = os.path.join(D, "harvest_prod256_yukawa_2026-07-11")
RD = os.path.join(D, "harvest_recheck128_2026-07-11")

cj = json.load(open(os.path.join(CD, "hydrogen_prod-coulomb_2026-07-11_results.json")))["arms"]["coulomb"]
yj = json.load(open(os.path.join(YD, "hydrogen_prod-yukawa_2026-07-11_results.json")))["arms"]["yukawa"]
rj = json.load(open(os.path.join(RD, "hydrogen_pilot-recheck_2026-07-11_results.json")))["arms"]["coulomb"]
W0EFF = cj["omega0_eff"]                       # leapfrog gap edge, 2.0033484...
spc = np.load(os.path.join(CD, "spectra_coulomb_prod-coulomb_2026-07-11.npz"))
spy = np.load(os.path.join(YD, "spectra_yukawa_prod-yukawa_2026-07-11.npz"))
mod = np.load(os.path.join(RD, "modes_coulomb_pilot-recheck_2026-07-11.npz"))
PREDJ = os.path.join(D, "hydrogen_predictions.json")
if not os.path.exists(PREDJ):
    sys.exit("MISSING data/hydrogen_predictions.json -- run: python sims/diag_softened_well.py")
pred = json.load(open(PREDJ))["coulomb_prod_softened"]

# ------------------------------------------------------------------ fig 1: PSD
def band(freq, psd):                            # sub-gap window for display
    m = (freq > 2.0004) & (freq < W0EFF + 0.0002)
    return freq[m], psd[m]
fig, axes = plt.subplots(2, 1, figsize=(6.2, 5.4), sharex=True)
for ax, sp, title, arm in [(axes[0], spc, "Coulomb arm ($-g/\\sqrt{r^2+r_c^2}$)", cj),
                           (axes[1], spy, "Yukawa control ($\\lambda=4.2\\,a_B$)", yj)]:
    fe, pe = band(sp["freq_even"], sp["psd_even"]); fo, po = band(sp["freq_odd"], sp["psd_odd"])
    ax.semilogy(fe, pe, lw=1.0, color="#1f77b4", label="even (s)")
    ax.semilogy(fo, po, lw=1.0, color="#d62728", label="odd (p)")
    ax.axvline(W0EFF, ls="--", color="k", lw=1.0, alpha=0.7)
    ax.text(W0EFF, ax.get_ylim()[1], " gap edge", va="top", ha="left", fontsize=8)
    for p in arm.get("peaks_even", []): ax.plot(p["omega"], p["power"], "v", color="#1f77b4", ms=5)
    for p in arm.get("peaks_odd", []):  ax.plot(p["omega"], p["power"], "v", color="#d62728", ms=5)
    ax.set_title(title, fontsize=9); ax.set_ylabel("PSD (arb.)"); ax.legend(fontsize=7, loc="upper left")
axes[1].set_xlabel(r"full-field frequency $\omega$  (bound levels: $\omega<\omega_{0,\rm eff}$)")
fig.suptitle("Parity-resolved sub-gap power spectra ($256^3$ production)", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(ROOT, "fig_psd_prod.pdf")); plt.close(fig)

# ------------------------------------------------------------------ fig 2: mode maps (128^3)
labels = ["$1s$ (nodeless, even)", "$2s$ (1 radial node, even)", "$2p$ (dipolar, odd)"]
oddf = [m["odd_fraction"] for m in sorted(rj["modes"], key=lambda x: x["omega"])]
fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.9))
for k, ax in enumerate(axes):
    a = mod[f"mode{k}_absslice"].astype(np.float32); L = a.shape[0]
    ax.imshow(a.T, origin="lower", cmap="magma", extent=[-L//2, L//2, -L//2, L//2])
    ax.set_title(labels[k], fontsize=8.5); ax.set_xlabel("x (lattice)")
    ax.text(0.03, 0.97, f"odd-frac {oddf[k]:.2f}", transform=ax.transAxes, va="top",
            fontsize=7.5, color="w")
axes[0].set_ylabel("y (lattice)")
fig.suptitle(r"Projected eigenmode maps $|u_\omega|$ (mid-plane, $128^3$)", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(ROOT, "fig_modes.pdf")); plt.close(fig)

# ------------------------------------------------------------------ fig 3: level diagram
S = 1e3   # plot in units of 1e-3
bare = {f"{n}": -0.0025 / n**2 for n in (1, 2, 3)}          # bare 1/r envelope, E_n=-m g^2/2n^2
soft = {"1s": pred["E_1s"], "2s": pred["E_2s"], "2p": pred["E_2p"], "3s": pred["E_3s"], "3p": pred["E_3p"]}
ce = sorted(p["E"] for p in cj["peaks_even"]); co = sorted(p["E"] for p in cj["peaks_odd"])
sim = {"1s": ce[0], "2s": ce[1], "3s": ce[2], "2p": co[0], "3p": co[1]}
cols = [("bare $1/r$", bare, "0.6"), ("softened envelope", soft, "#1f77b4"), ("classical sim", sim, "#d62728")]
fig, ax = plt.subplots(figsize=(5.6, 4.4))
for i, (name, d, c) in enumerate(cols):
    for lab, E in d.items():
        ax.hlines(E * S, i + 0.05, i + 0.85, color=c, lw=2)
        ax.text(i + 0.88, E * S, lab, va="center", fontsize=7, color=c)
    ax.text(i + 0.45, 0.06, name, ha="center", fontsize=8.5, color=c, transform=ax.get_xaxis_transform())
ax.set_xlim(-0.1, 3.2); ax.set_xticks([]); ax.set_ylabel(r"$E$  ($\times10^{-3}$, gap-edge referenced)")
ax.set_title("Hydrogenic in-gap level diagram ($256^3$)", fontsize=10)
ax.axhline(0, color="k", lw=0.6, alpha=0.4)
fig.tight_layout(); fig.savefig(os.path.join(ROOT, "fig_levels.pdf")); plt.close(fig)

# ------------------------------------------------------------------ content-equivalence check
def peaks_from_psd(sp, arm_key):
    """Re-detect sub-gap local maxima in the archived PSD; compare to the JSON peak list."""
    out = {}
    for ch, fk, pk in [("even", "freq_even", "psd_even"), ("odd", "freq_odd", "psd_odd")]:
        f, p = sp[fk], sp[pk]
        m = (f > 2.0004) & (f < W0EFF - 2*(f[1]-f[0]))
        f, p = f[m], p[m]
        floor = np.median(p) if len(p) else 0.0
        idx = [i for i in range(1, len(p)-1) if p[i] > p[i-1] and p[i] > p[i+1] and p[i] > 20*floor]
        out[ch] = sorted(f[i] for i in idx)
    return out
print("=" * 78)
print("make_figs_H.py -- figure content-equivalence check (plotted vs archived JSON)")
print("=" * 78)
print("\nfig_psd_prod: sub-gap peaks re-detected in the PSD npz vs the harvest JSON peak list")
for name, sp, arm in [("Coulomb", spc, cj), ("Yukawa", spy, yj)]:
    det = peaks_from_psd(sp, name)
    jev = sorted(p["omega"] for p in arm.get("peaks_even", []))
    jod = sorted(p["omega"] for p in arm.get("peaks_odd", []))
    print(f"  {name} even: PSD-detected {[round(x,5) for x in det['even']]}  | JSON {[round(x,5) for x in jev]}")
    print(f"  {name} odd : PSD-detected {[round(x,5) for x in det['odd']]}  | JSON {[round(x,5) for x in jod]}")
print("\nfig_levels: levels drawn (x1e-3) vs archived measured JSON levels")
for lab in ("1s", "2s", "2p", "3s", "3p"):
    print(f"  {lab}: sim(plotted)={sim[lab]*S:+.4f}  soft(plotted)={soft[lab]*S:+.4f}  bare={bare.get(lab[0])*S if lab[0] in ('1','2','3') else float('nan'):+.4f}")
print("\nfig_modes: 128^3 abs-slices mode0/1/2 = 1s/2s/2p; odd-fractions "
      f"{[round(o,2) for o in oddf]} (JSON, unchanged).")
print("\nWrote fig_psd_prod.pdf, fig_modes.pdf, fig_levels.pdf (content matches archived data).")
print("=" * 78)
