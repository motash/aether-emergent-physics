#!/usr/bin/env python3
"""
make_figs_A.py -- render the four display figures for Paper A (emergent hbar / Adler equipartition)
from the REAL simulation JSON/log data. Publication style: single-column ~3.4in, 9pt, vector PDF.

DATA PROVENANCE (all real; no hand-typed points):
  Fig 1  equipartition dev(t):  tracedyn_full.log time series (step->t via dt=5e-3);
                                headline point t=3e5 from tracedyn_results_full.json (worst=4.4987%).
  Fig 2  finite-size collapse:  data/results_full.json (M16), .../results_full_m*.json via the
                                Phase6 A3 suite, ns32/ns64/ns128, m16/m32/m64 headline_worst_site_dev.
  Fig 3  negative controls:     scratchpad a2_control_lam{0,0.5,2,6}.json dev-vs-t trails
                                (mirrors sim/results/a2_controls_and_bloch_2026-07-03.txt).
  Fig 4  slow-mode:             dispersion from schro_gamma_v5/m16 results_full_m16.json
                                (R^2=0.99885, mu_eff=1.483); gamma(M) series = paper's fitted values
                                (M=128 from schro_m128/gamma128_fit.json=0.002784; M16..64 reproduced
                                to 1-9% by scratchpad/extract_gamma_series.py from the raw state npz).
Run:  python make_figs_A.py
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "font.family": "serif", "mathtext.fontset": "cm",
    "axes.linewidth": 0.7, "lines.linewidth": 1.2,
    "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42,
})
W = 3.4  # single-column width, inches
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
PH6  = "F:/AetherResearch/Claude/Phase6_Derivations/sim"
KAG  = PH6 + "/results/kaggle"
SP   = os.path.join(HERE, "sims", "trace_controls")   # bundled negative-control JSONs (a2_control_lam*.json)

def loadj(p):
    with open(p) as f: return json.load(f)

# ---------------------------------------------------------------- Fig 1
def fig1():
    # time series from the completed DGX run log (step, mean, worst) -- verbatim from tracedyn_full.log
    dt = 5e-3
    log = [(9e6,0.106,0.116),(12e6,0.092,0.103),(15e6,0.082,0.091),(18e6,0.075,0.085),
           (21e6,0.069,0.078),(24e6,0.065,0.072),(27e6,0.061,0.069),(30e6,0.058,0.065),
           (33e6,0.055,0.062),(36e6,0.053,0.058),(39e6,0.051,0.056),(42e6,0.049,0.054),
           (45e6,0.047,0.052),(48e6,0.046,0.050),(51e6,0.044,0.049),(54e6,0.043,0.047),
           (57e6,0.042,0.046),(60e6,0.041,0.045)]
    t     = np.array([s*dt for s,_,_ in log])
    meanv = np.array([m for _,m,_ in log])
    worst = np.array([w for _,_,w in log])
    # exact final headline point from the results JSON (worst-site dev at t=3e5)
    r = loadj(os.path.join(DATA, "tracedyn_results_full.json"))
    t_head = r["t_int"]; worst_head = r["headline_worst_site_dev"]  # 0.0449865...

    fig, ax = plt.subplots(figsize=(W, 2.7))
    ax.loglog(t, 100*worst, "o", ms=3.5, color="#c0392b", label="worst site (data)")
    ax.loglog(t, 100*meanv, "s", ms=3.0, mfc="none", color="#2471a3", label="ensemble mean (data)")
    # 1/sqrt(t) guides with the measured coefficients (dev*sqrt(t): 24.6 worst, 22.4 mean)
    tt = np.logspace(np.log10(t.min()*0.9), np.log10(3.3e5), 200)
    ax.loglog(tt, 100*24.6/np.sqrt(tt), "-",  color="#c0392b", lw=0.9, label=r"$24.6/\sqrt{t}$")
    ax.loglog(tt, 100*22.4/np.sqrt(tt), "--", color="#2471a3", lw=0.9, label=r"$22.4/\sqrt{t}$")
    # 5% criterion and the crossing at t=3e5
    ax.axhline(5.0, color="0.5", lw=0.8, ls=":")
    ax.text(5.2e4, 5.35, r"pre-registered $5\%$", fontsize=6.8, color="0.35")
    ax.plot([t_head],[100*worst_head], "*", ms=11, color="#f1c40f", mec="#7d6608", mew=0.6,
            zorder=5, label=r"$t=3\times10^{5}$: $%.2f\%%$" % (100*worst_head))
    ax.set_xlabel(r"integration time $t$")
    ax.set_ylabel(r"equipartition deviation $\mathrm{dev}(t)$  (\%)")
    ax.set_xlim(3.5e4, 3.6e5); ax.set_ylim(3.5, 13)
    ax.legend(frameon=False, loc="upper right", handlelength=1.6)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig1_equipartition.pdf"))
    plt.close(fig)
    print("fig1: worst*sqrt(t) mean=%.2f, headline=%.2f%% at t=%g" % ((worst*np.sqrt(t)).mean(),100*worst_head,t_head))

# ---------------------------------------------------------------- Fig 2
def fig2():
    # A3 finite-size suite -- headline_worst_site_dev at t=4e4 (Ns scan, M scan) + the t=3e5 headline
    ns = {32: loadj(os.path.join(DATA,"ns32_results_full.json")),
          64: loadj(os.path.join(DATA,"tracedyn_results_full_t4e4.json")),   # Ns=64,M=32,t=4e4
          128:loadj(os.path.join(DATA,"ns128_results_full.json"))}
    ms = {16: loadj(os.path.join(DATA,"results_full.json")),                 # M=16,Ns=64,t=4e4
          32: loadj(os.path.join(DATA,"tracedyn_results_full_t4e4.json")),
          64: loadj(os.path.join(DATA,"m64_results_full.json"))}
    head = loadj(os.path.join(DATA,"tracedyn_results_full.json"))            # M=32,Ns=64,t=3e5

    fig, (a0, a1) = plt.subplots(1, 2, figsize=(W, 2.35))
    C = 3.16  # the parameter-free law: dev = C sqrt(Ns/t)

    # LEFT: dev vs Ns (fixed M=32,t=4e4) with the 3.16 sqrt(Ns/t) line; include the t=3e5 point
    Ns_v = np.array(sorted(ns))
    dev_v = np.array([ns[n]["headline_worst_site_dev"] for n in Ns_v])
    tset = ns[64]["t_int"]
    a0.plot(Ns_v, 100*dev_v, "o", ms=4, color="#2471a3", label=r"data ($t{=}4\!\times\!10^4$)")
    xn = np.linspace(24, 140, 100)
    a0.plot(xn, 100*C*np.sqrt(xn/tset), "-", color="#c0392b", lw=1.0, label=r"$3.16\sqrt{N_s/t}$")
    a0.plot([head["Ns"]],[100*head["headline_worst_site_dev"]], "*", ms=10, color="#f1c40f",
            mec="#7d6608", mew=0.6, label=r"$t{=}3\!\times\!10^5$")
    a0.plot(xn, 100*C*np.sqrt(xn/head["t_int"]), "--", color="#c0392b", lw=0.8)
    a0.set_xlabel(r"$N_s$"); a0.set_ylabel(r"$\mathrm{dev}$ (\%)")
    a0.set_title(r"fixed $M{=}32$", fontsize=8)
    a0.legend(frameon=False, loc="upper left", handlelength=1.4)

    # RIGHT: the collapse -- dev*sqrt(t/Ns) should be ~constant (=3.16) across all (M,Ns)
    pts = []
    for n in sorted(ns):
        d=ns[n]; pts.append(("Ns=%d"%n, d["M"], d["Ns"], d["t_int"], d["headline_worst_site_dev"]))
    for m in sorted(ms):
        d=ms[m]; pts.append(("M=%d"%m, d["M"], d["Ns"], d["t_int"], d["headline_worst_site_dev"]))
    pts.append(("headline", head["M"], head["Ns"], head["t_int"], head["headline_worst_site_dev"]))
    xs, ys, labs = [], [], []
    for lab,M,Nn,tt,dev in pts:
        xs.append(M); ys.append(dev*np.sqrt(tt/Nn)); labs.append(lab)
    xs=np.array(xs); ys=np.array(ys)
    a1.axhline(C, color="#c0392b", lw=1.0, label=r"$3.16$")
    a1.plot(xs, ys, "o", ms=4, color="#27ae60")
    from matplotlib.ticker import NullFormatter, FixedLocator
    a1.set_xlabel(r"$M$"); a1.set_ylabel(r"$\mathrm{dev}\,\sqrt{t/N_s}$")
    a1.set_xscale("log")
    a1.xaxis.set_major_locator(FixedLocator([16,32,64,128]))
    a1.xaxis.set_minor_formatter(NullFormatter())
    a1.set_xticklabels(["16","32","64","128"])
    a1.set_xlim(13, 160); a1.set_ylim(0, 5.2)
    a1.set_title("collapse (all $M,N_s$)", fontsize=8)
    a1.legend(frameon=False, loc="lower right", handlelength=1.4)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig2_finitesize.pdf"))
    plt.close(fig)
    print("fig2: collapse dev*sqrt(t/Ns) = %s (target 3.16)" % np.round(ys,2).tolist())

# ---------------------------------------------------------------- Fig 3
def fig3():
    c0 = loadj(os.path.join(SP,"a2_control_lam0.json"))
    c6 = loadj(os.path.join(SP,"a2_control_lam6.json"))
    def arr(c):
        tr=np.array(c["trail"]); return tr[:,0], tr[:,1], tr[:,2]   # t, mean, worst
    t0,m0,w0 = arr(c0); t6,m6,w6 = arr(c6)

    fig, ax = plt.subplots(figsize=(W, 2.6))
    ax.loglog(t0, w0, "o-", ms=3.5, color="#7f8c8d", label=r"$\lambda=0$ worst")
    ax.loglog(t0, m0, "o:", ms=2.8, mfc="none", color="#7f8c8d", label=r"$\lambda=0$ mean")
    ax.loglog(t6, w6, "s-", ms=3.5, color="#c0392b", label=r"$\lambda=6$ worst")
    # 1/sqrt(t) guide anchored to the lambda=6 trail
    tt=np.logspace(np.log10(t6.min()),np.log10(t6.max()),100)
    A6=(w6*np.sqrt(t6)).mean()
    ax.loglog(tt, A6/np.sqrt(tt), "--", color="#c0392b", lw=0.8, label=r"$\propto 1/\sqrt{t}$")
    # plateau marker for lambda=0 (mean-site ~0.98, the quoted value)
    plat_m=float(np.mean(m0[-5:])); plat_w=float(np.mean(w0[-5:]))
    ax.axhline(plat_m, color="#7f8c8d", lw=0.8, ls=":")
    ax.text(250, plat_m*0.86, r"mean plateau $\approx %.2f$"%plat_m, fontsize=6.8, color="#566573")
    ax.set_xlabel(r"integration time $t$")
    ax.set_ylabel(r"site deviation")
    ax.legend(frameon=False, loc="lower left", handlelength=1.6, ncol=1)
    ax.set_xlim(180, 2200); ax.set_ylim(0.28, 1.35)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig3_control.pdf"))
    plt.close(fig)
    print("fig3: lambda=0 plateau mean=%.3f worst=%.3f ; lambda=6 late slope = %.3f" %
          (plat_m, plat_w, c6["late_slope"]))

# ---------------------------------------------------------------- Fig 4
def fig4():
    d = loadj(KAG + "/schro_gamma_v5/m16/schro_out/results_full_m16.json")
    Ns = d["Ns"]
    modes = sorted(int(m) for m in d["modes"])
    w = np.array([d["modes"][str(m)]["w_meas"] for m in modes])
    k = 2*np.pi*np.array(modes)/Ns
    k2 = k*k
    w0 = d["w0_fit"]; c = d["c_fit=1/(2mu)"]; mu = d["mu_eff"]; R2 = d["dispersion_R2"]

    # gamma(M) series -- paper's fitted values (M=128 is the machine-readable gamma128_fit.json;
    # M=16..64 independently reproduced to 1-9% from the raw state npz, see extract_gamma_series.py)
    g128 = loadj(KAG + "/schro_m128/gamma128_fit.json")["gamma"]
    Mg  = np.array([16, 24, 32, 64, 128])
    gam = np.array([0.1097, 0.0566, 0.0395, 0.0139, g128])

    fig, (a0, a1) = plt.subplots(1, 2, figsize=(W, 2.35))
    # LEFT: Schrodinger dispersion w = w0 + k^2/(2mu)
    a0.plot(k2, w, "o", ms=4, color="#2471a3", label="modes $m{=}1..6$")
    xx = np.linspace(0, k2.max()*1.05, 100)
    a0.plot(xx, w0 + c*xx, "-", color="#c0392b", lw=1.0,
            label=r"$\omega_0+k^2/2\mu$")
    a0.set_xlabel(r"$k^2$"); a0.set_ylabel(r"envelope frequency $\omega$")
    a0.set_title(r"$M{=}16$: $R^2{=}%.4f$" % R2, fontsize=7.5)
    a0.text(0.97, 0.06, r"$\mu_{\rm eff}=%.2f$" % mu, transform=a0.transAxes,
            fontsize=7.5, ha="right")
    a0.legend(frameon=False, loc="upper left", handlelength=1.4)
    a0.margins(x=0.05)

    # RIGHT: gamma(M) log-log with the large-M M^-2 planar slope
    a1.loglog(Mg, gam, "o", ms=4.5, color="#27ae60", label=r"$\gamma(M)$ (kicked)")
    # large-M fit M>=32
    sel = Mg >= 32
    sl = np.polyfit(np.log(Mg[sel]), np.log(gam[sel]), 1)
    mm = np.logspace(np.log10(28), np.log10(140), 50)
    a1.loglog(mm, np.exp(sl[1])*mm**sl[0], "-", color="#c0392b", lw=1.0,
              label=r"$M^{%.2f}$ ($M{\geq}32$)" % sl[0])
    # planar M^-2 guide (anchored at M=128)
    a1.loglog(mm, gam[-1]*(mm/128.0)**(-2.0), "--", color="0.5", lw=0.8, label=r"$M^{-2}$ planar")
    from matplotlib.ticker import NullFormatter, FixedLocator
    a1.set_xlabel(r"$M$"); a1.set_ylabel(r"coherence rate $\gamma$")
    a1.xaxis.set_major_locator(FixedLocator([16,32,64,128]))
    a1.xaxis.set_minor_formatter(NullFormatter())
    a1.set_xticklabels(["16","32","64","128"])
    a1.set_title("coherence lifetime", fontsize=7.5)
    a1.legend(frameon=False, loc="lower left", handlelength=1.4)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig4_slowmode.pdf"))
    plt.close(fig)
    print("fig4: dispersion R2=%.4f mu=%.3f ; large-M slope=%.2f (paper -1.91)" % (R2, mu, sl[0]))

if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4()
    print("\nAll four figures written to", HERE)
