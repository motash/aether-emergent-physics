#!/usr/bin/env python3
"""
make_figs_BH.py -- regenerate the two deposited figures of Paper BH from the
archived per-run summary JSONs. This is a REPRODUCER for already-verified
figures (no new science): it plots ONLY the summary scalars actually on disk
(tau_trap, r_h_max, rho_peak) -- the 256^3 field snapshots were not archived,
but neither figure needs them.

Inputs (read-only), relative to this script (sims/ -> ../data/):
  data/harvest_bh_sweep_2026-07-12/bh_sweep_prod_results_2026-07-12.json
      -> 12-point robustness grid (v0 x alpha) + 5 higher-v0 threshold points
  data/harvest_bh_thresh_2026-07-12/bh_sweep_prod_results_2026-07-12.json
      -> 4 low-v0 threshold points (v0 = 0.1-0.4, alpha = 0.6)
  data/BH_FINAL_ANALYSIS_2026-07-11.json   (loaded only to cross-check the
      fiducial (0.6,2.5) point; the grid's own single run is what the figure plots)

Outputs (default = paper root, overwriting the deposited PDFs):
  fig_robustness.pdf  -- 3 panels: tau_trap, max r_h, rho_peak vs v0, per alpha
  fig_threshold.pdf   -- max trapped radius r_h vs v0 at alpha=0.6, with v0* ~ 0.45

Usage:
  python sims/make_figs_BH.py                 # overwrite deposited PDFs
  python sims/make_figs_BH.py --outdir /tmp   # write elsewhere (compare first)
  python sims/make_figs_BH.py --png           # also emit .png alongside
"""
import json, os, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
DATA = os.path.join(ROOT, "data")
SWP  = os.path.join(DATA, "harvest_bh_sweep_2026-07-12",  "bh_sweep_prod_results_2026-07-12.json")
THR  = os.path.join(DATA, "harvest_bh_thresh_2026-07-12", "bh_sweep_prod_results_2026-07-12.json")
FIN  = os.path.join(DATA, "BH_FINAL_ANALYSIS_2026-07-11.json")

ALPHAS = [0.4, 0.6, 0.8]          # matplotlib C0/C1/C2 = blue/orange/green
V0_GRID = [1.5, 2.0, 2.5, 3.0]


def load_points(path):
    with open(path) as f:
        return json.load(f).get("points", [])


def build_robustness(swp_pts):
    """grid points grouped by alpha -> {alpha: {v0:[...], tau:[...], rh:[...], rho:[...]}}"""
    out = {a: {"v0": [], "tau": [], "rh": [], "rho": []} for a in ALPHAS}
    grid = sorted([p for p in swp_pts if p.get("kind") == "grid"], key=lambda p: (p["alpha"], p["v0"]))
    for p in grid:
        a = p["alpha"]
        if a not in out:
            continue
        out[a]["v0"].append(p["v0"])
        out[a]["tau"].append(p["tau_trap"])
        out[a]["rh"].append(p["r_h_max"])
        out[a]["rho"].append(p["rho_peak"])
    return out


def build_threshold(swp_pts, thr_pts):
    """all alpha=0.6 points across both harvests, deduped by v0, sorted."""
    seen = {}
    for p in thr_pts + swp_pts:
        if p.get("alpha") == 0.6:
            seen.setdefault(round(p["v0"], 3), (p["v0"], p["r_h_max"]))
    line = sorted(seen.values(), key=lambda t: t[0])
    return [t[0] for t in line], [t[1] for t in line]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=ROOT, help="output directory (default: paper root)")
    ap.add_argument("--png", action="store_true", help="also write .png next to each .pdf")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    swp_pts = load_points(SWP)
    thr_pts = load_points(THR)

    # ---- cross-check the fiducial (0.6, 2.5) 3-seed file is consistent with the grid point
    try:
        fin = json.load(open(FIN))
        fid_tau = fin["cross_run"]["trapped_mean"]
        g = next(p for p in swp_pts if p.get("kind") == "grid" and p["alpha"] == 0.6 and p["v0"] == 2.5)
        print(f"[xcheck] fiducial (0.6,2.5): 3-seed tau_trap mean={fid_tau:.2f} vs grid single-run "
              f"tau_trap={g['tau_trap']:.2f} (figure plots the grid single run)")
    except Exception as e:
        print(f"[xcheck] skipped ({e})")

    rob = build_robustness(swp_pts)
    ng = sum(len(rob[a]["v0"]) for a in ALPHAS)
    print(f"[fig1] robustness grid points loaded: {ng} (expect 12)")

    v0_thr, rh_thr = build_threshold(swp_pts, thr_pts)
    print(f"[fig2] threshold v0 = {v0_thr}")
    print(f"[fig2] threshold r_h= {rh_thr}")

    # ============================ FIG 1: robustness =========================
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    fig.suptitle(r"Robustness over $(v_0,\alpha)$: trapped surface + bounce everywhere, "
                 r"$\alpha$-independent")
    ykeys = [("tau", r"$\tau_{\rm trap}$"),
             ("rh",  r"max $r_h$ (lattice)"),
             ("rho", r"$\rho_{\rm peak}/\rho_0$")]
    for ax, (k, ylab) in zip(axes, ykeys):
        for a in ALPHAS:
            ax.plot(rob[a]["v0"], rob[a][k], "o-", label=fr"$\alpha={a}$")
        ax.set_xlabel(r"$v_0$")
        ax.set_ylabel(ylab)
    axes[0].axhline(10, ls=":", color="0.5", lw=1)   # tau_trap > 10 reference
    axes[0].legend(frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p1 = os.path.join(args.outdir, "fig_robustness.pdf")
    fig.savefig(p1)
    if args.png:
        fig.savefig(p1[:-4] + ".png", dpi=110)
    plt.close(fig)
    print(f"[fig1] wrote {p1}")

    # ============================ FIG 2: threshold ==========================
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.set_title(r"Critical formation threshold ($\alpha=0.6$)")
    ax.plot(v0_thr, rh_thr, "o-", color="crimson")
    ax.axvline(0.45, ls="--", color="k", lw=1)
    ax.text(0.47, 40, r"$v_0^*\approx 0.45$", rotation=0)
    ax.axhspan(-2, 3, color="0.85", zorder=0)
    ax.text(0.55, 4.5, "regular bounce\n(no trapped surface)", color="0.4", fontsize=9)
    ax.set_xlabel(r"$v_0$")
    ax.set_ylabel(r"max trapped radius $r_h$ (lattice)")
    ax.set_ylim(-2, 80)
    fig.tight_layout()
    p2 = os.path.join(args.outdir, "fig_threshold.pdf")
    fig.savefig(p2)
    if args.png:
        fig.savefig(p2[:-4] + ".png", dpi=110)
    plt.close(fig)
    print(f"[fig2] wrote {p2}")


if __name__ == "__main__":
    main()
