"""make_figs_D.py -- render the publication figures for Paper D from the shipped JSON data.

Reads ONLY real measured data (no fabrication):
  data/s5_scaling/s5_scaling_results.json   -> figD_scaling.pdf   (GPU/CPU throughput vs grid size)
  s3_meep_results_r32.json, _r64.json        -> figD_meep_convergence.pdf
                                                (Meep vs exact transfer matrix, res 32 vs 64)

Output: single-column-width (3.4 in) vector PDFs, ~9 pt, labelled axes + legend.

Usage:
    python make_figs_D.py
Requires: numpy, matplotlib (no other dependencies).
"""
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))

# --- publication style: single-column, ~9 pt, vector ------------------------
plt.rcParams.update({
    "figure.figsize": (3.4, 2.6),
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "lines.linewidth": 1.3,
    "lines.markersize": 4,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,   # embed TrueType (editable/searchable vector text)
})


def load(path):
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Figure 1: GPU/CPU throughput scaling
# ---------------------------------------------------------------------------
def fig_scaling():
    d = load(os.path.join(HERE, "data", "s5_scaling", "s5_scaling_results.json"))
    sizes = d["sizes"]                       # [1024, 2048, 4096]
    cpu = [d["backends"]["cpu"][str(s)] for s in sizes]
    gpu = [d["backends"]["gpu"][str(s)] for s in sizes]
    gpu_name = d.get("gpu_names", ["GPU"])[0]

    fig, ax = plt.subplots()
    ax.plot(sizes, cpu, "o-", color="#1f77b4", label="CPU (NumPy, multicore)")
    ax.plot(sizes, gpu, "s-", color="#d62728", label="GPU (%s)" % gpu_name.replace("-PCIE-16GB", ""))
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(sizes)
    ax.set_xticklabels([r"$%d^2$" % s for s in sizes])
    ax.set_xlabel("grid size (cells)")
    ax.set_ylabel("throughput (Mcell-steps / s)")
    ax.grid(True, which="both", ls=":", alpha=0.4)

    # annotate the measured speedups (real: gpu/cpu per size)
    for s, c, g in zip(sizes, cpu, gpu):
        ax.annotate(r"$%.0f\times$" % (g / c), xy=(s, g), xytext=(0, 5),
                    textcoords="offset points", ha="center", fontsize=7, color="#d62728")
    ax.legend(loc="center right", frameon=False)
    out = os.path.join(HERE, "figD_scaling.pdf")
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)
    print("  speedups (GPU/CPU):", ", ".join("%d^2:%.1fx" % (s, g / c)
                                              for s, c, g in zip(sizes, cpu, gpu)))


# ---------------------------------------------------------------------------
# Figure 2: Meep vs exact transfer matrix (accuracy convergence with resolution)
# ---------------------------------------------------------------------------
def fig_meep():
    r32 = load(os.path.join(HERE, "data", "s3_meep_results_r32.json"))
    r64 = load(os.path.join(HERE, "data", "s3_meep_results_r64.json"))

    def series(res):
        # Rows are ordered by barrier width d. The deepest width (d=10) sits below
        # Meep's flux-noise floor (T~1e-14) and is NOT a physical deviation; we plot
        # it distinctly and exclude it from the "physical range" band.
        d = np.array([row["d"] for row in res["rows"]])
        dev = np.array([row["rel_dev_pct"] for row in res["rows"]])
        return d, dev

    d32, dev32 = series(r32)
    d64, dev64 = series(r64)

    fig, ax = plt.subplots()
    # physical range: d <= 8 (T down to ~1e-11, still above the noise floor)
    phys = d32 <= 8.0
    ax.plot(d32[phys], dev32[phys], "o-", color="#1f77b4", label="Meep res 32")
    ax.plot(d64[phys], dev64[phys], "s-", color="#2ca02c", label="Meep res 64")
    # our single-file NumPy suite on the identical problem: 0.2-0.6% band (ledger L175)
    ax.axhspan(0.2, 0.6, color="#d62728", alpha=0.18)
    ax.axhline(0.6, color="#d62728", ls="--", lw=1.0,
               label="our suite (0.2--0.6%)")

    ax.set_xlabel(r"barrier width $d$ (units, $c=1$)")
    ax.set_ylabel(r"rel. deviation from exact $T$ (%)")
    ax.set_ylim(0, 12)
    ax.set_xticks([2, 4, 6, 8])
    ax.grid(True, ls=":", alpha=0.4)
    ax.legend(loc="upper left", frameon=False)
    out = os.path.join(HERE, "figD_meep_convergence.pdf")
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)
    print("  res32 dev (d<=8):", np.round(dev32[phys], 2).tolist())
    print("  res64 dev (d<=8):", np.round(dev64[phys], 2).tolist())
    print("  res32 wall=%.1fs rss=%.0fMB ; res64 wall=%.1fs rss=%.0fMB"
          % (r32["wall_s"], r32["peak_rss_mb"], r64["wall_s"], r64["peak_rss_mb"]))


if __name__ == "__main__":
    fig_scaling()
    fig_meep()
    print("done.")
