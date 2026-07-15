#!/usr/bin/env python3
"""make_figs_C.py -- figures for Paper C from the hashed harvest (READ-ONLY on data).
Produces figC_dynamics.pdf: (a) scale factor a(t) over the t=300 tail with turnaround
maxima / bounce minima annotated (the "one bounce, then damped thermalization" headline),
(b) the topological-defect census (Burgers count) showing the ~8377 quench at the bounce.
Both panels are independent of the energy-condition (NEC/SEC) wording under referee review.
Data: sims/bounce_3d/harvest_amd_2026-07-12/extracted/out_t300tail + a decisive t=90 run.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
H = os.path.join(HERE, "sims", "bounce_3d", "harvest_amd_2026-07-12", "extracted")
TAIL = os.path.join(H, "out_t300tail", "v2decisive_n3e4_records.jsonl")
DEC  = os.path.join(H, "out_decisiveV2", "arm-off_seed-0", "v2decisive_n3e4_records.jsonl")

def load(path, keys):
    out = {k: [] for k in keys}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            for k in keys:
                out[k].append(r.get(k, np.nan))
    return {k: np.array(v, float) for k, v in out.items()}

def local_extrema(t, a, want_max, min_sep=40):
    """simple prominence-free extrema with a minimum index separation."""
    idx = []
    for i in range(1, len(a) - 1):
        if want_max and a[i] >= a[i-1] and a[i] > a[i+1]:
            idx.append(i)
        if (not want_max) and a[i] <= a[i-1] and a[i] < a[i+1]:
            idx.append(i)
    # thin: keep the strongest within each min_sep window
    kept = []
    for i in idx:
        if kept and (i - kept[-1]) < min_sep:
            if (want_max and a[i] > a[kept[-1]]) or ((not want_max) and a[i] < a[kept[-1]]):
                kept[-1] = i
        else:
            kept.append(i)
    return kept

tail = load(TAIL, ["t", "a"])
dec  = load(DEC,  ["t", "burgers_n"])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.6))

# ---- (a) scale factor + damping envelope
t, a = tail["t"], tail["a"]
ax1.plot(t, a, lw=0.9, color="#1f4e79")
maxi = local_extrema(t, a, True)
mini = local_extrema(t, a, False)
# annotate the first handful of clean turnarounds
for i in maxi[:5]:
    ax1.plot(t[i], a[i], "^", color="#c00000", ms=5)
for i in mini[:5]:
    ax1.plot(t[i], a[i], "v", color="#2e7d32", ms=5)
if maxi:
    ax1.annotate(f"$a_{{\\max}}$: {a[maxi[0]]:.2f}$\\to${a[maxi[min(3,len(maxi)-1)]]:.2f}",
                 xy=(t[maxi[0]], a[maxi[0]]), xytext=(t[maxi[0]]+35, a[maxi[0]]-0.02),
                 fontsize=8, color="#c00000")
ax1.axhline(0.60, ls=":", color="gray", lw=0.8)
ax1.text(230, 0.63, "thermalized $a\\simeq0.60$", fontsize=8, color="gray")
ax1.set_xlabel("time $t$"); ax1.set_ylabel("scale factor $a(t)$")
ax1.set_title("(a) one non-singular bounce, then damping", fontsize=9)

# ---- (b) defect census
tt, bn = dec["t"], dec["burgers_n"]
ax2.plot(tt, bn, lw=1.0, color="#7030a0")
bmax = np.nanmax(bn)
ax2.axhline(bmax, ls=":", color="gray", lw=0.8)
ax2.text(tt[len(tt)//6], bmax*0.9, f"quench $\\approx${int(round(bmax))} defects",
         fontsize=8, color="#7030a0")
ax2.set_xlabel("time $t$"); ax2.set_ylabel("Burgers-circuit defect count")
ax2.set_title("(b) topological-defect census at the bounce", fontsize=9)

plt.tight_layout()
out = os.path.join(HERE, "figC_dynamics.pdf")
plt.savefig(out); print("wrote", out)
print(f"  maxima a: {[round(float(a[i]),2) for i in maxi[:5]]}")
print(f"  minima a: {[round(float(a[i]),2) for i in mini[:5]]}")
print(f"  peak defect count: {int(round(bmax))}")
