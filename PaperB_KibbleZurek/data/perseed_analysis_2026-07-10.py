#!/usr/bin/env python
"""Per-seed analysis of the KZ 3D decisive re-run (2026-07-09).

Parses every per-seed 'amplitude-matched count' line from the archived run log
(kz3d_rerun_2026-07-09.log, 62 quenches: 10 seeds x 5 rates + 12 seeds at tau=800),
computes per-tau mean/std/sem of the defect density, the per-seed slope ensemble
(seeds 1-10, full coverage across all 6 taus), the seed-ensemble standard error of
the fitted slope, the 10-seed vs 12-seed closure at tau=800, and the per-seed 3D
matched-stage values <phi^2>/|eps(t*)| (stage uniformity, previously 2D-only).

Write-once: refuses to run if the output JSON already exists.
READ-ONLY on all raw data files.
"""
import hashlib
import json
import math
import os
import re
import sys

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(BASE, "kz3d_rerun_2026-07-09.log")
RES = os.path.join(BASE, "results_decisive_rerun_2026-07-09.json")
DOCKER = os.path.join(BASE, "kz3d_dockerlogs.txt")
OUT = os.path.join(BASE, "perseed_analysis_2026-07-10.json")

if os.path.exists(OUT):
    sys.exit("REFUSING: output already exists (write-once): " + OUT)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


PAT = re.compile(
    r"tau_Q=(\d+) seed=(\d+): amplitude-matched count at "
    r"t\*=([\d.]+) \(eps=(-?[\d.]+), <phi\^2>=([\d.]+)\): (\d+)"
)

recs = []
with open(LOG) as f:
    for line in f:
        m = PAT.search(line)
        if m:
            recs.append(
                dict(
                    tau=int(m.group(1)),
                    seed=int(m.group(2)),
                    tstar=float(m.group(3)),
                    eps=float(m.group(4)),
                    phi2=float(m.group(5)),
                    count=int(m.group(6)),
                )
            )
assert len(recs) == 62, "expected 62 per-seed quench lines, got %d" % len(recs)

# cross-check: docker log carries the identical per-seed lines
with open(DOCKER, errors="replace") as f:
    dock = f.read()
missing_in_docker = [
    r for r in recs
    if ("tau_Q=%d seed=%d" % (r["tau"], r["seed"])) not in dock
    or (": %d" % r["count"]) not in dock
]
assert not missing_in_docker, "docker log missing per-seed lines"

res = json.load(open(RES))
taus = res["taus"]
N3 = res["N"] ** 3

per_tau = {}
all_stages = []
for i, tau in enumerate(taus):
    rows = sorted([r for r in recs if r["tau"] == tau], key=lambda r: r["seed"])
    counts = np.array([r["count"] for r in rows], dtype=float)
    dens = counts / N3
    stages = np.array([r["phi2"] / abs(r["eps"]) for r in rows])
    all_stages.extend(stages.tolist())
    nseed = len(rows)
    # cross-checks against the archived aggregate JSON
    assert int(counts.sum()) == res["bin_counts"][i], (tau, counts.sum())
    assert np.isclose(dens.mean(), res["n"][i], rtol=1e-9), (tau, dens.mean())
    assert nseed == res["seeds_per_tau"][str(tau)]
    per_tau[str(tau)] = {
        "n_seeds": nseed,
        "counts": [int(c) for c in counts],
        "bin_count_sum": int(counts.sum()),
        "count_mean": counts.mean(),
        "count_std_ddof1": counts.std(ddof=1),
        "count_sem": counts.std(ddof=1) / math.sqrt(nseed),
        "count_rel_std_pct": 100.0 * counts.std(ddof=1) / counts.mean(),
        "density_mean": dens.mean(),
        "density_std_ddof1": dens.std(ddof=1),
        "density_sem": dens.std(ddof=1) / math.sqrt(nseed),
        "stage_values": [round(s, 4) for s in stages],
        "stage_min": round(stages.min(), 4),
        "stage_max": round(stages.max(), 4),
        "stage_mean": round(stages.mean(), 4),
    }

ln_tau = np.log(np.array(taus, dtype=float))

# --- merged slope (mean density per tau; 12 seeds at tau=800), as in the archived JSON
mean_dens = np.array([per_tau[str(t)]["density_mean"] for t in taus])
A = np.vstack([ln_tau, np.ones_like(ln_tau)]).T
coef, residuals, _, _ = np.linalg.lstsq(A, np.log(mean_dens), rcond=None)
slope_merged = coef[0]
assert np.isclose(slope_merged, res["slope"], atol=5e-6), slope_merged
# regression SE of the 6-point fit
fit = A @ coef
rss = float(np.sum((np.log(mean_dens) - fit) ** 2))
sxx = float(np.sum((ln_tau - ln_tau.mean()) ** 2))
slope_regression_se = math.sqrt(rss / (len(taus) - 2) / sxx)

# --- 10-seed slope (tau=800 restricted to seeds 1-10): closure check
mean_dens_10 = []
for t in taus:
    rows = [r for r in recs if r["tau"] == t and r["seed"] <= 10]
    mean_dens_10.append(np.mean([r["count"] for r in rows]) / N3)
coef10, _, _, _ = np.linalg.lstsq(A, np.log(np.array(mean_dens_10)), rcond=None)
slope_10seed = coef10[0]

# --- per-seed slope ensemble: seeds 1-10 have full coverage across all 6 taus
per_seed_slopes = {}
for s in range(1, 11):
    d = []
    for t in taus:
        row = [r for r in recs if r["tau"] == t and r["seed"] == s]
        assert len(row) == 1
        d.append(row[0]["count"] / N3)
    c, _, _, _ = np.linalg.lstsq(A, np.log(np.array(d)), rcond=None)
    per_seed_slopes[str(s)] = c[0]

ps = np.array(list(per_seed_slopes.values()))
seed_slope_mean = ps.mean()
seed_slope_std = ps.std(ddof=1)
seed_slope_sem = seed_slope_std / math.sqrt(len(ps))

stages = np.array(all_stages)

out = {
    "analysis": "perseed_analysis_2026-07-10",
    "inputs": {
        "log": os.path.basename(LOG),
        "log_sha256": sha256(LOG),
        "results_json": os.path.basename(RES),
        "results_json_sha256": sha256(RES),
        "docker_log": os.path.basename(DOCKER),
        "docker_log_sha256": sha256(DOCKER),
    },
    "n_quenches": len(recs),
    "N": res["N"],
    "taus": taus,
    "per_tau": per_tau,
    "slope_merged_12seed": slope_merged,
    "slope_merged_matches_archived": True,
    "slope_regression_se_6pt": slope_regression_se,
    "slope_10seed_only": slope_10seed,
    "closure_10seed_vs_12seed": abs(slope_merged - slope_10seed),
    "per_seed_slopes_seeds1to10": {k: round(v, 5) for k, v in per_seed_slopes.items()},
    "seed_slope_mean": seed_slope_mean,
    "seed_slope_std_ddof1": seed_slope_std,
    "seed_slope_sem": seed_slope_sem,
    "quoted_stat_error_recommendation": round(seed_slope_sem, 3),
    "distance_to_MF_-0.75_in_sem": abs(slope_merged - (-0.75)) / seed_slope_sem,
    "distance_to_O3_-0.875_in_sem": abs(slope_merged - (-0.875)) / seed_slope_sem,
    "stage_3d": {
        "definition": "<phi^2>/|eps(t*)| per seed, from the 3-dp log fields (rounding ~+-0.004)",
        "n_values": len(all_stages),
        "min": round(stages.min(), 4),
        "max": round(stages.max(), 4),
        "mean": round(stages.mean(), 4),
        "std_ddof1": round(stages.std(ddof=1), 4),
    },
    "notes": [
        "Seeds 1-10 at tau=800 sum to 1964 and seeds 11-12 add 362: the re-run deterministically",
        "reproduces the 2026-07 decisive (1964) + topup (362) numbers as ONE clean 62-quench",
        "production run with full per-seed logging - no merge/topup needed.",
        "Per-seed slopes pair seed index s across taus (independent streams; pairing is a",
        "labeling convention, same as the 2D per_seed_slopes analysis).",
        "Stage values derive from 3-decimal log fields; quantization adds ~+-0.004.",
    ],
}


def default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    raise TypeError(type(o))


with open(OUT, "w") as f:
    json.dump(out, f, indent=1, default=default)
print("WROTE", OUT)
print("slope_merged        = %.4f" % slope_merged)
print("slope_10seed_only   = %.4f (closure %.4f)" % (slope_10seed, abs(slope_merged - slope_10seed)))
print("per-seed slopes     =", " ".join("%.4f" % v for v in ps))
print("seed mean/std/sem   = %.4f / %.4f / %.4f" % (seed_slope_mean, seed_slope_std, seed_slope_sem))
print("regression SE (6pt) = %.4f" % slope_regression_se)
print("stage 3D min/max    = %.4f / %.4f (n=%d)" % (stages.min(), stages.max(), len(all_stages)))
print("z(MF -0.75)         = %.2f sem ; z(O3 -0.875) = %.2f sem"
      % (out["distance_to_MF_-0.75_in_sem"], out["distance_to_O3_-0.875_in_sem"]))
