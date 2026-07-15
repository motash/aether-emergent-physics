"""Extended-t_max sub-threshold test for Paper BH (Gemini ruling 2026-07-14).

Re-runs ONLY the sub-threshold v0<=0.4 cases (alpha=0.6, prod L=256 geometry) at a much
larger t_max to test whether a bounce (central radial-velocity reversal) EVER occurs below
the measured formation threshold v0*~0.45, or whether it fundamentally fails. Reuses the
VERBATIM evolution from bh_sweep_kernel.py (imported as a module -- NOT modified). The only
thing changed vs the deposited prod run is t_max (and the choice of v0 values).

Decisive metric: track the shell-averaged central radial velocity vin(t) (=hr[3], negative
= inflow). A bounce means vin goes positive (outflow) at some time AFTER the central density
peak. If vin never turns positive over the extended window, the bounce definitively fails.

Usage:
  python sims/bh_extend_tmax.py --tmax 160                 # v0={0.1..0.4}+controls, L=256
  python sims/bh_extend_tmax.py --tmax 160 --L 128         # reduced resolution (report as such)
  python sims/bh_extend_tmax.py --tmax 40 --only 0.4       # timing probe
"""
import json, os, sys, time, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bh_sweep_kernel as K   # verbatim evolution; module-level has no side effects


def geometry(L):
    # prod geometry scales with L (prod is L=256, r0shell=60, sponge_r=118)
    s = L / 256.0
    return dict(r0shell=60.0 * s, wsh=10.0 * s, sponge_r=118.0 * s, sponge_w=8.0 * s)


def run_one(v0, alpha, L, tmax, force_numpy):
    xp, backend = K.get_backend(force_numpy=force_numpy)
    g = geometry(L)
    t0 = time.time()
    samples = K.implode(xp, backend, L, v0, alpha, g["r0shell"], g["wsh"], tmax,
                        0.35, 0.5, g["sponge_r"], g["sponge_w"], log=lambda *a, **k: None)
    obs = K.observables(samples)
    ts  = [s[0] for s in samples]
    rho = [s[2] for s in samples]
    vin = [s[3] for s in samples]         # central shell-averaged radial velocity
    ipk = int(np.argmax(rho))
    # reversal = central vin turns positive (outflow) at any sample at/after the density peak
    rev = [ts[i] for i in range(ipk, len(ts)) if vin[i] > 0]
    t_reversal = rev[0] if rev else None
    return dict(
        v0=v0, alpha=alpha, L=L, tmax=tmax, backend=backend,
        wall_s=round(time.time() - t0, 1), n_samples=len(samples),
        rho_peak=round(max(rho), 4), t_peak=round(ts[ipk], 2),
        vin_min=round(min(vin), 5), vin_max=round(max(vin), 5),
        vin_at_peak=round(vin[ipk], 5), vin_final=round(vin[-1], 5),
        reversal_after_peak=bool(t_reversal is not None), t_reversal=t_reversal,
        bounce_kernel_flag=bool(obs["bounce"]), trapped_forms=bool(obs["trapped_forms"]),
        r_h_max=obs["r_h_max"], tau_trap=obs["tau_trap"],
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmax", type=float, default=160.0)
    ap.add_argument("--L", type=int, default=256)
    ap.add_argument("--alpha", type=float, default=0.6)
    ap.add_argument("--only", type=float, default=None, help="run a single v0 (timing probe)")
    ap.add_argument("--gpu", action="store_true", help="allow cupy if available")
    ap.add_argument("--out", default=None, help="output JSON path")
    args = ap.parse_args()

    if args.only is not None:
        v0s = [args.only]
    else:
        # sub-threshold cases (expected no bounce) + controls just above threshold
        v0s = [0.1, 0.2, 0.3, 0.4, 0.5]

    print(f"BH EXTEND-TMAX  L={args.L}^3  alpha={args.alpha}  tmax={args.tmax}  v0s={v0s}", flush=True)
    results = []
    for v0 in v0s:
        r = run_one(v0, args.alpha, args.L, args.tmax, force_numpy=(not args.gpu))
        results.append(r)
        print(f"  v0={v0}: rho_peak={r['rho_peak']} t_peak={r['t_peak']}/{args.tmax} "
              f"vin(min={r['vin_min']},max={r['vin_max']},final={r['vin_final']}) "
              f"reversal_after_peak={r['reversal_after_peak']} t_rev={r['t_reversal']} "
              f"bounce_flag={r['bounce_kernel_flag']} ({r['wall_s']}s)", flush=True)

    summary = dict(
        purpose="extended-tmax sub-threshold bounce test (Gemini ruling 2026-07-14)",
        L=args.L, alpha=args.alpha, tmax=args.tmax, backend=results[0]["backend"] if results else None,
        reduced_resolution=bool(args.L != 256),
        points=results,
    )
    out = args.out or os.path.join(HERE, "..", "data",
                                   f"bh_extend_tmax_L{args.L}_tmax{int(args.tmax)}_results.json")
    out = os.path.normpath(out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(summary, open(out, "w"), indent=1)
    print(f"\nWROTE {out}", flush=True)
