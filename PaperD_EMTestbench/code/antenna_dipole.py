"""
HALF-WAVE DIPOLE radiation resistance + resonance sweep (Paper D, D2/D3) -- the UN-QUEUED runner.
This drives the exact validated FDTD physics in antenna_dipole_queued.py (imported verbatim, no
re-implementation) as a resonance sweep: for each drive-frequency factor wfac it measures the input
impedance Z_in = R + iX (in Z0 = sqrt(mu0/eps0) units) of a center-fed lambda/2 PEC wire, finds the
reactance zero (resonance), and reports the radiation resistance R_rad/Z0 there and the resonance
"shortening factor" (= wfac at Im Z = 0; a real thin-wire dipole resonates slightly below the ideal
half-wave frequency, the finite-thickness shortening).

Engine: 3D Yee FDTD, thin-wire PEC dipole, 1-cell feed gap, CW ramp; P via far shell, Z_in via
gap-voltage / feed-current phasor quadrature (see antenna_dipole_queued.run).

Usage:
    python antenna_dipole.py --N 160 --lam 32                    # reduced-res sweep (Machine-A)
    python antenna_dipole.py --N 288 --lam 48                    # production res (~hours; Kaggle/DGX)
    python antenna_dipole.py --facs 0.88,0.92,0.94,0.96,0.98,1.0,1.04
Writes data/antenna_sweep.json (tagged with the resolution used).
"""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from antenna_dipole_queued import run           # reuse the exact validated physics

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=160, help="cubic grid size")
    ap.add_argument("--lam", type=int, default=32, help="wavelength in cells (wire length = lam/2)")
    ap.add_argument("--facs", default="0.88,0.92,0.94,0.96,0.98,1.00,1.04",
                    help="comma list of drive-frequency factors to sweep")
    a = ap.parse_args()
    facs = [float(x) for x in a.facs.split(",")]
    print(f"HALF-WAVE DIPOLE resonance sweep  N={a.N}^3  lam={a.lam}  "
          f"(target R_rad/Z0=0.194 = 73 ohm at reactance zero)\n", flush=True)
    t0 = time.time(); rows = []
    for f in facs:
        P, I0, R, X = run(a.N, a.lam, wfac=f)
        rows.append({"wfac": f, "R_over_Z0": float(R), "X_over_Z0": float(X),
                     "P": float(P), "I0": float(I0)})
        print(f"  wfac={f:.2f}:  R/Z0 = {R:.3f}   X/Z0 = {X:+.3f}    ({time.time()-t0:,.0f}s)", flush=True)
    best = min(rows, key=lambda r: abs(r["X_over_Z0"]))
    wall = time.time() - t0
    print("\n" + "=" * 78)
    print(f"  reactance zero (min|X|):  wfac = {best['wfac']:.2f}   R_rad/Z0 = {best['R_over_Z0']:.3f}"
          f"   X/Z0 = {best['X_over_Z0']:+.3f}")
    print(f"  MEASURED  R_rad/Z0 = {best['R_over_Z0']:.3f}  (target 0.194)")
    print(f"  MEASURED  shortening factor = {best['wfac']:.2f}  (was placeholder 0.88)")
    edge = (best['wfac'] == facs[0] or best['wfac'] == facs[-1])
    if edge:
        print("  NOTE: reactance zero sits at a sweep-grid EDGE -- widen --facs to bracket resonance.")
    out = {
        "experiment": "half-wave dipole R_rad/Z0 + resonance shortening (D2/D3)",
        "engine": "antenna_dipole_queued.run (3D Yee thin-wire PEC dipole, phasor Z_in, far-shell P)",
        "N": a.N, "lam": a.lam, "facs": facs, "rows": rows,
        "resonance_wfac": best["wfac"], "R_rad_over_Z0_at_resonance": best["R_over_Z0"],
        "X_over_Z0_at_resonance": best["X_over_Z0"],
        "target_R_rad_over_Z0": 0.194, "resonance_at_grid_edge": bool(edge),
        "wall_s": wall, "resolution_note": "reduced-resolution run; see convergence note in report",
        "provenance": "antenna_dipole.py (imports antenna_dipole_queued), local CPU fp64",
    }
    dest = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "data", "antenna_sweep.json")
    json.dump(out, open(dest, "w"), indent=1)
    print(f"\n  wall {wall:.1f}s | archived: {dest}")
