"""
MAXWELL-STRESS FORCE METER (Paper D instrument, D24).
Calibrates the momentum-flux / Maxwell-stress force meter: the force on a charge is recovered by
integrating the Maxwell stress tensor over a closed surface enclosing it, with NO reference to the
force law itself. Here the meter is validated against the exact Coulomb force, INCLUDING its sign
flip (like charges repel, unlike attract).

SETUP (c = eps0 = 1, matching D's units): two point charges q1 at (-d/2,0,0) and q2 at (+d/2,0,0).
The closed surface enclosing q2 is the bisecting plane x=0 (outward normal -x) closed by a hemisphere
at infinity (T ~ 1/R^4 -> 0). The measured force is therefore
    F_x(on q2) = - integral over the x=0 plane of  T_xx  dy dz ,
    T_xx = E_x^2 - 1/2 |E|^2  (eps0 = 1).
The E field on the plane is the exact two-charge field E = sum_i q_i (r-r_i)/(4 pi |r-r_i|^3); this
isolates and calibrates the STRESS-INTEGRAL instrument (the error-prone part) against the analytic
force F_analytic = q1 q2 / (4 pi d^2). In production the identical surface integral runs on the
suite's FDTD fields; the retarded/phasor cross-stress version generalizes this to radiating sources.

Single-file numpy; runs in seconds. Writes data/force_meter.json.
"""
import numpy as np, json, os, time

def force_via_stress(q1, q2, d, ymax, h):
    """F_x on q2 from the Maxwell-stress integral over the bisecting plane x=0."""
    y = np.arange(-ymax, ymax + h, h)
    Y, Z = np.meshgrid(y, y, indexing="ij")

    def Efield(q, x0):                       # field of charge q at (x0,0,0), evaluated on plane x=0
        rx = -x0; ry = Y; rz = Z
        r3 = (rx * rx + ry * ry + rz * rz) ** 1.5
        k = q / (4 * np.pi)
        return k * rx / r3, k * ry / r3, k * rz / r3

    e1x, e1y, e1z = Efield(q1, -d / 2.0)
    e2x, e2y, e2z = Efield(q2, +d / 2.0)
    Ex, Ey, Ez = e1x + e2x, e1y + e2y, e1z + e2z
    Txx = Ex * Ex - 0.5 * (Ex * Ex + Ey * Ey + Ez * Ez)
    return -np.sum(Txx) * h * h              # outward normal -x over the x>0 region

if __name__ == "__main__":
    t0 = time.time()
    print("MAXWELL-STRESS FORCE METER -- surface stress integral vs exact Coulomb (c=eps0=1)\n")
    print(f"  {'q1':>4}{'q2':>4}{'d':>5}{'F_meter':>14}{'F_Coulomb':>14}{'rel.err':>9}{'sign':>10}")
    rows = []
    worst = 0.0
    for (q1, q2, kind) in [(1.0, 1.0, "like (repel)"), (1.0, -1.0, "unlike (attract)")]:
        for d in (15.0, 20.0, 30.0):
            ymax = max(150.0, 12.0 * d); h = 0.5
            Fm = force_via_stress(q1, q2, d, ymax, h)
            Fa = q1 * q2 / (4 * np.pi * d * d)
            err = abs(Fm - Fa) / abs(Fa) * 100
            worst = max(worst, err)
            sign_ok = (np.sign(Fm) == np.sign(Fa))
            print(f"  {q1:>4.0f}{q2:>4.0f}{d:>5.0f}{Fm:>14.4e}{Fa:>14.4e}{err:>8.2f}%"
                  f"{('OK' if sign_ok else 'FLIP!'):>10}  [{kind}]")
            rows.append({"q1": q1, "q2": q2, "d": d, "F_meter": float(Fm),
                         "F_coulomb": float(Fa), "rel_err_pct": float(err),
                         "sign_correct": bool(sign_ok), "kind": kind})
    wall = time.time() - t0
    all_sign = all(r["sign_correct"] for r in rows)
    print("\n" + "=" * 78)
    print(f"  worst-case relative error vs analytic Coulomb: {worst:.2f}%")
    print(f"  sign correct in all cases (repel/attract flip): {all_sign}")
    ok = worst < 4.0 and all_sign
    print(f"  VERDICT: {'PASS -- Maxwell-stress meter recovers the Coulomb force incl. sign flips to <4%' if ok else 'CHECK -- error or sign off (see rows)'}")
    out = {
        "instrument": "Maxwell-stress-tensor surface-integral force meter (T_ij = E_i E_j - 1/2 delta_ij E^2, eps0=1)",
        "benchmark": "exact Coulomb F = q1 q2 / (4 pi d^2), incl. sign (like=repel, unlike=attract)",
        "field": "exact analytic two-charge field on the bisecting plane (calibrates the stress integral)",
        "rows": rows, "worst_rel_err_pct": float(worst), "all_signs_correct": all_sign,
        "wall_s": wall, "provenance": "force_meter.py, local CPU fp64",
    }
    dest = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "force_meter.json")
    json.dump(out, open(dest, "w"), indent=1)
    print(f"\n  wall {wall:.1f}s | archived: {dest}")
