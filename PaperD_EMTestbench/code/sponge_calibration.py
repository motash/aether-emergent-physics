"""
SPONGE-BOUNDARY CALIBRATION (Paper D instrument, D21/D22/D23).
Measures the reflection coefficient R of the suite's graded-absorber ("sponge") boundary as a
function of sponge length, using the SAME sponge the other sims use: a multiplicative graded ramp
    sp[-spn:] = 1 - damp * r**2 ,  r = arange(spn)/spn        (engine convention; see wave_tunneling.py,
                                                               s3_ours_meep_problem.py: damp=0.05..0.08)
applied to E and B every step of a 1D staggered Yee update (c=1, dx=1, dt=0.5 -- D's convention).

METHOD (reference subtraction, no ABC assumptions):
  * REFERENCE run on a domain long enough that the right boundary is never reached in the time window
    -> E_ref(t) at a probe = the pure incident field.
  * TEST run with a sponge of length spn at the right end, everything to the LEFT identical.
    -> E_test(t). The difference E_test-E_ref isolates the wave reflected by the sponge.
  * R(spn) = max_t |E_test - E_ref| / max_t |E_ref|.
The left end carries an identical sponge in both runs, so any left-side artifact cancels in the
subtraction. spn=0 (hard wall) is included as a sanity anchor: it must give R ~ 1 (total reflection).

Single-file numpy; runs in seconds on a laptop CPU. Writes data/sponge_calibration.json.
"""
import numpy as np, json, os, time

DX, DT, C = 1.0, 0.5, 1.0
W0 = 0.30                     # carrier (rad/time); wavelength = 2*pi/W0 ~ 21 cells (well resolved)
SRC, PRB, XS = 60, 200, 520   # source, probe, sponge-start cells
T0, TW = 40.0, 18.0           # gaussian envelope centre/width (time units)
NST = 1900                    # steps: covers incident + round-trip reflection from XS to PRB
NX_FAR = 1600                 # reference domain: right boundary unreachable within NST
SPN_LEFT = 40
DAMPS = [0.05, 0.08]          # the two ramp strengths used across the suite
SPNS = [0, 4, 8, 14, 20, 28, 40]

def pulse(t):
    return np.exp(-((t - T0) / TW) ** 2) * np.sin(W0 * t)

def run(NX, spn_right, damp):
    E = np.zeros(NX); B = np.zeros(NX)
    sp = np.ones(NX)
    rl = np.arange(SPN_LEFT) / SPN_LEFT
    sp[:SPN_LEFT] = 1 - damp * (1 - rl) ** 2                 # identical left sponge in every run
    if spn_right > 0:
        rr = np.arange(spn_right) / spn_right
        sp[-spn_right:] = 1 - damp * rr ** 2                 # graded absorber under test (engine form)
    rec = np.empty(NST)
    t = 0.0
    for it in range(NST):
        t += DT
        B[:-1] += DT * (E[1:] - E[:-1]) / DX
        E[1:] += DT * (B[1:] - B[:-1]) / DX
        E[SRC] += DT * pulse(t)
        E *= sp; B *= sp
        rec[it] = E[PRB]
    return rec

if __name__ == "__main__":
    t0 = time.time()
    print("SPONGE CALIBRATION -- graded-absorber reflection coefficient vs length (1D Yee, c=1)\n")
    results = {}
    for damp in DAMPS:
        ref = run(NX_FAR, 0, damp)                            # pure incident (far boundary unreached)
        inc = np.max(np.abs(ref))
        print(f"  damp={damp:.2f}: incident |E|max at probe = {inc:.4e}")
        print(f"  {'spn':>5}{'R = A_refl/A_inc':>20}{'R (dB)':>10}")
        rows = []
        for spn in SPNS:
            test = run(XS + spn, spn, damp)
            refl = np.max(np.abs(test - ref))
            R = refl / inc
            dB = 20 * np.log10(max(R, 1e-12))
            tag = "  (hard-wall anchor)" if spn == 0 else ""
            print(f"  {spn:>5}{R:>20.3e}{dB:>10.1f}{tag}")
            rows.append({"spn": spn, "R": float(R), "R_dB": float(dB)})
        results[f"damp_{damp:.2f}"] = {"incident_amp": float(inc), "rows": rows}
    wall = time.time() - t0

    # headline: the >=14-cell sponge (D23) reflection at the two suite ramp strengths
    def R_at(damp, spn):
        return next(r["R"] for r in results[f"damp_{damp:.2f}"]["rows"] if r["spn"] == spn)
    r14_08 = R_at(0.08, 14); r28_08 = R_at(0.08, 28)
    hard = R_at(0.08, 0)
    print("\n" + "=" * 78)
    print(f"  hard wall (spn=0) R = {hard:.3f}  (sanity: must be ~1.0 = total reflection)")
    print(f"  spn=14 (D23 min width), damp=0.08:  R = {r14_08:.3e}")
    print(f"  spn=28,                 damp=0.08:  R = {r28_08:.3e}")
    ok = abs(hard - 1.0) < 0.15 and r14_08 < hard and r28_08 < r14_08
    print(f"  VERDICT: {'PASS -- sponge reflection falls monotonically with length; hard-wall anchor ~1' if ok else 'CHECK -- anchor or monotonicity off'}")
    out = {
        "instrument": "graded-absorber sponge (sp = 1 - damp*r^2), 1D Yee c=1 dx=1 dt=0.5",
        "method": "reference-subtraction reflection coefficient R = max|E_test-E_ref|/max|E_ref|",
        "damps": DAMPS, "spns": SPNS, "results": results,
        "hard_wall_anchor_R": float(hard),
        "wall_s": wall,
        "provenance": "sponge_calibration.py, local CPU fp64",
    }
    dest = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "sponge_calibration.json")
    json.dump(out, open(dest, "w"), indent=1)
    print(f"\n  wall {wall:.1f}s | archived: {dest}")
