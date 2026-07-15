"""S3 re-run (Paper D make-or-break): OUR 1D staggered-Yee FDTD (the wave_tunneling.py / Fizeau
instrument scheme) on the IDENTICAL shared Meep problem, vs the same exact transfer-matrix reference.
Purpose: produce the real, archived accuracy datum for "our solver" on the shared problem — the
number that was previously only a ledger string (0.2-0.6%). Local CPU, fp64.

Shared problem (from s3_meep_benchmark.py): source freq W=0.15, plasma freq WP=0.30 (c=1 units),
Drude/plasma barrier eps(w)=1-wp^2/w^2, widths d in {2,4,6,8,10}, exact_T = evanescent transmission.
"""
import numpy as np, json, time, hashlib, os

Wf, WPf = 0.15, 0.30            # FREQUENCIES (Meep convention, c=1); angular = 2*pi*f
w  = 2*np.pi*Wf
wp = 2*np.pi*WPf
WIDTHS = [2.0, 4.0, 6.0, 8.0, 10.0]
C  = 1.0
RESOL = 32                      # match Meep pixels/unit
DX = 1.0/RESOL
DT = 0.5*DX                     # CFL (our scheme: DT=0.5*DX)
PAD, SPL = 8.0, 8.0             # pad + sponge length (units); sponge lengthened vs Meep DPML=4
N_SETTLE_PER = 160              # periods to steady state
N_MEAS_PER   = 40               # quadrature window (periods)

def exact_T(wf, wpf, d):        # IDENTICAL to s3_meep_benchmark.exact_T
    k = 2*np.pi*wf
    kappa = 2*np.pi*np.sqrt(wpf**2 - wf**2)
    num = (k**2 + kappa**2)/(2*k*kappa)
    return 1.0/(1.0 + (num*np.sinh(kappa*d))**2)

def run(d):
    sx = 2*(PAD + SPL) + d
    NX = int(round(sx/DX))
    dc = int(round(d/DX))
    c_mid = NX//2
    x0 = c_mid - dc//2                       # barrier centered
    src_i = int(round((SPL + 1.0)/DX))       # source ~1 unit inside the left sponge
    prb_i = NX - src_i                       # symmetric probe on the far side
    E = np.zeros(NX); B = np.zeros(NX); J = np.zeros(NX)
    bar = np.zeros(NX, bool)
    if dc: bar[x0:x0+dc] = True
    spn = int(round(SPL/DX))
    sp = np.ones(NX); r = np.arange(spn)/spn
    sp[:spn]  = 1 - 0.08*(1-r)**2            # graded absorber (both ends)
    sp[-spn:] = 1 - 0.08*r**2
    per = 2*np.pi/w
    NST = int(round(N_SETTLE_PER*per/DT))
    nmeas = int(round(N_MEAS_PER*per/DT))
    cs = sn = 0.0; nsamp = 0; t = 0.0
    for it in range(NST):
        t += DT
        B[:-1] += DT*(E[1:]-E[:-1])/DX; B[-1] += DT*(E[0]-E[-1])/DX
        J[bar] += DT*(wp*wp)*E[bar]
        E[1:] += DT*((B[1:]-B[:-1])/DX - J[1:]); E[0] += DT*((B[0]-B[-1])/DX - J[0])
        ramp = min(t/(6*per), 1.0)
        E[src_i] += DT*np.sin(w*t)*ramp
        E *= sp; B *= sp
        if it >= NST - nmeas:
            cs += E[prb_i]*np.cos(w*t); sn += E[prb_i]*np.sin(w*t); nsamp += 1
    return 2.0*np.hypot(cs, sn)/nsamp

t0 = time.time()
A0 = run(0.0)
print(f"baseline (no barrier) probe amp = {A0:.6e}", flush=True)
rows = []
for d in WIDTHS:
    A = run(d); T = (A/A0)**2; Te = exact_T(Wf, WPf, d)
    dev = 100*abs(T-Te)/Te
    rows.append({"d": d, "T_ours": T, "T_exact": Te, "rel_dev_pct": dev, "amp_ratio": A/A0})
    print(f"d={d:5.1f}  T_ours={T:.4e}  T_exact={Te:.4e}  dev={dev:.2f}%", flush=True)
wall = time.time()-t0

# accuracy over the range where T is above the numerical floor (report which widths are clean)
clean = [r for r in rows if r["d"] <= 8.0]
devs = [r["rel_dev_pct"] for r in clean]
out = {
    "problem": "shared Meep evanescent-barrier (W=0.15, WP=0.30, c=1)",
    "solver": "our 1D staggered-Yee FDTD (wave_tunneling scheme) + steady-state quadrature + ref subtraction",
    "resolution": RESOL, "DX": DX, "DT": DT, "settle_periods": N_SETTLE_PER,
    "rows": rows, "wall_s": wall,
    "accuracy_d2to8_pct_min": min(devs), "accuracy_d2to8_pct_max": max(devs),
    "note": "d=10 (T~2e-14) is at/below the FDTD noise floor; report d<=8. Compare to Meep res32 6.6-9.6%, res64 4.5-9.3%.",
    "provenance": "s3_ours_meep_problem.py, local CPU fp64, 2026-07-07",
}
dest = r"F:\AetherResearch\Papers\PaperD_EMTestbench\data\s3_ours_meep_problem_2026-07-07.json"
os.makedirs(os.path.dirname(dest), exist_ok=True)
json.dump(out, open(dest, "w"), indent=1)
h = hashlib.sha256(open(dest, "rb").read()).hexdigest()
print(f"\nWALL {wall:.1f}s | our-solver accuracy d=2..8: {min(devs):.2f}-{max(devs):.2f}%", flush=True)
print(f"archived: {dest}\nsha256: {h}", flush=True)
