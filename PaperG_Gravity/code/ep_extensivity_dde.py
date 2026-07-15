"""
EP-EXTENSIVITY TEST (Horizon-2 action 1; o3 design consult 2026-07-04 — AMENDED per its rulings).
Machinery: the validated VdP-breather DDE with exact retarded monopole coupling (phase_lock_sign.py
conventions: w0=0.2, mu=0.02, g_ij = kappa*rho/(4 pi r_ij), common pump  -kappa*P0*cos(w0 t)).

o3 rulings implemented:
 (1) "N-scaling alone = coherence bookkeeping"  -> PART B is the real EP test: at FIXED N,
     REDISTRIBUTE energy between (a) stored oscillator energy (P0 scan), (b) binding (cluster
     radius scan), (c) an internal mode y_i (freq w_int, weakly bilinearly coupled, eps=0.02,
     monopole-DECOUPLED) — measure whether m_grav tracks E_total or only the monopole amplitude.
     The naive pump mechanism predicts m_grav follows ONLY the pump-locked monopole amplitude:
     this run MEASURES the channel's intrinsic EP-violation scale. Honest deliverable either way.
 (3) N pushed to 128 (O(N^2) buffers, still cheap); tolerance gates 1%, not 10%.
 (4) confound controls: every config re-run with MUTUAL COUPLING OFF (pump only) — the
     pump-correlation baseline is REPORTED and the mutual part isolated by subtraction;
     far-field separation kr_sep=4 (not ~1) for the mass-product test; no box/boundary (the DDE
     uses the exact continuum retarded kernel, so image/anisotropy confounds do not arise here —
     they are FDTD-side concerns, flagged for the anchor).
 (2) free-fall closure (a = F/m_inertial) needs positional dynamics = FDTD tier; here PART C does
     the far-field mass-product form F ~ N1*N2 with MEASURED phasors (not assumed coherence),
     full-vs-pump-only decomposition printed. The FDTD free-fall is queued separately.

RUN: python ep_extensivity_dde.py --part A|B|C|all   (Machine-A; ~10-20 min total)
"""
import numpy as np, json, argparse, time

RHO, C = 1.0, 1.0
W0     = 0.2
MU     = 0.02
DT     = 0.05                    # w0*DT = 0.01; symplectic-Euler stable, delay bins ~ r/C/DT
PERIOD = 2*np.pi/W0
KAPPA  = 0.01
R_REF  = 1.2*C/W0                # the kr=1.2 pair-study separation
P_MUT  = RHO*W0*W0*2.0/(4*np.pi*R_REF)
W_INT  = 0.53                    # internal-mode frequency (incommensurate with w0)

rng = np.random.RandomState(42)

def cluster_positions(N, r_c):
    """N points in a ball of radius r_c (deterministic seed); N=1 -> origin."""
    if N == 1:
        return np.zeros((1, 3))
    pts = []
    rs = np.random.RandomState(1000 + N)
    while len(pts) < N:
        p = rs.uniform(-r_c, r_c, 3)
        if np.linalg.norm(p) <= r_c:
            pts.append(p)
    return np.array(pts)

def run_cluster(pos, P0fac, nT=1500, mutual=True, eps=0.0, E_int0=0.0, samp_T=300):
    """Integrate one pump-driven cluster; return (phasor per osc, E_osc, E_int, amp).
       pos: (N,3) positions. Common pump P0 = P0fac * P_MUT. Internal mode y bilinearly
       coupled with strength eps (monopole-decoupled), loaded with E_int0 per oscillator."""
    N = len(pos)
    D = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    G = np.zeros((N, N))
    ND = np.zeros((N, N), np.int64)
    if N > 1:
        off = ~np.eye(N, dtype=bool)
        G[off] = (KAPPA*RHO/(4*np.pi*D[off])) if mutual else 0.0
        ND[off] = np.maximum(1, np.round(D[off]/C/DT).astype(np.int64))
    ndmax = int(ND.max()) + 1 if N > 1 else 1
    P0 = P0fac * P_MUT
    nst = int(nT*PERIOD/DT)
    V = 2.0*np.ones(N); W = np.zeros(N)
    y = np.sqrt(2.0*E_int0)/W_INT*np.ones(N); wy = np.zeros(N)
    accbuf = np.zeros((ndmax, N))
    J = np.broadcast_to(np.arange(N), (N, N))
    samp = max(1, int(PERIOD/DT/8)); nsamp_tail = samp_T*8
    ph_acc = np.zeros(N, np.complex128); nacc = 0
    Eo_acc = np.zeros(N); Ei_acc = np.zeros(N)
    t = 0.0
    for it in range(nst):
        t += DT
        if N > 1:
            acc_del = accbuf[(it - ND) % ndmax, J]     # (N,N): acc_j(t - tau_ij)
            mut = (G*acc_del).sum(axis=1)
        else:
            mut = 0.0
        acc = -W0*W0*V + MU*(1.0-V*V)*W - mut - KAPPA*P0*np.cos(W0*t) - eps*y
        accy = -W_INT*W_INT*y - eps*V
        accbuf[it % ndmax] = acc
        W += DT*acc; V += DT*W
        wy += DT*accy; y += DT*wy
        if it % samp == 0 and it >= nst - nsamp_tail*samp:
            ph_acc += (W0*V + 1j*W)*np.exp(1j*W0*t); nacc += 1
            Eo_acc += 0.5*(W*W + W0*W0*V*V)
            Ei_acc += 0.5*(wy*wy + W_INT*W_INT*y*y) + eps*V*y
    a = ph_acc/max(nacc, 1)                            # complex per-oscillator phasor
    return a, Eo_acc/max(nacc, 1), Ei_acc/max(nacc, 1), float(np.abs(a).mean())

def part_A():
    print("PART A — source extensivity Vdot_tot(N) ∝ N (gate ≤1%), N to 128, pump-only control")
    out = {}
    for mutual in (True, False):
        tag = "coupled" if mutual else "pump-only"
        rows = []
        for N in (1, 2, 4, 8, 16, 32, 64, 128):
            t0 = time.time()
            pos = cluster_positions(N, r_c=0.3*C/W0)   # kr_c = 0.3
            a, Eo, Ei, amp = run_cluster(pos, P0fac=8.0, mutual=mutual)
            vtot = float(np.abs(a.sum()))              # coherent monopole sum
            rows.append((N, vtot, float(Eo.sum())))
            print(f"  [{tag}] N={N:>3}: Vdot_tot={vtot:9.4f}  Vdot/N={vtot/N:7.4f}  "
                  f"E_osc={Eo.sum():8.3f}  ({time.time()-t0:,.0f}s)", flush=True)
        per = np.array([v/n for n, v, _ in rows])
        dev = float(np.abs(per/per[0] - 1).max())
        print(f"  [{tag}] extensivity: max |Vdot/N deviation| = {100*dev:.2f}%  -> "
              f"{'PASS (<=1%)' if dev <= 0.01 else 'FAIL/structure (report as measured)'}")
        out[tag] = {"rows": rows, "max_dev": dev}
    return out

def part_B():
    print("\nPART B — THE EP TEST (fixed N=16): does m_grav track E_total or only monopole amplitude?")
    N = 16
    base_rc = 0.2*C/W0
    configs = [
        ("P0=4x",  dict(P0fac=4.0,  rcfac=1.0, eps=0.0,  E_int0=0.0)),
        ("P0=8x",  dict(P0fac=8.0,  rcfac=1.0, eps=0.0,  E_int0=0.0)),
        ("P0=16x", dict(P0fac=16.0, rcfac=1.0, eps=0.0,  E_int0=0.0)),
        ("rc=0.5x", dict(P0fac=8.0, rcfac=0.5, eps=0.0,  E_int0=0.0)),
        ("rc=1.5x", dict(P0fac=8.0, rcfac=1.5, eps=0.0,  E_int0=0.0)),
        ("Eint=0.5", dict(P0fac=8.0, rcfac=1.0, eps=0.02, E_int0=0.5)),
        ("Eint=1.0", dict(P0fac=8.0, rcfac=1.0, eps=0.02, E_int0=1.0)),
        ("Eint=2.0", dict(P0fac=8.0, rcfac=1.0, eps=0.02, E_int0=2.0)),
    ]
    rows = {}
    for name, cfg in configs:
        pos = cluster_positions(N, r_c=cfg["rcfac"]*base_rc)
        a, Eo, Ei, amp = run_cluster(pos, P0fac=cfg["P0fac"], eps=cfg["eps"], E_int0=cfg["E_int0"])
        m_grav = float(np.abs(a.sum()))
        E_osc, E_int = float(Eo.sum()), float(Ei.sum())
        E_tot = E_osc + E_int
        rows[name] = dict(m_grav=m_grav, E_osc=E_osc, E_int=E_int, E_tot=E_tot,
                          ratio=m_grav/E_tot)
        print(f"  {name:>8}: m_grav={m_grav:8.4f}  E_osc={E_osc:8.3f}  E_int={E_int:7.3f}  "
              f"m/E_tot={m_grav/E_tot:7.4f}", flush=True)
    # channel-wise d ln m / d ln E
    def slope(n1, n2):
        r1, r2 = rows[n1], rows[n2]
        dE = np.log(r2["E_tot"]/r1["E_tot"]); dm = np.log(r2["m_grav"]/r1["m_grav"])
        return dm/dE if abs(dE) > 1e-9 else float("nan")
    s_P0   = slope("P0=4x", "P0=16x")
    s_bind = slope("rc=0.5x", "rc=1.5x")
    s_int  = slope("Eint=0.5", "Eint=2.0")
    print(f"  d ln m_grav / d ln E_tot:  stored-energy channel = {s_P0:+.3f}   "
          f"binding channel = {s_bind:+.3f}   internal-mode channel = {s_int:+.3f}")
    print("  EP holds iff all three = +1.000. Departures = the channel's MEASURED EP-violation structure.")
    return dict(rows=rows, slopes=dict(stored=s_P0, binding=s_bind, internal=s_int))

def pair_force(a1, pos1, a2, pos2):
    """far-field time-averaged force magnitude between clusters from MEASURED phasors:
       F ∝ | sum_{i,j} Re[ a_i conj(a_j) e^{i k r_ij} ] / r_ij^2 |  (k=W0/C; Newton-window form)."""
    k = W0/C
    F = 0.0
    for i in range(len(pos1)):
        d = np.linalg.norm(pos2 - pos1[i], axis=1)
        F += (np.real(a1[i]*np.conj(a2)*np.exp(1j*k*d))/d**2).sum()
    return float(F)

def part_C():
    print("\nPART C — far-field mass-product form (kr_sep=4, measured phasors, full vs pump-only)")
    r_sep = 4.0*C/W0
    combos = [(1, 4), (2, 8), (4, 16)]
    out = {}
    for mutual in (True, False):
        tag = "coupled" if mutual else "pump-only"
        vals = []
        for N1, N2 in combos:
            p1 = cluster_positions(N1, 0.2*C/W0)
            p2 = cluster_positions(N2, 0.2*C/W0) + np.array([r_sep, 0, 0])
            pos = np.vstack([p1, p2])
            a, _, _, _ = run_cluster(pos, P0fac=8.0, mutual=mutual)
            F = pair_force(a[:N1], pos[:N1], a[N1:], pos[N1:])
            vals.append((N1, N2, F, F/(N1*N2)))
            print(f"  [{tag}] N1xN2={N1:>2}x{N2:>2}: F={F:+.5e}   F/(N1N2)={F/(N1*N2):+.5e}", flush=True)
        norm = [v[3] for v in vals]
        dev = float(np.abs(np.array(norm)/norm[-1] - 1).max())
        print(f"  [{tag}] mass-product form: max deviation of F/(N1N2) = {100*dev:.2f}%")
        out[tag] = {"combos": vals, "max_dev": dev}
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["A", "B", "C", "all"], default="all")
    args = ap.parse_args()
    res = {}
    t0 = time.time()
    if args.part in ("A", "all"): res["A"] = part_A()
    if args.part in ("B", "all"): res["B"] = part_B()
    if args.part in ("C", "all"): res["C"] = part_C()
    json.dump(res, open("ep_extensivity_results.json", "w"), indent=1, default=float)
    print(f"\nDONE ({time.time()-t0:,.0f}s) -> ep_extensivity_results.json")
