"""Paper C -- EoS crush probe -- eos_crush.py (created 2026-07-10)

PURPOSE (desk-probe, o3 sim-protocol lane Machine A): measure the medium's equation of
state p(rho) through the string-tension branch down to the hard-core compaction floor,
to (i) fit the Chaplygin-form  p = -A/rho  on the tension branch and (ii) test the
candidate identification  A = kappa*l0^2  (both kappa*L0^2 = 0.5 and kappa*L_REST^2 = 2.0
are recorded; the data decides).

PHYSICS = bounce_3d_v2.py verbatim (unbreakable pull-only strings kappa, hard cores
kcore for d < l0, all-pairs softened gravity, same constants).  bounce_3d_v2.py is NOT
modified or imported (its argparse would fire on import); the pair kernel is COPIED with
virial accumulators added:
    W_grav    = sum_pairs F_ij . r_ij  (attractive, negative)   [recorded, NOT in p]
    W_contact = sum_pairs kcore*(l0-d)*d  for d<l0  (repulsive, positive)
    W_bond    = -sum_bonds T*d            (tension, negative)
    p         = (W_contact + W_bond) / (3V)      <- per task spec "p = contact + bond virial"
rho = N / V with V = (4/3)*pi*R_edge^3, R_edge = sqrt(5/3)*R_rms (uniform-sphere estimate
from the RMS radius about the COM).  rho_raw fields carry R_rms so any convention can be
re-derived in analysis.

TWO MEASUREMENTS in one run (both in the JSON):
  1. STATIC AFFINE SWEEP (exact reference): r = s*r0 over s in geomspace(1.5 -> 0.42),
     one force/virial evaluation per point, no dynamics.  The homogeneously strained
     lattice is a symmetric equilibrium at every s, so this IS the quasi-static curve
     up to surface effects.
  2. DYNAMIC QUASI-STATIC CRUSH (proving sim): start at s=1.4 (strings taut), kick-drift
     dynamics with velocity damping gamma plus a slow monotonic affine compression drive
     r *= (1 - Hc*dt) each step; two regimes (tension: dt=0.02, gamma=3, Hc=0.025;
     floor: dt=0.001=engine core dt, gamma=20, Hc=0.10 once rmin<0.60); stops at
     rmin < 0.44 (deep floor) or scale < 0.45.  KE is recorded to verify quasi-staticity.
     Books are NOT conserved here by construction (driven + damped) -- this is an EoS
     probe, not a conservation run.

OUTPUT (write-once, dated, next to this file): <tag>_result.json + stdout log (tee'd by
the launcher).  Refuses to overwrite an existing result file.

Usage:  python eos_crush.py [--n 2000] [--tag eos_crush_2026-07-10] [--selftest]
"""
import torch, numpy as np, json, time, os, argparse, math, sys

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=2000)
ap.add_argument("--tag", default="eos_crush_2026-07-10")
ap.add_argument("--outdir", default=os.path.dirname(os.path.abspath(__file__)))
ap.add_argument("--selftest", action="store_true", help="N=200 mini-run, prints only, writes nothing")
A = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_default_dtype(torch.float64)
torch.set_num_threads(os.cpu_count() or 4)
CDM = "donot_use_mm_for_euclid_dist"

# ---- constants COPIED from bounce_3d_v2.py (engine parity; do not change) ----
L_REST = 1.0; L0 = 0.5; KAPPA = 2.0; EPS = 0.2*L0; M = 1.0; G = 0.02
KCORE = 2500.0
CHUNK = 2048

def build(Ntarget):
    """COPIED from bounce_3d_v2.build (J axis table dropped; not needed here)."""
    R = (3*Ntarget/(4*math.pi))**(1/3)*L_REST
    g = np.arange(-int(R)-1, int(R)+2)
    P = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3).astype(float)
    P = P[np.linalg.norm(P, axis=1) <= R]
    r = torch.tensor(P, device=dev)
    bi = []; bj = []
    for i0 in range(0, len(P), CHUNK):
        d = torch.cdist(r[i0:i0+CHUNK], r)
        ii, jj = torch.where((d > 0.1) & (d < 1.01*L_REST))
        bi.append(ii+i0); bj.append(jj)
    bi = torch.cat(bi); bj = torch.cat(bj)
    k = bi < bj
    return r, bi[k], bj[k]

def forces_virial(r, bi, bj):
    """bounce_3d_v2.forces_energy pair kernel (same math, chunked fp32 pairs / fp64
    accumulation, exact cdist) + virial accumulators.  Signs: repulsive positive."""
    N = len(r); f = torch.zeros_like(r)
    Wg = torch.zeros((), device=dev); Wc = torch.zeros((), device=dev)
    ncon = torch.zeros((), device=dev)
    rmin = torch.tensor(9e9, device=dev)
    r32 = r.float()
    for i0 in range(0, N, CHUNK):
        d = torch.cdist(r32[i0:i0+CHUNK], r32, compute_mode=CDM)
        d2 = d*d
        w = -G*M*M/torch.pow(d2 + EPS*EPS, 1.5)
        idx = torch.arange(i0, min(i0+CHUNK, N), device=dev) - i0
        w[idx, idx+i0] = 0.0
        cm = (d < L0)
        cw = torch.where(cm, KCORE*(L0-d)/d.clamp_min(1e-9), torch.zeros_like(d))
        cw[idx, idx+i0] = 0.0
        S = w + cw
        f[i0:i0+CHUNK] += (S.sum(1, keepdim=True)*r32[i0:i0+CHUNK] - S@r32).double()
        Wg += (w*d2).sum().double()/2                 # F.r for gravity pairs (negative)
        Wc += (cw*d2).sum().double()/2                # F.r for contact pairs (positive)
        cmz = cm.clone(); cmz[idx, idx+i0] = False
        ncon += cmz.double().sum()/2
        dd = d.clone(); dd[idx, idx+i0] = 9e9
        rmin = torch.minimum(rmin, dd.min().double())
    db_vec = r[bi] - r[bj]; db = db_vec.norm(dim=1)
    T = torch.where(db > L_REST, KAPPA*(db-L_REST), torch.zeros_like(db))
    Fb = (T/db.clamp_min(1e-9))[:, None]*db_vec
    f.index_add_(0, bi, -Fb); f.index_add_(0, bj, Fb)
    Wb = -(T*db).sum()                                # tension virial (negative)
    dl_max = (db-L_REST).abs().max()
    return f, Wg, Wc, Wb, rmin, dl_max, ncon

def measure(r, Wg, Wc, Wb, N):
    rc = r - r.mean(0)
    R_rms = math.sqrt((rc*rc).sum(1).mean().item())
    R_edge = math.sqrt(5.0/3.0)*R_rms
    V = 4.0/3.0*math.pi*R_edge**3
    rho = N/V
    return dict(rho=rho, R_rms=R_rms, V=V,
                p_contact=Wc.item()/(3*V), p_bond=Wb.item()/(3*V),
                p_grav=Wg.item()/(3*V),
                p_total=(Wc.item()+Wb.item())/(3*V))

def fit_chaplygin(rhos, ps):
    """Least-squares A for p = -A/rho; returns (A, R2, n_pts)."""
    x = np.array([1.0/r for r in rhos]); y = np.array(ps)
    if len(x) < 3: return None, None, len(x)
    Afit = -float((y*x).sum()/(x*x).sum())
    resid = y + Afit*x
    ss_tot = float(((y-y.mean())**2).sum())
    R2 = 1.0 - float((resid**2).sum())/max(ss_tot, 1e-300)
    return Afit, R2, len(x)

def fit_powerlaw(rhos, ps):
    """log|p| = n*log(rho) + log(B) on the tension branch (p<0); returns (B, n, n_pts)."""
    m = [(r, -p) for r, p in zip(rhos, ps) if p < -1e-9 and r > 0]
    if len(m) < 3: return None, None, len(m)
    lx = np.log([r for r, _ in m]); ly = np.log([q for _, q in m])
    n, lb = np.polyfit(lx, ly, 1)
    return float(math.exp(lb)), float(n), len(m)

def main():
    Ntarget = 200 if A.selftest else A.n
    out_json = os.path.join(A.outdir, f"{A.tag}_result.json")
    if not A.selftest and os.path.exists(out_json):
        sys.exit(f"[eos] REFUSING to overwrite existing {out_json} (write-once; pick a new --tag)")
    t0 = time.time()
    r0, bi, bj = build(Ntarget); N = len(r0); NB = len(bi)
    print(f"[eos] N={N} NB={NB} kcore={KCORE} kappa={KAPPA} l_rest={L_REST} l0={L0} dev={dev}", flush=True)

    # ---------- 1. static affine sweep ----------
    n_pts = 24 if A.selftest else 160
    svals = np.geomspace(1.5, 0.42, n_pts)
    static = []
    for k, s in enumerate(svals):
        r = float(s)*r0
        _, Wg, Wc, Wb, rmin, dl_max, ncon = forces_virial(r, bi, bj)
        m = measure(r, Wg, Wc, Wb, N)
        m.update(s=float(s), rmin=rmin.item(), dl_max=dl_max.item(), n_contact=int(ncon.item()))
        static.append(m)
        if k % 20 == 0:
            print(f"[eos-static] s={s:.3f} rho={m['rho']:.4f} p_tot={m['p_total']:.5f} "
                  f"(pc={m['p_contact']:.5f} pb={m['p_bond']:.5f}) wall={time.time()-t0:.0f}s", flush=True)
    print(f"[eos-static] done {n_pts} pts wall={time.time()-t0:.0f}s", flush=True)

    # ---------- 2. dynamic quasi-static crush ----------
    S_START = 1.4
    r = S_START*r0.clone(); v = torch.zeros_like(r)
    scale = S_START; tsim = 0.0; it = 0
    DT_FAST, GAM_FAST, HC_FAST = 0.02, 3.0, 0.025
    DT_SLOW, GAM_SLOW, HC_SLOW = 0.001, 20.0, 0.15   # DT_SLOW = engine 0.05*sqrt(M/kcore)
    # HC_SLOW=0.15/t.u. stays quasi-static at the floor (core omega=50, gamma=20 ->
    # ~0.75% strain per relaxation time); WALL_CAP sized to the 10-min foreground runner
    # window -- on cap the loop exits gracefully and the JSON (with the static sweep,
    # which covers the floor exactly) is still written.
    WALL_CAP = 120 if A.selftest else 8*60
    STEP_CAP = 60 if A.selftest else 10**9
    dyn = []
    rmin_last = 9e9
    while it < STEP_CAP:
        f, Wg, Wc, Wb, rmin, dl_max, ncon = forces_virial(r, bi, bj)
        rmin_last = rmin.item()
        slow = rmin_last < 0.60
        dt, gam, Hc = (DT_SLOW, GAM_SLOW, HC_SLOW) if slow else (DT_FAST, GAM_FAST, HC_FAST)
        v = (v + dt*f/M)*max(1.0 - gam*dt, 0.0)      # kick + damping (quasi-static)
        r = r + dt*v
        r = r*(1.0 - Hc*dt)                          # monotonic affine compression drive
        scale *= (1.0 - Hc*dt); tsim += dt; it += 1
        every = 25 if slow else 10
        if it % every == 0 or it == 1:
            m = measure(r, Wg, Wc, Wb, N)
            m.update(it=it, t=round(tsim, 4), scale=round(scale, 5), regime="floor" if slow else "tension",
                     KE=round((0.5*M*(v*v).sum()).item(), 5),
                     rmin=round(rmin_last, 4), dl_max=round(dl_max.item(), 4),
                     n_contact=int(ncon.item()))
            for kk in ("rho", "R_rms", "V", "p_contact", "p_bond", "p_grav", "p_total"):
                m[kk] = float(f"{m[kk]:.6g}")
            dyn.append(m)
        if it % 500 == 0:
            print(f"[eos-dyn] it={it} t={tsim:.2f} scale={scale:.3f} rmin={rmin_last:.3f} "
                  f"regime={'floor' if slow else 'tension'} wall={time.time()-t0:.0f}s", flush=True)
        if rmin_last < 0.44 or scale < 0.45:
            print(f"[eos-dyn] STOP floor reached: rmin={rmin_last:.3f} scale={scale:.3f}", flush=True)
            break
        if time.time()-t0 > WALL_CAP:
            print(f"[eos-dyn] STOP wall cap {WALL_CAP}s (partial curve kept)", flush=True)
            break

    # ---------- 3. fits ----------
    # tension branch: no contacts, strings taut, p_total < 0
    st_t = [m for m in static if m["n_contact"] == 0 and m["p_total"] < -1e-9 and m["s"] > 1.0]
    dy_t = [m for m in dyn if m["n_contact"] == 0 and m["p_total"] < -1e-9 and m["scale"] > 1.0]
    A_st, R2_st, npt_st = fit_chaplygin([m["rho"] for m in st_t], [m["p_total"] for m in st_t])
    A_dy, R2_dy, npt_dy = fit_chaplygin([m["rho"] for m in dy_t], [m["p_total"] for m in dy_t])
    B_st, n_st, _ = fit_powerlaw([m["rho"] for m in st_t], [m["p_total"] for m in st_t])
    B_dy, n_dy, _ = fit_powerlaw([m["rho"] for m in dy_t], [m["p_total"] for m in dy_t])
    # compaction floor: onset = first static s (descending) with p_total > 0 in contact
    floor_pts = [m for m in static if m["n_contact"] > 0 and m["p_total"] > 0]
    rho_floor_onset = min([m["rho"] for m in floor_pts]) if floor_pts else None
    # floor stiffness: dp/drho linear fit over contact branch
    if len(floor_pts) >= 3:
        fx = np.array([m["rho"] for m in floor_pts]); fy = np.array([m["p_total"] for m in floor_pts])
        stiff, icpt = np.polyfit(fx, fy, 1)
    else:
        stiff, icpt = None, None
    theory = dict(kappa_L0sq=KAPPA*L0**2, kappa_Lrestsq=KAPPA*L_REST**2)
    res = dict(tag=A.tag, created=time.strftime("%Y-%m-%d %H:%M:%S"),
               engine="bounce_3d_v2.py physics (copied kernel; engine file untouched)",
               constants=dict(L_REST=L_REST, L0=L0, KAPPA=KAPPA, EPS=EPS, M=M, G=G, KCORE=KCORE),
               N=N, NB=NB,
               protocol=dict(static_s=[1.5, 0.42, n_pts], dyn_s_start=S_START,
                             DT_FAST=DT_FAST, GAM_FAST=GAM_FAST, HC_FAST=HC_FAST,
                             DT_SLOW=DT_SLOW, GAM_SLOW=GAM_SLOW, HC_SLOW=HC_SLOW,
                             stop="rmin<0.44 or scale<0.45",
                             pressure_def="p_total=(W_contact+W_bond)/(3V); W_grav recorded separately",
                             rho_def="N/V, V=(4/3)pi(sqrt(5/3)R_rms)^3"),
               fits=dict(
                   chaplygin_static=dict(A=A_st, R2=R2_st, n_pts=npt_st),
                   chaplygin_dynamic=dict(A=A_dy, R2=R2_dy, n_pts=npt_dy),
                   powerlaw_static=dict(B=B_st, n=n_st),
                   powerlaw_dynamic=dict(B=B_dy, n=n_dy),
                   floor=dict(rho_floor_onset=rho_floor_onset,
                              dp_drho=None if stiff is None else float(stiff),
                              intercept=None if icpt is None else float(icpt)),
                   theory_A=theory),
               static=static, dynamic=dyn,
               wall_s=round(time.time()-t0, 1))
    print(f"[eos] FIT chaplygin: A_static={A_st} (R2={R2_st}, n={npt_st})  "
          f"A_dynamic={A_dy} (R2={R2_dy}, n={npt_dy})", flush=True)
    print(f"[eos] FIT powerlaw |p|=B*rho^n: static B={B_st} n={n_st}  dynamic B={B_dy} n={n_dy}", flush=True)
    print(f"[eos] theory A candidates: kappa*L0^2={theory['kappa_L0sq']} "
          f"kappa*L_REST^2={theory['kappa_Lrestsq']}", flush=True)
    print(f"[eos] floor: rho_onset={rho_floor_onset} dp/drho={stiff}", flush=True)
    if A.selftest:
        print("[eos] SELFTEST OK (nothing written)", flush=True)
        return
    with open(out_json, "w") as g:
        json.dump(res, g, indent=1)
    print(f"[eos] DONE wrote {out_json} wall={res['wall_s']}s", flush=True)

main()
