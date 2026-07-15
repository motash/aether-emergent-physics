"""Paper C -- 3-D GATE (small true-3D cluster; replaces the 1-D shell gate whose failures were
coordinate artifacts (origin sign, rank churn) absent in 3-D. Same physics/code path as the
decisive N=3-5e4 run, at N~430 direct-sum scale. o3 guards: softening eps=0.2*l0; dt=0.05*sqrt(m/kcore);
symplectic leapfrog; energy books incl. logged snap losses (target dE/E<1e-2 at gate scale).

MEDIUM MECHANICS (honest balls+strings):
 - strings = material bonds (nearest-neighbor pairs of the initial lattice): PULL only,
   F = kappa*(d-l_rest) for d>l_rest; SNAP permanently if F > sigma_c (defect creation, logged).
 - balls = hard cores: ANY pair with d<l0 repels, F = kcore*(l0-d). Never snaps (lattice floor).
 - gravity: all-pairs -G m^2 (ri-rj)/(d^2+eps^2)^{3/2} (effective Newtonian kernel per Paper G).
CYCLE TEST: sub-escape Hubble outflow -> turnaround -> collapse -> contact-pressure bounce ->
rebound (string snap burst = matter regeneration at the bang) -> next cycle.
Data written NEXT TO THIS FILE."""
import numpy as np, json, time, os

L_REST = 1.0
L0     = 0.5
KAPPA  = 2.0
KCORE  = 100.0
EPS    = 0.2*L0
m      = 1.0
G      = 0.02
KE_FRAC= 0.4
R0_LAT = 3.8                       # lattice sphere radius (units of l_rest) -> N ~ 430
DT     = 0.05*np.sqrt(m/KCORE)
TMAX   = 60.0

# --- build cluster: cubic lattice inside sphere ---
g = np.arange(-6, 7)
XX, YY, ZZ = np.meshgrid(g, g, g, indexing="ij")
P = np.stack([XX, YY, ZZ], -1).reshape(-1, 3).astype(float)*L_REST
P = P[np.linalg.norm(P, axis=1) <= R0_LAT]
N = len(P)
# material bonds = nearest neighbors of the initial lattice
D0 = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=-1)
bi, bj = np.where((D0 > 0.1) & (D0 < 1.01*L_REST))
keep = bi < bj
bi, bj = bi[keep], bj[keep]
NB = len(bi)

def pair_dist(r):
    dr = r[:, None, :] - r[None, :, :]
    d = np.sqrt((dr*dr).sum(-1) + 1e-12)
    return dr, d

def energy(r, v, alive, iu):
    dr, d = pair_dist(r)
    pe_g = -G*m*m*np.sum(1.0/np.sqrt(d[iu]**2 + EPS*EPS))
    db = np.linalg.norm(r[bi]-r[bj], axis=1)
    st = np.where((db > L_REST) & alive, 0.5*KAPPA*(db-L_REST)**2, 0.0).sum()
    dc = d[iu]
    co = np.where(dc < L0, 0.5*KCORE*(L0-dc)**2, 0.0).sum()
    return 0.5*m*np.sum(v*v) + pe_g + st + co

def run(sigma_c, tag):
    r = P.copy()
    iu = np.triu_indices(N, 1)
    # sub-escape Hubble flow
    _, d = pair_dist(r)
    pe0 = -G*m*m*np.sum(1.0/np.sqrt(d[iu]**2 + EPS*EPS))
    H0 = np.sqrt(2*KE_FRAC*abs(pe0)/(m*np.sum(r*r)))
    v = H0*r
    alive = np.ones(NB, bool)
    E0 = energy(r, v, alive, iu); Esnap = 0.0
    a0 = np.sqrt(np.mean(np.sum(r*r, -1)))
    nst = int(TMAX/DT)
    rec_t=[]; rec_a=[]; rec_p=[]; snaps=[]; bounces=[]; prev_da=1.0
    for it in range(nst):
        dr, d = pair_dist(r)
        # gravity (all pairs, softened)
        w = -G*m*m/np.power(d*d + EPS*EPS, 1.5)
        np.fill_diagonal(w, 0.0)
        f = (w[:, :, None]*dr).sum(1)
        # ball cores (any close pair)
        cw = np.where(d < L0, KCORE*(L0-d)/d, 0.0)
        np.fill_diagonal(cw, 0.0)
        f += (cw[:, :, None]*dr).sum(1)
        # strings (material bonds, pull only, snap)
        db_vec = r[bi]-r[bj]
        db = np.linalg.norm(db_vec, axis=1)
        T = np.where((db > L_REST) & alive, KAPPA*(db-L_REST), 0.0)
        sn = (T > sigma_c) & alive
        if sn.any():
            Esnap += np.sum(0.5*KAPPA*(db[sn]-L_REST)**2)
            alive[sn] = False; T[sn] = 0.0
            snaps.append((round(it*DT,1), int(sn.sum())))
        Fb = (T/np.maximum(db,1e-9))[:, None]*db_vec
        np.add.at(f, bi, -Fb); np.add.at(f, bj, Fb)
        v += DT*f/m
        r += DT*v
        if it % 2000 == 0: print(f'  .. t={it*DT:.1f}', flush=True)
        if it % 100 == 0:
            a = np.sqrt(np.mean(np.sum(r*r, -1)))/a0
            rec_t.append(round(it*DT,1)); rec_a.append(a)
            rec_p.append(float(np.sum(np.where(d[iu]<L0, KCORE*(L0-d[iu]), 0.0)) - T.sum()))
            da = a - (rec_a[-2] if len(rec_a)>1 else 1.0)
            if prev_da < 0 <= da and a < 0.9:
                bounces.append((float(round(it*DT,1)), float(round(a,3))))
            prev_da = da
    E1 = energy(r, v, alive, iu)
    dE = abs(E1 + Esnap - E0)/abs(E0)
    return dict(tag=tag, sigma_c=(None if sigma_c==np.inf else sigma_c), N=N, n_bonds=NB, H0=round(H0,4),
                n_bounces=len(bounces), bounces=bounces, a_min=round(float(np.min(rec_a)),3),
                snapped=int((~alive).sum()), snap_events=snaps[:15],
                dE_over_E_books=float(f"{dE:.3e}"), t=rec_t[::4], a=[round(x,3) for x in rec_a[::4]])

t0=time.time()
out={"design":"3-D gate (o3 guards); replaces 1-D shell gate (coordinate artifacts)",
     "params":dict(N=N,NB=NB,G=G,l_rest=L_REST,l0=L0,kappa=KAPPA,kcore=KCORE,eps=EPS,dt=DT,KE_frac=KE_FRAC,TMAX=TMAX),
     "runs":[]}
print(f"cluster N={N} bonds={NB} dt={DT:.4f}", flush=True)
for sc, tag in [(np.inf,"no-snap"), (2.0,"sigma_c=2"), (0.7,"sigma_c=0.7")]:
    res = run(sc, tag)
    out["runs"].append(res)
    out["wall_s"]=round(time.time()-t0,1)
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bounce3d_gate_2026-07-08.json"),"w"), indent=1)
    print(f"[{tag:11}] bounces={res['n_bounces']} at {res['bounces'][:4]} a_min={res['a_min']} "
          f"snapped={res['snapped']}/{NB} dE/E={res['dE_over_E_books']}", flush=True)
out["wall_s"]=round(time.time()-t0,1)
dest=os.path.join(os.path.dirname(os.path.abspath(__file__)), "bounce3d_gate_2026-07-08.json")
json.dump(out, open(dest,"w"), indent=1)
print(f"WALL {out['wall_s']}s -> {dest}", flush=True)
