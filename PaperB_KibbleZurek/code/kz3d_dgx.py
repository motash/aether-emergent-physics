"""
QUEUED LONG RUN -- 3D KIBBLE-ZUREK DEFECT PRODUCTION (o3 FINAL design 2026-07-02: single decisive run).
The 3D version of the KZ result: quench the medium's O(3) sector through its ordering transition and
measure the MONOPOLE-DEFECT density vs quench rate:  n ~ xi_f^-3 ~ tau_Q^(-3 nu/(1+nu z)).  This DERIVES
the medium's relic-defect production in genuine 3D = the initial condition of the dark-sector abundance
story (KZ production -> annihilation/freeze-out -> relics).

COUNTING-TIME PROTOCOL (o3 FINAL, after TWO biased fixed-time protocols were caught in pre-flight):
  AMPLITUDE-MATCHED counting -- per quench, count at the first t* where <|phi|^2>(t*) = 0.5*|eps(t*)|
  (half the instantaneous equilibrium value = the same development stage for every tau_Q by
  construction), guarded by t* >= t_hat = tau_Q^(7/12).  History: t_hat=5*sqrt(tau) counted the
  ANNIHILATION TAIL (counts 28/13/18); t_count=2*tau^(7/12) straddled the SATURATION crossover
  (fixed phi0/eta break self-similarity; counts 1694/973/42, pairwise slopes -0.80 then -4.5).
  Slope predictions: -0.75 (mean-field nu=1/2) / -0.875 (3D O(3) critical nu=0.70);
  o3-confirmed pass band |slope+0.75|<0.15 covers both.
DEFECT COUNT: lattice Gauss map -- degree of n=phi/|phi| summed over each cube's 12 surface triangles
(Oosterom-Strackee solid angles).  Integer per defect, no core-volume confounding.

BACKEND: cupy (DGX) or numpy (smoke).  MODES:
  --mode smoke    (64^3, CPU, ~10 min -- MACHINERY CHECK ONLY, counts too small for a slope)
  --mode pilot    (128^3 GPU, ~20 min -- optional shakeout)
  --mode decisive (256^3, tau_Q={25..800}, 8 seeds, >=2e3 counts/bin -- THE run, replaces pilot+full; ~4-8h GPU)
RUN:  ~/tracedyn/venv/bin/python -u kz3d_dgx.py --mode decisive     [DGX now free]
Output: kz3d_out/results_<mode>.json + .done marker.
"""
import numpy as np, json, os, time, argparse

def get_xp(force_numpy=False):
    if not force_numpy:
        try:
            import cupy as cp; cp.zeros(1).sum(); return cp, True
        except Exception: pass
    return np, False

def gauss_map_count(xp, phi):
    """Monopole count via the lattice Gauss map: degree of n=phi/|phi| summed over each cube's
       12 surface triangles (Oosterom-Strackee solid angles).  Integer per defect -- no core-volume
       confounding (core-cell counting at scaled time cancels the KZ exponent exactly)."""
    mod=xp.sqrt(xp.sum(phi*phi,0))+1e-12
    n=phi/mod                                          # (3,N,N,N)
    c=lambda dx,dy,dz: n[:, dx:dx-1 or None, dy:dy-1 or None, dz:dz-1 or None]
    v={ (a,b,cc): c(a,b,cc) for a in (0,1) for b in (0,1) for cc in (0,1) }
    def tri(p,q,r):
        a,b,cc=v[p],v[q],v[r]
        num=(a[0]*(b[1]*cc[2]-b[2]*cc[1])+a[1]*(b[2]*cc[0]-b[0]*cc[2])+a[2]*(b[0]*cc[1]-b[1]*cc[0]))
        den=1+xp.sum(a*b,0)+xp.sum(b*cc,0)+xp.sum(a*cc,0)
        return 2*xp.arctan2(num,den)                   # Oosterom-Strackee signed solid angle
    tris=[((0,0,0),(0,0,1),(0,1,1)),((0,0,0),(0,1,1),(0,1,0)),          # -x
          ((1,0,0),(1,1,0),(1,1,1)),((1,0,0),(1,1,1),(1,0,1)),          # +x
          ((0,0,0),(1,0,0),(1,0,1)),((0,0,0),(1,0,1),(0,0,1)),          # -y
          ((0,1,0),(0,1,1),(1,1,1)),((0,1,0),(1,1,1),(1,1,0)),          # +y
          ((0,0,0),(0,1,0),(1,1,0)),((0,0,0),(1,1,0),(1,0,0)),          # -z
          ((0,0,1),(1,0,1),(1,1,1)),((0,0,1),(1,1,1),(0,1,1))]          # +z
    tot=None
    for (p,q,r) in tris:
        o=tri(p,q,r)
        tot=o if tot is None else tot+o
    q=tot/(4*np.pi)
    return int(xp.sum(xp.abs(q)>0.5))

def quench(xp, N, tau_Q, seed, dt=0.05, eta=0.01, log=print):
    gpu = xp is not np
    if gpu:
        xp.random.seed(seed)                                   # device-side RNG: no 200MB host->device copies
        rnd=lambda: xp.random.standard_normal((3,N,N,N),dtype=xp.float32)
    else:
        rs=np.random.RandomState(seed)
        rnd=lambda: rs.standard_normal((3,N,N,N)).astype(np.float32)
    phi=0.01*rnd()
    # o3 FINAL counting protocol (2026-07-02, second pre-flight): AMPLITUDE-MATCHED counting --
    # count at the first t* where <|phi|^2>(t*) = 0.5*|eps(t*)| (half the instantaneous equilibrium
    # value), i.e. the SAME development stage for every tau_Q by construction; guard t* >= t_hat =
    # tau_Q^(7/12) (the freeze-out time; also keeps the small-|phi| noise floor from tripping the
    # criterion early on slow quenches).  Fixed-t_count protocols were shown protocol-biased twice:
    # 5*sqrt(tau) counted the annihilation tail; 2*tau^(7/12) straddled the saturation crossover
    # (smoke: pairwise slopes -0.80 then -4.5).
    t_hat=float(tau_Q)**(7.0/12.0)
    t_max=6.0*t_hat                      # generous horizon; the criterion fires well before
    t=-2.0*tau_Q; nst=int((2.0*tau_Q+t_max)/dt)+2
    roll=xp.roll
    frozen=None
    for it in range(nst):
        t+=dt; eps=-t/tau_Q
        lap=(-6.0*phi
             +roll(phi,1,1)+roll(phi,-1,1)
             +roll(phi,1,2)+roll(phi,-1,2)
             +roll(phi,1,3)+roll(phi,-1,3))
        mod2=xp.sum(phi*phi,0)
        F=lap-eps*phi-mod2*phi
        phi=phi+dt*F
        if it%10==0:
            phi=phi+(np.sqrt(dt)*eta)*rnd()
        if frozen is None and t>=t_hat and it%5==0:
            m2=float(xp.mean(mod2))
            if m2>=0.5*(t/tau_Q):
                frozen=gauss_map_count(xp,phi)
                log(f"      tau_Q={tau_Q} seed={seed}: amplitude-matched count at t*={t:.1f} (eps={eps:.3f}, <phi^2>={m2:.3f}): {frozen}")
                break
    if frozen is None:
        frozen=gauss_map_count(xp,phi)
        log(f"      tau_Q={tau_Q} seed={seed}: WARNING criterion never fired; counted at horizon t={t:.1f}: {frozen}")
    return frozen/(N**3)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--mode",choices=["smoke","pilot","decisive","topup"],default="smoke")
    ap.add_argument("--cpu",action="store_true")
    args=ap.parse_args()
    if args.mode=="smoke": N,taus,seeds=64,[25,50,100],(1,)
    elif args.mode=="pilot": N,taus,seeds=128,[25,50,100,200],(1,2)
    elif args.mode=="topup": N,taus,seeds=256,[800],(11,12)   # o3 (i) on the decisive result: the tau=800 bin
    # landed 1964 (36 counts under the >=2e3 spec) -- two fresh seeds close it formally; merge offline.
    else: N,taus,seeds=256,[25,50,100,200,400,800],tuple(range(1,11))  # o3 decisive spec: >=2e3 counts/bin
    # (10 seeds, not 8: pilot densities extrapolate to ~200 counts/seed at tau=800 on 256^3 -> 8 seeds
    #  would land ~1.6e3 in the slowest bin, under the o3 >=2e3 requirement; 10 seeds meets it.)
    xp,gpu=get_xp(args.cpu)
    os.makedirs("kz3d_out",exist_ok=True)
    print(f"KZ 3D QUENCH mode={args.mode} backend={'cupy/GPU' if gpu else 'numpy/CPU'} N={N}^3 taus={taus} seeds={len(seeds)}",flush=True)
    print("  amplitude-matched counting: t* where <|phi|^2>=0.5*|eps(t*)|, guard t*>=tau^(7/12) (o3 FINAL); slope predictions -0.75 (MF) / -0.875 (3D O(3))\n",flush=True)
    ns=[]; counts=[]; t0=time.time()
    for tq in taus:
        vals=[quench(xp,N,tq,s,log=lambda s_: print(s_,flush=True)) for s in seeds]
        n=float(np.mean(vals)); ns.append(n); counts.append(int(round(np.sum(vals)*N**3)))
        print(f"  tau_Q={tq:>5}: n={n:.3e}  (bin count {counts[-1]})   ({time.time()-t0:,.0f}s)",flush=True)
    lt=np.log(np.array(taus,float)); ln=np.log(np.maximum(np.array(ns),1e-12))
    A=np.vstack([lt,np.ones_like(lt)]).T
    slope,_=np.linalg.lstsq(A,ln,rcond=None)[0]
    res={"mode":args.mode,"N":N,"taus":taus,"n":ns,"bin_counts":counts,"slope":float(slope),
         "prediction_MF":-0.75,"prediction_O3_critical":-0.875,
         "PASS":bool(abs(slope+0.75)<0.15),
         "counts_ok":bool(min(counts)>=2000) if args.mode=="decisive" else None}
    json.dump(res,open(f"kz3d_out/results_{args.mode}.json","w"),indent=1)
    print(f"\n  log-log slope = {slope:.3f}  vs KZ 3D band -0.75+-0.15 (covers MF -0.75 and O(3)-critical -0.875)",flush=True)
    if args.mode=="smoke":
        print("VERDICT: smoke = MACHINERY CHECK ONLY (counts too small for a slope at 64^3)",flush=True)
    else:
        print(f"VERDICT: {'KZ 3D CONFIRMED -- the medium quench PRODUCES 3D defects at the KZ density' if res['PASS'] else 'slope off -- report to o3 with bin counts'}",flush=True)
    open(f"kz3d_out/kz3d_{args.mode}.done","w").write("done")
