"""
MACHINE-B RUN -- 2D KIBBLE-ZUREK PROTOCOL VALIDATION (o3 pick B1, 2026-07-02; ~7h on 32-core).
PURPOSE: cross-validate the AMPLITUDE-MATCHED counting protocol (the one the KZ-3D DGX decisive run
uses) against the KNOWN 2D answer.  The original 2D run (`kibble_zurek_2d.py`, fixed-depth counting)
measured slope -0.68 vs the KZ prediction -0.50 -- coarsening-contaminated.  If amplitude-matched
counting recovers -0.50 here, the 3D decisive protocol is validated end-to-end on a known case,
de-risking the DGX result.

PROTOCOL (mirrors kz3d_dgx.py EXACTLY, in 2D O(2)):
  TDGL  dphi/dt = lap phi - eps(t) phi - |phi|^2 phi + noise,   eps(t) = -t/tau_Q,  phi complex;
  phi0 = 0.01, eta = 0.01 injected every 10 steps (same conventions as the 3D sim -- that sameness
  IS the validation); count vortices (plaquette winding, periodic-safe) at the first t* where
  <|phi|^2>(t*) = 0.5*|eps(t*)|, guard t* >= 0.8*sqrt(tau_Q) (o3; 2D mean-field freeze-out ~ sqrt(tau)).
PASS (o3): |slope + 0.50| < 0.05  AND  seed-scatter sigma_alpha < 0.05  (10 seeds).
RUN:  python kz2d_amplitude_matched_machineB.py --mode full     [Machine-B; ~7 h]
      python kz2d_amplitude_matched_machineB.py --mode smoke    [Machine-A shakeout; ~2 min]
Output: kz2d_out/results_<mode>.json + .done marker.
"""
import numpy as np, json, os, time, argparse

def count_vortices(ph):
    """plaquette winding of the phase field: wrapped differences sum to +-2pi at a vortex (torus-safe)."""
    d1=np.angle(np.exp(1j*(np.roll(ph,-1,0)-ph)))
    d2=np.angle(np.exp(1j*(np.roll(np.roll(ph,-1,0),-1,1)-np.roll(ph,-1,0))))
    d3=np.angle(np.exp(1j*(np.roll(ph,-1,1)-np.roll(np.roll(ph,-1,0),-1,1))))
    d4=np.angle(np.exp(1j*(ph-np.roll(ph,-1,1))))
    w=(d1+d2+d3+d4)/(2*np.pi)
    return int(np.sum(np.abs(np.round(w))>0.5))

def quench(N, tau_Q, seed, dt=0.05, eta=0.01, log=print):
    rng=np.random.default_rng(seed)
    phi=(0.01*(rng.standard_normal((N,N))+1j*rng.standard_normal((N,N)))).astype(np.complex64)
    t_hat=0.8*np.sqrt(tau_Q)                 # o3 guard: 2D mean-field freeze-out ~ sqrt(tau_Q)
    t_max=6.0*np.sqrt(tau_Q)                 # generous horizon; criterion fires well before
    t=-2.0*tau_Q; nst=int((2.0*tau_Q+t_max)/dt)+2
    for it in range(nst):
        t+=dt; eps=-t/tau_Q
        lap=(np.roll(phi,1,0)+np.roll(phi,-1,0)+np.roll(phi,1,1)+np.roll(phi,-1,1)-4.0*phi)
        mod2=phi.real**2+phi.imag**2
        phi=phi+dt*(lap-eps*phi-mod2*phi)
        if it%10==0:
            phi=phi+(np.sqrt(dt)*eta)*(rng.standard_normal((N,N))+1j*rng.standard_normal((N,N))).astype(np.complex64)
        if t>=t_hat and it%5==0:
            m2=float(mod2.mean())
            if m2>=0.5*(t/tau_Q):
                c=count_vortices(np.angle(phi))
                log(f"      tau={tau_Q} seed={seed}: amplitude-matched count at t*={t:.1f} (eps={eps:.3f}, <phi^2>={m2:.3f}, stage={m2/(t/tau_Q):.2f}): {c}")
                return c/(N*N)
    c=count_vortices(np.angle(phi))
    log(f"      tau={tau_Q} seed={seed}: WARNING criterion never fired; horizon count: {c}")
    return c/(N*N)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--mode",choices=["smoke","full"],default="smoke")
    args=ap.parse_args()
    if args.mode=="smoke": N,taus,seeds=512,[25,50,100],(1,2)
    else: N,taus,seeds=2048,[50,100,200,400,800],tuple(range(1,11))     # o3 spec
    os.makedirs("kz2d_out",exist_ok=True)
    print(f"KZ 2D AMPLITUDE-MATCHED PROTOCOL VALIDATION mode={args.mode} N={N}^2 taus={taus} seeds={len(seeds)}",flush=True)
    print("  count at t* where <|phi|^2>=0.5*|eps(t*)| (the KZ-3D decisive protocol, in 2D);",flush=True)
    print("  KNOWN answer: slope -0.50 (mean-field nu=1/2, z=2); old fixed-depth protocol measured -0.68\n",flush=True)
    t0=time.time()
    dens={s:[] for s in seeds}       # per-seed densities across taus (for the seed-scatter sigma_alpha)
    ns=[]
    for tq in taus:
        vals=[]
        for s in seeds:
            v=quench(N,tq,s,log=lambda s_: print(s_,flush=True)); vals.append(v); dens[s].append(v)
        n=float(np.mean(vals)); ns.append(n)
        print(f"  tau_Q={tq:>5}: n={n:.3e}  (bin count {int(round(np.sum(vals)*N*N))})   ({time.time()-t0:,.0f}s)",flush=True)
    lt=np.log(np.array(taus,float))
    A=np.vstack([lt,np.ones_like(lt)]).T
    slope=float(np.linalg.lstsq(A,np.log(np.maximum(np.array(ns),1e-12)),rcond=None)[0][0])
    per_seed=[float(np.linalg.lstsq(A,np.log(np.maximum(np.array(dens[s]),1e-12)),rcond=None)[0][0]) for s in seeds]
    sig=float(np.std(per_seed)/np.sqrt(len(seeds)))
    res={"mode":args.mode,"N":N,"taus":taus,"n":ns,"slope":slope,"per_seed_slopes":per_seed,
         "sigma_alpha":sig,"prediction":-0.50,"old_fixed_depth_result":-0.68,
         "PASS":bool(abs(slope+0.50)<0.05 and sig<0.05) if args.mode=="full" else None}
    json.dump(res,open(f"kz2d_out/results_{args.mode}.json","w"),indent=1)
    print(f"\n  slope = {slope:.3f} +- {sig:.3f}  vs known -0.500  (|delta|={abs(slope+0.50):.3f}; old protocol: -0.68)",flush=True)
    if args.mode=="smoke":
        print("VERDICT: smoke = MACHINERY CHECK ONLY",flush=True)
    else:
        print(f"VERDICT: {'PROTOCOL VALIDATED -- amplitude-matched counting recovers the known 2D KZ exponent; the 3D decisive protocol is cross-validated' if res['PASS'] else 'protocol NOT validated at 2D -- report to o3 BEFORE trusting the 3D decisive slope'}",flush=True)
    open(f"kz2d_out/kz2d_{args.mode}.done","w").write("done")
