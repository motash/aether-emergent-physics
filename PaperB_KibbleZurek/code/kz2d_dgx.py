"""
2D KZ PROTOCOL VALIDATION -- DGX/GPU PORT (2026-07-03).  Identical physics/protocol to
kz2d_amplitude_matched_machineB.py (TDGL O(2), phi0=0.01, eta=0.01 every 10 steps, amplitude-matched
counting at t* where <|phi|^2>=0.5|eps(t*)| with guard t*>=0.8*sqrt(tau_Q), plaquette vortex counts,
KNOWN answer slope -0.50); backend = cupy on the DGX (numpy fallback for smoke).  The Machine-B CPU
run's completed bins (tau=50/100/200: 48k/34k-scale counts) double as a CROSS-BACKEND consistency
check against the same GPU bins (agree within Poisson = backend-independence demonstrated).

RUN:  ~/tracedyn/venv/bin/python -u kz2d_dgx.py --mode full     [DGX; ~30-60 min for all 50 quenches]
      python kz2d_dgx.py --mode smoke --cpu                     [Machine-A shakeout, ~5 min]
PASS (o3): |slope + 0.50| < 0.05 AND seed-scatter sigma_alpha < 0.05.
Output: kz2d_out/results_<mode>.json + .done marker.
"""
import numpy as np, json, os, time, argparse

def get_xp(force_numpy=False):
    if not force_numpy:
        try:
            import cupy as cp; cp.zeros(1).sum(); return cp, True
        except Exception: pass
    return np, False

def count_vortices(xp, ph):
    """plaquette winding of the phase field (torus-safe): wrapped diffs sum to +-2pi at a vortex."""
    d1=xp.angle(xp.exp(1j*(xp.roll(ph,-1,0)-ph)))
    d2=xp.angle(xp.exp(1j*(xp.roll(xp.roll(ph,-1,0),-1,1)-xp.roll(ph,-1,0))))
    d3=xp.angle(xp.exp(1j*(xp.roll(ph,-1,1)-xp.roll(xp.roll(ph,-1,0),-1,1))))
    d4=xp.angle(xp.exp(1j*(ph-xp.roll(ph,-1,1))))
    w=(d1+d2+d3+d4)/(2*np.pi)
    return int(xp.sum(xp.abs(w)>0.5))

def quench(xp, N, tau_Q, seed, dt=0.05, eta=0.01, log=print):
    gpu = xp is not np
    if gpu:
        xp.random.seed(seed)
        rnd=lambda: (xp.random.standard_normal((N,N),dtype=xp.float32)
                     +1j*xp.random.standard_normal((N,N),dtype=xp.float32))
    else:
        rs=np.random.default_rng(seed)
        rnd=lambda: (rs.standard_normal((N,N))+1j*rs.standard_normal((N,N))).astype(np.complex64)
    phi=(0.01*rnd()).astype(xp.complex64)
    t_hat=0.8*np.sqrt(tau_Q)
    t_max=6.0*np.sqrt(tau_Q)
    t=-2.0*tau_Q; nst=int((2.0*tau_Q+t_max)/dt)+2
    for it in range(nst):
        t+=dt; eps=-t/tau_Q
        lap=(xp.roll(phi,1,0)+xp.roll(phi,-1,0)+xp.roll(phi,1,1)+xp.roll(phi,-1,1)-4.0*phi)
        mod2=(phi.real**2+phi.imag**2)
        phi=phi+dt*(lap-eps*phi-mod2*phi)
        if it%10==0:
            phi=phi+(np.sqrt(dt)*eta)*rnd()
        if t>=t_hat and it%5==0:
            m2=float(mod2.mean())
            if m2>=0.5*(t/tau_Q):
                c=count_vortices(xp,xp.angle(phi))
                log(f"      tau={tau_Q} seed={seed}: amplitude-matched count at t*={t:.1f} (eps={eps:.3f}, <phi^2>={m2:.3f}, stage={m2/(t/tau_Q):.2f}): {c}")
                return c/(N*N)
    c=count_vortices(xp,xp.angle(phi))
    log(f"      tau={tau_Q} seed={seed}: WARNING criterion never fired; horizon count: {c}")
    return c/(N*N)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--mode",choices=["smoke","full"],default="smoke")
    ap.add_argument("--cpu",action="store_true")
    args=ap.parse_args()
    if args.mode=="smoke": N,taus,seeds=512,[25,50],(1,)
    else: N,taus,seeds=2048,[50,100,200,400,800],tuple(range(1,11))     # o3 spec, same as Machine-B run
    xp,gpu=get_xp(args.cpu)
    os.makedirs("kz2d_out",exist_ok=True)
    print(f"KZ 2D AMPLITUDE-MATCHED VALIDATION (GPU port) mode={args.mode} backend={'cupy/GPU' if gpu else 'numpy/CPU'} N={N}^2 taus={taus} seeds={len(seeds)}",flush=True)
    print("  KNOWN answer: slope -0.50 (mean-field nu=1/2, z=2); old fixed-depth protocol measured -0.68\n",flush=True)
    t0=time.time()
    dens={s:[] for s in seeds}; ns=[]
    for tq in taus:
        vals=[]
        for s in seeds:
            v=quench(xp,N,tq,s,log=lambda s_: print(s_,flush=True)); vals.append(v); dens[s].append(v)
        n=float(np.mean(vals)); ns.append(n)
        print(f"  tau_Q={tq:>5}: n={n:.3e}  (bin count {int(round(np.sum(vals)*N*N))})   ({time.time()-t0:,.0f}s)",flush=True)
    lt=np.log(np.array(taus,float))
    A=np.vstack([lt,np.ones_like(lt)]).T
    slope=float(np.linalg.lstsq(A,np.log(np.maximum(np.array(ns),1e-12)),rcond=None)[0][0])
    per_seed=[float(np.linalg.lstsq(A,np.log(np.maximum(np.array(dens[s]),1e-12)),rcond=None)[0][0]) for s in seeds]
    sig=float(np.std(per_seed)/np.sqrt(len(seeds)))
    res={"mode":args.mode,"backend":"cupy" if gpu else "numpy","N":N,"taus":taus,"n":ns,
         "slope":slope,"per_seed_slopes":per_seed,"sigma_alpha":sig,
         "prediction":-0.50,"old_fixed_depth_result":-0.68,
         "PASS":bool(abs(slope+0.50)<0.05 and sig<0.05) if args.mode=="full" else None}
    json.dump(res,open(f"kz2d_out/results_{args.mode}.json","w"),indent=1)
    print(f"\n  slope = {slope:.3f} +- {sig:.3f}  vs known -0.500  (old protocol: -0.68)",flush=True)
    if args.mode=="smoke":
        print("VERDICT: smoke = MACHINERY CHECK ONLY",flush=True)
    else:
        print(f"VERDICT: {'PROTOCOL VALIDATED -- amplitude-matched counting recovers the known 2D KZ exponent' if res['PASS'] else 'protocol NOT validated at 2D -- report to o3 BEFORE trusting the 3D slope'}",flush=True)
    open(f"kz2d_out/kz2d_{args.mode}.done","w").write("done")
