"""BH-ANALOG ROBUSTNESS SWEEP + FORMATION THRESHOLD (Gemini design 2026-07-12).
Reuses the VALIDATED acoustic-BH evolution (verbatim numerics from bh_analog_kernel.py, which
PASSED trapped-surface 23 lattice-times + non-singular bounce at alpha=0.6,v0=2.5), stripped of
the dropped red-shift machinery (no source, no ON/OFF differencing) -> one fast implosion per
point. GRID: v0{1.5,2.0,2.5,3.0} x alpha{0.4,0.6,0.8}. THRESHOLD: fine v0 scan at alpha=0.6 to
bracket the critical v0* (regular bounce vs trapped bounce = acoustic analog of critical
gravitational collapse). Per point: max trapped radius r_h, persistence tau_trap, rho_peak,
bounce(finite rho + inflow reversal). Per-point JSON = resumable. cupy(GPU)/numpy(--smoke)."""
import json, os, time, argparse
import numpy as np

RHO0=1.0; C0=1.0; CMIN2REL=0.04; X_H=4.0; A_HC=3.0

def get_backend(force_numpy=False):
    if not force_numpy:
        for attempt in range(2):
            try:
                import cupy as cp; cp.zeros(1).sum(); return cp, "cupy"
            except Exception:
                if attempt==0:
                    import subprocess,sys; subprocess.run([sys.executable,"-m","pip","install","-q","cupy-cuda12x"])
    return np,"numpy"

def c2_of_x(xp,x,alpha):
    return C0**2*xp.maximum(1.0-alpha*x, CMIN2REL) + A_HC*xp.maximum(x-X_H,0.0)**3

def P_of_rho(xp,rho,alpha):
    r0=RHO0; c02=C0**2; a=alpha; eps=CMIN2REL
    x=rho/r0-1.0; xc=(1.0-eps)/a; x1=xp.minimum(x,xc)
    Psoft=c02*r0*(x1-0.5*a*x1*x1); Pclamp=c02*r0*eps*xp.maximum(x-xc,0.0)
    Phard=A_HC*r0*0.25*xp.maximum(x-X_H,0.0)**4
    return Psoft+Pclamp+Phard

def implode(xp,backend,L,v0,alpha,r0shell,wsh,tmax,cfl,sample_dt,sponge_r,sponge_w,log):
    ax=np.arange(L,dtype=np.float32)-L//2
    X,Y,Z=np.meshgrid(ax,ax,ax,indexing="ij"); R=np.sqrt(X**2+Y**2+Z**2)+1e-9
    g=v0*np.exp(-((R-r0shell)**2)/(2*wsh**2))
    rho=xp.asarray(np.full((L,L,L),RHO0,np.float32))
    mx=xp.asarray((-g*X/R*RHO0).astype(np.float32)); my=xp.asarray((-g*Y/R*RHO0).astype(np.float32)); mz=xp.asarray((-g*Z/R*RHO0).astype(np.float32))
    Xd=xp.asarray(X.astype(np.float32)); Yd=xp.asarray(Y.astype(np.float32)); Zd=xp.asarray(Z.astype(np.float32)); Rd=xp.asarray(R.astype(np.float32))
    sponge=xp.asarray((np.clip((R-sponge_r)/sponge_w,0,1)**2*0.5).astype(np.float32))
    nb=L//2-2; bin_idx=xp.asarray(np.minimum(R.astype(np.int32),nb-1).ravel()); bin_cnt=xp.bincount(bin_idx,minlength=nb)
    def shellavg(F):
        s=xp.bincount(bin_idx,weights=F.ravel().astype(xp.float64),minlength=nb); return (s/xp.maximum(bin_cnt,1)).astype(xp.float32)
    def flux(rho,mx,my,mz,dt):
        P=P_of_rho(xp,rho,alpha); c=xp.sqrt(c2_of_x(xp,rho/RHO0-1.0,alpha))
        vx,vy,vz=mx/rho,my/rho,mz/rho; amax=xp.abs(vx)+c; amay=xp.abs(vy)+c; amaz=xp.abs(vz)+c
        def lf(U,F,a,axis):
            Fp=0.5*(F+xp.roll(F,-1,axis))-0.5*xp.maximum(a,xp.roll(a,-1,axis))*(xp.roll(U,-1,axis)-U); return Fp-xp.roll(Fp,1,axis)
        drho=-(lf(rho,mx,amax,0)+lf(rho,my,amay,1)+lf(rho,mz,amaz,2))
        dmx=-(lf(mx,mx*vx+P,amax,0)+lf(mx,mx*vy,amay,1)+lf(mx,mx*vz,amaz,2))
        dmy=-(lf(my,my*vx,amax,0)+lf(my,my*vy+P,amay,1)+lf(my,my*vz,amaz,2))
        dmz=-(lf(mz,mz*vx,amax,0)+lf(mz,mz*vy,amay,1)+lf(mz,mz*vz+P,amaz,2))
        return drho*dt,dmx*dt,dmy*dt,dmz*dt
    t=0.0; nexts=0.0; samples=[]; t0=time.time()
    while t<tmax:
        c=xp.sqrt(c2_of_x(xp,rho/RHO0-1.0,alpha)); vmag=xp.sqrt(mx*mx+my*my+mz*mz)/rho
        dt=min(0.8*float(cfl/float((vmag+c).max())), tmax-t+1e-9)
        d1=flux(rho,mx,my,mz,dt); r1=xp.maximum(rho+0.5*d1[0],0.05); x1=mx+0.5*d1[1]; y1=my+0.5*d1[2]; z1=mz+0.5*d1[3]
        d2=flux(r1,x1,y1,z1,dt); rho=xp.maximum(rho+d2[0],0.05); mx+=d2[1]; my+=d2[2]; mz+=d2[3]
        damp=1.0-sponge*dt; mx*=damp; my*=damp; mz*=damp; rho=rho+(RHO0-rho)*sponge*dt
        t+=dt
        if t>=nexts:
            nexts+=sample_dt
            vr=(mx*Xd+my*Yd+mz*Zd)/(rho*Rd); pvr=shellavg(vr); pc=shellavg(c)
            hr=(xp.asnumpy(pvr) if backend=="cupy" else np.asarray(pvr)); hc=(xp.asnumpy(pc) if backend=="cupy" else np.asarray(pc))
            trapped=np.where((-hr[3:])>hc[3:])[0]; r_h=float(trapped.max()+3) if trapped.size else 0.0
            samples.append((round(t,3), r_h, float(rho.max()), float(hr[3])))
    return samples

def observables(samples):
    ts=np.array([s[0] for s in samples]); rh=np.array([s[1] for s in samples])
    rmx=np.array([s[2] for s in samples]); vin=np.array([s[3] for s in samples])
    have=rh>0; best=cur=0.0
    for i in range(1,len(ts)):
        cur=cur+(ts[i]-ts[i-1]) if (have[i] and have[i-1]) else 0.0
        best=max(best,cur)
    ipk=int(rmx.argmax()); reversal=bool(any(v>0 for v in vin[ipk:ipk+40]))
    return dict(tau_trap=round(best,2), r_h_max=float(rh.max()), rho_peak=round(float(rmx[ipk]),3),
                t_peak=round(float(ts[ipk]),2), bounce=bool(rmx[ipk] < (1+X_H)*RHO0*3 and reversal),
                trapped_forms=bool(have.any()))

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--smoke",action="store_true"); args=ap.parse_args()
    xp,backend=get_backend(force_numpy=args.smoke)
    assert args.smoke or backend=="cupy","GPU cupy required"
    OUT="/kaggle/working" if os.path.isdir("/kaggle/working") else "bhsweep_out"; os.makedirs(OUT,exist_ok=True)
    if args.smoke:
        L,r0shell,wsh,tmax,sponge_r,sponge_w=48,12.0,2.5,25.0,22.0,3.0
        grid=[(v,a) for v in (1.0,2.5) for a in (0.6,)]; thresh=[(0.3,0.6),(1.5,0.6)]
    else:
        L,r0shell,wsh,tmax,sponge_r,sponge_w=256,60.0,10.0,40.0,118.0,8.0
        grid=[(v,a) for v in (1.5,2.0,2.5,3.0) for a in (0.4,0.6,0.8)]      # 12-point robustness grid
        thresh=[(v,0.6) for v in (0.5,0.75,1.0,1.25,1.75)]                  # threshold scan at alpha=0.6
    allpts=[("grid",v,a) for (v,a) in grid]+[("thr",v,a) for (v,a) in thresh]
    tag="smoke" if args.smoke else "prod"
    print(f"BH SWEEP {tag} L={L}^3 backend={backend}: {len(grid)} grid + {len(thresh)} threshold pts",flush=True)
    res=[]
    for (kind,v0,alpha) in allpts:
        pf=f"{OUT}/pt_{kind}_v{v0}_a{alpha}_{tag}.json"
        if os.path.exists(pf):
            res.append(json.load(open(pf))); print(f"  [skip] {kind} v0={v0} a={alpha}",flush=True); continue
        t0=time.time()
        s=implode(xp,backend,L,v0,alpha,r0shell,wsh,tmax,0.35,0.5,sponge_r,sponge_w,log=print)
        o=observables(s); o.update(kind=kind,v0=v0,alpha=alpha,L=L,wall_s=round(time.time()-t0,1))
        json.dump(o,open(pf,"w"),indent=1); res.append(o)
        print(f"  {kind} v0={v0} a={alpha}: tau_trap={o['tau_trap']} r_h_max={o['r_h_max']:.0f} rho_peak={o['rho_peak']} "
              f"bounce={o['bounce']} trapped={o['trapped_forms']} ({o['wall_s']:.0f}s)",flush=True)
    # threshold v0* estimate (alpha=0.6): boundary between trapped_forms True/False
    thr=sorted([o for o in res if o["alpha"]==0.6], key=lambda o:o["v0"])
    v0star=None
    for i in range(1,len(thr)):
        if (not thr[i-1]["trapped_forms"]) and thr[i]["trapped_forms"]:
            v0star=round(0.5*(thr[i-1]["v0"]+thr[i]["v0"]),3); break
    grid_pass=all(o["bounce"] and o["tau_trap"]>10 for o in res if o["kind"]=="grid")
    summary=dict(mode=tag,n_grid=len(grid),n_thresh=len(thresh),v0_star_alpha0p6=v0star,
                 GRID_PASS_trapped_gt10_and_bounce=bool(grid_pass),points=res)
    json.dump(summary,open(f"{OUT}/bh_sweep_{tag}_results_2026-07-12.json","w"),indent=1)
    print(f"\n  GRID PASS (all bounce & tau_trap>10): {grid_pass}",flush=True)
    print(f"  formation threshold v0* (alpha=0.6): {v0star}",flush=True)
    open(f"{OUT}/bh_sweep_{tag}.done","w").write("done"); print("ALL_DONE",flush=True)
