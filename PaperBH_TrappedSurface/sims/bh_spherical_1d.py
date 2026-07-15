#!/usr/bin/env python3
"""1D SPHERICALLY-SYMMETRIC acoustic-collapse solver (Gemini BH pass-2 decisive test, 2026-07-14).

Faithful radial reduction of bh_sweep_kernel.py: SAME EOS (c2_of_x, P_of_rho), SAME imploding-Gaussian
IC, SAME hard-core floor + sponge, SAME bounce/trapped-surface observable definitions. Spherical Euler:
    d_t rho + d_r(rho v)      = -2 rho v / r
    d_t m   + d_r(m v + P)    = -2 m v   / r      (m=rho v; P has no geometric source)
Two schemes: 'rusanov' (1st order, matches the 3D kernel) and 'muscl' (2nd-order minmod-limited).
1D => can push N to 2048/4096 (dr 32x finer than 3D L=256) in seconds, isolating true continuum Euler
behaviour from 3D Cartesian grid artifacts.

Settles: Q2 does a WEAK (sub-threshold) implosion truly reverse (bounce) in the continuum, or only
stall? Q3 does MUSCL vs Rusanov change the threshold v0*? Q4 is v0* stable? Reflecting inner BC (r=0),
sponge outer BC. numpy only."""
import numpy as np, json, os, time, argparse

RHO0=1.0; C0=1.0; CMIN2REL=0.04; X_H=4.0; A_HC=3.0   # verbatim from bh_sweep_kernel.py

def c2_of_x(x,alpha):
    return C0**2*np.maximum(1.0-alpha*x, CMIN2REL) + A_HC*np.maximum(x-X_H,0.0)**3

def P_of_rho(rho,alpha):
    r0=RHO0; c02=C0**2; a=alpha; eps=CMIN2REL
    x=rho/r0-1.0; xc=(1.0-eps)/a; x1=np.minimum(x,xc)
    Psoft=c02*r0*(x1-0.5*a*x1*x1); Pclamp=c02*r0*eps*np.maximum(x-xc,0.0)
    Phard=A_HC*r0*0.25*np.maximum(x-X_H,0.0)**4
    return Psoft+Pclamp+Phard

def minmod(a,b):
    return np.where(a*b>0, np.sign(a)*np.minimum(np.abs(a),np.abs(b)), 0.0)

def _fluxvec(rho,m,alpha):
    v=m/rho; P=P_of_rho(rho,alpha)
    return np.stack([m, m*v+P]), v, np.sqrt(c2_of_x(rho/RHO0-1.0,alpha))

def _ghost(rho,m):
    # inner r=0: reflecting (rho mirror, v sign-flip); outer: fixed medium at rest
    rho_e=np.concatenate([[rho[0]], rho, [RHO0]])
    m_e  =np.concatenate([[-m[0]], m,   [0.0 ]])
    return rho_e,m_e

def rhs(rho,m,alpha,dr,r,scheme):
    rho_e,m_e=_ghost(rho,m)
    F_e,v_e,c_e=_fluxvec(rho_e,m_e,alpha)     # cell fluxes incl 2 ghosts (len N+2)
    a_e=np.abs(v_e)+c_e
    U_e=np.stack([rho_e,m_e])
    if scheme=="muscl":
        # minmod-limited linear reconstruction to interface L/R states (interior interfaces)
        dU=np.zeros_like(U_e)
        dU[:,1:-1]=minmod(U_e[:,1:-1]-U_e[:,:-2], U_e[:,2:]-U_e[:,1:-1])
        UL=U_e[:,:-1]+0.5*dU[:,:-1]           # left state at each interface i+1/2 (len N+1)
        UR=U_e[:,1:]-0.5*dU[:,1:]
        def fpair(U):
            rho_=np.maximum(U[0],0.05); m_=U[1]; v_=m_/rho_; P_=P_of_rho(rho_,alpha)
            return np.stack([m_, m_*v_+P_]), np.abs(v_)+np.sqrt(c2_of_x(rho_/RHO0-1.0,alpha))
        FL,aL=fpair(UL); FR,aR=fpair(UR); aI=np.maximum(aL,aR)
        Fi=0.5*(FL+FR)-0.5*aI*(UR-UL)         # Rusanov on reconstructed states, len N+1
    else:  # rusanov 1st order
        aI=np.maximum(a_e[:-1],a_e[1:])
        Fi=0.5*(F_e[:,:-1]+F_e[:,1:])-0.5*aI*(U_e[:,1:]-U_e[:,:-1])   # len N+1
    dFdr=(Fi[:,1:]-Fi[:,:-1])/dr              # len N
    v=m/rho
    Srho=-2.0*m/r                             # geometric source (spherical)
    Sm  =-2.0*m*v/r
    return -dFdr[0]+Srho, -dFdr[1]+Sm

def run(N,v0,alpha,Rmax,r0shell,wsh,tmax,cfl,sample_dt,sponge_r,sponge_w,scheme):
    dr=Rmax/N; r=(np.arange(N)+0.5)*dr
    g=v0*np.exp(-((r-r0shell)**2)/(2*wsh**2))
    rho=np.full(N,RHO0); m=-g*RHO0            # inward radial momentum shell
    sponge=np.clip((r-sponge_r)/sponge_w,0,1)**2*0.5
    t=0.0; nexts=0.0; samples=[]
    i3=int(np.argmin(np.abs(r-3.0)))          # central-inflow probe at physical r~3 (3D hr[3] analog)
    while t<tmax:
        v=m/rho; c=np.sqrt(c2_of_x(rho/RHO0-1.0,alpha)); amax=float((np.abs(v)+c).max())
        dt=min(0.8*cfl*dr/amax, tmax-t+1e-9)
        k1r,k1m=rhs(rho,m,alpha,dr,r,scheme)
        r1=np.maximum(rho+0.5*dt*k1r,0.05); m1=m+0.5*dt*k1m
        k2r,k2m=rhs(r1,m1,alpha,dr,r,scheme)
        rho=np.maximum(rho+dt*k2r,0.05); m=m+dt*k2m
        m=m*(1.0-sponge*dt); rho=rho+(RHO0-rho)*sponge*dt   # absorbing outer layer
        t+=dt
        if t>=nexts:
            nexts+=sample_dt; vr=m/rho
            trapped=np.where((-vr[3:])>c[3:])[0]; r_h=float(r[trapped.max()+3]) if trapped.size else 0.0
            samples.append((round(t,3), r_h, float(rho.max()), float(vr[i3])))
    return samples

def observables(samples):
    ts=np.array([s[0] for s in samples]); rh=np.array([s[1] for s in samples])
    rmx=np.array([s[2] for s in samples]); vin=np.array([s[3] for s in samples])
    have=rh>0; best=cur=0.0
    for i in range(1,len(ts)):
        cur=cur+(ts[i]-ts[i-1]) if (have[i] and have[i-1]) else 0.0; best=max(best,cur)
    ipk=int(rmx.argmax()); reversal=bool(any(v>0 for v in vin[ipk:ipk+40]))
    return dict(tau_trap=round(best,2), r_h_max=float(rh.max()), rho_peak=round(float(rmx[ipk]),3),
                t_peak=round(float(ts[ipk]),2), reversal=reversal,
                bounce=bool(rmx[ipk] < (1+X_H)*RHO0*3 and reversal), trapped_forms=bool(have.any()))

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--N",type=int,default=2048); ap.add_argument("--scheme",default="rusanov",choices=["rusanov","muscl"])
    ap.add_argument("--v0s",default="0.35,0.40,0.45,0.50,0.55,1.5,2.5")
    ap.add_argument("--alpha",type=float,default=0.6); ap.add_argument("--Rmax",type=float,default=128.0)
    ap.add_argument("--r0shell",type=float,default=60.0); ap.add_argument("--wsh",type=float,default=10.0)
    ap.add_argument("--tmax",type=float,default=40.0); ap.add_argument("--sponge_r",type=float,default=118.0)
    ap.add_argument("--sponge_w",type=float,default=8.0); ap.add_argument("--outdir",default="bh1d_out")
    a=ap.parse_args(); os.makedirs(a.outdir,exist_ok=True)
    v0s=[float(x) for x in a.v0s.split(",")]
    print(f"BH-1D-SPHERICAL scheme={a.scheme} N={a.N} (dr={a.Rmax/a.N:.4f}) alpha={a.alpha} v0s={v0s}",flush=True)
    res=[]
    for v0 in v0s:
        pf=f"{a.outdir}/pt_{a.scheme}_N{a.N}_v{v0}.json"
        if os.path.exists(pf): res.append(json.load(open(pf))); print(f"  [skip] v0={v0}",flush=True); continue
        t0=time.time()
        s=run(a.N,v0,a.alpha,a.Rmax,a.r0shell,a.wsh,a.tmax,0.35,0.5,a.sponge_r,a.sponge_w,a.scheme)
        o=observables(s); o.update(scheme=a.scheme,N=a.N,v0=v0,alpha=a.alpha,dr=a.Rmax/a.N,wall_s=round(time.time()-t0,1))
        json.dump(o,open(pf,"w"),indent=1); res.append(o)
        print(f"  v0={v0}: bounce={o['bounce']} reversal={o['reversal']} rho_peak={o['rho_peak']} "
              f"trapped={o['trapped_forms']} tau={o['tau_trap']} r_h={o['r_h_max']:.1f} ({o['wall_s']}s)",flush=True)
    # v0* (boundary trapped False->True), sub-threshold reversal summary
    thr=sorted([o for o in res if o["v0"]<=0.6], key=lambda o:o["v0"]); vstar=None
    for i in range(1,len(thr)):
        if (not thr[i-1]["trapped_forms"]) and thr[i]["trapped_forms"]: vstar=round(0.5*(thr[i-1]["v0"]+thr[i]["v0"]),3); break
    json.dump(dict(scheme=a.scheme,N=a.N,v0_star=vstar,points=res),
              open(f"{a.outdir}/summary_{a.scheme}_N{a.N}.json","w"),indent=1)
    rev_str=", ".join("v%s=%s"%(o["v0"],o["reversal"]) for o in thr)
    print("  v0*=%s | sub-threshold reversals: %s"%(vstar,rev_str),flush=True)
    print("BH1D_DONE",flush=True)
