#!/usr/bin/env python3
"""U1 baryon engine — FAST rewrite (Gemini-approved 2026-07-11): batched explicit-determinant
cofactors (no linalg.det in the hot loop, no giant (N-1)^3x8x4 temporaries), fp32 DYNAMICS +
FP64 HYBRID for all topology math (degree, tet dets for revert decisions, min|J| diagnostic) —
fp32 dets underflow at |J|~1e-38 and would artificially trigger a topological transition
(Gemini Q1). Physics and CLI identical to skyrme_baryon_matrix.py; validated against it on a
N=32 test cell (B, E, force agreement) before any matrix launch."""
import argparse, os, json, time
try:
    import cupy as xp
    xp.zeros(1).sum()
    _GPU = True
except Exception:
    import numpy as xp
    _GPU = False
import numpy as np

_TETS = [
    [(0,0,0),(1,0,0),(1,1,0),(1,1,1)], [(0,0,0),(1,0,0),(1,0,1),(1,1,1)],
    [(0,0,0),(0,1,0),(1,1,0),(1,1,1)], [(0,0,0),(0,1,0),(0,1,1),(1,1,1)],
    [(0,0,0),(0,0,1),(1,0,1),(1,1,1)], [(0,0,0),(0,0,1),(0,1,1),(1,1,1)],
]
_TSIGN = [float(np.sign(np.linalg.det(np.array(t[1:],float)-np.array(t[0],float)))) for t in _TETS]
_NB = [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]
_INV12 = 1.0/(12*np.pi**2)
_CORNERS = [(0,0,0),(1,0,0),(0,1,0),(1,1,0),(0,0,1),(1,0,1),(0,1,1),(1,1,1)]

def hedgehog(N,R,dtype=None):
    c=(N-1)/2.; ax=xp.arange(N)-c; X,Y,Z=xp.meshgrid(ax,ax,ax,indexing="ij")
    r=xp.sqrt(X*X+Y*Y+Z*Z); rn=xp.where(r>1e-9,r,1.); f=np.pi*xp.clip(1.-r/R,0,1)
    q=xp.stack([xp.cos(f),xp.sin(f)*X/rn,xp.sin(f)*Y/rn,xp.sin(f)*Z/rn],-1)
    q=q/xp.linalg.norm(q,axis=-1,keepdims=True)
    return q.astype(dtype) if dtype is not None else q

def _cells(q):
    N=q.shape[0]; C={}
    for dx in(0,1):
        for dy in(0,1):
            for dz in(0,1): C[(dx,dy,dz)]=q[dx:N-1+dx,dy:N-1+dy,dz:N-1+dz,:]
    return C

# ---------- explicit determinants (elementwise; work in fp32 or fp64) ----------
def _det3(a0,a1,a2, b0,b1,b2, c0,c1,c2):
    return a0*(b1*c2-b2*c1) - a1*(b0*c2-b2*c0) + a2*(b0*c1-b1*c0)

def det4_cols(v0,v1,v2,v3):
    """det of the 4x4 matrix whose COLUMNS are the quaternion fields v0..v3 (matches
    xp.linalg.det(stack([...],axis=-1)))."""
    # cofactor expansion along column 0 (v0): det = sum_i (-1)^i v0[i] * M3(i)
    def m3(i):
        rows=[r for r in range(4) if r!=i]
        return _det3(v1[...,rows[0]],v2[...,rows[0]],v3[...,rows[0]],
                     v1[...,rows[1]],v2[...,rows[1]],v3[...,rows[1]],
                     v1[...,rows[2]],v2[...,rows[2]],v3[...,rows[2]])
    return v0[...,0]*m3(0) - v0[...,1]*m3(1) + v0[...,2]*m3(2) - v0[...,3]*m3(3)

def cross4_fast(a,b,c):
    """Generalized 4D cross product, out[i] = (-1)^i * det3 of rows!=i of [a,b,c] columns.
    Matches the original cross4 (which stacked columns a,b,c and took det of row-triples)."""
    out=xp.empty_like(a)
    for i,(j,k,l) in enumerate([(1,2,3),(0,2,3),(0,1,3),(0,1,2)]):
        out[...,i]=((-1)**i)*_det3(a[...,j],a[...,k],a[...,l],
                                   b[...,j],b[...,k],b[...,l],
                                   c[...,j],c[...,k],c[...,l])
    return out

def tet_dets_fast(q, fp64=True):
    """All 6 tet dets; fp64 by default (topology math — Gemini hybrid rule)."""
    qq=q.astype(xp.float64) if (fp64 and q.dtype!=xp.float64) else q
    C=_cells(qq)
    return [det4_cols(*[C[v] for v in t]) for t in _TETS]

def rho_topo(C):
    """Topological density sum over tets (dtype follows input)."""
    rho=None
    for ti,t in enumerate(_TETS):
        d=_TSIGN[ti]*det4_cols(*[C[v] for v in t])
        rho=d if rho is None else rho+d
    return rho

def force(q,J,kappa,m):
    """Exchange + topological force; fp32-safe, NO giant temporaries: cofactors accumulate
    straight into H per corner slice."""
    N=q.shape[0]; H=xp.zeros_like(q)
    for d in _NB:
        sh=xp.roll(q,(-d[0],-d[1],-d[2]),axis=(0,1,2))
        dot=xp.clip(xp.sum(q*sh,-1,keepdims=True),-0.999999,1.)
        H+=J*sh/(1.+dot)
    C=_cells(q)
    w=(-2.0*kappa*_INV12*_INV12)*rho_topo(C)   # NOTE: original applied _INV12 twice via w*(cof) with rho already _INV12-scaled
    # original: rho_raw summed dets; rho=_INV12*rho_raw ; w=-2*kappa*_INV12*rho ... i.e. -2k*INV12^2*rho_raw. Same.
    wN=w[...,None]
    for ti,t in enumerate(_TETS):
        v0,v1,v2,v3=[C[v] for v in t]; s=_TSIGN[ti]
        cof=(s*cross4_fast(v1,v2,v3), -s*cross4_fast(v0,v2,v3),
             s*cross4_fast(v0,v1,v3), -s*cross4_fast(v0,v1,v2))
        for vi,vv in enumerate(t):
            H[vv[0]:N-1+vv[0],vv[1]:N-1+vv[1],vv[2]:N-1+vv[2],:]+=wN*cof[vi]
    H[...,0]+=m
    return H

def bgrad(q):
    N=q.shape[0]; G=xp.zeros_like(q); C=_cells(q)
    for ti,t in enumerate(_TETS):
        v0,v1,v2,v3=[C[v] for v in t]; s=_TSIGN[ti]
        cof=(s*cross4_fast(v1,v2,v3), -s*cross4_fast(v0,v2,v3),
             s*cross4_fast(v0,v1,v3), -s*cross4_fast(v0,v1,v2))
        for vi,vv in enumerate(t):
            G[vv[0]:N-1+vv[0],vv[1]:N-1+vv[1],vv[2]:N-1+vv[2],:]+=_INV12*cof[vi]
    return G

def potential_E(q,J,kappa,m):
    e=0.
    for d in [(1,0,0),(0,1,0),(0,0,1)]:
        sh=xp.roll(q,(-d[0],-d[1],-d[2]),axis=(0,1,2)); dot=xp.clip(xp.sum(q*sh,-1),-0.999999,1.)
        sl=[slice(None)]*3; ax=0 if d[0] else(1 if d[1] else 2); sl[ax]=slice(0,q.shape[ax]-1)
        e+=float(J*xp.sum(-xp.log(0.5*(1+dot))[tuple(sl)]))
    C=_cells(q.astype(xp.float64))
    rho=rho_topo(C)
    return e+float(kappa*xp.sum((_INV12*rho)**2))+float(m*xp.sum(1-q[...,0]))

def degree(q,p):
    """fp64 ALWAYS (Gemini hybrid rule)."""
    qq=q.astype(xp.float64) if q.dtype!=xp.float64 else q
    C=_cells(qq); tot=0.
    pb=xp.broadcast_to(xp.asarray(p,xp.float64)[:,None],C[(0,0,0)].shape[:-1]+(4,1))
    eye=xp.eye(4)
    for ti,t in enumerate(_TETS):
        Q=xp.stack([C[v] for v in t],axis=-1); d=xp.linalg.det(Q); good=xp.abs(d)>1e-9
        a=xp.linalg.solve(xp.where(good[...,None,None],Q,eye),pb)[...,0]
        tot+=_TSIGN[ti]*float(xp.sum(xp.sign(d)*(xp.all(a>1e-9,axis=-1)&good)))
    return tot

def flip_mask(db,da,thresh,N):
    revert=xp.zeros((N,N,N),bool)
    for ti,t in enumerate(_TETS):
        flip=(xp.sign(db[ti])!=xp.sign(da[ti]))&((xp.abs(db[ti])>thresh)|(xp.abs(da[ti])>thresh))
        for v in t: revert[v[0]:N-1+v[0],v[1]:N-1+v[1],v[2]:N-1+v[2]]|=flip
    return revert

def tangent(v,q): return v-xp.sum(v*q,-1,keepdims=True)*q

def project_B(v,q):
    g=tangent(bgrad(q),q); gg=float(xp.sum(g*g))
    if gg>1e-14: v=v-(float(xp.sum(v*g))/gg)*g
    return tangent(v,q)

_MJ_MASKS=None
def min_jacobian(q):
    """min |J| over cells that were NON-degenerate initially (fp32 vacuum = exactly (1,0,0,0)
    makes far-field tets det=0 exactly -> false 'inversion'; mask fixes the diagnostic)."""
    global _MJ_MASKS
    dets=tet_dets_fast(q,fp64=True)
    if _MJ_MASKS is None:
        _MJ_MASKS=[xp.abs(d)>1e-12 for d in dets]
    m=None
    for d,msk in zip(dets,_MJ_MASKS):
        if not bool(msk.any()): continue
        cur=float(xp.min(xp.abs(xp.where(msk,d,xp.inf))))
        m=cur if m is None else min(m,cur)
    return m if m is not None else 0.0

def energy_parts(q,J,kappa,m):
    e2=0.
    for d in [(1,0,0),(0,1,0),(0,0,1)]:
        sh=xp.roll(q,(-d[0],-d[1],-d[2]),axis=(0,1,2)); dot=xp.clip(xp.sum(q*sh,-1),-0.999999,1.)
        sl=[slice(None)]*3; ax=0 if d[0] else(1 if d[1] else 2); sl[ax]=slice(0,q.shape[ax]-1)
        e2+=float(J*xp.sum(-xp.log(0.5*(1+dot))[tuple(sl)]))
    rho=rho_topo(_cells(q.astype(xp.float64)))
    return e2, float(kappa*xp.sum((_INV12*rho)**2)), float(m*xp.sum(1-q[...,0]))

def core_radius_fwhm(q):
    rho=rho_topo(_cells(q.astype(xp.float64)))
    e=xp.abs(_INV12*rho)
    en=np.asarray(e.get() if hasattr(e,"get") else e)
    pk=np.unravel_index(int(en.argmax()), en.shape)
    ax=[np.arange(s)-p for s,p in zip(en.shape,pk)]
    R=np.sqrt(ax[0][:,None,None]**2+ax[1][None,:,None]**2+ax[2][None,None,:]**2)
    rb=np.minimum(R.astype(int), en.shape[0]//2-1).ravel()
    prof=np.bincount(rb,weights=en.ravel())/np.maximum(np.bincount(rb),1)
    half=prof[0]*0.5 if prof[0]>0 else en.max()*0.5
    below=np.where(prof<half)[0]
    return float(below[0]) if below.size else float(len(prof))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--N",type=int,default=128); ap.add_argument("--R",type=float,default=32.)
    ap.add_argument("--relax",type=int,default=3000); ap.add_argument("--steps",type=int,default=12000)
    ap.add_argument("--kappa",type=float,default=12.); ap.add_argument("--eta",type=float,default=0.02)
    ap.add_argument("--dt",type=float,default=0.01); ap.add_argument("--J",type=float,default=1.)
    ap.add_argument("--m",type=float,default=0.0); ap.add_argument("--I",type=float,default=1.0)
    ap.add_argument("--revert",type=int,default=1)
    ap.add_argument("--tag",type=str,default="")
    ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--diag_every",type=int,default=200)
    ap.add_argument("--selftest",action="store_true")
    a=ap.parse_args()
    p=np.array([0.3,0.4,0.5,0.7071]); p/=np.linalg.norm(p)
    mode="RATTLE+revert(production)" if a.revert else "plain-VV(NO-REVERT control)"
    xp.random.seed(a.seed)
    F32=xp.float32
    if getattr(a,"selftest",False):
        q=hedgehog(a.N,a.R,dtype=F32)
        H=force(q,a.J,a.kappa,a.m)
        out=dict(engine="cupy" if _GPU else "numpy",N=a.N,B0=int(round(degree(q,p))),
                 E0=potential_E(q,a.J,a.kappa,a.m),force_max=float(xp.abs(H).max()),
                 force_sumsq=float((H*H).sum()),min_jac=min_jacobian(q))
        print("SELFTEST "+json.dumps(out)); return
    series=[]; t_unwind=None
    outj_series=(a.tag or "u1")+"_series.jsonl"
    print("U1-FAST: backend=%s N=%d dt=%g mode=%s fp32-dyn/fp64-topo"%(
        "cupy/GPU" if _GPU else "numpy/CPU",a.N,a.dt,mode),flush=True)
    q=hedgehog(a.N,a.R,dtype=F32)
    thresh=0.05*float(xp.max(xp.abs(tet_dets_fast(q)[0])))
    B0=int(round(degree(q,p)))
    print("B0=%+d E0=%.3f"%(B0,potential_E(q,a.J,a.kappa,a.m)),flush=True)
    for s in range(a.relax):
        db=tet_dets_fast(q); H=tangent(force(q,a.J,a.kappa,a.m),q)
        qn=q+F32(a.eta)*H; qn=qn/xp.linalg.norm(qn,axis=-1,keepdims=True)
        rev=flip_mask(db,tet_dets_fast(qn),thresh,a.N); q=xp.where(rev[...,None],q,qn)
    Bs=int(round(degree(q,p))); print("relaxed: B=%+d"%Bs,flush=True)
    v=xp.zeros_like(q); E0=potential_E(q,a.J,a.kappa,a.m)+0.5*a.I*float(xp.sum(v*v))
    nrev=0; Bcont0=degree(q,p); dBmax=0.0; minjac=min_jacobian(q); inverted_at=None
    dt32=F32(a.dt); half=F32(0.5*a.dt)
    t0=time.time()
    for s in range(a.steps):
        acc=tangent(force(q,a.J,a.kappa,a.m),q)/F32(a.I)
        if a.revert:
            db=tet_dets_fast(q)
            v=project_B(v+half*acc,q); qn=q+dt32*v; qn=qn/xp.linalg.norm(qn,axis=-1,keepdims=True)
            rev=flip_mask(db,tet_dets_fast(qn),thresh,a.N); q=xp.where(rev[...,None],q,qn); v=tangent(xp.where(rev[...,None],F32(0.),v),q)
            acc=tangent(force(q,a.J,a.kappa,a.m),q)/F32(a.I); v=project_B(v+half*acc,q); nrev+=int(rev.sum())
        else:
            v=tangent(v+half*acc,q); qn=q+dt32*v; qn=qn/xp.linalg.norm(qn,axis=-1,keepdims=True); q=qn
            acc=tangent(force(q,a.J,a.kappa,a.m),q)/F32(a.I); v=tangent(v+half*acc,q)
        if (s+1)%5==0 or s<5:
            mj=min_jacobian(q); minjac=min(minjac,mj)
            if inverted_at is None and mj<=0: inverted_at=s+1
        if (s+1)%a.diag_every==0 or s==a.steps-1:
            Bc=degree(q,p); dBmax=max(dBmax,abs(float(Bc)-Bcont0))
            Ee=potential_E(q,a.J,a.kappa,a.m)+0.5*a.I*float(xp.sum(v*v))
            e2,e4,em=energy_parts(q,a.J,a.kappa,a.m); rc=core_radius_fwhm(q)
            series.append(dict(it=s+1,t=round((s+1)*a.dt,4),Bcont=float(Bc),dBmax=float(dBmax),
                               dE=float((Ee-E0)/abs(E0)),minjac=float(minjac),
                               R_core=rc,E2=e2,E4=e4))
            if t_unwind is None and abs(float(Bc)-B0)>0.5: t_unwind=(s+1)*a.dt
            open(outj_series,"w").write(chr(10).join(json.dumps(x) for x in series))
            print("  evolve %6d Bcont=%.4f dBmax=%.2e dE/E=%+.2e minjac=%.2e Rcore=%.1f (%.2f s/step)"%(
                s+1,float(Bc),dBmax,(Ee-E0)/abs(E0),minjac,rc,(time.time()-t0)/(s+1)),flush=True)
    Bf=int(round(degree(q,p))); Et=potential_E(q,a.J,a.kappa,a.m)+0.5*a.I*float(xp.sum(v*v))
    res=dict(backend=("gpu" if _GPU else "cpu"),engine="fast_fp32dyn_fp64topo",N=a.N,dt=a.dt,
             revert=bool(a.revert),mode=mode,B0=B0,B_relaxed=Bs,B_final=Bf,dB=int(abs(Bf-Bs)),
             dB_cont_max=dBmax,dE_over_E=(Et-E0)/abs(E0),reverts_per_step=nrev/max(a.steps,1),
             min_jacobian=minjac,t_unwind=t_unwind,seed=a.seed,R_core_final=core_radius_fwhm(q),
             inverted_at=inverted_at,steps=a.steps,s_per_step=(time.time()-t0)/max(a.steps,1),
             PASS=bool(abs(Bf-Bs)==0 and abs((Et-E0)/abs(E0))<0.02) if a.revert else None)
    os.makedirs("u1_out",exist_ok=True)
    tag=a.tag or ("rev%d_N%d_dt%g"%(a.revert,a.N,a.dt))
    json.dump(res,open("u1_out/u1_%s.json"%tag,"w"),indent=1)
    print("U1 DONE "+json.dumps(res),flush=True)

if __name__=="__main__": main()
