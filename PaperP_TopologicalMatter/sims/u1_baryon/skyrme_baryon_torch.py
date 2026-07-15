#!/usr/bin/env python3
"""U1 baryon engine -- TORCH PORT of skyrme_baryon_fast.py (2026-07-13).
Line-for-line torch translation of the cupy engine so ONE file runs on all our GPUs:
  * NVIDIA (DGX, Kaggle)  -> torch device 'cuda' (CUDA build)
  * AMD MI300             -> torch device 'cuda' TOO (ROCm build keeps the 'cuda' namespace)
torch is the cross-vendor layer; cupy was CUDA-only. Physics/CLI IDENTICAL to the cupy engine.

Faithfulness notes (validated by --selftest + short-run vs the cupy engine before any use):
  * fp32 DYNAMICS + fp64 TOPOLOGY hybrid preserved: dynamics tensors are float32 and stay float32
    under python-scalar multiply (torch weak-scalar promotion); every topology fn casts to float64.
  * grad disabled globally (numerical integrator, not autograd) -> in-place slice writes are safe/fast.
  * cupy .get() host-copies become .cpu().numpy(); xp.clip->clamp; axis->dim; keepdims->keepdim;
    .astype->.to; xp.asarray->torch.as_tensor; from-scratch tensors carry device=_DEV.
Original docstring: FAST rewrite (Gemini-approved 2026-07-11): batched explicit-determinant
cofactors (no linalg.det in the hot loop), fp32 dynamics + fp64 hybrid for all topology math.
"""
import argparse, os, json, time, math
import numpy as np
import torch
torch.set_grad_enabled(False)                        # pure numerics, no autograd graph
_DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')   # 'cuda' == NVIDIA OR AMD/ROCm
_GPU = (_DEV.type == 'cuda')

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
    c=(N-1)/2.; ax=torch.arange(N,dtype=torch.float64,device=_DEV)-c
    X,Y,Z=torch.meshgrid(ax,ax,ax,indexing="ij")
    r=torch.sqrt(X*X+Y*Y+Z*Z); rn=torch.where(r>1e-9,r,torch.ones_like(r)); f=np.pi*torch.clamp(1.-r/R,0,1)
    q=torch.stack([torch.cos(f),torch.sin(f)*X/rn,torch.sin(f)*Y/rn,torch.sin(f)*Z/rn],dim=-1)
    q=q/torch.linalg.norm(q,dim=-1,keepdim=True)
    return q.to(dtype) if dtype is not None else q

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
    def m3(i):
        rows=[r for r in range(4) if r!=i]
        return _det3(v1[...,rows[0]],v2[...,rows[0]],v3[...,rows[0]],
                     v1[...,rows[1]],v2[...,rows[1]],v3[...,rows[1]],
                     v1[...,rows[2]],v2[...,rows[2]],v3[...,rows[2]])
    return v0[...,0]*m3(0) - v0[...,1]*m3(1) + v0[...,2]*m3(2) - v0[...,3]*m3(3)

def cross4_fast(a,b,c):
    out=torch.empty_like(a)
    for i,(j,k,l) in enumerate([(1,2,3),(0,2,3),(0,1,3),(0,1,2)]):
        out[...,i]=((-1)**i)*_det3(a[...,j],a[...,k],a[...,l],
                                   b[...,j],b[...,k],b[...,l],
                                   c[...,j],c[...,k],c[...,l])
    return out

def tet_dets_fast(q, fp64=True):
    qq=q.to(torch.float64) if (fp64 and q.dtype!=torch.float64) else q
    C=_cells(qq)
    return [det4_cols(*[C[v] for v in t]) for t in _TETS]

def rho_topo(C):
    rho=None
    for ti,t in enumerate(_TETS):
        d=_TSIGN[ti]*det4_cols(*[C[v] for v in t])
        rho=d if rho is None else rho+d
    return rho

def force(q,J,kappa,m):
    N=q.shape[0]; H=torch.zeros_like(q)
    for d in _NB:
        sh=torch.roll(q,shifts=(-d[0],-d[1],-d[2]),dims=(0,1,2))
        dot=torch.clamp((q*sh).sum(-1,keepdim=True),-0.999999,1.)
        H+=J*sh/(1.+dot)
    C=_cells(q)
    w=(-2.0*kappa*_INV12*_INV12)*rho_topo(C)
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
    N=q.shape[0]; G=torch.zeros_like(q); C=_cells(q)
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
        sh=torch.roll(q,shifts=(-d[0],-d[1],-d[2]),dims=(0,1,2)); dot=torch.clamp((q*sh).sum(-1),-0.999999,1.)
        sl=[slice(None)]*3; ax=0 if d[0] else(1 if d[1] else 2); sl[ax]=slice(0,q.shape[ax]-1)
        e+=float(J*(-torch.log(0.5*(1+dot)))[tuple(sl)].sum())
    C=_cells(q.to(torch.float64))
    rho=rho_topo(C)
    return e+float(kappa*((_INV12*rho)**2).sum())+float(m*(1-q[...,0]).sum())

def degree(q,p):
    """fp64 ALWAYS (Gemini hybrid rule)."""
    qq=q.to(torch.float64) if q.dtype!=torch.float64 else q
    C=_cells(qq); tot=0.
    pb=torch.broadcast_to(torch.as_tensor(p,dtype=torch.float64,device=_DEV)[:,None],
                          tuple(C[(0,0,0)].shape[:-1])+(4,1))
    eye=torch.eye(4,dtype=torch.float64,device=_DEV)
    for ti,t in enumerate(_TETS):
        Q=torch.stack([C[v] for v in t],dim=-1); d=torch.linalg.det(Q); good=torch.abs(d)>1e-9
        a=torch.linalg.solve(torch.where(good[...,None,None],Q,eye),pb)[...,0]
        tot+=_TSIGN[ti]*float((torch.sign(d)*(torch.all(a>1e-9,dim=-1)&good).to(d.dtype)).sum())
    return tot

def flip_mask(db,da,thresh,N):
    revert=torch.zeros((N,N,N),dtype=torch.bool,device=_DEV)
    for ti,t in enumerate(_TETS):
        flip=(torch.sign(db[ti])!=torch.sign(da[ti]))&((torch.abs(db[ti])>thresh)|(torch.abs(da[ti])>thresh))
        for v in t: revert[v[0]:N-1+v[0],v[1]:N-1+v[1],v[2]:N-1+v[2]]|=flip
    return revert

def tangent(v,q): return v-(v*q).sum(-1,keepdim=True)*q

def project_B(v,q):
    g=tangent(bgrad(q),q); gg=float((g*g).sum())
    if gg>1e-14: v=v-(float((v*g).sum())/gg)*g
    return tangent(v,q)

_MJ_MASKS=None
def min_jacobian(q):
    global _MJ_MASKS
    dets=tet_dets_fast(q,fp64=True)
    if _MJ_MASKS is None:
        _MJ_MASKS=[torch.abs(d)>1e-12 for d in dets]
    m=None
    for d,msk in zip(dets,_MJ_MASKS):
        if not bool(msk.any()): continue
        cur=float(torch.where(msk,torch.abs(d),d.new_full((),math.inf)).min())
        m=cur if m is None else min(m,cur)
    return m if m is not None else 0.0

def energy_parts(q,J,kappa,m):
    e2=0.
    for d in [(1,0,0),(0,1,0),(0,0,1)]:
        sh=torch.roll(q,shifts=(-d[0],-d[1],-d[2]),dims=(0,1,2)); dot=torch.clamp((q*sh).sum(-1),-0.999999,1.)
        sl=[slice(None)]*3; ax=0 if d[0] else(1 if d[1] else 2); sl[ax]=slice(0,q.shape[ax]-1)
        e2+=float(J*(-torch.log(0.5*(1+dot)))[tuple(sl)].sum())
    rho=rho_topo(_cells(q.to(torch.float64)))
    return e2, float(kappa*((_INV12*rho)**2).sum()), float(m*(1-q[...,0]).sum())

def core_radius_fwhm(q):
    rho=rho_topo(_cells(q.to(torch.float64)))
    e=torch.abs(_INV12*rho)
    en=e.detach().cpu().numpy() if torch.is_tensor(e) else np.asarray(e)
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
    ap.add_argument("--selftest",action="store_true")   # chaos-free static cross-backend check
    a=ap.parse_args()
    p=np.array([0.3,0.4,0.5,0.7071]); p/=np.linalg.norm(p)
    mode="RATTLE+revert(production)" if a.revert else "plain-VV(NO-REVERT control)"
    torch.manual_seed(a.seed)                            # (dynamics are deterministic; kept for form)
    F32=torch.float32
    if a.selftest:
        q=hedgehog(a.N,a.R,dtype=F32)
        H=force(q,a.J,a.kappa,a.m)
        out=dict(engine="torch",dev=str(_DEV),N=a.N,B0=int(round(degree(q,p))),
                 E0=potential_E(q,a.J,a.kappa,a.m),force_max=float(torch.abs(H).max()),
                 force_sumsq=float((H*H).sum()),min_jac=min_jacobian(q))
        print("SELFTEST "+json.dumps(out)); return
    series=[]; t_unwind=None
    outj_series=(a.tag or "u1")+"_series.jsonl"
    print("U1-TORCH: dev=%s N=%d dt=%g mode=%s fp32-dyn/fp64-topo"%(str(_DEV),a.N,a.dt,mode),flush=True)
    q=hedgehog(a.N,a.R,dtype=F32)
    thresh=0.05*float(torch.abs(tet_dets_fast(q)[0]).max())
    B0=int(round(degree(q,p)))
    print("B0=%+d E0=%.3f"%(B0,potential_E(q,a.J,a.kappa,a.m)),flush=True)
    for s in range(a.relax):
        db=tet_dets_fast(q); H=tangent(force(q,a.J,a.kappa,a.m),q)
        qn=q+a.eta*H; qn=qn/torch.linalg.norm(qn,dim=-1,keepdim=True)
        rev=flip_mask(db,tet_dets_fast(qn),thresh,a.N); q=torch.where(rev[...,None],q,qn)
    Bs=int(round(degree(q,p))); print("relaxed: B=%+d"%Bs,flush=True)
    v=torch.zeros_like(q); E0=potential_E(q,a.J,a.kappa,a.m)+0.5*a.I*float((v*v).sum())
    nrev=0; Bcont0=degree(q,p); dBmax=0.0; minjac=min_jacobian(q); inverted_at=None
    dt32=a.dt; half=0.5*a.dt
    t0=time.time()
    for s in range(a.steps):
        acc=tangent(force(q,a.J,a.kappa,a.m),q)/a.I
        if a.revert:
            db=tet_dets_fast(q)
            v=project_B(v+half*acc,q); qn=q+dt32*v; qn=qn/torch.linalg.norm(qn,dim=-1,keepdim=True)
            rev=flip_mask(db,tet_dets_fast(qn),thresh,a.N); q=torch.where(rev[...,None],q,qn); v=tangent(torch.where(rev[...,None],torch.zeros_like(v),v),q)
            acc=tangent(force(q,a.J,a.kappa,a.m),q)/a.I; v=project_B(v+half*acc,q); nrev+=int(rev.sum())
        else:
            v=tangent(v+half*acc,q); qn=q+dt32*v; qn=qn/torch.linalg.norm(qn,dim=-1,keepdim=True); q=qn
            acc=tangent(force(q,a.J,a.kappa,a.m),q)/a.I; v=tangent(v+half*acc,q)
        if (s+1)%5==0 or s<5:
            mj=min_jacobian(q); minjac=min(minjac,mj)
            if inverted_at is None and mj<=0: inverted_at=s+1
        if (s+1)%a.diag_every==0 or s==a.steps-1:
            Bc=degree(q,p); dBmax=max(dBmax,abs(float(Bc)-Bcont0))
            Ee=potential_E(q,a.J,a.kappa,a.m)+0.5*a.I*float((v*v).sum())
            e2,e4,em=energy_parts(q,a.J,a.kappa,a.m); rc=core_radius_fwhm(q)
            series.append(dict(it=s+1,t=round((s+1)*a.dt,4),Bcont=float(Bc),dBmax=float(dBmax),
                               dE=float((Ee-E0)/abs(E0)),minjac=float(minjac),
                               R_core=rc,E2=e2,E4=e4))
            if t_unwind is None and abs(float(Bc)-B0)>0.5: t_unwind=(s+1)*a.dt
            open(outj_series,"w").write(chr(10).join(json.dumps(x) for x in series))
            print("  evolve %6d Bcont=%.4f dBmax=%.2e dE/E=%+.2e minjac=%.2e Rcore=%.1f (%.2f s/step)"%(
                s+1,float(Bc),dBmax,(Ee-E0)/abs(E0),minjac,rc,(time.time()-t0)/(s+1)),flush=True)
    Bf=int(round(degree(q,p))); Et=potential_E(q,a.J,a.kappa,a.m)+0.5*a.I*float((v*v).sum())
    res=dict(backend=("gpu" if _GPU else "cpu"),engine="torch_fp32dyn_fp64topo",N=a.N,dt=a.dt,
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
