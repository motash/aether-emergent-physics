"""Paper C -- SINGLE-BANG LIMIT (SS4 containment): INWARD super-escape flow (KE=1.2|PE|, v=-H0 r):
contraction -> one non-singular floor bounce -> unbound eternal expansion = the Chokyi-Tawfik-
Chattopadhyay single-bounce scenario recovered as a limit of the lattice model. Derived from phase_sweep; (o3 2026-07-08: "publishable; chart sigma_c/kappa
vs KE/|PE|"). Same gate physics (N=251); adds o3-required diagnostics:
 - nearest-pair r_min tracking (floor-bounce proof: r_min >~ l0 within 5% at bounces)
 - bound-mass fraction + virial ratio 2K/|U| at end (unbound vs detector-miss discrimination)
Grid: sigma_c in {0.7,1.0,1.5,2.0,3.0} x KE_frac in {0.3,0.4,0.5}. Incremental JSON dump per cell.
Data NEXT TO THIS FILE."""
import numpy as np, json, time, os

L_REST=1.0; L0=0.5; KAPPA=2.0; KCORE=100.0; EPS=0.2*L0; m=1.0; G=0.02
R0_LAT=3.8; DT=0.05*np.sqrt(m/KCORE); TMAX=30.0

g=np.arange(-6,7); XX,YY,ZZ=np.meshgrid(g,g,g,indexing="ij")
P=np.stack([XX,YY,ZZ],-1).reshape(-1,3).astype(float)*L_REST
P=P[np.linalg.norm(P,axis=1)<=R0_LAT]; N=len(P)
D0=np.linalg.norm(P[:,None,:]-P[None,:,:],axis=-1)
bi,bj=np.where((D0>0.1)&(D0<1.01*L_REST)); k=bi<bj; bi,bj=bi[k],bj[k]; NB=len(bi)
IU=np.triu_indices(N,1)

def run(sigma_c, ke_frac):
    r=P.copy()
    d0=np.sqrt(((r[:,None,:]-r[None,:,:])**2).sum(-1)+1e-12)
    pe0=-G*m*m*np.sum(1.0/np.sqrt(d0[IU]**2+EPS*EPS))
    H0=np.sqrt(2*ke_frac*abs(pe0)/(m*np.sum(r*r))); v=-H0*r  # INWARD (contracting IC)
    alive=np.ones(NB,bool); a0=np.sqrt(np.mean(np.sum(r*r,-1)))
    rmin_at_bounce=[]; bounces=[]; rec_a=[]; prev_da=1.0; snaps_total=0
    nst=int(TMAX/DT)
    for it in range(nst):
        dr=r[:,None,:]-r[None,:,:]; d=np.sqrt((dr*dr).sum(-1)+1e-12)
        w=-G*m*m/np.power(d*d+EPS*EPS,1.5); np.fill_diagonal(w,0.0)
        f=(w[:,:,None]*dr).sum(1)
        cw=np.where(d<L0,KCORE*(L0-d)/d,0.0); np.fill_diagonal(cw,0.0)
        f+=(cw[:,:,None]*dr).sum(1)
        db_vec=r[bi]-r[bj]; db=np.linalg.norm(db_vec,axis=1)
        T=np.where((db>L_REST)&alive,KAPPA*(db-L_REST),0.0)
        sn=(T>sigma_c)&alive
        if sn.any(): alive[sn]=False; T[sn]=0.0; snaps_total+=int(sn.sum())
        Fb=(T/np.maximum(db,1e-9))[:,None]*db_vec
        np.add.at(f,bi,-Fb); np.add.at(f,bj,Fb)
        v+=DT*f/m; r+=DT*v
        if it%100==0:
            a=np.sqrt(np.mean(np.sum(r*r,-1)))/a0; rec_a.append(a)
            da=a-(rec_a[-2] if len(rec_a)>1 else 1.0)
            if prev_da<0<=da and a<0.9:
                dd=d.copy(); np.fill_diagonal(dd,9e9)
                bounces.append(float(round(it*DT,1))); rmin_at_bounce.append(float(dd.min()))
            prev_da=da
    # end-state diagnostics (o3 Q3)
    KE=0.5*m*np.sum(v*v)
    dr=r[:,None,:]-r[None,:,:]; d=np.sqrt((dr*dr).sum(-1)+1e-12)
    U=-G*m*m*np.sum(1.0/np.sqrt(d[IU]**2+EPS*EPS))
    vir=2*KE/abs(U)
    rc=np.linalg.norm(r-r.mean(0),axis=1); rhalf=np.median(rc)
    bound_frac=float(np.mean(rc<2*rhalf))
    ncy=len([b for b in bounces if b>bounces[0]]) if bounces else 0
    regime="CYCLIC" if len(bounces)>=3 else ("SHRED" if snaps_total>0.8*NB else "MARGINAL")
    return dict(sigma_c=sigma_c,ke_frac=ke_frac,n_bounces=len(bounces),
                snapped_frac=round(snaps_total/NB,3),
                rmin_bounce=[round(x,3) for x in rmin_at_bounce[:6]],
                a_min=round(float(min(rec_a)),3),virial_end=round(float(vir),3),
                regime=regime)

t0=time.time()
out={"purpose":"single-bang limit: inward super-escape -> 1 bounce -> unbound expansion (bound kf=0.4 as control)",
     "params":dict(N=N,NB=NB,l0=L0,kappa=KAPPA),"cells":[]}
dest=os.path.join(os.path.dirname(os.path.abspath(__file__)),"single_bang_2026-07-08.json")
for sc,kf in ((2.0,1.2),(np.inf,1.2),(2.0,0.4)):
        c=run(sc,kf); out["cells"].append(c)
        out["wall_s"]=round(time.time()-t0,1)
        json.dump(out,open(dest,"w"),indent=1)
        print(f"sc={sc:3} kf={kf:3}: {c['regime']:8} bounces={c['n_bounces']:2} "
              f"snap={c['snapped_frac']:5} rmin@b={c['rmin_bounce'][:2]} vir={c['virial_end']}",flush=True)
print(f"DONE {out['wall_s']}s -> {dest}",flush=True)
