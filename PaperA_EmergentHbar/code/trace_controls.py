"""
PAPER-A ITEM A2 -- THE NEGATIVE CONTROLS (o3 referee prescription: "show non-ergodic runs that fail,
prove the chaos/ergodicity threshold" -- answers the kill-shot objection 'equipartition is trivially
guaranteed').  Same matrix-chain Hamiltonian as the decisive run, at small scale, scanning the
quartic coupling lambda from INTEGRABLE (lambda=0, harmonic: time-averaged commutators must NOT
equipartition -- dev(t) plateaus high) through near-integrable to fully chaotic (lambda=6, the
decisive run's value: dev(t) ~ t^-1/2 descent).  For each lambda: the largest Lyapunov exponent
(twin-trajectory probe) and the dev(t) trail -> the threshold plot lambda vs (Lyapunov, equipartition
rate) = Paper-A Fig. 5 data.
RUN: python trace_controls.py --lam <value>   (one process per lambda; Machine-A, ~25 min each)
"""
import numpy as np, json, argparse, time

def rand_herm(B,Ns,M,scale,seed):
    rs=np.random.RandomState(seed)
    A=rs.normal(size=(B,Ns,M,M))+1j*rs.normal(size=(B,Ns,M,M))
    return (scale*(A+np.conj(np.transpose(A,(0,1,3,2))))/2).astype(np.complex64)

def force(Q,w2,lam,g,M):
    Q2=Q@Q
    return -(w2*Q+(4.0*lam/M)*(Q2@Q)+2*g*(2*Q-np.roll(Q,-1,1)-np.roll(Q,1,1)))

def comm(Q,P): return Q@P-P@Q
def fnorm(A,axes=(-2,-1)): return np.sqrt(np.sum(np.abs(A)**2,axis=axes))

def lyapunov(Q,P,w2,lam,g,M,dt,nst=4000):
    eps=1e-7
    Q2v=Q+eps*rand_herm(Q.shape[0],Q.shape[1],M,1.0,999); P2v=P.copy()
    d0=float(fnorm(Q2v-Q,axes=(-3,-2,-1)).mean())
    F1=force(Q,w2,lam,g,M); F2=force(Q2v,w2,lam,g,M)
    s=0.0; n=0
    for it in range(nst):
        P=P+0.5*dt*F1; Q=Q+dt*P; F1=force(Q,w2,lam,g,M); P=P+0.5*dt*F1
        P2v=P2v+0.5*dt*F2; Q2v=Q2v+dt*P2v; F2=force(Q2v,w2,lam,g,M); P2v=P2v+0.5*dt*F2
        if it%200==199:
            d=float(fnorm(Q2v-Q,axes=(-3,-2,-1)).mean())
            s+=np.log(d/d0); n+=1
            Q2v=Q+(Q2v-Q)*(d0/d); P2v=P+(P2v-P)*(d0/d)
    return s/(n*200*dt)

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--lam",type=float,required=True)
    lam=ap.parse_args().lam
    B,Ns,M=4,32,16; w2,g=1.0,0.5; dt=5e-3; tint=2000.0
    print(f"A2 CONTROL RUN lam={lam}  (B={B}, Ns={Ns}, M={M}, t={tint:g})",flush=True)
    Q=rand_herm(B,Ns,M,0.6/np.sqrt(M),7); P=rand_herm(B,Ns,M,0.6/np.sqrt(M),11)
    P0=rand_herm(B,1,M,2.0/np.sqrt(M),13); P[:,0:1]=P[:,0:1]+P0     # worst-case seed, as in the decisive run
    ly=lyapunov(Q.copy(),P.copy(),w2,lam,g,M,dt)
    print(f"  largest Lyapunov ~ {ly:.4f}",flush=True)
    nst=int(tint/dt)
    F=force(Q,w2,lam,g,M)
    csum=np.zeros_like(Q); navg=0
    herm=lambda A:(A+np.conj(np.swapaxes(A,-2,-1)))*0.5
    trail=[]
    t0=time.time()
    for it in range(nst):
        P+=0.5*dt*F; Q+=dt*P; F=force(Q,w2,lam,g,M); P+=0.5*dt*F
        if it%50==0: Q=herm(Q); P=herm(P); F=force(Q,w2,lam,g,M)
        if it%25==0: csum+=comm(Q,P); navg+=1
        if it%(nst//10)==(nst//10)-1:
            cavg=csum/navg; tgt=cavg.sum(axis=1,keepdims=True)/Ns
            dev=fnorm(cavg-tgt)/np.maximum(fnorm(tgt),1e-30)
            tnow=(it+1)*dt
            trail.append((tnow,float(dev.mean()),float(dev.max())))
            print(f"  t={tnow:7.0f}: dev mean={dev.mean():.3f} worst={dev.max():.3f}  dev*sqrt(t)={dev.mean()*np.sqrt(tnow):.1f}  ({(it+1)/(time.time()-t0):,.0f} st/s)",flush=True)
    # verdict per-run: equipartitioning if dev*sqrt(t) ~ const (descent) vs plateau (dev ~ const)
    d1=trail[len(trail)//2][1]; d2=trail[-1][1]; t1=trail[len(trail)//2][0]; t2=trail[-1][0]
    slope=np.log(d2/d1)/np.log(t2/t1)
    json.dump({"lam":lam,"lyapunov":ly,"trail":trail,"late_slope":slope},
              open(f"a2_control_lam{lam:g}.json","w"),indent=1)
    print(f"\n  late-time dev slope = {slope:+.3f}  (equipartitioning ~ -0.5; frozen/integrable ~ 0)",flush=True)
    print(f"A2 RESULT lam={lam}: Lyapunov={ly:.4f}, slope={slope:+.3f} -> "
          f"{'EQUIPARTITIONS' if slope<-0.3 else 'FAILS to equipartition (control works)'}",flush=True)
