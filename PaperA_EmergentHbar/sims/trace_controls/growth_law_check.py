"""
A2 sub-item (o3): the twin-trajectory GROWTH-LAW DISCRIMINATOR. The crude renormalized Lyapunov
probe reads ~0.08 even for the integrable chain (finite-window artifact: integrable separations grow
LINEARLY, chaos grows EXPONENTIALLY -- the log-ratio can't tell on short windows). Fix: evolve twin
trajectories WITHOUT renormalization and fit d(t) against both laws; the winning law is the honest
Lyapunov-axis label for the A2 threshold figure.
"""
import numpy as np
from trace_controls import rand_herm, force, fnorm

def growth(lam, T=150.0, dt=5e-3, B=4, Ns=32, M=16):
    Q=rand_herm(B,Ns,M,0.6/np.sqrt(M),7); P=rand_herm(B,Ns,M,0.6/np.sqrt(M),11)
    # thermalize briefly
    F=force(Q,1.0,lam,0.5,M)
    for it in range(int(50/dt)):
        P+=0.5*dt*F; Q+=dt*P; F=force(Q,1.0,lam,0.5,M); P+=0.5*dt*F
    Q2=Q+1e-8*rand_herm(B,Ns,M,1.0,99); P2=P.copy()
    F2=force(Q2,1.0,lam,0.5,M)
    ts=[]; ds=[]
    nst=int(T/dt)
    for it in range(nst):
        P+=0.5*dt*F; Q+=dt*P; F=force(Q,1.0,lam,0.5,M); P+=0.5*dt*F
        P2+=0.5*dt*F2; Q2+=dt*P2; F2=force(Q2,1.0,lam,0.5,M); P2+=0.5*dt*F2
        if it%200==0:
            ts.append((it+1)*dt); ds.append(float(fnorm(Q2-Q,axes=(-3,-2,-1)).mean()))
    ts=np.array(ts); ds=np.array(ds)
    # fit windows before saturation: keep d < 1e-3
    m=ds<1e-3
    tf,df=ts[m],ds[m]
    # exponential fit: ln d = ln d0 + lam_L t ; linear fit: d = d0 + c t
    r2 = lambda y,yh: 1-np.sum((y-yh)**2)/max(np.sum((y-np.mean(y))**2),1e-30)
    ce=np.polyfit(tf,np.log(df),1); r2e=r2(np.log(df),np.polyval(ce,tf))
    cl=np.polyfit(tf,df,1);        r2l=r2(df,np.polyval(cl,tf))
    return ce[0], r2e, r2l, tf[-1]

if __name__=="__main__":
    print("GROWTH-LAW DISCRIMINATOR (twin separation, no renormalization; window d<1e-3)\n")
    print(f"  {'lam':>5}{'lam_L(exp fit)':>16}{'R2 exp':>9}{'R2 lin':>9}{'law':>14}")
    for lam in (0.0, 0.5, 2.0, 6.0):
        lyap, r2e, r2l, tmax = growth(lam)
        law = "EXPONENTIAL" if r2e>r2l+0.01 else ("LINEAR" if r2l>r2e+0.01 else "ambiguous")
        print(f"  {lam:>5}{lyap:>16.4f}{r2e:>9.4f}{r2l:>9.4f}{law:>14}")
    print("\n  reading: integrable (lam=0) must fit LINEAR (true Lyapunov ~ 0);")
    print("  chaotic (lam=6) must fit EXPONENTIAL with lam_L consistent with the probe (~0.1).")
