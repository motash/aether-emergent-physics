"""
P6 -- CLASSICAL WAVE TUNNELING (o3 RUN-NOW top pick, 2026-07-02; Machine-A <10 min).
THE demystification entry: "quantum tunneling" is, at its wave core, ordinary evanescent
transmission -- a classical wave crossing a classically-forbidden region.  The time-independent
Schrodinger equation and the Helmholtz equation are THE SAME EQUATION; a barrier where
epsilon(w) < 0 (here: a collisionless-plasma region with w < w_p, the 1D analog of frustrated
total internal reflection) makes k imaginary, the wave decays as e^{-kappa x}, and a finite
barrier transmits T ~ e^{-2 kappa d}.  What the medium does NOT supply is the QUANTUM part
(single-particle detection, Born statistics) -- conceded at the QM wall.  The WAVE part is
classical and exact.

SIM: 1D staggered Yee (the Fizeau instrument core: sponges, quadrature probes, baseline gate).
Barrier = collisionless plasma slab (dJ/dt = w_p^2 E  =>  eps(w) = 1 - w_p^2/w^2 < 0 for w < w_p),
widths d = {20,30,40,60} cells (0.3-1.0 lambda).  Measure steady-state transmitted amplitude vs a
barrier-free reference run -> T(d).
PASS (o3): |T_sim/T_pred - 1| < 5% per width (T_pred = exact transfer matrix)  AND  the ln T vs d
slope = -2 kappa within 5%.
"""
import numpy as np

C   = 1.0
DX  = 1.0
DT  = 0.5
NX  = 4000
SRC = 600
PRB = 3400
WP  = 0.15          # plasma (cutoff) frequency of the barrier medium
W   = 0.10          # drive frequency < WP  =>  evanescent barrier
X0  = 2000          # barrier left edge
SPN = 300           # end sponges
NST = 9000

def run(d_cells):
    """steady-state quadrature amplitude at PRB with a plasma barrier of width d_cells (0 = reference)."""
    E=np.zeros(NX); B=np.zeros(NX); J=np.zeros(NX)
    bar=np.zeros(NX,bool)
    if d_cells: bar[X0:X0+d_cells]=True
    sp=np.ones(NX)
    r=np.arange(SPN)/SPN
    sp[:SPN]=1-0.05*(1-r)**2; sp[-SPN:]=1-0.05*r**2
    cs=sn=0.0; nsamp=0
    per=2*np.pi/W
    t=0.0
    for it in range(NST):
        t+=DT
        B[:-1]+=DT*(E[1:]-E[:-1])/DX; B[-1]+=DT*(E[0]-E[-1])/DX          # dtB=+dxE
        J[bar]+=DT*(WP*WP)*E[bar]                                          # plasma current (eps=1-wp^2/w^2)
        E[1:]+=DT*((B[1:]-B[:-1])/DX-J[1:]); E[0]+=DT*((B[0]-B[-1])/DX-J[0])
        ramp=min(t/(6*per),1.0)
        E[SRC]+=DT*np.sin(W*t)*ramp
        E*=sp; B*=sp
        if it>=NST-int(10*per/DT):                                          # quadrature over last 10 periods
            cs+=E[PRB]*np.cos(W*t); sn+=E[PRB]*np.sin(W*t); nsamp+=1
    return 2.0*np.hypot(cs,sn)/nsamp

def T_pred(d):
    """exact transfer-matrix transmission through a uniform eps=1-wp^2/w^2 slab of width d."""
    k1=W/C
    eps=1-(WP/W)**2
    k2=np.emath.sqrt(eps)*W/C            # imaginary below cutoff
    L=d*DX
    c2,s2=np.cos(k2*L),np.sin(k2*L)
    t=2j*k1*k2*np.exp(-1j*k1*L)/(2j*k1*k2*c2+(k1*k1+k2*k2)*s2)
    return float(np.abs(t)**2)

if __name__=="__main__":
    kappa=np.sqrt(WP*WP-W*W)/C
    lam=2*np.pi/W
    print("CLASSICAL WAVE TUNNELING -- evanescent barrier (1D frustrated-TIR analog)")
    print(f"  w={W}, w_p={WP} => kappa={kappa:.4f}; lambda={lam:.1f} cells; barrier widths 0.3-1.0 lambda\n")
    A0=run(0)
    print(f"  baseline (no barrier): probe amplitude {A0:.4e}  [reference]")
    ds=[20,30,40,60]
    Ts=[]; Tps=[]
    for d in ds:
        A=run(d); T=(A/A0)**2; Tp=T_pred(d); Ts.append(T); Tps.append(Tp)
        print(f"  d={d:>3} ({d/lam:.2f} lambda):  T_sim={T:.3e}  T_pred={Tp:.3e}  ratio={T/Tp:.3f}")
    # exponential-tail slope check: ln T vs d -> -2 kappa
    sl=np.polyfit(np.array(ds,float)*DX,np.log(Ts),1)[0]
    print(f"\n  ln T slope = {sl:.4f}  vs -2*kappa = {-2*kappa:.4f}   (ratio {sl/(-2*kappa):.3f})")
    ok_amp=all(abs(t/tp-1)<0.05 for t,tp in zip(Ts,Tps))
    ok_slope=abs(sl/(-2*kappa)-1)<0.05
    print("\n"+"="*80)
    if ok_amp and ok_slope:
        print("VERDICT: PASS -- the medium TUNNELS: classical evanescent transmission matches the exact")
        print("transfer matrix, with the e^(-2 kappa d) tail. The WAVE core of 'quantum tunneling' is")
        print("ordinary medium physics (Helmholtz = time-independent Schrodinger); only the quantum")
        print("detection statistics remain at the QM wall.")
    else:
        print(f"VERDICT: FAIL (amp_ok={ok_amp}, slope_ok={ok_slope}) -- check sponges/steady-state/floor")
