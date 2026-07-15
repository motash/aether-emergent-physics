"""
QUEUED (o3: ~10h CPU / ~1h DGX at full size) -- HALF-WAVE DIPOLE RADIATION RESISTANCE (frontier Fe).
The antenna check: a center-fed lambda/2 wire driven by AC radiates with input resistance
R_rad ~ 73.1 ohm -- which in medium terms is a GEOMETRY-DERIVED FRACTION of the medium's transverse
wave impedance:  R_rad / Z0 = 0.194  (Z0 = sqrt(mu0/eps0) = 377 ohm = the substrate impedance, see
FRONTIER_NOTES Fc).  The unit-free target here is the RATIO -- pure derivable structure.
SIM: 3D Yee FDTD, thin-wire PEC dipole of length lambda/2 along z, driven at a 1-cell feed gap with a
CW ramp; measure (a) radiated power P through a far shell (transient window, before box reflections),
(b) feed current I0 via an Ampere loop around the feed; R_rad = 2P/I0^2; compare R_rad/Z0 to 0.194.
MODES: --mode smoke (128^3, Machine-A, code check ~10-20 min), --mode full (256^3+, Machine-B/DGX).
RUN (DGX, after current jobs): ~/tracedyn/venv/bin/python -u antenna_dipole_queued.py --mode full
"""
import numpy as np, json, os, time, argparse

def run(N, lam, ncyc=8, wfac=1.0):
    dx=1.0; dt=0.5; c=1.0; Z0=1.0
    L=int(round(lam/2)); c0=N//2
    w=wfac*2*np.pi/lam
    Ex=np.zeros((N,N,N),np.float32);Ey=np.zeros_like(Ex);Ez=np.zeros_like(Ex)
    Bx=np.zeros_like(Ex);By=np.zeros_like(Ex);Bz=np.zeros_like(Ex)
    zlo,zhi=c0-L//2,c0+L//2
    wire=np.zeros((N,N,N),bool); wire[c0,c0,zlo:zhi+1]=True; wire[c0,c0,c0]=False   # PEC wire minus feed gap
    # shell + geometry for flux
    xs=np.arange(N)-c0
    X,Y,Z=np.meshgrid(xs,xs,xs,indexing='ij'); R=np.sqrt(X*X+Y*Y+Z*Z)
    rsh=min(0.35*N, c0-6); shell=np.abs(R-rsh)<1.0; nsh=shell.sum()
    rh=[np.where(R>0,A/np.maximum(R,1e-9),0) for A in (X,Y,Z)]
    area=4*np.pi*rsh*rsh
    t_arr=rsh; t_ref=(N/2)+(N/2-rsh)
    nst=int(t_ref/dt)-2
    fluxes=[]; feeds=[]
    for it in range(nst):
        t=it*dt
        Bx+=-dt*((np.roll(Ez,-1,1)-Ez)-(np.roll(Ey,-1,2)-Ey))
        By+=-dt*((np.roll(Ex,-1,2)-Ex)-(np.roll(Ez,-1,0)-Ez))
        Bz+=-dt*((np.roll(Ey,-1,0)-Ey)-(np.roll(Ex,-1,1)-Ex))
        Ex+=dt*((Bz-np.roll(Bz,1,1))-(By-np.roll(By,1,2)))
        Ey+=dt*((Bx-np.roll(Bx,1,2))-(Bz-np.roll(Bz,1,0)))
        Ez+=dt*((By-np.roll(By,1,0))-(Bx-np.roll(Bx,1,1)))
        Ez[wire]=0.0                                        # PEC wire
        ramp=min(t/(2*lam),1.0)
        Ez[c0,c0,c0]-=dt*ramp*np.sin(w*t)                   # feed-gap drive
        if t>t_arr+2:
            Sx=Ey*Bz-Ez*By;Sy=Ez*Bx-Ex*Bz;Sz=Ex*By-Ey*Bx
            fluxes.append(float(np.sum((Sx*rh[0]+Sy*rh[1]+Sz*rh[2])[shell]))/nsh*area)
            # standard FDTD antenna-impedance method: gap VOLTAGE + feed CURRENT time series
            kz=c0+1
            I=( Bx[c0,c0-1,kz]-Bx[c0,c0,kz] + By[c0,c0,kz]-By[c0-1,c0,kz] )
            V=-Ez[c0,c0,c0]*dx                              # gap voltage (1-cell gap)
            feeds.append((t,float(V),float(I)))
    P=np.mean(fluxes)
    arr=np.array(feeds); ts,Vs,Is=arr[:,0],arr[:,1],arr[:,2]
    def quad(y):                                            # complex amplitude at drive frequency
        return complex(np.sum(y*np.cos(w*ts)),-np.sum(y*np.sin(w*ts)))*2/len(ts)
    Zin=quad(Vs)/quad(Is)
    return P,abs(quad(Is)),float(np.real(Zin)),float(np.imag(Zin))

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--mode",choices=["smoke","full"],default="smoke")
    a=ap.parse_args()
    N,lam=(128,24) if a.mode=="smoke" else (288,48)
    facs=(1.0,) if a.mode=="smoke" else (0.88,0.94,1.0,1.06)      # full: sweep to the resonance (Im Z ~ 0)
    print(f"HALF-WAVE DIPOLE R_rad mode={a.mode} N={N}^3 lambda={lam} (target R_rad/Z0=0.194 = 73 ohm at resonance)",flush=True)
    t0=time.time(); best=None
    for f in facs:
        P,I0,R,Xr=run(N,lam,wfac=f)
        print(f"  wfac={f:.2f}:  Z_in = {R:.3f} {'+' if Xr>=0 else '-'} {abs(Xr):.3f}i  (Z0 units)   ({time.time()-t0:,.0f}s)",flush=True)
        if best is None or abs(Xr)<abs(best[3]): best=(f,P,R,Xr)
    ratio=best[2]
    print(f"\n  at resonance-nearest point (wfac={best[0]:.2f}, X={best[3]:+.3f}): R_rad/Z0 = {ratio:.3f} vs 0.194",flush=True)
    ok=abs(ratio-0.194)<0.05
    print(f"VERDICT: {'PASS -- the 73-ohm antenna resistance = a geometric fraction of the MEDIUM impedance Z0' if ok else ('smoke = plumbing check only (single freq, coarse grid); run --mode full for the resonance sweep' if a.mode=='smoke' else 'off-target at resonance -- refine wire model')}",flush=True)
    os.makedirs("antenna_out",exist_ok=True)
    json.dump({"mode":a.mode,"N":N,"lam":lam,"Rrad_over_Z0":ratio,"X_at_best":best[3],"wfac":best[0]},open(f"antenna_out/results_{a.mode}.json","w"),indent=1)
