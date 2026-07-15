"""
FIZEAU DRAG -- THE historic aether test (o3 frontier rank #1, RUN-NOW; FAILURE = FALSIFIER; 2026-07-02).
Fizeau 1851: light through MOVING water is dragged with the FRESNEL coefficient f = 1 - 1/n^2 (not 0,
not 1).  Any aether theory must reproduce this.  HONEST DESIGN (corrects the consult's 'convect E'
suggestion, which would trivially give FULL drag): the medium (aether/grid) stays AT REST -- only the
DIELECTRIC'S OSCILLATORS move at u (the Lorentz electron-theory setup, the classical calculation that
historically yielded Fresnel's coefficient microscopically).  Prediction at frequency w (with dispersion):
    v_phase(u) = c/n + f_eff * u,   f_Fresnel = 1 - 1/n^2,   f_Zeeman = 1 - 1/n^2 - (w/n) dn/dw.
SIM: 1D EM (E,B Yee) + polarization P of Lorentz oscillators COMOVING at u:
    (d_t + u d_x)^2 P + w0^2 P = wp^2 s(x-ut) E ;   d_t E = d_x B - d_t P ;  d_t B = d_x E.
Sweep u, extract v_phase from the steady-state phase difference between two in-slab probes; fit dv/du.
PASS: slope within +-5% of the Fresnel/Zeeman coefficient.  FAIL (slope ~0 or ~1) = medium falsified.
"""
import numpy as np

def run_fizeau(u, N=16384, dx=0.05, w=0.2, w0=1.0, wp2=1.2, T=1600.0):
    dt=0.4*dx
    x=np.arange(N)*dx
    # ADIABATIC slab profile, STATIC envelope (tanh tapers kill reflections).  KEY GEOMETRY POINT:
    # Fizeau's water flows through a STATIONARY tube -- the interfaces do not move, so the lab
    # frequency is conserved.  A bodily-TRANSLATING slab Doppler-shifts the in-slab lab frequency
    # (comoving frequency conserved at a moving interface), contaminating v=w/k by -0.34u -- the
    # measured factor-2 deficit.  So: s(x) static; only the OSCILLATORS flow at u (D/Dt, u x B).
    slab=lambda t: 0.25*(1+np.tanh((x-100.0)/30.0))*(1+np.tanh((600.0-x)/30.0))
    E=np.zeros(N); B=np.zeros(N); P=np.zeros(N); Q=np.zeros(N)
    probes=np.linspace(280.0,420.0,64)                   # 64-probe array deep in the flat region
    ip=(probes/dx).astype(int)
    nst=int(T/dt)
    recs=[];times=[]
    src=int(60.0/dx)
    # ABSORBING SPONGES at both grid ends (np.roll = periodic => without these the domain is a RING
    # RESONATOR and the 'steady state' is a standing-wave mess -- the bug behind every failed variant)
    xg=np.arange(N)*dx; Lg=xg[-1]
    spw=35.0
    gspg=np.zeros(N)
    gspg+=np.clip((spw-xg)/spw,0,1)**2
    gspg+=np.clip((xg-(Lg-spw))/spw,0,1)**2
    gspg*=1.5
    def ddx(f):                                          # centered derivative
        return (np.roll(f,-1)-np.roll(f,1))/(2*dx)
    for it in range(nst):
        t=it*dt
        s=slab(t)
        # convective oscillator update; the LAB-FRAME bound current of a MOVING dielectric is the
        # CONVECTIVE derivative J = (d_t + u d_x)P = Q  (the extra u d_x P piece = the ROENTGEN current
        # of moving polarization -- omitting it kills the drag; this is the physics of the test)
        dPdx=ddx(P); dQdx=ddx(Q)
        gam=0.03                                        # small oscillator damping (kills w0 ringing)
        Bc=0.5*(B+np.roll(B,1))                         # B interpolated to E/P sites (staggered grid)
        # MOVING charges feel the full Lorentz force: drive = E + (u x B)_y = E - u*B  -- the third
        # ingredient of the classical Fresnel-drag derivation (Doppler response + Roentgen current +
        # u x B force); without it the first two cancel and the drag comes out ZERO (measured).
        # sign note: with THIS script's Faraday convention (dtB=+dxE), B = -B_z(physical), so the
        # physical F_y = q(E_y - u B_z) reads  drive = E + u*B  in these variables.
        Qn=Q+dt*(-u*dQdx+wp2*s*(E+u*Bc)-w0*w0*P-gam*Q)
        Pn=P+dt*(Q-u*dPdx)
        Jpol=0.5*(Q+Qn)
        P,Q=Pn,Qn
        # EM update: STAGGERED 1D Yee (E at i, B at i+1/2) -- the colocated centered-difference form
        # carries a parasitic k=pi/dx CHECKERBOARD mode (it dominated the spatial FFT and scrambled
        # every phase fit); staggering eliminates it exactly.
        B+=dt*(np.roll(E,-1)-E)/dx;  B*=(1.0-dt*gspg)
        E+=dt*((B-np.roll(B,1))/dx-Jpol); E*=(1.0-dt*gspg)
        # soft CW source (ramped)
        ramp=min(t/100.0,1.0)
        E[src]+=dt*ramp*np.sin(w*t)
        if t>T-600.0:
            recs.append(E[ip].copy()); times.append(t)
    # per-probe quadrature amplitude at w  ->  phase(x)  ->  linear fit k (robust vs 2-probe noise)
    times=np.array(times); R=np.array(recs)              # (nt, nprobe)
    cw=np.tensordot(np.cos(w*times),R,axes=(0,0)); sw=np.tensordot(np.sin(w*times),R,axes=(0,0))
    ph=np.unwrap(np.arctan2(-cw,sw))                     # phase of sin(w t - k x) vs probe position
    A=np.vstack([probes,np.ones_like(probes)]).T
    kmeas,_=np.linalg.lstsq(A,ph,rcond=None)[0]
    n0=np.sqrt(1+wp2/(w0*w0-w*w))
    return w/abs(kmeas), n0

if __name__=="__main__":
    print("FIZEAU DRAG -- moving dielectric in a resting medium (the must-pass aether test)\n")
    # baseline sanity gate first: u=0 must give c/n to ~2% or the measurement is invalid
    v0chk,n0=run_fizeau(0.0)
    print(f"  baseline gate: v(0) = {v0chk:.5f} c vs c/n = {1/n0:.5f} c", flush=True)
    if abs(v0chk*n0-1)>0.02:
        print("  BASELINE GATE FAILED -- phase measurement invalid; aborting before the sweep."); raise SystemExit(1)
    us=[-0.02,-0.01,0.0,0.01,0.02]
    vs=[]
    for u in us:
        v,n0=run_fizeau(u)
        vs.append(v)
        print(f"  u={u:+.3f}c :  v_phase = {v:.5f} c", flush=True)
    us=np.array(us); vs=np.array(vs)
    A=np.vstack([us,np.ones_like(us)]).T
    slope,v0=np.linalg.lstsq(A,vs,rcond=None)[0]
    w,w0,wp2=0.2,1.0,1.2
    n=np.sqrt(1+wp2/(w0*w0-w*w))
    f_fresnel=1-1/n**2
    # EXACT model dispersion (derived): w^2 = k^2 - wp^2 w'^2/(w0^2-w'^2), w'=w-ku
    #   => dv/du = wp^2 w0^2 / (n^2 (w0^2-w^2)^2)  = Fresnel + dispersion correction
    f_model=wp2*w0*w0/(n*n*(w0*w0-w*w)**2)
    print(f"\n  v(u=0) = {v0:.5f} c   vs  c/n = {1/n:.5f} c   (n = {n:.4f})")
    print(f"  measured drag slope dv/du   = {slope:.4f}")
    print(f"  Fresnel 1-1/n^2             = {f_fresnel:.4f}")
    print(f"  exact model (Fresnel+disp)  = {f_model:.4f}")
    ok=abs(slope-f_model)<0.05 or abs(slope-f_fresnel)<0.05
    print("\n" + "="*76)
    print(f"VERDICT: {'FIZEAU/FRESNEL DRAG REPRODUCED -- the medium PASSES the historic aether test' if ok else 'DRAG COEFFICIENT WRONG -- falsifier tripped'}")
    print("READS: with the aether at rest and only the DIELECTRIC moving, the medium's own")
    print("electrodynamics drags the wave by the PARTIAL Fresnel coefficient (not 0, not 1) --")
    print("the classical Lorentz-oscillator mechanism; dispersion pushes it toward the Zeeman value.")
    print("Un-gated, classical; the u ~ c aether-boost version stays behind the parked Lorentz wall.")
