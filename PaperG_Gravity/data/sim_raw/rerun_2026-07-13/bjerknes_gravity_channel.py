"""
Ne -- THE BJERKNES GRAVITY CHANNEL (o3: the ONE surviving classical route to Newton; 2026-07-03).
User's mechanism ("two solitons + density concentration -> medium tension -> attraction") adjudicated:
STATIC versions are a RIGOROUS NO-GO (momentum conservation: internal defects are force dipoles, no
monopole source => no static elastic 1/r; anharmonicity gives 1/r^3 [L&L theorem]; rubber sheet is
2D-only; even our constraint-sector pressure sees no net volume source).  The DYNAMICAL version
SURVIVES: two PULSATING inclusions in a compressible medium feel the secondary BJERKNES force
        F = rho * <Vdot1 * Vdot2> / (4 pi r^2)         (attractive in phase, repulsive anti-phase)
-- a genuine classical inverse-square law whose prefactor is built from MEDIUM PARAMETERS.
IF solitons universally pulsate at one locked internal frequency, this is Newton-SHAPED with
G_eff = f(rho, c_s, ...).  HONEST FLAGS (o3): universality requires the single locked frequency
(different masses -> different omega -> the average dies); and even a measured G_eff would prove a
medium-parameter origin of 1/r^2 attraction, NOT yet gravity (EP/universality/light-bending open).

SIM (o3 design, Machine-A): 3D compressible-medium FDTD (linear acoustics: rho=1, c=1), breathing
monopole sources at frequency w0 (lambda >> r: near-field Bjerknes regime).  INSTRUMENT: phasor
superposition -- run each source ALONE (by translation symmetry: ONE centered run), store complex
field phasors P(x), U(x); the interaction force = the CROSS radiation-stress integral over a box
around source 2, built from the two shifted phasor fields.  Self-field terms cancel EXACTLY (they
are the two single-source stresses, subtracted by construction) -- no near-field swamping.
PASS (o3): F ~ 1/r^2 (fit slope -2 +- 0.1), prefactor = rho<Vdot1 Vdot2>/4pi within ~10%,
composition-independent (point-ish vs smeared source at fixed Vdot -> same F), attraction in phase.
"""
import numpy as np, argparse

_ap=argparse.ArgumentParser()
_ap.add_argument("--mode",choices=["pilot","full","boxcheck"],default="pilot")
_MODE=_ap.parse_args().mode
if _MODE=="boxcheck": _MODE="pilot"; _BOXCHECK=True     # o3 (ii) cross-check: double BOXH, ratio must move toward 1
else: _BOXCHECK=False
# full (Machine-B, o3 (ii): "without a <=2% prefactor you have proved only the slope, not the constant"):
# 192^3, deeper sponge (28 cells), longer averaging -> prefactor target ~2%.
N      = 96 if _MODE=="pilot" else 192
DX     = 1.0
DT     = 0.4
C      = 1.0
RHO    = 1.0
W0     = 2*np.pi/80.0          # lambda = 80: kr = 0.47..1.26 over SEPS (near-Newton window at small r)
Q      = 1.0                    # volume-rate amplitude: Vdot(t) = Q*cos(w0 t)
SPN    = 14 if _MODE=="pilot" else 28
NSTEP  = 3000 if _MODE=="pilot" else 5200
AVG_P  = 8 if _MODE=="pilot" else 16    # average over the last AVG_P periods
SEPS   = [6, 8, 10, 12, 16] if _MODE=="pilot" else [8, 10, 12, 16, 20, 26]
BOXH   = 5                      # half-width of the force-integration box (must CONTAIN the source smear)
# v2 (first run smoke-caught two INSTRUMENT errors, not physics):
#  (1) the benchmark must be the EXACT retarded two-monopole force F(r) = (rho Q^2/8pi)[cos(kr)/r^2 + k sin(kr)/r]
#      (attraction positive); the kr->0 limit IS Newton. First run used kr=1.3-2.8 with the kr=0 formula --
#      yet its r=18 point matched the exact formula to 4% INCLUDING the sign flip (-0.072 vs -0.075):
#      the instrument was exact, the benchmark was wrong.
#  (2) the integration box must fully contain the source smear (BOXH=3 leaked the sigma=2 source -> 0.62).

def run_source(sigma):
    """single breathing source at the grid center; returns complex phasors P(x), U(x) (3 comps)."""
    p  = np.zeros((N,N,N), np.float32)
    ux = np.zeros_like(p); uy = np.zeros_like(p); uz = np.zeros_like(p)
    # smeared monopole profile, normalized: sum(src)=1 per unit injected volume-rate
    g = np.arange(N)-N//2
    X,Y,Z = np.meshgrid(g,g,g,indexing="ij")
    src = np.exp(-(X**2+Y**2+Z**2)/(2*sigma**2)).astype(np.float32)
    src/=src.sum()
    sp = np.ones(N, np.float32)
    r = np.arange(SPN)/SPN
    sp[:SPN]=1-0.06*(1-r)**2; sp[-SPN:]=1-0.06*r**2
    SPG = np.minimum.reduce(np.meshgrid(sp,sp,sp,indexing="ij"))
    per = 2*np.pi/W0
    n_avg = int(AVG_P*per/DT)
    pc=np.zeros_like(p); ps=np.zeros_like(p)
    uxc=np.zeros_like(p); uxs=np.zeros_like(p)
    uyc=np.zeros_like(p); uys=np.zeros_like(p)
    uzc=np.zeros_like(p); uzs=np.zeros_like(p)
    nsamp=0; t=0.0
    for it in range(NSTEP):
        t+=DT
        # velocity update (staggered forward differences)
        ux[:-1,:,:] -= DT/RHO*(p[1:,:,:]-p[:-1,:,:])/DX
        uy[:,:-1,:] -= DT/RHO*(p[:,1:,:]-p[:,:-1,:])/DX
        uz[:,:,:-1] -= DT/RHO*(p[:,:,1:]-p[:,:,:-1])/DX
        # pressure update + monopole injection  dp/dt = -rho c^2 (div u - q src)
        div = np.zeros_like(p)
        div[1:,:,:] += (ux[1:,:,:]-ux[:-1,:,:])/DX
        div[:,1:,:] += (uy[:,1:,:]-uy[:,:-1,:])/DX
        div[:,:,1:] += (uz[:,:,1:]-uz[:,:,:-1])/DX
        ramp = min(t/(6*per), 1.0)
        p += DT*RHO*C*C*(-div + Q*np.cos(W0*t)*ramp*src)
        p*=SPG; ux*=SPG; uy*=SPG; uz*=SPG
        if it >= NSTEP-n_avg:
            cw, sw = np.cos(W0*t), np.sin(W0*t)
            pc+=p*cw;  ps+=p*sw
            uxc+=ux*cw; uxs+=ux*sw
            uyc+=uy*cw; uys+=uy*sw
            uzc+=uz*cw; uzs+=uz*sw
            nsamp+=1
    f=2.0/nsamp
    P  = (pc -1j*ps )*f
    U  = np.stack([(uxc-1j*uxs)*f, (uyc-1j*uys)*f, (uzc-1j*uzs)*f])
    return P, U

def cross_force_x(P, U, r, boxh=None):
    """x-component of the time-averaged CROSS radiation-stress force on source 2 (at +r x_hat from
       source 1), from the single-source phasors by translation:  field1 = A(x), field2 = A(x - r).
       F_i = -oint T_ij dA_j with T_ij = rho<u1_i u2_j + u2_i u1_j> + delta_ij(<p1 p2>/(rho c^2) - rho<u1.u2>)."""
    BOXH = boxh if boxh is not None else globals()['BOXH']
    P1, U1 = P, U
    P2  = np.roll(P, r, axis=0)          # source 2 field = centered field shifted by +r in x
    U2  = np.roll(U, r, axis=1)
    c0 = N//2 + r                        # box center = source 2 position
    lo, hi = c0-BOXH, c0+BOXH
    avg = lambda A,B: 0.5*np.real(A*np.conj(B))
    def T(i,j):
        out = RHO*(avg(U1[i],U2[j]) + avg(U2[i],U1[j]))
        if i==j:
            out = out + avg(P1,P2)/(RHO*C*C) - RHO*(avg(U1[0],U2[0])+avg(U1[1],U2[1])+avg(U1[2],U2[2]))
        return out
    s = N//2
    yl, yh, zl, zh = s-BOXH, s+BOXH, s-BOXH, s+BOXH
    F = 0.0
    F -= T(0,0)[hi, yl:yh, zl:zh].sum() - T(0,0)[lo, yl:yh, zl:zh].sum()      # +x / -x faces
    F -= T(0,1)[lo:hi, yh, zl:zh].sum() - T(0,1)[lo:hi, yl, zl:zh].sum()      # +y / -y faces
    F -= T(0,2)[lo:hi, yl:yh, zh].sum() - T(0,2)[lo:hi, yl:yh, zl].sum()      # +z / -z faces
    return float(F)*DX*DX

def F_exact(r, Qe=Q):
    """exact retarded two-in-phase-monopole force (attraction POSITIVE):
       F = (rho Qe^2 / 8 pi) [ cos(kr)/r^2 + k sin(kr)/r ];  kr->0 limit = the Newton/Bjerknes 1/r^2."""
    k=W0/C
    return (RHO*Qe*Qe/(8*np.pi))*(np.cos(k*r)/r**2 + k*np.sin(k*r)/r)

def calibrate_Q(P):
    """effective monopole strength of the DISCRETE source: for a free monopole |P|(r) = rho*w*Qe/(4 pi r),
       so Qe = 4 pi r |P| / (rho w).  Shell-averaged at three radii (away from the smear and the sponge)."""
    g=np.arange(N)-N//2
    X,Y,Z=np.meshgrid(g,g,g,indexing="ij")
    rad=np.sqrt(X**2+Y**2+Z**2)
    est=[]
    for rc in (9.0,11.0,13.0):
        m=np.abs(rad-rc)<0.5
        est.append(float(np.mean(np.abs(P[m])*4*np.pi*rad[m]/(RHO*W0))))
    return float(np.mean(est)), float(np.std(est))

if __name__=="__main__":
    if _BOXCHECK:
        print("BJERKNES BOX-SIZE CROSS-CHECK (o3 (ii)): ratio at r=12,16 with BOXH=5 vs BOXH=8\n")
        P,U = run_source(sigma=1.0)
        Qe,_ = calibrate_Q(P)
        for r in (12,16):
            F5=-cross_force_x(P,U,r,boxh=5); F8=-cross_force_x(P,U,r,boxh=8)
            Fe=F_exact(r,Qe)
            print(f"  r={r}: ratio(BOXH=5)={F5/Fe:.4f}   ratio(BOXH=8)={F8/Fe:.4f}   "
                  f"{'moves toward 1 (finite-box attribution CONFIRMED)' if abs(F8/Fe-1)<abs(F5/Fe-1) else 'does NOT move toward 1 -- attribution suspect'}")
        raise SystemExit(0)
    print("BJERKNES GRAVITY CHANNEL v2 -- the one o3-surviving classical route to an inverse-square law\n")
    print(f"  grid {N}^3 acoustics (rho={RHO}, c={C}), w0={W0:.4f} (lambda=80), Vdot amplitude Q={Q}")
    print(f"  benchmark: EXACT retarded force (kr->0 limit = Newton rho Q^2/(8 pi r^2))\n")
    P, U = run_source(sigma=1.0)
    Qe, Qe_sd = calibrate_Q(P)
    print(f"  calibrated discrete-source strength: Q_eff = {Qe:.4f} +- {Qe_sd:.4f}  (nominal Q={Q})\n")
    rows=[]
    print(f"  {'r':>4}{'kr':>6}{'F_meas(attr+)':>15}{'F_exact(Qe)':>13}{'ratio':>8}{'de-retarded':>13}")
    k=W0/C
    for r in SEPS:
        F = -cross_force_x(P,U,r)          # sign: measured negative = attraction -> flip so attraction positive
        Fe = F_exact(r,Qe)
        deret = F/(np.cos(k*r)+k*r*np.sin(k*r))   # divide out retardation -> pure 1/r^2 if Newton-form
        rows.append((r,F,Fe,deret))
        print(f"  {r:>4}{k*r:>6.2f}{F:>15.4e}{Fe:>13.4e}{F/Fe:>8.3f}{deret:>13.4e}")
    use=[(r,F,Fe,dr) for r,F,Fe,dr in rows if r>=8]     # r=6: source smear/box near-field limit, reported not scored
    ratios=[F/Fe for _,F,Fe,_ in use]
    slope=float(np.polyfit(np.log([r for r,_,_,_ in use]),np.log([dr for *_,dr in use]),1)[0])
    attract=all(F>0 for r,F,_,_ in rows if k*r<1.5)
    # composition-independence: smeared source at same Vdot, box widened to contain it, own calibration
    P2s,U2s = run_source(sigma=1.6)
    Qe2,_ = calibrate_Q(P2s)
    Fsm=-cross_force_x(P2s,U2s,10,boxh=7)
    Fpt=[F for r,F,_,_ in rows if r==10][0]
    comp=(Fsm/Qe2**2)/(Fpt/Qe**2)
    print(f"\n  exact-form match : F/F_exact(Qe) = {np.mean(ratios):.3f} +- {np.std(ratios):.3f}  (r>=8)")
    print(f"  Newton law       : de-retarded slope (r>=8) = {slope:.3f}  (Newton form = -2)")
    print(f"  composition      : smeared(1.6)/compact(1.0) at r=10, per-Q_eff^2: {comp:.3f}")
    print(f"  sign             : {'ATTRACTIVE in phase (kr<1.5)' if attract else 'NOT attractive -- check'}")
    ok = abs(np.mean(ratios)-1)<0.05 and np.std(ratios)<0.05 and abs(slope+2)<0.10 and abs(comp-1)<0.05 and attract
    print("\n"+"="*80)
    if ok:
        print("VERDICT: PASS -- two breathing solitons in the compressible medium attract with the exact")
        print("classical two-monopole force, reducing to a genuine INVERSE-SQUARE law in the kr->0 window,")
        print("with strength set by MEDIUM PARAMETERS (rho, <Vdot1 Vdot2>) and composition-independent at")
        print("fixed Vdot: the Newton FORM exists in the medium (Bjerknes channel).")
        print("HONEST LIMITS (o3): universality needs ONE locked breathing frequency for all masses; and an")
        print("inverse-square G_eff from medium parameters is not yet GRAVITY (EP, light-bending unaddressed).")
    else:
        print(f"VERDICT: not clean (ratio {np.mean(ratios):.3f}+-{np.std(ratios):.3f}, slope {slope:.3f}, comp {comp:.3f}, attract {attract})")

    # ---------- raw-data archive (2026-07-13 deposit re-run) ----------
    import json, os
    OUT=os.path.dirname(os.path.abspath(__file__))
    payload={"tag":f"bjerknes_{_MODE}_2026-07-13","N":int(N),"mode":_MODE,
             "Q_nominal":float(Q),"Q_eff":float(Qe),"Q_eff_sd":float(Qe_sd),
             "Q_eff_pct_dev":float(abs(Qe-Q)/Q*100.0),
             "rows_r_Fmeas_Fexact_deret":[[float(r),float(F),float(Fe),float(dr)] for r,F,Fe,dr in rows],
             "ratios_r_ge_8":[float(x) for x in ratios],
             "ratio_mean":float(np.mean(ratios)),"ratio_sd":float(np.std(ratios)),
             "deret_slope":float(slope),"composition":float(comp),"attractive":bool(attract)}
    json.dump(payload,open(os.path.join(OUT,f"bjerknes_{_MODE}_2026-07-13.json"),"w"),indent=1)
    print(f"\nSAVED raw: bjerknes_{_MODE}_2026-07-13.json  (slope={slope:.3f}, Q_eff={Qe:.4f} [{abs(Qe-Q)/Q*100:.1f}%])")
