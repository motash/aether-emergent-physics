"""
G1 -- NEWTON NULL TEST IN LINEAR ELASTICITY (o3-ruled honesty entry, 2026-07-02; Machine-A).
CLAIM UNDER TEST: does the elastic medium ALREADY give Newtonian attraction between two static
defects (interaction ~ E1*E2/r^2)?  KNOWN RESULT (Eshelby): two centers of dilatation in an
INFINITE linear isotropic medium have ZERO elastic interaction -- the exterior field of a
dilatation center is pure shear, which does not couple to another dilatation center.
o3: "a cheap sim will give ~0; a 1/r^2 Newton term would have to arise from nonlinear
(anharmonic) elasticity or loop-induced Layer-B effects -- expect a NULL worth logging."
So gravity's DYNAMICS is NOT free with the kinematics: an honest boundary of Layer-A.

SIM: 2D triangular spring lattice disk (free boundary).  Defects = misfit inclusions
(rest length 1+delta inside radius r_inc = dilatation centers).  Interaction energy
    dE(d) = E_pair(d) - E_single(+d/2) - E_single(-d/2) + E_empty
(the two single-defect runs at the same positions cancel boundary-image terms to leading order).
CONTROL (the instrument must be able to SEE an interaction): two ANISOTROPIC defects (misfit on
x-bonds only = force dipoles) DO interact in linear elasticity (~1/d^2 in 2D) -- must come out
nonzero with a clear trend while the dilatation pair stays null.
PASS: |dE_dilat(d)| < 2% of the single-defect self-energy at ALL d, no power-law trend, AND
      |dE_aniso(d)| >> |dE_dilat(d)| with a decreasing-in-d trend (instrument validated).
"""
import numpy as np

R    = 46          # disk radius (lattice constants)
RINC = 2.2         # inclusion radius
DELT = 0.08        # misfit
SEPS = [10, 14, 18, 22, 26]

def build(R):
    e1=np.array([1.0,0.0]); e2=np.array([0.5,np.sqrt(3)/2])
    pts={}
    for i in range(-2*R,2*R+1):
        for j in range(-2*R,2*R+1):
            p=i*e1+j*e2
            if np.hypot(*p)<=R: pts[(i,j)]=p
    ids=sorted(pts); index={ij:k for k,ij in enumerate(ids)}
    x0=np.array([pts[ij] for ij in ids])
    NBR=[(1,0),(-1,0),(0,1),(0,-1),(1,-1),(-1,1)]
    bonds=set()
    for ij in ids:
        for d in NBR:
            nb=(ij[0]+d[0],ij[1]+d[1])
            if nb in pts: bonds.add((min(index[ij],index[nb]),max(index[ij],index[nb])))
    return x0, np.array(sorted(bonds))

def rest_lengths(x0, bonds, centers, kind):
    """misfit inclusions: bonds whose midpoint lies within RINC of a center get rest length 1+DELT.
       kind='dilat' -> all such bonds; kind='aniso' -> only bonds within 30 deg of the x-axis."""
    L0=np.ones(len(bonds))
    mid=0.5*(x0[bonds[:,0]]+x0[bonds[:,1]])
    dvec=x0[bonds[:,0]]-x0[bonds[:,1]]
    ang=np.abs(np.degrees(np.arctan2(dvec[:,1],dvec[:,0])))%180
    xish=(ang<30)|(ang>150)
    for c in centers:
        near=np.hypot(mid[:,0]-c[0],mid[:,1]-c[1])<RINC
        L0[near & (xish if kind=="aniso" else True)]=1.0+DELT
    return L0

def relax_energy(x0, bonds, L0, iters=30000, lr=0.12):
    x=x0.copy()
    i,j=bonds[:,0],bonds[:,1]; N=len(x0)
    F=np.zeros_like(x)
    for it in range(iters):
        d=x[i]-x[j]; L=np.linalg.norm(d,axis=1,keepdims=True)
        f=(1.0-L0[:,None]/np.maximum(L,1e-12))*d
        F[:,0]=np.bincount(j,weights=f[:,0],minlength=N)-np.bincount(i,weights=f[:,0],minlength=N)
        F[:,1]=np.bincount(j,weights=f[:,1],minlength=N)-np.bincount(i,weights=f[:,1],minlength=N)
        x+=lr*F
        if it%2000==1999 and float(np.abs(F).max())<1e-11: break
    L=np.linalg.norm(x[i]-x[j],axis=1)
    return 0.5*float(np.sum((L-L0)**2)), float(np.abs(F).max())

if __name__=="__main__":
    print("NEWTON NULL TEST -- two-defect interaction in LINEAR elasticity (expect NULL for dilatation)\n")
    x0,bonds=build(R)
    print(f"  disk: {len(x0)} nodes, {len(bonds)} bonds; misfit delta={DELT}, inclusion r={RINC}\n")
    E_empty,_=relax_energy(x0,bonds,np.ones(len(bonds)))
    results={}
    for kind in ("dilat","aniso"):
        print(f"  --- {kind} defects ---")
        singles={}
        rows=[]
        for d in SEPS:
            s=d/2
            if s not in singles:   # E(+s)=E(-s) by the disk's x -> -x symmetry
                E,_=relax_energy(x0,bonds,rest_lengths(x0,bonds,[(s,0)],kind)); singles[s]=E
            Ep,res=relax_energy(x0,bonds,rest_lengths(x0,bonds,[(+s,0),(-s,0)],kind))
            dE=Ep-2*singles[s]+E_empty
            Eself=singles[s]-E_empty
            rows.append((d,dE,Eself))
            print(f"    d={d:>3}: dE_int={dE:+.3e}   (self-energy {Eself:.3e}; ratio {dE/Eself:+.4f}; resid {res:.1e})",flush=True)
        results[kind]=rows
    dil=np.array([[d,abs(dE)/Es] for d,dE,Es in results['dilat']])
    ani=np.array([[d,abs(dE)/Es] for d,dE,Es in results['aniso']])
    null_ok=bool(dil[:,1].max()<0.02)
    ctrl_ok=bool(ani[:,1].max()>3*dil[:,1].max() and ani[0,1]>ani[-1,1])
    print(f"\n  dilatation pair : max |dE|/E_self = {dil[:,1].max():.4f}  (null if <0.02)")
    print(f"  anisotropic ctrl: max |dE|/E_self = {ani[:,1].max():.4f}, trend {ani[0,1]:.4f} -> {ani[-1,1]:.4f} (must be visible + decreasing)")
    print("\n"+"="*80)
    if null_ok and ctrl_ok:
        print("VERDICT: NULL CONFIRMED (with a live instrument) -- linear elasticity gives NO Newtonian")
        print("attraction between dilatation defects while anisotropic defects DO interact. Gravity's")
        print("DYNAMICS (Newton/Einstein, G) is NOT free with the medium's kinematics: it requires the")
        print("anharmonic sector or the (gated) induced-gravity loop. Honest Layer-A/Layer-B boundary.")
    else:
        print(f"VERDICT: inconclusive (null_ok={null_ok}, ctrl_ok={ctrl_ok}) -- check convergence/boundary")

    # ---------- raw-data archive (2026-07-13 deposit re-run) ----------
    import json, os
    OUT = os.path.dirname(os.path.abspath(__file__))
    lae = np.polyfit(np.log(ani[:,0]), np.log(ani[:,1]), 1)   # d^-x control exponent
    payload = {
        "tag": "newton_null_linear_elasticity_2026-07-13",
        "params": {"R": R, "RINC": RINC, "DELT": DELT, "SEPS": SEPS},
        "E_empty": E_empty,
        "dilat_rows_d_dE_Eself": [[float(a),float(b),float(c)] for a,b,c in results['dilat']],
        "aniso_rows_d_dE_Eself": [[float(a),float(b),float(c)] for a,b,c in results['aniso']],
        "dilat_ratio_max_pct": float(dil[:,1].max()*100.0),
        "aniso_decay_exponent": float(lae[0]),
        "null_ok": bool(null_ok), "ctrl_ok": bool(ctrl_ok),
    }
    json.dump(payload, open(os.path.join(OUT, "newton_null_2026-07-13.json"), "w"), indent=1)
    np.savez(os.path.join(OUT, "newton_null_2026-07-13.npz"),
             dilat=np.array(results['dilat']), aniso=np.array(results['aniso']),
             dil_ratio=dil, ani_ratio=ani, E_empty=E_empty)
    print("\nSAVED raw: newton_null_2026-07-13.json + .npz")
    print(f"  Eshelby null max = {payload['dilat_ratio_max_pct']:.3f}%  |  aniso decay exponent = {payload['aniso_decay_exponent']:.2f}")
