"""
U2 SECOND HALF -- TORSION FROM A SCREW DISLOCATION (o3-named unification actionable; 2026-07-03).
Completes the quantitative Kroner map: the curvature half PASSED (wedge disclination = exactly one
Frank-angle quantum, 60.02+-0.11 deg).  THIS: dislocation density = TORSION -- a screw dislocation's
translational holonomy (Burgers circuit closure failure) must be EXACTLY one lattice vector b = a*z,
localized on the line (zero for non-enclosing circuits), radius-independent.

CONSTRUCTION (combinatorial cut-and-glue; every bond has the SAME rest length -- the defect exists
only in the graph topology, never imposed as a metric ansatz):
  simple-cubic lattice, cross-section = disk of radius R (free lateral boundary), z periodic (Lz);
  cut half-plane {x>0, between j=-1 and j=0}: the +y bonds crossing it connect (i,-1,k)->(i,0,k+1)
  (mod Lz).  Positions initialized with the standard screw ansatz z += theta/2pi (consistent branch
  cut) then RELAXED freely (unit-rest-length springs).
MEASUREMENT: combinatorial square Burgers circuits at hop-radii m = {4,6,8,10}: walk the bond graph
(+y 2m, -x 2m, -y 2m, +x 2m from (m,-m)); on the glued graph the walk ends on the z-shifted partner
node; closure failure = pos(end) - pos(start) -> must be (0, 0, +-1.000)*a.  CONTROL: the same
circuit NOT enclosing the axis (offset far from the core) -> closure = 0 exactly (same node).
PASS: |b_z| = 1.000 +- 0.01 at ALL radii, |b_xy| < 0.01, control = 0 (machine).
"""
import numpy as np

R, LZ = 16, 16

def build():
    nodes={}
    for i in range(-R-1, R+2):
        for j in range(-R-1, R+2):
            if 0 < i*i+j*j <= R*R:          # hollow core: the axis line (0,0,k) is singular, excluded
                for k in range(LZ):
                    nodes[(i,j,k)]=True
    ids=sorted(nodes); index={n:t for t,n in enumerate(ids)}
    theta=lambda i,j: np.arctan2(j,i) % (2*np.pi)          # branch cut along +x axis (j=0+, i>0)
    pos0=np.zeros((len(ids),3))
    for t,(i,j,k) in enumerate(ids):
        pos0[t]=(i, j, k + theta(i,j)/(2*np.pi))           # screw ansatz, cut consistent with gluing
    bonds=[]; bondmap={}
    def seam_crossing(i,j,dj):
        # +y bond from (i,-1,*) to (i,0,*) with i>0 crosses the cut
        return dj==1 and j==-1 and i>0
    for (i,j,k) in ids:
        for d,(di,dj,dk) in enumerate(((1,0,0),(0,1,0),(0,0,1))):
            ni,nj = i+di, j+dj
            nk = k+dk                                       # FINITE z, free ends (a periodic-z bond
            if seam_crossing(i,j,dj): nk += 1               # graph without periodic POSITIONS buckles
            if (ni,nj,nk) in nodes:                         # every column into a closed loop -- debugged)
                a_,b_=index[(i,j,k)],index[(ni,nj,nk)]
                bonds.append((a_,b_))
                bondmap[(index[(i,j,k)],(di,dj,dk))]=b_
    return ids,index,pos0,np.array(bonds),bondmap

def relax(pos0,bonds,iters=40000,lr=0.1):
    x=pos0.copy()
    i,j=bonds[:,0],bonds[:,1]; N=len(x)
    F=np.zeros_like(x)
    for it in range(iters):
        d=x[i]-x[j]; L=np.linalg.norm(d,axis=1,keepdims=True)
        f=(1.0-1.0/np.maximum(L,1e-12))*d
        for c in range(3):
            F[:,c]=np.bincount(j,weights=f[:,c],minlength=N)-np.bincount(i,weights=f[:,c],minlength=N)
        x+=lr*F
        if it%5000==4999 and float(np.abs(F).max())<1e-11: break
    return x, float(np.abs(F).max()), float(np.abs(np.linalg.norm(x[i]-x[j],axis=1)-1).max())

def burgers(x,index,bondmap,m,center=(0,0)):
    """combinatorial square circuit of half-width m around 'center' at the MIDDLE z-layer (away from
       the free ends); returns closure vector."""
    cx,cy=center
    node=(cx+m, cy-m, LZ//2)
    if node not in index: return None
    cur=index[node]
    start=cur
    def step(di,dj,dk):
        nonlocal cur
        # walk along +dir or -dir bonds via the bond map (reverse steps look up the partner's forward bond)
        if (di,dj,dk) in ((1,0,0),(0,1,0),(0,0,1)):
            nxt=bondmap.get((cur,(di,dj,dk)))
        else:
            # find node n whose forward bond hits cur; stored rev direction = from cur to n
            nxt=None
            for cand,b in rev.get(cur,[]):
                if b==(di,dj,dk): nxt=cand; break
        cur=nxt
        return cur is not None
    # build reverse map once
    ok=True
    for _ in range(2*m):
        ok &= step(0,1,0)
        if not ok: return None
    for _ in range(2*m):
        ok &= step(-1,0,0)
        if not ok: return None
    for _ in range(2*m):
        ok &= step(0,-1,0)
        if not ok: return None
    for _ in range(2*m):
        ok &= step(1,0,0)
        if not ok: return None
    return x[cur]-x[start]

if __name__=="__main__":
    print("KRONER MAP -- TORSION HALF: screw dislocation, quantized Burgers holonomy\n")
    ids,index,pos0,bonds,bondmap=build()
    # reverse bond map for backward walking
    rev={}
    for (a_,d),b_ in bondmap.items():
        rev.setdefault(b_,[]).append((a_,tuple(-v for v in d)))
    print(f"  lattice: {len(ids)} nodes, {len(bonds)} bonds (R={R}, Lz={LZ}, cut-and-glue screw)")
    x,resid,stretch=relax(pos0,bonds)
    print(f"  relaxed: max residual force {resid:.2e}, max bond stretch {stretch:.3f}\n")
    print(f"  {'circuit m':>10}{'b_x':>10}{'b_y':>10}{'b_z':>10}")
    rows=[]
    for m in (4,6,8,10):
        b=burgers(x,index,bondmap,m)
        if b is None: print(f"  {m:>10}   (circuit left the lattice)"); continue
        rows.append(b)
        print(f"  {m:>10}{b[0]:>10.4f}{b[1]:>10.4f}{b[2]:>10.4f}")
    ctrl=burgers(x,index,bondmap,3,center=(9,4))
    print(f"  {'control':>10}" + (f"{ctrl[0]:>10.4f}{ctrl[1]:>10.4f}{ctrl[2]:>10.4f}   (non-enclosing)" if ctrl is not None else "   n/a"))
    bz=[abs(r[2]) for r in rows]; bxy=[np.hypot(r[0],r[1]) for r in rows]
    ok = all(abs(v-1.0)<0.01 for v in bz) and all(v<0.01 for v in bxy) and (ctrl is not None and np.linalg.norm(ctrl)<1e-9)
    print("\n"+"="*80)
    if ok:
        print("VERDICT: PASS -- the relaxed lattice carries EXACTLY one quantum of translational holonomy")
        print("(Burgers vector = one lattice constant along z), radius-independent, line-localized, with a")
        print("zero non-enclosing control: the Kroner map's TORSION half is QUANTITATIVE. Together with the")
        print("curvature half (Frank angle 60.02+-0.11 deg): defect densities = Riemann-Cartan geometry,")
        print("both holonomies exactly quantized -- gravity's kinematic layer measured, not asserted.")
    else:
        print(f"VERDICT: not clean (bz={bz}, bxy={bxy}, ctrl={ctrl}) -- check seam/circuit bookkeeping")
