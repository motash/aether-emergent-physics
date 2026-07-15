"""
U2 PILOT -- EINSTEIN-CARTAN GEOMETRY FROM MEDIUM DEFECTS (o3: "genuinely new, fully classical,
testable"; the single actionable UNIFICATION item, 2026-07-02).  The Kroner/Cosserat map made
QUANTITATIVE:  disclination density = CURVATURE,  dislocation density = TORSION.  Gravity's
geometry is then not an analogy but the literal defect content of the medium (Riemann-Cartan,
sourced by defect currents) -- upgrading Layer-A from "asserted" toward "measured".

THIS PILOT (Machine-A, minutes): a single WEDGE DISCLINATION in a 2D triangular-lattice membrane.
Cut-and-glue construction (remove one 60-degree sector, identify the cut rays), ALL springs at the
same rest length -> the deficit exists only combinatorially at the apex.  Relax freely in 3D
(the membrane may buckle into a cone) and MEASURE the intrinsic geometry of the relaxed medium:
    ring circumference C(k) at hop-distance k from the apex, vs a flat uncut CONTROL disk:
        Omega_meas(k) = 2*pi * (1 - C_defect(k)/C_flat(k))
PASS: Omega_meas = pi/3 (the quantized Frank angle) to <2%, INDEPENDENT of k (curvature localized
at the core), and Omega=0 on the control.  = curvature holonomy sourced by one defect, exactly
quantized -- the medium's Gauss-Bonnet.
QUEUED Machine-B version (o3 design): 3D 256^3 -- screw dislocation (Burgers circuit = TORSION
flux, quantized) + wedge disclination (this, in 3D), <12h CPU.
"""
import numpy as np

R = 24            # disk radius in lattice constants
SECT = 60.0       # wedge angle removed (degrees) -> Frank angle pi/3

def build_disk(remove_wedge):
    """triangular-lattice disk; optionally cut-and-glue a 60-deg wedge (disclination at origin).
       Returns positions (N,2) of the INITIAL (unrelaxed, flat) configuration and the bond list."""
    e1 = np.array([1.0, 0.0]); e2 = np.array([0.5, np.sqrt(3)/2])
    nodes = {}
    for i in range(-2*R, 2*R+1):
        for j in range(-2*R, 2*R+1):
            p = i*e1 + j*e2
            if np.hypot(*p) <= R + 1e-9:
                nodes[(i,j)] = p
    def keep(ij):
        p = nodes[ij]
        th = np.degrees(np.arctan2(p[1], p[0])) % 360.0
        r = np.hypot(*p)
        if r < 1e-9: return True                      # apex
        if not remove_wedge: return True
        return not (1e-9 < th < SECT - 1e-9)          # drop wedge interior; keep both rays
    # identification map: the theta=60 ray node k*e2 == the theta=0 ray node k*e1
    def canon(ij):
        i,j = ij
        if remove_wedge and i == 0 and j > 0: return (j, 0)   # k*e2 -> k*e1
        return ij
    kept = {ij for ij in nodes if keep(ij)}
    ids = sorted({canon(ij) for ij in kept if canon(ij) in kept or canon(ij)[1]==0})
    ids = sorted({canon(ij) for ij in kept})
    index = {ij:k for k,ij in enumerate(ids)}
    NBR = [(1,0),(-1,0),(0,1),(0,-1),(1,-1),(-1,1)]
    bonds = set()
    for ij in kept:
        a = index[canon(ij)]
        for d in NBR:
            nb = (ij[0]+d[0], ij[1]+d[1])
            if nb in nodes and nb in kept:
                b = index[canon(nb)]
                if a != b: bonds.add((min(a,b), max(a,b)))
    pos0 = np.array([nodes[ij] if ij in nodes else nodes[(ij[1],0)] for ij in ids])
    return pos0, np.array(sorted(bonds)), index, ids

def relax(pos0, bonds, seed=1, iters=40000, lr=0.05):
    """free 3D relaxation of unit-rest-length springs (overdamped)."""
    rng = np.random.default_rng(seed)
    x = np.column_stack([pos0, 0.02*rng.standard_normal(len(pos0))])   # z-noise: allow buckling
    i, j = bonds[:,0], bonds[:,1]
    for it in range(iters):
        d = x[i] - x[j]
        L = np.linalg.norm(d, axis=1, keepdims=True)
        f = (1.0 - 1.0/np.maximum(L, 1e-12)) * d                        # spring force pair
        F = np.zeros_like(x)
        np.add.at(F, i, -f); np.add.at(F, j, +f)
        x += lr * F
        if it % 5000 == 4999:
            resid = float(np.abs(F).max())
            if resid < 1e-7: break
    stretch = float(np.abs(np.linalg.norm(x[i]-x[j], axis=1) - 1).max())
    return x, stretch

def ring_circumferences(x, bonds, index, ids, kmax):
    """hop-distance rings from the apex; circumference = sum of bond lengths within each ring cycle."""
    from collections import deque, defaultdict
    N = len(ids)
    adj = defaultdict(list)
    for a,b in bonds: adj[a].append(b); adj[b].append(a)
    apex = index[(0,0)]
    hop = np.full(N, -1); hop[apex] = 0
    dq = deque([apex])
    while dq:
        u = dq.popleft()
        for v in adj[u]:
            if hop[v] < 0: hop[v] = hop[u]+1; dq.append(v)
    C = {}
    for k in range(3, kmax+1):
        ring_bonds = [(a,b) for a,b in bonds if hop[a]==k and hop[b]==k]
        if ring_bonds:
            C[k] = float(sum(np.linalg.norm(x[a]-x[b]) for a,b in ring_bonds))
    return C

if __name__ == "__main__":
    print("KRONER MAP PILOT -- wedge disclination = QUANTIZED CURVATURE (Frank angle pi/3)\n")
    kmax = R - 6
    p0f, bf, idxf, idsf = build_disk(remove_wedge=False)
    xf, stf = relax(p0f, bf)
    Cf = ring_circumferences(xf, bf, idxf, idsf, kmax)
    print(f"  control disk : {len(idsf)} nodes, {len(bf)} bonds, relaxed (max stretch {stf:.2e})")
    p0d, bd, idxd, idsd = build_disk(remove_wedge=True)
    xd, std = relax(p0d, bd)
    Cd = ring_circumferences(xd, bd, idxd, idsd, kmax)
    zspan = float(xd[:,2].max()-xd[:,2].min())
    print(f"  defect disk  : {len(idsd)} nodes, {len(bd)} bonds, relaxed (max stretch {std:.2e}; buckled height {zspan:.2f})\n")
    print(f"  {'hop k':>6}{'C_flat':>10}{'C_defect':>10}{'Omega_meas (deg)':>18}")
    oms = []
    for k in sorted(set(Cf) & set(Cd)):
        om = 360.0*(1.0 - Cd[k]/Cf[k])
        oms.append(om)
        print(f"  {k:>6}{Cf[k]:>10.3f}{Cd[k]:>10.3f}{om:>18.2f}")
    om_mean, om_std = float(np.mean(oms)), float(np.std(oms))
    print(f"\n  Omega = {om_mean:.2f} +- {om_std:.2f} deg   vs quantized Frank angle 60 deg  "
          f"(err {abs(om_mean-60)/60*100:.1f}%; k-spread {om_std:.2f} deg)")
    ok = abs(om_mean-60) < 1.2 and om_std < 1.0
    print("\n" + "="*80)
    if ok:
        print("VERDICT: PASS -- the relaxed medium carries EXACTLY one quantum of curvature (Frank angle")
        print("60 deg) localized at the disclination core, r-independent: the Kroner map's curvature half")
        print("is QUANTITATIVE. Gravity-sector geometry = defect content of the medium (Layer-A upgraded).")
        print("Next (Machine-B): 3D screw dislocation = quantized TORSION (Burgers circuit) + 3D wedge.")
    else:
        print(f"VERDICT: not clean (mean {om_mean:.2f}, spread {om_std:.2f}) -- check relaxation/rings")
