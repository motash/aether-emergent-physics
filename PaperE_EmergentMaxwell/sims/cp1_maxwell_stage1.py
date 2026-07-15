#!/usr/bin/env python3
"""Stage (i), emergent-EM remediation (o3-designed+validated 2026-07-06; Paper-T charge claim).

NON-COMPACT U(1) lattice Maxwell. Link field a[3,L,L,L] on a periodic cubic lattice. A magnetic
monopole/anti-monopole PAIR is inserted via a FIXED Dirac string: integer plaquette-flux n_p=1 on a
line of yz-plaquettes between the two monopole cubes (separation R along x). Energy
    E = (kappa/2) * sum_plaquettes ( curl(a) - 2*pi*n )^2
is relaxed over a by matrix-free Conjugate Gradients (matter frozen -> pure Maxwell; the 1/R tail
comes solely from the Maxwell term). PURPOSE (o3): validate that the defect->relax->V(R) PIPELINE
recovers the analytic lattice-Coulomb 1/R -- the imposed-Maxwell control for the EMERGENT stage (ii).

GATES:
 (1) translation invariance: same-R pair at two locations -> identical E (solver/BC clean).
 (2) PRIMARY: relaxed E_min(R) must equal the EXACT analytic monopole-pair energy
       E_ana(R) = kappa*(2pi)^2 * ( G(0) - G(R) ),  G = periodic lattice Green fn 1/(4 sum sin^2(k/2)).
     For non-compact U(1) the 2*pi Dirac string is gauge-removable except at its endpoints, so the
     relaxed energy is the pure monopole Coulomb energy with NO string self-energy -> match to CG tol.
     (This is exact + string-independent, so it subsumes the Dirac-string path-independence gate.)
 (3) V(R) ~ 1/R over R=6..40 (fit E_min = A/R + C, R^2 -> 1).
fp32 (GB10 fp64 slow); CG stop |residual|/|b| < 1e-7.
"""
import torch, time, json, argparse, os

def dm(f, mu):   # forward difference d_mu f (periodic)
    return torch.roll(f, -1, dims=mu) - f
def dmT(g, mu):  # adjoint of dm : roll(+1) - id
    return torch.roll(g, 1, dims=mu) - g

def curl(a):     # a[3,L,L,L] link field -> F[3,L,L,L] plaquette field (indexed by normal dir)
    ax, ay, az = a[0], a[1], a[2]
    Fx = dm(az, 1) - dm(ay, 2)   # yz-plaquette, normal x
    Fy = dm(ax, 2) - dm(az, 0)   # zx-plaquette, normal y
    Fz = dm(ay, 0) - dm(ax, 1)   # xy-plaquette, normal z
    return torch.stack([Fx, Fy, Fz])

def curlT(P):    # adjoint of curl : plaquette field P[3,L,L,L] -> link field [3,L,L,L]
    Px, Py, Pz = P[0], P[1], P[2]
    Lx = dmT(Py, 2) - dmT(Pz, 1)
    Ly = dmT(Pz, 0) - dmT(Px, 2)
    Lz = dmT(Px, 1) - dmT(Py, 0)
    return torch.stack([Lx, Ly, Lz])

def dot(u, v):
    return torch.sum(u * v)

def string_field(L, x0, R, y0, z0, dev):
    """Integer plaquette flux n[3,L,L,L]: n=1 on yz-plaquettes (normal x) for x in [x0, x0+R) at
    (y0,z0). Monopole divergence m = dm(n_x,0) is +1 at cube (x0-1,y0,z0), -1 at (x0+R-1,y0,z0)."""
    n = torch.zeros(3, L, L, L, device=dev, dtype=torch.float32)
    n[0, x0:x0 + R, y0, z0] = 1.0
    return n

def monopole_density(n):
    return dm(n[0], 0) + dm(n[1], 1) + dm(n[2], 2)

def relax_energy(n, kappa, tol=1e-7, maxit=6000):
    """Minimize E=(kappa/2)||curl(a)-2*pi*n||^2 over a by CG on (curlT curl) a = 2*pi curlT n."""
    twopi = 2.0 * torch.pi
    b = twopi * curlT(n)
    a = torch.zeros_like(b)
    r = b - curlT(curl(a))
    p = r.clone()
    rs = dot(r, r)
    bnorm = torch.sqrt(dot(b, b)) + 1e-30
    res_ratio = float(torch.sqrt(rs) / bnorm)
    it = 0
    for it in range(1, maxit + 1):
        Ap = curlT(curl(p))
        pAp = dot(p, Ap)
        if pAp <= 1e-30:
            break
        alpha = rs / pAp
        a = a + alpha * p
        r = r - alpha * Ap
        rs_new = dot(r, r)
        res_ratio = float(torch.sqrt(rs_new) / bnorm)
        if res_ratio < tol:
            break
        p = r + (rs_new / rs) * p
        rs = rs_new
    F = curl(a) - twopi * n
    E = float(0.5 * kappa * dot(F, F))
    return E, it, res_ratio

def green_axis(L, Rlist, dev):
    """Periodic lattice scalar Green fn along x: G(R)=(1/V) sum_{k} cos(kx*R)/khat2 (k=0 excluded)."""
    k = 2.0 * torch.pi * torch.fft.fftfreq(L, d=1.0, device=dev)
    kx = k.view(L, 1, 1); ky = k.view(1, L, 1); kz = k.view(1, 1, L)
    khat2 = 4.0 * (torch.sin(kx / 2)**2 + torch.sin(ky / 2)**2 + torch.sin(kz / 2)**2)
    inv = torch.zeros_like(khat2); nz = khat2 > 1e-12; inv[nz] = 1.0 / khat2[nz]
    kline = k.view(L)
    G = {R: float((torch.cos(kline.view(L, 1, 1) * R) * inv).sum() / (L**3)) for R in Rlist}
    G[0] = float(inv.sum() / (L**3))
    return G

def fit_affine(x, y):
    import numpy as np
    x = np.asarray(x, float); y = np.asarray(y, float)
    A = np.vstack([x, np.ones_like(x)]).T
    (b, a), *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ [b, a]; ss = 1 - ((y - pred)**2).sum() / max(((y - y.mean())**2).sum(), 1e-30)
    return float(b), float(a), float(ss)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=128)
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--Rs", type=str, default="6,9,12,16,22,30,40")
    a = ap.parse_args()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    L, kappa = a.L, a.kappa
    Rs = [int(s) for s in a.Rs.split(",")]
    y0 = z0 = L // 2; x0 = (L - max(Rs)) // 2
    twopi2 = (2.0 * torch.pi)**2
    print("Stage(i) CP1+Maxwell | dev=%s L=%d kappa=%g Rs=%s" % (dev, L, kappa, Rs), flush=True)
    t0 = time.time()
    G = green_axis(L, Rs, dev)
    res = {"L": L, "kappa": kappa, "device": str(dev), "Rs": Rs, "pairs": {}}
    Emin, Eana, maxdev = [], [], 0.0
    for R in Rs:
        n = string_field(L, x0, R, y0, z0, dev)
        E, it, rr = relax_energy(n, kappa)
        Ea = kappa * twopi2 * (G[0] - G[R])
        dev_rel = abs(E - Ea) / (abs(Ea) + 1e-30)
        maxdev = max(maxdev, dev_rel)
        Emin.append(E); Eana.append(Ea)
        res["pairs"][R] = {"E_min": E, "E_ana": Ea, "rel_dev": dev_rel, "cg_iters": it, "res_ratio": rr}
        print("  R=%2d E_min=%.5f E_ana=%.5f dev=%.2e iters=%d res=%.1e"
              % (R, E, Ea, dev_rel, it, rr), flush=True)
    # GATE 1: translation invariance at a mid R
    Rp = Rs[len(Rs) // 2]
    E1, _, _ = relax_energy(string_field(L, x0, Rp, y0, z0, dev), kappa)
    E2, _, _ = relax_energy(string_field(L, x0, Rp, y0 + 7, z0 + 5, dev), kappa)
    trans_dev = abs(E2 - E1) / (abs(E1) + 1e-30)
    # GATE 3: 1/R fit
    A, C, r2 = fit_affine([1.0 / R for R in Rs], Emin)
    res["gate1_translation"] = {"R": Rp, "E_a": E1, "E_b": E2, "rel_dev": trans_dev, "pass": bool(trans_dev < 1e-4)}
    res["gate2_analytic"] = {"max_rel_dev": maxdev, "pass": bool(maxdev < 1e-2)}
    res["gate3_coulomb"] = {"A": A, "C": C, "R2": r2, "pass": bool(r2 > 0.99)}
    res["walltime_s"] = time.time() - t0
    os.makedirs("out", exist_ok=True); json.dump(res, open("out/stage1.json", "w"), indent=1)
    print("\n=== GATES ===", flush=True)
    print("G1 translation invariance: |dE|/E=%.2e PASS=%s" % (trans_dev, res["gate1_translation"]["pass"]), flush=True)
    print("G2 match analytic Coulomb: max|E_min-E_ana|/E_ana=%.2e PASS=%s" % (maxdev, res["gate2_analytic"]["pass"]), flush=True)
    print("G3 1/R fit: A=%.4f C=%.4f R2=%.5f PASS=%s" % (A, C, r2, res["gate3_coulomb"]["pass"]), flush=True)
    print("walltime %.1fs" % res["walltime_s"], flush=True)
    print("STAGE1_DONE", flush=True)

if __name__ == "__main__":
    main()
