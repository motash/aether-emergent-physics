#!/usr/bin/env python3
"""Stage III CLOSURE (o3-designed 2026-07-07): remove the two residuals of the emergent-EM capstone.
R1 ISOTROPY: add the 12 face-diagonal <110> central-force springs (stiffness k_fd) to the simple-cubic
axial network (longitudinal k_par + transverse k_perp). Cauchy/isotropy condition ~ k_fd = 1/2 k_ax.
Scan k_fd -> show the transverse "photon" speed becomes ISOTROPIC (max/min c_T - 1 < 5%) while the
longitudinal mode still decouples (inextensibility). R2 U(1)==EM: from the SAME full 3x3 dynamical
matrix, confirm the emergent sector = exactly 2 gapless DEGENERATE linear transverse branches
(the 2 photon polarizations) + 1 longitudinal that decouples (c_L/c_T->inf) => little group U(1) =>
massless vector (Maxwell) photon. (Hard boundary, stated not simulated: matter coupling / charge
spectrum / EW embedding are external/contingent.)

Full dynamical matrix (each central-force bond of offset d, unit bhat=d/|d|, stiffnesses kL,kT):
  D(k) += [ kL bhat⊗bhat + kT (I - bhat⊗bhat) ] * 2(1 - cos(k·d)).
Axial d in {x,y,z}: kL=k_par, kT=k_perp.  Face-diagonal d in the 6 <110> offsets: central-force kL=k_fd, kT=0.
Branches: eigvals of D = omega^2 (rho=1). Along n_hat at small k: largest eig=longitudinal, 2 smaller=transverse.
"""
import numpy as np, json, os, argparse

I3 = np.eye(3)
AXIAL = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
FACE = [(1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1)]  # 6 offsets = 12 <110> bonds

def bond_term(kvec, d, kL, kT):
    d = np.array(d, float); bhat = d / np.linalg.norm(d)
    P = np.outer(bhat, bhat)
    M = kL * P + kT * (I3 - P)
    return M * 2.0 * (1.0 - np.cos(np.dot(kvec, d)))

def Dmat(kvec, kpar, kperp, kfd):
    D = np.zeros((3, 3))
    for d in AXIAL:
        D += bond_term(kvec, d, kpar, kperp)
    if kfd > 0:
        for d in FACE:
            D += bond_term(kvec, d, kfd, 0.0)   # central-force face-diagonals
    return D

def speeds(direction, kpar, kperp, kfd, k0=1e-3):
    u = np.array(direction, float); u /= np.linalg.norm(u)
    D = Dmat(k0 * u, kpar, kperp, kfd)
    w2 = np.sort(np.linalg.eigvalsh(D))          # ascending
    c = np.sqrt(np.maximum(w2, 0.0)) / k0
    return float(c[0]), float(c[1]), float(c[2])  # (cT1, cT2, cL) at small k

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kpar", type=float, default=1000.0)
    ap.add_argument("--kperp", type=float, default=1.0)
    ap.add_argument("--kfd_scan", type=str, default="0,0.1,0.25,0.5,0.75,1.0,1.5")
    a = ap.parse_args()
    kpar, kperp = a.kpar, a.kperp
    kfds = [float(x) for x in a.kfd_scan.split(",")]
    dirs = {"100": (1, 0, 0), "110": (1, 1, 0), "111": (1, 1, 1), "210": (2, 1, 0)}
    print("Stage III CLOSURE | k_par=%g k_perp=%g (scan k_fd)" % (kpar, kperp), flush=True)
    res = {"kpar": kpar, "kperp": kperp, "scan": {}}
    best = None
    for kfd in kfds:
        cT = {}; cL = {}
        for name, d in dirs.items():
            c1, c2, c3 = speeds(d, kpar, kperp, kfd)
            cT[name] = 0.5 * (c1 + c2)   # mean transverse speed (2 branches)
            cL[name] = c3
        cTvals = list(cT.values())
        aniso = max(cTvals) / max(min(cTvals), 1e-30) - 1.0
        # longitudinal decoupling: c_L/c_T along 100
        decouple = cL["100"] / max(cT["100"], 1e-30)
        # transverse degeneracy at an off-axis dir (2 branches should be ~equal in isotropic case): check 111
        c1, c2, c3 = speeds((1, 1, 1), kpar, kperp, kfd)
        degen = abs(c1 - c2) / max(0.5 * (c1 + c2), 1e-30)
        res["scan"][kfd] = {"cT": cT, "cL_100": cL["100"], "cT_anisotropy": aniso,
                            "cL_over_cT": decouple, "transverse_degeneracy_gap_111": degen}
        print("  k_fd=%4.2f: c_T[100,110,111,210]=%.3f,%.3f,%.3f,%.3f | aniso=%.3f | c_L/c_T=%.1f | 2T-gap(111)=%.3f"
              % (kfd, cT["100"], cT["110"], cT["111"], cT["210"], aniso, decouple, degen), flush=True)
        if best is None or aniso < best[1]:
            best = (kfd, aniso)
    kfd_best, aniso_best = best
    res["isotropy_best"] = {"kfd": kfd_best, "anisotropy": aniso_best,
                            "kfd_over_kpar": kfd_best / kpar, "cauchy_pred_kfd_half_kax": 0.5}
    R1_ok = aniso_best < 0.05
    b = res["scan"][kfd_best]
    R2_ok = (b["cL_over_cT"] > 5) and (b["transverse_degeneracy_gap_111"] < 0.1)
    res["R1_isotropy_closed"] = bool(R1_ok)
    res["R2_two_transverse_photon"] = bool(R2_ok)
    os.makedirs("out", exist_ok=True); json.dump(res, open("out/stage3b.json", "w"), indent=1)
    print("\n=== CLOSURE ===", flush=True)
    print("R1 ISOTROPY: best k_fd=%.2f gives c_T anisotropy=%.3f (<5%%? %s)" % (kfd_best, aniso_best, R1_ok), flush=True)
    print("R2 PHOTON: at k_fd=%.2f -> 2 transverse branches degenerate (gap %.3f) + longitudinal decoupled "
          "(c_L/c_T=%.1f) => massless vector U(1): %s" % (kfd_best, b["transverse_degeneracy_gap_111"],
                                                          b["cL_over_cT"], R2_ok), flush=True)
    print("STAGE3B_DONE", flush=True)

if __name__ == "__main__":
    main()
