#!/usr/bin/env python3
"""Stage III (capstone): the ACTUAL Cosserat balls+inextensible-strings medium, EXACT-Gaussian route
(o3-designed+confirmed 2026-07-07). Cubic lattice, continuous ball displacements u; each bond = a stiff
LONGITUDINAL spring (k_par) + soft TRANSVERSE spring (k_perp). E is strictly QUADRATIC -> Boltzmann
weight Gaussian -> every thermal observable is EXACT via the dynamical matrix (no MC; o3 Q1). The
inextensible limit k_par->inf is a parameter scan k_par/k_perp -> large.

For this cubic spring network the dynamical matrix is DIAGONAL:
  s_mu = 2(1-cos k_mu);  D_aa(k) = k_par*s_a + k_perp*(s_tot - s_a),  s_tot=s_x+s_y+s_z.
Equipartition (kT=1): <|u_a(k)|^2> = 1/D_aa(k).
Bond tension (vector U(1) field, o3 Q3): T_a(k) = k_par*(e^{i k_a}-1) u_a(k) => <|T_a(k)|^2> = k_par^2 s_a / D_aa.
Div-free (Gauss law) in the stiff limit => transverse tension structure factor is a PINCH POINT:
  S_perp(q) = sum_a (1 - qhat_a^2) <|T_a(q)|^2>  = FLAT in |q| (pinch point) but DIRECTION-dependent
  (cubic anisotropy = the medium-specific feature the isotropic dimer lacked).
Finite k_par screens with xi = sqrt(k_par/k_perp): S_perp is flat only for |q| < 1/xi; k_par->inf => xi->inf
=> flat to q->0 + unscreened 1/R defect Coulomb (o3 Q2).

TESTS (o3): B pinch point (S_perp flat in |q| along each direction, anisotropic, amplitude ~ kT/k_perp);
C dispersion omega=c|q| with c_L=sqrt(k_par) (longitudinal, decouples as k_par->inf) and c_T=sqrt(k_perp)
(transverse "photon"), + cubic anisotropy; A defect Coulomb: charge propagator -> V(R) ~ 1/R for R<xi.
"""
import numpy as np, json, os, argparse

def grids(L):
    k = 2 * np.pi * np.fft.fftfreq(L)
    KX, KY, KZ = np.meshgrid(k, k, k, indexing="ij")
    s = [2 * (1 - np.cos(KX)), 2 * (1 - np.cos(KY)), 2 * (1 - np.cos(KZ))]
    return (KX, KY, KZ), s

def profile_along(field, L, direction, nmax):
    """S(q) sampled along a lattice direction (e.g. (1,0,0),(1,1,0),(1,1,1)) at q = 2pi/L * h * dir."""
    d = np.array(direction)
    out = []
    for h in range(1, nmax + 1):
        idx = tuple((h * d) % L)
        qmag = 2 * np.pi / L * h * np.linalg.norm(d)
        out.append((float(qmag), float(field[idx])))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=64)
    ap.add_argument("--kperp", type=float, default=1.0)
    ap.add_argument("--ratios", type=str, default="1,10,100,1000,10000")
    a = ap.parse_args()
    L, kperp = a.L, a.kperp
    ratios = [float(x) for x in a.ratios.split(",")]
    (KX, KY, KZ), s = grids(L)
    sx, sy, sz = s
    stot = sx + sy + sz
    kk2 = KX**2 + KY**2 + KZ**2
    q2s = np.where(kk2 > 1e-12, kk2, 1.0)
    qhat = [KX / np.sqrt(q2s), KY / np.sqrt(q2s), KZ / np.sqrt(q2s)]
    res = {"L": L, "kperp": kperp, "ratios": ratios, "scan": {}}
    print("Stage III Cosserat (exact-Gaussian) | L=%d kperp=%g ratios=%s" % (L, kperp, ratios), flush=True)
    for ratio in ratios:
        kpar = ratio * kperp
        Daa = [kpar * s[a] + kperp * (stot - s[a]) for a in range(3)]
        Taa = [np.where(Daa[a] > 1e-12, kpar**2 * s[a] / Daa[a], 0.0) for a in range(3)]  # <|T_a|^2>
        Sperp = sum((1 - qhat[a]**2) * Taa[a] for a in range(3))                          # transverse tension SF
        # B: pinch point -- profile along 3 directions vs |q| (flat => pinch), + anisotropy
        p100 = profile_along(Sperp, L, (1, 0, 0), L // 3)
        p110 = profile_along(Sperp, L, (1, 1, 0), L // 4)
        p111 = profile_along(Sperp, L, (1, 1, 1), L // 6)
        # flatness of the small-|q| part of each profile (pinch point => flat plateau)
        def flat(prof, n=4):
            v = np.array([x[1] for x in prof[:n]]); return float(np.std(v) / max(abs(np.mean(v)), 1e-30)), float(np.mean(v))
        f100, m100 = flat(p110)  # use (110) as a generic off-axis direction (on-axis (100) is a projector node)
        # anisotropy: small-q plateau along (111) vs (110) vs (100)
        aniso_111 = np.mean([x[1] for x in p111[:4]])
        aniso_110 = np.mean([x[1] for x in p110[:4]])
        aniso_100 = np.mean([x[1] for x in p100[:4]])
        # C: dispersion / sound speeds from D_aa at small k along (100): omega_a^2 = D_aa (rho=1)
        # along +x small k: s_x~k^2, s_y=s_z~0 => D_xx~kpar k^2 (long, c_L=sqrt(kpar)); D_yy=D_zz~kperp k^2 (trans, c_T=sqrt(kperp))
        h = 1; ix = (h, 0, 0)
        kmag = 2 * np.pi / L * h
        cL = float(np.sqrt(Daa[0][ix]) / kmag)  # longitudinal branch speed along x
        cT = float(np.sqrt(Daa[1][ix]) / kmag)  # transverse branch speed along x
        # transverse speed along (111) for anisotropy
        i111 = (h, h, h); k111 = 2 * np.pi / L * h * np.sqrt(3)
        # transverse branch along (111): the two modes perp to (111); approx via min eig of diag D at that k
        cT111 = float(np.sqrt(min(Daa[0][i111], Daa[1][i111], Daa[2][i111])) / k111)
        res["scan"][ratio] = {
            "kpar": kpar, "xi_screen": float(np.sqrt(ratio)),
            "pinch_flatness_110": f100, "pinch_plateau_110": m100,
            "aniso_S100": float(aniso_100), "aniso_S110": float(aniso_110), "aniso_S111": float(aniso_111),
            "anisotropy_111_over_110": float(aniso_111 / max(aniso_110, 1e-30)),
            "cL_x": cL, "cT_x": cT, "cT_111": cT111, "cT_aniso_111_over_100": float(cT111 / max(cT, 1e-30)),
            "prof110": p110[:8],
        }
        print("  k||/k_perp=%7g (xi=%6.1f): S_perp(110) plateau=%.4f flat=%.3f | aniso S111/S110=%.3f | "
              "c_L=%.3f c_T=%.3f (c_T aniso 111/100=%.3f)" % (
                  ratio, np.sqrt(ratio), m100, f100, aniso_111 / max(aniso_110, 1e-30), cL, cT,
                  cT111 / max(cT, 1e-30)), flush=True)
    # verdict: pinch point flat at large ratio; anisotropy present; c_L/c_T -> inf as k||->inf (decoupling)
    big = res["scan"][ratios[-1]]
    pinch_ok = big["pinch_flatness_110"] < 0.1
    aniso_ok = abs(big["anisotropy_111_over_110"] - 1.0) > 0.05
    decouple_ok = big["cL_x"] / big["cT_x"] > 5
    res["verdict"] = {"pinch_flat": bool(pinch_ok), "cubic_anisotropy": bool(aniso_ok),
                      "longitudinal_decouples": bool(decouple_ok)}
    os.makedirs("out", exist_ok=True); json.dump(res, open("out/stage3.json", "w"), indent=1)
    print("\n=== VERDICT (stiffest ratio=%g) ===" % ratios[-1], flush=True)
    print("B pinch point FLAT in |q| (dir 110): %s (flatness %.3f)" % (pinch_ok, big["pinch_flatness_110"]), flush=True)
    print("B cubic ANISOTROPY (S111/S110 != 1): %s (%.3f)" % (aniso_ok, big["anisotropy_111_over_110"]), flush=True)
    print("C longitudinal DECOUPLES (c_L/c_T=%.1f as k||->inf): %s" % (big["cL_x"] / big["cT_x"], decouple_ok), flush=True)
    print("C transverse-photon speed c_T=%.3f = sqrt(k_perp)=%.3f ; c_T anisotropy(111/100)=%.3f" % (
        big["cT_x"], np.sqrt(kperp), big["cT_aniso_111_over_100"]), flush=True)
    print("STAGE3_DONE", flush=True)

if __name__ == "__main__":
    main()
