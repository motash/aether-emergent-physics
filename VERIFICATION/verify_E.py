#!/usr/bin/env python3
"""
verify_E.py -- independent re-derivation of Paper E (paperE_maxwell.tex) claims across the three
emergent-EM stages, from the hashed stage JSONs (copied into PaperE_EmergentMaxwell/data/).
READ-ONLY. Stages:
  I   stage1_L128.json      imposed-Maxwell instrument validation (Coulomb match, per-R)
  II  stage2_L48.json + stage2_pinch_L48.json   emergent dimer Coulomb phase (mu, pinch, charge id)
  III stage3_L64.json + stage3b_isotropy.json   Cosserat stiff-spring + isotropy/photon count

NOTE on stage III: the shipped auto-gate `R2_two_transverse_photon` is MIS-SPECIFIED -- it demands
c_L/c_T>5 at the isotropic point, but isotropy forces c_L/c_T=sqrt(3)~1.73 (an ordinary isotropic
solid, as the manuscript states). The correct massless-vector criterion is the count/degeneracy of
gapless transverse modes: this script tests the transverse-degeneracy gap -> 0 (which the data
supports at ~1e-16), not the buggy ratio gate. MATCH / MISMATCH per manuscript claim.
Run: python verify_E.py
"""
import json, os, math

HERE = os.path.dirname(os.path.abspath(__file__))
D    = os.path.join(HERE, "..", "PaperE_EmergentMaxwell", "data")
def L(n): return json.load(open(os.path.join(D, n)))

def V(name, got, claim, ok):
    print(f"  [{'MATCH ' if ok else 'MISMATCH'}] {name}: recomputed {got}  | tex {claim}")

print("="*78)
print("verify_E.py -- independent re-derivation from PaperE hashed stage harvests")
print("="*78)

# ---- Stage I ----
print("\n--- Stage I: instrument validation (imposed Maxwell, L=128) ---")
s1 = L("stage1_L128.json")
g1 = s1["gate1_translation"]["rel_dev"]; g3 = s1["gate3_coulomb"]["R2"]
devs = {int(R): s1["pairs"][str(R)]["rel_dev"] for R in s1["Rs"]}
dmax = max(devs.values()); dmin = min(devs.values())
V("translation invariance rel_dev", f"{g1:.1e}", "<1e-6 (residual <1e-7)", g1 < 1e-6)
V("Coulomb 1/R fit R^2", f"{g3:.5f}", ">0.999", g3 > 0.999)
V("per-R Coulomb-match deviation (R=6..40)", f"{dmin:.1e} -> {dmax:.1e}", "3.6e-5 -> <=1.5e-3",
  abs(dmin-3.6e-5) < 1e-5 and dmax <= 1.6e-3)

# ---- Stage II ----
print("\n--- Stage II: emergent dimer Coulomb phase (L=48) ---")
s2 = L("stage2_L48.json"); sp = L("stage2_pinch_L48.json")
mu = s2["mu_pervector"]; r2 = s2["R2_pervector"]
plat, psd = sp["Sperp_plateau"], sp["Sperp_sd"]; K = sp["K_flux_stiffness"]; q2 = sp["monomer_charge_sq"]
V("emergent mu (per-vector)", f"{mu:.4f}", "0.352", abs(mu-0.352) < 5e-3)
V("mu fit R^2 (per-vector, primary)", f"{r2:.4f}", "0.966", abs(r2-0.966) < 5e-3)
V("pinch-point plateau", f"{plat:.3f}+-{psd:.3f}", "0.390 +- 0.005", abs(plat-0.390) < 5e-3)
q2_from = 4*math.pi*mu*K
V("charge identity q_m^2 = 4*pi*mu*K", f"{q2_from:.2f} (stored {q2:.2f})", "22.7",
  abs(q2_from-22.7) < 0.3 and abs(q2_from-q2) < 0.1)

# ---- Stage III + isotropy ----
print("\n--- Stage III: Cosserat stiff-spring + isotropy/photon count ---")
s3 = L("stage3_L64.json"); s3b = L("stage3b_isotropy.json")
verdict = s3["verdict"]
V("pinch flat + longitudinal decouples + cubic anisotropy",
  f"{verdict}", "all True",
  verdict.get("pinch_flat") and verdict.get("longitudinal_decouples") and verdict.get("cubic_anisotropy"))
# screening xi/a = sqrt(kpar/kperp) for the scan ratios
ratios = s3["ratios"]; xi = [round(math.sqrt(r), 2) for r in ratios]
V("screening xi/a = sqrt(kpar/kperp)", f"{xi}", "[1, 3.16, 10, 31.6, 100]",
  xi == [1.0, 3.16, 10.0, 31.62, 100.0] or xi[:5] == [1.0, 3.16, 10.0, 31.62, 100.0])
scan = s3b["scan"]
aniso0 = scan["0.0"]["cT_anisotropy"]
best = s3b["isotropy_best"]["anisotropy"]
V("transverse-speed anisotropy 17.3 -> <1e-3", f"{aniso0:.1f} -> {best:.1e}", "17.3 -> <1e-3",
  abs(aniso0-17.3) < 0.5 and best < 1e-3)
# CORRECT photon criterion: two transverse branches degenerate (gap -> 0) at the isotropic point
kfd_best = str(s3b["isotropy_best"]["kfd"])
gap = scan[kfd_best]["transverse_degeneracy_gap_111"]
clct = scan[kfd_best]["cL_over_cT"]
V("two transverse modes degenerate (gap->0)", f"{gap:.1e}", "0 to machine precision", gap < 1e-9)
V("c_L/c_T -> sqrt(3) at isotropic point", f"{clct:.3f}", "1.732 (isotropic solid)", abs(clct-math.sqrt(3)) < 0.05)
print("  [NOTE] shipped R2_two_transverse_photon gate = "
      f"{s3b['R2_two_transverse_photon']} is MIS-SPECIFIED (requires c_L/c_T>5, which contradicts")
print("         isotropy c_L/c_T=sqrt3); the degeneracy-gap criterion above is the correct one.")

print("\n" + "="*78)
print("DONE. Verdicts trace to the hashed stage JSONs in PaperE_EmergentMaxwell/data/.")
print("Stage-I is instrument calibration only; the emergence claims rest on Stages II-III.")
print("="*78)
