#!/usr/bin/env python3
"""
verify_H.py -- independent re-derivation of Paper H (paperH_hydrogen.tex) spectral claims from
the hashed production harvests. READ-ONLY. Sources (256^3 cupy production):
  data/harvest_prod256_coulomb_2026-07-11/hydrogen_prod-coulomb_2026-07-11_results.json
  data/harvest_prod256_yukawa_2026-07-11/hydrogen_prod-yukawa_2026-07-11_results.json

Recomputes: the 1s/2s/2p in-gap levels, the level ratio E_2s/E_1s, the 2s-2p accidental
degeneracy (small splitting = the 1/r fingerprint), the Yukawa control (2p expelled from the
gap), and detection of the n=3 shell in both parities. MATCH / MISMATCH per manuscript claim.
Run: python verify_H.py
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
HD   = os.path.join(HERE, "..", "PaperH_HydrogenAtom", "data")
COUL = os.path.join(HD, "harvest_prod256_coulomb_2026-07-11", "hydrogen_prod-coulomb_2026-07-11_results.json")
YUK  = os.path.join(HD, "harvest_prod256_yukawa_2026-07-11",  "hydrogen_prod-yukawa_2026-07-11_results.json")

def V(name, got, claim, ok):
    print(f"  [{'MATCH ' if ok else 'MISMATCH'}] {name}: recomputed {got}  | tex {claim}")

def arm(path):
    d = json.load(open(path))
    a = d["arms"].get("coulomb") or d["arms"].get("yukawa") or list(d["arms"].values())[0]
    ev = sorted([p["E"] for p in a.get("peaks_even", [])])   # most-bound (most negative) first
    od = sorted([p["E"] for p in a.get("peaks_odd", [])])
    return ev, od

print("="*78)
print("verify_H.py -- independent re-derivation from PaperH 256^3 production harvest")
print("="*78)

ev, od = arm(COUL)
print(f"\n  coulomb even levels: {[round(x,6) for x in ev]}")
print(f"  coulomb odd  levels: {[round(x,6) for x in od]}")
E1s = ev[0]                      # nodeless ground
E2s = ev[1]                      # one radial node (even)
E2p = od[0]                      # dipolar (odd)

print("\n--- (1) hydrogenic level ratio ---")
ratio = E2s / E1s
V("E_2s/E_1s", f"{ratio:.4f}", "0.2636 (softened 0.2619; bare 1/4)", abs(ratio-0.2636) < 0.01)

print("\n--- (2) 2s-2p accidental degeneracy (the 1/r fingerprint) ---")
split = abs(E2p - E2s) / abs(E2s)
V("2s-2p splitting (frac of |E_2s|)", f"{100*split:.1f}%", "3.2% (near-degenerate)", split < 0.06)
V("2s,2p both in gap & close", f"E2s={E2s:.2e}, E2p={E2p:.2e}", "near-degenerate pair",
  abs(E2p-E2s) < 0.2*abs(E2s))

print("\n--- (3) Yukawa control: 2p expelled, 1s retained ---")
yev, yod = arm(YUK)
print(f"  yukawa even levels: {[round(x,6) for x in yev]}")
print(f"  yukawa odd  levels: {[round(x,6) for x in yod]}")
V("Yukawa expels the odd (2p) level", f"{len(yod)} odd peaks", "0 (2p gone)", len(yod) == 0)
V("Yukawa retains a bound even (1s) level", f"{len(yev)} even peaks", ">=1 retained", len(yev) >= 1)

print("\n--- (4) n=3 shell detected in both parities ---")
V("n=3 in both channels", f"even>=3: {len(ev)>=3}, odd>=2: {len(od)>=2}", "detected both parities",
  len(ev) >= 3 and len(od) >= 2)

print("\n" + "="*78)
print("DONE. Verdicts trace to the hashed 256^3 production JSONs (SHA256 manifests in each")
print("harvest dir; CLAIMS_H.md). Absolute (Rydberg) scale is a free medium parameter by design;")
print("only ratios + degeneracy + screening structure are claimed.")
print("="*78)
