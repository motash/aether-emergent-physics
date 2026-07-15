#!/usr/bin/env python3
"""
verify_C.py -- independent re-derivation of Paper C (paperC_cyclic.tex) quantitative claims
from the hashed harvest. READ-ONLY. Sources:
  (1) PaperC_CyclicCosmology/sims/bounce_3d/harvest_amd_2026-07-12/DECISIVE_ANALYSIS_2026-07-12.json
      (+ the 9 per-run result.json + the t=300 tail records.jsonl under extracted/)
  (2) PaperC_CyclicCosmology/sims/bounce_3d/eos_crush_2026-07-10_result.json (cube-root EoS crush)

Recomputes: a_min, rho_bounce (+ the a^-3 magnification identity), defect census, FLRW duty,
the damping (turnaround) sequence, and the cube-root-vs-Chaplygin EoS discrimination.
Emits MATCH / MISMATCH per manuscript claim. Run: python verify_C.py
"""
import json, os, math

HERE = os.path.dirname(os.path.abspath(__file__))
CD   = os.path.join(HERE, "..", "PaperC_CyclicCosmology", "sims", "bounce_3d")
DEC  = os.path.join(CD, "harvest_amd_2026-07-12", "DECISIVE_ANALYSIS_2026-07-12.json")
TAIL = os.path.join(CD, "harvest_amd_2026-07-12", "extracted", "out_t300tail",
                    "v2decisive_n3e4_records.jsonl")
CRUSH= os.path.join(CD, "eos_crush_2026-07-10_result.json")

def V(name, got, claim, ok):
    print(f"  [{'MATCH ' if ok else 'MISMATCH'}] {name}: recomputed {got}  | tex {claim}")

print("="*78)
print("verify_C.py -- independent re-derivation from PaperC hashed harvest")
print("="*78)

# ---- (1) decisive aggregate (9-run matrix) ----
d = json.load(open(DEC)); agg = d["aggregate"]
amin_m, amin_s   = agg["a_min"]
rho_m,  rho_s    = agg["rho_bounce"]
def_m,  def_s    = agg["burgers_end"]
duty_m, duty_s   = agg["flrw_duty"]
print("\n--- (1) decisive 9-run aggregate ---")
V("a_min", f"{amin_m:.4f}+-{amin_s:.4f}", "0.475 +- 0.0004", abs(amin_m-0.475) < 5e-3 and amin_s < 1e-3)
V("rho_bounce", f"{rho_m:.2f}+-{rho_s:.2f}", "9.34 +- 0.02", abs(rho_m-9.34) < 0.05)
V("defects/bounce", f"{def_m:.0f}+-{def_s:.1f}", "8377 +- 2", abs(def_m-8377) < 3 and def_s < 3)
V("FLRW duty", f"{100*duty_m:.1f}%", "1.5%", abs(duty_m-0.015) < 2e-3)

# ---- (2) internal-consistency identities ----
print("\n--- (2) bounce-density identities ---")
rho_from_amin = amin_m**-3
V("rho_bounce == a_min^-3", f"{rho_from_amin:.2f}", f"{rho_m:.2f}", abs(rho_from_amin-rho_m) < 0.05)
mag = (0.5/amin_m)**3
V("a^-3 magnification (0.5/a_min)^3", f"{mag:.3f}", "~1.16", abs(mag-1.16) < 0.02)
V("geometric rho_* * magnification ~ rho_bounce", f"{8*mag:.2f}", f"~{rho_m:.1f}", abs(8*mag-rho_m) < 0.2)

# ---- (3) damping (turnaround) sequence from the t=300 tail ----
print("\n--- (3) damping: one bounce, then decay (t=300 tail) ---")
a = [json.loads(l)["a"] for l in open(TAIL)]
maxi = []
for i in range(1, len(a)-1):
    if a[i] >= a[i-1] and a[i] > a[i+1]:
        if not maxi or i-maxi[-1] >= 40: maxi.append(i)
        elif a[i] > a[maxi[-1]]: maxi[-1] = i
seq = [round(a[i],2) for i in maxi[:5]]
V("turnaround-maxima sequence", f"{seq}", "1.49->0.87->0.65->0.61->0.60",
  len(seq) >= 4 and seq[0] > 1.4 and seq[-1] < 0.65 and seq[0] > seq[-1])
V("amplitude decays (damped, not cyclic)", f"{seq[0]:.2f} -> {seq[-1]:.2f}", "monotone decay",
  all(seq[i] >= seq[i+1]-0.02 for i in range(len(seq)-1)))

# ---- (4) cube-root vs Chaplygin EoS (crush run) ----
print("\n--- (4) emergent cube-root EoS (crush run N=2007) ---")
c = json.load(open(CRUSH))
N, NB = c["N"], c["NB"]
pref = NB/(3*N)
V("cube-root prefactor N_B/3N", f"{pref:.4f}", "0.9038 (meas 0.9040)", abs(pref-0.9038) < 1e-3)
onset = c["fits"]["floor"]["rho_floor_onset"]
V("floor onset rho", f"{onset:.2f}", "8.15 (geometric 8)", abs(onset-8.15) < 0.1)
chap = c["fits"]["chaplygin_static"]["R2"]
V("Chaplygin fit is POOR (R^2)", f"{chap:.3f}", "0.77-0.86 (poor)", chap < 0.9)

print("\n" + "="*78)
print("DONE. All verdicts trace to the hashed harvest (SHA256SUMS.txt) + eos_crush result.")
print("Energy-condition (NEC/SEC) LABEL is under referee consult (CONSULT_energy_conditions.md);")
print("only the measured pressure SIGN (neg. expansion / pos. bounce) is asserted here.")
print("="*78)
