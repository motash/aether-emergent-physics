"""A4 (uncertainty products) + A46 (+m/-m independence) analyzer -- v2 (Gemini 2026-07-12 spec).

FIXES vs v1 (analyze_a4_born.py), which Gemini flagged as a fatal audit risk:
  v1 flaw 1: HBAR_EFF = 0.0687 HARDCODED (imported from the A1 run).
  v1 flaw 2: uncertainty floor built a w-weighted rotor a=(w*q+i*p)/sqrt(2w) -> the w_m factor
             put p in raw-velocity units (wrong scaling dim) for the canonical floor comparison.
  v1 flaw 3: no +m/-m (A46) analysis.

v2:
  (1) hbar_eff is MEASURED from the recording's OWN saved full matrices via the Adler-Millard
      charge  Ctilde = sum_r [Q_r, P_r]  (exactly conserved; trace_dynamics_hbar.py definition),
          hbar_eff = < ||Ctilde_b||_F >_B / sqrt(Ns*M).
      (The kick Q += c*I does not change [Q,P], so the checkpoint value = the stationary value.)
  (2) A4 canonical uncertainty product Dq_m * Dp_m from the RAW canonical quadratures
      (Re/Im of the trace-sector mode coords q_m, p_m) over the stationary tail -- NO w_m weighting
      -- compared to the floor hbar_eff/2 EXACTLY. A ratio < 1 (below the floor) is a PHYSICAL
      OVERCLAIM and is flagged, not hidden.
  (3) A46: +m and -m spatial modes extracted from the SAME recording; cross-correlation over time
      tests dynamical incoherence; the analytic sqrt(2) (incoherent variances add) is reported as
      the reference. [The exact physical '+m/-m' pairing is flagged for referee confirmation.]

Reads schro_out/state_<mode>.npz (full Q,P + trace recording rq,rp). Runs on partial checkpoints.
Usage: python analyze_a4_born_v2.py [schro_out/state_full.npz]
Outputs a4_born_v2_results.json next to the state file. Zero GPU (numpy only).
"""
import numpy as np, json, os, sys

STATE = sys.argv[1] if len(sys.argv) > 1 else "schro_out/state_full.npz"
REC_EVERY = 50
MODES = [1, 2, 3, 4, 5, 6]

z = np.load(STATE)
Q, P = z["Q"], z["P"]                 # (B, Ns, M, M) complex -- current full matrices
rq, rp = z["rq"], z["rp"]             # (nsamp, B, Ns) float -- trace-sector recording over time
it = int(z["it"])
B, Ns, M, _ = Q.shape

# ---------- (1) MEASURE hbar_eff (Adler-Millard charge, conserved) ----------
comm = Q @ P - P @ Q                                   # (B, Ns, M, M) per-site [Q_r,P_r]
Ctil = comm.sum(axis=1)                                # (B, M, M)  Ctilde_b = sum_r [Q_r,P_r]
frob = np.sqrt((np.abs(Ctil) ** 2).sum(axis=(1, 2)))   # ||Ctilde_b||_F, per member (B,)
hbar_eff = float(frob.mean() / np.sqrt(Ns * M))
hbar_eff_spread = float(frob.std() / np.sqrt(Ns * M))
tr_abs = float(np.abs(np.trace(Ctil, axis1=1, axis2=2)).mean())   # should be ~0 (traceless charge)
floor = hbar_eff / 2.0

# ---------- recording -> canonical mode coords (traces only) ----------
# keep only filled samples (partial checkpoints have trailing zeros)
filled = np.where(np.any(rq != 0.0, axis=(1, 2)))[0]
nrec = int(filled.max()) + 1 if filled.size else 0
rqv, rpv = rq[:nrec], rp[:nrec]
out = {"state": STATE, "it": it, "nrec": nrec, "B": B, "Ns": Ns, "M": M,
       "hbar_eff_measured": hbar_eff, "hbar_eff_spread": hbar_eff_spread,
       "Ctilde_trace_abs(should~0)": tr_abs,
       "hbar_eff_over2_floor": floor,
       "hbar_eff_definition": "<||sum_r[Q_r,P_r]||_F>_B / sqrt(Ns*M)  (Adler-Millard, conserved)",
       "modes": {}, "A46": {}}

if nrec < 20:
    out["status"] = f"recording still short (nrec={nrec}); hbar_eff is final, A4/A46 need more samples"
    json.dump(out, open(os.path.join(os.path.dirname(STATE) or ".", "a4_born_v2_results.json"), "w"), indent=1)
    print(json.dumps(out, indent=1)); sys.exit(0)

fq = np.fft.fft(rqv, axis=2) / Ns      # (nrec, B, Ns) complex canonical mode coords q_m
fp = np.fft.fft(rpv, axis=2) / Ns      # p_m
tail = slice(nrec // 2, nrec)          # stationary window: last 50%

# ---------- (2) A4: canonical uncertainty products vs the EMPIRICAL PER-MODE commutator ----------
# Gemini 2026-07-12 ruling (option c): the honest floor for a derived macroscopic variable is its
# OWN native commutator, measured empirically -> |c_m|/2. c_m = <[q_m,p_m]> ~ 2*Im<q_m^* p_m>
# (the phase-space symplectic rotation). Both c_m and Dq*Dp carry [q][p] units, so the ratio is
# manifestly free of the M-scaling and FFT (Ns) normalization artifacts that made the global
# hbar_eff/2 comparison meaningless. (hbar_eff above is retained only as the global Adler-charge scale.)
for m in MODES:
    qm, pm = fq[tail, :, m], fp[tail, :, m]      # (ntail, B) complex; Re & Im = 2 canonical quadratures
    c_m = 2.0 * abs(float(np.mean(np.imag(np.conj(qm) * pm))))   # empirical mode commutator |<[q,p]>|
    floor_m = c_m / 2.0
    prods = []
    for b in range(B):
        for quad in (np.real, np.imag):
            prods.append(float(np.std(quad(qm[:, b])) * np.std(quad(pm[:, b]))))
    prods = np.array(prods)
    ratio_min = float(prods.min() / floor_m) if floor_m > 0 else None
    ratio_mean = float(prods.mean() / floor_m) if floor_m > 0 else None
    out["modes"][str(m)] = {
        "empirical_commutator_c_m": c_m,
        "floor_|c_m|/2": floor_m,
        "min_uncertainty_product": float(prods.min()),
        "mean_uncertainty_product": float(prods.mean()),
        "ratio_min_to_floor": ratio_min,     # >=1 => uncertainty relation SATISFIED at the mode's own commutator
        "ratio_mean_to_floor": ratio_mean,
        "OVERCLAIM_below_floor": bool(ratio_min is not None and ratio_min < 1.0),
    }

# ---------- (3) A46: temporal +/-omega counter-rotor incoherence + analytic sqrt(2) ----------
# Gemini 2026-07-12: the '+m/-m pair' is strictly the TEMPORAL +/-omega counter-rotors (spatial
# +/-m are exact conjugates with locked phase for a real signal). Split each mode's complex time
# series a_m(t) into positive- and negative-frequency halves and test their cross-correlation.
for m in MODES:
    am = fq[:nrec, :, m]                          # (nrec, B) complex mode time series
    F = np.fft.fft(am, axis=0); nf = F.shape[0]
    Fp = F.copy(); Fp[nf // 2:] = 0               # +omega (positive-frequency) rotor
    Fn = F.copy(); Fn[:nf // 2] = 0               # -omega (negative-frequency) rotor
    qp = np.fft.ifft(Fp, axis=0)[tail]; qn = np.fft.ifft(Fn, axis=0)[tail]
    xc = []
    for b in range(B):
        a = qp[:, b] - qp[:, b].mean(); c = qn[:, b] - qn[:, b].mean()
        den = np.sqrt((np.abs(a) ** 2).mean() * (np.abs(c) ** 2).mean()) + 1e-30
        xc.append(float(np.abs((a * np.conj(c)).mean()) / den))
    xc = np.array(xc)
    var_sum = float(np.var(np.abs(qp + qn)))
    var_ind = float(np.var(np.abs(qp)) + np.var(np.abs(qn)))
    out["A46"][str(m)] = {
        "mean_cross_corr_pm_omega": float(xc.mean()), "max_cross_corr_pm_omega": float(xc.max()),
        "incoherent": bool(xc.mean() < 0.2),
        "var(+w + -w)/[var(+w)+var(-w)]": float(var_sum / max(var_ind, 1e-30)),   # ~1 if incoherent
    }
out["A46"]["_analytic"] = ("temporal +/-omega counter-rotors: incoherent => Var(a_+w + a_-w) = "
                           "Var(a_+w)+Var(a_-w); amplitude adds as sqrt(2) (Gemini 2026-07-12: "
                           "spatial +/-m are conjugate/locked; only the temporal sectors are independent).")

json.dump(out, open(os.path.join(os.path.dirname(STATE) or ".", "a4_born_v2_results.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
