"""Paper A A38 (desk recompute, 2026-07-12): Gamma_1(M=16) linewidth by DIRECT HWHM fit on the
archived bath spectrum (Prony/ESPRIT ruled unusable, L219). The kicked trace mode x=TrQ/sqrt(M)
has its k=1 spectral peak Skx_1 at omega_1; the coherence-decay linewidth Gamma_1 is the width of
that peak. Reads bath_spectra_v2/spectra_m16.npz (keys: w, Skx_1, ...). numpy only, zero GPU.
"""
import numpy as np, json, os

NPZ = r"F:/AetherResearch/Claude/Phase6_Derivations/sim/results/kaggle/bath_spectra_v2/bath_out/spectra_m16.npz"
z = np.load(NPZ)
w = z["w"]; S = z["Skx_1"].copy()                 # k=1-projected x spectrum (peaks at omega_1)
S[0] = 0.0                                         # kill DC
pk = int(np.argmax(S)); w_pk = float(w[pk]); S_pk = float(S[pk])
half = S_pk / 2.0
# walk left/right from the peak to the half-max crossings (linear interpolation)
def cross(idx, step):
    i = idx
    while 0 < i < len(S) - 1 and S[i] > half:
        i += step
    # interpolate between i and i-step
    j = i - step
    if S[i] == S[j]:
        return float(w[i])
    f = (half - S[j]) / (S[i] - S[j])
    return float(w[j] + f * (w[i] - w[j]))
w_lo = cross(pk, -1); w_hi = cross(pk, +1)
fwhm = abs(w_hi - w_lo); hwhm = fwhm / 2.0
res = {"claim": "A38 Gamma_1(M=16) trace-mode coherence linewidth (direct HWHM fit)",
       "source": os.path.basename(NPZ), "spectrum": "Skx_1 (k=1 x-mode PSD)",
       "omega_1_peak": w_pk, "peak_height": S_pk,
       "FWHM": fwhm, "Gamma_1_HWHM": hwhm,
       "w_halfmax_lo": w_lo, "w_halfmax_hi": w_hi,
       "method": "direct spectral half-maximum width (Prony/ESPRIT unusable per L219)"}
out = r"F:/AetherResearch/Papers/PaperA_EmergentHbar/sims/adler_bath_spectra/A38_gamma1_hwhm_2026-07-12.json"
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res, indent=1))
