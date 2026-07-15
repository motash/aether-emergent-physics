"""analyze_a4_born_lean.py -- memory-lean A4/hbar_eff reproduction of analyze_a4_born_v2.py.
The full analyzer FFTs all Ns=128 spatial modes -> a 7.6 GB complex array (OOMs on <16 GB RAM).
Only modes 1-6 are used, so here we PROJECT onto just those 6 via a per-mode real DFT
(q_m(t,b) = sum_k rq[t,b,k](cos - i sin)(2*pi*m*k/Ns)/Ns), and load rq/rp one at a time as
float32. Peak RAM ~6 GB; numerically identical to the v2 FFT for the retained modes.
Reproduces: hbar_eff_measured (from Q,P) + per-mode ratio_min_to_floor (the 48-143x A4 result).
Run: python analyze_a4_born_lean.py [state_full.npz]
"""
import numpy as np, sys
STATE = sys.argv[1] if len(sys.argv) > 1 else "harvest_amd_2026-07-12/state_full.npz"
MODES = [1, 2, 3, 4, 5, 6]
z = np.load(STATE)
Q, P = z["Q"], z["P"]; B, Ns, M, _ = Q.shape
Ctil = (Q @ P - P @ Q).sum(1)                                  # (B,M,M) Adler-Millard charge
hbar = float(np.sqrt((np.abs(Ctil) ** 2).sum((1, 2))).mean() / np.sqrt(Ns * M))
del Q, P, Ctil
k = np.arange(Ns, dtype=np.float32)
def proj(arr, m):   # -> (nrec,B) complex64, == np.fft.fft(arr,axis=2)[...,m]/Ns
    cw = (np.cos(2 * np.pi * m * k / Ns) / Ns).astype(np.float32)
    sw = (np.sin(2 * np.pi * m * k / Ns) / Ns).astype(np.float32)
    return (arr @ cw) - 1j * (arr @ sw)
rq = np.asarray(z["rq"], dtype=np.float32)
nrec = int(np.where(np.any(rq != 0.0, axis=(1, 2)))[0].max()) + 1
FQ = {m: proj(rq[:nrec], m) for m in MODES}; del rq
rp = np.asarray(z["rp"], dtype=np.float32)
FP = {m: proj(rp[:nrec], m) for m in MODES}; del rp
tail = slice(nrec // 2, nrec)
print(f"hbar_eff_measured = {hbar:.6f}   (B={B}, Ns={Ns}, M={M}, nrec={nrec})")
for m in MODES:
    qm, pm = FQ[m][tail], FP[m][tail]
    c_m = 2.0 * abs(float(np.mean(np.imag(np.conj(qm) * pm)))); floor = c_m / 2.0
    prods = np.array([float(np.std(f(qm[:, b])) * np.std(f(pm[:, b])))
                      for b in range(B) for f in (np.real, np.imag)])
    rmin = prods.min() / floor
    print(f"  mode {m}: ratio_min_to_floor = {rmin:7.2f}   OVERCLAIM_below_floor = {rmin < 1.0}")
