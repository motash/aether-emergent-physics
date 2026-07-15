"""Linear-regime trace-mode linewidth Gamma_1(M) via matrix-pencil / ESPRIT super-resolution
(o3-designed 2026-07-06). Replaces the compute-infeasible brute-force FFT linewidth: resolves
Gamma down to ~1e-6 from a short UNKICKED thermal record.

o3 protocol (verbatim):
  observable  a1(t) = TrQ_{k=1}(t) + i TrP_{k=1}(t)  (complex rotor, one scalar/sample)
  record      1e5 steps, sample every 10 -> N=1e4, dt=5e-3 => Δt=0.05, T=500 (~110 periods)
  ESPRIT      Hankel L=N/2, model order r=2, SVD cut keep sigma>=1e-3*sigma1
  extract     z = ln(pole)/Δt ; omega=Im z, gamma=-Re z ; pick pole nearest omega_1
  validate    M=16 must give |gamma - 2.6e-4| <= 0.6e-4; if fail, double record once and retry
  fit         Gamma ∝ M^alpha over M=16,32,64
Ensemble B members averaged at the estimator level (fit each member, report mean+/-std).

Run (Lightning T4 / any CUDA):  python adler_prony_linewidth.py
"""
import numpy as np, json, os, time
import torch

M_LIST = [16, 32, 64]
Ns, B = 64, 8
W2, LAM, G, DT = 1.0, 6.0, 0.5, 5e-3
TTH = 2000.0
REC_EVERY = 10
N_SAMP = 10000          # -> 1e5 record steps
GAMMA1_16_REF = 2.6e-4  # FFT HWHM to validate against
OUT = "prony_out"

def herm(A): return (A + A.mH) * 0.5
def force(Q, M):
    Q2 = Q @ Q
    F = -(W2 * Q) - (4.0 * LAM / M) * (Q2 @ Q)
    return F + 2.0 * G * (torch.roll(Q, 1, 1) + torch.roll(Q, -1, 1) - 2.0 * Q)

def init_state(M, dev, seed=11):
    rs = np.random.RandomState(seed)
    def rh():
        A = rs.standard_normal((B, Ns, M, M)) + 1j*rs.standard_normal((B, Ns, M, M))
        return (0.6/np.sqrt(M))*(A + np.conj(np.swapaxes(A, -2, -1)))*0.5
    return (torch.as_tensor(rh().astype(np.complex64), device=dev),
            torch.as_tensor(rh().astype(np.complex64), device=dev))

@torch.no_grad()
def run_record(M, dev, nsamp):
    Q, P = init_state(M, dev)
    F = force(Q, M)
    nst_th = int(TTH/DT)
    for it in range(nst_th):
        P = P + 0.5*DT*F; Q = Q + DT*P; F = force(Q, M); P = P + 0.5*DT*F
        if (it+1) % 50 == 0: Q = herm(Q); P = herm(P)
    # record complex k=1 projection of the trace fields
    ph = torch.exp(-2j*np.pi*torch.arange(Ns, device=dev, dtype=torch.float32)/Ns).to(torch.complex64)
    a1 = np.empty((nsamp, B), np.complex128)
    for i in range(nsamp):
        for _ in range(REC_EVERY):
            P = P + 0.5*DT*F; Q = Q + DT*P; F = force(Q, M); P = P + 0.5*DT*F
        if (i+1) % 50 == 0: Q = herm(Q); P = herm(P)
        trQ = torch.diagonal(Q, dim1=-2, dim2=-1).sum(-1)   # (B,Ns) complex (trace of Hermitian ~ real)
        trP = torch.diagonal(P, dim1=-2, dim2=-1).sum(-1)
        xk = (trQ.real.to(torch.complex64) @ ph) / Ns        # (B,) complex
        pk = (trP.real.to(torch.complex64) @ ph) / Ns
        a1[i] = (xk + 1j*pk).cpu().numpy()
    return a1                                                # (nsamp, B)

def matrix_pencil(y, dt, r=2, sv_cut=1e-3):
    """ESPRIT/matrix-pencil poles of a sum of r damped complex exponentials in y[n]."""
    N = len(y); L = N // 2
    H = np.empty((L, N-L+1), np.complex128)
    for c in range(N-L+1):
        H[:, c] = y[c:c+L]
    U, S, _ = np.linalg.svd(H, full_matrices=False)
    keep = max(int(np.sum(S >= sv_cut*S[0])), r)
    Ur = U[:, :max(keep, r)][:, :r]                          # signal subspace, r columns
    U1, U2 = Ur[:-1], Ur[1:]
    Z = np.linalg.pinv(U1) @ U2
    poles = np.linalg.eigvals(Z)
    z = np.log(poles) / dt
    return z                                                 # complex rates: omega=Im, gamma=-Re

def fit_gamma(a1_member, dt, w_expect):
    z = matrix_pencil(a1_member - a1_member.mean(), dt, r=2)
    # choose the pole whose |omega| is closest to the expected mode frequency, positive gamma
    cand = [(abs(abs(zi.imag) - w_expect), -zi.real, abs(zi.imag)) for zi in z]
    cand.sort()
    _, gamma, omega = cand[0]
    return float(gamma), float(omega)

def measure(M, dev, nsamp, w_expect):
    a1 = run_record(M, dev, nsamp)
    dts = DT*REC_EVERY
    gam, om = [], []
    for b in range(B):
        try:
            g, w = fit_gamma(a1[:, b], dts, w_expect)
            if np.isfinite(g): gam.append(abs(g)); om.append(w)
        except Exception: pass
    gam = np.array(gam)
    # robust: median +/- MAD-based std
    return dict(M=M, nsamp=nsamp, gamma_med=float(np.median(gam)),
                gamma_mean=float(np.mean(gam)), gamma_std=float(np.std(gam)),
                omega_med=float(np.median(om)), n_ok=len(gam))

def main():
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    torch.set_num_threads(os.cpu_count() or 4)
    os.makedirs(OUT, exist_ok=True)
    # expected omega_1 from tadpole dispersion: w1^2 = 1.00963 + 12*lam*c/M, c~0.25
    def w1_expect(M): return float(np.sqrt(1.00963 + 12*LAM*0.25/M))
    t0 = time.time(); res = {}
    # M=16 first with the validation gate
    print("=== M=16 (validation) ===", flush=True)
    r16 = measure(16, dev, N_SAMP, w1_expect(16))
    print(json.dumps(r16), flush=True)
    if abs(r16["gamma_med"] - GAMMA1_16_REF) > 0.6e-4:
        print("VALIDATION MISS -> doubling record once", flush=True)
        r16 = measure(16, dev, 2*N_SAMP, w1_expect(16))
        print(json.dumps(r16), flush=True)
    res[16] = r16
    gate_ok = abs(r16["gamma_med"] - GAMMA1_16_REF) <= 0.6e-4
    print(f"VALIDATION GATE (|g-2.6e-4|<=0.6e-4): {'PASS' if gate_ok else 'FAIL'}", flush=True)
    for M in [32, 64]:
        print(f"=== M={M} ===", flush=True)
        res[M] = measure(M, dev, N_SAMP, w1_expect(M))
        print(json.dumps(res[M]), flush=True)
    Ms = np.array(sorted(res)); gs = np.array([res[m]["gamma_med"] for m in Ms])
    alpha = float(np.polyfit(np.log(Ms), np.log(gs), 1)[0])
    out = {"gate_pass": bool(gate_ok), "gamma1_16_ref": GAMMA1_16_REF,
           "per_M": {int(m): res[m] for m in res}, "alpha_linear_regime": alpha,
           "gamma_by_M": {int(m): res[m]["gamma_med"] for m in Ms},
           "elapsed_s": time.time()-t0}
    json.dump(out, open(f"{OUT}/prony_linewidth.json", "w"), indent=1)
    print("PRONY DONE alpha=%.3f (linear-regime linewidth exponent); expected ~-2.7" % alpha, flush=True)
    print(json.dumps(out["gamma_by_M"]), flush=True)

if __name__ == "__main__":
    main()
