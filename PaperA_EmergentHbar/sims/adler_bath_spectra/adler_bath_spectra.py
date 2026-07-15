"""D3b — bath spectral functions for the golden-rule gamma(M) derivation (o3-consulted design).

Records, in the UNKICKED thermal state of the batched Adler chain
    H = sum_r Tr[P^2/2 + w2 Q^2/2 + (lam/M) Q^4] + g sum_r Tr[(Q_{r+1}-Q_r)^2],
the per-site time series of the two bath operators that couple to the trace mode x = TrQ/sqrt(M)
after the decomposition Q = (x/sqrt(M)) Id + Qt (Qt traceless):
    O2(t) = Tr Qt^2   (quadratic channel,  H_int = (6 lam/M^2)   x^2 O2)
    O3(t) = Tr Qt^3   (cubic channel,      H_int = (4 lam/M^1.5) x  O3)
plus x(t) itself (thermal omega_1 cross-check). Outputs one-sided power spectra
S_O(omega) = |FFT(dO)|^2 * dts / nsamp averaged over sites+members, and the golden-rule
prediction gamma_GR(M) = (16 lam^2 / M^3) * S_O3(omega_1) / (2 omega_1) for the collapse test
against the measured gamma(M) = 0.1097/0.0566/0.0395/0.0139 series.

Machine-A background run:  python adler_bath_spectra.py --M 16   (repeat 24, 32)
"""
import numpy as np, json, os, time, argparse
import torch

OUT = "bath_out"

def herm(A):
    return (A + A.mH) * 0.5

def force(Q, w2, lam, g, M):
    Q2 = Q @ Q
    F = -(w2 * Q) - (4.0 * lam / M) * (Q2 @ Q)
    return F + 2.0 * g * (torch.roll(Q, 1, 1) + torch.roll(Q, -1, 1) - 2.0 * Q)

def init_state(B, Ns, M, seed):
    rs = np.random.RandomState(seed)              # same stream as the main sim
    def rh():
        A = rs.standard_normal((B, Ns, M, M)) + 1j * rs.standard_normal((B, Ns, M, M))
        return (0.6 / np.sqrt(M)) * (A + np.conj(np.swapaxes(A, -2, -1))) * 0.5
    return (torch.as_tensor(rh().astype(np.complex64)),
            torch.as_tensor(rh().astype(np.complex64)))

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=int, required=True)
    ap.add_argument("--Ns", type=int, default=64)
    ap.add_argument("--B", type=int, default=4)
    ap.add_argument("--tth", type=float, default=2000.0)
    ap.add_argument("--trec", type=float, default=4000.0)
    ap.add_argument("--rec_every", type=int, default=10)
    args = ap.parse_args()
    M, Ns, B = args.M, args.Ns, args.B
    w2, lam, g, dt = 1.0, 6.0, 0.5, 5e-3
    dts = dt * args.rec_every
    nst_th, nst_rec = int(args.tth / dt), int(args.trec / dt)
    nsamp = nst_rec // args.rec_every
    os.makedirs(OUT, exist_ok=True)
    torch.set_num_threads(os.cpu_count() or 8)
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"BATH SPECTRA M={M} Ns={Ns} B={B} tth={args.tth:g} trec={args.trec:g} "
          f"dts={dts} nsamp={nsamp} dev={dev}", flush=True)

    Q, P = init_state(B, Ns, M, seed=11)
    Q, P = Q.to(dev), P.to(dev)
    F = force(Q, w2, lam, g, M)
    t0 = time.time()
    for it in range(nst_th):                       # thermalize (no recording)
        P = P + (0.5*dt)*F; Q = Q + dt*P; F = force(Q, w2, lam, g, M); P = P + (0.5*dt)*F
        if (it+1) % 50 == 0: Q = herm(Q); P = herm(P)
        if (it+1) % 100000 == 0: print(f"  th {it+1}/{nst_th} ({time.time()-t0:,.0f}s)", flush=True)
    print(f"  thermalized ({time.time()-t0:,.0f}s)", flush=True)

    eyeM = torch.eye(M, dtype=torch.complex64, device=dev)
    rx  = np.zeros((nsamp, B, Ns), np.float32)     # x = TrQ/sqrt(M)
    rO2 = np.zeros((nsamp, B, Ns), np.float32)     # Tr Qt^2
    rO3 = np.zeros((nsamp, B, Ns), np.float32)     # Tr Qt^3
    i = 0
    for it in range(nst_rec):
        P = P + (0.5*dt)*F; Q = Q + dt*P; F = force(Q, w2, lam, g, M); P = P + (0.5*dt)*F
        if (it+1) % 50 == 0: Q = herm(Q); P = herm(P)
        if (it+1) % args.rec_every == 0:
            trQ = torch.diagonal(Q, dim1=-2, dim2=-1).sum(-1).real
            Qt = Q - (trQ.to(torch.complex64)[..., None, None]/M) * eyeM
            Qt2 = Qt @ Qt
            rx[i]  = (trQ / np.sqrt(M)).cpu().numpy()
            rO2[i] = torch.diagonal(Qt2, dim1=-2, dim2=-1).sum(-1).real.cpu().numpy()
            rO3[i] = torch.diagonal(Qt2 @ Qt, dim1=-2, dim2=-1).sum(-1).real.cpu().numpy()
            i += 1
        if (it+1) % 100000 == 0: print(f"  rec {it+1}/{nst_rec} ({time.time()-t0:,.0f}s)", flush=True)
    print(f"  recorded ({time.time()-t0:,.0f}s)", flush=True)

    w = 2*np.pi*np.fft.rfftfreq(nsamp, d=dts)
    def spec(r):                                    # one-sided PSD, site+member averaged (local)
        d = r - r.mean(axis=0, keepdims=True)
        return (np.abs(np.fft.rfft(d, axis=0))**2).mean(axis=(1, 2)) * dts / nsamp
    Sx, S2, S3 = spec(rx), spec(rO2), spec(rO3)
    # o3 Q1(a): MOMENTUM-RESOLVED bath correlators — PSD of the k-projected operators
    # O_k(t) = (1/Ns) sum_r O_r(t) e^{-2pi i k r/Ns} for k = 0..6 (member-averaged).
    r_idx = np.arange(Ns)
    Sk2 = {}; Sk3 = {}; Skx = {}
    for m in range(0, 7):
        ph = np.exp(-2j*np.pi*m*r_idx/Ns) / Ns
        def kspec(rr):
            d = rr - rr.mean(axis=0, keepdims=True)
            a = d @ ph                              # (nsamp, B) complex
            return (np.abs(np.fft.rfft(a, axis=0))**2).mean(axis=1) * dts / nsamp
        Sk2[m], Sk3[m], Skx[m] = kspec(rO2), kspec(rO3), kspec(rx)
    # trace-mode omega_1 = peak of the k=1-PROJECTED x spectrum (the local Sx peaks at the
    # band edge / van Hove, which is the wrong frequency — bug found in v1 of this script)
    w1_th = float(w[1:][np.argmax(Skx[1][1:])])

    def at(S, om):
        return float(np.interp(om, w, S))
    gamma_GR3 = (16*lam**2 / M**3) * at(S3, w1_th) / (2*w1_th)
    res = dict(M=M, Ns=Ns, B=B, trec=args.trec, dts=dts, w1_thermal_k1=w1_th,
               var_x=float(rx.var()), var_O2=float(rO2.var()), var_O3=float(rO3.var()),
               S_O3_at_w1=at(S3, w1_th), S_O2_at_w1=at(S2, w1_th),
               S_O2_at_2w1=at(S2, 2*w1_th), S_O2_at_0=float(S2[1]),
               Sk1_O3_at_w1=at(Sk3[1], w1_th), Sk1_O2_at_w1=at(Sk2[1], w1_th),
               Sk1_O2_at_0=float(Sk2[1][1]),
               gamma_GR_cubic=gamma_GR3)
    np.savez(f"{OUT}/spectra_m{M}.npz", w=w, Sx=Sx, S2=S2, S3=S3,
             **{f"Sk{ch}_{m}": S for ch, d_ in (("2", Sk2), ("3", Sk3), ("x", Skx))
                for m, S in d_.items()})
    json.dump(res, open(f"{OUT}/bath_m{M}.json", "w"), indent=1)
    print(json.dumps(res, indent=1), flush=True)

if __name__ == "__main__":
    main()
