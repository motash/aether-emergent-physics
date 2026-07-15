"""
TORCH PORT of adler_schrodinger_dgx.py (Adler route leg 2: slow-mode Schrodinger extraction).
WHY: one backend that runs UNCHANGED on AMD MI300X (ROCm), NVIDIA (CUDA: Kaggle/DGX), and CPU --
torch.cuda is the same API on ROCm builds. Physics, seeds (RandomState(11)), protocol, pass criteria
and the ENTIRE phase-4 analysis are copied verbatim from the cupy original; only the compute layer
(matmul/roll/trace/herm) is translated. Cross-backend equivalence vs the numpy original is validated
by sim/kaggle/compare_schro_backends.py (short-horizon exact + smoke statistical agreement).

o3 spec (verbatim rulings, unchanged):
  observable  psi_k(t) = Tr Q_k / sqrt(N); test i hbar_eff dt psi_k = (k^2/2mu) psi_k (envelope form);
  pass        phase residual < 10% of accumulated DISPERSIVE phase AND |a_k| drift < 2%;
  fake        residual collective ringing -- discriminator: NO long-time mode-entropy growth.
  sizes       full: M=32, Ns=128, B=10, t_int=1e5.

RUN (AMD droplet / Kaggle / DGX):  python -u adler_schrodinger_torch.py --mode pilot|full
      --resume  continues from schro_out/state_<mode>.npz (checkpoint every ~15 min).
Machine-A smoke:  python adler_schrodinger_torch.py --mode smoke --cpu
"""
import numpy as np, json, os, time, argparse
import torch

OUT = "schro_out"

def get_device(force_cpu=False):
    if not force_cpu and torch.cuda.is_available():
        return torch.device("cuda"), True     # CUDA and ROCm both surface here
    return torch.device("cpu"), False

def herm(A):
    return (A + A.mH) * 0.5

def force(Q, w2, lam, g, M):
    """dP/dt for H = sum_r Tr[P^2/2 + w2 Q^2/2 + (lam/M) Q^4] + g sum Tr[(Q_{r+1}-Q_r)^2]."""
    Q2 = Q @ Q
    F = -(w2 * Q) - (4.0 * lam / M) * (Q2 @ Q)
    F = F + 2.0 * g * (torch.roll(Q, 1, 1) + torch.roll(Q, -1, 1) - 2.0 * Q)
    return F

def init_state(dev, B, Ns, M, seed):
    rs = np.random.RandomState(seed)          # SAME seed/stream as the cupy original
    def rh():
        A = rs.standard_normal((B, Ns, M, M)) + 1j * rs.standard_normal((B, Ns, M, M))
        return (0.6 / np.sqrt(M)) * (A + np.conj(np.swapaxes(A, -2, -1))) * 0.5
    Q = torch.as_tensor(rh().astype(np.complex64), device=dev)
    P = torch.as_tensor(rh().astype(np.complex64), device=dev)
    return Q, P

@torch.no_grad()
def leapfrog(Q, P, nst, dt, w2, lam, g, M, recorder=None, rec_every=1, it0=0,
             checkpoint=None, ck_every_s=900, log=print):
    F = force(Q, w2, lam, g, M)
    t_ck = time.time()
    for it in range(it0, nst):
        P = P + (0.5 * dt) * F
        Q = Q + dt * P
        F = force(Q, w2, lam, g, M)
        P = P + (0.5 * dt) * F
        if (it + 1) % 50 == 0:
            Q = herm(Q); P = herm(P)
        if recorder is not None and (it + 1) % rec_every == 0:
            recorder(it + 1, Q, P)
        if (it + 1) % 2000 == 0:
            s = float(torch.abs(Q).max().item())
            if not np.isfinite(s) or s > 1e3:
                log(f"  !! NaN/blowup guard at step {it+1} (max|Q|={s:.2e}) -- aborting")
                raise RuntimeError("blowup")
        if checkpoint is not None and time.time() - t_ck > ck_every_s:
            checkpoint(it + 1, Q, P); t_ck = time.time()
    return Q, P

def traces(Q, P):
    """Tr Q_r, Tr P_r per member/site -> (B, Ns) float arrays (identity/trace sector)."""
    tq = torch.diagonal(Q, dim1=-2, dim2=-1).sum(-1).real
    tp = torch.diagonal(P, dim1=-2, dim2=-1).sum(-1).real
    return tq, tp

def energy(Q, P, w2, lam, g, M):
    """total H per ensemble member (o3 Q4b: on-the-fly fp32 roundoff monitor)."""
    tr = lambda A: torch.diagonal(A, dim1=-2, dim2=-1).sum(-1).real
    Q2 = Q @ Q
    Qp = torch.roll(Q, -1, 1)
    return (0.5*tr(P @ P) + 0.5*w2*tr(Q2) + (lam/M)*tr(Q2 @ Q2)
            + g*tr((Q - Qp) @ (Q - Qp))).sum(dim=1)          # (B,)

def mode_project(Q, P, mmax=6):
    """low-k mode-projected matrices Q_m = sum_r Q_r e^{-2pi i m r/Ns}/Ns -> (mmax+1, B, M, M)
       complex64 numpy (o3 Q4c: sparse snapshots for post-hoc mode-mixing diagnosis)."""
    B, Ns = Q.shape[0], Q.shape[1]
    r = torch.arange(Ns, device=Q.device, dtype=torch.float32)
    out_q, out_p = [], []
    for m in range(mmax + 1):
        ph = torch.exp(-2j*np.pi*m*r/Ns).to(torch.complex64)
        out_q.append((Q*ph[None, :, None, None]).mean(dim=1))
        out_p.append((P*ph[None, :, None, None]).mean(dim=1))
    return (torch.stack(out_q).cpu().numpy(), torch.stack(out_p).cpu().numpy())

def tonp(A):
    return A.detach().cpu().numpy()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "pilot", "full"], default="smoke")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--kickfac", type=float, default=10.0)
    # o3 2026-07-04 rulings: gamma(M) 't Hooft series needs M={16,24,32}; overrides + tags:
    ap.add_argument("--M", type=int, default=0);  ap.add_argument("--Ns", type=int, default=0)
    ap.add_argument("--B", type=int, default=0);  ap.add_argument("--trec", type=float, default=0.0)
    ap.add_argument("--tth", type=float, default=0.0)
    ap.add_argument("--tag", type=str, default="", help="output-name suffix so runs don't collide")
    ap.add_argument("--snap", type=int, default=0, help="store low-k mode-matrix snapshots every SNAP steps (0=off)")
    args = ap.parse_args()
    # (M, Ns, B, t_th, t_rec, dt, rec_every)  -- IDENTICAL to the cupy original
    P_ = {"smoke": (8, 32, 2, 50.0, 500.0, 5e-3, 20),
          "pilot": (16, 64, 4, 2000.0, 2e4, 5e-3, 50),
          "full":  (32, 128, 10, 5000.0, 1e5, 5e-3, 50)}[args.mode]
    M, Ns, B, t_th, t_rec, dt, rec_every = P_
    if args.M > 0: M = args.M
    if args.Ns > 0: Ns = args.Ns
    if args.B > 0: B = args.B
    if args.trec > 0: t_rec = args.trec
    if args.tth > 0: t_th = args.tth
    w2, lam, g = 1.0, 6.0, 0.5
    dev, gpu = get_device(args.cpu)
    os.makedirs(OUT, exist_ok=True)
    nst_th, nst_rec = int(t_th / dt), int(t_rec / dt)
    nsamp = nst_rec // rec_every
    modes_m = [1, 2, 3, 4, 5, 6]
    bname = torch.cuda.get_device_name(0) if gpu else "CPU"
    runname = args.mode + (("_" + args.tag) if args.tag else "")
    print(f"ADLER SCHRODINGER EXTRACTION (torch) run={runname} device={bname}", flush=True)
    print(f"  M={M} Ns={Ns} B={B} t_th={t_th:g} t_rec={t_rec:g} dt={dt} rec_every={rec_every} (nsamp={nsamp})", flush=True)

    state_f = f"{OUT}/state_{runname}.npz"
    snaps_q, snaps_p, snaps_t = [], [], []
    rec_q = np.zeros((nsamp, B, Ns), np.float32); rec_p = np.zeros((nsamp, B, Ns), np.float32)
    t0 = time.time()

    if args.resume and os.path.exists(state_f):
        z = np.load(state_f)
        Q = torch.as_tensor(z["Q"], device=dev); Pm = torch.as_tensor(z["P"], device=dev)
        it0 = int(z["it"]); A_kick = float(z["A_kick"])
        rec_q[: it0 // rec_every] = z["rq"][: it0 // rec_every]; rec_p[: it0 // rec_every] = z["rp"][: it0 // rec_every]
        print(f"  RESUMED from step {it0}/{nst_rec} of the recording phase", flush=True)
    else:
        # --- phase 1: thermalize ---
        Q, Pm = init_state(dev, B, Ns, M, seed=11)
        print(f"  thermalizing {nst_th} steps ...", flush=True)
        Q, Pm = leapfrog(Q, Pm, nst_th, dt, w2, lam, g, M)
        print(f"  thermalized  ({time.time()-t0:,.0f}s)", flush=True)
        # --- phase 2: measure background m=1 amplitude, then coherent kick in the trace sector ---
        tq, tp = traces(Q, Pm)
        tq_np = tonp(tq)
        bg = np.abs(np.fft.fft(tq_np, axis=1)[:, 1]).mean() / Ns
        A_kick = args.kickfac * float(bg)
        r = np.arange(Ns); prof_np = np.cos(2 * np.pi * r / Ns).astype(np.float32)
        prof = torch.as_tensor(prof_np, device=dev)
        eye = torch.eye(M, dtype=torch.complex64, device=dev) / np.sqrt(M)
        Q = Q + A_kick * prof[None, :, None, None] * eye[None, None, :, :]
        print(f"  kick: background |a_1| = {bg:.3e}  ->  A_kick = {A_kick:.3e} (x{args.kickfac:g})", flush=True)
        it0 = 0

    # --- phase 3: record ---
    E0 = energy(Q, Pm, w2, lam, g, M)                 # o3 Q4b: fp32 roundoff monitor baseline
    def recorder(it, Qc, Pc):
        tq, tp = traces(Qc, Pc)
        i = it // rec_every - 1
        if 0 <= i < nsamp:
            rec_q[i] = tonp(tq)
            rec_p[i] = tonp(tp)
        if args.snap and it % args.snap == 0:
            sq, sp = mode_project(Qc, Pc)
            snaps_q.append(sq); snaps_p.append(sp); snaps_t.append(it*dt)
    def checkpoint(it, Qc, Pc):
        np.savez(state_f, Q=tonp(Qc), P=tonp(Pc), it=it, rq=rec_q, rp=rec_p, A_kick=A_kick)
        if snaps_q:
            np.savez(f"{OUT}/snaps_{runname}.npz", q=np.stack(snaps_q), p=np.stack(snaps_p),
                     t=np.array(snaps_t))
        Edrift = float((torch.abs(energy(Qc, Pc, w2, lam, g, M) - E0)/torch.abs(E0)).max().item())
        el = time.time() - t0
        print(f"  ckpt @ step {it}/{nst_rec}  Edrift={Edrift:.2e}  ({el:,.0f}s, {it/max(el,1):,.0f} st/s)", flush=True)
        if Edrift > 1e-2:
            print("  !! ENERGY DRIFT > 1e-2 (fp32 roundoff gate) -- treat run as suspect", flush=True)
    print(f"  recording {nst_rec} steps ...", flush=True)
    Q, Pm = leapfrog(Q, Pm, nst_rec, dt, w2, lam, g, M,
                     recorder=recorder, rec_every=rec_every, it0=it0, checkpoint=checkpoint)
    print(f"  recorded  ({time.time()-t0:,.0f}s)", flush=True)
    np.savez(state_f, Q=tonp(Q), P=tonp(Pm), it=nst_rec, rq=rec_q, rp=rec_p, A_kick=A_kick)
    Efin = float((torch.abs(energy(Q, Pm, w2, lam, g, M) - E0)/torch.abs(E0)).max().item())
    print(f"  final energy drift (record phase): {Efin:.2e}", flush=True)
    if snaps_q:
        np.savez(f"{OUT}/snaps_{runname}.npz", q=np.stack(snaps_q), p=np.stack(snaps_p), t=np.array(snaps_t))
        print(f"  snapshots saved: {len(snaps_q)} x (7,B,M,M) -> snaps_{runname}.npz", flush=True)

    # --- phase 4: analysis (CPU numpy, VERBATIM from the cupy original) ---
    dts = dt * rec_every
    fq = np.fft.fft(rec_q, axis=2) / Ns          # (nsamp, B, Ns) complex mode coords
    fp = np.fft.fft(rec_p, axis=2) / Ns
    res_modes = {}
    disp_w, disp_k2 = [], []
    for m in modes_m:
        qm, pm = fq[:, :, m], fp[:, :, m]
        tgrid = dts * np.arange(qm.shape[0])
        # carrier frequency: spectral seed, then ONE rotor-refinement pass (a mismatched w makes the
        # rotor elliptical and fakes phase wobble -- smoke-caught)
        spec = np.abs(np.fft.rfft(qm.real, axis=0)).mean(axis=1)
        w_grid = 2 * np.pi * np.fft.rfftfreq(qm.shape[0], d=dts)
        w_use = float(w_grid[np.argmax(spec[1:]) + 1])
        for _pass in range(2):
            a = (w_use * qm + 1j * pm) / np.sqrt(2 * w_use)   # rotor: a ~ e^{-i w t}
            amp = np.abs(a).mean(axis=1)                       # ensemble-mean amplitude vs t
            ph = np.unwrap(np.angle(a), axis=0)                # per member
            w_meas, resid = [], []
            for b in range(ph.shape[1]):
                c = np.polyfit(tgrid, ph[:, b], 1)
                w_meas.append(-c[0])
                resid.append(float(np.sqrt(np.mean((ph[:, b] - np.polyval(c, tgrid)) ** 2))))
            w_m = float(np.mean(w_meas))
            w_use = abs(w_m) if abs(w_m) > 1e-6 else w_use
        # damping rate from ln|a| linear fit (for the 1/M^2 't Hooft-scaling comparison across modes)
        gfit = np.polyfit(tgrid, np.log(np.maximum(amp, 1e-30)), 1)
        k = 2 * np.pi * m / Ns
        res_modes[m] = {"w_meas": w_m, "w_spread": float(np.std(w_meas)),
                        "phase_resid_rad": float(np.mean(resid)),
                        "amp_drift": float(amp[-1] / max(amp[0], 1e-30) - 1.0),
                        "gamma_damp": float(-gfit[0])}
        disp_w.append(w_m); disp_k2.append(k * k)
    # dispersion fit over m=1..4:  w = w0 + c k^2   (Schrodinger envelope: c = 1/(2 mu))
    A_ = np.vstack([np.array(disp_k2[:4]), np.ones(4)]).T
    cfit, w0fit = np.linalg.lstsq(A_, np.array(disp_w[:4]), rcond=None)[0]
    w_pred = w0fit + cfit * np.array(disp_k2)
    ss_res = float(np.sum((np.array(disp_w[:4]) - w_pred[:4]) ** 2))
    ss_tot = float(np.sum((np.array(disp_w[:4]) - np.mean(disp_w[:4])) ** 2))
    disp_R2 = 1.0 - ss_res / max(ss_tot, 1e-30)
    # per-mode pass: phase residual < 10% of the accumulated DISPERSIVE phase; amp drift < 2% (kicked mode)
    m1 = res_modes[1]
    disp_phase = abs(cfit) * disp_k2[0] * t_rec
    phase_ok = m1["phase_resid_rad"] < 0.10 * max(disp_phase, 1e-12)
    amp_ok = abs(m1["amp_drift"]) < 0.02
    # mode entropy growth (the o3 discriminator): S over m=1..6 energy shares, first vs last 10%
    Em = np.stack([(res_modes[m]["w_meas"] ** 2) * np.abs(fq[:, :, m]) ** 2 + np.abs(fp[:, :, m]) ** 2
                   for m in modes_m])                    # (6, nsamp, B)  energy ~ w^2|q|^2 + |p|^2
    pshare = Em / np.maximum(Em.sum(axis=0, keepdims=True), 1e-30)
    S_t = -(pshare * np.log(np.maximum(pshare, 1e-30))).sum(axis=0).mean(axis=1)  # (nsamp,)
    n10 = max(len(S_t) // 10, 1)
    S0, S1 = float(S_t[:n10].mean()), float(S_t[-n10:].mean())
    res = {"mode": runname, "M": M, "Ns": Ns, "B": B, "t_rec": t_rec, "A_kick": float(A_kick),
           "backend": bname,
           "modes": res_modes, "w0_fit": float(w0fit), "c_fit=1/(2mu)": float(cfit),
           "mu_eff": float(1.0 / (2 * cfit)) if cfit != 0 else None,
           "dispersion_R2": disp_R2, "disp_phase_m1_rad": float(disp_phase),
           "PASS_phase_linear_10pct": bool(phase_ok), "PASS_amp_conserved_2pct": bool(amp_ok),
           "PASS_dispersion_k2": bool(disp_R2 > 0.9 and cfit > 0),
           "entropy_first10pct": S0, "entropy_last10pct": S1, "entropy_growth": S1 - S0,
           "DISCRIMINATOR_no_entropy_growth": bool(S1 - S0 < 0.10)}
    json.dump(res, open(f"{OUT}/results_{runname}.json", "w"), indent=1)
    print(json.dumps(res, indent=1), flush=True)
    ok = phase_ok and amp_ok and res["PASS_dispersion_k2"] and res["DISCRIMINATOR_no_entropy_growth"]
    print(f"\nVERDICT: {'SCHRODINGER-LIKE slow-mode dynamics SUPPORTED (unitary phase evolution + k^2 dispersion + no entropy growth)' if ok else 'criteria not met -- see JSON'}", flush=True)
    open(f"{OUT}/schro_{runname}.done", "w").write("done")

if __name__ == "__main__":
    main()
