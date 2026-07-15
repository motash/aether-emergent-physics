"""
QUEUED LONG RUN -- ADLER ROUTE LEG 2: SLOW-MODE SCHRODINGER EXTRACTION (o3 design 2026-07-02; ~2 GPU-days).
Equipartition is SUPPORTED (decisive run, L173): <[Q_r,P_r]>_t -> Ctilde/N with hbar_eff = 0.065-0.071 a
conserved charge of the medium state.  THIS run tests the SECOND Adler signature: do the chain's SLOW
(low-k, trace-sector) collective modes obey a SCHRODINGER-like unitary evolution on top of the chaotic
fast matrix bath?

o3 spec (verbatim rulings):
  observable  psi_k(t) = Tr Q_k / sqrt(N)  (lowest-k Fourier modes of the trace sector);
  test        i hbar_eff dt psi_k = (k^2/2mu) psi_k   [envelope form: a_k(t) ~ e^{-i w(k) t} a_k(0),
              w(k) = w0 + k^2/2mu -- massive nonrelativistic dispersion for the envelope];
  pass        |Dphase(t) - w_fit(k) t| < 10% of the accumulated DISPERSIVE phase  AND  |a_k| drift < 2%;
  fake        residual collective RINGING looks unitary -- discriminator: long-time MODE-ENTROPY growth
              (true Schrodinger = linear unitary = NO entropy growth across modes).
  sizes       M=32, Ns=128, ensemble B=10, t_int=1e5  (~2 GPU-days on one GB10).

PROTOCOL: thermalize t_th (same quartic 't Hooft-scaled H as the decisive run) -> measure the thermal
background amplitude of mode m=1 -> KICK the trace sector with a coherent standing wave at m=1
(A = kickfac x background) -> record Tr Q_r, Tr P_r every rec_every steps -> post-process: complex mode
amplitudes a_m(t) = (w_est q_m + i p_m)/sqrt(2 w_est), unwrapped phase linearity per mode, dispersion fit
w(m) = w0 + c k^2 over m=1..4, amplitude drift, cross-mode entropy S(t).

RUN:  ~/tracedyn/venv/bin/python -u adler_schrodinger_dgx.py --mode full          [DGX, after KZ-3D]
      --resume  continues from schro_out/state_<mode>.npz (checkpoint every ~15 min).
Machine-A smoke:  python adler_schrodinger_dgx.py --mode smoke --cpu   (minutes; machinery only).
Output: schro_out/results_<mode>.json + .done marker.
"""
import numpy as np, json, os, time, argparse

OUT = "schro_out"

def get_xp(force_numpy=False):
    if not force_numpy:
        try:
            import cupy as cp; cp.zeros(1).sum(); return cp, True
        except Exception: pass
    return np, False

def herm(xp, A):
    return (A + xp.conj(xp.swapaxes(A, -2, -1))) * 0.5

def force(xp, Q, w2, lam, g, M):
    """dP/dt for H = sum_r Tr[P^2/2 + w2 Q^2/2 + (lam/M) Q^4] + g sum Tr[(Q_{r+1}-Q_r)^2]."""
    Q2 = Q @ Q
    F = -(w2 * Q) - (4.0 * lam / M) * (Q2 @ Q)
    F = F + 2.0 * g * (xp.roll(Q, 1, 1) + xp.roll(Q, -1, 1) - 2.0 * Q)
    return F

def init_state(xp, B, Ns, M, seed):
    rs = np.random.RandomState(seed)
    def rh():
        A = rs.standard_normal((B, Ns, M, M)) + 1j * rs.standard_normal((B, Ns, M, M))
        return (0.6 / np.sqrt(M)) * (A + np.conj(np.swapaxes(A, -2, -1))) * 0.5
    Q = xp.asarray(rh().astype(np.complex64)); P = xp.asarray(rh().astype(np.complex64))
    return Q, P

def leapfrog(xp, Q, P, nst, dt, w2, lam, g, M, recorder=None, rec_every=1, it0=0,
             checkpoint=None, ck_every_s=900, log=print):
    F = force(xp, Q, w2, lam, g, M)
    t_ck = time.time()
    for it in range(it0, nst):
        P = P + (0.5 * dt) * F
        Q = Q + dt * P
        F = force(xp, Q, w2, lam, g, M)
        P = P + (0.5 * dt) * F
        if (it + 1) % 50 == 0:
            Q = herm(xp, Q); P = herm(xp, P)
        if recorder is not None and (it + 1) % rec_every == 0:
            recorder(it + 1, Q, P)
        if (it + 1) % 2000 == 0:
            s = float(xp.abs(Q).max())
            if not np.isfinite(s) or s > 1e3:
                log(f"  !! NaN/blowup guard at step {it+1} (max|Q|={s:.2e}) -- aborting")
                raise RuntimeError("blowup")
        if checkpoint is not None and time.time() - t_ck > ck_every_s:
            checkpoint(it + 1, Q, P); t_ck = time.time()
    return Q, P

def traces(xp, Q, P):
    """Tr Q_r, Tr P_r per member/site -> (B, Ns) float arrays (identity/trace sector)."""
    tq = xp.real(xp.trace(Q, axis1=-2, axis2=-1))
    tp = xp.real(xp.trace(P, axis1=-2, axis2=-1))
    return tq, tp

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "pilot", "full"], default="smoke")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--kickfac", type=float, default=10.0)
    args = ap.parse_args()
    # (M, Ns, B, t_th, t_rec, dt, rec_every)
    P_ = {"smoke": (8, 32, 2, 50.0, 500.0, 5e-3, 20),
          "pilot": (16, 64, 4, 2000.0, 2e4, 5e-3, 50),
          "full":  (32, 128, 10, 5000.0, 1e5, 5e-3, 50)}[args.mode]
    M, Ns, B, t_th, t_rec, dt, rec_every = P_
    w2, lam, g = 1.0, 6.0, 0.5
    xp, gpu = get_xp(args.cpu)
    os.makedirs(OUT, exist_ok=True)
    nst_th, nst_rec = int(t_th / dt), int(t_rec / dt)
    nsamp = nst_rec // rec_every
    modes_m = [1, 2, 3, 4, 5, 6]
    print(f"ADLER SCHRODINGER EXTRACTION mode={args.mode} backend={'cupy/GPU' if gpu else 'numpy/CPU'}", flush=True)
    print(f"  M={M} Ns={Ns} B={B} t_th={t_th:g} t_rec={t_rec:g} dt={dt} rec_every={rec_every} (nsamp={nsamp})", flush=True)

    state_f = f"{OUT}/state_{args.mode}.npz"
    rec_q = np.zeros((nsamp, B, Ns), np.float32); rec_p = np.zeros((nsamp, B, Ns), np.float32)
    t0 = time.time()

    if args.resume and os.path.exists(state_f):
        z = np.load(state_f)
        Q = xp.asarray(z["Q"]); Pm = xp.asarray(z["P"]); it0 = int(z["it"]); A_kick = float(z["A_kick"])
        rec_q[: it0 // rec_every] = z["rq"][: it0 // rec_every]; rec_p[: it0 // rec_every] = z["rp"][: it0 // rec_every]
        print(f"  RESUMED from step {it0}/{nst_rec} of the recording phase", flush=True)
    else:
        # --- phase 1: thermalize ---
        Q, Pm = init_state(xp, B, Ns, M, seed=11)
        print(f"  thermalizing {nst_th} steps ...", flush=True)
        Q, Pm = leapfrog(xp, Q, Pm, nst_th, dt, w2, lam, g, M)
        print(f"  thermalized  ({time.time()-t0:,.0f}s)", flush=True)
        # --- phase 2: measure background m=1 amplitude, then coherent kick in the trace sector ---
        tq, tp = traces(xp, Q, Pm)
        tq_np = tq.get() if gpu else tq
        bg = np.abs(np.fft.fft(tq_np, axis=1)[:, 1]).mean() / Ns
        A_kick = args.kickfac * float(bg)
        r = xp.arange(Ns); prof = xp.cos(2 * np.pi * r / Ns).astype(xp.float32)
        eye = xp.eye(M, dtype=xp.complex64) / np.sqrt(M)
        Q = Q + A_kick * prof[None, :, None, None] * eye[None, None, :, :]
        print(f"  kick: background |a_1| = {bg:.3e}  ->  A_kick = {A_kick:.3e} (x{args.kickfac:g})", flush=True)
        it0 = 0

    # --- phase 3: record ---
    def recorder(it, Qc, Pc):
        tq, tp = traces(xp, Qc, Pc)
        i = it // rec_every - 1
        if 0 <= i < nsamp:
            rec_q[i] = tq.get() if gpu else tq
            rec_p[i] = tp.get() if gpu else tp
    def checkpoint(it, Qc, Pc):
        np.savez(state_f, Q=(Qc.get() if gpu else Qc), P=(Pc.get() if gpu else Pc),
                 it=it, rq=rec_q, rp=rec_p, A_kick=A_kick)
        el = time.time() - t0
        print(f"  ckpt @ step {it}/{nst_rec}  ({el:,.0f}s, {it/max(el,1):,.0f} st/s)", flush=True)
    print(f"  recording {nst_rec} steps ...", flush=True)
    Q, Pm = leapfrog(xp, Q, Pm, nst_rec, dt, w2, lam, g, M,
                     recorder=recorder, rec_every=rec_every, it0=it0, checkpoint=checkpoint)
    print(f"  recorded  ({time.time()-t0:,.0f}s)", flush=True)

    # --- phase 4: analysis (CPU, cheap) ---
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
    res = {"mode": args.mode, "M": M, "Ns": Ns, "B": B, "t_rec": t_rec, "A_kick": float(A_kick),
           "modes": res_modes, "w0_fit": float(w0fit), "c_fit=1/(2mu)": float(cfit),
           "mu_eff": float(1.0 / (2 * cfit)) if cfit != 0 else None,
           "dispersion_R2": disp_R2, "disp_phase_m1_rad": float(disp_phase),
           "PASS_phase_linear_10pct": bool(phase_ok), "PASS_amp_conserved_2pct": bool(amp_ok),
           "PASS_dispersion_k2": bool(disp_R2 > 0.9 and cfit > 0),
           "entropy_first10pct": S0, "entropy_last10pct": S1, "entropy_growth": S1 - S0,
           "DISCRIMINATOR_no_entropy_growth": bool(S1 - S0 < 0.10)}
    json.dump(res, open(f"{OUT}/results_{args.mode}.json", "w"), indent=1)
    print(json.dumps(res, indent=1), flush=True)
    ok = phase_ok and amp_ok and res["PASS_dispersion_k2"] and res["DISCRIMINATOR_no_entropy_growth"]
    print(f"\nVERDICT: {'SCHRODINGER-LIKE slow-mode dynamics SUPPORTED (unitary phase evolution + k^2 dispersion + no entropy growth)' if ok else 'criteria not met -- see JSON'}", flush=True)
    open(f"{OUT}/schro_{args.mode}.done", "w").write("done")

if __name__ == "__main__":
    main()
