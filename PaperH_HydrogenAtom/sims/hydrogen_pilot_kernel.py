"""HYDROGEN-ATOM HOSTED SIM — 128^3 PILOT (o3 2026-07-11c approved, design (a)).
CLAIM UNDER TEST: a classical mechanical medium with a gapped wave mode (omega^2 = omega0^2
+ c^2 k^2) whose gap is locally lowered by the emergent-Coulomb form V = -g/r HOSTS a
hydrogen-like atom: discrete standing-wave levels IN THE GAP with (i) E_2/E_1 = 1/4,
(ii) 2s-2p ACCIDENTAL degeneracy (the unique 1/r fingerprint), (iii) hydrogenic nodal
structure. Control: Yukawa screening (lambda = 4.2 a_B) must expel 2p from the gap
(known critical screenings: 2s at 3.22 a_B, 2p at 4.54 a_B) while Coulomb keeps the pair.
Claim = RATIOS + degeneracy ONLY (Rydberg scale contingent, windings-not-lengths boundary).

METHOD: purely classical leapfrog of the 2nd-order wave eq, NO Schrodinger anywhere:
  u_tt = c^2 lap(u) - omega0sq(x) u,   omega0sq(x) = omega0^2 + 2 omega0 V(r)
Broadband kick -> long evolution -> FFT of parity-split probe pairs: EVEN channel shows
s-levels, ODD channel shows p-levels; bound states are the ONLY peaks below the gap edge.
Envelope theory predicts E_n = -m g^2 / (2 n^2), m = omega0/c^2 (never fed to the sim).
Gap-edge reference: analytic leapfrog map omega0_eff = (2/dt) asin(omega0 dt / 2).
Pass-2: continue evolution accumulating exp(i w t) projections at found peaks -> mode maps
-> radial-node + parity classification. Backend torch-CUDA (Kaggle T4) / numpy (--smoke).
Outputs (write-once, dated): hydrogen_pilot_results_2026-07-11.json + spectra/modes .npz."""
import json, os, time, argparse, math
import numpy as np

P = dict(  # pilot parameters (lattice units dx=1, c=1)
    L=128, omega0=2.0, g=0.0625, r_core=1.5,     # a_B = 1/(m g) = c^2/(omega0 g) = 8
    yukawa_lambda_aB=4.2,                        # 2s bound (>3.22), 2p unbound (<4.54)
    dt=0.1, T1=50_000.0, T2=20_000.0,            # pass-1 spectra; pass-2 mode maps
    sample_every=5,                              # dt_s=0.5 -> Nyquist 2pi/1.0 > omega_max
    sigma_kick=6.0, kick_odd=0.6,
)
S = dict(L=32, omega0=2.0, g=0.125, r_core=1.0, yukawa_lambda_aB=4.2,
         dt=0.1, T1=4_000.0, T2=1_500.0, sample_every=5, sigma_kick=3.0, kick_odd=0.6)

def get_backend(force_numpy=False):
    # cupy (NOT torch): Kaggle may assign a P100 (sm_60), which current torch wheels no
    # longer support; cupy JIT-compiles via NVRTC for whatever GPU is present.
    if not force_numpy:
        for attempt in range(2):
            try:
                import cupy as cp
                cp.zeros(1).sum()
                return cp, "cupy"
            except Exception:
                if attempt == 0:
                    import subprocess, sys as _sys
                    subprocess.run([_sys.executable, "-m", "pip", "install", "-q", "cupy-cuda12x"])
    return np, "numpy"

def build_fields(xp, kind, prm):
    L = prm["L"]; c0 = L // 2
    ax = np.arange(L, dtype=np.float32) - c0
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    r = np.sqrt(X**2 + Y**2 + Z**2)
    a_B = 1.0 / ((prm["omega0"]) * prm["g"])          # m = omega0/c^2, c=1
    V = -prm["g"] / np.sqrt(r**2 + prm["r_core"]**2)
    if kind == "yukawa":
        V = V * np.exp(-r / (prm["yukawa_lambda_aB"] * a_B))
    w0sq = (prm["omega0"]**2 + 2.0 * prm["omega0"] * V).astype(np.float32)
    kick = np.exp(-r**2 / (2 * prm["sigma_kick"]**2)) * \
           (1.0 + prm["kick_odd"] * (X + 0.5 * Y) / a_B)
    kick = (kick / np.abs(kick).max()).astype(np.float32)
    return w0sq, kick, a_B

def probe_pairs(L, a_B):
    c0 = L // 2; ds = sorted({max(2, int(round(f * a_B))) for f in (0.5, 0.8, 1.0, 1.5, 2.0, 3.0)})
    ds = [d for d in ds if c0 + d < L - 2]
    pairs = []
    for d in ds:
        for u in ((1,0,0),(0,1,0),(0,0,1),(1,1,0)):
            n = np.array(u) / np.linalg.norm(u)
            p = tuple(int(round(c0 + d*ni)) for ni in n); q = tuple(int(round(c0 - d*ni)) for ni in n)
            if p != q: pairs.append((p, q))
    return pairs

def evolve(xp, backend, w0sq_np, u0_np, prm, pairs, nsteps, proj_freqs=None, log=print):
    """Leapfrog u_next = 2u - u_prev + dt^2 (lap u - w0sq u). Returns probe series and
    (optionally) complex mode-projection maps at proj_freqs (pass-2)."""
    dt = prm["dt"]; se = prm["sample_every"]; gpu = xp is not np
    w0sq = xp.asarray(w0sq_np); u = xp.asarray(u0_np)
    roll = lambda a, s, d: xp.roll(a, s, axis=d)
    lap = lambda a: (-6.0*a + roll(a,1,0)+roll(a,-1,0)+roll(a,1,1)+roll(a,-1,1)+roll(a,1,2)+roll(a,-1,2))
    u_prev = u - 0.5*dt*dt*(lap(u) - w0sq*u)            # v0=0 start (2nd order)
    nrec = nsteps // se
    even = np.zeros((len(pairs), nrec), np.float32); odd = np.zeros_like(even)
    projs = None
    if proj_freqs is not None and len(proj_freqs):
        projs = [xp.zeros(u.shape, dtype=xp.complex64) for _ in proj_freqs]
    t0 = time.time(); rec = 0
    for it in range(nsteps):
        u_next = 2.0*u - u_prev + dt*dt*(lap(u) - w0sq*u)
        u_prev, u = u, u_next
        if (it+1) % se == 0 and rec < nrec:
            t = (it+1)*dt
            uc = xp.asnumpy(u) if gpu else u  # small cost at 1/5 steps; fine for pilot
            for j, (p, q) in enumerate(pairs):
                a = float(uc[p]); b = float(uc[q])
                even[j, rec] = a + b; odd[j, rec] = a - b
            if projs is not None:
                for k, w in enumerate(proj_freqs):
                    ph = complex(math.cos(w*t), math.sin(w*t))
                    projs[k] += u.astype(xp.complex64) * ph
            rec += 1
        if it == 999:
            rate = 1000.0/(time.time()-t0)
            log(f"      step-rate ~{rate:,.0f}/s -> ETA this stage {nsteps/rate/60:,.1f} min")
        if it % 100_000 == 0 and it:
            log(f"      it={it}/{nsteps} ({(time.time()-t0)/60:,.1f} min)")
    if projs is not None and gpu:
        projs = [xp.asnumpy(p) for p in projs]
    return even, odd, projs

def spectrum(series, dt_s):
    """Hann-windowed mean PSD across probes; returns freq grid + PSD."""
    n = series.shape[1]; w = np.hanning(n)
    ps = np.abs(np.fft.rfft(series * w, axis=1))**2
    return np.fft.rfftfreq(n, d=dt_s) * 2*np.pi, ps.mean(0)

def find_gap_peaks(freq, psd, w_edge, nmax=4):
    """Local maxima strictly below the gap edge, parabolic-interpolated."""
    df = freq[1] - freq[0]
    sel = (freq > w_edge*0.9) & (freq < w_edge - 2*df)
    idx = np.where(sel)[0]
    floor = np.median(psd[sel]) if sel.any() else 0.0
    out = []
    for i in idx[1:-1]:
        if psd[i] > psd[i-1] and psd[i] > psd[i+1] and psd[i] > 20*floor:
            d = 0.5*(psd[i-1]-psd[i+1])/(psd[i-1]-2*psd[i]+psd[i+1])
            out.append(dict(omega=float(freq[i]+d*df), power=float(psd[i])))
    out.sort(key=lambda x: -x["power"])
    return out[:nmax]

def classify_mode(m, c0):
    """Parity + radial nodes of a projection map (axis profile through center)."""
    amp = np.abs(m); ph = m.real
    odd_frac = float(np.abs(ph - ph[::-1, ::-1, ::-1]).mean() /
                     (np.abs(ph).mean()*2 + 1e-30))
    prof = ph[c0:, c0, c0]
    prof = prof / (np.abs(prof).max() + 1e-30)
    sig = prof[np.abs(prof) > 0.05]
    nodes = int(np.sum(np.abs(np.diff(np.sign(sig))) > 1)) if len(sig) > 1 else 0
    return dict(odd_fraction=round(odd_frac, 3), radial_nodes_on_axis=nodes)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    prm = S if args.smoke else P
    xp, backend = get_backend(force_numpy=args.smoke)
    assert args.smoke or backend == "cupy", "pilot requires cupy GPU on Kaggle"
    OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "hydro_out"
    os.makedirs(OUT, exist_ok=True)
    tag = "smoke" if args.smoke else "pilot"
    L = prm["L"]; c0 = L//2; dt_s = prm["dt"]*prm["sample_every"]
    w0_eff = (2.0/prm["dt"])*math.asin(prm["omega0"]*prm["dt"]/2.0)   # leapfrog gap edge
    m_eff = prm["omega0"]                                              # c=1
    E1_env = -m_eff*prm["g"]**2/2.0                                    # envelope prediction
    res = dict(mode=tag, backend=backend, params=prm, omega0_eff=w0_eff,
               envelope_E1=E1_env, arms={})
    print(f"HYDROGEN {tag} L={L}^3 backend={backend} a_B={1/(prm['omega0']*prm['g'])} "
          f"gap_edge_eff={w0_eff:.6f} envelope E1={E1_env:.6f} (E2 {E1_env/4:.6f})", flush=True)
    for kind in ("coulomb", "yukawa"):
        print(f"  === ARM {kind} ===", flush=True)
        w0sq, kick, a_B = build_fields(xp, kind, prm)
        pairs = probe_pairs(L, a_B)
        n1 = int(prm["T1"]/prm["dt"])
        ev, od, _ = evolve(xp, backend, w0sq, kick, prm, pairs, n1, log=lambda m: print(m, flush=True))
        fe, pe = spectrum(ev, dt_s); fo, po = spectrum(od, dt_s)
        pk_e = find_gap_peaks(fe, pe, w0_eff); pk_o = find_gap_peaks(fo, po, w0_eff)
        for p_ in pk_e: p_["E"] = p_["omega"] - w0_eff; p_["channel"] = "even"
        for p_ in pk_o: p_["E"] = p_["omega"] - w0_eff; p_["channel"] = "odd"
        print(f"    even-channel gap peaks: {[(round(p['omega'],6), round(p['E'],6)) for p in pk_e]}", flush=True)
        print(f"    odd-channel  gap peaks: {[(round(p['omega'],6), round(p['E'],6)) for p in pk_o]}", flush=True)
        np.savez_compressed(f"{OUT}/spectra_{kind}_{tag}_2026-07-11.npz",
                            freq_even=fe, psd_even=pe, freq_odd=fo, psd_odd=po)
        # pass-2 mode maps at up to 3 strongest distinct peaks
        allpk = sorted(pk_e + pk_o, key=lambda x: x["omega"])
        modes = []
        if allpk:
            n2 = int(prm["T2"]/prm["dt"])
            _, _, projs = evolve(xp, backend, w0sq, kick, prm, pairs, n2,
                                 proj_freqs=[p_["omega"] for p_ in allpk[:3]],
                                 log=lambda m: print(m, flush=True))
            for p_, mmap in zip(allpk[:3], projs):
                cl = classify_mode(mmap, c0); cl.update(omega=p_["omega"], E=p_["E"], channel=p_["channel"])
                modes.append(cl)
                print(f"    mode w={p_['omega']:.6f}: {cl}", flush=True)
            np.savez_compressed(f"{OUT}/modes_{kind}_{tag}_2026-07-11.npz",
                                **{f"mode{k}_absslice": np.abs(m[:, :, c0]).astype(np.float16)
                                   for k, m in enumerate(projs)})
        arm = dict(peaks_even=pk_e, peaks_odd=pk_o, modes=modes)
        if kind == "coulomb":
            Es = sorted([p_["E"] for p_ in pk_e]); Ep = sorted([p_["E"] for p_ in pk_o])
            if len(Es) >= 2 and Ep:
                E1, E2s, E2p = Es[0], Es[1], Ep[0]
                arm["ratio_E2s_over_E1"] = E2s/E1
                arm["deg_2s2p_split_over_E2"] = abs(E2p-E2s)/abs(E2s)
                print(f"    RATIO E2s/E1 = {E2s/E1:.4f} (hydrogen: 0.25)   "
                      f"2s-2p split/|E2| = {abs(E2p-E2s)/abs(E2s):.4f}", flush=True)
        res["arms"][kind] = arm
        json.dump(res, open(f"{OUT}/hydrogen_{tag}_results_2026-07-11.json", "w"), indent=1)
    # verdicts
    ca = res["arms"].get("coulomb", {}); ya = res["arms"].get("yukawa", {})
    res["VERDICT"] = dict(
        coulomb_has_n2_pair=bool(len(ca.get("peaks_even", [])) >= 2 and ca.get("peaks_odd")),
        ratio_quarter=ca.get("ratio_E2s_over_E1"),
        coulomb_2s2p_degenerate=ca.get("deg_2s2p_split_over_E2"),
        yukawa_odd_gap_peak_present=bool(ya.get("peaks_odd")),
        NOTE="hydrogen fingerprint = ratio~0.25 + tiny Coulomb 2s-2p split + Yukawa 2p expelled")
    json.dump(res, open(f"{OUT}/hydrogen_{tag}_results_2026-07-11.json", "w"), indent=1)
    open(f"{OUT}/hydrogen_{tag}.done", "w").write("done")
    print(f"VERDICT: {res['VERDICT']}", flush=True)
    print("ALL_DONE", flush=True)
