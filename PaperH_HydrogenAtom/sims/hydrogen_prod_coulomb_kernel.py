"""HYDROGEN-ATOM HOSTED SIM — v3 (o3 2026-07-11e: pilot ruled CLEAN; production approved).
MODE constant selects the job (Kaggle scripts get no argv):
  "pilot-recheck" : 128^3 both arms, FIXED automation (validates pipeline end-to-end, ~40 min)
  "prod-coulomb"  : 256^3 Coulomb arm only (~5-6h)
  "prod-yukawa"   : 256^3 Yukawa arm only (~5-6h)
v3 fixes vs v2 (o3-flagged): (1) GLOBAL relative power cut across BOTH parity channels kills
noise-floor junk (v2's per-window floor let 1e-13-relative peaks pollute the auto ratios);
(2) pass-2 mode maps selected by POWER (v2 took lowest-omega = junk); (3) GPU-side probe
sampling (v2 copied the full field D2H every 5 steps — fine at 128^3, ~2x cost at 256^3).
Physics unchanged: classical leapfrog of u_tt = c^2 lap u - (omega0^2 + 2 omega0 V(r)) u;
V = -g/sqrt(r^2+r_c^2) [x e^{-r/lambda} Yukawa]; parity-split probes -> in-gap eigenpeaks;
gap edge ref omega0_eff = (2/dt) asin(omega0 dt/2). Claim = level RATIOS + degeneracy only.
Production params (o3-approved): L=256, a_B=10 (g=0.05), r_c=1.5, T1=1.5e5, T2=3e4; NEW n=3
check: triple accidental degeneracy (even: coincident 3s+3d peak; odd: 3p aligned)."""
import json, os, time, argparse, math
import numpy as np

MODE = "prod-coulomb"   # <-- sed-swapped per kernel push: pilot-recheck | prod-coulomb | prod-yukawa

P128 = dict(L=128, omega0=2.0, g=0.0625, r_core=1.5, yukawa_lambda_aB=4.2,
            dt=0.1, T1=50_000.0, T2=20_000.0, sample_every=5, sigma_kick=6.0, kick_odd=0.6)
P256 = dict(L=256, omega0=2.0, g=0.05, r_core=1.5, yukawa_lambda_aB=4.2,
            dt=0.1, T1=150_000.0, T2=30_000.0, sample_every=5, sigma_kick=7.5, kick_odd=0.6)
SMK  = dict(L=32, omega0=2.0, g=0.125, r_core=1.0, yukawa_lambda_aB=4.2,
            dt=0.1, T1=4_000.0, T2=1_500.0, sample_every=5, sigma_kick=3.0, kick_odd=0.6)
POWER_CUT = 1e-8         # keep peaks with power > POWER_CUT * (global max peak power, both channels)
NMAX_PEAKS = 6           # up to n=3 shell
NMODES_MAP = 4           # pass-2 maps: top-N by power

def get_backend(force_numpy=False):
    # cupy, NOT torch: Kaggle may assign P100 (sm_60), unsupported by current torch wheels.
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

def build_fields(kind, prm):
    L = prm["L"]; c0 = L // 2
    ax = np.arange(L, dtype=np.float32) - c0
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    r = np.sqrt(X**2 + Y**2 + Z**2)
    a_B = 1.0 / (prm["omega0"] * prm["g"])
    V = -prm["g"] / np.sqrt(r**2 + prm["r_core"]**2)
    if kind == "yukawa":
        V = V * np.exp(-r / (prm["yukawa_lambda_aB"] * a_B))
    w0sq = (prm["omega0"]**2 + 2.0 * prm["omega0"] * V).astype(np.float32)
    kick = np.exp(-r**2 / (2 * prm["sigma_kick"]**2)) * \
           (1.0 + prm["kick_odd"] * (X + 0.5 * Y) / a_B)
    kick = (kick / np.abs(kick).max()).astype(np.float32)
    return w0sq, kick, a_B

def probe_pairs(L, a_B):
    c0 = L // 2
    fr = (0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 4.5)          # 4.5 a_B: n=3 overlap (production boxes)
    ds = sorted({max(2, int(round(f * a_B))) for f in fr})
    ds = [d for d in ds if c0 + d < L - 2]
    pairs = []
    for d in ds:
        for u in ((1,0,0),(0,1,0),(0,0,1),(1,1,0)):
            n = np.array(u) / np.linalg.norm(u)
            p = tuple(int(round(c0 + d*ni)) for ni in n); q = tuple(int(round(c0 - d*ni)) for ni in n)
            if p != q: pairs.append((p, q))
    return pairs

def evolve(xp, w0sq_np, u0_np, prm, pairs, nsteps, proj_freqs=None, log=print):
    """Leapfrog; probe values gathered ON-DEVICE (tiny D2H per sample)."""
    dt = prm["dt"]; se = prm["sample_every"]; gpu = xp is not np
    w0sq = xp.asarray(w0sq_np); u = xp.asarray(u0_np)
    roll = lambda a, s, d: xp.roll(a, s, axis=d)
    lap = lambda a: (-6.0*a + roll(a,1,0)+roll(a,-1,0)+roll(a,1,1)+roll(a,-1,1)+roll(a,1,2)+roll(a,-1,2))
    u_prev = u - 0.5*dt*dt*(lap(u) - w0sq*u)
    # device index arrays for all probe points (p-points then q-points)
    pi = np.array([p for p, _ in pairs] + [q for _, q in pairs], dtype=np.int64)
    ix, iy, iz = (xp.asarray(pi[:, k]) for k in range(3))
    npair = len(pairs)
    nrec = nsteps // se
    even = np.zeros((npair, nrec), np.float32); odd = np.zeros_like(even)
    projs = [xp.zeros(u.shape, dtype=xp.complex64) for _ in (proj_freqs or [])] or None
    t0 = time.time(); rec = 0
    for it in range(nsteps):
        u_next = 2.0*u - u_prev + dt*dt*(lap(u) - w0sq*u)
        u_prev, u = u, u_next
        if (it+1) % se == 0 and rec < nrec:
            t = (it+1)*dt
            vals = u[ix, iy, iz]
            vals = vals.get() if gpu else np.asarray(vals)
            a = vals[:npair]; b = vals[npair:]
            even[:, rec] = a + b; odd[:, rec] = a - b
            if projs is not None:
                for k, w in enumerate(proj_freqs):
                    ph = complex(math.cos(w*t), math.sin(w*t))
                    projs[k] += u.astype(xp.complex64) * ph
            rec += 1
        if it == 999:
            rate = 1000.0/(time.time()-t0)
            log(f"      step-rate ~{rate:,.0f}/s -> ETA this stage {nsteps/rate/60:,.1f} min")
        if it % 200_000 == 0 and it:
            log(f"      it={it}/{nsteps} ({(time.time()-t0)/60:,.1f} min)")
    if projs is not None and gpu:
        projs = [xp.asnumpy(p) for p in projs]
    return even, odd, projs

def spectrum(series, dt_s):
    n = series.shape[1]; w = np.hanning(n)
    ps = np.abs(np.fft.rfft(series * w, axis=1))**2
    return np.fft.rfftfreq(n, d=dt_s) * 2*np.pi, ps.mean(0)

def find_gap_peaks(freq, psd, w_edge, nmax=NMAX_PEAKS):
    """Raw local maxima below the gap edge (parabolic-refined). Power filtering happens
    GLOBALLY across channels afterwards (v3 fix)."""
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
    return out[:nmax*2]

def global_power_filter(pk_e, pk_o):
    """v3: cut relative to the strongest peak across BOTH channels."""
    allp = pk_e + pk_o
    if not allp: return [], []
    pmax = max(p["power"] for p in allp)
    keep = lambda ps: sorted([p for p in ps if p["power"] > POWER_CUT*pmax],
                             key=lambda p: p["omega"])[:NMAX_PEAKS]
    return keep(pk_e), keep(pk_o)

def classify_mode(m, c0):
    ph = m.real
    odd_frac = float(np.abs(ph - ph[::-1, ::-1, ::-1]).mean() /
                     (np.abs(ph).mean()*2 + 1e-30))
    prof = ph[c0:, c0, c0]
    prof = prof / (np.abs(prof).max() + 1e-30)
    sig = prof[np.abs(prof) > 0.05]
    nodes = int(np.sum(np.abs(np.diff(np.sign(sig))) > 1)) if len(sig) > 1 else 0
    return dict(odd_fraction=round(odd_frac, 3), radial_nodes_on_axis=nodes)

def run_arm(xp, backend, kind, prm, OUT, tag, log=print):
    L = prm["L"]; c0 = L//2; dt_s = prm["dt"]*prm["sample_every"]
    w0_eff = (2.0/prm["dt"])*math.asin(prm["omega0"]*prm["dt"]/2.0)
    w0sq, kick, a_B = build_fields(kind, prm)
    pairs = probe_pairs(L, a_B)
    log(f"  === ARM {kind} (L={L}, a_B={a_B}, {len(pairs)} probe pairs) ===")
    n1 = int(prm["T1"]/prm["dt"])
    ev, od, _ = evolve(xp, w0sq, kick, prm, pairs, n1, log=log)
    fe, pe = spectrum(ev, dt_s); fo, po = spectrum(od, dt_s)
    pk_e, pk_o = global_power_filter(find_gap_peaks(fe, pe, w0_eff),
                                     find_gap_peaks(fo, po, w0_eff))
    for p_ in pk_e: p_["E"] = p_["omega"] - w0_eff; p_["channel"] = "even"
    for p_ in pk_o: p_["E"] = p_["omega"] - w0_eff; p_["channel"] = "odd"
    log(f"    even gap peaks: {[(round(p['omega'],6), round(p['E'],6)) for p in pk_e]}")
    log(f"    odd  gap peaks: {[(round(p['omega'],6), round(p['E'],6)) for p in pk_o]}")
    np.savez_compressed(f"{OUT}/spectra_{kind}_{tag}.npz",
                        freq_even=fe, psd_even=pe, freq_odd=fo, psd_odd=po)
    # pass-2: top-N modes BY POWER (v3 fix), presented sorted by omega
    allpk = sorted(pk_e + pk_o, key=lambda x: -x["power"])[:NMODES_MAP]
    allpk = sorted(allpk, key=lambda x: x["omega"])
    modes = []
    if allpk:
        n2 = int(prm["T2"]/prm["dt"])
        _, _, projs = evolve(xp, w0sq, kick, prm, pairs, n2,
                             proj_freqs=[p_["omega"] for p_ in allpk], log=log)
        for p_, mmap in zip(allpk, projs):
            cl = classify_mode(mmap, c0); cl.update(omega=p_["omega"], E=p_["E"], channel=p_["channel"])
            modes.append(cl); log(f"    mode w={p_['omega']:.6f}: {cl}")
        np.savez_compressed(f"{OUT}/modes_{kind}_{tag}.npz",
                            **{f"mode{k}_absslice": np.abs(m[:, :, c0]).astype(np.float16)
                               for k, m in enumerate(projs)})
    arm = dict(peaks_even=pk_e, peaks_odd=pk_o, modes=modes, a_B=a_B, omega0_eff=w0_eff)
    if pk_e and len(pk_e) >= 2 and pk_o:
        Es = [p_["E"] for p_ in pk_e]; Ep = [p_["E"] for p_ in pk_o]
        arm["ratio_E2s_over_E1"] = Es[1]/Es[0]
        arm["deg_2s2p_split_over_E2"] = abs(Ep[0]-Es[1])/abs(Es[1])
        log(f"    RATIO E2s/E1 = {Es[1]/Es[0]:.4f} (hydrogen 0.25)  2s-2p split/|E2| = {arm['deg_2s2p_split_over_E2']:.4f}")
        if len(Es) >= 3:
            arm["ratio_E3_over_E1"] = Es[2]/Es[0]
            log(f"    RATIO E3/E1 = {Es[2]/Es[0]:.4f} (hydrogen 1/9 = 0.1111)")
            if len(Ep) >= 2:
                arm["deg_3_even_odd_split"] = abs(Ep[1]-Es[2])/abs(Es[2])
                log(f"    n=3 even/odd coincidence split = {arm['deg_3_even_odd_split']:.4f}")
    return arm

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    xp, backend = get_backend(force_numpy=args.smoke)
    assert args.smoke or backend == "cupy", "GPU cupy required on Kaggle"
    OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "hydro_out"
    os.makedirs(OUT, exist_ok=True)
    mode = "smoke" if args.smoke else MODE
    prm = {"smoke": SMK, "pilot-recheck": P128, "prod-coulomb": P256, "prod-yukawa": P256}[mode]
    arms = {"smoke": ("coulomb", "yukawa"), "pilot-recheck": ("coulomb", "yukawa"),
            "prod-coulomb": ("coulomb",), "prod-yukawa": ("yukawa",)}[mode]
    tag = f"{mode}_2026-07-11"
    res = dict(mode=mode, backend=backend, params=prm, power_cut=POWER_CUT,
               envelope_E1=-prm["omega0"]*prm["g"]**2/2.0, arms={})
    print(f"HYDROGEN v3 mode={mode} backend={backend} L={prm['L']}^3 arms={arms} "
          f"envelope E1={res['envelope_E1']:.6f}", flush=True)
    for kind in arms:
        res["arms"][kind] = run_arm(xp, backend, kind, prm, OUT, tag,
                                    log=lambda m: print(m, flush=True))
        json.dump(res, open(f"{OUT}/hydrogen_{tag}_results.json", "w"), indent=1)
    open(f"{OUT}/hydrogen_{tag}.done", "w").write("done")
    print("ALL_DONE", flush=True)
