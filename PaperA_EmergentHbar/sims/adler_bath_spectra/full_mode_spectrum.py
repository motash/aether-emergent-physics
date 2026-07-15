#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
full_mode_spectrum.py -- FULL massless-mode content of the chiral spin supersolid,
AUTO-ESCALATING until converged, with TIMESTAMPED LOGGING and CHECKPOINT/AUTO-RESUME.
Nonlinear-GR completion #3 (Phase6/36).  Claude, 2026-06-15.
*** LONG, self-tuning run (hours-to-a-day). Safe to interrupt -- it resumes. ***

QUESTION  Does the medium have EXTRA gapless modes beyond the 2 light-magnons? Any extra
  gapless SCALAR coupling to curvature => Brans-Dicke => PPN violation (Phase6/36).

RESOLUTION/SELF-TUNING  3 phase points (REF-SAT validation, REF-NEEL=light state,
  SUPERSOLID) x 2 k-directions; seed-averaged spectra; gapless-vs-gapped by k->0
  extrapolation of omega(k); resolution tiers (L=16..48) escalate until the gapless COUNT
  and lowest GAP converge tier-to-tier (else NOT-CONVERGED is reported honestly).

LOGGING   every action/result is timestamped to full_mode_spectrum.log (and stdout).
RESUME    after each ground-state relax and each spectrum measurement, progress is
  checkpointed (full_mode_spectrum_ckpt.pkl, atomic write). On restart it reloads and
  SKIPS completed work -- interrupt any time (Ctrl-C, reboot) and just re-run.

GATES  energy conservation <1% per spectrum.   DEPS: numpy.
RUN:  cd <dir>; python full_mode_spectrum.py     (logs to file; also: tail -f the .log)
"""

import os, pickle, datetime
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LOG_FILE = os.path.join(HERE, "full_mode_spectrum.log")
CKPT_FILE = os.path.join(HERE, "full_mode_spectrum_ckpt.pkl")

JXY = 1.0
OFFS = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (1, -1, 0), (-1, 1, 0), (0, 0, 1), (0, 0, -1)]
DT = 0.01
# tiers: (L, LZ, T_EVOLVE, n_seeds, anneal_nT, anneal_sweeps) -- pipeline validated at L=8,10
TIERS = [(16, 4, 60.0, 2, 50, 15),
         (24, 6, 90.0, 3, 80, 25),
         (32, 6, 120.0, 4, 110, 35),
         (40, 8, 160.0, 5, 140, 45),
         (48, 8, 200.0, 6, 170, 55)]
GAP_TOL = 0.08
CONV_GAP = 0.05
PHASES = {"REF-SAT (D=3,h=12)": (3.0, 12.0),
          "REF-NEEL (D=1,h=0)": (1.0, 0.0),
          "SUPERSOLID (D=2.2,h=5.2)": (2.2, 5.2)}
KDIRS = {"in-plane": (1, 0, 0), "interlayer": (0, 0, 1)}
NS = [1, 2, 3, 4, 5, 6]


def log(msg):
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = "[%s] %s" % (ts, msg)
    print(line, flush=True)
    with open(LOG_FILE, "a") as f:
        f.write(line + "\n")


def save_ckpt(state):
    tmp = CKPT_FILE + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(state, f)
    os.replace(tmp, CKPT_FILE)          # atomic -> never a half-written checkpoint


def load_ckpt():
    if os.path.exists(CKPT_FILE):
        try:
            with open(CKPT_FILE, "rb") as f:
                s = pickle.load(f)
            if s.get("tiers") != list(TIERS):
                log("checkpoint is for a DIFFERENT TIERS config -- starting fresh (no stale reuse)")
            else:
                log("RESUME: loaded checkpoint (%d results, %d cached GS)" % (len(s["results"]), len(s["gs"])))
                return s
        except Exception as e:
            log("checkpoint unreadable (%s) -- starting fresh" % e)
    return {"results": {}, "gs": {}, "tiers": list(TIERS)}


# ---------------- physics core ----------------
def grids(L, LZ):
    return np.meshgrid(np.arange(L), np.arange(L), np.arange(LZ), indexing="ij")


def nsum(S, L, LZ):
    sx = np.zeros((L, L, LZ)); sy = np.zeros((L, L, LZ)); sz = np.zeros((L, L, LZ))
    for (dx, dy, dz) in OFFS:
        n = np.roll(S, (-dx, -dy, -dz), axis=(0, 1, 2)); sx += n[..., 0]; sy += n[..., 1]; sz += n[..., 2]
    return sx, sy, sz


def Beff(S, D, h, L, LZ):
    sx, sy, sz = nsum(S, L, LZ)
    return np.stack([-JXY * sx, -JXY * sy, -D * JXY * sz + h], axis=-1)


def energy(S, D, h, L, LZ):
    sx, sy, sz = nsum(S, L, LZ)
    return 0.5 * (JXY * (S[..., 0] * sx + S[..., 1] * sy) + D * JXY * S[..., 2] * sz).sum() - h * S[..., 2].sum()


def relax(D, h, L, LZ, nT, sweeps, seed):
    gx, gy, gz = grids(L, LZ)
    SUB = (gx[:, :, 0] + 2 * gy[:, :, 0]) % 3
    COLOR = SUB[:, :, None] * 2 + (np.arange(LZ) % 2)[None, None, :]
    masks = [COLOR == k for k in range(6)]
    rng = np.random.RandomState(seed)
    v = rng.normal(size=(L, L, LZ, 3)); S = v / np.linalg.norm(v, axis=-1, keepdims=True); JZ = D * JXY
    for T in np.geomspace(2.0, 0.01, nT):
        sig = max(0.08, T ** 0.5)
        for _ in range(sweeps):
            for m in masks:
                sx, sy, sz = nsum(S, L, LZ); cur = S[m]; c = cur.shape[0]
                eo = JXY * (cur[:, 0] * sx[m] + cur[:, 1] * sy[m]) + JZ * cur[:, 2] * sz[m] - h * cur[:, 2]
                pr = cur + sig * rng.normal(size=(c, 3)); pr /= np.linalg.norm(pr, axis=1, keepdims=True)
                en = JXY * (pr[:, 0] * sx[m] + pr[:, 1] * sy[m]) + JZ * pr[:, 2] * sz[m] - h * pr[:, 2]
                acc = rng.rand(c) < np.exp(-(en - eo) / T); cur[acc] = pr[acc]; S[m] = cur
    for _ in range(50):
        for m in masks:
            B = Beff(S, D, h, L, LZ); S[m] = (B / (np.linalg.norm(B, axis=-1, keepdims=True) + 1e-12))[m]
    return S


def relax_converged(D, h, L, LZ, nT, sweeps):
    best, bE = None, np.inf
    for s in range(3):
        S = relax(D, h, L, LZ, nT, sweeps, 101 * s + 5); E = energy(S, D, h, L, LZ)
        if E < bE - 1e-6:
            best, bE = S, E
    return best, bE


def rk4(S, D, h, L, LZ):
    def d(s): return -np.cross(s, Beff(s, D, h, L, LZ))
    k1 = d(S); k2 = d(S + .5 * DT * k1); k3 = d(S + .5 * DT * k2); k4 = d(S + DT * k3)
    S = S + (DT / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    return S / np.linalg.norm(S, axis=-1, keepdims=True)


def branch_peaks(Sgs, D, h, L, LZ, kdir, T, nseeds):
    gx, gy, gz = grids(L, LZ)
    nst = int(T / DT)
    phases = {n: np.exp(-1j * 2 * np.pi * n * (kdir[0] * gx + kdir[1] * gy + kdir[2] * gz) / L) for n in NS}
    fr = np.fft.fftfreq(nst, d=DT) * 2 * np.pi; pos = fr > 0; frp = fr[pos]
    acc = {n: np.zeros(int(np.sum(pos))) for n in NS}; edev = 0.0
    for sd in range(nseeds):
        rng = np.random.RandomState(31 * sd + 3)
        S = Sgs + 0.03 * rng.normal(size=Sgs.shape); S /= np.linalg.norm(S, axis=-1, keepdims=True)
        E0 = energy(S, D, h, L, LZ); rec = {n: np.empty((nst, 3), dtype=complex) for n in NS}
        for t in range(nst):
            S = rk4(S, D, h, L, LZ); dev = S - Sgs
            for n in NS:
                ph = phases[n]
                rec[n][t, 0] = np.sum(dev[..., 0] * ph); rec[n][t, 1] = np.sum(dev[..., 1] * ph); rec[n][t, 2] = np.sum(dev[..., 2] * ph)
            if t % 250 == 0:
                edev = max(edev, abs(energy(S, D, h, L, LZ) - E0) / (abs(E0) + 1e-9))
        for n in NS:
            for c in range(3):
                acc[n] += np.abs(np.fft.fft(rec[n][:, c] - rec[n][:, c].mean()))[pos]
    out = {}
    for n in NS:
        spc = acc[n]; thr = 0.1 * spc.max()
        pk = [frp[i] for i in range(1, len(spc) - 1) if spc[i] > thr and spc[i] >= spc[i - 1] and spc[i] > spc[i + 1]]
        pk = sorted(pk); merged = []
        for w in pk:
            if not merged or w - merged[-1] > 0.05 * (w + 1e-9):
                merged.append(w)
        out[n] = merged
    return out, edev


def kmag(n, L):
    return 2 * np.sin(np.pi * n / L)


def analyze(out, L, nbranch=4):
    ks = np.array([kmag(n, L) for n in NS]); gaps = []
    for b in range(nbranch):
        wk = np.array([out[n][b] if len(out[n]) > b else np.nan for n in NS]); ok = ~np.isnan(wk)
        if ok.sum() >= 2:
            A = np.vstack([ks[ok], np.ones(int(ok.sum()))]).T
            slope, icpt = np.linalg.lstsq(A, wk[ok], rcond=None)[0]
            gaps.append(max(icpt, 0.0))
    return gaps


def main():
    log("==================== full_mode_spectrum START ====================")
    state = load_ckpt(); results = state["results"]; gs = state["gs"]

    def tier_summary(ti):
        return {(p, d): (results[(ti, p, d)][1], results[(ti, p, d)][0][0] if results[(ti, p, d)][0] else np.nan)
                for p in PHASES for d in KDIRS if (ti, p, d) in results}

    converged_all = False
    for ti, (L, LZ, T, nseeds, nT, sweeps) in enumerate(TIERS, 1):
        log("#### TIER %d : L=%d LZ=%d T=%.0f seeds=%d ####" % (ti, L, LZ, T, nseeds))
        for pname, (D, h) in PHASES.items():
            gkey = (ti, pname)
            if gkey in gs:
                Sgs = gs[gkey]; log("  GS cached: %s" % pname)
            else:
                log("  relaxing GS: %s ..." % pname)
                Sgs, E = relax_converged(D, h, L, LZ, nT, sweeps)
                gs[gkey] = Sgs; save_ckpt(state); log("  GS done: %s  E=%.3f  [checkpointed]" % (pname, E))
            for dname, kdir in KDIRS.items():
                rkey = (ti, pname, dname)
                if rkey in results:
                    g, ng, ed = results[rkey]; log("  [cached] %s %s -> %d gapless  gaps=%s" % (pname, dname, ng, np.round(g, 3)))
                    continue
                log("  measuring: %s %s ..." % (pname, dname))
                out, ed = branch_peaks(Sgs, D, h, L, LZ, kdir, T, nseeds)
                if ed > 0.01:
                    log("  !! GATE G1 FAILED energy drift %.3f -- aborting" % ed); raise SystemExit(1)
                g = analyze(out, L); ng = sum(1 for x in g if x < GAP_TOL)
                results[rkey] = (g, ng, ed); save_ckpt(state)
                log("  RESULT %s %s -> %d gapless  gaps=%s  (edev=%.1e) [checkpointed]" % (pname, dname, ng, np.round(g, 3), ed))
        # convergence vs previous tier
        if ti >= 2:
            cur, prv = tier_summary(ti), tier_summary(ti - 1)
            conv = bool(cur) and all(k in prv and cur[k][0] == prv[k][0]
                                     and (np.isnan(cur[k][1]) or abs(cur[k][1] - prv[k][1]) <= CONV_GAP) for k in cur)
            if conv:
                log(">>> CONVERGED at tier %d (gapless counts & lowest gaps stable vs tier %d)" % (ti, ti - 1))
                converged_all = True; break
            else:
                log("  tier %d not yet converged vs tier %d -- escalating" % (ti, ti - 1))

    last = max(t for t in range(1, len(TIERS) + 1) if any((t, p, d) in results for p in PHASES for d in KDIRS))
    log("==================== RESULT %s ====================" % ("[CONVERGED]" if converged_all else "[NOT CONVERGED @ cap]"))
    for p in PHASES:
        for d in KDIRS:
            if (last, p, d) in results:
                g, ng, ed = results[(last, p, d)]
                log("  %-26s %-10s : %d gapless, lowest gap=%.3f" % (p, d, ng, g[0] if g else float("nan")))
    log("READ: SUPERSOLID gapless count vs REF-NEEL (light). Extra gapless = phason/Goldstone;")
    log("if a curvature-coupled scalar -> Brans-Dicke -> PPN risk (Phase6/36). REF-SAT should be 0.")
    log("==================== DONE ====================")


if __name__ == "__main__":
    main()
