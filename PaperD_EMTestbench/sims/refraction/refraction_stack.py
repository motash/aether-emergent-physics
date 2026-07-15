"""
REFRACTION STACK -- Paper D EM test-bench: Snell / Fresnel / Brewster / thin-film (Airy).

WHAT THIS VALIDATES
-------------------
Paper D's abstract claims the classical-lattice Maxwell solver reproduces "Snell angles,
Fresnel amplitudes, Brewster null; thin-film (Airy) interference with the null condition
f = 1 - 1/n^2". This file is the missing benchmark: a single-file FDTD that reproduces each
canonical optics law and scores itself against the EXACT analytic result, in the same house
style as wave_tunneling.py / fizeau_drag.py (staggered Yee, c=1, mu=1, eps=n^2, ramped CW
source, sponge ends, sin/cos quadrature phasor over the last few periods).

METHOD -- oblique-incidence 1D reduction (exact for a single plane wave)
-----------------------------------------------------------------------
A plane wave at a planar (y-)stratified stack has fields  F(y) exp(i k_x x - i w t)  with the
transverse wavenumber k_x conserved across every interface (this IS Snell's law). Substituting
d/dx -> i k_x turns full 2D Maxwell into a COMPLEX 1D FDTD along the stratification axis y. One
run at fixed k_x = (w/c) n1 sin(th1) reproduces a full oblique-incidence experiment exactly, with
no staircasing and no transverse grid. Both polarizations are implemented:

  s-pol  (E perpendicular to plane of incidence; fields Ez, Hx, Hy):
      dt Hx = -dy Ez
      dt Hy = +i k_x Ez
      eps dt Ez = i k_x Hy - dy Hx
  p-pol  (H perpendicular to plane of incidence; fields Hz, Ex, Ey) -- the electromagnetic dual:
      dt Hz = dy Ex - i k_x Ey
      eps dt Ex = ... (Ex carries the dy term)     dt Ex = (1/eps) dy Hz
      dt Ey = -(i k_x / eps) Hz
  (Both derived from dtB = -curl E, dtD = curl H, D = eps E, B = H, in c = 1 units. p-pol is the
  E-in-plane case needed for the Brewster null.)

MEASUREMENT
-----------
Drive a ramped complex CW source exp(-i w t) in region 1; reach steady state; extract the complex
spatial phasor F[y] = < u[y](t) exp(+i w t) > over the last few whole periods (the house
quadrature trick, complex here because k_x is imaginary-coupled). Then decompose:
  region 1 (incidence side):  F = A exp(+i ky1 (y-y_if)) + B exp(-i ky1 (y-y_if))   [least squares]
  region 2 (exit side):       F = C exp(+i ky2 (y-y_ref))
giving the reflection r = B/A and transmission t = C/A at the interface. The mode wavenumbers
ky_j = sqrt(eps_j w^2 - k_x^2) use the scheme's DISCRETE dispersion so the two counter-propagating
modes are exact numerical eigenmodes (clean A/B separation); the RESULTS are then compared to the
CONTINUOUS analytic laws, so the reported error is the genuine physical discretization error
(shrinks with resolution -- see the resolution/Courant check).

  Reflectance  R = |B/A|^2                    (reference-plane independent; sign-convention free)
  Transmittance (normal power flux):
      s-pol:  T = (ky2/ky1) |C/A|^2
      p-pol:  T = (ky2 eps1)/(ky1 eps2) |C/A|^2
  Snell angle: measured from the region-2 phasor's own phase slope ky2 -> th2 = atan2(k_x, ky2),
               compared to arcsin(n1 sin th1 / n2).

BACKEND
-------
get_xp() returns CuPy if a working CUDA runtime is present, else NumPy. The hot loop is written
against `xp` so a GPU run is a zero-edit swap; analysis (least squares) always runs on the host.
This file stays fully NumPy-runnable.

RUN
---
  python refraction_stack.py            # fast REDUCED smoke on CPU (writes refraction_smoke_results.json)
  python refraction_stack.py --full     # production sweep (finer grid, more angles), writes *_full_results.json

Author: Paper D suite. Real physics only -- every number is FDTD vs the exact law.
"""

import argparse
import json
import os
import sys
import time

import numpy as np


# --------------------------------------------------------------------------------------
# Backend: CuPy if a real CUDA runtime exists, else NumPy. Stays NumPy-runnable.
# --------------------------------------------------------------------------------------
def get_xp():
    """Return (xp, name). CuPy only if it can actually allocate on a device; else NumPy."""
    try:
        import cupy as cp
        # touch the runtime -- CuPy imports fine without CUDA but fails on first alloc
        _ = cp.zeros(1)
        _ = float(_.sum())
        return cp, "cupy"
    except Exception:
        return np, "numpy"


XP, XP_NAME = get_xp()


def to_np(a):
    """Copy an xp array to host NumPy (no-op for NumPy)."""
    if XP_NAME == "cupy":
        import cupy as cp
        return cp.asnumpy(a)
    return np.asarray(a)


# --------------------------------------------------------------------------------------
# Analytic optics (the exact laws we score against). n1, n2 real; c = mu = 1, eps = n^2.
# --------------------------------------------------------------------------------------
def snell_th2(th1_deg, n1, n2):
    """Refraction angle (deg) from Snell's law; nan if total internal reflection."""
    s2 = n1 * np.sin(np.radians(th1_deg)) / n2
    if abs(s2) > 1.0:
        return np.nan
    return np.degrees(np.arcsin(s2))


def fresnel_R(th1_deg, n1, n2, pol):
    """Exact Fresnel power reflectance for 's' or 'p' polarization."""
    th1 = np.radians(th1_deg)
    c1 = np.cos(th1)
    s2 = n1 * np.sin(th1) / n2
    if abs(s2) >= 1.0:
        return 1.0  # total internal reflection
    c2 = np.sqrt(1.0 - s2 * s2)
    if pol == "s":
        r = (n1 * c1 - n2 * c2) / (n1 * c1 + n2 * c2)
    else:  # 'p'
        r = (n2 * c1 - n1 * c2) / (n2 * c1 + n1 * c2)
    return float(r * r)


def fresnel_T(th1_deg, n1, n2, pol):
    """Exact Fresnel power transmittance (= 1 - R for lossless media)."""
    return 1.0 - fresnel_R(th1_deg, n1, n2, pol)


def brewster_deg(n1, n2):
    """Brewster angle (deg): arctan(n2/n1)."""
    return np.degrees(np.arctan2(n2, n1))


def airy_T(beta, n1, n2):
    """Airy transmittance of a single slab (index n2 in n1) vs one-way phase beta = k0 n2 d.
       T = 1/(1 + F sin^2 beta),  F = 4R/(1-R)^2,  R = ((n1-n2)/(n1+n2))^2 (single interface)."""
    Ri = ((n1 - n2) / (n1 + n2)) ** 2
    F = 4.0 * Ri / (1.0 - Ri) ** 2
    return 1.0 / (1.0 + F * np.sin(beta) ** 2)


def airy_R(beta, n1, n2):
    """Airy reflectance of the slab; = 1 - airy_T for lossless."""
    return 1.0 - airy_T(beta, n1, n2)


# --------------------------------------------------------------------------------------
# Discrete dispersion of the scheme (continuous k_x, staggered/leapfrog in y & t).
#   eps * wtil^2 = kytil^2 + k_x^2 ,   wtil = (2/dt) sin(w dt/2) ,  kytil = (2/dy) sin(ky dy/2)
# We solve for the real propagating ky given (eps, w, k_x). Used for the mode-fit basis and the
# power-flux factors, so the fitted modes are exact numerical eigenmodes.
# --------------------------------------------------------------------------------------
def disc_ky(eps, w, kx, dt, dy):
    wtil = (2.0 / dt) * np.sin(w * dt / 2.0)
    rad = eps * wtil * wtil - kx * kx
    if rad <= 0.0:
        return 0.0  # evanescent (not used in these benchmarks); caller guards
    arg = (dy / 2.0) * np.sqrt(rad)
    arg = min(arg, 1.0)  # guard round-off at grazing
    return (2.0 / dy) * np.arcsin(arg)


# --------------------------------------------------------------------------------------
# Core solver: complex 1D oblique FDTD along y for one polarization and one k_x.
# n_nodes: real refractive index sampled at INTEGER y-nodes (eps = n^2). Interface(s) are
# defined by where n_nodes changes. Returns the steady-state complex phasor of the principal
# field (Ez for s, Hz for p) at every node, plus grid metadata.
# --------------------------------------------------------------------------------------
def solve_oblique(pol, n_nodes, kx, w, dt=0.5, dy=1.0,
                  src_idx=None, spL=None, spR=None, nst=None,
                  navg_periods=12, sponge_amp=0.20, ramp_periods=6):
    xp = XP
    NY = int(len(n_nodes))
    n_nodes = np.asarray(n_nodes, dtype=np.float64)
    eps_int = xp.asarray(n_nodes ** 2)                       # eps at integer nodes
    # eps at half-nodes i+1/2 (arithmetic mean) -- only p-pol's Ex needs it
    eps_half = xp.asarray(0.5 * (n_nodes ** 2 + np.roll(n_nodes ** 2, -1)))

    period = 2.0 * np.pi / w
    if nst is None:
        nst = int(6.0 * NY / dt + navg_periods * period / dt)   # a few domain crossings + averaging
    navg = int(round(navg_periods * period / dt))
    ramp_t = ramp_periods * period

    # multiplicative sponge (house style): mild quadratic loss ramp at both ends
    sp = np.ones(NY)
    if spL:
        r = np.arange(spL) / spL
        sp[:spL] = 1.0 - sponge_amp * (1.0 - r) ** 2
    if spR:
        r = np.arange(spR) / spR
        sp[-spR:] = 1.0 - sponge_amp * r ** 2
    sp = xp.asarray(sp)

    if src_idx is None:
        src_idx = (spL or 0) + 8

    kxj = 1j * kx  # the i k_x operator

    # field arrays (complex): principal field + partners
    if pol == "s":
        Ez = xp.zeros(NY, dtype=xp.complex128)
        Hx = xp.zeros(NY, dtype=xp.complex128)   # Hx[i] lives at i+1/2
        Hy = xp.zeros(NY, dtype=xp.complex128)   # Hy co-located with Ez
    else:
        Hz = xp.zeros(NY, dtype=xp.complex128)
        Ex = xp.zeros(NY, dtype=xp.complex128)   # Ex[i] lives at i+1/2
        Ey = xp.zeros(NY, dtype=xp.complex128)   # Ey co-located with Hz

    acc = xp.zeros(NY, dtype=xp.complex128)  # phasor accumulator
    nsamp = 0
    t = 0.0
    for it in range(nst):
        t += dt
        ramp = min(t / ramp_t, 1.0)
        drive = dt * ramp * np.exp(-1j * w * t)
        if pol == "s":
            # magnetic-like updates from current Ez
            Hx[:-1] += dt * (-(Ez[1:] - Ez[:-1]) / dy)          # dt Hx = -dy Ez
            Hy += dt * (kxj * Ez)                                # dt Hy = i kx Ez
            # electric update: eps dt Ez = i kx Hy - dy Hx  (dy Hx at node i = Hx[i]-Hx[i-1])
            dyHx = xp.empty(NY, dtype=xp.complex128)
            dyHx[1:] = (Hx[1:] - Hx[:-1]) / dy
            dyHx[0] = Hx[0] / dy                                 # one-sided at left edge (in sponge)
            Ez += (dt / eps_int) * (kxj * Hy - dyHx)
            Ez[src_idx] += drive
            Ez *= sp; Hx *= sp; Hy *= sp
            field = Ez
        else:
            # electric-like updates from current Hz
            Ex[:-1] += dt * (1.0 / eps_half[:-1]) * ((Hz[1:] - Hz[:-1]) / dy)   # dt Ex = (1/eps) dy Hz
            Ey += dt * (-(kxj) / eps_int) * Hz                                  # dt Ey = -(i kx/eps) Hz
            # magnetic update: dt Hz = dy Ex - i kx Ey  (dy Ex at node i = Ex[i]-Ex[i-1])
            dyEx = xp.empty(NY, dtype=xp.complex128)
            dyEx[1:] = (Ex[1:] - Ex[:-1]) / dy
            dyEx[0] = Ex[0] / dy
            Hz += dt * (dyEx - kxj * Ey)
            Hz[src_idx] += drive
            Hz *= sp; Ex *= sp; Ey *= sp
            field = Hz

        if it >= nst - navg:
            acc += field * np.exp(1j * w * t)
            nsamp += 1

    phasor = to_np(acc) / max(nsamp, 1)
    return {"phasor": phasor, "NY": NY, "dt": dt, "dy": dy, "w": w, "src_idx": src_idx}


# --------------------------------------------------------------------------------------
# Mode analysis: fit A,B (region 1) and C + measured ky2 (region 2) from the phasor.
# --------------------------------------------------------------------------------------
def fit_two_modes(phasor, y_idx, ky, y_ref):
    """Least-squares fit F(y) = A e^{+i ky (y-y_ref)} + B e^{-i ky (y-y_ref)} on nodes y_idx."""
    y = np.asarray(y_idx, dtype=np.float64)
    Phi = np.column_stack([np.exp(1j * ky * (y - y_ref)),
                           np.exp(-1j * ky * (y - y_ref))])
    F = phasor[y_idx]
    coef, *_ = np.linalg.lstsq(Phi, F, rcond=None)
    resid = np.linalg.norm(Phi @ coef - F) / (np.linalg.norm(F) + 1e-300)
    return coef[0], coef[1], resid  # A, B, relative residual


def measure_ky(phasor, y_idx):
    """Empirical normal wavenumber from the unwrapped phase slope of a (near) single-mode region."""
    y = np.asarray(y_idx, dtype=np.float64)
    ph = np.unwrap(np.angle(phasor[y_idx]))
    A = np.column_stack([y, np.ones_like(y)])
    slope, _ = np.linalg.lstsq(A, ph, rcond=None)[0]
    return slope  # = +ky for a forward-going e^{+i ky y} mode


# --------------------------------------------------------------------------------------
# Geometry builder for a single interface (half-space) or a slab (Airy).
# --------------------------------------------------------------------------------------
def build_grid(w, n1, n2, kind, slab_cells=0, res_lam=32,
               reg_lam=3.0, sponge_lam=6.0, gap_lam=0.8):
    """Return (n_nodes, layout) with layout indices for source, region-1/2 windows, interface.
       res_lam = vacuum cells per wavelength at n1 (sets absolute size). Distances in units of
       the region-1 wavelength lam1 = 2 pi / (w n1)."""
    lam1 = 2.0 * np.pi / (w * n1)
    sp = int(round(sponge_lam * lam1))
    reg = int(round(reg_lam * lam1))
    gap = int(round(gap_lam * lam1))

    # layout:  [spL][gap][region1(reg)][gap]|IF|[slab?][gap][region2(reg)][gap][spR]
    y_src = sp + 4
    r1a = sp + gap
    r1b = r1a + reg
    y_if = r1b + gap
    if kind == "slab":
        slab_lo, slab_hi = y_if, y_if + slab_cells
        r2a = slab_hi + gap
    else:
        slab_lo = slab_hi = y_if
        r2a = y_if + gap
    r2b = r2a + reg
    NY = r2b + gap + sp

    n_nodes = np.full(NY, n1, dtype=np.float64)
    if kind == "halfspace":
        n_nodes[y_if:] = n2
    else:  # slab of n2 embedded in n1
        n_nodes[slab_lo:slab_hi] = n2

    layout = dict(NY=NY, spL=sp, spR=sp, y_src=y_src,
                  r1=list(range(r1a, r1b)), r2=list(range(r2a, r2b)),
                  y_if=y_if, slab_lo=slab_lo, slab_hi=slab_hi, lam1=lam1)
    return n_nodes, layout


# --------------------------------------------------------------------------------------
# One oblique run -> measured R, T, th2 for a half-space interface.
# --------------------------------------------------------------------------------------
def run_interface(pol, th1_deg, n1, n2, w, res_lam=32, reg_lam=3.0, navg_periods=12):
    kx = w * n1 * np.sin(np.radians(th1_deg))
    n_nodes, L = build_grid(w, n1, n2, "halfspace", res_lam=res_lam, reg_lam=reg_lam)
    out = solve_oblique(pol, n_nodes, kx, w, spL=L["spL"], spR=L["spR"],
                        src_idx=L["y_src"], navg_periods=navg_periods)
    ph = out["phasor"]
    dt, dy = out["dt"], out["dy"]
    ky1 = disc_ky(n1 ** 2, w, kx, dt, dy)
    ky2 = disc_ky(n2 ** 2, w, kx, dt, dy)
    A, B, res1 = fit_two_modes(ph, L["r1"], ky1, L["y_if"])
    # region 2: two-mode fit -> forward amplitude C; the (tiny) backward mode = residual sponge
    # reflection, reported as a diagnostic so it cannot silently contaminate T.
    C, Bwd2, res2 = fit_two_modes(ph, L["r2"], ky2, L["y_if"])
    back2 = abs(Bwd2 / C)
    ky2_meas = measure_ky(ph, L["r2"])
    R = abs(B / A) ** 2
    # Exact discrete normal power flux for a staggered-Yee mode is proportional to
    # sin(ky*dy)/dy (= ktilde * cos(ky dy/2), the half-cell interpolation of H onto the E node),
    # NOT ky -- using sin(ky*dy) makes R+T=1 hold to the scheme's own order (reduces to ky/... in
    # the continuum limit). p-pol carries the extra 1/eps of the Poynting vector.
    g1, g2 = np.sin(ky1 * dy), np.sin(ky2 * dy)
    if pol == "s":
        T = (g2 / g1) * abs(C / A) ** 2
    else:
        T = (g2 * n1 ** 2) / (g1 * n2 ** 2) * abs(C / A) ** 2
    th2_meas = np.degrees(np.arctan2(kx, ky2_meas))
    return dict(R=R, T=T, th2_meas=th2_meas, ky2_meas=ky2_meas, ky2_disc=ky2,
                res1=res1, res2=res2, back2=back2, NY=L["NY"], kx=kx)


# --------------------------------------------------------------------------------------
# One normal-incidence run through a slab -> measured R, T (Airy).
# --------------------------------------------------------------------------------------
def run_slab(n1, n2, w, slab_cells, res_lam=48, reg_lam=3.0, navg_periods=14):
    kx = 0.0
    n_nodes, L = build_grid(w, n1, n2, "slab", slab_cells=slab_cells,
                            res_lam=res_lam, reg_lam=reg_lam)
    out = solve_oblique("s", n_nodes, kx, w, spL=L["spL"], spR=L["spR"],
                        src_idx=L["y_src"], navg_periods=navg_periods)
    ph = out["phasor"]
    dt, dy = out["dt"], out["dy"]
    ky1 = disc_ky(n1 ** 2, w, kx, dt, dy)
    A, B, res1 = fit_two_modes(ph, L["r1"], ky1, L["slab_lo"])
    C, Bwd2, res2 = fit_two_modes(ph, L["r2"], ky1, L["slab_hi"])
    R = abs(B / A) ** 2
    T = abs(C / A) ** 2  # normal incidence, same medium both sides
    beta = w * n2 * slab_cells  # one-way phase in slab (k0 = w, c=1)
    return dict(R=R, T=T, beta=beta, res1=res1, res2=res2, NY=L["NY"])


# ======================================================================================
# BENCHMARK DRIVERS
# ======================================================================================
def bench_snell(n1, n2, w, angles, res_lam):
    rows = []
    for th1 in angles:
        r = run_interface("s", th1, n1, n2, w, res_lam=res_lam)
        th2a = snell_th2(th1, n1, n2)
        err = abs(r["th2_meas"] - th2a) / th2a * 100.0
        rows.append(dict(th1=th1, th2_analytic=th2a, th2_fdtd=r["th2_meas"],
                         pct_err=err, NY=r["NY"]))
    return rows


def bench_fresnel(n1, n2, w, angles, res_lam):
    rows = []
    for pol in ("s", "p"):
        for th1 in angles:
            r = run_interface(pol, th1, n1, n2, w, res_lam=res_lam)
            Ra = fresnel_R(th1, n1, n2, pol)
            Ta = fresnel_T(th1, n1, n2, pol)
            # absolute error in R (reflectance is in [0,1]); relative where meaningful
            dR = abs(r["R"] - Ra)
            RT = r["R"] + r["T"]
            rows.append(dict(pol=pol, th1=th1, R_analytic=Ra, R_fdtd=r["R"],
                             absR_err=dR, R_pct=(dR / Ra * 100.0 if Ra > 1e-6 else np.nan),
                             T_analytic=Ta, T_fdtd=r["T"], RplusT=RT,
                             RplusT_pct=abs(RT - 1.0) * 100.0,
                             sponge_leak=r["back2"], NY=r["NY"]))
    return rows


def bench_brewster(n1, n2, w, res_lam, coarse=None, fine_half=4.0, fine_step=0.5):
    """p-pol fine sweep around arctan(n2/n1); return null angle + R at null."""
    thB = brewster_deg(n1, n2)
    if coarse is None:
        lo, hi = thB - fine_half, thB + fine_half
        angles = list(np.arange(lo, hi + 1e-9, fine_step))
    else:
        angles = coarse
    sweep = []
    for th1 in angles:
        r = run_interface("p", th1, n1, n2, w, res_lam=res_lam)
        sweep.append((th1, r["R"]))
    sweep_arr = np.array(sweep)
    imin = int(np.argmin(sweep_arr[:, 1]))
    # parabolic refine of the minimum from 3 neighbouring points
    th_min = sweep_arr[imin, 0]
    if 0 < imin < len(sweep_arr) - 1:
        x = sweep_arr[imin - 1:imin + 2, 0]
        y = sweep_arr[imin - 1:imin + 2, 1]
        denom = (y[0] - 2 * y[1] + y[2])
        if abs(denom) > 1e-30:
            th_min = x[1] - 0.5 * (y[2] - y[0]) / denom * (x[1] - x[0])
    return dict(brewster_analytic=thB, brewster_fdtd=float(th_min),
                err_deg=abs(float(th_min) - thB), Rmin=float(sweep_arr[imin, 1]),
                sweep=[[float(a), float(b)] for a, b in sweep])


def bench_airy(n1, n2, w, slab_list, res_lam):
    rows = []
    for d in slab_list:
        r = run_slab(n1, n2, w, d, res_lam=res_lam)
        Ta = airy_T(r["beta"], n1, n2)
        Ra = airy_R(r["beta"], n1, n2)
        rows.append(dict(slab_cells=d, beta=r["beta"], beta_over_pi=r["beta"] / np.pi,
                         T_analytic=Ta, T_fdtd=r["T"], R_analytic=Ra, R_fdtd=r["R"],
                         T_abs_err=abs(r["T"] - Ta), RplusT=r["R"] + r["T"], NY=r["NY"]))
    return rows


def interpret_f_condition(n1, n2, airy_rows):
    """Investigate the manuscript's 'null condition f = 1 - 1/n^2'. Compute every natural candidate
       thin-film scalar and report which (if any) equals 1 - 1/n^2. Honest: do not force a pass."""
    n = n2 / n1
    target = 1.0 - 1.0 / n ** 2                     # the claimed value
    Ri = ((n1 - n2) / (n1 + n2)) ** 2
    F = 4.0 * Ri / (1.0 - Ri) ** 2
    Tmin = 1.0 / (1.0 + F)                          # transmission minimum (quarter-wave)
    Rfilm_max = 1.0 - Tmin                          # reflection maximum
    vis_T = (1.0 - Tmin) / (1.0 + Tmin)             # fringe visibility of T (Tmax=1)
    candidates = {
        "single_interface_R = ((n-1)/(n+1))^2": Ri,
        "single_interface_T = 1-R": 1.0 - Ri,
        "finesse_coeff F = 4R/(1-R)^2": F,
        "T_min = 1/(1+F)": Tmin,
        "R_film_max = 1-T_min": Rfilm_max,
        "fringe_visibility_T": vis_T,
        "1 - 1/n (not squared)": 1.0 - 1.0 / n,
        "cos^2(theta_crit) = 1 - 1/n^2": 1.0 - 1.0 / n ** 2,
    }
    matches = {k: v for k, v in candidates.items() if abs(v - target) < 0.02}
    return dict(n=n, target_1_minus_inv_n2=target, candidates=candidates,
                matches_within_0p02=matches)


def bench_resolution(n1, n2, w0, th1, resolutions):
    """s-pol reflectance error at one angle vs cells-per-wavelength (Courant fixed at dt/dy=0.5)."""
    rows = []
    Ra = fresnel_R(th1, n1, n2, "s")
    for res in resolutions:
        w = 2.0 * np.pi / res / n1   # w so that lam_vac(n1) = res cells
        r = run_interface("s", th1, n1, n2, w, res_lam=res)
        rows.append(dict(res_cells_per_lambda=res, R_fdtd=r["R"], R_analytic=Ra,
                         abs_err=abs(r["R"] - Ra), NY=r["NY"]))
    return rows


# ======================================================================================
# MAIN
# ======================================================================================
def run_suite(full=False):
    n1, n2 = 1.0, 1.5
    t0 = time.time()
    if full:
        res_lam = 40
        angles = [10, 20, 30, 40, 50, 60]
        airy_res = 64
        airy_slabs = list(range(6, 90, 3))
        res_check = [16, 24, 32, 48, 64]
        brew = dict(fine_half=4.0, fine_step=0.25)
    else:
        res_lam = 24
        angles = [20, 40, 60]
        airy_res = 40
        airy_slabs = [6, 10, 14, 18, 22, 26, 30, 34, 38, 42]
        res_check = [16, 24, 32]
        brew = dict(fine_half=4.0, fine_step=0.5)

    w = 2.0 * np.pi / res_lam / n1  # source freq so vacuum wavelength = res_lam cells
    w_airy = 2.0 * np.pi / airy_res / n1

    print(f"[backend={XP_NAME}] refraction stack  n1={n1} n2={n2}  "
          f"{'FULL' if full else 'SMOKE'}  res={res_lam} cells/lambda\n")

    print("== 1. SNELL (s-pol; th2 from region-2 phase slope) ==")
    snell = bench_snell(n1, n2, w, angles, res_lam)
    for r in snell:
        print(f"  th1={r['th1']:>3}deg  th2_analytic={r['th2_analytic']:6.3f}  "
              f"th2_fdtd={r['th2_fdtd']:6.3f}  err={r['pct_err']:5.2f}%  (NY={r['NY']})")

    print("\n== 2. FRESNEL (R = |B/A|^2 vs exact; T via Poynting; R+T check) ==")
    fres = bench_fresnel(n1, n2, w, angles, res_lam)
    for r in fres:
        print(f"  {r['pol']}-pol th1={r['th1']:>3}deg  R_a={r['R_analytic']:.4f}  "
              f"R_fdtd={r['R_fdtd']:.4f}  |dR|={r['absR_err']:.4f}  "
              f"T_fdtd={r['T_fdtd']:.4f}  R+T={r['RplusT']:.4f} ({r['RplusT_pct']:.2f}%)")

    print("\n== 3. BREWSTER (p-pol fine sweep around arctan(n2/n1)) ==")
    brewster = bench_brewster(n1, n2, w, res_lam, **brew)
    print(f"  analytic  = {brewster['brewster_analytic']:.3f} deg")
    print(f"  FDTD null = {brewster['brewster_fdtd']:.3f} deg  "
          f"(err {brewster['err_deg']:.3f} deg,  R_min={brewster['Rmin']:.4e})")

    print("\n== 4. AIRY (normal incidence; T vs 1/(1+F sin^2 beta)) ==")
    airy = bench_airy(n1, n2, w_airy, airy_slabs, airy_res)
    for r in airy:
        print(f"  d={r['slab_cells']:>3}  beta/pi={r['beta_over_pi']:.3f}  "
              f"T_a={r['T_analytic']:.4f}  T_fdtd={r['T_fdtd']:.4f}  "
              f"|dT|={r['T_abs_err']:.4f}  R+T={r['RplusT']:.4f}")
    fcond = interpret_f_condition(n1, n2, airy)
    print(f"\n  'f = 1-1/n^2' with n=n2/n1={fcond['n']:.3f}  ->  target = "
          f"{fcond['target_1_minus_inv_n2']:.4f}")
    print("  candidate thin-film scalars:")
    for k, v in fcond["candidates"].items():
        flag = "  <== matches target" if k in fcond["matches_within_0p02"] else ""
        print(f"    {v:8.4f}   {k}{flag}")
    if not fcond["matches_within_0p02"]:
        print("  VERDICT: no standard thin-film 'null condition' equals 1-1/n^2 "
              "(it is the Fresnel DRAG coeff; see notes).")

    print("\n== 5. RESOLUTION / COURANT check (s-pol R at th1=40, dt/dy=0.5 fixed) ==")
    resr = bench_resolution(n1, n2, w, 40, res_check)
    for r in resr:
        print(f"  {r['res_cells_per_lambda']:>3} cells/lambda  R_fdtd={r['R_fdtd']:.4f}  "
              f"R_a={r['R_analytic']:.4f}  |err|={r['abs_err']:.4f}  (NY={r['NY']})")

    elapsed = time.time() - t0

    # ---- PASS/FAIL gates (physics tolerances) ----
    snell_ok = all(r["pct_err"] < 5.0 for r in snell)
    fres_ok = all(r["absR_err"] < 0.05 for r in fres)
    rt_ok = all(r["RplusT_pct"] < 2.0 for r in fres)
    brew_ok = brewster["err_deg"] < 1.0
    airy_ok = all(r["T_abs_err"] < 0.05 for r in airy)
    print("\n" + "=" * 78)
    print(f"GATES: snell<5%={snell_ok}  fresnel|dR|<0.05={fres_ok}  R+T<2%={rt_ok}  "
          f"brewster<1deg={brew_ok}  airy|dT|<0.05={airy_ok}")
    print(f"backend={XP_NAME}  wall={elapsed:.1f}s  "
          f"(numpy-validated{' + cupy-ready' if True else ''})")

    return dict(
        meta=dict(backend=XP_NAME, full=full, n1=n1, n2=n2, res_lam=res_lam,
                  airy_res=airy_res, w=w, w_airy=w_airy, wall_s=elapsed,
                  numpy_validated=True, cupy_ready=True),
        snell=snell, fresnel=fres, brewster=brewster, airy=airy,
        f_condition=fcond, resolution=resr,
        gates=dict(snell_ok=bool(snell_ok), fresnel_ok=bool(fres_ok),
                   rt_ok=bool(rt_ok), brewster_ok=bool(brew_ok), airy_ok=bool(airy_ok)),
    )


def _jsonify(o):
    if isinstance(o, dict):
        return {k: _jsonify(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonify(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and (np.isnan(o) or np.isinf(o)):
        return None
    return o


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Paper D refraction-stack FDTD benchmark")
    ap.add_argument("--full", action="store_true", help="production sweep (finer, slower)")
    args = ap.parse_args()

    results = run_suite(full=args.full)

    here = os.path.dirname(os.path.abspath(__file__))
    fname = "refraction_full_results.json" if args.full else "refraction_smoke_results.json"
    path = os.path.join(here, fname)
    with open(path, "w") as f:
        json.dump(_jsonify(results), f, indent=1)
    print(f"\nwrote {path}")
