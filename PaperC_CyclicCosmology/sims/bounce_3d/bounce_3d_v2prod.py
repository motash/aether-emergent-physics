"""Paper C -- decisive-v2 PRODUCTION engine (LOSSLESS, UNBREAKABLE bonds) -- bounce_3d_v2prod.py
COPY of bounce_3d_v2.py (the smoked engine) with MINIMAL production additions; the original
bounce_3d_v2.py is kept BYTE-UNTOUCHED. All physics/census/robustness identical to v2.

=========================== PROD ADDITIONS (this file only) ==================================
--seed  (int, default 0): at startup torch.manual_seed(seed) + np.random.seed(seed), and a
        dedicated numpy Generator default_rng(seed) draws a REPRODUCIBLE micro-jitter added to
        the initial ball positions:  r <- r + N(0,1)*1e-3*l_rest  (per-ball, per-axis, iid).
        The jitter is applied ONCE, on a fresh start only (never on --resume; it is baked into
        the checkpointed r). Bond connectivity (bi/bj) and the axis-partner table J are the
        REFERENCE (un-jittered) lattice topology -- jitter only perturbs positions, so different
        seeds are independent realizations of the SAME network, seeding chaotic divergence.
        seed=0 is itself a (reproducible) perturbed realization, distinct from the unseeded v2.
--N     (int, default 0=mode default): explicit override of the target N (so N=3e4 is explicit).
--arm   (off|bandedge|lowf; default "" = fall back to explicit --pump/--pump_frac/--wp):
        the o3-approved 3-arm pump config for the decisive kit --
          off       : P0 = 0                          (no pump)
          bandedge  : P0 = 2% F_esc, wp = sqrt(kcore/M)  (hard-core band-edge / clock frequency)
          lowf      : P0 = 2% F_esc, wp = 0.42           (low-f control; 0.42 = 2*pi/T_cycle with
                      T_cycle ~= 15 from the smoke2 calibration -- half-cycle bounce at t~=7.6,
                      so full cycle ~= 15; 2*pi/15 = 0.419 ~= 0.42).
        F_esc = kf*|PE0|/(N*l_rest) as in v2. --arm overrides --pump_frac/--wp when set.
SPOT-AUDIT (o3 10% mid-flight check): at t >= 0.5*tmax the run prints ONE clear
        "ENERGY-AUDIT (spot ...)" line reporting dE_books so far, so a diverging run is caught
        mid-flight rather than only at the end.
result json also records: arm, seed  (traceability).
==============================================================================================

o3-APPROVED spec (RERUN_LEDGER entry "o3 retroactive review 2026-07-09c", item A3 + amendments).

ONTOLOGY (P1/P2 working hypotheses, o3 impact assessment 2026-07-09): strings are virtual and
UNBREAKABLE (no sigma_c, no snap, no Esnap sink -- bonds live forever), medium is LOSSLESS.
Total-energy books must stay FLAT: books(t) = E(t) - W_pump(t) must equal E0 at all times.
Any leak = integrator bug OR a real finding -> flag it, never absorb it.

PUMP (OFF by default; --pump P0 absolute, or --pump_frac F as fraction of the escape force scale):
  Per-ball global radial drive  F_i = P0 * sin(w_p * t) * r_hat_i,  r_hat from the cluster COM.
  TWO CANONICAL ARMS (o3 2026-07-09c):
    (1) band-edge arm (DEFAULT): w_p = sqrt(kcore/M)  (hard-core band-edge scale; the clock-
        hypothesis frequency).  --wp 0 selects this default.
    (2) low-frequency control arm (Paper-G compatibility): w_p ~ 2*pi/T_cycle.  At decisive
        fidelity T_cycle ~ 15 (smoke2 calibration: bounce at t=7.6) -> use --wp 0.42.
  P0 formula for ON-runs: escape-KE force scale  F_esc = kf*|PE0| / (N * l_rest)
  (the launch kinetic energy per ball, converted to a force over one lattice spacing).
  Canonical ON amplitude = 2% of F_esc  (--pump_frac 0.02).  o3: may be raised to 5% iff the
  logged dl_max stays small (<~ 0.05*l_rest).  Pump WORK is integrated per step (W_pump, fp64)
  and enters every energy audit and the final books: books = E - W_pump.

PER-SAMPLE CENSUS (in addition to all old-engine fields: t, a, H_fit, hubR2, trv 100-tracers,
Rhalf, KE, PE_el, p_contact, p_bond, rmin, tension quantiles Tq85/Tq95/Tmax over ALL bonds
(no-snap adaptation); the snap fields are dropped):
  dl_max      max over bonds of |d - l_rest|  (o3: validates raising P0 from 2% to 5%).
  nbr_swap    count of balls whose CURRENT 6-nearest-neighbour set differs from their t=0 set
              (chunked kNN; baseline computed with the same kernel at t=0 -> exactly 0 at start).
              Census restricted to balls whose t=0 6-NN set is UNAMBIGUOUS (6th-neighbour distance
              < 1.01*l_rest, i.e. full axis coordination): boundary balls have degenerate
              diagonal 6th neighbours (sqrt(2) ties) whose topk order flips under infinitesimal
              motion -- a ~25%-of-N noise floor if left in (found in gate smoke). Census size is
              recorded in the result json as n_swap_census.
  locked_n    count of bonds with |d - l_rest|/l_rest > 0.1 ("locked strain" defect census);
  E_defect    their summed TENSION elastic energy 0.5*kappa*(d-l_rest)^2 for d>l_rest (slack
              bonds carry no string energy; their frustration is geometric -> locked_n only).
  burgers_n   discrete Burgers-circuit census (o3-MANDATED: neighbour-swap alone misses glide/
              annihilation): for each ball, walk the 4-step plaquette loop of its initial-lattice
              site in each of the 3 lattice planes (xy, yz, xz) using CURRENT positions; each hop
              moves to the CURRENT 6-NN neighbour best aligned with the hop direction; loop-
              closure failure |sum of edge vectors| = |r_end - r_start| > 0.5*l_rest marks the
              site as dislocation-threaded.
              STRAIN-INVARIANT REFERENCE (gate-smoke fix): the hop direction is NOT the global
              lattice axis but the current direction of the hopping ball's OWN initial axis
              partner (local reference frame). Global-axis hops false-positived ~75% of the
              census under the large smooth anisotropic strain of mid-flight collapse (Tq95
              stretch ~44% at t~5); with the local reference the loop closes exactly under ANY
              smooth deformation and fails only on genuine topological rewiring along the
              circuit. HOP CANDIDATE SHELL k=12 (not 6): under mid-flight anisotropic strain the
              axis partners legitimately leave the 6-NN set (diagonals overtake them), which
              false-positived ~60% of the census; within the 12-NN shell every interior axis
              partner remains findable at smoke strains (validated on the t=4.0 snapshot:
              885/1490 fails at k=6 -> 0 at k=12). nbr_swap remains a strict 6-NN census.
              Census restricted to balls whose 3 loops all close at t=0 (self-calibrating
              baseline mask; size recorded in the result json as n_burgers_census).
  eflux_norm  coarse local energy-flux divergence (o3-MANDATED): balls binned on an 8x8x8 grid
  eflux_top   over the (0.5%..99.5% per-axis quantile) cluster bbox; per-cell E = sum of ball
              KE + half-share bond elastic + half-share core contact energy; rate =
              (E_cell - E_cell_prev)/(t - t_prev) on the comoving-bbox grid. eflux_norm = L2 norm
              over the 512 cells; eflux_top = top-8 [cell_index, rate] pairs by |rate|.
              First sample (and first after a resume or rollback) has no previous -> null.
  Ek_hist     32-bin per-ball kinetic-energy histogram for the S(t) entropy estimator
              (Phase6/130 coarse-grained H-theorem): bins linear in KE_i/<KE_i> over [0,8],
              overflow clamped into the last bin; Ek_scale = <KE_i> is recorded alongside so
              S = -sum p ln p + ln(Ek_scale) is recoverable in analysis.

ROBUSTNESS (kept from the old engine): chunked fp32 pair kernel + fp64 state/accumulation,
block-adaptive dt (0.05*l0/vmax cap), per-interval energy audit (|d books|/|E0| > 5e-3 ->
checkpoint rollback + dt halving, abort at dt floor /64), incremental JSONL, --resume,
YIELD-file cooperative yield (exit code 3).
AMENDED CHECKPOINT RULE (o3 data-safety mandate 2026-07-09c): checkpoint at audit-passed states
when (it - last_ck >= 2000) OR (>= 25 wall-minutes since the last checkpoint), whichever first.
ROCm determinism (o3): if torch.version.hip -> torch.use_deterministic_algorithms(True,
warn_only=True), printed at startup.
FIX vs old engine: p_contact no longer includes the pair-kernel diagonal self-term (old records
carried a constant spurious offset ~N*kcore*l0/2; forces and energy books were never affected).
WRITE-ONCE: refuses to append to an existing records file unless --resume (data discipline).

Physics otherwise = gate physics (validated): strings pull-only kappa, ball cores d<l0 (kcore),
all-pairs softened gravity (eps=0.2*l0), kick-drift integrator, dt = 0.05*sqrt(M/kcore).

Usage:
  python bounce_3d_v2prod.py --mode smoke2     [--outroot DIR] [--tmax T] [--N n] [--seed S] [--arm off|bandedge|lowf]
  python bounce_3d_v2prod.py --mode v2decisive [--outroot DIR] [--tmax T] [--N n] [--seed S] [--arm off|bandedge|lowf]
  (legacy: [--pump P0 | --pump_frac F] [--wp W] still honoured when --arm is not set)
Modes: smoke2 = N~2000 decisive-fidelity (kcore=2500, kf=0.4, tmax 25);
       v2decisive = N~3e4, kcore=2500, kf=0.4, tmax 90, pump per flags.
"""
import torch, numpy as np, json, time, os, argparse, math, sys

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True)
ap.add_argument("--outroot", default=os.path.expanduser("~/aether_paperc_v2"))
ap.add_argument("--resume", default="")
ap.add_argument("--tmax", type=float, default=0.0, help="override mode default tmax (0 = mode default)")
ap.add_argument("--pump", type=float, default=0.0, help="pump amplitude P0 (absolute force units); 0 = OFF")
ap.add_argument("--pump_frac", type=float, default=0.0,
                help="pump amplitude as a fraction of F_esc = kf*|PE0|/(N*l_rest); overrides --pump if >0")
ap.add_argument("--wp", type=float, default=0.0,
                help="pump angular frequency; 0 = band-edge default sqrt(kcore/M); low-f control arm ~2*pi/T_cycle")
ap.add_argument("--census_every", type=int, default=1,
                help="run the heavy census (kNN/burgers/eflux/hist) every K-th diagnostic sample (default 1)")
# ---- PROD additions ----
ap.add_argument("--seed", type=int, default=0,
                help="PROD: RNG seed; sets torch/np seeds and a reproducible 1e-3*l_rest position micro-jitter")
ap.add_argument("--N", type=int, default=0,
                help="PROD: explicit target-N override (0 = mode default: smoke2=2000, v2decisive=30000)")
ap.add_argument("--arm", type=str, default="",
                help="PROD pump arm: off | bandedge | lowf ; overrides --pump_frac/--wp when set")
A = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_default_dtype(torch.float64)
torch.set_num_threads(os.cpu_count() or 4)              # CPU lane: torch defaults to too few threads
CDM = ("use_mm_for_euclid_dist" if getattr(torch.version, "hip", None) else "donot_use_mm_for_euclid_dist")
# ^ CUDA/CPU: donot_use_mm avoids |a|^2+|b|^2-2ab cancellation. ROCm: its donot_use_mm cdist kernel
#   returns NaN at large N (verified 2026-07-10 on gfx: 24406 NaNs at N=3e4); the mm path is correct
#   there (0 NaN, dmin=0). Platform-selected so DGX(CUDA) and AMD(ROCm) each use their working path.
if torch.version.hip is not None:                       # o3 ROCm determinism mandate
    torch.use_deterministic_algorithms(True, warn_only=True)
    print("[ROCm] torch.use_deterministic_algorithms(True, warn_only=True) ENABLED", flush=True)

# ---- PROD: reproducible seeding ----
SEED = A.seed
SEED_JITTER = 1e-3                                       # position jitter amplitude in units of l_rest
torch.manual_seed(SEED); np.random.seed(SEED)
JIT_RNG = np.random.default_rng(SEED)                   # dedicated stream for the position jitter

# ---- PROD: resolve the pump ARM into effective (pump_frac, wp) ----
ARM_LABEL = A.arm.lower()
if ARM_LABEL == "off":
    EFF_PUMP_FRAC, EFF_WP = 0.0, 0.0
elif ARM_LABEL == "bandedge":
    EFF_PUMP_FRAC, EFF_WP = 0.02, 0.0                   # wp=0 -> band-edge sqrt(kcore/M) resolved in run()
elif ARM_LABEL == "lowf":
    EFF_PUMP_FRAC, EFF_WP = 0.02, 0.42                  # 0.42 = 2*pi/T_cycle, T_cycle~=15 (smoke2 calib)
elif ARM_LABEL in ("", "none"):
    ARM_LABEL = "none"
    EFF_PUMP_FRAC, EFF_WP = A.pump_frac, A.wp           # legacy: fall back to explicit flags
else:
    sys.exit("unknown --arm (off | bandedge | lowf)")

L_REST = 1.0; L0 = 0.5; KAPPA = 2.0; EPS = 0.2*L0; M = 1.0; G = 0.02
CHUNK = 32768   # single-chunk for N<=32768 (our decisive N=1e4 and appendix N=3e4): eliminates the
                # per-chunk Python/launch overhead -> 0.9->0.31 s/step at N=3e4 on ROCm (2026-07-10 profiled).
                # Memory at N=3e4 single-chunk ~15-20GB (fits AMD 51GB / DGX 119GB); at N=1e4 trivial.
AX = None   # lattice axes, set after device known

def build(Ntarget):
    R = (3*Ntarget/(4*math.pi))**(1/3)*L_REST            # cubic lattice ~1 node/cell
    g = np.arange(-int(R)-1, int(R)+2)
    P = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3).astype(float)
    P = P[np.linalg.norm(P, axis=1) <= R]
    r = torch.tensor(P, device=dev)
    bi = []; bj = []
    for i0 in range(0, len(P), CHUNK):
        d = torch.cdist(r[i0:i0+CHUNK], r)
        ii, jj = torch.where((d > 0.1) & (d < 1.01*L_REST))
        bi.append(ii+i0); bj.append(jj)
    bi = torch.cat(bi); bj = torch.cat(bj)
    k = bi < bj
    # axis-partner table J [N,6] (cols +x,-x,+y,-y,+z,-z; -1 if site absent) for the
    # strain-invariant Burgers circuit (local reference directions)
    Pi = P.astype(int)
    key = {tuple(c): i for i, c in enumerate(map(tuple, Pi))}
    offs = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
    Jnp = np.full((len(Pi), 6), -1, dtype=np.int64)
    for i, c in enumerate(map(tuple, Pi)):
        for kk, o in enumerate(offs):
            Jnp[i, kk] = key.get((c[0]+o[0], c[1]+o[1], c[2]+o[2]), -1)
    J = torch.tensor(Jnp, device=dev)
    return r, bi[k], bj[k], J

def forces_energy(r, bi, bj, kcore, need_rmin=False, need_perball=False):
    """Chunked fp32 pair kernel (gravity + core), fp64 accumulation. Bonds unbreakable, pull-only.
    Pair force via exact cdist + matmul identity  sum_j S_ij (r_i - r_j) = rowsum(S) r_i - S @ r
    (avoids the [chunk,N,3] displacement tensor; ~4-5x faster on CPU, same math as old engine)."""
    N = len(r); f = torch.zeros_like(r)
    p_contact = torch.zeros((), device=dev); rmin = torch.tensor(9e9, device=dev)
    e_core = torch.zeros(N, device=dev) if need_perball else None
    r32 = r.float()
    for i0 in range(0, N, CHUNK):
        d = torch.cdist(r32[i0:i0+CHUNK], r32, compute_mode=CDM)
        d2 = d*d
        w = -G*M*M/torch.pow(d2 + EPS*EPS, 1.5)
        idx = torch.arange(i0, min(i0+CHUNK, N), device=dev) - i0
        w[idx, idx+i0] = 0.0
        cm = (d < L0)
        cw = torch.where(cm, kcore*(L0-d)/d.clamp_min(1e-9), torch.zeros_like(d))
        cw[idx, idx+i0] = 0.0
        S = w + cw
        f[i0:i0+CHUNK] += (S.sum(1, keepdim=True)*r32[i0:i0+CHUNK] - S@r32).double()
        if need_rmin:
            dd = d.clone(); dd[idx, idx+i0] = 9e9
            rmin = torch.minimum(rmin, dd.min())
        pcv = torch.where(cm, kcore*(L0-d), torch.zeros_like(d))
        pcv[idx, idx+i0] = 0.0                            # FIX: no diagonal self-term (old-engine offset)
        p_contact += pcv.sum().double()/2
        if need_perball:
            co = torch.where(cm, 0.5*kcore*(L0-d)**2, torch.zeros_like(d))
            co[idx, idx+i0] = 0.0
            e_core[i0:i0+CHUNK] = 0.5*co.sum(1).double()  # half-share per member; sums to total pair E
    db_vec = r[bi] - r[bj]; db = db_vec.norm(dim=1)
    T = torch.where(db > L_REST, KAPPA*(db-L_REST), torch.zeros_like(db))
    Fb = (T/db.clamp_min(1e-9))[:, None]*db_vec
    f.index_add_(0, bi, -Fb); f.index_add_(0, bj, Fb)
    PE_el = torch.where(db > L_REST, 0.5*KAPPA*(db-L_REST)**2, torch.zeros_like(db)).sum()
    return f, T, db, PE_el, p_contact, rmin, e_core

def total_E(r, v, bi, bj, kcore):
    N = len(r); PE = torch.zeros((), device=dev)
    for i0 in range(0, N, CHUNK):
        d = torch.cdist(r[i0:i0+CHUNK], r, compute_mode=CDM)   # fp64 exact
        idx = torch.arange(i0, min(i0+CHUNK, N), device=dev) - i0
        pe = -G*M*M/torch.sqrt(d*d + EPS*EPS)
        co = torch.where(d < L0, 0.5*kcore*(L0-d)**2, torch.zeros_like(d))
        pe[idx, idx+i0] = 0.0; co[idx, idx+i0] = 0.0
        PE += (pe+co).sum()/2
    db = (r[bi]-r[bj]).norm(dim=1)
    PE += torch.where(db > L_REST, 0.5*KAPPA*(db-L_REST)**2, torch.zeros_like(db)).sum()
    return 0.5*M*(v*v).sum() + PE

# ---------- census kernels ----------
def knn12(r):
    """Indices [N,12] of the 12 nearest neighbours (self excluded, distance-ascending), chunked
    fp32. Columns [:6] = the 6-NN set (nbr_swap census); the full 12 = the Burgers hop candidate
    shell (k=6 loses the axis partners under mid-flight anisotropic strain -- validated on the
    t=4.0 smoke snapshot: 885/1490 false loop failures at k=6 vs 0 at k=12)."""
    N = len(r); out = []
    r32 = r.float()
    for i0 in range(0, N, CHUNK):
        d = torch.cdist(r32[i0:i0+CHUNK], r32, compute_mode=CDM)
        idx = torch.arange(i0, min(i0+CHUNK, N), device=dev) - i0
        d[idx, idx+i0] = 9e9
        out.append(d.topk(12, largest=False).indices)
    return torch.cat(out)

def burgers_fail(r, nn, J):
    """Per-ball bool: any of the 3 plaquette loops (xy,yz,xz) fails closure by > 0.5*l_rest.
    STRAIN-INVARIANT hops: the hop direction from ball b along lattice direction (axis,sign) is
    the CURRENT unit vector towards b's OWN initial axis partner J[b] (falls back to the global
    axis where the partner site is absent); the hop then moves to the current 6-NN neighbour of
    b best aligned with that direction. Under any smooth deformation the partner is selected and
    the loop closes exactly; failure = genuine 6-NN topology rewiring along the circuit."""
    N = len(r)
    r32 = r.float()
    disp = r32[nn] - r32[:, None, :]                       # [N,k,3] hop-candidate shell (k=12)
    u = disp / disp.norm(dim=2, keepdim=True).clamp_min(1e-9)
    def hop(cur, axis, sign):
        col = axis*2 + (0 if sign > 0 else 1)
        jref = J[cur, col]
        dvec = torch.where(jref[:, None] >= 0,
                           r32[jref.clamp_min(0)] - r32[cur],
                           sign*AX[axis].expand(len(cur), 3))
        dvec = dvec / dvec.norm(dim=1, keepdim=True).clamp_min(1e-9)
        score = (u[cur]*dvec[:, None, :]).sum(-1)          # [Nc,6]
        return nn[cur, score.argmax(1)]
    start = torch.arange(N, device=dev)
    fail = torch.zeros(N, dtype=torch.bool, device=dev)
    for (p, q) in ((0, 1), (1, 2), (0, 2)):
        cur = start
        for axis, sign in ((p, 1), (q, 1), (p, -1), (q, -1)):
            cur = hop(cur, axis, sign)
        fail |= (r[cur]-r[start]).norm(dim=1) > 0.5*L_REST
    return fail

def eflux_cells(r, e_ball):
    """Bin per-ball energies on an 8x8x8 grid over the quantile-clipped cluster bbox."""
    lo = torch.quantile(r, 0.005, dim=0); hi = torch.quantile(r, 0.995, dim=0)
    span = (hi-lo).clamp_min(1e-9)
    cell = (((r-lo)/span)*8).long().clamp(0, 7)
    cidx = cell[:, 0]*64 + cell[:, 1]*8 + cell[:, 2]
    E = torch.zeros(512, device=dev).index_add_(0, cidx, e_ball)
    return E

# ---------- main run ----------
def run(tag, Ntarget, kf, kcore, tmax, outdir):
    global AX
    AX = torch.eye(3, device=dev, dtype=torch.float32)
    os.makedirs(outdir, exist_ok=True)
    rec_path = os.path.join(outdir, f"{tag}_records.jsonl")
    ck_path  = os.path.join(outdir, f"{tag}_ckpt.pt")
    if os.path.exists(rec_path) and not A.resume:
        sys.exit(f"[{tag}] REFUSING to touch existing {rec_path} (write-once; use --resume or a new outdir)")
    r, bi, bj, J = build(Ntarget); N = len(r); NB = len(bi)
    tracer = torch.linspace(0, N-1, 100).long().to(dev)    # clock-coherence tracers (o3 Q4)
    dt = 0.05*math.sqrt(M/kcore)
    v = None; E0 = None; it0 = 0; tsim = 0.0; W_pump = 0.0
    P0 = A.pump; wp = EFF_WP if EFF_WP > 0 else math.sqrt(kcore/M)
    if A.resume and os.path.exists(ck_path):
        ck = torch.load(ck_path)
        r, v = ck["r"].to(dev), ck["v"].to(dev)
        it0, E0, dt, tsim, W_pump = ck["it"], ck["E0"], ck["dt"], ck["tsim"], ck["W_pump"]
        P0, wp, a0 = ck["P0"], ck["wp"], ck["a0"]
        nn0s = ck["nn0s"].to(dev); census_mask = ck["census_mask"].to(dev)
        swap_mask = ck["swap_mask"].to(dev)
        print(f"[{tag}] RESUMED it={it0} t={tsim:.1f} dt={dt} W_pump={W_pump:.3f} "
              f"ARM={ARM_LABEL} SEED={SEED}", flush=True)
    else:
        # PROD: reproducible seed-dependent micro-jitter of initial positions (independent
        # realizations of the SAME reference network -- bonds/J unchanged). Fresh start only.
        jit = torch.tensor(JIT_RNG.standard_normal((N, 3)) * SEED_JITTER * L_REST, device=dev)
        r = r + jit
        E = total_E(r, torch.zeros_like(r), bi, bj, kcore)  # PE only (v=0)
        PE0 = E.item()
        H0 = math.sqrt(2*kf*abs(PE0)/(M*(r*r).sum().item()))
        v = H0*r                                            # sub-escape outward launch
        E0 = total_E(r, v, bi, bj, kcore).item()
        a0 = math.sqrt((r*r).sum(1).mean().item())
        F_esc = kf*abs(PE0)/(N*L_REST)                      # escape-KE force scale (header formula)
        if EFF_PUMP_FRAC > 0:
            P0 = EFF_PUMP_FRAC*F_esc
        print(f"[{tag}] N={N} NB={NB} PE0={PE0:.1f} F_esc={F_esc:.4f} "
              f"PUMP={'ON' if P0 != 0 else 'OFF'} P0={P0:.5f} wp={wp:.3f} "
              f"(band-edge sqrt(kcore/M)={math.sqrt(kcore/M):.3f}) "
              f"ARM={ARM_LABEL} SEED={SEED} jitter={SEED_JITTER}*l_rest", flush=True)
        nn12_0 = knn12(r)                                   # t=0 neighbour baseline (same kernel)
        nn0 = nn12_0[:, :6]
        nn0s = nn0.sort(dim=1).values
        swap_mask = (r[nn0[:, 5]]-r).norm(dim=1) < 1.01*L_REST   # unambiguous 6-NN (no sqrt(2) ties)
        census_mask = ~burgers_fail(r, nn12_0, J)           # burgers baseline: loops that close at t=0
        torch.save(dict(r=r.cpu(), v=v.cpu(), it=0, E0=E0, dt=dt, tsim=0.0, W_pump=0.0,
                        P0=P0, wp=wp, a0=a0, nn0s=nn0s.cpu(), census_mask=census_mask.cpu(),
                        swap_mask=swap_mask.cpu()), ck_path)
    n_census = int(census_mask.sum().item())
    nst = int(tmax/(0.05*math.sqrt(M/kcore)))               # nominal, progress display only
    t0 = time.time(); last_ck = it0; last_ck_wall = time.time()
    dt_base = dt
    book_ref = total_E(r, v, bi, bj, kcore).item() - W_pump
    vmax_blk = 0.0
    eprev = None                                            # (cell energies, t) for eflux
    ndiag = 0
    spot_done = (tsim >= 0.5*tmax)                          # PROD spot-audit fires once at t=0.5*tmax
    with open(rec_path, "a") as REC:
        it = it0
        while tsim < tmax:
            need_diag = (it % 50 == 0)
            need_census = need_diag and (ndiag % max(A.census_every, 1) == 0)
            f, T, db, PE_el, p_con, rmin, e_core = forces_energy(
                r, bi, bj, kcore, need_rmin=need_diag, need_perball=need_census)
            if P0 != 0.0:
                rc = r - r.mean(0)
                rn = rc.norm(dim=1, keepdim=True).clamp_min(1e-9)
                Fp = (P0*math.sin(wp*tsim))*rc/rn
                f = f + Fp
            v = v + dt*f/M
            r = r + dt*v
            if P0 != 0.0:
                W_pump += float((Fp*v).sum())*dt            # work along actual displacement v_new*dt
            tsim += dt
            # PROD 10% spot-audit: one clear mid-flight books check so a bad run is caught early
            if not spot_done and tsim >= 0.5*tmax:
                Es = total_E(r, v, bi, bj, kcore).item()
                dEs = abs(Es - W_pump - E0)/abs(E0)
                print(f"[{tag}] ENERGY-AUDIT (spot t=0.5*tmax) t={tsim:.2f} E={Es:.1f} "
                      f"W_pump={W_pump:.4f} books={Es-W_pump:.1f} E0={E0:.1f} "
                      f"dE_books={dEs:.2e} {'OK' if dEs < 5e-3 else 'HIGH!!'}", flush=True)
                spot_done = True
            vb = v.norm(dim=1).max().item()
            if vb > vmax_blk: vmax_blk = vb
            if need_diag:
                ndiag += 1
                a = math.sqrt((r*r).sum(1).mean().item())/a0
                rc_ = r - r.mean(0); vc_ = v - v.mean(0)
                Rr = rc_.norm(dim=1).clamp_min(1e-9)
                vr = (rc_*vc_).sum(1)/Rr
                mb = Rr < 2*Rr.median()                     # bulk: r < 2*R_half
                Hf = float((vr[mb]*Rr[mb]).sum()/(Rr[mb]*Rr[mb]).sum())
                ssr = float(((vr[mb]-Hf*Rr[mb])**2).sum()); sst = float(((vr[mb]-vr[mb].mean())**2).sum())
                rec = dict(it=it, t=round(tsim, 3), a=round(a, 5),
                           H_fit=round(Hf, 5), hubR2=round(1-ssr/max(sst, 1e-12), 4),
                           trv=[round(x, 4) for x in v[tracer].flatten().tolist()],
                           Rhalf=round(Rr.median().item(), 4),
                           KE=round((0.5*M*(v*v).sum()).item(), 3),
                           PE_el=round(PE_el.item(), 3), p_contact=round(p_con.item(), 3),
                           p_bond=round(T.sum().item(), 3), rmin=round(rmin.item(), 4),
                           Tq85=round(torch.quantile(T, 0.85).item(), 4),
                           Tq95=round(torch.quantile(T, 0.95).item(), 4),
                           Tmax=round(T.max().item(), 4),
                           dl_max=round((db-L_REST).abs().max().item(), 4))
                lock = (db-L_REST).abs()/L_REST > 0.1
                rec["locked_n"] = int(lock.sum().item())
                rec["E_defect"] = round(torch.where(lock & (db > L_REST),
                                                    0.5*KAPPA*(db-L_REST)**2,
                                                    torch.zeros_like(db)).sum().item(), 4)
                if P0 != 0.0:
                    rec["Wp"] = round(W_pump, 4)
                    rec["Fp_now"] = round(P0*math.sin(wp*tsim), 5)
                if need_census:
                    nn12 = knn12(r)
                    rec["nbr_swap"] = int((nn12[:, :6].sort(dim=1).values[swap_mask]
                                           != nn0s[swap_mask]).any(1).sum().item())
                    rec["burgers_n"] = int(burgers_fail(r, nn12, J)[census_mask].sum().item())
                    KEi = 0.5*M*(v*v).sum(1)
                    eb = torch.where(db > L_REST, 0.5*KAPPA*(db-L_REST)**2, torch.zeros_like(db))
                    e_ball = KEi + e_core
                    e_ball = e_ball.index_add(0, bi, 0.5*eb).index_add(0, bj, 0.5*eb)
                    E_cells = eflux_cells(r, e_ball)
                    if eprev is not None:
                        rate = (E_cells-eprev[0])/max(tsim-eprev[1], 1e-9)
                        rec["eflux_norm"] = round(rate.norm().item(), 4)
                        tv, ti = rate.abs().topk(8)
                        rec["eflux_top"] = [[int(i), round(rate[i].item(), 3)] for i in ti]
                    else:
                        rec["eflux_norm"] = None; rec["eflux_top"] = None
                    eprev = (E_cells, tsim)
                    scale = KEi.mean().clamp_min(1e-30)
                    hist = torch.histc((KEi/scale).clamp(0, 8-1e-6).float(), bins=32, min=0.0, max=8.0)
                    rec["Ek_scale"] = float(f"{scale.item():.6g}")
                    rec["Ek_hist"] = [int(x) for x in hist.tolist()]
                REC.write(json.dumps(rec)+"\n"); REC.flush()
            if it % 100 == 0 and it > it0:
                if os.path.exists(os.path.join(outdir, "YIELD")):
                    torch.save(dict(r=r.cpu(), v=v.cpu(), it=it, E0=E0, dt=dt_base, tsim=tsim,
                                    W_pump=W_pump, P0=P0, wp=wp, a0=a0,
                                    nn0s=nn0s.cpu(), census_mask=census_mask.cpu(),
                                    swap_mask=swap_mask.cpu()), ck_path)
                    print(f"[{tag}] YIELDED at t={tsim:.1f} (foreign GPU process); ckpt saved", flush=True)
                    sys.exit(3)
                E1 = total_E(r, v, bi, bj, kcore).item()
                book1 = E1 - W_pump
                dE_int = abs(book1-book_ref)/abs(E0)        # PER-INTERVAL drift of the books
                if dE_int > 5e-3:
                    if dt_base < 0.05*math.sqrt(M/kcore)/64:
                        print(f"[{tag}] ABORT: dt floor reached, dE_int={dE_int:.2e}", flush=True); break
                    if os.path.exists(ck_path):
                        ck = torch.load(ck_path)
                        r, v = ck["r"].to(dev), ck["v"].to(dev)
                        it, tsim, W_pump = ck["it"], ck["tsim"], ck["W_pump"]
                        book_ref = total_E(r, v, bi, bj, kcore).item() - W_pump
                        eprev = None                        # eflux baseline invalid after rollback
                    dt_base *= 0.5
                    print(f"[{tag}] AUDIT FAIL dE_int={dE_int:.2e} -> rollback t={tsim:.1f}, "
                          f"dt_base={dt_base:.6f}", flush=True)
                    continue
                book_ref = book1                            # rebase on pass
                dt = min(dt_base, 0.05*L0/max(vmax_blk, 1e-9)); vmax_blk = 0.0
                # AMENDED ckpt rule (o3): step rule OR >=25 wall-minutes, whichever first
                if it - last_ck >= 2000 or (time.time()-last_ck_wall) >= 25*60:
                    torch.save(dict(r=r.cpu(), v=v.cpu(), it=it, E0=E0, dt=dt_base, tsim=tsim,
                                    W_pump=W_pump, P0=P0, wp=wp, a0=a0,
                                    nn0s=nn0s.cpu(), census_mask=census_mask.cpu(),
                                    swap_mask=swap_mask.cpu()), ck_path)
                    last_ck = it; last_ck_wall = time.time()
                    print(f"[{tag}] ckpt it={it}/~{nst} t={tsim:.1f} dE_int={dE_int:.1e} "
                          f"wall={time.time()-t0:.0f}s", flush=True)
            it += 1
    E1 = total_E(r, v, bi, bj, kcore).item()
    res = dict(tag=tag, N=N, NB=NB, kf=kf, kcore=kcore, tmax=tmax, dt_final=dt,
               arm=ARM_LABEL, seed=SEED,
               P0=P0, wp=wp, W_pump=round(W_pump, 4),
               dE_books=abs(E1-W_pump-E0)/abs(E0),
               n_burgers_census=n_census, n_swap_census=int(swap_mask.sum().item()),
               virial_end=(2*0.5*M*(v*v).sum()/abs(total_E(r, 0*v, bi, bj, kcore))).item(),
               wall_s=round(time.time()-t0, 1))
    with open(os.path.join(outdir, f"{tag}_result.json"), "w") as g: json.dump(res, g, indent=1)
    print(f"[{tag}] DONE {json.dumps(res)}", flush=True)
    return res

OUT = A.outroot
if A.mode == "smoke2":        # N~2000 decisive-fidelity smoke (lossless/unbreakable)
    run("v2smoke_n2k", A.N if A.N > 0 else 2000, 0.4, 2500.0, A.tmax if A.tmax > 0 else 25.0, OUT)
elif A.mode == "v2decisive":  # decisive-v2: N=3e4, kcore=2500, kf=0.4, t=90, pump per flags
    run("v2decisive_n3e4", A.N if A.N > 0 else 30000, 0.4, 2500.0, A.tmax if A.tmax > 0 else 90.0, OUT)
else:
    sys.exit("unknown mode (smoke2 | v2decisive)")
print("ALL_DONE", flush=True)
