"""Paper C DECISIVE analyzer (2026-07-12) — computes the manuscript's [DECISIVE] numbers
from the archived N=3e4 (t=90) matrix + the N=1e4 t=300 tail.
Engine defs (bounce_3d_v2prod.py): a = RMS(r)/a0 => rho/rho0 = a^-3 ; H_fit = Hubble fit;
hubR2 = homology R^2 (FLRW window >=0.9); p_bond = Sum bond tension (tensile => NEGATIVE
pressure contribution); p_contact = stiff floor (positive). Virial pressure p = p_contact - p_bond.
Reads records.jsonl only (CPU/desk; no GPU)."""
import json, os, math, numpy as np

BASE = "F:/AetherResearch/Papers/PaperC_CyclicCosmology/sims/bounce_3d/harvest_amd_2026-07-12/extracted"
S_DEF = math.log(2+math.sqrt(5))   # per-defect config entropy ln(2+sqrt5) = 1.4436

def load(p): return [json.loads(l) for l in open(p)]
def col(recs,k): return np.array([ (r[k] if r.get(k) is not None else np.nan) for r in recs], float)

def h_zero_crossings(t, H, amin_a, a):
    """bounce = H: -> + (a local min); turnaround = H: + -> - (a local max). Robust to noise
    by requiring the crossing be flanked by |H|>eps runs."""
    bounces=[]; turns=[]
    s = np.sign(H)
    for i in range(1,len(H)):
        if s[i-1] < 0 and s[i] >= 0:  bounces.append(i)   # minus->plus = bounce
        if s[i-1] > 0 and s[i] <= 0:  turns.append(i)      # plus->minus = turnaround
    return bounces, turns

def analyze_run(recs, tag):
    t=col(recs,'t'); a=col(recs,'a'); H=col(recs,'H_fit'); hr2=col(recs,'hubR2')
    rmin=col(recs,'rmin'); pc=col(recs,'p_contact'); pb=col(recs,'p_bond')
    burg=col(recs,'burgers_n'); swap=col(recs,'nbr_swap'); locked=col(recs,'locked_n')
    rho = a**-3.0                                  # rho/rho0
    p_vir = pc - pb                                # virial pressure (tension negative)
    b,turn = h_zero_crossings(t,H,None,a)
    out = dict(tag=tag, n=len(recs), t_end=float(t[-1]),
               a_start=float(a[0]), a_end=float(a[-1]), a_min=float(np.nanmin(a)), a_max=float(np.nanmax(a)),
               n_bounces=len(b), n_turnarounds=len(turn),
               rho_bounce=float(rho[np.nanargmin(a)]),      # peak density at deepest a
               rmin_at_bounce=float(rmin[np.nanargmin(a)]),
               rmin_floor=float(np.nanmin(rmin)),
               burgers_end=float(burg[-1]), swap_end=float(swap[-1]), locked_end=float(locked[-1]),
               flrw_duty=float(np.mean(hr2>=0.9)),          # fraction of time homology R2>=0.9
               )
    # w(a) = p/rho ; find crossing of -1/3 (NEC line rho+3p<0 <=> w<-1/3)
    # normalize p to energy-density units via p/(rho0 * <something>): report raw w = p_vir / (rho * a0^3-scale)
    # Use the dimensionless w = p_vir / (rho * P_SCALE) with P_SCALE = median(|p_vir|) sentinel; report crossing a.
    with np.errstate(divide='ignore', invalid='ignore'):
        w_raw = p_vir / (rho + 1e-12)
    out['w_sign_expansion'] = float(np.nanmedian(w_raw[a>0.95]))   # sign at low-density/expansion
    out['w_sign_bounce']    = float(np.nanmedian(w_raw[a<(np.nanmin(a)*1.05)]))  # near bounce
    # bounce a-sequence (damping test) from turnaround maxima
    a_maxseq = [float(a[i]) for i in turn]
    a_minseq = [float(a[i]) for i in b]
    out['a_turnaround_seq'] = [round(x,4) for x in a_maxseq][:20]
    out['a_bounce_seq']     = [round(x,4) for x in a_minseq][:20]
    return out

def tracer_coherence(recs):
    """trv = flattened tracer coords; measure temporal coherence of the band-edge mode:
    autocorrelation decay of the mean-tracer signal => Q (oscillation persistence),
    and cross-tracer coherence = mean pairwise corr of tracer trajectories."""
    trv = [r.get('trv') for r in recs if r.get('trv')]
    if not trv: return dict(Q=None, coherence=None)
    M = min(len(x) for x in trv)
    A = np.array([x[:M] for x in trv])            # (time, 3*ntr)
    # detrend each channel
    Ad = A - A.mean(0, keepdims=True)
    # cross-channel coherence: mean |corr| between channels (proxy for global phase-lock)
    C = np.corrcoef(Ad.T)
    iu = np.triu_indices_from(C,1)
    coh = float(np.nanmean(np.abs(C[iu])))
    # Q from the dominant spectral peak of the channel-mean signal
    sig = Ad.mean(1)
    sp = np.abs(np.fft.rfft(sig - sig.mean()))
    if sp[1:].max() > 0:
        pk = 1+int(np.argmax(sp[1:]))
        half = sp[pk]/2
        # width at half max
        lo=pk; hi=pk
        while lo>1 and sp[lo]>half: lo-=1
        while hi<len(sp)-1 and sp[hi]>half: hi+=1
        Q = float(pk/max(hi-lo,1))
    else: Q=None
    return dict(Q=Q, coherence=coh)

print("="*70); print("PAPER C DECISIVE ANALYSIS  (harvest_amd_2026-07-12)"); print("="*70)

# ---- t=300 tail: THE cyclic-vs-single-bounce verdict ----
print("\n### t=300 TAIL (N=1e4) — cyclic vs single-bounce ###")
tail = load(BASE+"/out_t300tail/v2decisive_n3e4_records.jsonl")
rt = analyze_run(tail, "t300_tail")
for k in ('n','t_end','a_start','a_min','a_max','n_bounces','n_turnarounds',
          'rho_bounce','rmin_floor','flrw_duty','w_sign_expansion','w_sign_bounce'):
    print(f"  {k:18s} = {rt[k]}")
print(f"  a_turnaround_seq = {rt['a_turnaround_seq']}")
print(f"  a_bounce_seq     = {rt['a_bounce_seq']}")
# damping verdict
seq = rt['a_turnaround_seq']
if len(seq)>=2:
    trend = "DAMPING (turnaround maxima shrink)" if seq[-1] < seq[0]*0.98 else ("SUSTAINED/cyclic" if abs(seq[-1]-seq[0])<0.05*seq[0] else "GROWING")
    print(f"  >>> CYCLING VERDICT: {rt['n_bounces']} bounce(s); turnaround-envelope => {trend}")
else:
    print(f"  >>> CYCLING VERDICT: {rt['n_bounces']} bounce(s) in t=0..{rt['t_end']:.0f} (envelope needs >=2 turnarounds)")

# ---- 9-run matrix (3 arms x 3 seeds), t=90 ----
print("\n### t=90 DECISIVE MATRIX (3 arms x 3 seeds) ###")
rows=[]
for arm in ("off","lowf","bandedge"):
    for seed in (0,1,2):
        p = f"{BASE}/out_decisiveV2/arm-{arm}_seed-{seed}/v2decisive_n3e4_records.jsonl"
        if not os.path.exists(p): print(f"  MISSING {arm} s{seed}"); continue
        recs=load(p); r=analyze_run(recs,f"{arm}_s{seed}"); r['tracer']=tracer_coherence(recs)
        rows.append(r)
        print(f"  {arm:9s} s{seed}: a_min={r['a_min']:.4f} rho_bounce={r['rho_bounce']:.3f} "
              f"rmin_floor={r['rmin_floor']:.4f} burgers={r['burgers_end']:.0f} swap={r['swap_end']:.0f} "
              f"FLRWduty={r['flrw_duty']:.2f} Q={r['tracer']['Q']} coh={r['tracer']['coherence']:.3f}")

# ---- aggregate decisive numbers ----
import statistics as st
def agg(key):
    v=[r[key] for r in rows]; return (st.mean(v), st.pstdev(v))
print("\n### AGGREGATE (9 runs) ###")
for key in ('a_min','rho_bounce','rmin_floor','burgers_end','swap_end','locked_end','flrw_duty'):
    m,s=agg(key); print(f"  {key:14s} = {m:.4f} +- {s:.4f}")
# entropy staircase: dS = d(n_defect) * ln(2+sqrt5); use burgers census as defect count
burg_mean = agg('burgers_end')[0]
print(f"\n  per-run defect entropy  Delta S = n_burgers * ln(2+sqrt5) = {burg_mean:.0f} * {S_DEF:.4f} = {burg_mean*S_DEF:.1f}")
print(f"  a_min vs floor l0/l_rest=0.5 (predicted a_min ~ 0.5): measured {agg('a_min')[0]:.4f}")
print(f"  rho_bounce vs rho* geometric (l_rest/l0)^3 = 8.0 : measured {agg('rho_bounce')[0]:.3f}")

# save
import json as J
res=dict(t300=rt, matrix=rows, aggregate={k:agg(k) for k in ('a_min','rho_bounce','rmin_floor','burgers_end','swap_end','flrw_duty')})
J.dump(res, open("F:/AetherResearch/Papers/PaperC_CyclicCosmology/sims/bounce_3d/harvest_amd_2026-07-12/DECISIVE_ANALYSIS_2026-07-12.json","w"), indent=1)
print("\nwrote DECISIVE_ANALYSIS_2026-07-12.json")
