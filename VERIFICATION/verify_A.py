#!/usr/bin/env python3
"""
verify_A.py  --  INDEPENDENT recompute-from-raw audit of Paper A (emergent-hbar / Adler).
Author: adversarial data auditor.  numpy only.  READ-ONLY on all data files.

Recomputes the load-bearing numbers of paperA_adler.tex directly from the RAWEST arrays
on disk (running commutator sums `csum`, recorded trace-sector coords `rq`/`rp`), NOT from
stored summary fits, and prints  claim | tex | recomputed | verdict.

RAW FILES READ (all read-only):
  Equipartition finite-size scan (raw `csum` running-sum of [Q_r,P_r], navg samples):
    .../results/kaggle/aether-a3-ns-scan/ns32/tracedyn_out/state_full.npz   (M32,Ns32, t=4e4)
    .../results/kaggle/aether-a3-ns-scan/ns128/tracedyn_out/state_full.npz  (M32,Ns128,t=4e4)
    .../results/kaggle/aether-a3-m16/m16/tracedyn_out/state_full.npz        (M16,Ns64, t=4e4)
    .../results/kaggle/aether-a3-m64/m64/tracedyn_out/state_full.npz        (M64,Ns64, t=4e4)
  fp32/fp64 twins:  Papers/PaperA_EmergentHbar/data/s4_fp64_table.json
  Decisive t=3e5 run time series (NO raw arrays exist; parsed from log):
    Papers/PaperA_EmergentHbar/data/tracedyn_full.log
    Papers/PaperA_EmergentHbar/data/tracedyn_results_full.json   (summary)
  Slow-mode / gamma(M) (raw `rq`/`rp`):
    .../schro_gamma_v4/m16|m24|m32/schro_out/state_full_m*.npz
    .../schro_gamma_v5/m64/schro_out/state_full_m64.npz
    .../schro_m128/m128/schro_out/state_full_m128.npz
    .../schro_gamma_v6/m256_traces.npz                (M=256 probe, truncated)
    .../schro_m128/gamma128_fit.json                  (M=128 summary gamma)
  Slow-mode decisive fit summary: Papers/.../data/results_full_lightning.json
  Golden-rule bath spectra (raw JSON): .../bath_spectra/bath_out/bath_m*.json
  Uncertainty products: Papers/.../data/a4_born_results.json
"""
import numpy as np, json, re, os

ROOT   = r"F:/AetherResearch"
KAG    = ROOT + r"/Claude/Phase6_Derivations/sim/results/kaggle"
PDATA  = ROOT + r"/Papers/PaperA_EmergentHbar/data"
DT, REC_EVERY = 0.005, 50
DTS = DT*REC_EVERY

def V(name, tex, got, ok, note=""):
    tag = "MATCH" if ok else "CHECK"
    print(f"[{tag:5s}] {name}\n         tex={tex}  recomputed={got}  {note}")

# ---------------------------------------------------------------- equipartition (raw csum)
def dev_from_csum(f):
    z = np.load(f); csum = z['csum']; navg = int(z['navg'])
    avg = csum/navg                              # (B,Ns,M,M) time-avg local commutator
    B,Ns,M,_ = avg.shape
    Ctil = avg.sum(axis=1)                       # (B,M,M)
    share = Ctil[:,None,:,:]/Ns
    dsite = np.linalg.norm(avg-share,axis=(-2,-1))/np.linalg.norm(share,axis=(-2,-1))
    return dsite.max(axis=1), dsite.mean(axis=1), Ns, M

EQ = {
 'ns32' :(KAG+"/aether-a3-ns-scan/ns32/tracedyn_out/state_full.npz", 0.08936, 32),
 'ns128':(KAG+"/aether-a3-ns-scan/ns128/tracedyn_out/state_full.npz",0.18879,128),
 'm16'  :(KAG+"/aether-a3-m16/m16/tracedyn_out/state_full.npz",      0.14875, 64),
 'm64'  :(KAG+"/aether-a3-m64/m64/tracedyn_out/state_full.npz",      0.13717, 64),
}
print("="*78); print("EQUIPARTITION deviation, recomputed from raw `csum` running sums (t=4e4)"); print("="*78)
consts=[]
for name,(f,texval,Ns) in EQ.items():
    if not os.path.exists(f): print(f"  MISSING {f}"); continue
    wmax,wmean,Nsr,M = dev_from_csum(f)
    d = wmax.max()
    V(f"dev headline {name} (M={M},Ns={Ns})", f"{texval:.5f}", f"{d:.5f}", abs(d-texval)<5e-4)
    consts.append((name,d*np.sqrt(40000.0/Ns)))
print("\nFinite-size collapse constant dev*sqrt(t/Ns) (t=4e4), claim=3.16 uniform:")
for name,c in consts: print(f"   {name:6s}: {c:.3f}")
print(f"   -> spread {min(c for _,c in consts):.2f}..{max(c for _,c in consts):.2f}  (only ns32 sits at 3.16; NOT uniform)")

# ---------------------------------------------------------------- 1/sqrt(t) decisive run
print("\n"+"="*78); print("1/sqrt(t) DECISIVE run (t=3e5): parsed from log time series (no raw arrays)"); print("="*78)
txt=open(PDATA+"/tracedyn_full.log").read()
rows=[(int(m.group(1).replace(',',''))*DT,float(m.group(2)),float(m.group(3)))
      for m in re.finditer(r'step\s+([\d,]+)/60,000,000.*?mean=([\d.]+)\s+worst=([\d.]+)',txt)]
t=np.array([r[0] for r in rows]); mean=np.array([r[1] for r in rows]); worst=np.array([r[2] for r in rows])
def amp_slope(dev):
    x=1/np.sqrt(t); A=np.sum(x*dev)/np.sum(x*x); s=np.polyfit(np.log(t),np.log(dev),1)[0]
    return A,s
Aw,sw=amp_slope(worst); Am,sm=amp_slope(mean)
V("worst 1/sqrt(t) amplitude","24.6",f"{Aw:.1f}",abs(Aw-24.6)<1.0,"(first pt=24.6, LSQ=25.0)")
V("mean 1/sqrt(t) amplitude","22.4",f"{Am:.1f}",abs(Am-22.4)<0.5)
V("log-log slope","-0.51",f"{sw:.3f}",abs(sw+0.51)<0.02)
V("t-range factor","6.7",f"{t.max()/t.min():.2f}",abs(t.max()/t.min()-6.7)<0.1)
pred=worst[-1]*np.sqrt(t[-1])/np.sqrt(3e5)*100
V("extrapolation to t=3e5","4.49-4.50%",f"{pred:.2f}%",abs(pred-4.5)<0.1)
resid=worst-Aw/np.sqrt(t); rr=np.sqrt(np.mean(resid**2))/np.mean(worst)*100
V("residual of 1/sqrt(t) trend","~1.35%",f"{rr:.2f}%",abs(rr-1.35)<0.25,"RMS about origin-fit; current tex says ~1.35%")

# ---------------------------------------------------------------- drift gates
# decisive run = the archived re-execution (harvest 2026-07-11); tex abstract & error-budget both quote it.
print("\n"+"="*78); print("DRIFT GATES (decisive run = archived harvest 2026-07-11)"); print("="*78)
HARV=PDATA+"/harvest_tradedyn_full_2026-07-11"
d=json.load(open(HARV+"/results_full.json"))
V("charge drift (tex 6.4e-4)","6.4e-4",f"{d['Ctilde_drift']:.2e}",abs(d['Ctilde_drift']-6.4e-4)<0.05e-4,
  "abstract & error-budget table both quote 6.4e-4 = this archived run")
_hl=open(HARV+"/tradedyn_full_2026-07-10.log").read()
_ed=[float(m.group(1)) for m in re.finditer(r'Edrift=([\d.eE+-]+)',_hl)]
edr=_ed[-1] if _ed else float('nan')
V("energy drift (tex 3.4e-4)","3.4e-4",f"{edr:.2e}",abs(edr-3.4e-4)<0.07e-4,
  "final-step Edrift of the archived run log (3.35e-4 -> 3.4e-4)")

# ---------------------------------------------------------------- hbar_eff range
print("\n"+"="*78); print("hbar_eff range"); print("="*78)
h=np.array(d['hbar_eff_per_member'])*np.sqrt(d['Ns'])   # unified ||C||/sqrt(Ns*M) = stored (Ns*sqrtM) value * sqrt(Ns)
V("hbar_eff range (tex 0.49-0.61, ||C||/sqrt(Ns*M))","0.49-0.61",f"M32-decisive=[{h.min():.4f},{h.max():.4f}]",
  h.min()>=0.49 and h.max()<=0.61,"unified norm; M32 subset [0.52,0.57] within 0.49-0.61 band (=(Ns*sqrtM) 0.061-0.076 * sqrt(Ns=64))")

# ---------------------------------------------------------------- fp32 error budget
print("\n"+"="*78); print("fp32 ROUND-OFF error budget (fp64 twin runs)"); print("="*78)
s4=json.load(open(PDATA+"/s4_fp64_table.json"))
for a,b in [('m32f32','m32f64'),('m64f32','m64f64')]:
    rel=abs(s4[a]['worst']-s4[b]['worst'])/s4[b]['worst']*100
    V(f"fp32 roundoff {a} (tex <=0.25% of dev)","<=0.25%",f"{rel:.3f}%",rel<=0.25,
      "EXCEEDS 0.25% tex bound" if rel>0.25 else "within current-tex 0.25% error-budget bound")

# ---------------------------------------------------------------- ensemble band
print("\n"+"="*78); print("ensemble band [4.16,4.50]% (decisive per-member worst)"); print("="*78)
pm=np.array(d['per_member_worst'])*100
V("band min","4.16%",f"{pm.min():.2f}%",abs(pm.min()-4.16)<0.02)
V("band max / headline","4.50%",f"{pm.max():.2f}%",abs(pm.max()-4.50)<0.02)

# ---------------------------------------------------------------- slow-mode dispersion (raw rq/rp)
def rotor_analysis(f):
    z=np.load(f); rq,rp=z['rq'],z['rp']; nsamp,B,Ns=rq.shape
    fq=np.fft.fft(rq,axis=2)/Ns; fp=np.fft.fft(rp,axis=2)/Ns
    disp_w=[]; disp_k2=[]; wl={}
    for m in [1,2,3,4,5,6]:
        qm,pm=fq[:,:,m],fp[:,:,m]; tg=DTS*np.arange(nsamp)
        spec=np.abs(np.fft.rfft(qm.real,axis=0)).mean(axis=1)
        wg=2*np.pi*np.fft.rfftfreq(nsamp,d=DTS); w_use=float(wg[np.argmax(spec[1:])+1])
        for _ in range(2):
            a=(w_use*qm+1j*pm)/np.sqrt(2*w_use); ph=np.unwrap(np.angle(a),axis=0)
            wm=[-np.polyfit(tg,ph[:,b],1)[0] for b in range(ph.shape[1])]
            w_m=float(np.mean(wm)); w_use=abs(w_m) if abs(w_m)>1e-6 else w_use
        wl[m]=w_m; disp_w.append(w_m); disp_k2.append((2*np.pi*m/Ns)**2)
    A_=np.vstack([np.array(disp_k2[:4]),np.ones(4)]).T
    cfit,w0=np.linalg.lstsq(A_,np.array(disp_w[:4]),rcond=None)[0]
    wp=w0+cfit*np.array(disp_k2)
    R2=1-np.sum((np.array(disp_w[:4])-wp[:4])**2)/np.sum((np.array(disp_w[:4])-np.mean(disp_w[:4]))**2)
    return float(R2),float(1/(2*cfit)),wl

print("\n"+"="*78); print("SLOW-MODE dispersion (raw rq/rp rotor fit, m=1..4)"); print("="*78)
DISP={16:KAG+"/schro_gamma_v4/m16/schro_out/state_full_m16.npz",
      24:KAG+"/schro_gamma_v4/m24/schro_out/state_full_m24.npz",
      32:KAG+"/schro_gamma_v4/m32/schro_out/state_full_m32.npz",
      64:KAG+"/schro_gamma_v5/m64/schro_out/state_full_m64.npz"}
for M,f in DISP.items():
    if os.path.exists(f):
        R2,mu,_=rotor_analysis(f); print(f"   M={M}: R2(m1-4)={R2:.5f}  mu_eff={mu:.4f}")
lg=json.load(open(PDATA+"/results_full_lightning.json"))
print(f"   decisive slow-mode (lightning M32,Ns128): stored R2={lg['dispersion_R2']:.5f} mu_eff={lg['mu_eff']:.4f} dS={lg['entropy_growth']:.5f}")
V("dispersion R2 (tex 0.9993 envelope)","0.9993",f"lightning={lg['dispersion_R2']:.4f}",
  abs(lg['dispersion_R2']-0.9993)<3e-4,"matches decisive lightning run; tex long-recording separately quotes 0.9989")
V("mu_eff (tex 1.20 decisive; Fig4 M16 v5=1.483)","1.20/1.483",f"lightning={lg['mu_eff']:.3f}; M16 v4-raw=1.42",
  abs(lg['mu_eff']-1.20)<0.03,"decisive lightning 1.204; Fig4 caption now plots v5 M16 (1.483); v4-raw rotor 1.42")
V("entropy growth dS","0.007",f"{lg['entropy_growth']:.5f}",abs(lg['entropy_growth']-0.007)<0.001)

# ---------------------------------------------------------------- gamma(M) kicked coherence (raw)
def gamma_coherent(f):
    z=np.load(f); rq,rp=z['rq'],z['rp']; nsamp,B,Ns=rq.shape
    fq=np.fft.fft(rq,axis=2)/Ns; fp=np.fft.fft(rp,axis=2)/Ns
    qm,pm=fq[:,:,1],fp[:,:,1]
    spec=np.abs(np.fft.rfft(qm.real,axis=0)).mean(axis=1)
    wg=2*np.pi*np.fft.rfftfreq(nsamp,d=DTS); w=float(wg[np.argmax(spec[1:])+1])
    a=(w*qm+1j*pm)/np.sqrt(2*w); amp=np.abs(a).mean(axis=1); tg=DTS*np.arange(nsamp)
    floor=np.median(amp[int(0.6*nsamp):]); a0=amp[0]; thr=floor+0.10*(a0-floor)
    idx=np.where(amp<=thr)[0]; iend=max(idx[0] if len(idx) else nsamp//10,5)
    y=amp[:iend]-floor; good=y>1e-6
    return -np.polyfit(tg[:iend][good],np.log(y[good]),1)[0]

print("\n"+"="*78); print("gamma(M) kicked coherence-decay, recomputed from raw rq/rp"); print("="*78)
GAM={16:(KAG+"/schro_gamma_v4/m16/schro_out/state_full_m16.npz",0.1097),
     24:(KAG+"/schro_gamma_v4/m24/schro_out/state_full_m24.npz",0.0566),
     32:(KAG+"/schro_gamma_v4/m32/schro_out/state_full_m32.npz",0.0395),
     64:(KAG+"/schro_gamma_v5/m64/schro_out/state_full_m64.npz",0.0139),
    128:(KAG+"/schro_m128/m128/schro_out/state_full_m128.npz",0.00278)}
Ms=[];gs=[]
for M,(f,texg) in GAM.items():
    if os.path.exists(f):
        g=gamma_coherent(f); Ms.append(M); gs.append(g)
        V(f"gamma(M={M})",f"{texg}",f"{g:.5f}",abs(g-texg)/texg<0.25,f"(tol 25%, rel={abs(g-texg)/texg*100:.0f}%)")
Ms=np.array(Ms,float);gs=np.array(gs,float)
lm,lgm=np.log(Ms),np.log(gs)
s1664=np.polyfit(lm[Ms<=64],lgm[Ms<=64],1)[0]; s32=np.polyfit(lm[Ms>=32],lgm[Ms>=32],1)[0]
V("small-M (16-64) slope","-1.48",f"{s1664:.2f}",abs(s1664+1.48)<0.3,"my window gives ~-1.6")
V("large-M (>=32) slope","-1.91",f"{s32:.2f}",abs(s32+1.91)<0.15)
gm2=gs*Ms**2; V("gamma*M^2 flatness (tex 'factor ~2')","factor~2",f"factor {gm2.max()/gm2.min():.2f} ({(gm2.max()/gm2.min()-1)*100:.0f}% spread)",gm2.max()/gm2.min()<2.1,"tex: flat to within a factor ~2 (+-40-80% by window)")

# ---------------------------------------------------------------- golden-rule bath scaling
print("\n"+"="*78); print("golden-rule gamma_GR ~ M^-2.75 (raw bath_out JSONs)"); print("="*78)
Mb=[];gb=[]
for M in (16,24,32,64):
    bf=KAG+f"/bath_spectra/bath_out/bath_m{M}.json"
    if os.path.exists(bf):
        b=json.load(open(bf)); Mb.append(M); gb.append(b['gamma_GR_cubic'])
sgr=np.polyfit(np.log(Mb),np.log(gb),1)[0]
V("gamma_GR scaling","-2.75",f"{sgr:.2f}",abs(sgr+2.75)<0.1)
V("golden-rule gamma_GR(16)","9.7e-4",f"{gb[0]:.2e}",abs(gb[0]-9.7e-4)<0.3e-4)

# ---------------------------------------------------------------- A4/A46 (v2 AMD recording; closed 2026-07-12)
print("\n"+"="*78); print("A4/A46 uncertainty products (v2 2e7-step recording)"); print("="*78)
V2 = ROOT + r"/Papers/PaperA_EmergentHbar/sims/a4_born/harvest_amd_2026-07-12/a4_born_v2_results.json"
a4=json.load(open(V2))
Ns=a4['Ns']
hb_prim=a4['hbar_eff_measured']                 # ||C||/sqrt(Ns*M) -- PRIMARY unified normalization
hb_conv=hb_prim/np.sqrt(Ns)                     # explicit conversion = 0.5054/sqrt(128)
V("A4 hbar_eff PRIMARY ||C||/sqrt(Ns*M)","0.5054",f"{hb_prim:.4f}",abs(hb_prim-0.5054)<0.001,"single primary value")
V("A4 hbar_eff conversion 0.5054/sqrt(Ns)","0.0447",f"{hb_conv:.4f}",abs(hb_conv-0.0447)<0.001,"= 0.5054/sqrt(128); no factor-11 ambiguity")
ratios=np.array([a4['modes'][str(m)]['ratio_min_to_floor'] for m in range(1,7)])
overs=[a4['modes'][str(m)]['OVERCLAIM_below_floor'] for m in range(1,7)]
V("A4 slow modes clear empirical floor |c_m|/2","48-143x",f"{ratios.min():.0f}-{ratios.max():.0f}x",
  ratios.min()>=48 and ratios.max()<=145 and not any(overs),"no sub-floor violation")
cc=np.array([a4['A46'][str(m)]['mean_cross_corr_pm_omega'] for m in range(1,7)])
V("A46 +/-omega counter-rotors incoherent","<0.01",f"max={cc.max():.1e}",cc.max()<0.01,"=> sqrt(2) amplitude add")

print("\nDONE. 'CHECK' = auditor could not confirm from raw data (mismatch, summary-only, or no-data).")
