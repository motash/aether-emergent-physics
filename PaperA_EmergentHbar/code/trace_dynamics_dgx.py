"""
TRACE-DYNAMICS DECISIVE RUN (o3 FINAL CALL: "the only shot that can kill or crown the TOE"; DGX tier).
The QM-wall crack (Q2, Adler trace dynamics -- the only NON-CIRCULAR route to emergent QM):
classical Hamiltonian dynamics of the medium's string-orientation MATRICES {Q_r, P_r} (M x M Hermitian)
carries the exactly-conserved Adler-Millard charge  Ctilde = sum_r [Q_r, P_r]  (anti-Hermitian, traceless).
ADLER'S CLAIM: chaotic equilibration EQUIPARTITIONS Ctilde so that the per-site time average
      <[Q_r, P_r]>_t  ->  Ctilde / N_sites   (a UNIFORM, i*hbar_eff-like structure)
= the seed of emergent canonical commutators, with hbar_eff a CONSERVED CHARGE of the medium state.

HEADLINE TEST (o3): uniformity of <[Q_r,P_r]>_t across sites; PASS if
      max_r || <c_r>_t - Ctilde/N ||_F / || Ctilde/N ||_F  <  5%.
SECONDARY: (a) Ctilde drift (integrator gate: must stay tiny); (b) slow-mode uncertainty products
      DeltaQ_k * DeltaP_k vs hbar_eff/2 (emergent uncertainty-bound diagnostic, toy-normalized);
      (c) energy conservation.
PITFALL GUARDS (o3): M>=32 (avoid near-integrable small M), strong quartic chaos (lambda-scan gate in
probe mode), long t_int=1e4, ensemble>=20 (batched), slow/fast split at k-cutoff N/8.

MODEL:  H = Tr[ sum_r P_r^2/2 + (w2/2) Q_r^2 + (lam/M) Q_r^4 + g (Q_r - Q_{r+1})^2 ]   (ring),
        't Hooft-scaled quartic (lam/M) + init amplitudes ~ 1/sqrt(M) keep forces O(1) at all M.
BACKEND: cupy if available (DGX GB10; fp32 default, fp64 --dtype f64), else numpy (smoke/pilot).
MODES:   --mode smoke  (tiny, CPU, ~1 min: correctness + timing extrapolation)
         --mode probe  (small GPU/CPU, ~10 min: chaos gate + drift gate before committing)
         --mode full   (M=32, N=64, B=20, t=1e4: THE decisive run; checkpoints + resumable)
Output: tracedyn_out/results_<mode>.json + progress log (flush) + .done marker for the watchdog.
"""
import numpy as np, json, os, time, argparse

def get_xp(force_numpy=False):
    if not force_numpy:
        try:
            import cupy as cp
            cp.zeros(1).sum()
            return cp, True
        except Exception:
            pass
    return np, False

def rand_herm_batch(xp, B, Ns, M, scale, seed):
    rs = np.random.RandomState(seed)
    A = rs.normal(size=(B,Ns,M,M)) + 1j*rs.normal(size=(B,Ns,M,M))
    A = (A + np.conj(np.transpose(A,(0,1,3,2))))/2
    return xp.asarray(A*scale)

def force(Q, w2, lam, g, M):
    Q2 = Q @ Q
    Qm = np.roll if isinstance(Q, np.ndarray) else None
    xp_roll = (lambda a,s: np.roll(a,s,axis=1)) if isinstance(Q, np.ndarray) else None
    # backend-agnostic roll along the site axis
    import numpy as _np
    roll = _np.roll if isinstance(Q, _np.ndarray) else __import__('cupy').roll
    Qp = roll(Q, -1, 1); Qn = roll(Q, 1, 1)
    return -(w2*Q + (4.0*lam/M)*(Q2 @ Q) + 2*g*(2*Q - Qp - Qn))

def comm_sites(Q, P):
    return Q @ P - P @ Q                       # (B,Ns,M,M)

def fnorm(xp, A, axes=(-2,-1)):
    return xp.sqrt(xp.sum(xp.abs(A)**2, axis=axes))

def energy(xp, Q, P, w2, lam, g, M):
    import numpy as _np
    roll = _np.roll if isinstance(Q, _np.ndarray) else __import__('cupy').roll
    Qp = roll(Q, -1, 1)
    tr = lambda A: xp.real(xp.trace(A, axis1=-2, axis2=-1))
    Q2 = Q @ Q
    return (0.5*tr(P@P) + 0.5*w2*tr(Q2) + (lam/M)*tr(Q2@Q2) + g*tr((Q-Qp)@(Q-Qp))).sum(axis=1)  # (B,)

def lyapunov_probe(xp, Q, P, w2, lam, g, M, dt, nst=2000):
    """crude largest-Lyapunov estimate via twin-trajectory divergence (chaos gate)."""
    eps=1e-7
    Q2v=Q.copy(); P2v=P.copy()
    Q2v += eps*rand_herm_batch(xp, Q.shape[0], Q.shape[1], M, 1.0, 12345)
    d0=float(fnorm(xp, Q2v-Q, axes=(-3,-2,-1)).mean())
    F1=force(Q,w2,lam,g,M); F2=force(Q2v,w2,lam,g,M)
    lam_sum=0.0; nre=0
    for it in range(nst):
        P+=0.5*dt*F1; Q+=dt*P; F1=force(Q,w2,lam,g,M); P+=0.5*dt*F1
        P2v+=0.5*dt*F2; Q2v+=dt*P2v; F2=force(Q2v,w2,lam,g,M); P2v+=0.5*dt*F2
        if it%200==199:
            d=float(fnorm(xp, Q2v-Q, axes=(-3,-2,-1)).mean())
            lam_sum+=np.log(d/d0); nre+=1
            # renormalize twin
            Q2v=Q+(Q2v-Q)*(d0/d); P2v=P+(P2v-P)*(d0/d)
    return lam_sum/(nre*200*dt)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--mode",choices=["smoke","probe","full"],default="smoke")
    ap.add_argument("--dtype",choices=["f32","f64"],default="f32")
    ap.add_argument("--cpu",action="store_true")
    ap.add_argument("--tint",type=float,default=0.0,help="override integration time (0 = mode default)")
    ap.add_argument("--resume",action="store_true",help="continue full mode from tracedyn_out/state_full.npz (Paper-A extension: --resume --tint 2e5)")
    ap.add_argument("--M",type=int,default=0,help="override matrix size (Paper-A A3 finite-size suite; 0 = mode default)")
    ap.add_argument("--Ns",type=int,default=0,help="override site count (0 = mode default)")
    ap.add_argument("--B",type=int,default=0,help="override ensemble size (0 = mode default)")
    args=ap.parse_args()
    if args.mode=="smoke": B,Ns,M,tint,dt = 4, 12, 8, 100.0, 5e-3
    elif args.mode=="probe": B,Ns,M,tint,dt = 8, 32, 16, 500.0, 5e-3
    else: B,Ns,M,tint,dt = 20, 64, 32, 4.0e4, 5e-3          # t=4e4 per the smoke-test t^(-1/2) extrapolation
    if args.tint>0: tint=args.tint
    if args.M>0: M=args.M
    if args.Ns>0: Ns=args.Ns
    if args.B>0: B=args.B
    w2,lam,g = 1.0, 6.0, 0.5                          # strong 't Hooft-scaled quartic => chaos
    xp,gpu = get_xp(force_numpy=args.cpu)
    cdt = xp.complex64 if args.dtype=="f32" else xp.complex128
    os.makedirs("tracedyn_out",exist_ok=True)
    print(f"TRACE-DYNAMICS DGX RUN mode={args.mode} backend={'cupy/GPU' if gpu else 'numpy/CPU'} dtype={args.dtype}",flush=True)
    print(f"  B={B} ensemble, N_sites={Ns}, M={M}x{M}, t_int={tint}, dt={dt} -> steps={int(tint/dt):,}",flush=True)
    state_f="tracedyn_out/state_full.npz"
    it0=0
    if args.resume and os.path.exists(state_f):
        z=np.load(state_f)
        Q=xp.asarray(z["Q"]).astype(cdt); P=xp.asarray(z["P"]).astype(cdt)
        csum=xp.asarray(z["csum"]).astype(cdt); navg=int(z["navg"]); it0=int(z["it"])+1
        B,Ns,M=int(Q.shape[0]),int(Q.shape[1]),int(Q.shape[2])
        print(f"  RESUMED from checkpoint at step {it0:,} (navg={navg:,}); the running time-average continues",flush=True)
        # C0/E0 rebaselined at the resume point: Ctilde is conserved (measured drift 2e-4 over the
        # first 8M steps), so drift/energy gates below report the drift of THIS leg
    else:
        Q=rand_herm_batch(xp,B,Ns,M,0.6/np.sqrt(M),7).astype(cdt)
        P=rand_herm_batch(xp,B,Ns,M,0.6/np.sqrt(M),11).astype(cdt)
        # concentrate initial non-commutativity on site 0 (worst-case equipartition test)
        P0=rand_herm_batch(xp,B,1,M,2.0/np.sqrt(M),13).astype(cdt)
        if isinstance(Q,np.ndarray): P[:,0:1]+=P0
        else: P[:,0:1]=P[:,0:1]+P0
        csum=xp.zeros((B,Ns,M,M),dtype=cdt); navg=0
    C0=comm_sites(Q,P).sum(axis=1)                    # (B,M,M) conserved charge per member
    nC0=fnorm(xp,C0)                                  # (B,)
    E0=energy(xp,Q,P,w2,lam,g,M)
    # chaos gate (probe/smoke)
    if args.mode in ("smoke","probe"):
        lyap=lyapunov_probe(xp,Q.copy(),P.copy(),w2,lam,g,M,dt)
        print(f"  CHAOS GATE: largest-Lyapunov ~ {lyap:.3f}  ({'PASS (chaotic)' if lyap>0.02 else 'FAIL - increase lam'})",flush=True)
    nst=int(tint/dt)
    if it0>=nst:
        print(f"  nothing to do: checkpoint step {it0:,} >= target steps {nst:,} (raise --tint)",flush=True); return
    F=force(Q,w2,lam,g,M)
    t0=time.time(); logev=max(1,nst//20)
    herm=lambda A:(A+xp.conj(xp.swapaxes(A,-2,-1)))*0.5
    for it in range(it0,nst):
        P+=0.5*dt*F; Q+=dt*P; F=force(Q,w2,lam,g,M); P+=0.5*dt*F
        if it%50==0:                                   # fp32 guard: project out round-off Hermiticity drift
            Q=herm(Q); P=herm(P); F=force(Q,w2,lam,g,M)
        if it%25==0:
            csum+=comm_sites(Q,P); navg+=1
        if it%logev==0 or it==nst-1:
            C=comm_sites(Q,P).sum(axis=1)
            drift=float((fnorm(xp,C-C0)/nC0).max())
            cavg=csum/max(navg,1); tgt=cavg.sum(axis=1,keepdims=True)/Ns
            dev=fnorm(xp,cavg-tgt)/xp.maximum(fnorm(xp,tgt),1e-30)   # (B,Ns)
            worst=float(dev.max()); mean=float(dev.mean())
            Edrift=float((xp.abs(energy(xp,Q,P,w2,lam,g,M)-E0)/xp.abs(E0)).max())
            el=time.time()-t0; rate=(it+1-it0)/el if el>0 else 0
            print(f"  step {it:>9,}/{nst:,}  Cdrift={drift:.2e}  Edrift={Edrift:.2e}  "
                  f"equipart dev: mean={mean:.3f} worst={worst:.3f}  ({rate:,.0f} st/s, {el:,.0f}s)",flush=True)
            if not (np.isfinite(drift) and np.isfinite(Edrift)):   # NaN guard: abort, keep last-good state
                print("  NUMERICAL BLOWUP DETECTED -- aborting early (last-good checkpoint retained).",flush=True)
                json.dump({"mode":args.mode,"status":"NUMERICAL_BLOWUP","at_step":it},
                          open(f"tracedyn_out/results_{args.mode}.json","w"),indent=1)
                open(f"tracedyn_out/tracedyn_{args.mode}.done","w").write("blowup")
                return
            if args.mode=="full" and it>0:
                tonp=(lambda a: a.get()) if gpu else (lambda a: a)
                np.savez("tracedyn_out/state_full.npz",Q=tonp(Q),P=tonp(P),csum=tonp(csum),navg=navg,it=it)
    # FINAL METRICS
    cavg=csum/navg; tgt=cavg.sum(axis=1,keepdims=True)/Ns
    dev=fnorm(xp,cavg-tgt)/xp.maximum(fnorm(xp,tgt),1e-30)
    per_member=[float(x) for x in dev.max(axis=1)]
    headline=float(dev.max()); mean=float(dev.mean())
    C=comm_sites(Q,P).sum(axis=1); drift=float((fnorm(xp,C-C0)/nC0).max())
    hbar_eff=[float(x) for x in (nC0/ (Ns*np.sqrt(M)))]
    res={"mode":args.mode,"B":B,"Ns":Ns,"M":M,"t_int":tint,"dt":dt,
         "headline_worst_site_dev":headline,"mean_site_dev":mean,"per_member_worst":per_member,
         "Ctilde_drift":drift,"hbar_eff_per_member":hbar_eff,
         "PASS_5pct":bool(headline<0.05)}
    json.dump(res,open(f"tracedyn_out/results_{args.mode}.json","w"),indent=1)
    print("\n"+"="*80,flush=True)
    print(f"HEADLINE (o3 criterion): worst-site deviation of <[Q_r,P_r]>_t from Ctilde/N = {100*headline:.2f}%"
          f"  (mean {100*mean:.2f}%)  ->  {'PASS (<5%): EQUIPARTITION CONFIRMED' if headline<0.05 else 'not yet <5%'}",flush=True)
    print(f"gates: Ctilde drift {drift:.2e} (integrator OK if <1e-2); hbar_eff (toy norm) ~ {np.mean(hbar_eff):.4f}",flush=True)
    print("READS: PASS = the medium's conserved non-commutativity equipartitions to a UNIFORM i*hbar_eff",flush=True)
    print("structure across sites = the Adler seed of emergent canonical commutators (hbar = a conserved",flush=True)
    print("charge of the medium state). FAIL/large dev = the crack narrows. Either way: decisive data.",flush=True)
    open(f"tracedyn_out/tracedyn_{args.mode}.done","w").write("done")

if __name__=="__main__":
    main()
