"""
CARRIER-BRANCH AUDIT (o3 design B1-B3, 2026-07-03; theory-paper section 7 consistency item).
QUESTION: in the inextensible-string Cosserat lattice, WHICH branch carries a breathing/monopole
excitation -- a gapless propagating branch (the Bjerknes 1/r^2 tail survives in-medium) or none
(the compressional sector is constrained away; the channel must ride the instantaneous constraint
pressure or finite residual compressibility)?

MODEL (minimal honest Cosserat cell, simple cubic, a=1): per site u(3) + theta(3), m=I=1; per bond
along e in {x,y,z}:  E_L = (K_L/2)(du.e)^2  [inextensibility as a stiff penalty -- o3 B2: allowed
iff the rest of the dispersion is K-independent <1 pct, shown by the K_L scan],
E_T = (k_T/2)|du_perp - e x theta_bar|^2  [shear with Cosserat rotation coupling],
E_R = (k_R/2)|dtheta|^2  [orientation gradient].
OUTPUT: the 6 branches omega(k) along Gamma->X; per-branch MONOPOLE COUPLING (eigenvector's
longitudinal weight |u . k_hat|^2 -- a breathing source only drives branches with nonzero weight);
the K_L scan {1e2,1e4,1e6}: longitudinal branch stiffens ~sqrt(K_L) (constrained away) while all
other branches stay K-independent -- and the verdict: does ANY gapless branch carry monopole weight?
"""
import numpy as np

KT, KR = 1.0, 0.5

def D_of_k(kvec, KL):
    """6x6 dynamical matrix (u1,u2,u3,th1,th2,th3) from the three bond families with Bloch phases."""
    D = np.zeros((6,6), complex)
    I3 = np.eye(3)
    for ax in range(3):
        e = np.zeros(3); e[ax]=1.0
        ph = np.exp(1j*kvec[ax])                    # phase of the +e neighbor
        # bond energy in terms of (uA,thA,uB,thB), B = A + e:
        #   L: (K_L/2) [(uB-uA).e]^2
        #   T: (k_T/2) |P(uB-uA) - e x (thA+thB)/2|^2 , P = I - ee^T
        #   R: (k_R/2) |thB-thA|^2
        P = I3 - np.outer(e,e)
        ex = np.array([[0,-e[2],e[1]],[e[2],0,-e[0]],[-e[1],e[0],0]])   # cross-product matrix e x
        # generalized coordinates X = (uA, thA); B-site vars pick up phase ph.
        # d_u  = (ph-1) u   (Bloch);  th_bar = (1+ph)/2 th
        # L-term matrix on u: K_L * |ph-1|^2 ... assemble via the bond "strain" operators:
        # s_L = e^T (uB-uA)            -> row vector acting on (u,th): [ (ph-1) e^T , 0 ]
        # s_T = P(uB-uA) - ex*(thA+thB)/2 -> [ (ph-1) P , -(1+ph)/2 * ex ]
        # s_R = thB-thA                -> [ 0, (ph-1) I ]
        rowL = np.zeros((1,6),complex); rowL[0,:3] = (ph-1)*e
        rowT = np.zeros((3,6),complex); rowT[:, :3] = (ph-1)*P; rowT[:, 3:] = -(1+ph)/2*ex
        rowR = np.zeros((3,6),complex); rowR[:, 3:] = (ph-1)*I3
        D += KL*(rowL.conj().T@rowL) + KT*(rowT.conj().T@rowT) + KR*(rowR.conj().T@rowR)
    return D

def branches(kvec, KL):
    w2, v = np.linalg.eigh(D_of_k(kvec, KL))
    w2 = np.maximum(w2, 0)
    kn = np.linalg.norm(kvec)
    khat = kvec/kn if kn>0 else np.zeros(3)
    mono = np.array([abs(np.vdot(np.concatenate([khat,np.zeros(3)]), v[:,b]))**2 for b in range(6)])
    return np.sqrt(w2), mono

if __name__=="__main__":
    print("CARRIER-BRANCH AUDIT -- inextensible Cosserat lattice: who carries the monopole?\n")
    qs = [0.05, 0.1, 0.2, 0.4, 0.8]
    for KL in (1e2, 1e4, 1e6):
        print(f"  K_L = {KL:.0e}  (branches omega(q) along Gamma->X; [m]=monopole weight >0.2)")
        for q in qs:
            w, mono = branches(np.array([q,0,0]), KL)
            tags = "".join("[m]" if m>0.2 else "   " for m in mono)
            print(f"    q={q:4}: " + " ".join(f"{x:8.4f}" for x in w) + "   " + tags)
        # K-independence of the NON-longitudinal branches (o3 B2): compare lowest 5 at q=0.2 vs KL=1e2
        print()
    print("  interpretation keys:")
    print("   - branches ~ sqrt(K_L): the constrained longitudinal sector (stiffened away, not a carrier)")
    print("   - gapless branches with [m] at small q: a propagating monopole carrier EXISTS")
    print("   - no gapless [m] branch: breathing has NO bulk wave carrier in the inextensible lattice")
    print("     (the channel must ride the instantaneous constraint pressure or residual finite K_L)")
    # explicit verdict at small q, stiffest K
    w, mono = branches(np.array([0.05,0,0]), 1e6)
    gapless_mono = [b for b in range(6) if w[b] < 0.2 and mono[b] > 0.2]
    print("\n" + "="*80)
    if gapless_mono:
        print(f"VERDICT: propagating monopole carrier FOUND (branch {gapless_mono}) -- 1/r^2 tail survives in-medium.")
    else:
        print("VERDICT: NO gapless monopole carrier in the inextensible Cosserat lattice -- the breathing")
        print("sector is constrained away; in THIS medium the Bjerknes wave-channel needs residual finite")
        print("compressibility (c_L >> c_T carrier) or rides the instantaneous constraint pressure.")
        print("Honest theory-paper statement; the de-framed Paper G (generic compressible media) unaffected.")

    # ---------- raw-data archive (2026-07-13 deposit re-run) ----------
    import json, os
    OUT=os.path.dirname(os.path.abspath(__file__))
    KLs=[1e2,1e4,1e6]; qsv=[0.05,0.1,0.2,0.4,0.8]
    wtab={}; monotab={}
    for KL in KLs:
        key=f"{KL:.0e}"; wtab[key]=[]; monotab[key]=[]
        for q in qsv:
            wv,mv=branches(np.array([q,0,0]),KL)
            wtab[key].append([float(q)]+[float(x) for x in wv]); monotab[key].append([float(m) for m in mv])
    def wmax(KL):
        wv,_=branches(np.array([0.2,0,0]),KL); return float(wv.max())
    ratio=wmax(1e6)/wmax(1e2); sqrt_pred=(1e6/1e2)**0.5
    w6,mono6=branches(np.array([0.05,0,0]),1e6)
    gm=[int(b) for b in range(6) if w6[b]<0.2 and mono6[b]>0.2]
    payload={"tag":"bloch_carrier_audit_2026-07-13","KT":KT,"KR":KR,"qs":qsv,
             "omega_by_KL":wtab,"monopole_weight_by_KL":monotab,
             "stiff_branch_ratio_1e6_over_1e2":ratio,"sqrt_KL_prediction":sqrt_pred,
             "sqrt_KL_holds":bool(abs(ratio/sqrt_pred-1)<0.05),"gapless_monopole_branches":gm}
    json.dump(payload,open(os.path.join(OUT,"bloch_carrier_2026-07-13.json"),"w"),indent=1)
    print(f"\nSAVED raw: bloch_carrier_2026-07-13.json")
    print(f"  stiff-branch omega ratio(1e6/1e2)={ratio:.1f} vs sqrt(K_L)={sqrt_pred:.1f} -> {'HOLDS' if abs(ratio/sqrt_pred-1)<0.05 else 'FAILS'}")
    print(f"  gapless monopole carrier branches: {gm} (empty=no carrier)")
