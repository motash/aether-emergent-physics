"""Paper C C15 (desk recompute, 2026-07-12): freeze the post-bounce velocity-scramble number.
The manuscript states that shortly after a bounce the flow is NOT homologous (v != H r) --
a linear Hubble fit gives R^2 ~ -0.40 (mixed infall/outflow). This recomputes that R^2 from the
archived checkpoint into a hashed JSON so the SUMMARY-ONLY row (C15) is data-backed.
Reads pilot_quant2_ckpt.pt (keys: r,v,alive,...). numpy/torch-cpu, zero GPU.
"""
import torch, numpy as np, json, os

CK = r"F:/AetherResearch/Papers/PaperC_CyclicCosmology/sims/bounce_3d/out_2026-07-08/pilot_quant2_ckpt.pt"
z = torch.load(CK, map_location="cpu", weights_only=False)
r = np.asarray(z["r"], float); v = np.asarray(z["v"], float)
alive = np.asarray(z["alive"]).astype(bool) if "alive" in z else None
if alive is not None and len(alive) == len(r):   # 'alive' is the BOND mask here, not per-ball; skip if mismatched
    r, v = r[alive], v[alive]
com = r.mean(0); r = r - com                       # recentre on centre of mass
rad = np.linalg.norm(r, axis=1)
m = rad > 1e-9
rhat = r[m] / rad[m, None]
vr = np.sum(v[m] * rhat, axis=1)                    # radial velocity component
R = rad[m]
# Hubble homology fit v_r = H * R (through origin) + R^2 of the fit
H = float(np.sum(vr * R) / np.sum(R * R))
ss_res = float(np.sum((vr - H * R) ** 2))
ss_tot = float(np.sum((vr - vr.mean()) ** 2))
R2 = 1.0 - ss_res / max(ss_tot, 1e-30)
# fraction outflow vs infall (scramble diagnostic)
frac_out = float(np.mean(vr > 0))
res = {"claim": "C15 post-bounce velocity scramble (homology broken)",
       "source_ckpt": os.path.basename(CK), "it": int(z.get("it", -1)), "tsim": float(z.get("tsim", -1)),
       "n_alive": int(m.sum()), "H_fit": H, "hubble_fit_R2": R2,
       "frac_outflow": frac_out, "frac_infall": 1.0 - frac_out,
       "reading": "R2<0 (or near 0) => flow is NOT homologous v=H r; mixed infall/outflow = elastic ringdown scramble"}
out = r"F:/AetherResearch/Papers/PaperC_CyclicCosmology/sims/bounce_3d/C15_postbounce_R2_2026-07-12.json"
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res, indent=1))
