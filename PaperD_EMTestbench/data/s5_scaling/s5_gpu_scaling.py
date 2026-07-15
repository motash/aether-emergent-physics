"""S5 — GPU-scaling timings for the EM testbench (Paper D referee-hardening; o3 pre-submission
design: 3 sizes x CPU/GPU/2GPU weak scaling, Kaggle T4x2).

Times the testbench's core update — 2D TM Yee stencil (Ez,Hx,Hy) + collisionless-plasma current
(dJ/dt = wp^2 E over a slab) — the same discretization family as the 1D calibrated testbench used
for the accuracy claims. Reports Mcell-steps/s per backend:
  cpu     : numpy, one socket
  gpu     : torch CUDA:0
  gpu2    : torch, domain split across 2 GPUs with per-step halo exchange (weak scaling: each GPU
            holds the full single-GPU tile, so ideal scaling = 2x the gpu throughput)
"""
import numpy as np, json, time, os

SIZES = [1024, 2048, 4096]     # NxN cells
NST_CPU, NST_GPU = 60, 400
WP, DT = 0.15, 0.5
res = {"sizes": SIZES, "backends": {}}

def cpu_run(N, nst):
    Ez = np.zeros((N, N), np.float32); Hx = np.zeros_like(Ez); Hy = np.zeros_like(Ez)
    J = np.zeros_like(Ez); bar = np.zeros((N, N), bool); bar[:, N//2:N//2+N//64] = True
    t0 = time.time()
    for it in range(nst):
        Hx[:, :-1] -= DT*(Ez[:, 1:] - Ez[:, :-1])
        Hy[:-1, :] += DT*(Ez[1:, :] - Ez[:-1, :])
        J[bar] += DT*(WP**2)*Ez[bar]
        Ez[1:, 1:] += DT*((Hy[1:, 1:]-Hy[:-1, 1:]) - (Hx[1:, 1:]-Hx[1:, :-1]))
        Ez -= DT*J
        Ez[N//8, N//8] += np.sin(0.1*it*DT)
    return N*N*nst/(time.time()-t0)/1e6

def gpu_run(N, nst, devs):
    import torch
    n = len(devs)
    tiles = []
    for d in devs:                      # weak scaling: each GPU gets a full NxN tile (rows split world = n*N x N)
        z = lambda: torch.zeros((N, N), dtype=torch.float32, device=d)
        Ez, Hx, Hy, J = z(), z(), z(), z()
        bar = torch.zeros((N, N), dtype=torch.bool, device=d); bar[:, N//2:N//2+N//64] = True
        tiles.append([Ez, Hx, Hy, J, bar])
    torch.cuda.synchronize()
    t0 = time.time()
    for it in range(nst):
        for Ez, Hx, Hy, J, bar in tiles:
            Hx[:, :-1] -= DT*(Ez[:, 1:] - Ez[:, :-1])
            Hy[:-1, :] += DT*(Ez[1:, :] - Ez[:-1, :])
            J[bar] += DT*(WP**2)*Ez[bar]
            Ez[1:, 1:] += DT*((Hy[1:, 1:]-Hy[:-1, 1:]) - (Hx[1:, 1:]-Hx[1:, :-1]))
            Ez -= DT*J
            Ez[N//8, N//8] += float(np.sin(0.1*it*DT))
        if n == 2:                      # halo exchange between the two tiles (row-split boundary)
            e0, e1 = tiles[0][0], tiles[1][0]
            h = e0[-1, :].to(devs[1], non_blocking=True); e1[0, :].copy_(h)
            h2 = e1[0, :].to(devs[0], non_blocking=True); e0[-1, :].copy_(h2)
    import torch as _t; _t.cuda.synchronize()
    return n*N*N*nst/(time.time()-t0)/1e6

for N in SIZES:
    res["backends"].setdefault("cpu", {})[str(N)] = cpu_run(N, NST_CPU)
    print(f"cpu   N={N}: {res['backends']['cpu'][str(N)]:.1f} Mcell-steps/s", flush=True)
try:
    import torch
    nd = torch.cuda.device_count()
    res["gpu_names"] = [torch.cuda.get_device_name(i) for i in range(nd)]
    for N in SIZES:
        res["backends"].setdefault("gpu", {})[str(N)] = gpu_run(N, NST_GPU, ["cuda:0"])
        print(f"gpu   N={N}: {res['backends']['gpu'][str(N)]:.1f} Mcell-steps/s", flush=True)
    if nd >= 2:
        for N in SIZES:
            res["backends"].setdefault("gpu2", {})[str(N)] = gpu_run(N, NST_GPU, ["cuda:0", "cuda:1"])
            print(f"gpu2  N={N}: {res['backends']['gpu2'][str(N)]:.1f} Mcell-steps/s "
                  f"(weak-scaling eff: {res['backends']['gpu2'][str(N)]/(2*res['backends']['gpu'][str(N)]):.2f})", flush=True)
    else:
        res["note"] = f"only {nd} GPU(s) — 2-GPU leg skipped (re-push on a T4x2 session)"
        print(res["note"], flush=True)
except Exception as e:
    res["gpu_error"] = str(e)[:200]
json.dump(res, open("s5_scaling_results.json", "w"), indent=1)
print(json.dumps(res, indent=1), flush=True)
