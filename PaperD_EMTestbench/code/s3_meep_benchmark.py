"""S3 (Paper D pre-submission, o3-approved + amended): Meep head-to-head on the evanescent-barrier
transmission problem, vs the exact transfer-matrix result. Reports accuracy, wall-clock, peak RSS.
Our suite's own numbers on this problem (0.2-0.6% over 4 decades of T; ledger L175) provide the
comparison row; identical physics: plasma (Drude) slab of width d, source frequency below wp.
Run inside the meepenv on the Lightning studio: ./meepenv/bin/python s3_meep_benchmark.py
"""
import time, json, resource
import numpy as np
import meep as mp

W = 0.15          # source frequency (meep units, c=1)
WP = 0.30         # plasma frequency of the barrier (evanescent: WP > W)
WIDTHS = [2.0, 4.0, 6.0, 8.0, 10.0]
RESOL = 32        # pixels per unit length
PAD, DPML = 8.0, 4.0

def exact_T(w, wp, d):
    k = 2*np.pi*w
    kappa = 2*np.pi*np.sqrt(wp**2 - w**2)
    num = (k**2 + kappa**2) / (2*k*kappa)
    return 1.0 / (1.0 + (num*np.sinh(kappa*d))**2)

def run_meep(d):
    sx = 2*(PAD + DPML) + d
    cell = mp.Vector3(0, 0, sx)
    barrier = [mp.Block(mp.Vector3(mp.inf, mp.inf, d),
                        center=mp.Vector3(0),
                        material=mp.Medium(epsilon=1.0,
                                           E_susceptibilities=[mp.DrudeSusceptibility(
                                               frequency=1.0, gamma=0.0, sigma=WP**2)]))]
    src = [mp.Source(mp.GaussianSource(W, fwidth=0.3*W), component=mp.Ex,
                     center=mp.Vector3(0, 0, -0.5*sx + DPML + 1.0))]
    mon_pt = mp.Vector3(0, 0, 0.5*sx - DPML - 1.0)

    def transmitted(geom):
        sim = mp.Simulation(cell_size=cell, boundary_layers=[mp.PML(DPML)],
                            geometry=geom, sources=src, resolution=RESOL, dimensions=1)
        fl = sim.add_flux(W, 0, 1, mp.FluxRegion(center=mon_pt))
        sim.run(until_after_sources=400)
        return mp.get_fluxes(fl)[0]

    t_ref = transmitted([])
    t_bar = transmitted(barrier)
    return t_bar / t_ref

t0 = time.time()
rows = []
for d in WIDTHS:
    Tm = run_meep(d)
    Te = exact_T(W, WP, d)
    rows.append({"d": d, "T_meep": Tm, "T_exact": Te,
                 "rel_dev_pct": 100*abs(Tm-Te)/Te})
    print("d=%5.1f  T_meep=%.4e  T_exact=%.4e  dev=%.2f%%" %
          (d, Tm, Te, rows[-1]["rel_dev_pct"]), flush=True)

wall = time.time() - t0
peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
out = {"rows": rows, "wall_s": wall, "peak_rss_mb": peak_mb,
       "resolution": RESOL, "meep_version": mp.__version__,
       "suite_reference": "ours: 0.2-0.6% over 4 decades (ledger L175), single-file numpy"}
json.dump(out, open("s3_meep_results.json", "w"), indent=1)
print("WALL %.1fs  PEAK %.0f MB  (meep %s)" % (wall, peak_mb, mp.__version__), flush=True)
