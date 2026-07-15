#!/usr/bin/env python
"""run_all_benchmarks.py -- one-command reproducibility driver for Paper D.

Regenerates every number and figure reported in the manuscript, printing a
PASS/FAIL line per benchmark. This is the CPC Program-Library entry point.

WHAT IT RUNS DIRECTLY (single-file Python/NumPy; laptop CPU, minutes total):
  * wave_tunneling.py        -> evanescent transmission vs exact transfer matrix
                                (0.2-0.6% over 4 decades; ln T slope = -2 kappa)
  * fizeau_drag.py           -> Fresnel-Lorentz drag slope (0.5786 vs 0.5787)
  * cherenkov.py             -> Mach cone angle (2-7%); no cone below threshold
  * antenna_dipole_queued.py -> half-wave dipole R_rad/Z0; resonance shortening 0.88
                                (default 'smoke' mode; --full for the resonance sweep)
  * kroner_disclination_pilot.py -> quantized Frank angle 60.02 deg +- 0.11
  * kroner_torsion_3d.py     -> machine-exact Burgers vector

Each of these prints its own "VERDICT: PASS/..." line and is the byte-identical
copy of the master source in Claude/Phase6_Derivations/sim/.

WHAT IT DOES NOT RE-RUN HERE (documented, not stubbed -- these need non-laptop
environments; their measured outputs ship as JSON in this deposit):

  * code/s3_meep_benchmark.py  -- the MIT Meep head-to-head. Requires a Meep
        install (conda: `conda create -n mp -c conda-forge pymeep`; tested with
        Meep 1.33.0). Produces s3_meep_results.json. The shipped results are
        s3_meep_results_r32.json / _r64.json (resolution 32 and 64).
        Reproduce with:
            conda activate mp
            python code/s3_meep_benchmark.py           # edit RESOL=32 then 64

  * data/s5_scaling/s5_gpu_scaling.py -- the GPU/CPU throughput scaling.
        Requires a CUDA GPU + PyTorch (measured on a Kaggle Tesla P100).
        Produces s5_scaling_results.json. Reproduce with:
            python data/s5_scaling/s5_gpu_scaling.py

FIGURES: after the Meep/scaling JSONs are present, render the manuscript
figures with:  python make_figs_D.py
(-> figD_scaling.pdf, figD_meep_convergence.pdf)

Usage:
    python run_all_benchmarks.py            # run the laptop-CPU battery
    python run_all_benchmarks.py --full     # include the dipole resonance sweep
    python run_all_benchmarks.py --list     # list benchmarks and exit
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, "code")

# (label, script, extra args, expected headline result)
CPU_BATTERY = [
    ("wave_tunneling", "wave_tunneling.py", [],
     "T matches exact transfer matrix to 0.2-0.6% over 4 decades; ln T slope = -2 kappa"),
    ("fizeau_drag", "fizeau_drag.py", [],
     "drag slope 0.5786 vs Fresnel-Lorentz 0.5787 (4 sig figs)"),
    ("cherenkov", "cherenkov.py", [],
     "Mach cone angle to 2-7%; no cone below threshold"),
    ("antenna_dipole", "antenna_dipole_queued.py", [],
     "half-wave dipole R_rad/Z0 = 0.184 vs 0.194; resonance shortening 0.88 (--full for sweep)"),
    ("kroner_disclination", "kroner_disclination_pilot.py", [],
     "quantized Frank angle 60.02 deg +- 0.11"),
    ("kroner_torsion", "kroner_torsion_3d.py", [],
     "machine-exact Burgers vector |b_z| = 1.000 +- 0.01"),
]

# Benchmarks that require a special environment; documented, not run here.
EXTERNAL = [
    ("meep_headtohead", "code/s3_meep_benchmark.py",
     "MIT Meep vs exact T. Needs Meep (conda-forge pymeep, tested 1.33.0). "
     "Ships as s3_meep_results_r32.json / _r64.json."),
    ("gpu_scaling", "data/s5_scaling/s5_gpu_scaling.py",
     "GPU/CPU throughput (Mcell-steps/s). Needs CUDA GPU + PyTorch (measured on "
     "Tesla P100). Ships as data/s5_scaling/s5_scaling_results.json."),
]


def list_all():
    print("== laptop-CPU battery (run directly) ==")
    for label, script, _args, expect in CPU_BATTERY:
        print("  %-20s %-28s -> %s" % (label, script, expect))
    print("\n== external-environment benchmarks (documented; JSON shipped) ==")
    for label, script, expect in EXTERNAL:
        print("  %-20s %-32s %s" % (label, script, expect))
    print("\n== figures ==")
    print("  make_figs_D.py -> figD_scaling.pdf, figD_meep_convergence.pdf")


def run_battery(full):
    results = []
    for label, script, extra, expect in CPU_BATTERY:
        args = list(extra)
        if label == "antenna_dipole":
            args += (["--mode", "full"] if full else ["--mode", "smoke"])
        path = os.path.join(CODE, script)
        print("\n" + "=" * 78)
        print("[RUN] %s  (%s %s)" % (label, script, " ".join(args)))
        print("      expect: %s" % expect)
        print("-" * 78, flush=True)
        if not os.path.isfile(path):
            print("  [MISSING] %s -- cannot run" % path)
            results.append((label, "MISSING"))
            continue
        try:
            proc = subprocess.run([sys.executable, path] + args, cwd=CODE,
                                  capture_output=True, text=True, timeout=3600)
            out = proc.stdout + proc.stderr
            print(out.rstrip())
            verdict = "PASS" if ("VERDICT: PASS" in out or "PASSES" in out
                                 or "REPRODUCED" in out) else (
                "OK" if proc.returncode == 0 else "FAIL(rc=%d)" % proc.returncode)
            results.append((label, verdict))
        except subprocess.TimeoutExpired:
            results.append((label, "TIMEOUT"))
        except Exception as e:  # pragma: no cover
            print("  [ERROR]", e)
            results.append((label, "ERROR"))

    print("\n" + "=" * 78)
    print("SUMMARY (laptop-CPU battery)")
    for label, v in results:
        print("  %-22s %s" % (label, v))
    print("\nExternal benchmarks (see --list): Meep head-to-head and GPU scaling "
          "ship as JSON; regenerate with the commands in EXTERNAL above, then "
          "`python make_figs_D.py` for the figures.")
    ok = all(v in ("PASS", "OK") for _, v in results)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true",
                    help="include the dipole resonance sweep (slower)")
    ap.add_argument("--list", action="store_true",
                    help="list benchmarks and exit")
    a = ap.parse_args()
    if a.list:
        list_all()
        return 0
    return run_battery(a.full)


if __name__ == "__main__":
    sys.exit(main())
