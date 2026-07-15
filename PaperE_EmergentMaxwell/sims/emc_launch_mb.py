#!/usr/bin/env python3
"""Machine-B launcher: spawn N fully-DETACHED dimer-worm workers (one per seed / per core) that
SURVIVE ssh disconnect (Windows DETACHED_PROCESS + CREATE_NEW_PROCESS_GROUP), then exit immediately.
Usage:  python emc_launch_mb.py <seeds_csv> <L> <meas> <equil> <outdir>
  e.g.  python emc_launch_mb.py 1,2,3,4 48 20000000 500000 out_mb_L48
"""
import subprocess, sys, os
DETACHED_PROCESS = 0x00000008
CREATE_NEW_PROCESS_GROUP = 0x00000200
here = os.path.dirname(os.path.abspath(__file__))
py = sys.executable
seeds = [s for s in sys.argv[1].split(",") if s]
L, meas, equil, outdir = sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
os.makedirs(os.path.join(here, outdir), exist_ok=True)
for s in seeds:
    logf = open(os.path.join(here, outdir, "worker_seed%s.log" % s), "w")
    subprocess.Popen([py, os.path.join(here, "emc_worm_mb.py"),
                      "--L", L, "--meas", meas, "--equil", equil, "--seed", s, "--outdir", outdir],
                     cwd=here, stdout=logf, stderr=subprocess.STDOUT,
                     creationflags=DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP, close_fds=True)
    print("spawned seed", s, "-> ", os.path.join(outdir, "worker_seed%s.log" % s))
print("LAUNCHED", len(seeds), "detached workers into", outdir)
