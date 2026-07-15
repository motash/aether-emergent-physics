#!/usr/bin/env python3
"""Watch the Machine-B E-worm production (4 seeds) until all 4 res files exist, then AUTO-HARVEST:
scp the 4 hist_*.npy + 4 res_*.json back into PaperE/data, run emc_aggregate.py (combined shell fit
= the emergent-Coulomb make-or-break verdict), write sha256, and exit (re-invoking the agent).
Closes the harvest gap for the WMI-detached Machine-B worm (which never notifies us)."""
import subprocess, os, time, glob, hashlib, sys
DEST = r'F:\AetherResearch\Papers\PaperE_EmergentMaxwell\data\worm_prod_L48_2026-07-15'
AGG  = r'F:\AetherResearch\Papers\PaperE_EmergentMaxwell\sims\emc_aggregate.py'
SEEDS = [1, 2, 3, 4]
eta_h = float(sys.argv[1]) if len(sys.argv) > 1 else 5.5
MAX_H = 12.0
MIN_I, MAX_I = 300.0, 1800.0  # ETA-aware: 30 min cap far out, 5 min floor near/after ETA

def interval(elapsed):
    rem = eta_h * 3600 - elapsed
    return MIN_I if rem <= 0 else max(MIN_I, min(MAX_I, rem / 4.0))

def n_done():
    r = subprocess.run(['ssh', '-o', 'ConnectTimeout=12', 'mb-bridge',
        'powershell -NoProfile -Command "(Get-ChildItem aether_E\\out_mb_L48hi\\res_L48_seed*.json -ErrorAction SilentlyContinue | Measure-Object).Count"'],
        capture_output=True, text=True)
    try:
        return int((r.stdout or '0').strip().split()[-1])
    except Exception:
        return -1

print('E-WORM POLLER watching Machine-B out_mb_L48hi (4 seeds) -> %s' % DEST, flush=True)
t0 = time.time()
while True:
    n = n_done()
    print(time.strftime('%H:%M:%S'), 'res files:', n, '/ 4', flush=True)
    if n >= 4:
        os.makedirs(DEST, exist_ok=True)
        for s in SEEDS:
            for pat in ('hist_L48_seed%d.npy' % s, 'res_L48_seed%d.json' % s):
                subprocess.run(['scp', '-q', 'mb-bridge:aether_E/out_mb_L48hi/' + pat, DEST + os.sep],
                               capture_output=True, text=True)
        got = len(glob.glob(DEST + os.sep + 'hist_L48_seed*.npy'))
        print('scp complete: %d hist files pulled' % got, flush=True)
        agg = subprocess.run([sys.executable, AGG, DEST, '48'], capture_output=True, text=True)
        print('=== AGGREGATE (make-or-break verdict) ===', flush=True)
        print(agg.stdout, flush=True)
        if agg.returncode != 0:
            print('AGG STDERR:', agg.stderr[-1200:], flush=True)
        files = [f for f in glob.glob(DEST + os.sep + '**', recursive=True)
                 if os.path.isfile(f) and not f.endswith('SHA256SUMS.txt')]
        with open(os.path.join(DEST, 'SHA256SUMS.txt'), 'w') as mf:
            for f in sorted(files):
                mf.write('%s  %s\n' % (hashlib.sha256(open(f, 'rb').read()).hexdigest(), os.path.relpath(f, DEST)))
        print('E_WORM_HARVESTED (%d files + sha256)' % len(files), flush=True)
        break
    if (time.time() - t0) > MAX_H * 3600:
        print('E_WORM_POLLER_TIMEOUT (>%.0fh, last count %d)' % (MAX_H, n), flush=True)
        break
    iv = interval(time.time() - t0)
    print('  next poll in %.0f min' % (iv / 60), flush=True)
    time.sleep(iv)
