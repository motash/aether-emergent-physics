"""Cross-backend equivalence gate for the Schrodinger-extraction torch port (Machine-A, ~1 min).

Two-tier check, mirroring the KZ CPU/GPU protocol:
  T1 EXACT (short horizon, before chaos amplifies fp32 noise): identical init (RandomState(11)),
     200 leapfrog steps numpy vs torch-CPU -> max|dQ|,|dP| must be < 1e-4 (fp32 roundoff scale).
  T2 STRUCTURAL: force() and traces() agree at machine precision on the same random state.
"""
import numpy as np, importlib.util, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
def load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m

orig = load("schro_orig", "adler_schrodinger_dgx.py")
port = load("schro_torch", "adler_schrodinger_torch.py")
import torch

B, Ns, M, dt = 2, 16, 8, 5e-3
w2, lam, g = 1.0, 6.0, 0.5

# identical initial states (same seed & numpy RNG stream in both init_state implementations)
xp, _ = orig.get_xp(force_numpy=True)
Qn, Pn = orig.init_state(xp, B, Ns, M, seed=11)
dev, _ = port.get_device(force_cpu=True)
Qt, Pt = port.init_state(dev, B, Ns, M, seed=11)
d0 = np.abs(Qn - Qt.numpy()).max()
print(f"T2a init identical:        max|dQ0| = {d0:.2e}  {'PASS' if d0 == 0 else 'FAIL'}")

Fn = orig.force(xp, Qn, w2, lam, g, M)
Ft = port.force(Qt, w2, lam, g, M)
d1 = np.abs(Fn - Ft.numpy()).max()
print(f"T2b force() agree:         max|dF|  = {d1:.2e}  {'PASS' if d1 < 1e-5 else 'FAIL'}")

tqn, tpn = orig.traces(xp, Qn, Pn)
tqt, tpt = port.traces(Qt, Pt)
d2 = max(np.abs(tqn - tqt.numpy()).max(), np.abs(tpn - tpt.numpy()).max())
print(f"T2c traces() agree:        max|dTr| = {d2:.2e}  {'PASS' if d2 < 1e-5 else 'FAIL'}")

Qn, Pn = orig.leapfrog(xp, Qn, Pn, 200, dt, w2, lam, g, M)
Qt, Pt = port.leapfrog(Qt, Pt, 200, dt, w2, lam, g, M)
d3 = max(np.abs(Qn - Qt.numpy()).max(), np.abs(Pn - Pt.numpy()).max())
print(f"T1  200-step trajectories: max|dQP| = {d3:.2e}  {'PASS' if d3 < 1e-4 else 'FAIL'}")

ok = (d0 == 0) and d1 < 1e-5 and d2 < 1e-5 and d3 < 1e-4
print("EQUIVALENCE GATE:", "GREEN - torch port is drop-in" if ok else "RED - investigate before use")
sys.exit(0 if ok else 1)
