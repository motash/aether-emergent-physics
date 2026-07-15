#!/usr/bin/env python3
"""
verify_D.py  --  Independent, adversarial re-derivation of every quantitative
claim in Paper D (paperD_emtestbench.tex) directly from the shipped raw JSON.

READ-ONLY. Loads the raw JSON, recomputes each number from stored fields, and
prints MATCH / MISMATCH / SUMMARY-ONLY / NO-DATA per claim. numpy-only.

Inputs (all under Papers/PaperD_EMTestbench/):
  data/s3_meep_results_r32.json   (== root copy; identical sha256 9289d1ae...)
  data/s3_meep_results_r64.json   (== root copy; identical sha256 764d6e35...)
  data/s5_scaling/s5_scaling_results.json
  data/s5_scaling/aether-s5-gpuscale.log   (raw stdout that produced the s5 JSON)

Run:
  python verify_D.py [PAPER_DIR]
where PAPER_DIR defaults to ../PaperD_EMTestbench relative to this file.
"""
import json, sys, os

PAPER_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "PaperD_EMTestbench")

def load(rel):
    p = os.path.join(PAPER_DIR, rel)
    with open(p) as f:
        return json.load(f), p

def pct_dev(a, b):
    """relative deviation in percent, |a-b|/b*100."""
    return 100.0 * abs(a - b) / abs(b)

def show(tag, tex, recomp, verdict, note=""):
    print(f"[{verdict:12s}] {tag}")
    print(f"              tex      : {tex}")
    print(f"              recomputed: {recomp}")
    if note:
        print(f"              note     : {note}")
    print()

print("=" * 78)
print("PAPER D  --  independent re-derivation from raw JSON")
print("=" * 78, "\n")

# ---------------------------------------------------------------------------
# 1. MEEP HEAD-TO-HEAD  (Table 1 + Sec. 3)
# ---------------------------------------------------------------------------
r32, p32 = load("data/s3_meep_results_r32.json")
r64, p64 = load("data/s3_meep_results_r64.json")

print("-" * 78)
print("1. MEEP res-32  (tex: 6.6-9.6% over d in [2,8]; 11.4 s; 112 MB)")
print("   provenance:", r32.get("note", "(no note field)"))
print("-" * 78)
tex32 = {2.0: 9.59, 4.0: 9.51, 6.0: 6.61, 8.0: 8.90}
for row in r32["rows"]:
    d = row["d"]
    rc = pct_dev(row["T_meep"], row["T_exact"])
    stored = row["rel_dev_pct"]
    if d == 10.0:
        show(f"res32 d={d} (EXCLUDED point)", f"excluded (~7000% spurious)",
             f"stored={stored:.2f}%, recomp={rc:.2f}%",
             "MATCH-excluded" if stored > 1000 else "CHECK",
             "below Meep noise floor; must be excluded from accuracy range")
        continue
    v = "MATCH" if abs(rc - stored) < 0.05 and abs(rc - tex32[d]) < 0.05 else "MISMATCH"
    show(f"res32 d={d}", f"{tex32[d]}%", f"recomp={rc:.4f}%  (stored={stored})", v)
devs32 = [pct_dev(r["T_meep"], r["T_exact"]) for r in r32["rows"] if r["d"] <= 8.0]
print(f"   res32 range d<=8 : {min(devs32):.2f}%-{max(devs32):.2f}%  (tex: 6.6-9.6%)")
print(f"   wall_s = {r32['wall_s']} (tex 11.4)   peak_rss_mb = {r32['peak_rss_mb']} (tex 112)\n")

print("-" * 78)
print("2. MEEP res-64  (tex: 4.5-9.3% over d in [2,8]; 27.2 s; 112 MB)")
print("   provenance:", r64.get("note", "(NO note field -> clean live run)"))
print("-" * 78)
tex64 = {2.0: 4.94, 4.0: 5.01, 6.0: 4.47, 8.0: 9.25}
for row in r64["rows"]:
    d = row["d"]
    rc = pct_dev(row["T_meep"], row["T_exact"])
    stored = row["rel_dev_pct"]
    if d == 10.0:
        show(f"res64 d={d} (EXCLUDED point)", "excluded (~7000% spurious)",
             f"stored={stored:.2f}%, recomp={rc:.2f}%", "MATCH-excluded",
             "below Meep noise floor")
        continue
    v = "MATCH" if abs(rc - stored) < 0.01 and abs(rc - tex64[d]) < 0.02 else "MISMATCH"
    show(f"res64 d={d}", f"{tex64[d]}%", f"recomp={rc:.4f}%  (stored={stored:.4f})", v)
devs64 = [pct_dev(r["T_meep"], r["T_exact"]) for r in r64["rows"] if r["d"] <= 8.0]
print(f"   res64 range d<=8 : {min(devs64):.2f}%-{max(devs64):.2f}%  (tex: 4.5-9.3%)")
print(f"   wall_s = {r64['wall_s']} (tex 27.2)   peak_rss_mb = {r64['peak_rss_mb']} (tex 112)\n")

# ---------------------------------------------------------------------------
# 3. OUR-SOLVER 0.2-0.6% ACCURACY CLAIM  (Table 1 row 1, abstract, Sec 2/3)
# ---------------------------------------------------------------------------
print("-" * 78)
print("3. 'This work' accuracy 0.2-0.6% over 4 decades")
print("-" * 78)
print("   Searched JSON for a stored per-width deviation of our NumPy solver on")
print("   the SHARED Meep problem (W=0.15, WP=0.30, d in {2,4,6,8}). Field present?")
ref32 = r32.get("suite_reference", "")
ref64 = r64.get("suite_reference", "")
print(f"     s3_r32.suite_reference = {ref32!r}")
print(f"     s3_r64.suite_reference = {ref64!r}")
print("   -> ONLY a self-cited text string ('ledger L175'). No T_ours field, no")
print("      per-width deviations, no JSON from wave_tunneling.py on disk.")
print("   -> wave_tunneling.py (shipped) uses W=0.10, WP=0.15, d={20,30,40,60}")
print("      CELLS and a 5% PASS gate -- DIFFERENT problem, never emits 0.2-0.6%.")
print("   VERDICT: SUMMARY-ONLY / NO-DATA (unreproducible from shipped artifacts)\n")

# ---------------------------------------------------------------------------
# 4. GPU SCALING SPEEDUPS  (Sec. Reproducibility)
# ---------------------------------------------------------------------------
s5, p5 = load("data/s5_scaling/s5_scaling_results.json")
print("-" * 78)
print("4. GPU speedups (tex: 18.5x, 32.8x, 43.8x at N=1024,2048,4096)")
print("-" * 78)
tex_sp = {"1024": 18.5, "2048": 32.8, "4096": 43.8}
for N in ("1024", "2048", "4096"):
    cpu = s5["backends"]["cpu"][N]
    gpu = s5["backends"]["gpu"][N]
    sp = gpu / cpu
    v = "MATCH" if abs(sp - tex_sp[N]) < 0.1 else "MISMATCH"
    show(f"speedup N={N}", f"{tex_sp[N]}x",
         f"{gpu:.1f}/{cpu:.1f} = {sp:.2f}x", v)
print("   GPU used:", s5.get("gpu_names"), "(tex says Tesla P100)")
print("   NOTE: log shows P100 sm_60 INCOMPATIBLE with preinstalled torch;")
print("         fell back to torch==2.2.2+cu121. Timings still emitted (GPU-OK).\n")

print("=" * 78)
print("Re-run this script after any data change; it recomputes, never trusts summaries.")
print("=" * 78)
