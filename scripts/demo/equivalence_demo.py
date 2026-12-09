"""Re-run the agent's recorded equivalence_check (from a trace) on one exported tree and print it plainly.
No API key needed. Run against a tree with scripts/harness/in_tree.sh:
    KV_KERNEL=tvd KV_TASK_DIR=benchmark/kernels/tvd scripts/harness/in_tree.sh 39adfeef .venv/bin/python \
        scripts/demo/equivalence_demo.py results/traces/<run_id>.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from oracle import kernel_name, load_task  # noqa: E402
from oracle.symbolic import equivalence_check  # noqa: E402

t = json.load(open(sys.argv[1]))
calls = []
for e in t["events"]:
    if e.get("type") == "tool" and e.get("name") == "equivalence_check":
        try:
            res = json.loads(e["result"]).get("result") or {}
        except Exception:
            res = {}
        calls.append((e["arguments"]["model_source"], res))
# the call that proved, else the one whose SAT witness replayed, else the last one
pick = next((c for c in calls if c[1].get("proof")), None) or \
    next((c for c in calls if any((x.get("witness_replay") or {}).get("reproduces") for x in c[1].get("cases", []))), None) or calls[-1]
src = pick[0]
if "--show-model" in sys.argv:
    print("\n".join("    " + l for l in src.strip().splitlines()))
kf, rf = load_task()
r = equivalence_check(src, kf, rf, kernel_name())
kc, rc = r["kernel_conformance"], r["reference_conformance"]
print(f"  kernel model vs real kernel:      {kc['conformance'].upper()}  ({kc['n_trials'] - kc['n_disagree']}/{kc['n_trials']} random inputs agree)")
print(f"  reference model vs reference:     {rc['conformance'].upper()}  ({rc['n_trials'] - rc['n_disagree']}/{rc['n_trials']} agree)")
zs = [c["z3"] for c in r["cases"]]
print(f"  Z3 on {len(zs)} symbolic cases:          " + ", ".join(f"{zs.count(z)} {z.upper()}" for z in ("sat", "unsat", "unknown", "error") if zs.count(z)))
for c in r["cases"]:
    if c.get("witness_replay"):
        w = c["witness_replay"]
        vals = {k: v for k, v in (c.get("witness_values") or {}).items() if k.startswith(("p[", "q["))}
        print(f"  SAT witness (case {c['case']}, {c['kwargs']}): differs at {c.get('differs_at', [])[:2]}")
        print(f"    e.g. " + ", ".join(f"{k}={v:g}" for k, v in list(vals.items())[:6]))
        it = (w.get("items") or [{}])[0]
        print("    replayed on the real kernel: " + (f"GRADIENT WRONG (kernel {it.get('kernel_at'):+.3g}, correct {it.get('ref_at'):+.3g})"
                                                     if w["reproduces"] else "no violation"))
        break
print(f"  => {'PROOF (bounded, conformance-checked)' if r['proof'] else ('models can differ' if 'sat' in zs else 'no proof')}")
