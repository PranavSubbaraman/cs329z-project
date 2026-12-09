#!/usr/bin/env bash
# Final demo (Demo Day). Laptop CPU (Triton interpreter); needs `scripts/export_trees.py --kernel tvd` first.
#   ./demo_final.sh            # no API key needed: recorded agent runs + live solver check + live replay (~40 s)
#   LIVE=1 ./demo_final.sh     # also runs the agent live on the buggy and the fixed TVD commit (~1-2 min, ~$0.15)
#   PAUSE=1 ./demo_final.sh    # wait for Enter between steps
set -uo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
BUGGY=39adfeef; FIXED=559d33e7
export OMP_NUM_THREADS=4 KV_KERNEL=tvd KV_TASK_DIR=benchmark/kernels/tvd
mkdir -p work/demo
step() { printf "\n\033[1;36m== %s ==\033[0m\n" "$1"; [ "${PAUSE:-0}" = 1 ] && read -r -p "" _; true; }
intree() { local c=$1; shift; scripts/harness/in_tree.sh "$c" "$@" 2> >(grep -v "No module named 'cuda'" >&2); }

# recorded final-evaluation traces: a full-agent run on the buggy commit whose SAT witness replayed, and one on the
# fixed commit that produced a proof (picked from results/final/runs.jsonl)
read -r TRACE_BUGGY TRACE_FIXED < <($PY - <<'EOF'
import json
rs = [json.loads(l) for l in open("results/final/runs.jsonl")]
def pick(inst, key):
    c = [r for r in rs if r["instance_id"] == inst and r["condition"] == "full" and key(r["score"])]
    return c[0]["trace"] if c else "-"
print(pick("tvd@39adfeef", lambda s: s.get("symbolic", {}).get("witness_replayed") and s.get("localized")),
      pick("tvd@559d33e7", lambda s: s.get("proof") == "proof"))
EOF
)

step "1. A hand-written backward pass (Liger-Kernel TVD loss, buggy commit)"
sed -n '89p' work/trees/${BUGGY}*/src/liger_kernel/ops/tvd.py | sed 's/^ */    /'
echo "    reference:  d/dp 0.5*|p - q| = 0.5*sign(p - q)   (0 at a tie p == q)"

step "2. Existing checks miss it"
printf "Liger's own test suite:   %s\n" "$(grep -E ' passed' results/gpu/logs/libtests_tvd_${BUGGY}.log | tail -1 | sed 's/, [0-9]* warnings.*//')"
intree $BUGGY $PY baselines/random_testing.py --seed 0 --max-specs 25 --out work/demo/random.json 2>/dev/null \
  | $PY -c "import json,sys; r=json.loads(sys.stdin.read()); print(f\"Random testing:           {r['specs_run']} random inputs -> {'no bug found' if r['verdict']=='no_bug' else 'bug found'}\")"

step "3. The agent (buggy commit)"
if [ "${LIVE:-0}" = 1 ]; then
  $PY scripts/run_agent.py --instance tvd@$BUGGY --tag demo --runs-file work/demo/runs.jsonl 2>&1 | grep -v cuda | tail -14
  TRACE_BUGGY=$(tail -1 work/demo/runs.jsonl | $PY -c "import json,sys; print(json.loads(sys.stdin.read())['trace'])")
fi
$PY scripts/show_trace.py "$TRACE_BUGGY" | grep -E "^\S*\[|VERDICT|tool calls" | cut -c1-160

step "4. Its solver check, re-run live: one model source, checked numerically and symbolically"
echo "-- on the buggy commit:"
intree $BUGGY $PY scripts/demo/equivalence_demo.py "$TRACE_BUGGY"
echo "-- the same counterexample on the fixed commit:"
intree $FIXED $PY scripts/demo/equivalence_demo.py "$TRACE_BUGGY" | grep -E "replayed"

step "5. The agent (fixed commit): a conformance-checked proof"
if [ "${LIVE:-0}" = 1 ]; then
  $PY scripts/run_agent.py --instance tvd@$FIXED --tag demo --runs-file work/demo/runs.jsonl 2>&1 | grep -v cuda | tail -14
  TRACE_FIXED=$(tail -1 work/demo/runs.jsonl | $PY -c "import json,sys; print(json.loads(sys.stdin.read())['trace'])")
fi
intree $FIXED $PY scripts/demo/equivalence_demo.py "$TRACE_FIXED" --show-model

step "6. Final evaluation (results/final/tables.md; pooled with the expansion set: results/combined/tables.md)"
$PY - <<'EOF2'
import os, re
for title, f in (("original", "results/final/tables.md"), ("original + expansion", "results/combined/tables.md")):
  if not os.path.exists(f):
    continue
  md = open(f).read()
  for part in ("real", "mutants"):
    m = re.search(rf"## {part}: per method\n\n(.*?)\n\n", md, re.S)
    if not m:
        continue
    print(f"[{title}: {part}]")
    for i, line in enumerate(m.group(1).splitlines()):
        if i == 1:
            continue
        c = [x.strip() for x in line.strip("|").split("|")]
        print(f"  {c[0]:24s} {c[1]:>18s} {c[2]:>18s} {c[4]:>8s} {c[6]:>7s} {c[7]:>7s}")
EOF2
