#!/usr/bin/env bash
# Claude Code condition (PREREGISTRATION.md deviation 15): 3 runs per CPU-runnable real-bug commit (29 commits, 87 runs)
# on the Triton CPU interpreter, as STREAMS serial streams (default 4, two threads per run), in rounds (all commits'
# run 0, then run 1, then run 2; commits in an order shuffled with the fixed seed of scripts/gpu/final_batch.sh). One JSONL part per run (a finished run is skipped on restart), merged
# into $OUT/runs.jsonl. Traces go to results/traces/.
#   scripts/cc_batch.sh run      # all runs, then merge
#   scripts/cc_batch.sh merge
# MIN_CREDIT (USD): start a run only while at least this much is left on the API key's limit (in-flight runs finish).
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1 TRITON_INTERPRET=1
PY="$ROOT/.venv/bin/python"; export KV_PY="$PY"
OUT="${OUT:-$ROOT/results/claude_code}"; mkdir -p "$OUT/runs_parts"
TAG="${TAG:-claude_code}"
DEFAULT_INSTANCES="$("$PY" -c "import json; print(' '.join(i['instance_id'] for i in json.load(open('benchmark/instances.json'))['instances'] if i['kernel'] != 'fljsd'))")"
INSTANCES="${INSTANCES:-$DEFAULT_INSTANCES}"
export KV_CC_KEY_DELTA="${KV_CC_KEY_DELTA:-0}"   # 0 for parallel runs: the key's spend cannot be attributed to one run
run_one() {  # instance run_index
  local f="$OUT/runs_parts/${1}_claude_code_${2}"
  [ -s "$f.jsonl" ] && { echo "skip $1 $2 (done)"; return; }
  if [ -n "${MIN_CREDIT:-}" ] && ! "$PY" -c "import sys; from agent.llm import key_limit_remaining as k; r = k(); \
      sys.exit(0 if r is None or r >= float(sys.argv[1]) else 1)" "$MIN_CREDIT"; then
    echo "$(date -u +%FT%TZ) skip $1 $2 (less than \$$MIN_CREDIT left on the key)"; return
  fi
  OMP_NUM_THREADS=2 "$PY" scripts/run_claude_code.py --instance "$1" --run-index "$2" --tag "$TAG" \
      --runs-file "$f.jsonl" > "$f.log" 2>&1
  echo "$(date -u +%FT%TZ) done $1 $2 rc=$?"
}
case "${1:-}" in
  run)
    "$PY" - "$INSTANCES" > "$OUT/jobs.txt" <<'PYEOF'
import random, sys
# round-major: every commit's run 0, then run 1, then run 2 (instances in one fixed shuffled order), so a stop at the
# credit floor leaves complete rounds (PREREGISTRATION.md deviation 15)
order = sys.argv[1].split()
random.Random(329).shuffle(order)
for k in range(3):
    for i in order:
        print(i, k)
PYEOF
    S="${STREAMS:-4}"
    for ((s = 0; s < S; s++)); do
      awk -v S="$S" -v s="$s" 'NR%S==(s+1)%S' "$OUT/jobs.txt" > "$OUT/jobs_$s.txt"
      ( while read -r i k; do run_one "$i" "$k"; done < "$OUT/jobs_$s.txt" ) > "$OUT/stream$s.log" 2>&1 &
    done
    wait
    "$0" merge ;;
  merge)
    cat "$OUT"/runs_parts/*.jsonl > "$OUT/runs.jsonl"; wc -l "$OUT/runs.jsonl" ;;
  *) echo "usage: $0 run|merge" ;;
esac
