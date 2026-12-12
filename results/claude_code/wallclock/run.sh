#!/usr/bin/env bash
# Wall-clock sensitivity (PREREGISTRATION.md deviation 15): the 6 timed-out (commit, run index) pairs, 20 minutes each.
cd "$(dirname "$0")/../../.."
export PYTHONDONTWRITEBYTECODE=1 TRITON_INTERPRET=1 KV_PY="$PWD/.venv/bin/python" KV_CC_KEY_DELTA=0
OUT=results/claude_code/wallclock
one() {
  f="$OUT/runs_parts/${1}_${2}"; [ -s "$f.jsonl" ] && return
  .venv/bin/python -c "import sys; from agent.llm import key_limit_remaining as k; r = k(); sys.exit(0 if r is None or r >= 1.0 else 1)" \
    || { echo "skip $1 $2 (less than \$1 left)"; return; }
  OMP_NUM_THREADS=2 .venv/bin/python scripts/run_claude_code.py --instance "$1" --run-index "$2" --tag cc-wallclock \
    --max-seconds 1200 --runs-file "$f.jsonl" > "$f.log" 2>&1
  echo "$(date -u +%FT%TZ) done $1 $2 rc=$?"
}
export -f one; export OUT
xargs -P 3 -L 1 bash -c 'one "$0" "$1"' < "$OUT/jobs.txt"
cat "$OUT"/runs_parts/*.jsonl > "$OUT/runs.jsonl"; wc -l "$OUT/runs.jsonl"
