#!/usr/bin/env bash
# Final evaluation on a GPU allocation with 2 GPUs (PREREGISTRATION.md: 3 runs per LLM condition per instance).
#   agents  - full and no_z3 agent runs (9 instances x 2 conditions x 3 runs) as two serial streams, one per GPU, so
#             GPU-seconds are not inflated by contention; static review (27 runs, no execution) in a third stream.
#             The job order is shuffled with a fixed seed. Per-run JSONL parts are merged into results/final/runs.jsonl.
#   random  - budget-matched random differential testing: for full-agent run k on an instance, one random-testing run
#             with seed 1000*k and the GPU-seconds that agent run used (serial, one GPU).
#   merge   - merge the per-run parts.
#
# KV_BACKEND=cpu runs everything on the Triton CPU interpreter with .venv (no GPU needed; the fljsd pair is excluded
# by default because its fix only takes effect on CUDA sm>=80). "GPU-seconds" are then execution seconds on the CPU.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1
if [ "${KV_BACKEND:-gpu}" = cpu ]; then
  export TRITON_INTERPRET=1; PY="$ROOT/.venv/bin/python"
  DEFAULT_INSTANCES="tvd@39adfeef tvd@559d33e7 flce@395d6166 flce@ae47958e flce@e44a5fe8 flce@9ac26bb8 ce@8c7a5078"
else
  export TRITON_INTERPRET=0 TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$(dirname "$ROOT")/.cache/triton}"; PY="$ROOT/.venv-gpu/bin/python"
  DEFAULT_INSTANCES="tvd@39adfeef tvd@559d33e7 flce@395d6166 flce@ae47958e flce@e44a5fe8 flce@9ac26bb8 fljsd@5b828eef fljsd@ed1f856d ce@8c7a5078"
fi
OUT="${OUT:-$ROOT/results/final}"; mkdir -p "$OUT/runs_parts" "$OUT/random"
INSTANCES="${INSTANCES:-$DEFAULT_INSTANCES}"
export KV_PY="$PY"
TAG="${TAG:-final}"
jobs_for() {  # conditions... -> shuffled "instance condition run_index" lines (RUN_INDICES, default "0 1 2")
  "$PY" - "$@" <<PYEOF
import random, sys
conds = sys.argv[1:]
jobs = [(i, c, k) for i in "$INSTANCES".split() for c in conds for k in [int(x) for x in "${RUN_INDICES:-0 1 2}".split()]]
random.Random(329).shuffle(jobs)
for j in jobs: print(*j)
PYEOF
}
run_one() {  # instance condition k gpu
  local f="$OUT/runs_parts/${1}_${2}_${3}"
  [ -s "$f.jsonl" ] && { echo "skip $1 $2 $3 (done)"; return; }
  # MIN_CREDIT (USD): start a run only while at least this much is left on the API key's limit (in-flight runs finish)
  if [ -n "${MIN_CREDIT:-}" ] && ! "$PY" -c "import sys; from agent.llm import key_limit_remaining as k; r = k(); \
      sys.exit(0 if r is None or r >= float(sys.argv[1]) else 1)" "$MIN_CREDIT"; then
    echo "$(date -u +%FT%TZ) skip $1 $2 $3 (less than \$$MIN_CREDIT left on the key)"; return
  fi
  CUDA_VISIBLE_DEVICES="$4" OMP_NUM_THREADS=2 "$PY" scripts/run_agent.py --instance "$1" --condition "$2" --run-index "$3" \
      --tag "$TAG" --runs-file "$f.jsonl" > "$f.log" 2>&1
  echo "$(date -u +%FT%TZ) done $1 $2 $3 rc=$?"
}
export -f run_one; export OUT PY TAG MIN_CREDIT
case "${1:-}" in
  agents)
    # EXEC_CONDS / STATIC_CONDS select the conditions (default: the preregistered full no_z3 / static; the multi-claim
    # conditions of deviation 14 use EXEC_CONDS=full_multi STATIC_CONDS=static_multi)
    jobs_for ${EXEC_CONDS:-full no_z3} > "$OUT/gpu_jobs.txt"
    jobs_for ${STATIC_CONDS:-static} > "$OUT/static_jobs.txt"
    # STREAMS serial execution streams (default 2, one per GPU; on CPU more streams can share the cores)
    S="${STREAMS:-2}"
    for ((s = 0; s < S; s++)); do
      awk -v S="$S" -v s="$s" 'NR%S==(s+1)%S' "$OUT/gpu_jobs.txt" > "$OUT/gpu_jobs_$s.txt"
      ( while read -r i c k; do run_one "$i" "$c" "$k" $((s % 2)); done < "$OUT/gpu_jobs_$s.txt" ) > "$OUT/stream$s.log" 2>&1 &
    done
    ( cat "$OUT/static_jobs.txt" | xargs -P 2 -L 1 bash -c 'run_one "$0" "$1" "$2" 1' ) > "$OUT/stream_static.log" 2>&1 &
    wait
    "$0" merge ;;
  merge)
    cat "$OUT"/runs_parts/*.jsonl > "$OUT/runs.jsonl"; wc -l "$OUT/runs.jsonl" ;;
  random)
    OUT="$OUT" "$PY" - <<'PYEOF' > "$OUT/random_jobs.txt"
import json, os
runs = [json.loads(l) for l in open(os.environ["OUT"] + "/runs.jsonl") if l.strip()]
base = {}  # mutants: differential against the base commit (PREREGISTRATION.md deviation 9)
if os.path.exists("harness_only/mutants/labels.json"):
    base = {p["buggy"]: p["base_commit"] for p in json.load(open("harness_only/mutants/labels.json"))["pairs"]}
for r in sorted(runs, key=lambda r: (r["instance_id"], r["run_index"])):
    if r["condition"] == "full":
        print(r["instance_id"], r["run_index"], max(r["gpu_seconds"], 1.0), base.get(r["instance_id"].split("@")[1], "-"))
PYEOF
    # RANDOM_SHARDS parallel shards of the job list (default 1, serial; on CPU several shards can share the cores)
    R="${RANDOM_SHARDS:-1}"
    for ((s = 0; s < R; s++)); do
    awk -v R="$R" -v s="$s" 'NR%R==(s+1)%R' "$OUT/random_jobs.txt" | while read -r inst k budget basec; do
      kname="${inst%%@*}"; c="${inst##*@}"; f="$OUT/random/random_${inst}_run${k}.json"
      [ -s "$f" ] && continue
      extra=(); [ "$basec" != "-" ] && extra=(--base-commit "$basec")
      KV_KERNEL="$kname" KV_TASK_DIR="$ROOT/benchmark/kernels/$kname" OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="${GPU:-0}" \
        scripts/harness/in_tree.sh "$c" "$PY" baselines/random_testing.py --seed $((1000 * k)) --gpu-seconds "$budget" \
        ${extra[@]+"${extra[@]}"} --out "$f" 2>>"$OUT/random/stderr.log" | tail -1
      # a run that aborted (e.g. a mutant's out-of-bounds store crashing the interpreter) is recorded, not dropped
      [ -s "$f" ] || printf '{"method": "random_testing", "verdict": "crash", "seed": %d, "budget": {"gpu_seconds": %s}, "specs_run": 0, "gpu_seconds_used": 0, "counterexample": null}\n' $((1000 * k)) "$budget" > "$f"
    done &
    done
    wait ;;
  *) echo "usage: $0 agents|merge|random" ;;
esac
