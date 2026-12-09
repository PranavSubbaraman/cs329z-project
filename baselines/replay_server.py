"""Replay server for differential random testing on mutants (run via scripts/harness/in_tree.sh <base> with KV_KERNEL
and KV_TASK_DIR set). Reads one JSON object per line, {"spec": ..., "checks": [...]}, replays it on this tree, and
prints "RESULT {"violations": [...]}" per line. Used by baselines/random_testing.py --base-commit."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oracle import load_task, kernel_name, replay  # noqa: E402

k = kernel_name()
kernel_fn, ref_fn = load_task()
for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    try:
        r = replay({"input_spec": req["spec"], "checks": req["checks"]}, kernel=k, kernel_fn=kernel_fn, ref_fn=ref_fn)
        out = {"violations": r["violations"]}
    except Exception as e:  # noqa: BLE001
        out = {"violations": [], "error": f"{type(e).__name__}: {e}"[:300]}
    print("RESULT " + json.dumps(out), flush=True)
