"""HARNESS-ONLY: vet a candidate real-bug pair for the benchmark expansion (PREREGISTRATION.md, deviation 11).

Resolves a merged fix PR to (buggy = parent of the squash commit, fixed = the commit) in the harness-side clone,
exports both trees (scripts/export_trees.py), and replays each targeted spec on both with the trusted oracle
(scripts/harness/replay_claim.py, CPU interpreter). A pair qualifies iff some spec violates on the buggy tree and
passes on the fixed tree.

    python scripts/harness/vet_pair.py --kernel ce --pr 1604 spec1.json [spec2.json ...]
    python scripts/harness/vet_pair.py --kernel ce --pr 1604 --resolve-only
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.export_trees import CLONE, TREES, export  # noqa: E402


def resolve(pr: int):
    fixed = subprocess.run(["git", "-C", str(CLONE), "log", "origin/main", "--format=%H", f"--grep=(#{pr})", "-1"],
                           capture_output=True, text=True, check=True).stdout.strip()
    if not fixed:
        raise SystemExit(f"PR #{pr}: no squash commit on origin/main")
    buggy = subprocess.run(["git", "-C", str(CLONE), "rev-parse", f"{fixed}^"], capture_output=True, text=True,
                           check=True).stdout.strip()
    return buggy, fixed


def replay(kernel: str, commit: str, spec_path: str, timeout: float = 900) -> dict:
    env = {**os.environ, "KV_KERNEL": kernel, "KV_TASK_DIR": str(ROOT / "benchmark" / "kernels" / kernel)}
    env.pop("PYTHONPATH", None)
    p = subprocess.run([str(ROOT / "scripts" / "harness" / "in_tree.sh"), commit[:8], sys.executable,
                        str(ROOT / "scripts" / "harness" / "replay_claim.py"), spec_path],
                       capture_output=True, text=True, env=env, cwd=ROOT, timeout=timeout)
    for line in p.stdout.splitlines()[::-1]:
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    return {"reproduces": False, "replay_error": (p.stderr or p.stdout)[-1200:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", required=True)
    ap.add_argument("--pr", type=int, required=True)
    ap.add_argument("--resolve-only", action="store_true")
    ap.add_argument("specs", nargs="*")
    a = ap.parse_args()
    buggy, fixed = resolve(a.pr)
    for c in (buggy, fixed):
        export(c, TREES / c)
    print(json.dumps({"pr": a.pr, "buggy": buggy, "fixed": fixed}))
    if a.resolve_only:
        return
    for s in a.specs:
        rb, rf = replay(a.kernel, buggy, s), replay(a.kernel, fixed, s)
        ok = bool(rb.get("reproduces")) and not rf.get("reproduces") and not rf.get("replay_error")
        print(json.dumps({"spec": s, "qualifies": ok,
                          "buggy": {k: rb.get(k) for k in ("reproduces", "violations", "grad_failed", "errors", "replay_error")},
                          "fixed": {k: rf.get(k) for k in ("reproduces", "violations", "grad_failed", "errors", "replay_error")}},
                         default=str)[:3000])


if __name__ == "__main__":
    main()
