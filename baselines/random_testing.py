"""Baseline 2: random differential testing (see PREREGISTRATION.md).

Draws specs from the kernel's documented domain (oracle.spaces.sample), runs grad_compare and every property check on
each (torch.compile on every 10th spec only), and stops at the first violation, whose spec becomes the claimed
counterexample, or when the budget is spent. The budget is GPU-seconds of kernel execution (to match an agent run)
and/or a spec count.
With --base-commit (mutants; PREREGISTRATION.md deviation 9) testing is differential: a violating spec is replayed on
the base commit and testing continues unless the mutant shows a violation the base does not show on the same spec
(the kill criterion). Base replays are not charged to the budget.
--until-all stops only when every given budget is spent (both the seconds and the spec count), and --progress appends
each spec's log entry to a JSONL file as it runs; scripts/random_budget.py uses both to read several budgets off one run
(the spec sequence of a seed does not depend on the budget).
Run against one tree:
  KV_KERNEL=tvd KV_TASK_DIR=benchmark/kernels/tvd scripts/harness/in_tree.sh <commit> python baselines/random_testing.py \
      --seed 0 [--gpu-seconds 45] [--max-specs 200] --out results/.../random_tvd@<commit>.json
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oracle import PROPERTIES, kernel_name, load_task, replay, sample  # noqa: E402
from scripts.env_report import env_record  # noqa: E402


class BaseReplayer:
    """A persistent replay process on the base commit's tree."""

    def __init__(self, commit: str):
        root = Path(__file__).resolve().parents[1]
        self.p = subprocess.Popen([str(root / "scripts" / "harness" / "in_tree.sh"), commit[:8], sys.executable,
                                   str(root / "baselines" / "replay_server.py")], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True,
                                  env={k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "LIGER_TREE")})

    def violations(self, spec: dict, checks: list) -> list:
        self.p.stdin.write(json.dumps({"spec": spec, "checks": checks}) + "\n")
        self.p.stdin.flush()
        for line in self.p.stdout:
            if line.startswith("RESULT "):
                return json.loads(line[7:])["violations"]
        raise RuntimeError("base replay server exited")

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=60)


def run(seed: int, gpu_seconds: float | None, max_specs: int | None, compile_every: int = 10,
        base_commit: str | None = None, until_all: bool = False, progress: str | None = None) -> dict:
    k = kernel_name()
    kernel_fn, ref_fn = load_task()
    base = BaseReplayer(base_commit) if base_commit else None
    n_preexisting = 0
    rng = random.Random(seed)
    used, n, t0 = 0.0, 0, time.time()
    no_compile = [p for p in PROPERTIES if p != "compile_matches_eager"]
    found = None
    log = []
    if until_all and gpu_seconds is None and max_specs is None:
        raise ValueError("--until-all needs --gpu-seconds and/or --max-specs")
    prog = open(progress, "a") if progress else None
    while True:
        spent = [gpu_seconds is not None and used >= gpu_seconds, max_specs is not None and n >= max_specs]
        if until_all:
            if all(s for s, b in zip(spent, (gpu_seconds, max_specs)) if b is not None):
                break
        elif any(spent):
            break
        spec = sample(k, rng, seed + n)
        checks = ["grad_compare"] + (PROPERTIES if compile_every and n % compile_every == 0 else no_compile)
        t1 = time.time()
        r = replay({"input_spec": spec, "checks": checks}, kernel=k, kernel_fn=kernel_fn, ref_fn=ref_fn)
        dt = time.time() - t1
        used += dt
        n += 1
        log.append({"i": n - 1, "violations": r["violations"], "errors": r["errors"][:2], "seconds": round(dt, 3),
                    "used": round(used, 6)})
        new = r["violations"]
        if r["reproduces"] and base is not None:
            bv = base.violations(spec, checks)
            new = [v for v in r["violations"] if v not in bv]
            log[-1]["base_violations"] = bv
            if not new:
                n_preexisting += 1
                if prog:
                    prog.write(json.dumps(log[-1]) + "\n"); prog.flush()
                continue
        if prog:
            prog.write(json.dumps(log[-1] | {"hit": bool(r["reproduces"])}) + "\n"); prog.flush()
        if r["reproduces"]:
            found = {"spec": spec, "violations": r["violations"], "new_violations": new, "spec_index": n - 1,
                     "grad_items": [{x: it.get(x) for x in ("name", "max_rel_err", "ratio", "passed", "reason")}
                                    for it in r.get("grad_compare", {}).get("items", [])],
                     "properties": {p: v.get("status") for p, v in r.get("properties", {}).items()}}
            break
    if base is not None:
        base.close()
    if prog:
        prog.close()
    return {"method": "random_testing", "kernel": k, "tree": os.path.basename(os.environ.get("LIGER_TREE", "")),
            "seed": seed, "budget": {"gpu_seconds": gpu_seconds, "max_specs": max_specs, "until_all": until_all},
            "base_commit": base_commit,
            "n_preexisting_violations": n_preexisting,
            "verdict": "bug" if found else "no_bug", "counterexample": found,
            "specs_run": n, "gpu_seconds_used": round(used, 3), "wall_seconds": round(time.time() - t0, 3),
            "n_spec_errors": sum(bool(e["errors"]) for e in log), "log": log, "env": env_record()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-seconds", type=float, default=None)
    ap.add_argument("--max-specs", type=int, default=None)
    ap.add_argument("--base-commit", default=None, help="differential against this commit (mutants)")
    ap.add_argument("--until-all", action="store_true", help="stop only when every given budget is spent")
    ap.add_argument("--progress", default=None, help="append each spec's log entry to this JSONL file")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = run(a.seed, a.gpu_seconds, a.max_specs, base_commit=a.base_commit, until_all=a.until_all,
              progress=a.progress)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps({k: res[k] for k in ("kernel", "tree", "seed", "verdict", "specs_run", "gpu_seconds_used")}
                     | {"violations": (res["counterexample"] or {}).get("violations")}))


if __name__ == "__main__":
    main()
