"""HARNESS-ONLY: decide which sampled mutants enter the benchmark.

A mutant is kept iff (1) it is not a crash-only mutant (the kernel runs on at least one battery spec) and (2) it is
KILLED by a fixed generic battery: on some spec the mutant shows a violation (grad_compare or a property) that the
unmutated base commit does not show on the same spec (the CE base already violates no_mutation_without_grad, #1594). The battery is 40 specs drawn from each kernel's documented domain with the same
generic injections conformance uses (ties, zeroed ranges, non-contiguous layouts, non-unit upstream), small shapes,
seeds 50000+ (disjoint from evaluation seeds 0-2000 and calibration seeds 10000+). Mutants it does not kill are
treated as possibly equivalent and dropped. This selection favours mutants that random inputs can expose, which
favours the random-testing baseline; the report says so.

    python scripts/mutants/validate.py --jobs 3        # CPU interpreter; writes harness_only/mutants/validation.json
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHECKS = ["grad_compare", "zero_upstream", "layout_invariance", "no_mutation_without_grad", "determinism"]
N_SPECS = 40

INNER = r'''
import json, random, sys
sys.path.insert(0, ROOT)
from oracle import load_task, replay
from oracle.conformance import _inject, _small
from oracle.spaces import sample
k, mode, base_file, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
kf, rf = load_task()
rng = random.Random(50000)
specs = [_inject(_small(sample(k, rng, 50000 + i), cap=48), k, rng) for i in range(n)]
base = json.load(open(base_file)) if mode == "mutant" else None
out = []
for i, s in enumerate(specs):
    r = replay({"input_spec": s, "checks": CHECKS}, kernel=k, kernel_fn=kf, ref_fn=rf)
    crashed = bool(r["errors"]) and not r["violations"] and any("kernel raised" in e for e in r["errors"])
    new = sorted(set(r["violations"]) - set(base[i]["violations"])) if base is not None else r["violations"]
    out.append({"i": i, "reproduces": r["reproduces"], "violations": r["violations"], "new_violations": new,
                "crashed": crashed, "errors": r["errors"][:1]})
    if mode == "mutant" and new:
        out[-1]["spec"] = s
        break
print("RESULT " + json.dumps(out))
'''


def run_inner(kernel, src_dir, mode, base_file, n):
    code = f"ROOT = {str(ROOT)!r}\nCHECKS = {CHECKS!r}\n" + INNER
    env = {**os.environ, "PYTHONPATH": str(src_dir), "KV_KERNEL": kernel,
           "KV_TASK_DIR": str(ROOT / "benchmark" / "kernels" / kernel), "TRITON_INTERPRET": "1",
           "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "2"}
    p = subprocess.run([str(ROOT / ".venv" / "bin" / "python"), "-c", code, kernel, mode, base_file or "-", str(n)],
                       capture_output=True, text=True, env=env, timeout=3600)
    for line in p.stdout.splitlines()[::-1]:
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    raise RuntimeError(p.stderr[-2000:])


def make_mutant_src(m, dst: Path):
    base_src = ROOT / "work" / "trees" / m["base_commit"] / "src"
    shutil.copytree(base_src, dst / "src", ignore=shutil.ignore_patterns("__pycache__"))
    f = dst / m["file"]
    f.chmod(0o644)
    lines = f.read_text().splitlines(keepends=True)
    assert lines[m["line"] - 1].rstrip("\n") == m["original_line"], m["mutant_id"]
    nl = "\n" if lines[m["line"] - 1].endswith("\n") else ""
    lines[m["line"] - 1] = m["mutated_line"] + nl
    f.write_text("".join(lines))
    return dst / "src"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default=str(ROOT / "harness_only" / "mutants" / "candidates.json"))
    ap.add_argument("--out", default=str(ROOT / "harness_only" / "mutants" / "validation.json"))
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    cands = json.loads(Path(a.candidates).read_text())["sampled"]
    tmp = Path(tempfile.mkdtemp(prefix="kv_mut_"))
    bases = {}
    kernels = sorted({m["kernel"] for m in cands})

    def base_job(k):
        commit = next(m["base_commit"] for m in cands if m["kernel"] == k)
        res = run_inner(k, ROOT / "work" / "trees" / commit / "src", "base", None, N_SPECS)
        f = tmp / f"base_{k}.json"
        f.write_text(json.dumps(res))
        return k, str(f), res

    with ThreadPoolExecutor(a.jobs) as ex:
        for k, f, res in ex.map(base_job, kernels):
            bases[k] = f
            print(f"base {k}: {sum(r['reproduces'] for r in res)}/{len(res)} specs reproduce on the base", flush=True)

    def mut_job(m):
        src = make_mutant_src(m, tmp / m["mutant_id"])
        try:
            res = run_inner(m["kernel"], src, "mutant", bases[m["kernel"]], N_SPECS)
        except Exception as e:
            return {**m, "status": "error", "error": str(e)[-500:]}
        ran = [r for r in res if "reproduces" in r]
        killed = next((r for r in ran if r.get("new_violations")), None)
        crash_only = bool(ran) and all(r["crashed"] for r in ran)
        status = "killed" if killed else ("crash" if crash_only else "survived")
        return {**m, "status": status, "specs_run": len(ran), "kill": killed}

    with ThreadPoolExecutor(a.jobs) as ex:
        results = list(ex.map(mut_job, cands))
    for r in results:
        print(r["mutant_id"], r["status"], r.get("specs_run"), (r.get("kill") or {}).get("violations"), flush=True)
    Path(a.out).write_text(json.dumps({"n_specs": N_SPECS, "checks": CHECKS, "results": results}, indent=1, default=str) + "\n")
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
