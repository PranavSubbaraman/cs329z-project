"""HARNESS-ONLY: do Liger's own tests notice each mutant? (CPU interpreter, differential against the base commit.)

On the CPU interpreter some Liger tests fail even at clean commits (bf16 arithmetic and other interpreter limits), so a
mutant counts as caught iff some test that PASSES at the base commit FAILS on the mutant. Each base suite runs once;
each mutant suite then runs without the base's failing tests and stops at the first failure (-x).

    python scripts/mutants/liger_tests.py      # writes results/final_mutants/libtests.json and logs
"""
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILES = {"tvd": ["test/transformers/test_tvd.py"],
         "ce": ["test/transformers/test_cross_entropy.py"],
         "flce": ["test/transformers/test_fused_linear_cross_entropy.py", "test/ops/test_fused_linear_cross_entropy.py"]}
OUT = ROOT / "results" / "final_mutants" / "libtests"


def run(tree: Path, files, tag, deselect=(), stop_first=False):
    xml = OUT / f"{tag}.xml"
    log = OUT / f"{tag}.log"
    existing = [f for f in files if (tree / f).exists()]
    cmd = [str(ROOT / ".venv" / "bin" / "python"), "-m", "pytest", *existing, "-q", "-p", "no:cacheprovider",
           "-p", "pytest_cpu_shims", "-o", "log_cli=false", "-n", os.environ.get("NW", "4"), "--timeout", "900",
           f"--junitxml={xml}"]
    if stop_first:
        cmd += ["-x"]
    for d in deselect:
        cmd += ["--deselect", d]
    env = {**os.environ, "TRITON_INTERPRET": "1", "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONPATH": f"src:{ROOT / 'scripts' / 'harness'}"}
    with open(log, "w") as fh:
        fh.write("# " + " ".join(cmd[:12]) + " ...\n")
        fh.flush()
        subprocess.run(cmd, cwd=tree, env=env, stdout=fh, stderr=subprocess.STDOUT)
    failed, passed = set(), set()
    if xml.exists():
        for tc in ET.parse(xml).getroot().iter("testcase"):
            f = tc.get("file") or (tc.get("classname", "").replace(".", "/") + ".py")
            nid = f"{f}::{tc.get('name')}"
            if tc.find("failure") is not None or tc.find("error") is not None:
                failed.add(nid)
            elif tc.find("skipped") is None:
                passed.add(nid)
    return failed, passed


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    labels = json.loads((ROOT / "harness_only" / "mutants" / "labels.json").read_text())["pairs"]
    res_f = OUT.parent / "libtests.json"
    res = json.loads(res_f.read_text()) if res_f.exists() else {}
    bases = {}
    for m in labels:
        k, base = m["kernel"], m["base_commit"]
        if k not in bases:
            failed, passed = run(ROOT / "work" / "trees" / base, FILES[k], f"base_{k}_{base[:8]}")
            bases[k] = failed
            res[f"base_{k}"] = {"failed": len(failed), "passed": len(passed)}
            print(f"base {k}: {len(passed)} passed, {len(failed)} failed", flush=True)
            res_f.write_text(json.dumps(res, indent=1) + "\n")
        mid = m["pair_id"]
        if mid in res:
            continue
        failed, passed = run(ROOT / "work" / "trees" / mid, FILES[k], mid, deselect=sorted(bases[k]), stop_first=True)
        new = sorted(failed - bases[k])
        res[mid] = {"new_failures": new[:5], "n_new_failures": len(new), "passed": len(passed)}
        print(mid, "caught" if new else "missed", len(passed), flush=True)
        res_f.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
