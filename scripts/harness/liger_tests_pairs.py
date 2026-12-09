"""HARNESS-ONLY: do Liger's own tests catch each expansion real-bug pair? (CPU interpreter, differential.)

PREREGISTRATION.md deviation 11: a pair counts as caught iff some test of the BUGGY commit's suite fails on the buggy
tree and passes on the fixed tree. Both runs use the buggy commit's test files (cwd = buggy tree); the fixed run puts
the fixed tree's `src/` first on PYTHONPATH, so only the library code differs. Tests that fail on both trees
(interpreter limits, bf16 arithmetic, a co-resident bug) do not count. For kernels whose benchmark entry point bridges
two interpreter gaps (Python-float arguments, libdevice rsqrt), the tests run with the same bridges
(KV_INTERP_BRIDGES=1 in pytest_cpu_shims.py).

    python scripts/harness/liger_tests_pairs.py [pair_id ...]   # writes results/expansion/libtests.json and logs
"""
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "expansion" / "libtests"
# Liger test files per kernel (the files that exercise the op under test); missing files are skipped.
FILES = {
    "tvd": ["test/transformers/test_tvd.py"],
    "ce": ["test/transformers/test_cross_entropy.py"],
    "flce": ["test/transformers/test_fused_linear_cross_entropy.py", "test/ops/test_fused_linear_cross_entropy.py"],
    "fljsd": ["test/transformers/test_fused_linear_jsd.py"],
    "group_norm": ["test/transformers/test_group_norm.py"],
    "layer_norm": ["test/transformers/test_layer_norm.py"],
    "rms_norm": ["test/transformers/test_rms_norm.py"],
    "poly_norm": ["test/transformers/test_poly_norm.py"],
    "sparsemax": ["test/transformers/test_sparsemax.py"],
    "kl_div": ["test/transformers/test_kl_div.py"],
    "jsd": ["test/transformers/test_jsd.py"],
    "rope": ["test/transformers/test_rope.py"],
    "dyt": ["test/transformers/test_dyt.py"],
    "tiled_mlp": ["test/transformers/test_tiled_mlp.py"],
}


def run(cwd_tree: Path, src_tree: Path, files, tag, bridges=False):
    xml, log = OUT / f"{tag}.xml", OUT / f"{tag}.log"
    existing = [f for f in files if (cwd_tree / f).exists()]
    if not existing:
        return None, None
    cmd = [str(ROOT / ".venv" / "bin" / "python"), "-m", "pytest", *existing, "-q", "-p", "no:cacheprovider",
           "-p", "pytest_cpu_shims", "-o", "log_cli=false", "-o", "addopts=", "-n", os.environ.get("NW", "4"), "--timeout", "900",
           f"--junitxml={xml}"]
    env = {**os.environ, "TRITON_INTERPRET": "1", "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONPATH": f"{src_tree / 'src'}:{ROOT / 'scripts' / 'harness'}"}
    if bridges:  # the kernel's entry.py bridges two interpreter gaps; the tests get the same (pytest_cpu_shims.py)
        env["KV_INTERP_BRIDGES"] = "1"
    with open(log, "w") as fh:
        fh.write(f"# cwd {cwd_tree}\n# src {src_tree / 'src'}\n# " + " ".join(cmd) + "\n")
        fh.flush()
        subprocess.run(cmd, cwd=cwd_tree, env=env, stdout=fh, stderr=subprocess.STDOUT)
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
    pairs = [p for p in json.loads((ROOT / "harness_only" / "labels.json").read_text())["pairs"]
             if p.get("set") == "expansion" and p.get("fixed")]
    if sys.argv[1:]:
        pairs = [p for p in pairs if p["pair_id"] in sys.argv[1:]]
    res_f = OUT.parent / "libtests.json"
    res = json.loads(res_f.read_text()) if res_f.exists() else {}
    for p in pairs:
        if p["pair_id"] in res:
            continue
        k, b, f = p["kernel"], ROOT / "work" / "trees" / p["buggy"], ROOT / "work" / "trees" / p["fixed"]
        bridges = "_cpu_interpreter_compat" in (ROOT / "benchmark" / "kernels" / k / "entry.py").read_text()
        fb, pb = run(b, b, FILES[k], f"{p['pair_id']}_buggy", bridges)
        if fb is None:
            res[p["pair_id"]] = {"error": "no test file", "files": FILES[k]}
            continue
        ff, pf = run(b, f, FILES[k], f"{p['pair_id']}_fixed", bridges)
        caught = sorted(fb & pf)  # fails on buggy, passes on fixed
        res[p["pair_id"]] = {"kernel": k, "buggy": p["buggy"][:8], "fixed": p["fixed"][:8], "caught": bool(caught),
                             "interp_bridges": bridges,
                             "differential_failures": caught[:10], "n_differential_failures": len(caught),
                             "buggy_failed": len(fb), "buggy_passed": len(pb), "fixed_failed": len(ff),
                             "fixed_passed": len(pf)}
        print(p["pair_id"], "caught" if caught else "missed", len(caught), f"(buggy {len(pb)}p/{len(fb)}f,",
              f"fixed {len(pf)}p/{len(ff)}f)", flush=True)
        res_f.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
