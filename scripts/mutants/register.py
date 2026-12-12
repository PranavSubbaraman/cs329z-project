"""HARNESS-ONLY: turn validated (killed) mutants into benchmark instances.

For each kept mutant: an exported tree work/trees/<mutant_id>/ (a copy of the base commit's tree with the one mutated
line; read-only), an instance in benchmark/mutants.json (harness-side, like instances.json) and a label in
harness_only/mutants/labels.json (base commit, mutated line = localization target). Scoring a mutant uses the
mutation-testing kill criterion: a claim is a detection iff it replays on the mutant tree and NOT on the base tree.

    python scripts/mutants/register.py [--max-per-kernel 4]
    python scripts/mutants/register.py --expand --max-per-kernel 10   # PREREGISTRATION.md deviation 11

--expand keeps every mutant already in benchmark/mutants.json (set "original") and adds killed mutants from
validation.json and validation_batch2.json that are not yet registered (set "expansion"), drawn with the same seed,
until each kernel has --max-per-kernel mutants in total.
"""
import argparse
import json
import random
import shutil
import stat
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "mutants"))
CLASS = {"ROR": "logic (relational operator)", "AOR": "arithmetic (operator)", "CRP": "constant"}


def make_tree(m):
    dst = ROOT / "work" / "trees" / m["mutant_id"]
    if dst.exists():
        for p in dst.rglob("*"):
            p.chmod(stat.S_IRWXU) if not p.is_symlink() else None
        dst.chmod(stat.S_IRWXU)
        shutil.rmtree(dst)
    shutil.copytree(ROOT / "work" / "trees" / m["base_commit"], dst, symlinks=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    f = dst / m["file"]
    f.chmod(0o644)
    lines = f.read_text().splitlines(keepends=True)
    assert lines[m["line"] - 1].rstrip("\n") == m["original_line"]
    lines[m["line"] - 1] = m["mutated_line"] + ("\n" if lines[m["line"] - 1].endswith("\n") else "")
    f.write_text("".join(lines))
    for p in [dst, *dst.rglob("*")]:
        if not p.is_symlink():
            p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-kernel", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--expand", action="store_true")
    a = ap.parse_args()
    mdir = ROOT / "harness_only" / "mutants"
    val = json.loads((mdir / "validation.json").read_text())["results"]
    rng = random.Random(a.seed)
    kept = []
    if not a.expand:
        for k in ("tvd", "ce", "flce"):
            killed = [m for m in val if m["kernel"] == k and m["status"] == "killed"]
            kept += sorted(rng.sample(killed, min(a.max_per_kernel, len(killed))), key=lambda m: m["mutant_id"])
        for m in kept:
            m["set"] = "original"
    else:
        if (mdir / "validation_batch2.json").exists():
            val = val + json.loads((mdir / "validation_batch2.json").read_text())["results"]
        old = {l["pair_id"]: l for l in json.loads((mdir / "labels.json").read_text())["pairs"]}
        by_id = {m["mutant_id"]: m for m in val}
        for k in ("tvd", "ce", "flce"):
            orig = sorted((by_id[i] for i, l in old.items() if l["kernel"] == k), key=lambda m: m["mutant_id"])
            for m in orig:
                m["set"] = old[m["mutant_id"]].get("set", "original")
            pool = [m for m in val if m["kernel"] == k and m["status"] == "killed" and m["mutant_id"] not in old]
            new = sorted(rng.sample(pool, min(max(a.max_per_kernel - len(orig), 0), len(pool))),
                         key=lambda m: int(m["mutant_id"][3:].rstrip("abcdefghijklmnopqrstuvwxyz")))
            for m in new:
                m["set"] = "expansion"
            kept += orig + new
    insts, labels = [], []
    for m in kept:
        if not (a.expand and m["set"] == "original" and (ROOT / "work" / "trees" / m["mutant_id"]).exists()):
            make_tree(m)
        insts.append({"instance_id": f"{m['kernel']}@{m['mutant_id']}", "kernel": m["kernel"], "commit": m["mutant_id"],
                      "set": m["set"]})
        labels.append({"pair_id": m["mutant_id"], "kernel": m["kernel"], "bug_class": "mutant: " + CLASS[m["operator"]],
                       "buggy": m["mutant_id"], "fixed": None, "base_commit": m["base_commit"], "status": "mutant",
                       "operator": m["operator"], "mutation": f"{m['from']} -> {m['to']}",
                       "original_line": m["original_line"], "mutated_line": m["mutated_line"],
                       "fix_lines": {m["file"]: [[m["line"], m["line"]]]}, "fix_lines_source": "mutated line",
                       "battery_kill": (m.get("kill") or {}).get("violations"), "known_other_bugs": {},
                       "set": m["set"]})
    (ROOT / "benchmark" / "mutants.json").write_text(json.dumps(
        {"note": "Mechanically generated single-token mutants (scripts/mutants/). Harness-side, like instances.json; the "
                 "agent sees only the mutated tree.", "instances": insts}, indent=1) + "\n")
    (ROOT / "harness_only" / "mutants" / "labels.json").write_text(json.dumps({"pairs": labels}, indent=1) + "\n")
    for l in labels:
        print(l["set"][:4], l["pair_id"], l["kernel"], l["operator"], l["mutation"], "|", l["original_line"].strip()[:80], "| kill:", l["battery_kill"])


if __name__ == "__main__":
    main()
