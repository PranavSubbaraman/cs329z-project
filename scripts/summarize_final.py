"""Summarize the final evaluation (PREREGISTRATION.md metrics) into tables for the report.

Inputs
  results/final/runs.jsonl              agent + static-review runs on the real-bug instances (scored by agent/score.py)
  results/final/random/*.json           budget-matched random differential testing (seed 1000*k for agent run k)
  results/final_mutants/...             the same for the mechanically generated mutants (scripts/mutants/)
  results/gpu/logs/libtests_*.log       Liger's own test suites at each commit (GPU)
  results/runs.jsonl (tag midway-prelim) + results/prelim_random/   the fljsd pair (GPU only; midway protocol)
Outputs
  results/final/summary.json, results/final/tables.md, results/final/tex/*.tex

A secondary "target-bug" analysis replays every detection's counterexample on the instance's fixed commit (harness-side,
cached in results/final/target_replay.json): a detection whose counterexample also violates on the fixed commit found a
different real bug that is present on both commits (e.g. the column-stride bug at P3's commits).

    python scripts/summarize_final.py [--no-target-replay] [--set original|expansion|combined]

--set expansion summarizes the expansion set of PREREGISTRATION.md deviation 11 (results/expansion/,
results/expansion_mutants/; Liger's tests CPU-differential, results/expansion/libtests.json) into results/expansion/;
--set combined pools both sets into results/combined/. The default (original) reproduces results/final/.
"""

import argparse
import glob
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REAL = ["tvd@39adfeef", "tvd@559d33e7", "flce@395d6166", "flce@ae47958e", "flce@e44a5fe8", "flce@9ac26bb8", "ce@8c7a5078"]
GPU_ONLY = ["fljsd@5b828eef", "fljsd@ed1f856d"]
NICE = {"tvd@39adfeef": "TVD", "tvd@559d33e7": "TVD", "flce@395d6166": "FL-CE strides", "flce@ae47958e": "FL-CE strides",
        "flce@e44a5fe8": "FL-CE none", "flce@9ac26bb8": "FL-CE none", "ce@8c7a5078": "CE ignored rows",
        "fljsd@5b828eef": "FL-JSD", "fljsd@ed1f856d": "FL-JSD"}
LLM = ["static", "no_z3", "full"]
METHODS = ["liger", "random"] + LLM
MNAME = {"liger": "Liger tests", "random": "Random (budget-matched)", "static": "Static LLM review",
         "no_z3": "Agent w/o Z3", "full": "Full agent (Z3)"}


def labels():
    from agent.score import labels as L
    return L()


def side_info(commit, kernel=None):
    """(pair, side) of an instance; `commit` may be "kernel@sha8" or a bare sha prefix (then `kernel` is needed when
    the commit belongs to pairs of two kernels)."""
    if "@" in commit:
        kernel, commit = commit.split("@")
    lab = labels()
    hits = [(pair, side) for (k, c), (pair, side) in lab.items()
            if (kernel is None or k == kernel) and (c.startswith(commit) or commit.startswith(c[:8]))]
    if not hits:
        raise KeyError(commit)
    assert len({h[0]["pair_id"] for h in hits}) == 1, f"ambiguous commit {commit}: pass the kernel"
    return hits[0]


def load_runs(path, tag=None):
    if not Path(path).exists():
        return []
    rs = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    return [r for r in rs if tag is None or r.get("run_tag") == tag]


def liger_tests(inst):
    k, c = inst.split("@")
    f = ROOT / "results" / "gpu" / "logs" / f"libtests_{k}_{c}.log"
    if not f.exists():
        return None
    m = [l for l in f.read_text().splitlines() if re.search(r" in [0-9.]+s", l) and ("passed" in l or "failed" in l)]
    if not m:
        return None
    failed = re.search(r"(\d+) failed", m[-1])
    passed = re.search(r"(\d+) passed", m[-1])
    return {"claim": bool(failed and int(failed.group(1)) > 0), "passed": int(passed.group(1)) if passed else 0,
            "failed": int(failed.group(1)) if failed else 0}


def random_runs(dirpath, inst):
    out = []
    for f in sorted(glob.glob(str(Path(dirpath) / f"random_{inst}_run*.json"))):
        d = json.loads(Path(f).read_text())
        out.append({"file": str(Path(f).relative_to(ROOT)), "run_index": int(re.search(r"_run(\d+)", f).group(1)),
                    "verdict": d["verdict"], "specs_run": d["specs_run"], "gpu_seconds": d["gpu_seconds_used"],
                    "budget": d["budget"]["gpu_seconds"], "violations": (d.get("counterexample") or {}).get("violations"),
                    "spec": (d.get("counterexample") or {}).get("spec"), "seed": d["seed"]})
    return out


def outcome_random(rr, side, confirm=None):
    """Random testing's counterexample is scored like an agent claim: replayed by the trusted oracle in a fresh
    process on the instance's tree (and, for mutants, it must show a violation the base commit does not)."""
    if rr["verdict"] == "bug":
        if confirm is not None and not confirm["reproduces"]:
            return "miss_unconfirmed_claim" if side == "buggy" else "correct_no_bug"
        if confirm is not None and confirm.get("preexisting"):
            return "miss_preexisting_bug"
        return "detection" if side == "buggy" else "possible_new_bug"
    return "miss" if side == "buggy" else "correct_no_bug"


def confirm_random(cache, key, kernel, commit, spec, base):
    """Trusted replay of a random-testing counterexample (cached), plus the kill criterion for mutants."""
    from agent.score import trusted_replay
    ck = "confirm:" + key
    if ck not in cache:
        r = trusted_replay(kernel, commit, spec)
        d = {"reproduces": bool(r.get("reproduces")), "violations": r.get("violations"), "error": r.get("replay_error")}
        if base and d["reproduces"]:
            b = trusted_replay(kernel, base, spec)
            d["base_violations"] = b.get("violations") or []
            d["preexisting"] = not [v for v in d["violations"] if v not in d["base_violations"]]
        cache[ck] = d
    return cache[ck]


def target_replay(cache, key, kernel, fixed_commit, spec):
    """Does this counterexample also violate on the fixed commit? (cached; harness-side trusted replay)"""
    if key in cache:
        return cache[key]
    from agent.score import trusted_replay
    r = trusted_replay(kernel, fixed_commit, spec)
    cache[key] = {"reproduces_on_fixed": bool(r.get("reproduces")), "violations": r.get("violations"),
                  "error": r.get("replay_error")}
    return cache[key]


def mean_range(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return {"mean": statistics.mean(xs), "min": min(xs), "max": max(xs), "n": len(xs)}


def per_instance_rows(insts, runs, rand_dir, cache, do_target):
    """One row per (instance, method, run_index) with outcome, localization, target flag, cost, proof."""
    rows = []
    by = defaultdict(list)
    for r in runs:
        by[(r["instance_id"], r["condition"])].append(r)
    for inst in insts:
        kernel, commit = inst.split("@")
        pair, side = side_info(commit, kernel)
        fixed = pair.get("fixed") or None
        base = pair.get("base_commit")
        lt = liger_tests(inst) if not base else None
        if lt is not None:
            rows.append({"instance": inst, "method": "liger", "run_index": 0, "side": side, "class": pair["bug_class"],
                         "outcome": ("detection" if side == "buggy" else "false_alarm") if lt["claim"] else
                         ("miss" if side == "buggy" else "correct_no_bug"), "liger": lt})
        for rr in random_runs(rand_dir, inst):
            conf = confirm_random(cache, rr["file"], kernel, commit, rr["spec"], base) if rr["verdict"] == "bug" else None
            row = {"instance": inst, "method": "random", "run_index": rr["run_index"], "side": side,
                   "class": pair["bug_class"], "outcome": outcome_random(rr, side, conf), "gpu_seconds": rr["gpu_seconds"],
                   "crashed": rr["verdict"] == "crash",
                   "budget": rr["budget"], "specs_run": rr["specs_run"], "violations": rr["violations"], "cost": 0.0}
            if row["outcome"] == "detection" and fixed and do_target:
                row["target"] = not target_replay(cache, rr["file"], kernel, fixed, rr["spec"])["reproduces_on_fixed"]
            rows.append(row)
        for cond in LLM:
            for r in sorted(by.get((inst, cond), []), key=lambda r: r["run_index"]):
                s = r["score"]
                row = {"instance": inst, "method": cond, "run_index": r["run_index"], "side": side,
                       "class": pair["bug_class"], "outcome": s["outcome"], "localized": bool(s.get("localized")),
                       "proof": s.get("proof"), "cost": r["usage"]["cost_usd"], "wall": r["wall_seconds"],
                       "gpu_seconds": r["gpu_seconds"], "tool_calls": r["tool_calls"], "run_id": r["run_id"],
                       "verdict": r["verdict"].get("verdict"), "location": r["verdict"].get("location"),
                       "symbolic": s.get("symbolic"), "via_z3": s.get("detection_via_z3_witness"),
                       "stop_reason": r.get("stop_reason"), "violations": (s.get("replay") or {}).get("violations")}
                if row["outcome"] == "detection" and fixed and do_target:
                    row["target"] = not target_replay(cache, r["run_id"], kernel, fixed,
                                                      r["verdict"]["counterexample"])["reproduces_on_fixed"]
                rows.append(row)
    return rows


def aggregate(rows, insts):
    agg = {}
    buggy = [i for i in insts if side_info(i)[1] == "buggy"]
    fixed = [i for i in insts if i not in buggy]
    for m in METHODS:
        rs = [r for r in rows if r["method"] == m]
        if not rs:
            continue
        ks = sorted({r["run_index"] for r in rs})
        det, tgt, loc = [], [], []
        for k in ks:
            rk = [r for r in rs if r["run_index"] == k and r["side"] == "buggy"]
            if not rk:
                continue
            det.append(sum(r["outcome"] == "detection" for r in rk) / len(buggy))
            tgt.append(sum(r["outcome"] == "detection" and r.get("target", True) for r in rk) / len(buggy))
            loc.append(sum(bool(r.get("localized")) for r in rk) / len(buggy))
        rf = [r for r in rs if r["side"] == "fixed"]
        agg[m] = {"runs": len(rs), "runs_per_instance": len(ks), "detection_rate": mean_range(det),
                  "target_detection_rate": mean_range(tgt), "localization_rate": mean_range(loc) if m in LLM else None,
                  "detections": sum(r["outcome"] == "detection" for r in rs if r["side"] == "buggy"),
                  "buggy_runs": sum(r["side"] == "buggy" for r in rs),
                  "false_alarms": sum(r["outcome"] == "false_alarm" for r in rf), "fixed_runs": len(rf),
                  "flagged_real_on_fixed": sum(r["outcome"] == "possible_new_bug" for r in rf),
                  "inconclusive": sum(r["outcome"] == "inconclusive" for r in rf),
                  "proofs": sum(r.get("proof") == "proof" for r in rs),
                  "proofs_unclaimed": sum(r.get("proof") == "proof_not_claimed" for r in rs),
                  "false_proofs": sum(str(r.get("proof", "")).startswith("false_proof") for r in rs),
                  "cost_per_run": statistics.mean([r.get("cost", 0) for r in rs]) if m in LLM else 0.0,
                  "wall_per_run": statistics.mean([r["wall"] for r in rs]) if m in LLM else None,
                  "gpu_seconds_per_run": statistics.mean([r.get("gpu_seconds", 0) or 0 for r in rs]) if m != "liger" else None,
                  "tool_calls_per_run": statistics.mean([r["tool_calls"] for r in rs]) if m in LLM else None}
    return agg


def symbolic_table(rows):
    out = {}
    for inst in sorted({r["instance"] for r in rows}):
        rs = [r for r in rows if r["instance"] == inst and r["method"] == "full"]
        if not rs:
            continue
        sy = [r["symbolic"] or {} for r in rs]
        out[inst] = {"runs": len(rs), "equiv_calls": sum(s.get("equiv_calls", 0) for s in sy),
                     "runs_with_sat": sum(s.get("equiv_sat", 0) > 0 for s in sy),
                     "runs_witness_replayed": sum(bool(s.get("witness_replayed")) for s in sy),
                     "runs_kernel_conformance_fail": sum(s.get("kernel_conformance_fail", 0) > 0 for s in sy),
                     "proofs": sum(r.get("proof") in ("proof", "proof_not_claimed") for r in rs),
                     "false_proofs": sum(str(r.get("proof", "")).startswith("false_proof") for r in rs),
                     "z3_check_calls": sum(s.get("z3_calls", 0) for s in sy),
                     "detections_via_z3_witness": sum(bool(r.get("via_z3")) for r in rs)}
    return out


def cell(rows, inst, m):
    rs = sorted([r for r in rows if r["instance"] == inst and r["method"] == m], key=lambda r: r["run_index"])
    if not rs:
        return ""
    side = rs[0]["side"]
    if m == "liger":
        return "miss" if rs[0]["outcome"] == "miss" else ("pass" if rs[0]["outcome"] == "correct_no_bug" else rs[0]["outcome"])
    n = len(rs)
    if side == "buggy":
        d = sum(r["outcome"] == "detection" for r in rs)
        t = sum(r["outcome"] == "detection" and r.get("target", True) for r in rs)
        l = sum(bool(r.get("localized")) for r in rs)
        s = f"{d}/{n}"
        if t != d:
            s += f" (target {t})"
        if m in LLM:
            s += f", loc {l}"
        return s
    c = sum(r["outcome"] == "correct_no_bug" for r in rs)
    fa = sum(r["outcome"] == "false_alarm" for r in rs)
    fl = sum(r["outcome"] == "possible_new_bug" for r in rs)
    pr = sum(r.get("proof") in ("proof", "proof_not_claimed") for r in rs)
    parts = [f"{c}/{n} no-bug"]
    if fl:
        parts.append(f"{fl} real-bug flag")
    if fa:
        parts.append(f"{fa} FA")
    if pr:
        parts.append(f"{pr} proof")
    return ", ".join(parts)


def fmt_mr(d, pct=True):
    if not d:
        return "--"
    f = (lambda x: f"{100 * x:.0f}%") if pct else (lambda x: f"{x:.2f}")
    return f(d["mean"]) if d["min"] == d["max"] else f"{f(d['mean'])} [{f(d['min'])}--{f(d['max'])}]"


def write_tables(summary, out=None):
    out = out or ROOT / "results" / "final"
    md = []
    for part, insts in (("real", summary.get("real_instances", REAL)), ("mutants", summary.get("mutant_instances", []))):
        rows = summary["rows"][part]
        if not rows:
            continue
        md += [f"## {part}: per instance", "", "| instance | class | side | " + " | ".join(MNAME[m] for m in METHODS) + " |",
               "|" + "---|" * (3 + len(METHODS))]
        for inst in insts:
            r0 = next((r for r in rows if r["instance"] == inst), None)
            if not r0:
                continue
            md.append(f"| {inst} | {r0['class']} | {r0['side']} | " + " | ".join(cell(rows, inst, m) for m in METHODS) + " |")
        md += ["", f"## {part}: per method", "",
               "| method | detection (mean [range]) | target-bug detection | localization | false alarms | real-bug flags on fixed | proofs | false proofs | $/run | GPU-s/run | tool calls/run |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        for m, g in summary["aggregate"][part].items():
            md.append(f"| {MNAME[m]} | {fmt_mr(g['detection_rate'])} | {fmt_mr(g['target_detection_rate'])} | "
                      f"{fmt_mr(g['localization_rate'])} | {g['false_alarms']}/{g['fixed_runs']} | {g['flagged_real_on_fixed']} | "
                      f"{g['proofs']} | {g['false_proofs']} | {g['cost_per_run']:.3f} | "
                      f"{'' if g['gpu_seconds_per_run'] is None else round(g['gpu_seconds_per_run'], 1)} | "
                      f"{'' if g['tool_calls_per_run'] is None else round(g['tool_calls_per_run'], 1)} |")
        md += ["", f"## {part}: symbolic tools (full agent)", "",
               "| instance | runs | equivalence_check calls | runs with SAT | runs whose SAT witness replayed | runs with kernel-conformance failure | proofs | false proofs | detections via Z3 witness |",
               "|---|---|---|---|---|---|---|---|---|"]
        for inst, s in summary["symbolic"][part].items():
            md.append(f"| {inst} | {s['runs']} | {s['equiv_calls']} | {s['runs_with_sat']} | {s['runs_witness_replayed']} | "
                      f"{s['runs_kernel_conformance_fail']} | {s['proofs']} | {s['false_proofs']} | {s['detections_via_z3_witness']} |")
        md.append("")
    (out / "tables.md").write_text("\n".join(md) + "\n")
    return "\n".join(md)


def instances_of(set_name):
    """Real-bug instances (CPU-runnable) and mutant instances of one set ("original" or "expansion")."""
    insts = json.loads((ROOT / "benchmark" / "instances.json").read_text())["instances"]
    real = [i["instance_id"] for i in insts if i.get("set", "original") == set_name and i["instance_id"] not in GPU_ONLY]
    if set_name == "original":
        real = list(REAL)
    muts = []
    if (ROOT / "benchmark" / "mutants.json").exists():
        muts = [i["instance_id"] for i in json.loads((ROOT / "benchmark" / "mutants.json").read_text())["instances"]
                if i.get("set", "original") == set_name]
    return real, muts


SETS = {"original": dict(real_dir="results/final", real_tag="final", mut_dir="results/final_mutants",
                         mut_tag="final-mutants"),
        "expansion": dict(real_dir="results/expansion", real_tag="expansion", mut_dir="results/expansion_mutants",
                          mut_tag="expansion_mutants")}


def liger_rows_real_cpu(insts, rows):
    """Expansion real pairs: Liger's tests run CPU-differential (scripts/harness/liger_tests_pairs.py); one row on the
    buggy instance (caught iff a buggy-suite test fails on buggy and passes on fixed). No row on the fixed instance."""
    f = ROOT / "results" / "expansion" / "libtests.json"
    if not f.exists():
        return []
    lt, out = json.loads(f.read_text()), []
    for inst in insts:
        pair, side = side_info(inst)
        r = lt.get(pair["pair_id"])
        if side == "buggy" and r and "caught" in r:
            out.append({"instance": inst, "method": "liger", "run_index": 0, "side": "buggy", "class": pair["bug_class"],
                        "outcome": "detection" if r["caught"] else "miss", "liger": r})
    return out


def rows_for_set(set_name, cache, do_target):
    cfg = SETS[set_name]
    real, muts = instances_of(set_name)
    rdir, mdir = ROOT / cfg["real_dir"], ROOT / cfg["mut_dir"]
    runs = load_runs(rdir / "runs.jsonl", tag=cfg["real_tag"])
    rows_real = per_instance_rows(real, runs, rdir / "random", cache, do_target) if runs or set_name == "original" else []
    if set_name == "expansion":
        rows_real += liger_rows_real_cpu(real, rows_real)
    mruns = load_runs(mdir / "runs.jsonl", tag=cfg["mut_tag"])
    rows_mut = per_instance_rows(muts, mruns, mdir / "random", cache, False) if mruns else []
    # mutants: Liger's tests (CPU, differential vs the base commit) if available
    lt_f = ROOT / "results" / "final_mutants" / "libtests.json"
    if lt_f.exists() and rows_mut:
        lt = json.loads(lt_f.read_text())
        for inst in muts:
            mid = inst.split("@")[1]
            if mid in lt:
                rows_mut.append({"instance": inst, "method": "liger", "run_index": 0, "side": "buggy",
                                 "class": next(r["class"] for r in rows_mut if r["instance"] == inst),
                                 "outcome": "detection" if lt[mid]["new_failures"] else "miss", "liger": lt[mid]})
    return real, muts, rows_real, rows_mut, runs + mruns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-target-replay", action="store_true")
    ap.add_argument("--set", default="original", choices=["original", "expansion", "combined"])
    a = ap.parse_args()
    out = ROOT / "results" / {"original": "final", "expansion": "expansion", "combined": "combined"}[a.set]
    out.mkdir(parents=True, exist_ok=True)
    # trusted-replay cache: each set keeps its own (results/final/ for the original set); combined reads both
    cache_f = out / "target_replay.json"
    cache = {}
    for f in {ROOT / "results" / "final" / "target_replay.json", ROOT / "results" / "expansion" / "target_replay.json", cache_f}:
        if f.exists() and (a.set == "combined" or f == cache_f):
            cache.update(json.loads(f.read_text()))
    real, muts, rows_real, rows_mut, allruns = [], [], [], [], []
    for sn in (["original", "expansion"] if a.set == "combined" else [a.set]):
        r, m, rr, rm, ar = rows_for_set(sn, cache, not a.no_target_replay)
        real += r; muts += m; rows_real += rr; rows_mut += rm; allruns += ar
    cache_f.write_text(json.dumps(cache, indent=1) + "\n")
    # fljsd (GPU-only pair): midway protocol, one run per condition, reported separately
    mid = [r for r in load_runs(ROOT / "results" / "runs.jsonl") if r.get("run_tag") == "midway-prelim"
           and r["instance_id"] in GPU_ONLY]
    fljsd = {}
    for inst in GPU_ONLY:
        d = {"liger": liger_tests(inst)}
        f = ROOT / "results" / "prelim_random" / f"random_{inst}.json"
        if f.exists():
            j = json.loads(f.read_text())
            d["random_200"] = {"verdict": j["verdict"], "specs_run": j["specs_run"], "gpu_seconds": j["gpu_seconds_used"]}
        for r in mid:
            if r["instance_id"] == inst:
                d[r["condition"]] = {"outcome": r["score"]["outcome"], "localized": r["score"].get("localized"),
                                     "cost": r["usage"]["cost_usd"]}
        fljsd[inst] = d
    summary = {"set": a.set, "rows": {"real": rows_real, "mutants": rows_mut}, "real_instances": real,
               "mutant_instances": muts,
               "aggregate": {"real": aggregate(rows_real, real) if rows_real else {},
                             "mutants": aggregate(rows_mut, muts) if rows_mut else {}},
               "symbolic": {"real": symbolic_table(rows_real), "mutants": symbolic_table(rows_mut)},
               "fljsd_gpu_midway": fljsd,
               "spend_usd": round(sum(r["usage"]["cost_usd"] for r in allruns), 3)}
    if a.set == "original":  # keep results/final/summary.json byte-compatible with the published version
        summary.pop("set"); summary.pop("real_instances")
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    print(write_tables({**summary, "real_instances": real}, out))
    print("total LLM spend in these runs: $%.2f" % summary["spend_usd"])


if __name__ == "__main__":
    main()
