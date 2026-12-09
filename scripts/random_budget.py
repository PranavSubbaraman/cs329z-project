"""Random testing with more budget (PREREGISTRATION.md deviation 12).

Budget-matched random differential testing (baselines/random_testing.py) at larger budgets, with the same seeds
(1000*k for full-agent run k): 3x and 5x the matched agent run's execution seconds on every CPU-runnable real-bug
instance (original and expansion sets) and every mutant, plus a 200-spec cap with no time limit on TVD.

A seed's spec sequence does not depend on the budget, and a run stops at its first violation, so the outcome at every
budget is a prefix of one long run. That gives three shortcuts, all exact:
  - a 1x run that already found a violation finds the same one at every larger budget, so it is reused, not re-run
    (this covers every mutant random testing killed at 1x: only the missed mutant runs are re-run);
  - every other run is executed once, to the largest budget (5x the seconds; also 200 specs on TVD), logging the
    cumulative execution seconds after every spec, and each budget is read off that log with the check
    random_testing.py applies before every spec;
  - a run that was stopped early still counts once its log covers the largest budget.
Fixed commits get one seed (seed 0, full-agent run 0) at the larger budgets; buggy commits and mutants get all three.

  .venv/bin/python scripts/random_budget.py run [--workers 8]
  .venv/bin/python scripts/random_budget.py score
  .venv/bin/python scripts/random_budget.py p1 [--scan 20000]

`score` writes per-budget result files in the format of results/*/random/ and scores them with the functions of
scripts/summarize_final.py (trusted replay on the instance's tree, the kill criterion against the base commit for
mutants, target replay on the fixed commit). The 1x budget read off the re-run runs is compared with the published 1x
runs as a check. `p1` samples TVD inputs without running the kernel, finds exact ties p == q in rows that are not
ignored (P1's bug), and executes only those candidates, on the buggy and the fixed commit.

Outputs in results/random_budget/: runs/ (the long runs), x1/ x3/ x5/ cap200/ (per-budget result files),
summary.json, tables.md, p1.md, p1_ties.json, replay_cache.json.
"""

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "random_budget"
PY = str(ROOT / ".venv" / "bin" / "python")
SETDIRS = ["final", "final_mutants", "expansion", "expansion_mutants"]  # the published 1x runs live in results/<d>/
TOP = 5                 # largest budget, in multiples of the matched seconds
CAP, CAP_KERNELS = 200, {"tvd"}
LEVELS = {"x1": (1, None), "x3": (3, None), "x5": (5, None), "cap200": (None, CAP)}
P1_BUGGY, P1_FIXED = "tvd@39adfeef", "tvd@559d33e7"


def pub_path(d, inst, k):
    return ROOT / "results" / d / "random" / f"random_{inst}_run{k}.json"


def long_path(d, inst, k):
    return OUT / "runs" / d / f"random_{inst}_run{k}.json"


def prog_path(d, inst, k):
    return OUT / "runs" / d / "progress" / f"random_{inst}_run{k}.jsonl"


def side_of(inst):
    import scripts.summarize_final as S
    kernel, commit = inst.split("@")
    return S.side_info(commit, kernel)[1]


def jobs():
    """Every published 1x run with its plan: (setdir, instance, k, matched seconds B, base commit, plan), where plan is
    "reuse" (1x already found a violation), "skip" (fixed commit, seed other than 0) or "run"."""
    out = []
    for d in SETDIRS:
        for line in (ROOT / "results" / d / "random_jobs.txt").read_text().splitlines():
            if not line.strip():
                continue
            inst, k, b, basec = line.split()
            k, b = int(k), float(b)
            pub = json.loads(pub_path(d, inst, k).read_text())
            plan = ("reuse" if pub["verdict"] == "bug" else
                    "skip" if side_of(inst) == "fixed" and k != 0 else "run")
            out.append((d, inst, k, b, None if basec == "-" else basec, plan))
    return out


def need(inst, b):
    """(seconds, spec cap) the long run must cover."""
    return TOP * b, (CAP if inst.split("@")[0] in CAP_KERNELS else None)


def levels_for(inst):
    return [lv for lv in LEVELS if lv != "cap200" or inst.split("@")[0] in CAP_KERNELS]


def entries_of(d, inst, k, b):
    """(long-run record, per-spec log, index of the counterexample or None, covered?) for a run to be read off.
    A completed run covers every budget up to its own; a stopped run (only its progress log) covers the budgets its
    log reaches."""
    t_need, c_need = need(inst, b)
    lp, pp = long_path(d, inst, k), prog_path(d, inst, k)
    if lp.exists():
        r = json.loads(lp.read_text())
        if r["verdict"] != "crash":
            return r, r["log"], (r.get("counterexample") or {}).get("spec_index"), True
    if pp.exists():
        ents = [json.loads(x) for x in pp.read_text().splitlines() if x.strip()]
        r = json.loads(lp.read_text()) if lp.exists() else {"verdict": "stopped", "progress": str(pp.relative_to(ROOT))}
        covered = bool(ents) and ents[-1]["used"] >= t_need and (c_need is None or len(ents) >= c_need)
        return r, ents, None, covered or r["verdict"] == "crash"
    return None, [], None, False


def read_off(ents, found, budget_s, cap):
    """Outcome of a run with this budget on the same spec sequence: before every spec, stop once the seconds or the
    spec count is spent; then the spec is run and counted."""
    used, n = 0.0, 0
    for e in ents:
        if (budget_s is not None and used >= budget_s) or (cap is not None and n >= cap):
            return "no_bug", n, used
        used, n = e["used"], n + 1
        if found is not None and e["i"] == found:
            return "bug", n, used
    if (budget_s is not None and used >= budget_s) or (cap is not None and n >= cap):
        return "no_bug", n, used
    return None, n, used  # the log ends before this budget is spent (a crash, or the run is not done)


# ------------------------------------------------------------------------------------------------------------ run

def run_one(job):
    d, inst, k, b, basec, plan = job
    out, prog = long_path(d, inst, k), prog_path(d, inst, k)
    for p in (out, prog):
        p.unlink(missing_ok=True)
    prog.parent.mkdir(parents=True, exist_ok=True)
    (OUT / "runs" / d / "stderr").mkdir(parents=True, exist_ok=True)
    kname, commit = inst.split("@")
    t_need, c_need = need(inst, b)
    cmd = [str(ROOT / "scripts" / "harness" / "in_tree.sh"), commit, PY, "baselines/random_testing.py",
           "--seed", str(1000 * k), "--gpu-seconds", f"{t_need:.6g}", "--progress", str(prog), "--out", str(out)]
    cmd += ["--max-specs", str(c_need), "--until-all"] if c_need else []
    cmd += ["--base-commit", basec] if basec else []
    env = {**os.environ, "KV_KERNEL": kname, "KV_TASK_DIR": str(ROOT / "benchmark" / "kernels" / kname),
           "OMP_NUM_THREADS": "2", "TRITON_INTERPRET": "1", "PYTHONDONTWRITEBYTECODE": "1", "KV_PY": PY}
    t0 = time.time()
    with open(OUT / "runs" / d / "stderr" / f"random_{inst}_run{k}.log", "w") as err:
        rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=err).returncode
    if out.exists():
        prog.unlink(missing_ok=True)
        r = json.loads(out.read_text())
        return (f"done {d} {inst} run{k}: {r['verdict']} specs={r['specs_run']} exec={r['gpu_seconds_used']:.0f}s "
                f"wall={time.time() - t0:.0f}s")
    # an aborted run (e.g. a mutant crashing the interpreter) is recorded as a crash; its progress log is kept
    out.write_text(json.dumps({"method": "random_testing", "verdict": "crash", "seed": 1000 * k, "rc": rc,
                               "budget": {"gpu_seconds": t_need, "max_specs": c_need}, "base_commit": basec,
                               "counterexample": None, "progress": str(prog.relative_to(ROOT))}, indent=1) + "\n")
    return f"CRASH {d} {inst} run{k} rc={rc}"


def cmd_run(a):
    todo = [j for j in jobs() if j[5] == "run" and not entries_of(j[0], j[1], j[2], j[3])[3]]
    todo.sort(key=lambda j: -need(j[1], j[3])[0])  # longest budget first
    print(f"{time.strftime('%H:%M:%S')} {len(todo)} runs to do, {a.workers} workers", flush=True)
    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run_one, j) for j in todo]
        for i, f in enumerate(cf.as_completed(futs), 1):
            print(f"{time.strftime('%H:%M:%S')} [{i}/{len(todo)}] {f.result()}", flush=True)
    (OUT / "runs" / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n")


# ---------------------------------------------------------------------------------------------------------- score

def derive():
    """Per-budget result files (format of results/*/random/) for every planned run."""
    for d, inst, k, b, basec, plan in jobs():
        if plan == "skip":
            continue
        pub = json.loads(pub_path(d, inst, k).read_text())
        if plan == "run":
            r, ents, found, covered = entries_of(d, inst, k, b)
            if not covered:
                sys.exit(f"{d} {inst} run{k}: the long run does not cover {need(inst, b)}; run `run` first")
        for lv in levels_for(inst):
            mult, cap = LEVELS[lv]
            bs = mult * b if mult else None
            if plan == "reuse":
                rec = {"verdict": "bug", "counterexample": pub["counterexample"], "specs_run": pub["specs_run"],
                       "gpu_seconds_used": pub["gpu_seconds_used"], "source": str(pub_path(d, inst, k).relative_to(ROOT))}
            else:
                v, n, used = read_off(ents, found, bs, cap)
                rec = {"verdict": v or "crash", "counterexample": r.get("counterexample") if v == "bug" else None,
                       "specs_run": n, "gpu_seconds_used": round(used, 3),
                       "source": str((long_path(d, inst, k) if long_path(d, inst, k).exists() and r.get("verdict") != "stopped"
                                      else prog_path(d, inst, k)).relative_to(ROOT))}
            f = OUT / lv / d / "random" / f"random_{inst}_run{k}.json"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps({"method": "random_testing", "kernel": inst.split("@")[0], "seed": 1000 * k,
                                     "budget": {"gpu_seconds": bs, "max_specs": cap, "matched_gpu_seconds": b},
                                     "base_commit": basec, "level": lv, "plan": plan, **rec}, indent=1) + "\n")


def spec_key(inst, spec):
    return inst + "|" + hashlib.sha1(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]


def load_cache():
    """Replay cache keyed by (instance, counterexample), seeded from the published caches of the 1x runs so the
    published 1x numbers are reproduced without replaying them again."""
    f = OUT / "replay_cache.json"
    cache = json.loads(f.read_text()) if f.exists() else {}
    pub = {}
    for p in ("final", "expansion"):
        q = ROOT / "results" / p / "target_replay.json"
        if q.exists():
            pub.update(json.loads(q.read_text()))
    for d, inst, k, b, basec, plan in jobs():
        rel = str(pub_path(d, inst, k).relative_to(ROOT))
        r = json.loads((ROOT / rel).read_text())
        if r["verdict"] != "bug":
            continue
        key = spec_key(inst, r["counterexample"]["spec"])
        if "confirm:" + rel in pub:
            cache.setdefault("confirm:" + key, pub["confirm:" + rel])
        if rel in pub:
            cache.setdefault("target:" + key, pub[rel])
    return cache


def random_rows(level_root, insts, cache):
    """Rows as scripts/summarize_final.py builds them for the random-testing method."""
    import scripts.summarize_final as S
    rows = []
    for d in SETDIRS:
        rdir = level_root / d / "random"
        for inst in insts:
            kernel, commit = inst.split("@")
            pair, side = S.side_info(commit, kernel)
            fixed, base = pair.get("fixed") or None, pair.get("base_commit")
            for rr in S.random_runs(rdir, inst):
                conf = None
                if rr["verdict"] == "bug":
                    conf = S.confirm_random(cache, spec_key(inst, rr["spec"]), kernel, commit, rr["spec"], base)
                cx = json.loads((ROOT / rr["file"]).read_text()).get("counterexample") or {}
                row = {"instance": inst, "method": "random", "run_index": rr["run_index"], "side": side,
                       "class": pair["bug_class"], "outcome": S.outcome_random(rr, side, conf),
                       "gpu_seconds": rr["gpu_seconds"], "crashed": rr["verdict"] == "crash", "budget": rr["budget"],
                       "specs_run": rr["specs_run"], "violations": rr["violations"], "cost": 0.0,
                       "spec_index": cx.get("spec_index")}
                if row["outcome"] == "detection" and fixed:
                    row["target"] = not S.target_replay(cache, "target:" + spec_key(inst, rr["spec"]), kernel, fixed,
                                                        rr["spec"])["reproduces_on_fixed"]
                rows.append(row)
    return rows


def groups():
    import scripts.summarize_final as S
    ro, mo = S.instances_of("original")
    re_, me = S.instances_of("expansion")
    return {"real_original": ro, "real_expansion": re_, "real_pooled": ro + re_, "mutants_all": mo + me}


def cmd_score(a):
    os.environ["KV_PY"] = PY
    import scripts.summarize_final as S
    derive()
    cache = load_cache()
    G = groups()
    allinst = G["real_pooled"] + G["mutants_all"]
    summary = {"top_multiple": TOP, "cap": CAP, "cap_kernels": sorted(CAP_KERNELS),
               "plan": {p: sum(j[5] == p for j in jobs()) for p in ("reuse", "run", "skip")},
               "groups": {}, "rows": {}}
    rows = {"paper_x1": random_rows(ROOT / "results", allinst, cache)}
    for lv in LEVELS:
        rows[lv] = random_rows(OUT / lv, allinst, cache)
    (OUT / "replay_cache.json").write_text(json.dumps(cache, indent=1) + "\n")
    # fixed commits: one seed at the larger budgets, so every budget's fixed-commit numbers use seed 0 only
    seed0 = {lv: [r for r in rs if r["side"] == "buggy" or r["run_index"] == 0] for lv, rs in rows.items()}
    for g, insts in G.items():
        for lv in ("paper_x1", "x3", "x5"):
            rs = [r for r in seed0[lv] if r["instance"] in insts]
            agg = S.aggregate(rs, insts).get("random", {})
            agg["specs_per_run"] = sum(r["specs_run"] or 0 for r in rs) / max(1, len(rs))
            agg["crashes"] = sum(r["crashed"] for r in rs)
            summary["groups"].setdefault(g, {})[lv] = agg
    tvd = [i for i in allinst if i.startswith("tvd@")]
    for lv in ("paper_x1", "x3", "x5", "cap200"):
        rs = [r for r in seed0[lv] if r["instance"] in tvd]
        summary["groups"].setdefault("tvd", {})[lv] = {
            "P1_detections": sum(r["outcome"] == "detection" for r in rs if r["instance"] == P1_BUGGY),
            "P1_target": sum(r["outcome"] == "detection" and r.get("target", True) for r in rs if r["instance"] == P1_BUGGY),
            "P1_fixed_flags": sum(r["outcome"] == "possible_new_bug" for r in rs if r["instance"] == P1_FIXED),
            "mutant_detections": sum(r["outcome"] == "detection" for r in rs if r["side"] == "buggy" and "mut" in r["instance"]),
            "mutant_runs": sum(r["side"] == "buggy" and "mut" in r["instance"] for r in rs)}
    summary["rows"] = rows
    summary["check_x1"] = check_x1()
    summary["timing"] = timing_ratio()
    summary["outside_protocol"] = outside_protocol()
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    print(write_tables(summary))


def check_x1():
    """The 1x budget read off each re-run run against the published 1x run (same seed, same spec sequence)."""
    same, diff = 0, []
    for d, inst, k, b, basec, plan in jobs():
        if plan != "run":
            continue
        pub = json.loads(pub_path(d, inst, k).read_text())
        der = json.loads((OUT / "x1" / d / "random" / f"random_{inst}_run{k}.json").read_text())
        pi = (pub.get("counterexample") or {}).get("spec_index")
        di = (der.get("counterexample") or {}).get("spec_index")
        if pub["verdict"] == der["verdict"] and pi == di:
            same += 1
        else:
            diff.append({"run": f"{inst} run{k}", "published": [pub["verdict"], pi, pub["specs_run"]],
                         "read_off": [der["verdict"], di, der["specs_run"]]})
    return {"agree": same, "total": same + len(diff), "disagree": diff}


def timing_ratio():
    """Execution seconds of the same specs in the new runs vs the published 1x runs (contention check)."""
    rat = []
    for d, inst, k, b, basec, plan in jobs():
        if plan != "run":
            continue
        pub = json.loads(pub_path(d, inst, k).read_text())
        r, ents, found, covered = entries_of(d, inst, k, b)
        n = len(pub["log"])
        a = sum(e["seconds"] for e in pub["log"])
        if a > 0.5 and len(ents) >= n:
            rat.append(sum(e["seconds"] for e in ents[:n]) / a)
    rat.sort()
    return {"runs": len(rat), "median": rat[len(rat) // 2] if rat else None,
            "p10": rat[len(rat) // 10] if rat else None, "p90": rat[9 * len(rat) // 10] if rat else None}


def outside_protocol():
    """Runs finished by the first pass (10x seconds and 200 specs on every run, all seeds) that the final plan does not
    use: kept in runs/, listed here, not scored."""
    out = []
    planned = {(j[0], j[1], j[2]) for j in jobs() if j[5] == "run"}
    for f in sorted((OUT / "runs").glob("*/random_*.json")):
        d = f.parent.name
        inst, k = f.stem[len("random_"):].rsplit("_run", 1)
        if (d, inst, int(k)) in planned:
            continue
        r = json.loads(f.read_text())
        cx = r.get("counterexample") or {}
        out.append({"run": f"{inst} run{k}", "verdict": r["verdict"], "spec_index": cx.get("spec_index"),
                    "exec_seconds": r.get("gpu_seconds_used"), "violations": cx.get("violations")})
    return out


def pct(m):
    if not m:
        return "--"
    if abs(m["min"] - m["max"]) < 1e-9:
        return f"{100 * m['mean']:.0f}%"
    return f"{100 * m['mean']:.0f}% [{100 * m['min']:.0f}--{100 * m['max']:.0f}%]"


NAMES = {"paper_x1": "1x (published)", "x1": "1x", "x3": "3x seconds", "x5": "5x seconds", "cap200": "200 specs"}


def write_tables(summary):
    titles = {"real_original": "Real bugs, original set (7 instances)",
              "real_expansion": "Real bugs, expansion set (22 instances)",
              "real_pooled": "Real bugs, pooled (15 bugs, 14 fixed commits)", "mutants_all": "All 27 mutants"}
    out = ["# Random testing with more budget (PREREGISTRATION.md deviation 12)", "",
           f"Plan: {summary['plan']['reuse']} of the published 1x runs found a violation and are reused at every budget; "
           f"{summary['plan']['run']} were re-run to {TOP}x the matched seconds (and {CAP} specs on TVD); "
           f"{summary['plan']['skip']} fixed-commit runs with seeds 1000 and 2000 are not re-run. Fixed-commit columns "
           "use seed 0 at every budget, including 1x.", ""]
    for g, title in titles.items():
        by = summary["groups"][g]
        real = g.startswith("real")
        out += [f"## {title}", "",
                "| budget | detection | target-bug detection | detections | " +
                ("false alarms (seed 0) | real-bug flags on fixed (seed 0) | " if real else "") + "specs/run |",
                "|---|---|---|---|" + ("---|---|" if real else "") + "---|"]
        for lv, m in by.items():
            out.append(f"| {NAMES[lv]} | {pct(m.get('detection_rate'))} | {pct(m.get('target_detection_rate'))} | "
                       f"{m.get('detections')}/{m.get('buggy_runs')} | " +
                       (f"{m.get('false_alarms')}/{m.get('fixed_runs')} | {m.get('flagged_real_on_fixed')} | "
                        if real else "") + f"{m['specs_per_run']:.0f} |")
        out.append("")
    t = summary["groups"]["tvd"]
    out += ["## TVD (P1 and the TVD mutants), including the 200-spec cap", "",
            "| budget | P1 detections / 3 | P1 target | flags on P1's fixed commit (seed 0) | TVD mutant runs killed |",
            "|---|---|---|---|---|"]
    for lv, m in t.items():
        out.append(f"| {NAMES[lv]} | {m['P1_detections']} | {m['P1_target']} | {m['P1_fixed_flags']} | "
                   f"{m['mutant_detections']}/{m['mutant_runs']} |")
    out.append("")
    rows = summary["rows"]
    lvs = ["paper_x1", "x3", "x5", "cap200"]
    insts = list(dict.fromkeys(r["instance"] for r in rows["paper_x1"]))
    out += ["## Per instance", "", "Runs with a confirmed detection (buggy) or flag (fixed) / runs; @ the counterexample's "
            "spec index per seed (- = none); 'not target' = the counterexample also violates on the fixed commit.", "",
            "| instance | side | " + " | ".join(NAMES[lv] for lv in lvs) + " |", "|---|---|" + "---|" * len(lvs)]
    for inst in insts:
        cells = []
        for lv in lvs:
            rs = sorted([r for r in rows[lv] if r["instance"] == inst and (r["side"] == "buggy" or r["run_index"] == 0)],
                        key=lambda r: r["run_index"])
            if not rs:
                cells.append("")
                continue
            hit = [r for r in rs if r["outcome"] in ("detection", "possible_new_bug")]
            nt = sum(1 for r in hit if r.get("target") is False)
            idx = ",".join(str(r["spec_index"]) if r in hit else "-" for r in rs)
            cells.append(f"{len(hit)}/{len(rs)}" + (f" ({nt} not target)" if nt else "") + f" @{idx}")
        side = next(r["side"] for r in rows["paper_x1"] if r["instance"] == inst)
        out.append(f"| {inst} | {side} | " + " | ".join(cells) + " |")
    ck, tm = summary["check_x1"], summary["timing"]
    out += ["", f"Check: the 1x budget read off the re-run runs matches the published 1x run in {ck['agree']}/{ck['total']} "
            "runs (same verdict, same counterexample)."]
    out += [f"- {x['run']}: published {x['published']}, read off {x['read_off']}" for x in ck["disagree"]]
    if tm["median"]:
        out += ["", f"Timing: the same specs took {tm['median']:.2f}x the published runs' execution seconds (median over "
                f"{tm['runs']} runs; p10 {tm['p10']:.2f}, p90 {tm['p90']:.2f})."]
    op = summary["outside_protocol"]
    if op:
        out += ["", "Runs finished by the first pass (10x seconds and 200 specs, all seeds) that the plan does not use "
                "(not scored, not replayed):", ""]
        out += [f"- {x['run']}: {x['verdict']}" + (f" at spec {x['spec_index']} {x['violations']}" if x["spec_index"]
                                                    is not None else "") + f", {x['exec_seconds']} s" for x in op]
    s = "\n".join(out) + "\n"
    (OUT / "tables.md").write_text(s)
    return s


# ------------------------------------------------------------------------------------------------------------- p1

def tie_info(spec):
    """Exact ties p == q in rows the kernel does not ignore (P1's kernel returns -0.5*scale there instead of 0),
    with the inputs materialized exactly as the oracle materializes them. No kernel is run."""
    import torch
    from oracle import build_inputs
    b = build_inputs(spec, device="cpu")
    p, q = b.tensors["p"].detach().double(), b.tensors["q"].detach().double()
    keep = torch.ones(p.shape[0], dtype=torch.bool)
    lab = b.tensors.get("shift_labels")
    if lab is not None:
        keep = lab.reshape(-1) != b.kwargs.get("ignore_index", -100)
    tie = (p == q) & keep[:, None]
    n = int(tie.sum())
    if not n:
        return None
    BT, V = p.shape
    vals = sorted({float(x) for x in p[tie].unique()[:5]})
    route = ("V=1 (every element is 1.0 in both)" if V == 1 else
             "saturated softmax (top element rounds to exactly 1.0 in both)" if vals == [1.0] else
             "underflow (exact 0.0 in both)" if vals == [0.0] else
             "isolated equal value (low-temperature softmax over a large V; one element equal by chance)")
    return {"shape": [BT, V], "dtypes": [spec["tensors"]["p"]["dtype"], spec["tensors"]["q"]["dtype"]],
            "inits": [spec["tensors"]["p"]["init"], spec["tensors"]["q"]["init"]],
            "reduction": spec["kwargs"]["reduction"], "labels": lab is not None, "kept_rows": int(keep.sum()),
            "tied_elements": n, "tied_rows": int(tie.any(1).sum()), "tie_values": vals, "route": route}


def execute(commit, items):
    """Replay specs on one tree in a single process (baselines/replay_server.py): items = [(spec, checks)]."""
    env = {**os.environ, "KV_KERNEL": "tvd", "KV_TASK_DIR": str(ROOT / "benchmark" / "kernels" / "tvd"),
           "OMP_NUM_THREADS": "2", "TRITON_INTERPRET": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("PYTHONPATH", None)
    p = subprocess.run([str(ROOT / "scripts" / "harness" / "in_tree.sh"), commit, PY, "baselines/replay_server.py"],
                       input="".join(json.dumps({"spec": s, "checks": c}) + "\n" for s, c in items),
                       capture_output=True, text=True, cwd=ROOT, env=env)
    res = [json.loads(x[7:]) for x in p.stdout.splitlines() if x.startswith("RESULT ")]
    if len(res) != len(items):
        raise RuntimeError(f"replay server on {commit}: {len(res)}/{len(items)} results\n{p.stderr[-2000:]}")
    return res


def cmd_p1(a):
    import random
    from collections import Counter, defaultdict
    from oracle import PROPERTIES, sample
    no_compile = [p for p in PROPERTIES if p != "compile_matches_eager"]
    t0 = time.time()
    cands = []  # every tie candidate over all seeds: sampled and materialized, no kernel run
    for k in range(3):
        seed = 1000 * k
        rng = random.Random(seed)
        for n in range(a.scan):
            spec = sample("tvd", rng, seed + n)
            t = tie_info(spec)
            if t:
                checks = ["grad_compare"] + (PROPERTIES if n % 10 == 0 else no_compile)  # random testing's checks
                cands.append({"seed": seed, "k": k, "i": n, "spec": spec, "checks": checks, **t})
    t_scan = time.time() - t0
    items = [(c["spec"], c["checks"]) for c in cands]
    with cf.ThreadPoolExecutor(2) as ex:  # the candidates only, on both commits
        fb, ff = ex.submit(execute, P1_BUGGY.split("@")[1], items), ex.submit(execute, P1_FIXED.split("@")[1], items)
        rb, rf = fb.result(), ff.result()
    for c, x, y in zip(cands, rb, rf):
        c["violates_buggy"], c["violates_fixed"] = x["violations"], y["violations"]
        c["p1_detection"] = bool(x["violations"]) and not y["violations"]
    t_exec = time.time() - t0 - t_scan
    res = {"scan_per_seed": a.scan, "candidates": len(cands), "scan_seconds": round(t_scan, 1),
           "execute_seconds": round(t_exec, 1), "seeds": {}, "routes": {}}
    lines = ["# P1 (TVD gradient at exact ties): where random testing produces the tie", "",
             f"Each seed's first {a.scan} specs were sampled and materialized without running the kernel "
             f"({t_scan:.0f} s); the {len(cands)} specs with an exact tie in a row that is not ignored were executed "
             f"on {P1_BUGGY} and {P1_FIXED} with random testing's checks ({t_exec:.0f} s). The fix changes only the "
             "gradient at tied elements, so a spec without a tie gives the same result on both commits.", ""]
    for k in range(3):
        seed = 1000 * k
        cs = [c for c in cands if c["seed"] == seed]
        det = [c for c in cs if c["p1_detection"]]
        nv1 = next((c for c in cs if c["shape"][1] > 1), None)
        lrun = long_run_p1(k)
        res["seeds"][seed] = {"candidates": len(cs), "detections": len(det),
                              "first_candidate": strip(cs[0]) if cs else None,
                              "first_detection": strip(det[0]) if det else None,
                              "candidates_in_first_200": [strip(c) for c in cs if c["i"] < CAP],
                              "first_candidate_V_gt_1": strip(nv1) if nv1 else None, "long_run": lrun}
        fd = det[0] if det else None
        lines += [f"## Seed {seed} (full-agent run {k}; matched budget {lrun.get('matched_seconds')} s)", ""]
        if fd:
            lines.append(f"- First tie that violates on {P1_BUGGY} and passes on {P1_FIXED}: spec {fd['i']}, shape "
                         f"{fd['shape']} (V = {fd['shape'][1]}), dtypes {fd['dtypes']}, reduction {fd['reduction']}, "
                         f"{fd['tied_elements']} tied elements in {fd['tied_rows']} of {fd['kept_rows']} kept rows; "
                         f"violation {fd['violates_buggy']}.")
        w200 = [c for c in cs if c["i"] < CAP]
        lines.append(f"- Ties in the first {CAP} specs: " + (", ".join(
            f"{c['i']} {c['shape']}{'' if c['p1_detection'] else ' (no violation)'}" for c in w200) or "none") +
            f"; all with V = 1: {all(c['shape'][1] == 1 for c in w200)}.")
        if lrun.get("counterexample_index") is not None:
            lines.append(f"- Random testing on {P1_BUGGY} (every spec executed): first violation at spec "
                         f"{lrun['counterexample_index']} after {lrun['seconds_through_counterexample']:.1f} s = "
                         f"{lrun['multiple_of_matched']:.1f}x the matched budget; found at "
                         f"{', '.join(NAMES[lv] for lv, v in lrun['found_at'].items() if v) or 'none of the budgets'}.")
        elif lrun.get("verdict"):
            lines.append(f"- Random testing on {P1_BUGGY}: {lrun['verdict']} in {lrun['specs_run']} specs.")
        lines += [f"- First tie with V > 1: " + (f"spec {nv1['i']}, shape {nv1['shape']}, dtypes {nv1['dtypes']}, "
                                                 f"{nv1['route']}; violates on {P1_BUGGY}: {bool(nv1['violates_buggy'])}"
                                                 f", on {P1_FIXED}: {bool(nv1['violates_fixed'])}." if nv1 else "none."),
                  ""]
    by = defaultdict(list)
    for c in cands:
        by[c["route"]].append(c)
    lines += [f"## All {len(cands)} tie candidates in {3 * a.scan} sampled specs, by route", "",
              "| route | candidates | violate on buggy, pass on fixed | V values | dtypes (p/q) |", "|---|---|---|---|---|"]
    for route, cs in sorted(by.items(), key=lambda kv: -len(kv[1])):
        vs = Counter(c["shape"][1] for c in cs)
        res["routes"][route] = {"candidates": len(cs), "p1_detections": sum(c["p1_detection"] for c in cs),
                                "violate_fixed": sum(bool(c["violates_fixed"]) for c in cs),
                                "V": dict(vs.most_common(6)), "dtypes": dict(Counter("/".join(c["dtypes"]) for c in cs))}
        lines.append(f"| {route} | {len(cs)} | {res['routes'][route]['p1_detections']} | "
                     f"{', '.join(map(str, sorted(vs)[:6]))}{' ...' if len(vs) > 6 else ''} | "
                     f"{', '.join(f'{k} {v}' for k, v in res['routes'][route]['dtypes'].items())} |")
    nod = [c for c in cands if not c["p1_detection"]]
    if nod:
        lines += ["", f"Tie candidates without a P1 detection: {len(nod)} (" + "; ".join(
            f"seed {c['seed']} spec {c['i']} {c['shape']} {c['reduction']}: buggy {c['violates_buggy']}, fixed "
            f"{c['violates_fixed']}" for c in nod[:8]) + (" ..." if len(nod) > 8 else "") + ")"]
    res["candidates_detail"] = [strip(c) for c in cands]
    (OUT / "p1_ties.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    (OUT / "p1.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def strip(c):
    return {k: v for k, v in c.items() if k not in ("spec", "checks")}


def long_run_p1(k):
    """Where random testing (every spec executed) stopped on P1's buggy commit, and the budgets that reach it."""
    j = next((j for j in jobs() if j[1] == P1_BUGGY and j[2] == k), None)
    if j is None:
        return {}
    d, inst, k, b, basec, plan = j
    r, ents, found, covered = entries_of(d, inst, k, b)
    out = {"matched_seconds": b}
    if r is None or not covered:
        return out
    out.update({"verdict": r["verdict"], "specs_run": len(ents)})
    if found is not None:
        at = ents[found]["used"]
        out.update({"counterexample_index": found, "seconds_through_counterexample": at, "multiple_of_matched": at / b,
                    "violations": r["counterexample"]["violations"],
                    "found_at": {lv: read_off(ents, found, (m * b if m else None), c)[0] == "bug"
                                 for lv, (m, c) in LEVELS.items()}})
    return out


def cmd_tex(a):
    """report/tables/random_budget.tex from summary.json (the report directory is local, not in the repository)."""
    s = json.loads((OUT / "summary.json").read_text())
    rows, G = s["rows"], groups()

    def cnt(lv, insts):
        rs = [r for r in rows[lv] if r["instance"] in insts and r["side"] == "buggy"]
        det = sum(r["outcome"] == "detection" for r in rs)
        tgt = sum(r["outcome"] == "detection" and r.get("target", True) for r in rs)
        return det, tgt, len(rs)

    def fixed(lv):
        rs = [r for r in rows[lv] if r["instance"] in G["real_pooled"] and r["side"] == "fixed" and r["run_index"] == 0]
        return sum(r["outcome"] == "false_alarm" for r in rs), sum(r["outcome"] == "possible_new_bug" for r in rs)

    names = {"paper_x1": "$1\\times$ (published)", "x3": "$3\\times$ seconds", "x5": "$5\\times$ seconds",
             "cap200": "200 specs (TVD)"}
    lines = ["\\begin{tabular}{lcccccc}", "\\toprule",
             "Budget & Original real & Expansion real & Pooled real & False alarms / flags & Mutants & P1 \\\\",
             " & det.\\ (target) & det.\\ (target) & det.\\ (target) & (14 fixed, seed 0) & (27) & (3 runs) \\\\",
             "\\midrule"]
    for lv in ("paper_x1", "x3", "x5"):
        cells = []
        for g in ("real_original", "real_expansion", "real_pooled"):
            d, t, n = cnt(lv, G[g])
            cells.append(f"{d}/{n} ({t})")
        fa, fl = fixed(lv)
        md, mt, mn = cnt(lv, G["mutants_all"])
        p1 = cnt(lv, [P1_BUGGY])[0]
        lines.append(f"{names[lv]} & " + " & ".join(cells) + f" & {fa} / {fl} & {md}/{mn} & {p1}/3 \\\\")
    lines.append(f"{names['cap200']} & & & & & & {cnt('cap200', [P1_BUGGY])[0]}/3 \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    f = ROOT / "report" / "tables" / "random_budget.tex"
    if f.parent.exists():
        f.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--workers", type=int, default=8)
    sub.add_parser("score")
    sub.add_parser("tex")
    p = sub.add_parser("p1")
    p.add_argument("--scan", type=int, default=20000, help="specs sampled per seed")
    a = ap.parse_args()
    {"run": cmd_run, "score": cmd_score, "p1": cmd_p1, "tex": cmd_tex}[a.cmd](a)


if __name__ == "__main__":
    main()
