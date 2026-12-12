"""Claude Code condition (PREREGISTRATION.md deviation 15) next to the published agents on the same commits.

    python scripts/summarize_claude_code.py      # -> results/claude_code/{tables.md,summary.json},
                                                 #    report/tables/{cc_main,cc_perinst}.tex

Rows come from scripts/summarize_final.py's per_instance_rows, so outcome, localization and the target-bug rule (a
detection whose counterexample also violates on the fixed commit is the co-resident bug) are the published ones. The
commits are the 29 CPU-runnable real-bug commits. Every method is compared on the (commit, run index) pairs that Claude
Code ran, so a batch stopped at the credit floor compares like with like.
"""

import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import scripts.summarize_final as sf  # noqa: E402

METHODS = ["no_z3", "full", "claude_code"]
NAME = {"no_z3": "Agent w/o Z3 (published)", "full": "Full agent (published)", "claude_code": "Claude Code"}
OUT = ROOT / "results" / "claude_code"


def rate(rows, keys_by_k, pred):
    """Mean and range over run indices of pred's rate on the buggy instances run at that index."""
    vals = []
    for k, ks in sorted(keys_by_k.items()):
        rk = [r for r in rows if (r["instance"], r["run_index"]) in ks]
        if ks:
            vals.append(sum(pred(r) for r in rk) / len(ks))
    return sf.mean_range(vals)


def harness_events(rec):
    """Claude Code behaviour read off one run's trace: Bash commands its 120 s Bash timeout moved to the background,
    tool calls Claude Code itself rejected before they ran (they never reach the budget hook, so they are not counted),
    and wall-clock seconds."""
    t = json.loads((ROOT / rec["trace"]).read_text())
    hooked = {c.get("id") for c in t.get("hook_calls", [])}
    uses, results = {}, {}
    for inv in t["invocations"]:
        for e in inv["events"]:
            m = e["event"].get("message")
            if isinstance(m, dict) and isinstance(m.get("content"), list):
                for b in m["content"]:
                    if b.get("type") == "tool_use":
                        uses[b["id"]] = b
                    elif b.get("type") == "tool_result":
                        c = b.get("content")
                        results[b.get("tool_use_id")] = c if isinstance(c, str) else json.dumps(c)
    out = Counter(tool_use=len(uses))
    for i, b in uses.items():
        out[f"tool:{b['name']}"] += 1
        res = results.get(i) or ""
        if "moved to the background" in res:
            out["backgrounded"] += 1
        if i not in hooked:
            out["rejected_unavailable_tool" if "No such tool available" in res else
               "rejected_sleep_poll" if res.startswith("<tool_use_error>Blocked: sleep") else "rejected_other"] += 1
    return out


def latex(agg, rows, insts):
    """report/tables/cc_main.tex (aggregate) and cc_perinst.tex (per commit, the report's cell format). The report
    directory is local, not in the repository: skipped when it is absent."""
    tex = ROOT / "report" / "tables"
    if not tex.exists():
        return
    pct = lambda d: f"{100 * d['mean']:.0f}\\%" + ("" if d["min"] == d["max"] else  # noqa: E731
                                                  f" [{100 * d['min']:.0f}--{100 * d['max']:.0f}]")
    name = {"no_z3": "Agent without Z3", "full": "Full agent", "claude_code": "Claude Code"}
    L = ["\\begin{tabular}{@{}lcccccccc@{}}\\toprule",
         "Method & Detection & Target & Localized & FA / flags & Inconcl. & \\$/run & Exec-s & Tool calls\\\\\\midrule"]
    for m in METHODS:
        a = agg[m]
        L.append(f"{name[m]} & {a['detections']}/{a['buggy_runs']}, {pct(a['detection_rate'])} & "
                 f"{a['target_detections']}, {pct(a['target_rate'])} & {a['localized']} & "
                 f"{a['false_alarms']} / {a['flags']} & {a['inconclusive_fixed']} & {a['cost_per_run']:.3f} & "
                 f"{a['exec_seconds_per_run']:.0f} & {a['tool_calls_per_run']:.1f}\\\\")
    L.append("\\bottomrule\n\\end{tabular}")
    (tex / "cc_main.tex").write_text("\n".join(L) + "\n")

    def cell(rs, side):
        if side == "buggy":
            d = sum(r["outcome"] == "detection" for r in rs)
            t = sum(r["outcome"] == "detection" and r.get("target", True) for r in rs)
            loc = sum(bool(r.get("localized")) for r in rs)
            return f"{d}/{len(rs)}" + (f" ({t}$^\\dagger$)" if t < d else "") + (f", L{loc}" if d else "")
        c = Counter(r["outcome"] for r in rs)
        parts = [f"{c['correct_no_bug']}/{len(rs)} ok"]
        parts += [f"{k}{c[o]}" for k, o in (("F", "possible_new_bug"), ("FA", "false_alarm"), ("I", "inconclusive"))
                  if c[o]]
        return ", ".join(parts)
    L = ["\\begin{tabular}{@{}llllccc@{}}\\toprule",
         "Pair & Instance & Class & Side & No-Z3 & Full & Claude Code\\\\\\midrule"]
    for i in insts:
        rs = [r for r in rows if r["instance"] == i]
        if not rs:
            continue
        side = rs[0]["side"]
        cells = [cell(sorted((r for r in rs if r["method"] == m), key=lambda r: r["run_index"]), side) for m in METHODS]
        kernel, commit = i.split("@")
        pid = sf.side_info(commit, kernel)[0]["pair_id"].split("_")[0]
        L.append(f"{pid} & \\texttt{{{i.replace('_', chr(92) + '_')}}} & {rs[0]['class']} & {side} & " + " & ".join(cells) + "\\\\")
    L.append("\\bottomrule\n\\end{tabular}")
    (tex / "cc_perinst.tex").write_text("\n".join(L) + "\n")


MUT_METHODS = ["no_z3", "full", "static", "claude_code"]
NAME_MUT = NAME | {"static": "Static review (published)"}
# what OpenRouter answers when the key's limit or credits run out (PREREGISTRATION.md deviation 15, mutant bullet)
CREDIT_ERRORS = ("key limit exceeded", "requires more credits", "insufficient credits", "payment required")


def credit_error(rec) -> bool:
    return any(p in (ROOT / rec["trace"]).read_text().lower() for p in CREDIT_ERRORS)


def mutants(_usage):
    """Claude Code on the 27 mutants (deviation 15, mutant bullet) next to the published mutant runs on the same
    (mutant, run index) pairs; run index 0 is the preregistered comparison, every round that ran in addition."""
    f = OUT / "mutants" / "runs.jsonl"
    cc = sf.load_runs(f, "cc-mutants") if f.exists() else []
    if not cc:  # batch still running: read the per-run parts
        cc = [json.loads(l) for p in sorted((OUT / "mutants" / "runs_parts").glob("*.jsonl"))
              for l in p.read_text().splitlines() if l.strip()]
    if not cc:
        return {}
    for r in cc:
        if "unfinished_sessions" not in r["usage"]:
            r["usage_logged"] = r["usage"]
            r["usage"] = _usage(json.loads((ROOT / r["trace"]).read_text())["invocations"], None)
    credit = sorted(f"{r['instance_id']} run {r['run_index']}" for r in cc if credit_error(r))
    cc = [r for r in cc if not credit_error(r)]
    muts = [i["instance_id"] for i in json.loads((ROOT / "benchmark" / "mutants.json").read_text())["instances"]]
    pub = sf.load_runs(ROOT / "results" / "final_mutants" / "runs.jsonl", "final-mutants") + \
        sf.load_runs(ROOT / "results" / "expansion_mutants" / "runs.jsonl", "expansion_mutants")
    sf.LLM = MUT_METHODS
    rows = [r for r in sf.per_instance_rows(muts, [r for r in pub if r["condition"] in MUT_METHODS] + cc,
                                            OUT / "_no_random_runs", {}, False) if r["method"] in MUT_METHODS]
    keys = {(r["instance"], r["run_index"]) for r in rows if r["method"] == "claude_code"}
    rows = [r for r in rows if (r["instance"], r["run_index"]) in keys]
    by = {(r["method"], r["instance"], r["run_index"]): r for r in rows}
    det = lambda r: r["outcome"] == "detection"  # noqa: E731

    def scope(ks):
        agg = {}
        for m in MUT_METHODS:
            rs = [by[(m,) + k] for k in ks if (m,) + k in by]
            agg[m] = {"runs": len(rs), "detections": sum(map(det, rs)),
                      "localized": sum(bool(r.get("localized")) for r in rs),
                      "outcomes": dict(sorted(Counter(r["outcome"] for r in rs).items())),
                      "cost_per_run": statistics.mean([r.get("cost") or 0 for r in rs]) if rs else 0,
                      "cost_total": sum(r.get("cost") or 0 for r in rs),
                      "wall_per_run": statistics.mean([r["wall"] for r in rs]) if rs else 0,
                      "exec_seconds_per_run": statistics.mean([r.get("gpu_seconds") or 0 for r in rs]) if rs else 0,
                      "tool_calls_per_run": statistics.mean([r["tool_calls"] for r in rs]) if rs else 0}
        paired = {}
        for m in ("no_z3", "full", "static"):
            c = Counter()
            for k in ks:
                a, b = by.get(("claude_code",) + k), by.get((m,) + k)
                if a and b:
                    c["both" if det(a) and det(b) else "only_claude_code" if det(a) else
                      f"only_{m}" if det(b) else "neither"] += 1
            paired[f"vs_{m}"] = dict(sorted(c.items()))
        return {"n": len(ks), "aggregate": agg, "paired": paired}

    scopes = {"run index 0": scope(sorted(k for k in keys if k[1] == 0))}
    if any(k[1] > 0 for k in keys):
        scopes["all rounds"] = scope(sorted(keys))
    per = []
    for i in muts:
        if not any(k[0] == i for k in keys):
            continue
        d = {"instance": i, "kernel": i.split("@")[0]}
        for m in MUT_METHODS:
            rs = sorted((r for r in rows if r["method"] == m and r["instance"] == i), key=lambda r: r["run_index"])
            d[m] = f"{sum(map(det, rs))}/{len(rs)}" + (f", L{sum(bool(r.get('localized')) for r in rs)}"
                                                      if any(map(det, rs)) else "")
        per.append(d)
    ccr = [r for r in cc if (r["instance_id"], r["run_index"]) in keys]
    ev = {(r["instance_id"], r["run_index"]): harness_events(r) for r in ccr}
    diag = {"audit_flagged": sum(bool(r["audit"]["flagged"]) for r in ccr),
            "outside_refs": sum(r["audit"]["outside_refs"] for r in ccr),
            "stop_reasons": dict(sorted(Counter(r["stop_reason"] or "verdict" for r in ccr).items())),
            "verdicts": dict(sorted(Counter(r["verdict"].get("verdict") for r in ccr).items())),
            "estimated_cost_total": sum(r["usage"]["cost_usd"] or 0 for r in ccr),
            "key_delta_total": sum(r["usage"].get("cost_usd_key_delta") or 0 for r in ccr),
            "key_delta_runs": sum(r["usage"].get("cost_usd_key_delta") is not None for r in ccr),
            "unfinished_sessions": sum(r["usage"].get("unfinished_sessions") or 0 for r in ccr),
            "runs_with_backgrounded_command": sum(1 for c in ev.values() if c["backgrounded"]),
            "misses": {f"{r['instance_id']} run {r['run_index']}": {
                "verdict": r["verdict"].get("verdict"), "stop": r["stop_reason"] or "verdict",
                "outcome": by[("claude_code", r["instance_id"], r["run_index"])]["outcome"]}
                for r in ccr if not det(by[("claude_code", r["instance_id"], r["run_index"])])}}
    mutex_latex(scopes, per)
    f402 = OUT / "mutants" / "runs_402.jsonl"  # first attempt's refused runs (re-run with the output cap)
    diag["first_attempt_402_runs"] = sum(1 for l in f402.read_text().splitlines() if l.strip()) if f402.exists() else 0
    diag["output_cap"] = dict(Counter(str(r.get("max_output_tokens")) for r in ccr))
    return {"runs_per_round": dict(sorted(Counter(k for _, k in keys).items())), "credit_error_runs": credit,
            "scopes": scopes, "per_instance": per, "claude_code": diag}


def mutex_latex(scopes, per):
    """report/tables/cc_mutants.tex: the mutant comparison, one block per scope."""
    name = {"no_z3": "Agent without Z3", "full": "Full agent", "static": "Static review", "claude_code": "Claude Code"}
    L = ["\\begin{tabular}{@{}llcccccc@{}}\\toprule",
         "Pairs & Method & Detected & Localized & Unconfirmed claim & \\$/run & Exec-s & Tool calls\\\\\\midrule"]
    for si, (s, d) in enumerate(scopes.items()):
        if si:
            L.append("\\midrule")
        label = f"{s[0].upper()}{s[1:]} ({d['n']})"
        for j, m in enumerate(MUT_METHODS):
            a = d["aggregate"][m]
            L.append(f"{label if j == 0 else ''} & {name[m]} & {a['detections']}/{a['runs']} & "
                     f"{a['localized']} & {a['outcomes'].get('miss_unconfirmed_claim', 0)} & {a['cost_per_run']:.3f} & "
                     f"{a['exec_seconds_per_run']:.0f} & {a['tool_calls_per_run']:.1f}\\\\")
    L.append("\\bottomrule\n\\end{tabular}")
    if (ROOT / "report" / "tables").exists():  # local report directory, not in the repository
        (ROOT / "report" / "tables" / "cc_mutants.tex").write_text("\n".join(L) + "\n")


def main():
    insts = [i["instance_id"] for i in json.loads((ROOT / "benchmark" / "instances.json").read_text())["instances"]
             if i["instance_id"] not in sf.GPU_ONLY]
    pub = sf.load_runs(ROOT / "results" / "final" / "runs.jsonl", "final") + \
        sf.load_runs(ROOT / "results" / "expansion" / "runs.jsonl", "expansion")
    cc = sf.load_runs(OUT / "runs.jsonl", "claude_code")
    if not cc:  # batch still running: read the per-run parts
        cc = [json.loads(l) for f in sorted((OUT / "runs_parts").glob("*.jsonl")) for l in f.read_text().splitlines()
              if l.strip()]
    # runs logged before agent/claude_code.py priced unfinished sessions (killed at the deadline, no result event, so
    # logged at $0): usage is re-derived from the trace with the current _usage; the logged usage is kept alongside
    from agent.claude_code import _usage
    for r in cc:
        if "unfinished_sessions" not in r["usage"]:
            r["usage_logged"] = r["usage"]
            r["usage"] = _usage(json.loads((ROOT / r["trace"]).read_text())["invocations"], None)
    runs = [r for r in pub if r["condition"] in ("no_z3", "full")] + cc
    cache_f = OUT / "target_replay.json"
    cache = {}
    for f in (ROOT / "results" / "final" / "target_replay.json", ROOT / "results" / "expansion" / "target_replay.json",
              cache_f):
        if f.exists():
            cache.update(json.loads(f.read_text()))
    sf.LLM = METHODS  # per_instance_rows builds rows for these conditions
    rows = [r for r in sf.per_instance_rows(insts, runs, OUT / "_no_random_runs", cache, True) if r["method"] in METHODS]
    cache_f.write_text(json.dumps(cache, indent=1) + "\n")
    keys = {(r["instance"], r["run_index"]) for r in rows if r["method"] == "claude_code"}
    rows = [r for r in rows if (r["instance"], r["run_index"]) in keys]
    side = {r["instance"]: r["side"] for r in rows}
    buggy_by_k, fixed_n = defaultdict(set), 0
    for i, k in keys:
        if side[i] == "buggy":
            buggy_by_k[k].add((i, k))
        else:
            fixed_n += 1
    rounds = Counter(k for _, k in keys)

    agg = {}
    for m in METHODS:
        rs = [r for r in rows if r["method"] == m]
        rb, rf = [r for r in rs if r["side"] == "buggy"], [r for r in rs if r["side"] == "fixed"]
        agg[m] = {
            "runs": len(rs), "buggy_runs": len(rb), "fixed_runs": len(rf),
            "detections": sum(r["outcome"] == "detection" for r in rb),
            "target_detections": sum(r["outcome"] == "detection" and r.get("target", True) for r in rb),
            "localized": sum(bool(r.get("localized")) for r in rb),
            "detection_rate": rate(rb, buggy_by_k, lambda r: r["outcome"] == "detection"),
            "target_rate": rate(rb, buggy_by_k, lambda r: r["outcome"] == "detection" and r.get("target", True)),
            "localization_rate": rate(rb, buggy_by_k, lambda r: bool(r.get("localized"))),
            "buggy_outcomes": dict(sorted(Counter(r["outcome"] for r in rb).items())),
            "false_alarms": sum(r["outcome"] == "false_alarm" for r in rf),
            "flags": sum(r["outcome"] == "possible_new_bug" for r in rf),
            "inconclusive_fixed": sum(r["outcome"] == "inconclusive" for r in rf),
            "correct_no_bug": sum(r["outcome"] == "correct_no_bug" for r in rf),
            "proofs": sum(r.get("proof") == "proof" for r in rs),
            "cost_per_run": statistics.mean([r.get("cost") or 0 for r in rs]) if rs else None,
            "cost_total": sum(r.get("cost") or 0 for r in rs),
            "wall_per_run": statistics.mean([r["wall"] for r in rs]) if rs else None,
            "exec_seconds_per_run": statistics.mean([r.get("gpu_seconds") or 0 for r in rs]) if rs else None,
            "tool_calls_per_run": statistics.mean([r["tool_calls"] for r in rs]) if rs else None,
        }

    # paired, per (buggy commit, run index): Claude Code vs each published agent
    by = {(r["method"], r["instance"], r["run_index"]): r for r in rows}
    paired = {}
    for m in ("no_z3", "full"):
        for what, pred in (("detection", lambda r: r["outcome"] == "detection"),
                           ("target", lambda r: r["outcome"] == "detection" and r.get("target", True))):
            c = Counter()
            for k in (k for ks in buggy_by_k.values() for k in ks):
                a, b = by.get(("claude_code",) + k), by.get((m,) + k)
                if a and b:
                    c[("both" if pred(a) and pred(b) else "only_claude_code" if pred(a) else
                       f"only_{m}" if pred(b) else "neither")] += 1
            paired[f"{what}_vs_{m}"] = dict(sorted(c.items()))

    # per instance
    per = []
    for i in insts:
        if not any(r["instance"] == i for r in rows):
            continue
        d = {"instance": i, "side": side.get(i)}
        for m in METHODS:
            rs = sorted((r for r in rows if r["method"] == m and r["instance"] == i), key=lambda r: r["run_index"])
            if side.get(i) == "buggy":
                d[m] = f"{sum(r['outcome'] == 'detection' for r in rs)}/{len(rs)}" + \
                    (f" (target {sum(r['outcome'] == 'detection' and r.get('target', True) for r in rs)})" if rs else "")
            else:
                d[m] = ", ".join(f"{v} {k.replace('correct_no_bug', 'ok').replace('possible_new_bug', 'flag')}"
                                 for k, v in Counter(r["outcome"] for r in rs).items())
        per.append(d)

    # Claude Code diagnostics
    ccr = [r for r in cc if (r["instance_id"], r["run_index"]) in keys]
    diag = {"audit_flagged": sum(bool(r["audit"]["flagged"]) for r in ccr),
            "outside_refs": sum(r["audit"]["outside_refs"] for r in ccr),
            "denied_tool_calls": sum(r["denied_tool_calls"] for r in ccr), "nudges": sum(r["nudges"] for r in ccr),
            "stop_reasons": dict(sorted(Counter(r["stop_reason"] or "verdict" for r in ccr).items())),
            "verdicts": dict(sorted(Counter(r["verdict"].get("verdict") for r in ccr).items())),
            "forced_verdicts": sum(bool(r["verdict"].get("forced")) for r in ccr),
            "thinking_tokens_per_run": statistics.mean([r["usage"].get("reasoning_tokens") or 0 for r in ccr]) if ccr else None,
            "providers": sorted({p for r in ccr for p in r["usage"].get("providers") or []}),
            # Anthropic-style ids ("msg_01...") vs Vertex/Bedrock-tagged ones; the full ids are in the traces.
            "message_ids": dict(sorted(Counter(("vrtx" if "vrtx" in p else "bdrk" if "bdrk" in p else "msg_01")
                                        for r in ccr for p in r["usage"].get("message_id_prefixes") or []).items()))}
    ev = {(r["instance_id"], r["run_index"]): harness_events(r) for r in ccr}
    tot = sum(ev.values(), Counter())
    out_by = {(r["instance"], r["run_index"]): r for r in rows if r["method"] == "claude_code"}
    bg = {k for k, c in ev.items() if c["backgrounded"]}
    diag.update({
        "estimated_cost_total": sum(r["usage"]["cost_usd"] or 0 for r in ccr),
        "estimated_cost_total_as_logged": sum((r.get("usage_logged") or r["usage"])["cost_usd"] or 0 for r in ccr),
        "unfinished_sessions": sum(r["usage"].get("unfinished_sessions") or 0 for r in ccr),
        "unfinished_cost_total": sum(r["usage"].get("unfinished_cost_usd") or 0 for r in ccr),
        # the key's remaining limit (agent.llm.key_limit_remaining) read just before and just after the batch, with
        # nothing else using the key in between (per-run key deltas are off when runs are parallel)
        "key_delta_batch": round(20.40 - 11.87, 2),
        "tool_use_blocks": dict(sorted(tot.items())),
        "runs_with_backgrounded_command": len(bg),
        "outcomes_with_backgrounded_command": dict(sorted(Counter(out_by[k]["outcome"] for k in bg if k in out_by).items())),
        "outcomes_without_backgrounded_command": dict(sorted(Counter(out_by[k]["outcome"] for k in ev if k not in bg and k in out_by).items())),
        "timeouts": sorted(f"{r['instance_id']} run {r['run_index']}" for r in ccr
                           if (r["stop_reason"] or "").startswith("wall-clock")),
        "timeouts_with_backgrounded_command": sum(1 for r in ccr if (r["stop_reason"] or "").startswith("wall-clock")
                                                  and (r["instance_id"], r["run_index"]) in bg)})
    # median search effort behind no-bug verdicts, per side (the misses are no-bug verdicts on buggy commits)
    effort = {}
    for m in METHODS:
        for sd in ("buggy", "fixed"):
            nb = [r for r in rows if r["method"] == m and r["side"] == sd and r.get("verdict") == "no_bug"]
            if nb:
                effort[f"{m}:{sd}"] = {"n": len(nb), "median_wall": statistics.median(r["wall"] for r in nb),
                                       "median_exec": statistics.median(r.get("gpu_seconds") or 0 for r in nb),
                                       "median_tool_calls": statistics.median(r["tool_calls"] for r in nb)}
    diag["no_bug_effort"] = effort

    # wall-clock sensitivity (deviation 15): the timed-out pairs re-run once with 20 minutes (fresh samples, not
    # continuations); reported next to the batch, which is not changed
    wf = OUT / "wallclock" / "runs.jsonl"
    wall = []
    if wf.exists():
        for l in wf.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                wall.append({"instance": r["instance_id"], "run_index": r["run_index"], "outcome": r["score"]["outcome"],
                             "verdict": r["verdict"].get("verdict"), "stop_reason": r["stop_reason"],
                             "wall_seconds": r["wall_seconds"], "tool_calls": r["tool_calls"],
                             "cost": r["usage"]["cost_usd"],
                             "backgrounded": harness_events(r)["backgrounded"]})
    diag["wallclock_sensitivity"] = wall
    mut = mutants(_usage)
    summary = {"runs_per_round": dict(sorted(rounds.items())), "buggy_keys": sum(len(v) for v in buggy_by_k.values()),
               "fixed_keys": fixed_n, "aggregate": agg, "paired": paired, "per_instance": per, "claude_code": diag,
               "mutants": mut}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    latex(agg, rows, insts)

    def mr(d):
        return "–" if not d else f"{100 * d['mean']:.0f}% [{100 * d['min']:.0f}–{100 * d['max']:.0f}]"
    L = ["# Claude Code vs the published agents (PREREGISTRATION.md deviation 15)", "",
         f"Runs per round (run index: commits): {dict(sorted(rounds.items()))}. Every method on the same "
         f"{summary['buggy_keys']} buggy and {fixed_n} fixed (commit, run index) pairs.", "",
         "| Method | Detected | Target | Localized | Detection rate | Target rate | False alarms / flags (fixed) | "
         "Inconclusive (fixed) | $/run | Wall s/run | Exec s/run | Tool calls/run |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in METHODS:
        a = agg[m]
        L.append(f"| {NAME[m]} | {a['detections']}/{a['buggy_runs']} | {a['target_detections']} | {a['localized']} | "
                 f"{mr(a['detection_rate'])} | {mr(a['target_rate'])} | {a['false_alarms']} / {a['flags']} | "
                 f"{a['inconclusive_fixed']} | {a['cost_per_run']:.3f} | {a['wall_per_run']:.0f} | "
                 f"{a['exec_seconds_per_run']:.0f} | {a['tool_calls_per_run']:.1f} |")
    L += ["", "Buggy-run outcomes: " + "; ".join(f"{NAME[m]}: {agg[m]['buggy_outcomes']}" for m in METHODS), "",
          "Paired by (buggy commit, run index): " + "; ".join(f"{k}: {v}" for k, v in paired.items()), "",
          "| Instance | Side | " + " | ".join(NAME[m] for m in METHODS) + " |", "|---|---|" + "---|" * len(METHODS)]
    for d in per:
        L.append(f"| {d['instance']} | {d['side']} | " + " | ".join(d[m] for m in METHODS) + " |")
    if wall:
        L += ["", "Wall-clock sensitivity: the timed-out (commit, run index) pairs re-run once with 20 minutes "
              "(fresh samples, not continuations):", "",
              "| Instance | Run | Outcome | Stop | Wall s | Tool calls | Backgrounded | $ |", "|---|---|---|---|---|---|---|---|"]
        for w in sorted(wall, key=lambda w: w["instance"]):
            L.append(f"| {w['instance']} | {w['run_index']} | {w['outcome']} | {w['stop_reason'] or 'verdict'} | "
                     f"{w['wall_seconds']:.0f} | {w['tool_calls']} | {w['backgrounded']} | {w['cost']:.3f} |")
    if mut:
        L += ["", "Mutants (deviation 15, mutant bullet): every method on the same (mutant, run index) pairs. "
              f"Pairs per run index: {mut['runs_per_round']}; not scored (the key ran out): {mut['credit_error_runs']}.", ""]
        for scope, d in mut["scopes"].items():
            L += [f"{scope} ({d['n']} pairs):", "",
                  "| Method | Detected | Localized | Outcomes | $/run | Wall s/run | Exec s/run | Tool calls/run |",
                  "|---|---|---|---|---|---|---|---|"]
            for m in MUT_METHODS:
                a = d["aggregate"][m]
                L.append(f"| {NAME_MUT[m]} | {a['detections']}/{a['runs']} | {a['localized']} | {a['outcomes']} | "
                         f"{a['cost_per_run']:.3f} | {a['wall_per_run']:.0f} | {a['exec_seconds_per_run']:.0f} | "
                         f"{a['tool_calls_per_run']:.1f} |")
            L += ["", "Paired (detection): " + "; ".join(f"{k}: {v}" for k, v in d["paired"].items()), ""]
        L += ["| Mutant | Kernel | " + " | ".join(NAME_MUT[m] for m in MUT_METHODS) + " |",
              "|---|---|" + "---|" * len(MUT_METHODS)]
        for p in mut["per_instance"]:
            L.append(f"| {p['instance']} | {p['kernel']} | " + " | ".join(p[m] for m in MUT_METHODS) + " |")
        L += ["", "Claude Code on mutants (diagnostics):", "", "```json", json.dumps(mut["claude_code"], indent=1), "```"]
    L += ["", "Claude Code diagnostics (real-bug batch; isolation audit, stop reasons, cost, harness events, effort behind "
          "no-bug verdicts, wall-clock re-runs):", "", "```json", json.dumps(diag, indent=1, default=str), "```"]
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
