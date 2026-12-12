"""Summarize the multi-claim conditions (PREREGISTRATION.md deviation 14): full_multi and static_multi, up to 3 distinct
bug claims per run, 3 runs on each of the 15 buggy and 14 fixed CPU-runnable real-bug commits.

Inputs   results/multi/runs.jsonl (scored by agent/score.py:score_multi), results/combined/summary.json (published
         single-claim runs, for comparison)
Outputs  results/multi/summary.json, results/multi/tables.md

Run-level metrics (every claim is replayed with the trusted oracle, exactly like a single claim):
  detection         buggy run with at least one claim that replays
  target detection  buggy run with at least one replaying claim that does not also violate on the fixed commit
  false alarm       fixed run with at least one claim that does not replay
  flag              fixed run with at least one claim that replays (a real bug present on the fixed commit)
  first claim only  the same metrics from claim 1 alone (the single-claim scoring of the same runs)
Claim-level: claims per run, replaying / unconfirmed claims.

Sensitivity (not preregistered): a field-level target rule, under which a replaying claim on a buggy commit is a target
hit if some violation or compared field (output, a gradient) that fails on the buggy commit passes on the fixed commit.
It differs from the preregistered rule only when the claim's input also trips a co-resident bug on the fixed commit.
Applied to every replaying claim on the buggy commits that have multi-claim runs, and to the published single-claim
full/static detections on the same commits. Cached in results/multi/field_target.json.

    python scripts/summarize_multi.py [--no-target-replay]
"""

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from summarize_final import mean_range, side_info, target_replay  # noqa: E402

OUT = ROOT / "results" / "multi"
CONDS = ["full_multi", "static_multi"]
SINGLE = {"full_multi": "full", "static_multi": "static"}
NAME = {"full_multi": "Full agent, up to 3 claims", "static_multi": "Static review, up to 3 claims",
        "full": "Full agent, 1 claim (published)", "static": "Static review, 1 claim (published)"}
FOCUS = {"E1": ("ce@91ae44ae", "ce@be1cdc17"), "E2": ("sparsemax@864fe141", "sparsemax@1baabcf8"),
         "E9": ("group_norm@f8546cd2", "group_norm@387698b5"), "P3": ("flce@e44a5fe8", "flce@9ac26bb8")}


def renormalize(runs):
    """Runs whose submit_verdict passed `claims` as a JSON-encoded string. The loop's first normalize_multi dropped such a
    string; the current one parses it if it is valid JSON. A run whose string parses is re-normalized from its logged
    arguments and re-scored (cached in results/multi/rescored.json), keeping the as-logged verdict and score on the
    record; a run whose string does not parse is marked `malformed_claims` and scored as logged (no claim). In the 48
    focus runs all 3 such strings have an unbalanced brace, so nothing is re-scored. runs.jsonl is left as logged."""
    from agent.loop import normalize_multi
    from agent.score import score_multi
    f = OUT / "rescored.json"
    cache = json.loads(f.read_text()) if f.exists() else {}
    for r in runs:
        t = json.loads((ROOT / r["trace"]).read_text())
        sub = [e for e in t.get("events", []) if e.get("type") == "tool" and e.get("name") == "submit_verdict"]
        if not sub or not isinstance(sub[-1]["arguments"].get("claims"), str):
            continue
        v = normalize_multi(json.loads(json.dumps(sub[-1]["arguments"])))
        if not v["claims"]:
            r["malformed_claims"] = True
            continue
        if r["run_id"] not in cache:
            cache[r["run_id"]] = {"verdict": v, "score": score_multi({**r, "verdict": v})}
        r["verdict_logged"], r["score_logged"] = r["verdict"], r["score"]
        r.update(cache[r["run_id"]], renormalized=True)
    if cache:
        f.write_text(json.dumps(cache, indent=1, default=str))
    return [r["run_id"] for r in runs if r.get("renormalized")]


def load_cache():
    cache = {}
    for f in [ROOT / "results" / d / "target_replay.json" for d in ("final", "expansion", "combined", "multi")]:
        if f.exists():
            cache.update(json.loads(f.read_text()))
    return cache


def rows(runs, insts, cache, do_target):
    out = []
    for r in runs:
        inst = r["instance_id"]
        if inst not in insts:
            continue
        kernel, commit = inst.split("@")
        pair, side = side_info(commit, kernel)
        s = r["score"]
        fixed = pair.get("fixed")
        claims = []
        for i, (c, cs) in enumerate(zip(r["verdict"].get("claims") or [], s["claims"])):
            d = {"replays": cs["replays"], "localized": cs["localized"], "location": c.get("location"),
                 "violations": (cs.get("replay") or {}).get("violations")}
            if side == "buggy" and cs["replays"] and fixed and do_target:
                d["target"] = not target_replay(cache, f"{r['run_id']}:claim{i}", kernel, fixed,
                                                c["counterexample"])["reproduces_on_fixed"]
            claims.append(d)
        row = {"instance": inst, "condition": r["condition"], "run_index": r["run_index"], "side": side,
               "pair": pair["pair_id"], "run_id": r["run_id"], "verdict": s["verdict"], "claims": claims,
               "cost": r["usage"]["cost_usd"], "wall": r["wall_seconds"], "tool_calls": r["tool_calls"],
               "exec_seconds": r.get("gpu_seconds"), "told_keep_looking": r.get("told_keep_looking"),
               "stop_reason": r.get("stop_reason"), "proof": s.get("proof")}
        rep = [c for c in claims if c["replays"]]
        first = claims[:1]
        if side == "buggy":
            row["detection"] = bool(rep)
            row["target_detection"] = any(c.get("target", True) for c in rep)
            row["localized"] = any(c["localized"] for c in rep)
            row["first_detection"] = bool(first and first[0]["replays"])
            row["first_target"] = bool(first and first[0]["replays"] and first[0].get("target", True))
            row["first_localized"] = bool(first and first[0]["localized"])
        else:
            row["false_alarm"] = any(not c["replays"] for c in claims)
            row["flag"] = bool(rep)
            row["first_false_alarm"] = bool(first and not first[0]["replays"])
            row["first_flag"] = bool(first and first[0]["replays"])
        out.append(row)
    return out


def field_target(cache, key, kernel, buggy, fixed, spec):
    """Sensitivity rule (not preregistered): does a violation or compared field that fails on the buggy commit pass on
    the fixed commit? (cached; harness-side trusted replay on both commits)"""
    if key not in cache:
        from agent.score import trusted_replay

        def rep(commit):
            r = trusted_replay(kernel, commit, spec)
            return {"reproduces": bool(r.get("reproduces")), "violations": r.get("violations") or [],
                    "grad_failed": r.get("grad_failed") or [], "error": r.get("replay_error")}
        b, f = rep(buggy), rep(fixed)
        gone = (set(b["violations"]) - set(f["violations"])) or (set(b["grad_failed"]) - set(f["grad_failed"]))
        cache[key] = {"buggy": b, "fixed": f, "target_strict": b["reproduces"] and not f["reproduces"],
                      "target_field": b["reproduces"] and bool(gone)}
    return cache[key]


def field_rows(runs, insts):
    """(condition, instance, run_index, key, spec) for every replaying claim on a buggy commit: multi-claim runs and the
    published single-claim full/static detections (results/final, results/expansion)."""
    buggy = {i for i in insts if side_info(i)[1] == "buggy"}
    out = []
    for r in runs:
        if r["instance_id"] in buggy:
            for i, (c, cs) in enumerate(zip(r["verdict"].get("claims") or [], r["score"]["claims"])):
                if cs["replays"]:
                    out.append((r["condition"], r["instance_id"], r["run_index"], f"{r['run_id']}:claim{i}", c["counterexample"]))
    for d in ("final", "expansion"):
        for l in (ROOT / "results" / d / "runs.jsonl").read_text().splitlines():
            r = json.loads(l)
            ce = (r.get("verdict") or {}).get("counterexample")
            if (r["instance_id"] in buggy and r["condition"] in ("full", "static") and ce
                    and r["score"].get("outcome") == "detection"):
                out.append((r["condition"], r["instance_id"], r["run_index"], f"{r['run_id']}:claim0", ce))
    return out


def field_section(runs, insts, n_buggy):
    fcache = json.loads((OUT / "field_target.json").read_text()) if (OUT / "field_target.json").exists() else {}
    hit = defaultdict(lambda: [False, False, False, False])  # strict, field, first strict, first field
    for cond, inst, k, key, spec in field_rows(runs, insts):
        kernel, commit = inst.split("@")
        pair, _ = side_info(commit, kernel)
        v = field_target(fcache, key, kernel, commit, pair["fixed"], spec)
        h = hit[(cond, inst, k)]
        h[0] |= v["target_strict"]; h[1] |= v["target_field"]
        if key.endswith(":claim0"):
            h[2] |= v["target_strict"]; h[3] |= v["target_field"]
    (OUT / "field_target.json").write_text(json.dumps(fcache, indent=1, sort_keys=True))
    L = ["", "## Sensitivity: field-level target rule (not preregistered)", "",
         "A replaying claim on a buggy commit is a target hit if some violation or compared field (output, a gradient) "
         "that fails on the buggy commit passes on the fixed commit. It differs from the preregistered rule only when "
         "the claim's input also trips a co-resident bug on the fixed commit. Runs with a target hit, of "
         f"{3 * n_buggy} buggy runs:", "",
         "| condition | target (preregistered) | target (field-level) | first claim (preregistered) | first claim (field-level) |",
         "|---|---|---|---|---|"]
    out = {}
    for c in CONDS + ["full", "static"]:
        t = [sum(h[j] for (cc, _, _), h in hit.items() if cc == c) for j in range(4)]
        out[c] = dict(zip(("target_strict", "target_field", "first_strict", "first_field"), t))
        L.append(f"| {NAME[c]} | " + " | ".join(str(x) for x in t) + " |")
    L += ["", "Per buggy commit (runs 0, 1, 2; T = target hit under both rules, t = field-level only, . = neither):", "",
          "| commit | " + " | ".join(CONDS + ["full", "static"]) + " |", "|---|" + "---|" * 4]
    for inst in sorted({i for (_, i, _) in hit} | {i for i in insts if side_info(i)[1] == "buggy"}):
        cells = []
        for c in CONDS + ["full", "static"]:
            cells.append(" ".join("T" if hit[(c, inst, k)][0] else "t" if hit[(c, inst, k)][1] else "." for k in range(3)))
        L.append(f"| {inst} | " + " | ".join(cells) + " |")
    return L, out


def published(insts):
    """Single-claim full/static runs on the same instances, from the published combined summary."""
    s = json.loads((ROOT / "results" / "combined" / "summary.json").read_text())
    out = []
    for r in s["rows"]["real"]:
        if r["instance"] in insts and r["method"] in ("full", "static"):
            row = {"instance": r["instance"], "condition": r["method"], "run_index": r["run_index"], "side": r["side"],
                   "cost": r.get("cost", 0.0), "wall": r.get("wall"), "tool_calls": r.get("tool_calls")}
            if r["side"] == "buggy":
                row["detection"] = row["first_detection"] = r["outcome"] == "detection"
                row["target_detection"] = row["first_target"] = r["outcome"] == "detection" and r.get("target", True)
                row["localized"] = row["first_localized"] = bool(r.get("localized"))
            else:
                row["false_alarm"] = row["first_false_alarm"] = r["outcome"] == "false_alarm"
                row["flag"] = row["first_flag"] = r["outcome"] == "possible_new_bug"
            row["claims"] = [{}] if r.get("verdict") == "bug" else []
            out.append(row)
    return out


def agg(rs, n_buggy):
    b = [r for r in rs if r["side"] == "buggy"]
    f = [r for r in rs if r["side"] == "fixed"]
    ks = sorted({r["run_index"] for r in rs})

    def rate(key):
        return mean_range([sum(r[key] for r in b if r["run_index"] == k) / n_buggy for k in ks])
    nclaims = [len(r["claims"]) for r in rs]
    return {"runs": len(rs), "buggy_runs": len(b), "fixed_runs": len(f),
            "detections": sum(r["detection"] for r in b), "target_detections": sum(r["target_detection"] for r in b),
            "localized": sum(r["localized"] for r in b),
            "first_detections": sum(r["first_detection"] for r in b), "first_target_detections": sum(r["first_target"] for r in b),
            "detection_rate": rate("detection"), "target_rate": rate("target_detection"),
            "first_detection_rate": rate("first_detection"), "first_target_rate": rate("first_target"),
            "false_alarms": sum(r["false_alarm"] for r in f), "flags": sum(r["flag"] for r in f),
            "first_false_alarms": sum(r["first_false_alarm"] for r in f), "first_flags": sum(r["first_flag"] for r in f),
            "claims_per_run": statistics.mean(nclaims) if nclaims else 0.0,
            "claims_buggy": sum(len(r["claims"]) for r in b), "claims_fixed": sum(len(r["claims"]) for r in f),
            "unconfirmed_claims_buggy": sum(sum(not c.get("replays", True) for c in r["claims"]) for r in b),
            "unconfirmed_claims_fixed": sum(sum(not c.get("replays", True) for c in r["claims"]) for r in f),
            "cost_per_run": statistics.mean([r["cost"] or 0 for r in rs]) if rs else 0.0,
            "wall_per_run": statistics.mean([r["wall"] or 0 for r in rs]) if rs else 0.0,
            "tool_calls_per_run": statistics.mean([r["tool_calls"] or 0 for r in rs]) if rs else 0.0,
            "told_keep_looking": sum(bool(r.get("told_keep_looking")) for r in rs)}


def round0(rs_all, all_insts):
    """Run index 0: each multi-claim condition on the commits where its run 0 finished, against the published
    single-claim condition's run 0 on the same commits."""
    import re
    skipped = []
    for f in sorted(OUT.glob("stream*.log")):
        skipped += [" ".join(m.groups()) for m in re.finditer(r"skip (\S+) (\S+) (\d) \(less than", f.read_text())]
    out = {"skipped": skipped, "by_condition": {}, "differ": []}
    for c in CONDS:
        mine = [r for r in rs_all if r["condition"] == c and r["run_index"] == 0]
        insts = {r["instance"] for r in mine}
        pub = [r for r in published(insts) if r["condition"] == SINGLE[c] and r["run_index"] == 0]
        nb = sum(side_info(i)[1] == "buggy" for i in insts)
        out["by_condition"][c] = {c: agg(mine, nb), SINGLE[c]: agg(pub, nb)}
        out["by_condition"][c]["commits"] = sorted(insts)
        pm = {r["instance"]: r for r in pub}
        for r in sorted(mine, key=lambda r: r["instance"]):
            p = pm.get(r["instance"])
            if not p:
                continue
            if r["side"] == "buggy":
                single = "T" if p["target_detection"] else "C" if p["detection"] else "-"
                same = (r["detection"], r["target_detection"]) == (p["detection"], p["target_detection"])
            else:
                single = "F" if p["flag"] else "x" if p["false_alarm"] else "-"
                same = (r["flag"], r["false_alarm"]) == (p["flag"], p["false_alarm"])
            if not same:
                out["differ"].append({"instance": r["instance"], "side": r["side"], "condition": c,
                                      "multi": claim_str(r), "single": single})
    return out


def claim_str(r):
    """Per-run claim summary: T = replays, target; C = replays, also violates on the fixed commit; F = replays on a
    fixed commit (flag); x = does not replay; '-' = no claim."""
    if not r["claims"]:
        return "-"
    out = []
    for c in r["claims"]:
        if not c.get("replays"):
            out.append("x")
        elif r["side"] == "buggy":
            out.append("T" if c.get("target", True) else "C")
        else:
            out.append("F")
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-target-replay", action="store_true")
    ap.add_argument("--as-logged", action="store_true", help="skip the offline re-normalization of string-encoded claims")
    a = ap.parse_args()
    insts = json.loads((ROOT / "results" / "combined" / "summary.json").read_text())["real_instances"]
    insts = [i for i in insts if not i.startswith("fljsd@")]
    runs = [json.loads(l) for l in (OUT / "runs.jsonl").read_text().splitlines() if l.strip()]
    logged = json.loads(json.dumps(runs))
    renorm = [] if a.as_logged else renormalize(runs)
    cache = load_cache()
    all_insts = list(insts)
    rs_all = rows(runs, set(insts), cache, not a.no_target_replay)
    (OUT / "target_replay.json").write_text(json.dumps(cache, indent=1, sort_keys=True))
    # the focus tables cover the focus commits (3 runs each); the 2026-12-09 extension ran run index 0 on the other
    # commits, which is reported in its own section against the published single-claim run 0 (deviation 14)
    focus = {i for p in FOCUS.values() for i in p}
    rs = [r for r in rs_all if r["instance"] in focus]
    subset = len({r["instance"] for r in rs}) < len(insts)
    insts = [i for i in insts if any(r["instance"] == i for r in rs)]
    n_buggy = sum(side_info(i)[1] == "buggy" for i in insts)
    pub = published(set(insts))
    by = {c: [r for r in rs if r["condition"] == c] for c in CONDS}
    by.update({c: [r for r in pub if r["condition"] == c] for c in ("full", "static")})
    A = {c: agg(v, n_buggy) for c, v in by.items() if v}
    if renorm:  # the same aggregate with the 3 runs as logged, for disclosure
        rl = rows(logged, set(insts), cache, not a.no_target_replay)
        A_logged = {c: agg([r for r in rl if r["condition"] == c], n_buggy) for c in CONDS if any(r["condition"] == c for r in rl)}
    else:
        A_logged = None
    R0 = round0(rs_all, all_insts)
    summary = {"instances": insts, "subset": subset, "n_buggy": n_buggy, "aggregate": A, "renormalized_runs": renorm,
               "round0": R0,
               "malformed_claims_runs": [r["run_id"] for r in runs if r.get("malformed_claims")],
               "aggregate_as_logged": A_logged, "rows": rs}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str))

    pct = lambda m: "--" if not m else (f"{100 * m['mean']:.0f}%" if m["min"] == m["max"] else  # noqa: E731
                                        f"{100 * m['mean']:.0f}% [{100 * m['min']:.0f}--{100 * m['max']:.0f}%]")
    L = ["# Multi-claim conditions (PREREGISTRATION.md deviation 14)", "",
         f"{len(insts)} {'focus ' if subset else ''}CPU-runnable real-bug commits ({n_buggy} buggy, {len(insts) - n_buggy} fixed), "
         f"3 runs each{'; single-claim rows are the published runs on the same commits' if subset else ''}. Detection: "
         "a buggy run with at least one replaying claim; target: such a claim that does not also violate on the fixed "
         "commit; false alarm: a fixed run with at least one claim that does not replay; flag: a fixed run with a "
         "replaying claim. 'first claim' scores claim 1 alone. Generated by `scripts/summarize_multi.py`.", "",
         "| condition | runs | detection | target detection | first claim: detection | first claim: target | "
         "false alarms | flags | first claim: false alarms / flags | claims/run | unconfirmed claims (buggy / fixed) | $/run | tool calls/run |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in CONDS + ["full", "static"]:
        if c not in A:
            continue
        g = A[c]
        L.append(f"| {NAME[c]} | {g['runs']} | {g['detections']}/{g['buggy_runs']} ({pct(g['detection_rate'])}) | "
                 f"{g['target_detections']} ({pct(g['target_rate'])}) | {g['first_detections']} ({pct(g['first_detection_rate'])}) | "
                 f"{g['first_target_detections']} ({pct(g['first_target_rate'])}) | "
                 f"{g['false_alarms']}/{g['fixed_runs']} | {g['flags']} | {g['first_false_alarms']} / {g['first_flags']} | "
                 f"{g['claims_per_run']:.2f} | {g['unconfirmed_claims_buggy']} / {g['unconfirmed_claims_fixed']} | "
                 f"{g['cost_per_run']:.3f} | {g['tool_calls_per_run']:.1f} |")
    bad = [r for r in runs if r.get("malformed_claims") and r["instance_id"] in set(insts)]
    if bad:
        L += ["", f"{len(bad)} runs passed their `claims` list as a JSON-encoded string that does not parse (an unbalanced "
              "brace), so they count as submitting no claim: " + ", ".join(f"{r['instance_id']} {r['condition']} run "
                                                                      f"{r['run_index']}" for r in bad) + "."]
    if renorm:
        L += ["", f"{len(renorm)} runs passed their `claims` list as a valid JSON-encoded string; they are re-normalized "
              "from the logged `submit_verdict` arguments and re-scored (`renormalize`). As logged, those runs had no claims:"]
        for c in CONDS:
            g = A_logged.get(c)
            if g:
                L.append(f"- {NAME[c]}, as logged: detection {g['detections']}/{g['buggy_runs']}, target {g['target_detections']}, "
                         f"first claim {g['first_detections']} / {g['first_target_detections']}, false alarms {g['false_alarms']}, "
                         f"flags {g['flags']}, claims/run {g['claims_per_run']:.2f}")
    L += ["", "## Focus: commits with a co-resident bug (E1, E2, E9, P3)", "",
          "Per run, one letter per claim in order: T = replays and is the target bug (does not violate on the fixed "
          "commit); C = replays but also violates on the fixed commit (a co-resident bug); F = replays on a fixed commit "
          "(flag); x = does not replay; - = no claim. Single-claim columns: the published runs.", "",
          "| pair | commit | side | full_multi | static_multi | full (1 claim) | static (1 claim) |", "|---|---|---|---|---|---|---|"]
    for p, (bi, fi) in FOCUS.items():
        for inst in (bi, fi):
            cells = []
            for c in CONDS:
                rr = sorted([r for r in rs if r["instance"] == inst and r["condition"] == c], key=lambda r: r["run_index"])
                cells.append(" ".join(claim_str(r) for r in rr) or "")
            for c in ("full", "static"):
                rr = sorted([r for r in pub if r["instance"] == inst and r["condition"] == c], key=lambda r: r["run_index"])
                if inst == bi:
                    cells.append(" ".join("T" if r["target_detection"] else "C" if r["detection"] else "-" for r in rr))
                else:
                    cells.append(" ".join("F" if r["flag"] else "x" if r["false_alarm"] else "-" for r in rr))
            L.append(f"| {p} | {inst} | {side_info(inst)[1]} | " + " | ".join(cells) + " |")
    L += ["", "## Run index 0 on every commit (2026-12-09 extension)", "",
          "Each multi-claim condition at run index 0 on every commit where its run finished, next to the published "
          "single-claim condition at run index 0 on the same commits (the focus commits contribute their run 0). "
          f"Runs not started because of the credit floor: {R0['skipped'] or 'none'}.", "",
          "| condition | commits (buggy / fixed) | detection | target detection | first claim: detection | "
          "first claim: target | localized | false alarms | flags | claims/run | unconfirmed claims (buggy / fixed) | "
          "$/run | tool calls/run |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in CONDS:
        for cc in (c, SINGLE[c]):
            g = R0["by_condition"].get(c, {}).get(cc)
            if not g:
                continue
            L.append(f"| {NAME[cc]} | {g['buggy_runs']} / {g['fixed_runs']} | {g['detections']} | "
                     f"{g['target_detections']} | {g['first_detections']} | {g['first_target_detections']} | "
                     f"{g['localized']} | {g['false_alarms']} | {g['flags']} | {g['claims_per_run']:.2f} | "
                     f"{g['unconfirmed_claims_buggy']} / {g['unconfirmed_claims_fixed']} | {g['cost_per_run']:.3f} | "
                     f"{g['tool_calls_per_run']:.1f} |")
    bad0 = [r for r in runs if r.get("malformed_claims") and r["run_index"] == 0 and r["instance_id"] not in focus]
    ren0 = [r for r in runs if r.get("renormalized") and r["run_index"] == 0 and r["instance_id"] not in focus]
    R0["malformed_claims_runs"] = [f"{r['instance_id']} {r['condition']}" for r in bad0]
    R0["renormalized_runs"] = [f"{r['instance_id']} {r['condition']}" for r in ren0]
    L += ["", f"Outside the focus commits, {len(bad0)} run(s) passed `claims` as a JSON-encoded string that does not parse, "
          "so they count as submitting no claim" + (": " + ", ".join(R0["malformed_claims_runs"]) if bad0 else "") +
          f"; {len(ren0)} passed a string that parses and were re-normalized" +
          (": " + ", ".join(R0["renormalized_runs"]) if ren0 else "") + "."]
    L += ["", "Run 0 per commit where multi and single claim differ (letters as above; single claim: T target, "
          "C co-resident, - none on buggy; F flag, x false alarm, - none on fixed):", "",
          "| commit | side | condition | multi | single |", "|---|---|---|---|---|"]
    for d in R0["differ"]:
        L.append(f"| {d['instance']} | {d['side']} | {d['condition']} | {d['multi']} | {d['single']} |")
    L += ["", "## Per instance", "", "| instance | side | full_multi | static_multi |", "|---|---|---|---|"]
    rs = rs_all
    insts = [i for i in all_insts if any(r["instance"] == i for r in rs_all)]
    for inst in insts:
        cells = []
        for c in CONDS:
            rr = sorted([r for r in rs if r["instance"] == inst and r["condition"] == c], key=lambda r: r["run_index"])
            cells.append(" ".join(claim_str(r) for r in rr))
        L.append(f"| {inst} | {side_info(inst)[1]} | " + " | ".join(cells) + " |")
    FL, F = field_section([r for r in runs if r["instance_id"] in focus], [i for i in insts if i in focus], n_buggy)
    L += FL
    summary["field_target"] = F
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    # report/tables/multi_r0.tex: rows of the run-index-0 table (Appendix "Every commit, one run")
    tex = []
    for c in CONDS:
        for cc in (c, SINGLE[c]):
            g = R0["by_condition"][c][cc]
            tex.append(f"{NAME[cc].replace(' (published)', '')} & {g['detections']} & {g['target_detections']} "
                       f"({g['first_target_detections']}) & {g['localized']} & {g['false_alarms']} & {g['flags']} & "
                       f"{g['claims_per_run']:.2f} & {g['cost_per_run']:.2f} \\\\")
    head = ["\\begin{tabular}{lccccccc}", "\\toprule",
            "condition & detection & target (claim 1) & localized & false alarms & flags & claims/run & \\$/run \\\\",
            "\\midrule"]
    if (ROOT / "report" / "tables").exists():  # local report directory, not in the repository
        (ROOT / "report" / "tables" / "multi_r0.tex").write_text("\n".join(head + tex + ["\\bottomrule", "\\end{tabular}"]) + "\n")
    print("\n".join(L[:12]))


if __name__ == "__main__":
    main()
