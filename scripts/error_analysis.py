"""HARNESS-ONLY: per-run features for the error analysis in the final report.

For every LLM run in results/final{,_mutants}/runs.jsonl (--set expansion: results/expansion{,_mutants}/;
--set combined: both), this extracts from the trace:
- the outcome, the reported location and whether it was localized;
- every equivalence_check call, classified as: model error (a model raised on every conformance trial), kernel
  conformance pass/fail, reference conformance pass/fail, Z3 sat/unsat/unknown counts, witness replayed, and proof;
- tool counts, the stop reason, and whether the protocol gate fired.

It writes results/final/error_analysis.json (or results/{expansion,combined}/error_analysis.json) and prints one line per run plus aggregate counts of the
equivalence_check outcomes per instance side.
"""
import collections
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from agent.score import _trace_tools  # noqa: E402


def conf_state(c):
    if not c:
        return "absent"
    st = c.get("conformance")
    dis = c.get("first_disagreements") or []
    if st == "fail" and dis and all("raised" in (d.get("reason") or "") for d in dis) and \
            c.get("n_disagree") == c.get("n_trials"):
        return "model_error"
    return st or "absent"


def equiv_calls(trace):
    out = []
    for name, args, r in _trace_tools(trace):
        if name != "equivalence_check":
            continue
        res = r.get("result") or {}
        if not res:
            out.append({"error": (r.get("error") or r.get("stderr_tail") or "no result")[:200]})
            continue
        s = res.get("summary") or {}
        out.append({
            "kernel_conf": conf_state(res.get("kernel_conformance")),
            "kernel_disagree": (res.get("kernel_conformance") or {}).get("n_disagree"),
            "ref_conf": conf_state(res.get("reference_conformance")),
            "sat": s.get("sat", 0), "unsat": s.get("unsat", 0), "unknown": s.get("unknown", 0),
            "z3_error": s.get("error", 0),
            "witness_replayed": any((c.get("witness_replay") or {}).get("reproduces") for c in res.get("cases", [])),
            "uncovered": res.get("uncovered_differentiable_args") or [],
            "proof": bool(res.get("proof")),
        })
    return out


def load(path, tag):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path) if l.strip() and json.loads(l).get("run_tag") == tag]


SOURCES = {  # set -> (real runs, run tag), (mutant runs, run tag); output directory (PREREGISTRATION.md deviation 11)
    "original": ([("results/final/runs.jsonl", "final"), ("results/final_mutants/runs.jsonl", "final-mutants")],
                 "results/final"),
    "expansion": ([("results/expansion/runs.jsonl", "expansion"),
                   ("results/expansion_mutants/runs.jsonl", "expansion_mutants")], "results/expansion"),
}
SOURCES["combined"] = (SOURCES["original"][0] + SOURCES["expansion"][0], "results/combined")
MUTANT_TAGS = ("final-mutants", "expansion_mutants")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="original", choices=sorted(SOURCES))
    a = ap.parse_args()
    sources, out_dir = SOURCES[a.set]
    rows = []
    for path, tag in sources:
        for r in load(os.path.join(ROOT, path), tag):
            s = r["score"]
            calls = equiv_calls(r["trace"]) if r["condition"] == "full" else []
            v = r.get("verdict") or {}
            rows.append({
                "set": "mutants" if tag in MUTANT_TAGS else "real", "instance": r["instance_id"],
                "subset": "expansion" if tag.startswith("expansion") else "original",
                "condition": r["condition"], "run_index": r.get("run_index"), "side": s.get("side"),
                "outcome": s.get("outcome"), "localized": s.get("localized"), "location": v.get("location"),
                "violations": (s.get("replay") or {}).get("violations"), "stop_reason": r.get("stop_reason"),
                "gate_fired": r.get("protocol_gate_fired"), "tool_counts": r.get("tool_counts"),
                "equiv": calls, "evidence": (v.get("evidence") or "")[:300], "trace": r["trace"],
            })
    os.makedirs(os.path.join(ROOT, out_dir), exist_ok=True)
    if a.set == "original":  # keep results/final/error_analysis.json as published (no "subset" field)
        for x in rows:
            x.pop("subset")
    json.dump(rows, open(os.path.join(ROOT, out_dir, "error_analysis.json"), "w"), indent=1)
    for x in rows:
        eq = " ".join(f"[k={c.get('kernel_conf')},r={c.get('ref_conf')},s{c.get('sat')}/u{c.get('unsat')}/?{c.get('unknown')}"
                      f"{',W' if c.get('witness_replayed') else ''}{',P' if c.get('proof') else ''}]" for c in x["equiv"])
        print(f"{x['instance']:16s} {x['condition']:6s} {x['run_index']} {x['outcome']:18s} loc={x['localized']!s:5s} "
              f"{(x['location'] or '')[-34:]:34s} stop={x['stop_reason']} {eq}")
    # aggregate equivalence_check outcomes (full agent)
    agg = collections.defaultdict(collections.Counter)
    for x in rows:
        if x["condition"] != "full":
            continue
        key = (x["set"], x["side"])
        agg[key]["runs"] += 1
        agg[key]["calls"] += len(x["equiv"])
        agg[key]["runs_any_model_error"] += any("model_error" in (c.get("kernel_conf"), c.get("ref_conf"))
                                                for c in x["equiv"])
        agg[key]["runs_any_kernel_conf_pass"] += any(c.get("kernel_conf") == "pass" for c in x["equiv"])
        agg[key]["runs_any_kernel_conf_fail"] += any(c.get("kernel_conf") == "fail" for c in x["equiv"])
        agg[key]["runs_any_sat"] += any(c.get("sat") for c in x["equiv"])
        agg[key]["runs_witness_replayed"] += any(c.get("witness_replayed") for c in x["equiv"])
        agg[key]["runs_any_unknown"] += any(c.get("unknown") for c in x["equiv"])
        agg[key]["runs_all_unsat_some_call"] += any(c.get("unsat") and not c.get("sat") and not c.get("unknown")
                                                    for c in x["equiv"])
        agg[key]["runs_proof"] += any(c.get("proof") for c in x["equiv"])
        # a call whose Z3 cases were all UNSAT but whose conformance failed: a proof the conformance check withheld
        agg[key]["runs_unsat_blocked_by_conformance"] += any(
            c.get("unsat") and not c.get("sat") and not c.get("unknown") and not c.get("proof")
            and "pass" not in (c.get("kernel_conf"), ) for c in x["equiv"])
        agg[key]["runs_unsat_blocked_ref_only"] += any(
            c.get("unsat") and not c.get("sat") and not c.get("unknown") and not c.get("proof")
            and c.get("kernel_conf") == "pass" for c in x["equiv"])
    print()
    for k, c in sorted(agg.items()):
        print(k, dict(c))


if __name__ == "__main__":
    main()
