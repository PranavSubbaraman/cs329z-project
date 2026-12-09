"""Code-path coverage rule for equivalence_check proofs, applied offline to every logged call.

Rule: a proof (Z3 UNSAT on every case + both conformance checks + every differentiable gradient compared, exactly as
logged) is withheld unless the symbolic cases run every code path that the real kernel takes across its in-scope
domain. A code path is a Triton kernel that launches (a grid launch of a @triton.jit function in the forward or the
backward). The logged Z3 and conformance results are reused as they are; only the coverage conjunct is new.

  domain paths  kernels that launch on the tree when the task's entry point runs on N specs sampled from the kernel's
                in-scope domain (oracle.sample, the documented domain also used by random testing) plus size probes
                at the dispatch thresholds and domain extremes (e.g. RMSNorm with >= 32768 rows, where Liger switches
                to its block kernels).
  case paths    kernels that launch when the entry point runs on the call's cases. A case fixes shapes, integer
                tensors and kwargs and quantifies over every real value of the floating tensors and the upstream
                gradient, so each case runs with 2 value seeds x 2 upstream gradients (ones, randn).
  covered       domain paths <= case paths. (Stricter variant, reported alongside: every per-call set of launched
                kernels seen on the domain is also seen on the cases.)

The rule can only remove proofs (it adds a conjunct), so domain paths are computed for the (kernel, commit) instances
that have at least one logged call with proof=true; every other call keeps proof=false. Run-level outcomes are then
recomputed with agent/score.py's crediting logic (proof / false_proof / *_not_claimed / claimed_but_unsupported).

    python scripts/coverage_rescore.py paths [--n 100] [--jobs 3]   # runs the kernels (CPU interpreter), cached
    python scripts/coverage_rescore.py score                        # offline re-score -> results/coverage/

Outputs: results/coverage/paths/<kernel>@<sha8>.json (specs and launched kernels per spec),
results/coverage/summary.json, results/coverage/tables.md.
"""

import argparse
import copy
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "results" / "coverage"
SETS = {"original": "results/final/runs.jsonl", "expansion": "results/expansion/runs.jsonl",
        "original_mutants": "results/final_mutants/runs.jsonl", "expansion_mutants": "results/expansion_mutants/runs.jsonl"}
DOMAIN_SEED = 50_000  # domain sample i uses random.Random(DOMAIN_SEED + i), seed DOMAIN_SEED + i
CASE_SEEDS = (0, 1)
CASE_UPSTREAMS = ({"kind": "ones"}, {"kind": "randn", "std": 1.0})


def J(x):
    if isinstance(x, (dict, list)):
        return x
    try:
        return json.loads(x or "{}")
    except Exception:
        return {}


def labels():
    from agent.score import labels as L
    return L()


# ---------------------------------------------------------------------------------------------------------------------
# logged calls
# ---------------------------------------------------------------------------------------------------------------------
def collect():
    """Every full-agent run and its equivalence_check calls, from the four run sets."""
    runs, calls = [], []
    for set_name, path in SETS.items():
        for line in (ROOT / path).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r["condition"] != "full":
                continue
            v = r.get("verdict") or {}
            run = {"set": set_name, "run_id": r["run_id"], "instance": r["instance_id"], "kernel": r["kernel"],
                   "commit": r["commit"], "verdict": v.get("verdict", "inconclusive"), "proof_status": v.get("proof_status"),
                   "logged_proof": (r.get("score") or {}).get("proof"), "calls": []}
            tr = ROOT / r["trace"] if r.get("trace") else None
            for i, e in enumerate(json.loads(tr.read_text()).get("events", []) if tr and tr.exists() else []):
                if e.get("type") != "tool" or e.get("name") != "equivalence_check":
                    continue
                args, res = J(e.get("arguments")), J(e.get("result")).get("result") or {}
                c = {"set": set_name, "run_id": r["run_id"], "instance": r["instance_id"], "kernel": r["kernel"],
                     "commit": r["commit"], "event": i, "proof": bool(res.get("proof")), "explicit_cases": args.get("cases"),
                     "logged_cases": [{"shapes": c.get("shapes"), "kwargs": c.get("kwargs")} for c in res.get("cases", [])],
                     "z3": [c.get("z3") for c in res.get("cases", [])],
                     "kernel_conformance": (res.get("kernel_conformance") or {}).get("conformance"),
                     "reference_conformance": (res.get("reference_conformance") or {}).get("conformance")}
                run["calls"].append(len(calls))
                calls.append(c)
            runs.append(run)
    return runs, calls


def case_specs(call):
    """The call's cases as input specs (explicit cases, else the kernel's default cases), checked against the log."""
    from oracle.symbolic import MAX_CASES, default_cases
    cases = (call["explicit_cases"] or default_cases(call["kernel"]))[:MAX_CASES]
    got = [{"shapes": {k: t["shape"] for k, t in c["tensors"].items() if t}, "kwargs": c.get("kwargs")} for c in cases]
    if got != call["logged_cases"]:
        raise RuntimeError(f"cases of {call['run_id']} event {call['event']} differ from the logged ones")
    return cases


def instantiate(cases):
    out = []
    for ci, c in enumerate(cases):
        for seed in CASE_SEEDS:
            for up in CASE_UPSTREAMS:
                s = copy.deepcopy(c)
                s["seed"], s["upstream"] = seed, dict(up)
                out.append({"source": f"case{ci}:seed{seed}:{up['kind']}", "spec": s})
    return out


def key_of(obj):
    return hashlib.sha1(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------------------------------------------------
# domain specs: samples + size probes
# ---------------------------------------------------------------------------------------------------------------------
def _resize(kernel, spec, BT, V=None, H=None):
    t = spec["tensors"]
    if kernel in ("tvd",):
        t["p"]["shape"] = t["q"]["shape"] = [BT, V]
    elif kernel in ("jsd", "kl_div"):
        t["input"]["shape"] = t["target"]["shape"] = [BT, V]
    elif kernel == "ce":
        t["input"]["shape"] = [BT, V]
        t["target"] = {"shape": [BT], "dtype": "int64", "init": {"kind": "randint", "low": 0, "high": V}}
    elif kernel == "flce":
        t["input"]["shape"], t["weight"]["shape"] = [BT, H], [V, H]
        t["weight"]["init"] = {"kind": "randn", "std": 1.0 / max(H, 1) ** 0.5}
        t["target"] = {"shape": [BT], "dtype": "int64", "init": {"kind": "randint", "low": 0, "high": V}}
    elif kernel == "rms_norm":
        t["X"]["shape"], t["W"]["shape"] = [BT, H], [H]
    return spec


def probes(kernel):
    """Size probes at the launchers' thresholds and the domain extremes (benchmark/kernels/<k>/task.md)."""
    from oracle import example_spec
    out = []

    def add(name, **kw):
        s = example_spec(kernel)
        up = kw.pop("upstream", None)
        kwargs = kw.pop("kwargs", {})
        tensors = kw.pop("tensors", {})
        s = _resize(kernel, s, **kw)
        s["kwargs"].update(kwargs)
        for k, upd in tensors.items():
            if upd is None:
                s["tensors"][k] = None
            else:
                s["tensors"].setdefault(k, {}).update(upd)
        if up:
            s["upstream"] = up
        out.append({"source": "probe:" + name, "spec": s})

    rnd = {"kind": "randn", "std": 1.0}
    if kernel == "rms_norm":
        # block kernels: n_rows >= 4096 * 8 and BLOCK_SIZE <= 256 (and row_mode unset); domain BT * H <= 65536
        shapes = [(32767, 2), (32768, 1), (32768, 2), (65536, 1), (16384, 4), (256, 256), (255, 257), (16, 4096)]
        for BT, H in shapes:
            for cm in ("llama", "gemma", "none"):
                for ip in (True, False):
                    add(f"BT{BT}_H{H}_{cm}_{'inplace' if ip else 'copy'}", BT=BT, H=H,
                        kwargs={"casting_mode": cm, "in_place": ip, "offset": 1.0 if cm == "gemma" else 0.0},
                        upstream=rnd if ip else None)
        for BT, H in [(32768, 2), (256, 4)]:
            add(f"BT{BT}_H{H}_fp16", BT=BT, H=H, tensors={"X": {"dtype": "float16"}, "W": {"dtype": "float16"}})
            add(f"BT{BT}_H{H}_X_frozen", BT=BT, H=H, tensors={"X": {"requires_grad": False}})
            add(f"BT{BT}_H{H}_W_frozen", BT=BT, H=H, tensors={"W": {"requires_grad": False}})
            add(f"BT{BT}_H{H}_forward_only", BT=BT, H=H, tensors={"X": {"requires_grad": False}, "W": {"requires_grad": False}})
    elif kernel in ("tvd", "kl_div", "jsd"):
        vs = [(1, 2049), (1, 8193), (1, 32769), (1, 65537), (4096, 3)]
        opts = ({"tvd": [{"reduction": r} for r in ("none", "sum", "mean", "batchmean")],
                 "kl_div": [{"reduction": r, "log_target": lt} for r in ("none", "sum", "mean", "batchmean") for lt in (False, True)],
                 "jsd": [{"beta": b} for b in (0.0, 1.0, 0.5)]})[kernel]
        for BT, V in vs:
            for j, kw in enumerate(opts):
                add(f"BT{BT}_V{V}_" + "_".join(f"{k}={v}" for k, v in kw.items()), BT=BT, V=V, kwargs=kw,
                    upstream=rnd if j % 2 else None)
    elif kernel == "ce":
        for BT, V in [(1, 32769), (2, 70000), (4096, 2), (1, 65537)]:
            for red in ("mean", "sum", "none"):
                for up in (None, rnd):
                    add(f"BT{BT}_V{V}_{red}_{'up' if up else 'ones'}", BT=BT, V=V, upstream=up,
                        kwargs={"reduction": red, "label_smoothing": 0.1, "lse_square_scale": 1e-3})
    elif kernel == "flce":
        for BT, H, V in [(2048, 4, 64), (4, 4, 4096), (1, 1, 2), (512, 128, 512)]:
            for red in ("mean", "sum", "none"):
                for bias in (False, True):
                    add(f"BT{BT}_H{H}_V{V}_{red}_{'bias' if bias else 'nobias'}", BT=BT, H=H, V=V,
                        kwargs={"reduction": red},
                        tensors={"bias": {"shape": [V], "dtype": "float32", "init": {"kind": "randn", "std": 0.5}}} if bias else {},
                        upstream=rnd if bias else None)
    return out


def domain_specs(kernel, n):
    from oracle import sample
    out = [{"source": f"sample:{DOMAIN_SEED + i}", "spec": sample(kernel, random.Random(DOMAIN_SEED + i), DOMAIN_SEED + i)}
           for i in range(n)]
    return out + probes(kernel)


# ---------------------------------------------------------------------------------------------------------------------
# running the kernels (in-tree)
# ---------------------------------------------------------------------------------------------------------------------
def launch(kernel, commit, items, timeout=7200):
    with tempfile.TemporaryDirectory() as d:
        sp, op = Path(d) / "specs.json", Path(d) / "out.json"
        sp.write_text(json.dumps([it["spec"] for it in items]))
        env = {**os.environ, "KV_KERNEL": kernel, "KV_TASK_DIR": str(ROOT / "benchmark" / "kernels" / kernel)}
        py = str(ROOT / ".venv" / "bin" / "python")
        p = subprocess.run([str(ROOT / "scripts" / "harness" / "in_tree.sh"), commit[:8], py,
                            str(ROOT / "scripts" / "harness" / "launch_paths.py"), str(sp), str(op)],
                           capture_output=True, text=True, timeout=timeout, env=env, cwd=ROOT)
        if not op.exists():
            raise RuntimeError(f"{kernel}@{commit[:8]}: launch_paths failed: {(p.stderr or p.stdout)[-1500:]}")
        res = json.loads(op.read_text())
    return [{**it, **r} for it, r in zip(items, res)]


def cmd_paths(a):
    runs, calls = collect()
    insts = sorted({(c["kernel"], c["commit"]) for c in calls if c["proof"]})
    (OUT / "paths").mkdir(parents=True, exist_ok=True)

    def one(kc):
        kernel, commit = kc
        f = OUT / "paths" / f"{kernel}@{commit[:8]}.json"
        data = json.loads(f.read_text()) if f.exists() else {"instance": f"{kernel}@{commit[:8]}", "commit": commit}
        if "domain" not in data or data.get("n_samples") != a.n:
            data["domain"] = launch(kernel, commit, domain_specs(kernel, a.n))
            data["n_samples"] = a.n
            f.write_text(json.dumps(data, indent=1))
        data.setdefault("case_sets", {})
        for c in calls:
            if c["proof"] and (c["kernel"], c["commit"]) == kc:
                cs = case_specs(c)
                k = key_of(cs)
                if k not in data["case_sets"]:
                    data["case_sets"][k] = launch(kernel, commit, instantiate(cs))
                    f.write_text(json.dumps(data, indent=1))
        errs = sum("error" in r for r in data["domain"])
        print(f"{kernel}@{commit[:8]}: {len(data['domain'])} domain specs ({errs} errors), "
              f"{len(data['case_sets'])} case set(s)", flush=True)

    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(one, insts))


# ---------------------------------------------------------------------------------------------------------------------
# re-score
# ---------------------------------------------------------------------------------------------------------------------
def proof_outcome(verdict, proof_status, equiv_proof, side):
    """agent/score.py's run-level crediting."""
    if verdict == "no_bug" and proof_status == "unsat_with_conformance":
        return ("proof" if side == "fixed" else "false_proof") if equiv_proof else "claimed_but_unsupported"
    if verdict == "no_bug" and equiv_proof:
        return ("proof" if side == "fixed" else "false_proof") + "_not_claimed"
    return None


def short(name):
    return name.rsplit(".", 1)[-1]


def coverage(data, key):
    dom_runs, case_runs = data["domain"], data["case_sets"][key]
    dom = sorted(set().union(*[r["kernels"] for r in dom_runs]))
    cas = sorted(set().union(*[r["kernels"] for r in case_runs]))
    dom_sig = sorted({tuple(r["kernels"]) for r in dom_runs if r["kernels"]})
    cas_sig = sorted({tuple(r["kernels"]) for r in case_runs if r["kernels"]})
    missing = [k for k in dom if k not in cas]
    first = {k: next(r["source"] for r in dom_runs if k in r["kernels"]) for k in missing}
    n_from = {k: sum(k in r["kernels"] for r in dom_runs) for k in missing}
    return {"domain_kernels": dom, "case_kernels": cas, "missing": missing, "covered": not missing,
            "missing_first_seen": first, "missing_n_domain_specs": n_from,
            "domain_signatures": [list(s) for s in dom_sig], "case_signatures": [list(s) for s in cas_sig],
            "covered_signatures": set(dom_sig) <= set(cas_sig),
            "domain_errors": sum("error" in r for r in dom_runs), "case_errors": sum("error" in r for r in case_runs),
            "domain_specs": len(dom_runs), "case_runs": len(case_runs)}


def count(outcomes):
    return {"proofs": sum(o == "proof" for o in outcomes), "proofs_unclaimed": sum(o == "proof_not_claimed" for o in outcomes),
            "false_proofs": sum(str(o).startswith("false_proof") for o in outcomes),
            "claimed_but_unsupported": sum(o == "claimed_but_unsupported" for o in outcomes)}


def cmd_score(a):
    runs, calls = collect()
    lab = labels()
    cov_by_inst = {}
    for c in calls:
        c["side"] = lab[(c["kernel"], c["commit"])][1]
        c["covered"] = c["covered_signatures"] = None
        if not c["proof"]:
            c["proof_after"] = c["proof_after_sig"] = False
            continue
        inst = f"{c['kernel']}@{c['commit'][:8]}"
        data = json.loads((OUT / "paths" / f"{inst}.json").read_text())
        k = key_of(case_specs(c))
        cv = coverage(data, k)
        cov_by_inst.setdefault(inst, {})[k] = cv
        c["covered"], c["covered_signatures"] = cv["covered"], cv["covered_signatures"]
        c["missing"] = cv["missing"]
        c["proof_after"] = cv["covered"]
        c["proof_after_sig"] = cv["covered_signatures"]
    rows = []
    for r in runs:
        side = lab[(r["kernel"], r["commit"])][1]
        mine = [calls[i] for i in r["calls"]]
        before = proof_outcome(r["verdict"], r["proof_status"], any(c["proof"] for c in mine), side)
        assert before == r["logged_proof"], (r["run_id"], before, r["logged_proof"])
        rows.append({**{k: r[k] for k in ("set", "run_id", "instance", "verdict", "proof_status")}, "side": side,
                     "equiv_calls": len(mine), "proof_calls": sum(c["proof"] for c in mine),
                     "before": before,
                     "after": proof_outcome(r["verdict"], r["proof_status"], any(c["proof_after"] for c in mine), side),
                     "after_sig": proof_outcome(r["verdict"], r["proof_status"], any(c["proof_after_sig"] for c in mine), side)})
    groups = {"real": ("original", "expansion"), "mutants": ("original_mutants", "expansion_mutants")}
    agg = {g: {w: count([x[w] for x in rows if x["set"] in sets]) for w in ("before", "after", "after_sig")}
           for g, sets in groups.items()}
    call_agg = {}
    for g, sets in groups.items():
        cs = [c for c in calls if c["set"] in sets]
        call_agg[g] = {"calls": len(cs),
                       **{f"{w}_{side}": sum(bool(c[f]) for c in cs if c["side"] == side)
                          for w, f in (("proof_before", "proof"), ("proof_after", "proof_after"), ("proof_after_sig", "proof_after_sig"))
                          for side in ("fixed", "buggy")}}
    per_inst = defaultdict(lambda: {"runs": 0, "proof_calls": 0, "before": [], "after": [], "after_sig": []})
    for x in rows:
        if x["proof_calls"] or x["before"] or x["after"]:
            p = per_inst[x["instance"]]
            p["side"] = x["side"]
            p["runs"] += 1
            p["proof_calls"] += x["proof_calls"]
            for w in ("before", "after", "after_sig"):
                p[w].append(x[w])
    summary = {"rule": "proof requires domain paths <= case paths (paths = Triton kernels launched)",
               "aggregate_runs": agg, "aggregate_calls": call_agg, "coverage": cov_by_inst,
               "per_instance": per_inst, "runs": [x for x in rows if x["proof_calls"] or x["before"]],
               "calls_with_proof": [{k: c[k] for k in ("set", "run_id", "instance", "side", "event", "proof", "covered",
                                                       "covered_signatures", "proof_after", "proof_after_sig", "missing")}
                                    for c in calls if c["proof"]],
               "n_calls": len(calls), "n_full_runs": len(runs)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=list))
    write_tables(summary)
    print((OUT / "tables.md").read_text())


def write_tables(s):
    L = ["# Code-path coverage rule for proofs (offline re-score)", "",
         "A proof additionally requires that the symbolic cases launch every Triton kernel the real kernel launches on "
         "its in-scope domain (samples + size probes). Logged Z3 and conformance results are reused. "
         "Generated by `scripts/coverage_rescore.py`.", "",
         f"{s['n_calls']} logged equivalence_check calls in {s['n_full_runs']} full-agent runs; the rule only applies "
         "to calls that had proof=true.", "",
         "## Run-level proofs (as in the paper's tables)", "",
         "| set | rule | proofs | unclaimed proofs | false proofs | claimed but unsupported |", "|---|---|---|---|---|---|"]
    for g, a in s["aggregate_runs"].items():
        for w, name in (("before", "logged (no coverage rule)"), ("after", "with coverage rule"),
                        ("after_sig", "with coverage rule, per-call kernel sets")):
            x = a[w]
            L.append(f"| {g} | {name} | {x['proofs']} | {x['proofs_unclaimed']} | {x['false_proofs']} | {x['claimed_but_unsupported']} |")
    L += ["", "## Calls with proof=true", "",
          "| set | calls | proof calls, fixed commits | proof calls, buggy commits | after rule: fixed | after rule: buggy |",
          "|---|---|---|---|---|---|"]
    for g, a in s["aggregate_calls"].items():
        L.append(f"| {g} | {a['calls']} | {a['proof_before_fixed']} | {a['proof_before_buggy']} | "
                 f"{a['proof_after_fixed']} | {a['proof_after_buggy']} |")
    L += ["", "## Per instance (instances with a proof-bearing call)", "",
          "| instance | side | runs with a proof call | run outcome, logged | run outcome, with rule | kernels on the domain | kernels on the cases | missing (first domain spec that launches it; # domain specs) |",
          "|---|---|---|---|---|---|---|---|"]
    for inst, p in sorted(s["per_instance"].items()):
        cvs = list(s["coverage"].get(inst, {}).values())
        cv = cvs[0] if cvs else None
        fmt = lambda xs: ", ".join(f"{o or '-'}" for o in xs)  # noqa: E731
        dom = ", ".join(short(k) for k in cv["domain_kernels"]) if cv else ""
        cas = ", ".join(short(k) for k in cv["case_kernels"]) if cv else ""
        miss = "; ".join(f"{short(k)} ({cv['missing_first_seen'][k]}; {cv['missing_n_domain_specs'][k]})"
                         for k in cv["missing"]) if cv else ""
        L.append(f"| {inst} | {p['side']} | {p['runs']} | {fmt(p['before'])} | {fmt(p['after'])} | {dom} | {cas} | {miss or 'none'} |")
    L += ["", "Domain: " + "; ".join(f"{i}: {list(v.values())[0]['domain_specs']} specs ({list(v.values())[0]['domain_errors']} with errors)"
                                     for i, v in sorted(s["coverage"].items())), ""]
    (OUT / "tables.md").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("paths")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--jobs", type=int, default=3)
    sub.add_parser("score")
    a = ap.parse_args()
    {"paths": cmd_paths, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
