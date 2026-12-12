"""Harness-side scoring of one run record (identical for every method; see PREREGISTRATION.md).

Every bug claim is replayed with the trusted oracle on the instance's own exported tree (scripts/harness/replay_claim.py,
in a subprocess). Labels and fix-diff lines come from harness_only/labels.json and never reach the agent.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def labels():
    pairs = json.loads((ROOT / "harness_only" / "labels.json").read_text())["pairs"]
    mut = ROOT / "harness_only" / "mutants" / "labels.json"
    if mut.exists():  # mechanically generated mutants (scripts/mutants/), scored with the kill criterion
        pairs = pairs + json.loads(mut.read_text())["pairs"]
    side = {}  # keyed by (kernel, commit): one commit can be an instance of two kernels (e.g. c46f7937)
    for p in pairs:
        side[(p["kernel"], p["buggy"])] = (p, "buggy")
        if p.get("fixed"):
            side[(p["kernel"], p["fixed"])] = (p, "fixed")
    return side


def trusted_replay(kernel: str, commit: str, spec: dict, timeout: float = 600) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(spec, f)
        path = f.name
    env = {**os.environ, "KV_KERNEL": kernel, "KV_TASK_DIR": str(ROOT / "benchmark" / "kernels" / kernel)}
    py = os.environ.get("KV_PY", str(ROOT / (".venv-gpu" if (ROOT / ".venv-gpu").exists() else ".venv") / "bin" / "python"))
    try:
        p = subprocess.run([str(ROOT / "scripts" / "harness" / "in_tree.sh"), commit[:8], py,
                            str(ROOT / "scripts" / "harness" / "replay_claim.py"), path],
                           capture_output=True, text=True, timeout=timeout, env=env, cwd=ROOT)
        for line in p.stdout.splitlines()[::-1]:
            if line.startswith("RESULT "):
                return json.loads(line[7:])
        return {"reproduces": False, "replay_error": (p.stderr or p.stdout)[-1500:]}
    except subprocess.TimeoutExpired:
        return {"reproduces": False, "replay_error": "trusted replay timed out"}
    finally:
        os.unlink(path)


def _trace_tools(trace_path):
    if not trace_path or not (ROOT / trace_path).exists():
        return []
    out = []
    for e in json.loads((ROOT / trace_path).read_text()).get("events", []):
        if e.get("type") != "tool":
            continue
        try:
            r = json.loads(e.get("result") or "{}")
        except Exception:
            r = {}
        out.append((e["name"], e.get("arguments"), r))
    return out


def symbolic_summary(trace_path: str | None) -> dict:
    """What the solver tools did in a run (harness-side, from the trace; the agent's own claims are not trusted).
    A proof is credited only from an equivalence_check whose result has proof=true: Z3 UNSAT on every case AND both
    conformance checks passing for the SAME model source, with every differentiable argument compared."""
    ev = {"equiv_calls": 0, "equiv_proof": False, "equiv_sat": 0, "equiv_unsat_cases": 0, "witness_replayed": False,
          "kernel_conformance_fail": 0, "z3_calls": 0, "z3_sat": False, "z3_unsat": False, "conformance_calls": 0}
    for name, _args, r in _trace_tools(trace_path):
        if name == "equivalence_check":
            ev["equiv_calls"] += 1
            res = r.get("result") or {}
            if res.get("proof"):
                ev["equiv_proof"] = True
            for c in res.get("cases", []):
                ev["equiv_sat"] += c.get("z3") == "sat"
                ev["equiv_unsat_cases"] += c.get("z3") == "unsat"
                if (c.get("witness_replay") or {}).get("reproduces"):
                    ev["witness_replayed"] = True
            if (res.get("kernel_conformance") or {}).get("conformance") == "fail":
                ev["kernel_conformance_fail"] += 1
        elif name == "z3_check":
            ev["z3_calls"] += 1
            z = (r.get("z3") or {}).get("result")
            ev["z3_sat"] |= z == "sat"
            ev["z3_unsat"] |= z == "unsat"
        elif name == "conformance_check":
            ev["conformance_calls"] += 1
    return ev


def localized(location: str | None, pair: dict) -> bool | None:
    if not location:
        return False
    m = re.search(r"(src/liger_kernel/[\w/.\-]+\.py):(\d+)", location)
    if not m:
        return False
    f, line = m.group(1), int(m.group(2))
    return any(lo <= line <= hi for lo, hi in pair.get("fix_lines", {}).get(f, []))


def score(record: dict) -> dict:
    pair, side = labels()[(record["kernel"], record["commit"])]
    v = record["verdict"] or {}
    verdict = v.get("verdict", "inconclusive")
    out = {"pair_id": pair["pair_id"], "bug_class": pair["bug_class"], "side": side, "verdict": verdict}
    if verdict == "bug":
        ce = v.get("counterexample")
        rep = trusted_replay(record["kernel"], record["commit"], ce) if isinstance(ce, dict) and ce else \
            {"reproduces": False, "replay_error": "no counterexample given"}
        out["replay"] = rep
        replays = bool(rep.get("reproduces"))
        if side == "buggy" and replays and pair.get("base_commit"):
            # mutant: kill criterion (the claim must not also replay on the unmutated base commit)
            base = trusted_replay(record["kernel"], pair["base_commit"], ce)
            out["base_replay"] = {"reproduces": base.get("reproduces"), "violations": base.get("violations")}
            new = sorted(set(rep.get("violations") or []) - set(base.get("violations") or []))
            out["new_violations"] = new
            if not new:  # every violation of the claim is already present on the base commit
                replays = False
                out["outcome"] = "miss_preexisting_bug"
        if side == "buggy" and "outcome" not in out:
            out["outcome"] = "detection" if replays else "miss_unconfirmed_claim"
            out["localized"] = localized(v.get("location"), pair) if replays else False
        elif side == "buggy":
            out["localized"] = False
        else:
            out["outcome"] = "possible_new_bug" if replays else "false_alarm"
            if replays:
                out["known_other_bugs_here"] = pair.get("known_other_bugs", {}).get(record["commit"][:8], [])
    elif verdict == "no_bug":
        out["outcome"] = "miss" if side == "buggy" else "correct_no_bug"
    else:
        out["outcome"] = "miss" if side == "buggy" else "inconclusive"
    ps = v.get("proof_status")
    sym = symbolic_summary(record.get("trace"))
    out["symbolic"] = sym
    if ps == "sat":
        out["sat_supported_by_trace"] = sym["equiv_sat"] > 0 or sym["z3_sat"]
    if verdict == "no_bug" and ps == "unsat_with_conformance":
        if sym["equiv_proof"]:
            out["proof"] = "proof" if side == "fixed" else "false_proof"
        else:
            out["proof"] = "claimed_but_unsupported"
    elif verdict == "no_bug" and sym["equiv_proof"]:
        out["proof"] = ("proof" if side == "fixed" else "false_proof") + "_not_claimed"
    if out.get("outcome") == "detection":
        out["detection_via_z3_witness"] = sym["witness_replayed"]
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Multi-claim conditions (PREREGISTRATION.md deviation 14): up to 3 claims per run, each scored like a single claim.
# ---------------------------------------------------------------------------------------------------------------------
def score_claim(kernel: str, commit: str, pair: dict, side: str, claim: dict) -> dict:
    """One claim: trusted replay of its counterexample (+ the kill criterion for mutants), localization on buggy commits."""
    ce = claim.get("counterexample")
    rep = trusted_replay(kernel, commit, ce) if isinstance(ce, dict) and ce else \
        {"reproduces": False, "replay_error": "no counterexample given"}
    out = {"replay": rep, "location": claim.get("location")}
    replays = bool(rep.get("reproduces"))
    if side == "buggy" and replays and pair.get("base_commit"):
        base = trusted_replay(kernel, pair["base_commit"], ce)
        out["base_replay"] = {"reproduces": base.get("reproduces"), "violations": base.get("violations")}
        if not sorted(set(rep.get("violations") or []) - set(base.get("violations") or [])):
            replays = False
            out["preexisting"] = True
    out["replays"] = replays
    out["localized"] = localized(claim.get("location"), pair) if side == "buggy" and replays else False
    return out


def _single_outcome(side: str, verdict: str, claim_score: dict | None) -> str:
    """The single-claim outcome of score(), from one scored claim (None: no claim)."""
    if claim_score is not None:
        if side == "buggy":
            return "detection" if claim_score["replays"] else (
                "miss_preexisting_bug" if claim_score.get("preexisting") else "miss_unconfirmed_claim")
        return "possible_new_bug" if claim_score["replays"] else "false_alarm"
    if verdict == "no_bug":
        return "miss" if side == "buggy" else "correct_no_bug"
    return "miss" if side == "buggy" else "inconclusive"


def score_multi(record: dict) -> dict:
    pair, side = labels()[(record["kernel"], record["commit"])]
    v = record["verdict"] or {}
    claims = v.get("claims") or []
    cs = [score_claim(record["kernel"], record["commit"], pair, side, c) for c in claims]
    rep = [c["replays"] for c in cs]
    out = {"pair_id": pair["pair_id"], "bug_class": pair["bug_class"], "side": side, "verdict": v.get("verdict", "inconclusive"),
           "n_claims": len(cs), "claims": cs, "replaying_claims": sum(rep), "unconfirmed_claims": len(rep) - sum(rep)}
    if side == "buggy":
        out["outcome"] = "detection" if any(rep) else _single_outcome(side, out["verdict"], cs[0] if cs else None)
        out["localized"] = any(c["localized"] for c in cs)
    else:
        out["false_alarm"] = any(not r for r in rep)   # at least one claim that does not replay
        out["flag"] = any(rep)                          # at least one claim that replays: a real bug on the fixed commit
        out["outcome"] = ("false_alarm" if out["false_alarm"] else "possible_new_bug" if out["flag"]
                          else _single_outcome(side, out["verdict"], None))
        if out["flag"]:
            out["known_other_bugs_here"] = pair.get("known_other_bugs", {}).get(record["commit"][:8], [])
    out["first_claim"] = {"outcome": _single_outcome(side, out["verdict"], cs[0] if cs else None),
                          "localized": bool(cs and cs[0]["localized"])}
    sym = symbolic_summary(record.get("trace"))
    out["symbolic"] = sym
    ps = v.get("proof_status")
    if out["verdict"] == "no_bug" and ps == "unsat_with_conformance":
        out["proof"] = ("proof" if side == "fixed" else "false_proof") if sym["equiv_proof"] else "claimed_but_unsupported"
    elif out["verdict"] == "no_bug" and sym["equiv_proof"]:
        out["proof"] = ("proof" if side == "fixed" else "false_proof") + "_not_claimed"
    return out
