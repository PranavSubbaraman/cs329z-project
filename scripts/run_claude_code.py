"""Run Claude Code as the agent under test (condition claude_code, PREREGISTRATION.md deviation 15), score it, and log it.

    python scripts/run_claude_code.py --probe --instance tvd@559d33e7        # isolation check (not a benchmark run)
    python scripts/run_claude_code.py --instance tvd@39adfeef --tag cc-pilot  # one run, scored like run_agent.py

Needs the `claude` CLI, OPENROUTER_API_KEY (env or .env) and the exported tree. Appends one line per run to --runs-file
and saves the trace to results/traces/<run_id>.json (the API key is redacted). The probe writes to --probe-dir instead.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.claude_code import probe, run_claude_code  # noqa: E402
from agent.score import score  # noqa: E402
from scripts.env_report import env_record  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", required=True)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--run-index", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-score", action="store_true")
    ap.add_argument("--max-calls", type=int, default=25)
    ap.add_argument("--max-seconds", type=float, default=600)
    ap.add_argument("--keep", action="store_true", help="keep the run directory (debugging)")
    ap.add_argument("--runs-file", default=str(ROOT / "results" / "claude_code" / "runs.jsonl"))
    ap.add_argument("--trace-dir", default=None, help="where traces go (default results/traces)")
    ap.add_argument("--probe", action="store_true", help="isolation check instead of a benchmark run")
    ap.add_argument("--probe-dir", default=None, help="where the probe's trace goes (default: a temp dir)")
    a = ap.parse_args()
    insts = json.loads((ROOT / "benchmark" / "instances.json").read_text())["instances"]
    if (ROOT / "benchmark" / "mutants.json").exists():
        insts += json.loads((ROOT / "benchmark" / "mutants.json").read_text())["instances"]
    inst = {i["instance_id"]: i for i in insts}[a.instance]
    if a.probe:
        import tempfile
        d = Path(a.probe_dir or tempfile.mkdtemp(prefix="kv-cc-probe-"))
        rec = probe(inst, trace_dir=d)
        print(json.dumps({k: rec.get(k) for k in ("run_id", "tool_calls", "denied_tool_calls", "stop_reason", "wall_seconds",
                                                  "usage", "audit", "trace")}, indent=1, default=str))
        print("probe trace:", d / f"{rec['run_id']}.json")
        return
    for k in range(a.runs):
        print(f"=== {a.instance} condition=claude_code run {k + 1}/{a.runs}")
        rec = run_claude_code(inst, max_calls=a.max_calls, max_seconds=a.max_seconds, run_tag=a.tag, keep=a.keep,
                              trace_dir=Path(a.trace_dir).resolve() if a.trace_dir else None)
        rec["run_index"] = a.run_index + k
        rec["env"] = env_record()
        rec["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        if not a.no_score:
            rec["score"] = score(rec)
        Path(a.runs_file).parent.mkdir(parents=True, exist_ok=True)
        with open(a.runs_file, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        v = rec["verdict"]
        print(json.dumps({"verdict": v.get("verdict"), "location": v.get("location"),
                          "score": rec.get("score", {}).get("outcome"), "localized": rec.get("score", {}).get("localized"),
                          "tool_calls": rec["tool_calls"], "denied_tool_calls": rec["denied_tool_calls"],
                          "nudges": rec["nudges"], "stop_reason": rec["stop_reason"], "wall_s": rec["wall_seconds"],
                          "exec_s": rec["exec_seconds"], "usage": rec["usage"], "audit": rec["audit"],
                          "trace": rec["trace"]}, indent=1, default=str))


if __name__ == "__main__":
    main()
