"""ReAct-style agent loop over OpenRouter chat completions with tool calling, with budgets and full trace logging.

    from agent.loop import run_agent
    rec = run_agent(instance, condition="full")      # "full" | "no_z3" | "static" | "full_multi" | "static_multi"

The *_multi conditions (PREREGISTRATION.md deviation 14) may submit up to 3 distinct bug claims; full_multi is told once,
after its first confirmed violation, to keep looking.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from .llm import OpenRouterClient, record_to_dict
from .prompts import AGENT, AGENT_MULTI, AGENT_NO_Z3, KEEP_LOOKING, NO_Z3_NOTE, STATIC, STATIC_MULTI, user_message
from .sandbox import ROOT, Sandbox
from .tools import FULL, NO_Z3, STATIC as STATIC_TOOLS, ToolRunner, schemas

CONDITIONS = {"full": (AGENT, FULL), "no_z3": (AGENT_NO_Z3 + NO_Z3_NOTE, NO_Z3), "static": (STATIC, STATIC_TOOLS),
              "full_multi": (AGENT_MULTI, FULL), "static_multi": (STATIC_MULTI, STATIC_TOOLS)}
MAX_CLAIMS = 3


def _confirms(name: str, out: str) -> bool:
    """A tool result that confirms a violation on the kernel: a replay that reproduces, or a replayed Z3 witness."""
    return name in ("replay", "equivalence_check") and '"reproduces": true' in out


def normalize_multi(verdict: dict) -> dict:
    """claims: up to MAX_CLAIMS dicts with a counterexample; a bare top-level counterexample counts as one claim. The
    verdict is "bug" iff at least one claim remains; counterexample/location mirror the first claim (first-claim view).
    A `claims` list (or a claim's counterexample) passed as a JSON-encoded string is parsed if it is valid JSON; one that
    does not parse counts as no claim. (In the first 48 multi-claim runs, 3 passed `claims` as a string, all with an
    unbalanced brace, so all 3 count as no claim.)"""
    raw = verdict.get("claims") or []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            raw = []
    raw = raw if isinstance(raw, list) else []
    for c in raw:
        if isinstance(c, dict) and isinstance(c.get("counterexample"), str):
            try:
                c["counterexample"] = json.loads(c["counterexample"])
            except json.JSONDecodeError:
                pass
    claims = [c for c in raw if isinstance(c, dict) and isinstance(c.get("counterexample"), dict)]
    if not claims and verdict.get("counterexample"):
        claims = [{k: verdict.get(k) for k in ("counterexample", "location", "evidence")}]
    claims = claims[:MAX_CLAIMS]
    out = {**verdict, "claims": claims}
    if claims:
        out.update(verdict="bug", counterexample=claims[0].get("counterexample"), location=claims[0].get("location"))
    elif out.get("verdict") == "bug":
        out["verdict"] = "inconclusive"  # a bug verdict without any claim cannot be scored as a detection
    return out


def run_agent(instance: dict, condition: str = "full", max_calls: int = 25, max_seconds: float = 600.0,
              client: OpenRouterClient | None = None, run_tag: str = "", log=print, keep_sandbox: bool = False) -> dict:
    sysprompt, tool_names = CONDITIONS[condition]
    sysprompt = sysprompt.format(max_calls=max_calls, max_minutes=int(max_seconds // 60))
    client = client or OpenRouterClient()
    sb = Sandbox(instance)
    runner = ToolRunner(sb)
    task_md = (sb.dir / "task" / "task.md").read_text()
    messages = [{"role": "system", "content": sysprompt},
                {"role": "user", "content": user_message(task_md, instance["kernel"])}]
    multi = condition.endswith("_multi")
    tools = schemas(tool_names, multi=multi)
    t0 = time.time()
    calls, verdict, nudges, stop_reason, gated = [], None, 0, None, False
    told_keep_looking = pending_note = False  # full_multi: the keep-looking note is sent once, after the turn's tool results
    trace = {"run_id": sb.run_id, "instance_id": instance["instance_id"], "condition": condition, "model": client.model,
             "provider_prefs": client.provider_prefs(), "max_calls": max_calls, "max_seconds": max_seconds,
             "backend": sb.backend, "events": []}
    while verdict is None:
        elapsed = time.time() - t0
        if len(calls) >= max_calls:
            stop_reason = "tool-call budget exhausted"
            break
        if elapsed >= max_seconds:
            stop_reason = "wall-clock budget exhausted"
            break
        remaining = max_calls - len(calls)
        if remaining <= 3 and not any(m.get("_budget_note") for m in messages):
            messages.append({"role": "user", "content": f"Budget: {remaining} tool calls left. Submit your verdict soon.",
                             "_budget_note": True})
        try:
            resp, rec = client.chat([{k: v for k, v in m.items() if not k.startswith("_")} for m in messages], tools=tools)
        except Exception as e:
            stop_reason = f"LLM error: {type(e).__name__}: {e}"[:300]
            trace["events"].append({"type": "llm_error", "error": stop_reason, "t": round(time.time() - t0, 2)})
            break
        msg = resp["choices"][0]["message"]
        am = {"role": "assistant", "content": msg.get("content") or ""}
        if msg.get("tool_calls"):
            am["tool_calls"] = [{"id": tc["id"], "type": "function",
                                 "function": {"name": tc["function"]["name"], "arguments": tc["function"]["arguments"]}}
                                for tc in msg["tool_calls"]]
        messages.append(am)
        trace["events"].append({"type": "assistant", "content": am["content"], "tool_calls": am.get("tool_calls"),
                                "llm": record_to_dict(rec), "t": round(time.time() - t0, 2)})
        if am["content"]:
            log(f"  [assistant] {am['content'][:300]}")
        if not am.get("tool_calls"):
            nudges += 1
            if nudges > 2:
                stop_reason = "model stopped calling tools"
                break
            messages.append({"role": "user", "content": "Continue: use the tools, and finish with submit_verdict."})
            continue
        for tc in am["tool_calls"]:
            name = tc["function"]["name"]
            try:
                args = json.loads(tc["function"]["arguments"] or "{}")
            except json.JSONDecodeError as e:
                args, out = None, json.dumps({"error": f"arguments are not valid JSON: {e}"})
            if len(calls) >= max_calls:
                out = json.dumps({"error": "tool-call budget exhausted"})
            elif args is not None and name not in tool_names:
                out = json.dumps({"error": f"unknown tool {name}"})
            elif (args is not None and name == "submit_verdict" and condition in ("full", "full_multi") and not gated
                  and not any(c["name"] == "equivalence_check" for c in calls)):
                gated = True  # the full agent's protocol: one symbolic check before a verdict (enforced once)
                out = json.dumps({"error": "protocol: call equivalence_check at least once before submit_verdict "
                                           "(see the system prompt), then submit again"})
            elif args is not None and name == "submit_verdict":
                verdict = args
                out = json.dumps({"ok": True})
            elif args is not None:
                t1 = time.time()
                out = runner.call(name, args)
                log(f"  [tool {len(calls) + 1}] {name} ({time.time() - t1:.1f}s): {out[:160]!r}")
            calls.append({"name": name, "t": round(time.time() - t0, 2), "chars": len(out)})
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": out})
            trace["events"].append({"type": "tool", "name": name, "arguments": args, "result": out,
                                    "t": round(time.time() - t0, 2)})
            if verdict is not None:
                break
            if condition == "full_multi" and not told_keep_looking and _confirms(name, out):
                told_keep_looking = True
                pending_note = True
        if verdict is None and pending_note:
            pending_note = False
            messages.append({"role": "user", "content": KEEP_LOOKING})
            trace["events"].append({"type": "harness_note", "content": KEEP_LOOKING, "t": round(time.time() - t0, 2)})
    wall = time.time() - t0
    if verdict is None:
        verdict = {"verdict": "inconclusive", "counterexample": None, "location": None,
                   "evidence": f"forced: {stop_reason}", "proof_status": "none", "forced": True}
    if multi:
        verdict = normalize_multi(verdict)
    record = {"run_id": sb.run_id, "run_tag": run_tag, "instance_id": instance["instance_id"], "kernel": instance["kernel"],
              "commit": instance["commit"], "condition": condition, "verdict": verdict, "stop_reason": stop_reason,
              "tool_calls": len(calls), "protocol_gate_fired": gated, "told_keep_looking": told_keep_looking, "tool_counts": {n: sum(c["name"] == n for c in calls) for n in tool_names},
              "wall_seconds": round(wall, 2),
              # GPU-seconds (PREREGISTRATION.md): sandboxed executions that run the kernel; free-form z3_check runs are
              # CPU-only and logged separately (equivalence_check also runs the kernel for conformance, so it counts)
              "gpu_seconds": round(sum(e["seconds"] for e in sb.exec_log if e["label"] != "z3"), 2),
              "z3_seconds": round(sum(e["seconds"] for e in sb.exec_log if e["label"] == "z3"), 2),
              "exec_seconds": round(sb.exec_seconds, 2), "backend": sb.backend,
              "usage": client.usage.totals()}
    trace["record"] = record
    tdir = ROOT / "results" / "traces"
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / f"{sb.run_id}.json").write_text(json.dumps(trace, indent=1, default=str) + "\n")
    record["trace"] = f"results/traces/{sb.run_id}.json"
    if not keep_sandbox:
        sb.cleanup()
    return record
