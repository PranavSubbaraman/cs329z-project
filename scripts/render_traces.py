"""Render every run trace (results/traces/<run_id>.json) as a readable Markdown page, plus one index of all runs.

    python scripts/render_traces.py      # -> results/traces_md/<run_id>.md and results/traces_md/README.md

The JSON traces are the complete record (every model message, tool call and tool output). The Markdown pages show the
same run as a transcript: the agent's text, each tool call with its code or arguments, each tool output (long outputs
shortened, with a pointer to the JSON), the verdict and the harness-side score. Works for our agent loop's traces and
for Claude Code's (stream-json events plus the budget hook's log).
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import scripts.summarize_final as sf  # noqa: E402

TRACES = ROOT / "results" / "traces"
OUT = ROOT / "results" / "traces_md"

# (runs file, title, what it is): index order
EXPERIMENTS = [
    ("results/final/runs.jsonl", "Final evaluation: original real bugs",
     "Full agent, agent without Z3 and static review, 3 runs each on the 7 CPU-runnable commits of the original "
     "benchmark. Tables: [results/final/tables.md](../final/tables.md)."),
    ("results/final_mutants/runs.jsonl", "Final evaluation: original mutants",
     "The same three conditions on the 11 original mutants (deviation 9). Tables: "
     "[results/final/tables.md](../final/tables.md)."),
    ("results/expansion/runs.jsonl", "Expansion set: real bugs (deviation 11)",
     "11 more real bugs (22 commits), 3 runs per condition. Tables: [results/expansion/tables.md](../expansion/tables.md), "
     "pooled in [results/combined/tables.md](../combined/tables.md)."),
    ("results/expansion_mutants/runs.jsonl", "Expansion set: mutants (deviation 11)",
     "16 more mutants, 3 runs per condition. Tables: [results/expansion/tables.md](../expansion/tables.md)."),
    ("results/multi/runs.jsonl", "Multi-claim conditions (deviation 14)",
     "Full agent and static review allowed up to 3 claims: 3 runs on the 8 focus commits, then run 0 on the other 21. "
     "Tables: [results/multi/tables.md](../multi/tables.md)."),
    ("results/claude_code/runs.jsonl", "Claude Code: real bugs (deviation 15)",
     "Claude Code in place of our agent loop, same model, sandbox, task and budget, 3 runs on the 29 CPU-runnable "
     "commits. Tables: [results/claude_code/tables.md](../claude_code/tables.md)."),
    ("results/claude_code/wallclock/runs.jsonl", "Claude Code: wall-clock re-runs (deviation 15)",
     "The 6 timed-out (commit, run) pairs re-run once with 20 minutes instead of 10."),
    ("results/claude_code/mutants/runs.jsonl", "Claude Code: mutants (deviation 15)",
     "Run 0 on 19 of the 27 mutants (as far as the API budget allowed). The run marked *not scored* hit OpenRouter's "
     "credit refusal (402) partway through."),
    ("results/claude_code/mutants/runs_402.jsonl", "Claude Code: mutant runs refused by OpenRouter (not scored)",
     "First attempt: every request was refused (402) once the key's balance fell below the cost of Claude Code's "
     "128000-token output cap. No tool calls; re-run with a 16000-token cap (above)."),
    ("results/claude_code/pilot/runs.jsonl", "Claude Code: pilots (not scored)",
     "Two TVD pilot runs that debugged the runner before the batch."),
    ("results/runs.jsonl", "Midway (GPU) and development runs",
     "Midway evaluation runs (tag `midway-prelim`, reported in the midway report) and a few development runs "
     "(other tags, not reported)."),
]
COND = {"full": "Full agent", "no_z3": "Agent without Z3", "static": "Static review", "full_multi": "Full agent, multi-claim",
        "static_multi": "Static review, multi-claim", "claude_code": "Claude Code"}
OUTCOME = {"detection": "detection", "miss": "miss", "miss_unconfirmed_claim": "miss (claim did not replay)",
           "correct_no_bug": "correct no-bug", "false_alarm": "**false alarm**", "possible_new_bug": "flag (replays)",
           "inconclusive": "inconclusive"}
SANDBOX_PATH = re.compile(r"/private/tmp/kv-cc/[0-9a-f]+/[0-9a-f]+/")
KEY_PAGE = re.compile(r"https://openrouter\.ai/workspaces/[^/\s\"]+/keys/[0-9a-f]+")


def clean(s) -> str:
    s = s if isinstance(s, str) else json.dumps(s, indent=1, default=str)
    return KEY_PAGE.sub("<key settings page>", SANDBOX_PATH.sub("", s))


def compact(obj, width: int = 110, ind: str = "") -> str:
    """JSON with short lists and objects kept on one line (spec shapes, kwargs), nested ones indented."""
    one = json.dumps(obj, default=str)
    if len(one) + len(ind) <= width or not isinstance(obj, (dict, list)) or not obj:
        return one
    nxt = ind + "  "
    if isinstance(obj, dict):
        items = [f"{nxt}{json.dumps(k)}: {compact(v, width, nxt).lstrip()}" for k, v in obj.items()]
        return "{\n" + ",\n".join(items) + "\n" + ind + "}"
    return "[\n" + ",\n".join(nxt + compact(v, width, nxt).lstrip() for v in obj) + "\n" + ind + "]"


def as_json(text: str) -> str:
    """A tool output that is JSON, printed compactly; anything else unchanged."""
    try:
        return compact(json.loads(text))
    except (json.JSONDecodeError, TypeError):
        return text


def args_blocks(args) -> list[str]:
    """Tool arguments: string values with line breaks (code, solver models) as Python blocks, the rest as JSON."""
    if not isinstance(args, dict):
        return [fence(short(compact(args), 60), "json")]
    code = {k: v for k, v in args.items() if isinstance(v, str) and "\n" in v}
    rest = {k: v for k, v in args.items() if k not in code}
    out = []
    for k, v in code.items():
        out += [f"`{k}`:", "", fence(clean(v), "python"), ""]
    if rest:
        out.append(fence(short(compact(rest), 60), "json"))
    return out


def fence(text: str, lang: str = "") -> str:
    n = max([3] + [len(m) + 1 for m in re.findall(r"`{3,}", text)])
    return f"{'`' * n}{lang}\n{text.rstrip()}\n{'`' * n}"


def short(text: str, max_lines: int = 40, max_chars: int = 4000) -> str:
    text = clean(text)
    lines = text.splitlines()
    out, cut = lines[:max_lines], len(lines) - max_lines
    s = "\n".join(out)
    if len(s) > max_chars:
        s, cut = s[:max_chars], max(cut, 1)
    if cut > 0 or len(text) > len(s) + 1:
        s += f"\n[... shortened: {max(cut, 0)} more lines; full output in the JSON trace]"
    return s


def label(rec: dict) -> dict:
    kernel, commit = rec["instance_id"].split("@")
    try:
        pair, side = sf.side_info(commit, kernel)
    except Exception:
        return {"pair": "", "side": "", "cls": ""}
    return {"pair": pair.get("pair_id", "").split("_")[0], "side": side, "cls": pair.get("bug_class", "")}


def header(t: dict, rec: dict | None, src: str | None) -> list[str]:
    rec = rec or t.get("record") or {}
    lab = label(rec) if rec.get("instance_id") else {"pair": "", "side": "", "cls": ""}
    s, u = rec.get("score") or {}, rec.get("usage") or {}
    rid = t["run_id"]
    L = [f"# Run `{rid}`: {COND.get(t['condition'], t['condition'])} on `{t['instance_id']}`", "",
         f"[All runs](README.md) · [raw JSON trace](../traces/{rid}.json)" + (f" · run record in `{src}`" if src else ""), "",
         "| | |", "|---|---|",
         f"| Instance | `{t['instance_id']}` ({lab['pair']}, {lab['side']} side; {lab['cls']}) |",
         f"| Condition | {COND.get(t['condition'], t['condition'])} (`{t['condition']}`) |",
         f"| Experiment tag / run index | `{rec.get('run_tag', '')}` / {rec.get('run_index', '')} |",
         f"| Model | `{t.get('model', '')}` |",
         f"| Verdict | {(rec.get('verdict') or {}).get('verdict', '')} |",
         f"| Outcome (trusted replay) | {OUTCOME.get(s.get('outcome'), s.get('outcome', 'not scored'))} |"]
    if lab["side"] == "buggy" and s:
        L.append(f"| Localized | {'yes' if s.get('localized') else 'no'} |")
    L += [f"| Tool calls / wall s / exec s | {rec.get('tool_calls', '')} / {rec.get('wall_seconds', '')} / "
          f"{rec.get('exec_seconds', rec.get('gpu_seconds', ''))} |",
          f"| Cost (USD) | {u.get('cost_usd', '')} |"]
    if rec.get("stop_reason"):
        L.append(f"| Stopped by | {rec['stop_reason']} |")
    return L


def verdict_block(rec: dict) -> list[str]:
    v = (rec or {}).get("verdict") or {}
    if not v:
        return []
    L = ["", "## Verdict", ""]
    claims = v.get("claims") or [v]
    for i, c in enumerate(claims, 1):
        if len(claims) > 1:
            L.append(f"**Claim {i}**")
            L.append("")
        L.append(f"- Verdict: {v.get('verdict')}" + (f"; location: `{clean(c.get('location'))}`" if c.get("location") else ""))
        if c.get("evidence"):
            L.append(f"- Evidence: {clean(c['evidence'])}")
        if c.get("counterexample"):
            L += ["- Counterexample spec:", "", fence(short(compact(c["counterexample"]), 60), "json")]
        L.append("")
    s = rec.get("score") or {}
    if s:
        L += ["## Score (harness side)", ""]
        rp = s.get("replay") or {}
        if rp:
            L.append(f"- Trusted replay on this commit: reproduces = {rp.get('reproduces')}, "
                     f"violations = {rp.get('violations')}")
        if s.get("base_replay") is not None:
            L.append(f"- Replay on the unmutated base commit (kill criterion): reproduces = "
                     f"{(s['base_replay'] or {}).get('reproduces')}")
        if s.get("claims"):
            for i, c in enumerate(s["claims"], 1):
                L.append(f"- Claim {i}: replays = {c.get('replays', (c.get('replay') or {}).get('reproduces'))}, "
                         f"localized = {c.get('localized')}")
        L.append(f"- Outcome: **{OUTCOME.get(s.get('outcome'), s.get('outcome'))}**" +
                 (f"; localized: {s.get('localized')}" if "localized" in s else ""))
    return L


def render_agent(t: dict) -> list[str]:
    L, n = ["", "## Transcript", "",
            "Our agent loop. The task prompt and tool descriptions are in [agent/prompts.py](../../agent/prompts.py) "
            "and [agent/tools.py](../../agent/tools.py)."], 0
    for e in t["events"]:
        if e["type"] == "assistant":
            if (e.get("content") or "").strip():
                L += ["", "> " + clean(e["content"]).strip().replace("\n", "\n> ")]
        elif e["type"] == "tool":
            n += 1
            args = e.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    pass
            L += ["", f"### {n}. `{e['name']}` (t = {float(e.get('t') or 0):.0f} s)", ""]
            if e["name"] == "submit_verdict":
                L.append("(verdict below)")
                continue
            if args:
                L += args_blocks(args)
            L += ["", "Output:", "", fence(short(as_json(e.get("result") or "")))]
    return L


def render_cc(t: dict) -> list[str]:
    hooked = {c.get("id") for c in t.get("hook_calls", [])}
    denied = {c.get("id") for c in t.get("hook_calls", []) if c.get("denied")}
    L, n = ["", "## Transcript", "",
            "Claude Code (headless). Its own system prompt plus our task text (under *Prompts* at the end); tools Bash, "
            "Read, Grep, Glob, Write, Edit. Calls are numbered as the budget hook counted them; calls Claude Code "
            "rejected itself never ran and are not counted. Thinking text is not returned by the API."], 0
    for k, inv in enumerate(t["invocations"]):
        if k:
            L += ["", "---", "", "*Claude Code stopped without a verdict; the runner resumed the session with:* "
                  "\"Continue: use the tools, and finish by writing scratch/verdict.json.\""]
        for e in inv["events"]:
            ev = e["event"]
            m = ev.get("message")
            if ev.get("type") == "result":
                if ev.get("is_error") or ev.get("terminal_reason") == "api_error":
                    L += ["", f"**Session ended with an API error:** {clean(str(ev.get('result')))[:400]}"]
                continue
            if not isinstance(m, dict) or not isinstance(m.get("content"), list):
                continue
            for b in m["content"]:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "text" and b.get("text", "").strip() and m.get("model") != "<synthetic>":
                    L += ["", "> " + clean(b["text"]).strip().replace("\n", "\n> ")]
                elif b.get("type") == "tool_use":
                    inp = b.get("input") or {}
                    if b["id"] in hooked:
                        n += 1
                        tag = f"{n}. `{b['name']}`" + (" (denied by the budget hook)" if b["id"] in denied else "")
                    else:
                        tag = f"`{b['name']}` (rejected by Claude Code before running; not counted)"
                    L += ["", f"### {tag} (t = {float(e.get('t') or 0):.0f} s)", ""]
                    if b["name"] == "Bash":
                        if inp.get("description"):
                            L.append(f"*{clean(inp['description'])}*")
                            L.append("")
                        L.append(fence(clean(inp.get("command", "")), "bash"))
                    elif b["name"] == "Write":
                        L += [f"Writes `{clean(inp.get('file_path', ''))}`:", "",
                              fence(clean(inp.get("content", "")), "json" if str(inp.get("file_path", "")).endswith(".json")
                                    else "python")]
                    elif b["name"] == "Read":
                        L.append(f"Reads `{clean(inp.get('file_path', ''))}`" +
                                 (f" (offset {inp.get('offset')}, limit {inp.get('limit')})" if inp.get("offset") else ""))
                    else:
                        L.append(fence(short(compact(inp), 40), "json"))
                elif b.get("type") == "tool_result":
                    c = b.get("content")
                    c = c if isinstance(c, str) else "\n".join(x.get("text", "") for x in c or [] if isinstance(x, dict))
                    note = " (Claude Code moved this command to the background)" if "moved to the background" in c else ""
                    L += ["", f"Output{note}:", "", fence(short(as_json(c), 30, 3000))]
    L += ["", "## Prompts", "", "<details><summary>Task text appended to Claude Code's system prompt</summary>", "",
          fence(clean(t.get("system_prompt_append", ""))), "", "</details>", "",
          "<details><summary>User message</summary>", "", fence(clean(t.get("user_prompt", ""))), "", "</details>"]
    return L


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    recs = {}
    for f, *_ in EXPERIMENTS:
        p = ROOT / f
        if p.exists():
            for l in p.read_text().splitlines():
                if l.strip():
                    r = json.loads(l)
                    recs[r["run_id"]] = (f, r)
    traces = sorted(TRACES.glob("*.json"))
    rendered = set()
    for p in traces:
        t = json.loads(p.read_text())
        src, rec = recs.get(t["run_id"], (None, None))
        L = header(t, rec, src)
        L += render_cc(t) if "invocations" in t else render_agent(t)
        L += verdict_block(rec or t.get("record") or {})
        (OUT / f"{t['run_id']}.md").write_text("\n".join(L) + "\n")
        rendered.add(t["run_id"])

    I = ["# All runs", "",
         "Every LLM run in the study, grouped by experiment. Each row links to a readable transcript (Trace) and to the "
         "complete JSON record (Raw). Generated by [scripts/render_traces.py](../../scripts/render_traces.py).", "",
         "Outcomes are scored by the harness, not the agent: a claim counts only if its counterexample replays in a "
         "fresh process on the commit (and, for a mutant, not on its unmutated base commit).", "",
         "- **detection**: bug verdict on a buggy commit whose counterexample replays.",
         "- **miss** / **miss (claim did not replay)**: no bug found, or a bug claim whose counterexample does not replay.",
         "- **correct no-bug**: no-bug verdict on a fixed commit.",
         "- **flag (replays)**: bug verdict on a fixed commit whose counterexample replays. These are real bugs still "
         "present on the fixed commit (co-resident bugs), not false alarms.",
         "- **false alarm**: bug verdict on a fixed commit whose counterexample does not replay.",
         "- **Localized**: the reported location overlaps the lines the maintainers' fix changed (for a mutant, the "
         "mutated line).", "",
         "Instance ids are `kernel@commit`; pair ids (P1-P5, B5, E1-E11, N1, mutNN) are as in the report.", ""]
    I += ["## Experiments", ""] + [f"- [{title}](#{re.sub(r'[^a-z0-9 -]', '', title.lower()).replace(' ', '-')})"
                                    f" ({sum(1 for s, _ in recs.values() if s == f)} runs)" for f, title, _ in EXPERIMENTS
                                    if (ROOT / f).exists()]
    for f, title, desc in EXPERIMENTS:
        rows = [r for s, r in recs.values() if s == f]
        if not rows:
            continue
        lab = {r["run_id"]: label(r) for r in rows}
        rows.sort(key=lambda r: (lab[r["run_id"]]["pair"], lab[r["run_id"]]["side"], r["instance_id"], r["condition"],
                                 r.get("run_index", 0)))
        c = Counter((r.get("score") or {}).get("outcome", "not scored") for r in rows)
        I += ["", f"## {title}", "", desc, "", f"Raw records: [`{f}`](../../{f}). Outcomes: " +
              ", ".join(f"{OUTCOME.get(k, k).strip('*')} {v}" for k, v in c.most_common()) + ".", "",
              "| Pair | Instance | Side | Condition | Run | Outcome | Localized | Calls | $ | Trace | Raw |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            s, la, rid = r.get("score") or {}, lab[r["run_id"]], r["run_id"]
            loc = ("yes" if s.get("localized") else "no") if la["side"] == "buggy" and s else ""
            cost = (r.get("usage") or {}).get("cost_usd")
            I.append(f"| {la['pair']} | `{r['instance_id']}` | {la['side']} | {COND.get(r['condition'], r['condition'])} | "
                     f"{r.get('run_index', '')} | {OUTCOME.get(s.get('outcome'), s.get('outcome', 'not scored'))} | {loc} | "
                     f"{r.get('tool_calls', '')} | {'' if cost is None else f'{cost:.3f}'} | "
                     + (f"[read]({rid}.md)" if rid in rendered else "no trace") + " | "
                     + (f"[json](../traces/{rid}.json)" if rid in rendered else "") + " |")
    extra = sorted(rendered - set(recs))
    if extra:
        I += ["", "## Traces without a run record", "",
              "Demo and offline-test runs, not part of any result: " + ", ".join(f"[{x}]({x}.md)" for x in extra) + "."]
    (OUT / "README.md").write_text("\n".join(I) + "\n")
    print(f"rendered {len(rendered)} traces; index lists {len(recs)} run records -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
