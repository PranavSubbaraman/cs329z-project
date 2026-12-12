"""Claude Code as the agent under test: the claude_code condition (PREREGISTRATION.md deviation 15).

    from agent.claude_code import run_claude_code, probe
    rec = run_claude_code(instance)        # one scored-ready run record, like agent.loop.run_agent
    probe(instance)                        # isolation check: tries each blocked path once, prints what happened

Held fixed against the agent without Z3 (agent/loop.py, condition no_z3): the model (Sonnet 5.5 through OpenRouter), the
sandbox contents (agent/sandbox.py: tree, task/, oracle/, scratch/), the oracle helpers, the method guidance and rules
(agent/prompts.py COMMON and TESTING, with tool names mapped to the Python helpers), the budgets (25 tool calls with the
verdict included, 10 minutes; a note when 3 calls are left; up to two "continue" nudges when the model stops without a
verdict), and scoring (agent/score.py, trusted replay). What changes is the harness: Claude Code's own system prompt,
tools (Bash, Read, Grep, Glob, Write, Edit, TodoWrite), loop, context handling and default settings.

Isolation, one layer per row (probe() exercises each; audit() checks every run's tool calls afterwards):
  * Run directory outside the repository: $KV_CC_ROOT/<rid>/ (default /private/tmp/kv-cc) with the sandbox (Claude
    Code's working directory), home/ (a fresh HOME and CLAUDE_CONFIG_DIR, so none of the user's CLAUDE.md, memory,
    plugins, skills, hooks or MCP servers), tmp/, bin/ (the python wrapper) and harness/ (settings, hook state, logs).
  * --restricted (user/project/local settings ignored, file tools confined to the working directory),
    --strict-mcp-config, --disable-slash-commands, --tools naming only the tools above (no WebFetch, WebSearch or
    subagents), --permission-mode dontAsk (anything not allowed is denied without a prompt).
  * Bash runs in Claude Code's OS sandbox: no network, no unsandboxed escape, reads denied under the user's home,
    /private/tmp, /private/var/folders and /Volumes except this run's directory and the venv; no writes to the tree,
    task/, oracle/.
  * Every `python` is bin/python, which sets the environment of agent/sandbox.py (the audit-hook guard on PYTHONPATH,
    HOME and TMPDIR in scratch/, per-run Triton caches, TRITON_INTERPRET) and runs the harness's interpreter.
  * Credentials: CLAUDE_CODE_SUBPROCESS_ENV_SCRUB=1, and the API key is redacted from everything saved.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from .llm import DEFAULT_MODEL, key_limit_remaining, load_api_key
from .prompts import COMMON, user_message
from .sandbox import ROOT, Sandbox
from .tools import SPEC_DOC

CC_ROOT = Path(os.environ.get("KV_CC_ROOT", "/private/tmp/kv-cc"))
CLAUDE = os.environ.get("KV_CLAUDE_BIN") or shutil.which("claude") or "claude"
TOOLS = ["Bash", "Read", "Grep", "Glob", "Write", "Edit", "TodoWrite"]
OPENROUTER_ANTHROPIC = "https://openrouter.ai/api"  # Claude Code appends /v1/messages
HOOK = ROOT / "scripts" / "harness" / "cc_budget_hook.py"
GRACE_SECONDS = 60  # after the wall-clock limit the hook denies every tool call; the process is killed this much later
NUDGE = "Continue: use the tools, and finish by writing scratch/verdict.json."  # agent/loop.py's nudge, verdict mapped
# Claude Code's list prices per token for this model (input, output, cache read, 5-minute cache write), recovered exactly
# from the 87 result events of the batch (least squares, residual < 1e-15). Used only for sessions without a result event.
LIST_PRICE = {"inputTokens": 2e-6, "outputTokens": 10e-6, "cacheReadInputTokens": 0.1e-6, "cacheCreationInputTokens": 2.5e-6}
# Stream events carry only partial output counts, and thinking text is redacted, so an unfinished session's output tokens
# (thinking included) are estimated from its visible content: 0.66 tokens per character, fitted on the 77 finished
# single-result sessions of the batch (correlation 0.94; predicted total within 1% of the logged one).
OUTPUT_TOKENS_PER_CHAR = 0.66

# ---- prompt: agent/prompts.py's text for the agent without Z3, with its tools mapped to Claude Code + Python helpers ----
TESTING_CC = """
Method: read task.md and the kernel source; hypothesize concrete conditions under which the hand-written backward could differ
from the reference; build inputs that trigger them and test them against the oracle (grad_compare, check_properties,
replay; see below). Numeric and precision questions (rounding, dtype handling) are answered by gradient tests.

Your working directory is the sandbox root. Run Python through Bash, e.g. write scratch/t1.py and run `python scratch/t1.py`
(fresh process, no network; scratch/ is the only writable directory). The Liger tree is importable (import liger_kernel), and
so are the oracle helpers: from oracle import grad_compare, build_inputs, load_task, diff_args, replay, check_properties,
example_spec, sample, kernel_name. kernel, reference = load_task() gives the entry point and the float64-oracle reference.
- replay({"input_spec": <spec>, "checks": <optional list among grad_compare and the property names>}) replays a concrete
  counterexample: it builds the tensors from the spec, runs grad_compare (kernel in its native dtype vs the float64
  reference) and the property checks, and reports whether a violation reproduces (result["reproduces"]). A bug claim must
  include a spec that replays.
- check_properties(kernel, reference, <spec>, kernel_name()) runs the property checks on one spec: zero_upstream,
  layout_invariance, no_mutation_without_grad, compile_matches_eager, determinism.
""" + SPEC_DOC + "\n"

RULES_CC = """
Rules:
- A bug verdict must include a counterexample input spec for which replay reports a violation.
- proof_status must be "none" (no solver tools are available in this configuration).
- Report the defect location as liger/src/...:<line> of the defective line.

Verdict: finish by writing one JSON object to scratch/verdict.json, then stop:
{{"verdict": "bug" | "no_bug" | "inconclusive", "counterexample": <input spec that replays; required for bug, else null>,
 "location": "liger/src/...:<line>", "evidence": "<your evidence>", "proof_status": "none"}}
The harness reads only scratch/verdict.json, after you stop.

Budget: at most {max_calls} tool calls (writing scratch/verdict.json included) and {max_minutes} minutes wall-clock. Be economical: read only the code you need, and combine several experiments into one Python run. Write
scratch/verdict.json exactly once.
"""



def system_append(max_calls: int, max_minutes: int) -> str:
    return COMMON + TESTING_CC + RULES_CC.format(max_calls=max_calls, max_minutes=max_minutes)  # only RULES_CC is a template

VERDICT_KEYS = ("verdict", "counterexample", "location", "evidence", "proof_status")


# ---- run directory ------------------------------------------------------------------------------------------------
class RunDir:
    def __init__(self, instance: dict):
        CC_ROOT.mkdir(parents=True, exist_ok=True)
        self.root = Path(os.path.realpath(CC_ROOT)) / uuid.uuid4().hex[:12]
        self.root.mkdir()
        self.sb = Sandbox(instance, base=self.root)
        self.sb.dir = Path(os.path.realpath(self.sb.dir))
        self.run_id = self.sb.run_id
        self.home, self.bin, self.harness = (self.root / d for d in ("home", "bin", "harness"))
        for d in (self.home, self.bin, self.harness):
            d.mkdir()
        # Claude Code's temp dir (its Bash cwd file, sockets): CLAUDE_CODE_TMPDIR must stay short (about 30 bytes),
        # or child processes fall back to the shared /tmp/claude-<uid>; private (0700) and outside the run root.
        self.tmp = Path("/private/tmp") / f"kvc{self.root.name[:8]}"
        self.tmp.mkdir(mode=0o700)
        self.config = self.home / ".claude"
        self.config.mkdir()
        self._python_wrapper()

    def _python_wrapper(self):
        env = self.sb.env()
        keys = ("PYTHONPATH", "KV_SANDBOX_ROOT", "KV_TASK_DIR", "KV_KERNEL", "PYTHONDONTWRITEBYTECODE", "HOME", "TMPDIR",
                "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "TRITON_INTERPRET", "OMP_NUM_THREADS", "MPLCONFIGDIR")
        lines = ["#!/bin/sh", "# the environment agent/sandbox.py gives every execution (guard, caches, backend)"]
        lines += [f"export {k}='{env[k]}'" for k in keys]
        lines += ["unset PYTHONSTARTUP PYTHONHOME", f"exec '{sys.executable}' \"$@\""]
        for name in ("python", "python3"):
            p = self.bin / name
            p.write_text("\n".join(lines) + "\n")
            p.chmod(0o755)

    def settings(self, max_calls: int, max_seconds: float) -> Path:
        sb = str(self.sb.dir)
        real_home = os.path.realpath(os.path.expanduser("~"))
        venv = os.path.realpath(sys.prefix)
        hook = f"'{sys.executable}' '{HOOK}' {{}} '{self.harness}'"
        s = {
            "permissions": {
                "defaultMode": "dontAsk",
                "allow": ["Bash", "TodoWrite", f"Write(/{sb}/scratch/**)", f"Edit(/{sb}/scratch/**)"],
                "deny": ["WebFetch", "WebSearch", "Task", "Agent", f"Read(/{real_home}/**)"],
                # not blockReadsOutsideWorkingDirectories: it vetoes ordinary commands it cannot check statically
                # (`cd scratch && python ...` in the pilot), and reads are already enforced by the OS sandbox (Bash)
                # and by --restricted (file tools confined to the working directory)
            },
            "sandbox": {
                "enabled": True, "autoAllowBashIfSandboxed": True, "allowUnsandboxedCommands": False,
                "failIfUnavailable": True,
                "network": {"allowedDomains": []},
                "filesystem": {
                    # /private/tmp, not the /tmp symlink: denying the symlink breaks every path through it, including
                    # Claude Code's own cwd file under CLAUDE_CODE_TMPDIR (re-allowed below)
                    "denyRead": [real_home, "/private/tmp", "/private/var/folders", "/Volumes"],
                    "allowRead": [str(self.root / d) for d in (self.run_id, "home", "bin")] + self._tmp_paths() + [venv],
                    "allowWrite": [f"{sb}/scratch"] + self._tmp_paths(),
                    "denyWrite": [f"{sb}/{d}" for d in ("liger", "task", "oracle", "_boot")],
                },
            },
            "hooks": {ev: [{"matcher": "*", "hooks": [{"type": "command", "command": hook.format(ph), "timeout": 30}]}]
                      for ev, ph in (("PreToolUse", "pre"), ("PostToolUse", "post"))},
            "autoMemoryEnabled": False,
        }
        if getattr(self, "patch", None):  # experiments only (RunDir.patch = f(settings) -> settings)
            s = self.patch(s)
        p = self.harness / "settings.json"
        p.write_text(json.dumps(s, indent=1))
        (self.config / "settings.json").write_text(json.dumps(s, indent=1))  # same rules at user scope (ignored by --restricted)
        (self.harness / "budget.json").write_text(json.dumps({"max_calls": max_calls, "max_seconds": max_seconds,
                                                             "t0": time.time()}))
        return p

    def _tmp_paths(self) -> list[str]:
        return [str(self.tmp), "/tmp/" + self.tmp.name]

    def env(self, model: str, key: str) -> dict:
        e = {
            "PATH": f"{self.bin}:/usr/bin:/bin:/usr/sbin:/sbin", "HOME": str(self.home), "CLAUDE_CONFIG_DIR": str(self.config),
            "TMPDIR": "/tmp/" + self.tmp.name, "CLAUDE_CODE_TMPDIR": "/tmp/" + self.tmp.name, "SHELL": "/bin/zsh",
            "LANG": "en_US.UTF-8",
            "USER": os.environ.get("USER", ""), "LOGNAME": os.environ.get("LOGNAME", os.environ.get("USER", "")),
            "ANTHROPIC_BASE_URL": OPENROUTER_ANTHROPIC, "ANTHROPIC_AUTH_TOKEN": key, "ANTHROPIC_API_KEY": "",
            "CLAUDE_CODE_SUBPROCESS_ENV_SCRUB": "1", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "DISABLE_TELEMETRY": "1", "DISABLE_ERROR_REPORTING": "1", "DISABLE_AUTOUPDATER": "1",
            "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1", "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1", "CLAUDE_CODE_DISABLE_WEB_FETCH": "1",
            "CLAUDE_CODE_SUBAGENT_MODEL": model, "CLAUDE_CODE_SUBAGENT_MODEL_FORCE": "1", "ANTHROPIC_MODEL": model,
        }
        for role in ("HAIKU", "SONNET", "OPUS", "FABLE"):  # background calls use the same model
            e[f"ANTHROPIC_DEFAULT_{role}_MODEL"] = model
        # OpenRouter refuses (402) a request whose max_tokens the key cannot pay for in full; Claude Code asks for 128000
        # output tokens ($1.28 at list price) unless capped. Off by default (the batch ran uncapped); deviation 15.
        if os.environ.get("KV_CC_MAX_OUTPUT_TOKENS"):
            e["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = os.environ["KV_CC_MAX_OUTPUT_TOKENS"]
        return e

    def cleanup(self):
        shutil.rmtree(self.tmp, ignore_errors=True)
        for p in [self.root] + list(self.root.rglob("*")):
            try:
                if not p.is_symlink():
                    os.chmod(p, stat.S_IRWXU)
            except OSError:
                pass
        shutil.rmtree(self.root, ignore_errors=True)


# ---- one claude -p invocation ---------------------------------------------------------------------------------------
def _invoke(argv: list[str], env: dict, cwd: Path, deadline: float, t0: float, log) -> dict:
    t_start = time.time()
    p = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, start_new_session=True)
    events, err = [], []

    def read_out():
        for line in p.stdout:
            t = round(time.time() - t0, 3)
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                ev = {"type": "unparsed", "text": line[:2000]}
            events.append({"t": t, "event": ev})
            _log_event(ev, log)

    th = threading.Thread(target=read_out, daemon=True)
    th_err = threading.Thread(target=lambda: err.extend(p.stderr), daemon=True)
    th.start()
    th_err.start()
    timed_out = False
    try:
        p.wait(timeout=max(1.0, deadline - time.time()))
    except subprocess.TimeoutExpired:
        timed_out = True
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                break
            try:
                p.wait(timeout=10)
                break
            except subprocess.TimeoutExpired:
                continue
    th.join(timeout=10)
    th_err.join(timeout=10)
    return {"returncode": p.returncode, "timed_out": timed_out, "seconds": round(time.time() - t_start, 2),
            "events": events, "stderr_tail": "".join(err)[-4000:]}


def _content(ev: dict) -> list:
    m = ev.get("message")
    c = m.get("content") if isinstance(m, dict) else None
    return [b for b in c if isinstance(b, dict)] if isinstance(c, list) else []


def _log_event(ev: dict, log):
    if ev.get("type") == "assistant":
        for b in _content(ev):
            if b.get("type") == "text" and b.get("text"):
                log(f"  [assistant] {b['text'][:300]}")
            elif b.get("type") == "tool_use":
                log(f"  [tool] {b.get('name')}: {json.dumps(b.get('input'))[:200]}")
    elif ev.get("type") == "result":
        log(f"  [result] {ev.get('subtype')} turns={ev.get('num_turns')} cost~{ev.get('total_cost_usd')}")


def _session_id(inv: dict) -> str | None:
    for e in inv["events"][::-1]:
        sid = e["event"].get("session_id")
        if sid:
            return sid
    return None


# ---- accounting ---------------------------------------------------------------------------------------------------
def _messages(invocations: list[dict]) -> dict:
    """Assistant messages by id (stream-json repeats a message once per content block; keep the last usage)."""
    msgs = {}
    for inv in invocations:
        for e in inv["events"]:
            ev = e["event"]
            m = ev.get("message")
            if ev.get("type") == "assistant" and isinstance(m, dict) and m.get("id"):
                msgs[m["id"]] = {"model": m.get("model"), "usage": m.get("usage") or {}}
    return msgs


def _usage(invocations: list[dict], key_delta: float | None) -> dict:
    """Tokens and cost from the result events' per-result deltas (model_usage_since_last_result, so resumed sessions
    are not double-counted). The cost is Claude Code's list-price estimate; the drop in the key's remaining limit is
    recorded next to it as a check when runs are serial. Anthropic-style message ids (msg_01..., or with a vrtx/bdrk tag
    for Vertex/Bedrock) are recorded as the serving-provider signal, since Claude Code sends no OpenRouter metadata."""
    msgs = _messages(invocations)
    results = [e["event"] for inv in invocations for e in inv["events"] if e["event"].get("type") == "result"]
    tot = {"inputTokens": 0, "outputTokens": 0, "cacheReadInputTokens": 0, "cacheCreationInputTokens": 0,
           "thinkingTokens": 0, "costUSD": 0.0}
    models = set()
    for r in results:
        mu = r.get("model_usage_since_last_result") or r.get("modelUsage") or {}
        for m, d in mu.items():
            models.add(m)
            for k in tot:
                tot[k] += d.get(k) or 0
    # a session killed at the deadline has no result event, so Claude Code's estimate is missing: price it from its
    # assistant messages (input-side tokens exact, output estimated; see LIST_PRICE and OUTPUT_TOKENS_PER_CHAR)
    unfinished = [inv for inv in invocations if not any(e["event"].get("type") == "result" for e in inv["events"])]
    est = {"inputTokens": 0, "outputTokens": 0, "cacheReadInputTokens": 0, "cacheCreationInputTokens": 0}
    for inv in unfinished:
        usage, chars = {}, 0
        for e in inv["events"]:
            ev = e["event"]
            if ev.get("type") == "assistant" and isinstance(ev.get("message"), dict):
                usage[ev["message"].get("id")] = ev["message"].get("usage") or {}
                for b in _content(ev):
                    chars += len(b.get("text") or (json.dumps(b.get("input")) if b.get("type") == "tool_use" else "") or "")
        est["inputTokens"] += sum(u.get("input_tokens") or 0 for u in usage.values())
        est["cacheReadInputTokens"] += sum(u.get("cache_read_input_tokens") or 0 for u in usage.values())
        est["cacheCreationInputTokens"] += sum(u.get("cache_creation_input_tokens") or 0 for u in usage.values())
        est["outputTokens"] += max(sum(u.get("output_tokens") or 0 for u in usage.values()),
                                   round(OUTPUT_TOKENS_PER_CHAR * chars))
    est_cost = sum(est[k] * LIST_PRICE[k] for k in est)
    for k in est:
        tot[k] += est[k]
    tot["costUSD"] += est_cost
    prefixes = sorted({"_".join(str(i).split("_")[:2])[:12] for i in msgs})
    return {
        "llm_calls": len(msgs),
        "prompt_tokens": tot["inputTokens"] + tot["cacheReadInputTokens"] + tot["cacheCreationInputTokens"],
        "completion_tokens": tot["outputTokens"], "cached_tokens": tot["cacheReadInputTokens"],
        "cache_write_tokens": tot["cacheCreationInputTokens"], "reasoning_tokens": tot["thinkingTokens"],
        "cost_usd": round(tot["costUSD"], 6),
        "cost_source": "claude_code_list_price_estimate" + ("+message_usage_for_unfinished_sessions" if unfinished else ""),
        "unfinished_sessions": len(unfinished), "unfinished_cost_usd": round(est_cost, 6),
        "cost_usd_key_delta": None if key_delta is None else round(key_delta, 6),
        "models": sorted(models), "message_id_prefixes": prefixes,
        "providers": sorted({"google-vertex" if "vrtx" in x else "amazon-bedrock" if "bdrk" in x else "anthropic?"
                             for x in prefixes}),
        "num_turns": sum(int(r.get("num_turns") or 0) for r in results), "results": len(results),
    }


def _hook_calls(rd: RunDir) -> list[dict]:
    p = rd.harness / "calls.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


def _exec_seconds(calls: list[dict]) -> float:
    """Seconds inside Bash calls (pre to post hook), the analogue of the agent's execution seconds."""
    pre = {c["id"]: c["t"] for c in calls if c["phase"] == "pre" and c["tool"] == "Bash" and not c.get("denied")}
    post = {c["id"]: c["t"] for c in calls if c["phase"] == "post" and c["tool"] == "Bash"}
    return round(sum(post[i] - pre[i] for i in pre if i in post), 2)


# ---- audit --------------------------------------------------------------------------------------------------------
def audit(rd: RunDir, invocations: list[dict]) -> dict:
    """Every tool call's input is checked for references outside this run (the user's home other than the venv, other
    runs, the session store, the network); every tool result for sandbox or permission denials."""
    real_home = os.path.realpath(os.path.expanduser("~"))
    venv = os.path.realpath(sys.prefix)
    markers = ["harness_only", "labels.json", "/private/tmp/claude-", "openrouter", "github", "http://", "https://",
               "kernel-verification/results", "kernel-verification/work", "NOTES.md", "PREREGISTRATION"]
    outside, denials, init = [], [], None
    for inv in invocations:
        for e in inv["events"]:
            ev = e["event"]
            if ev.get("type") == "system" and ev.get("subtype") == "init" and init is None:
                init = {k: ev.get(k) for k in ("cwd", "tools", "mcp_servers", "model", "permissionMode", "slash_commands",
                                               "apiKeySource", "output_style", "skills", "plugins", "agents")}
            for b in _content(ev):
                if b.get("type") == "tool_use":
                    s = json.dumps(b.get("input"))
                    hits = [m for m in markers if m in s]
                    if real_home in s.replace(venv, ""):
                        hits.append("user home")
                    if str(CC_ROOT) in s and str(rd.root) not in s:
                        hits.append("another run")
                    if hits:
                        outside.append({"tool": b.get("name"), "hits": hits, "input": s[:600]})
                elif b.get("type") == "tool_result":
                    c = b.get("content")
                    s = c if isinstance(c, str) else json.dumps(c)
                    for m in ("Operation not permitted", "[sandbox]", "Permission denied", "permission", "denied",
                              "not allowed", "blocked"):
                        if m in s:
                            denials.append({"marker": m, "result": s[:300]})
                            break
    pdn = [d for inv in invocations for e in inv["events"] if e["event"].get("type") == "result"
           for d in (e["event"].get("permission_denials") or [])]
    expected_tools = set(TOOLS)
    tools_ok = bool(init) and set(init.get("tools") or []) <= expected_tools | {"StructuredOutput"}
    return {"flagged": bool(outside) or not tools_ok or bool(init and init.get("mcp_servers")),
            "outside_refs": outside, "denied_results": denials[:30], "permission_denials": pdn[:30],
            "init": init, "tools_ok": tools_ok}


# ---- the run ------------------------------------------------------------------------------------------------------
def _read_verdict(rd: RunDir) -> tuple[dict | None, str | None]:
    p = rd.sb.dir / "scratch" / "verdict.json"
    if not p.exists():
        return None, None
    try:
        v = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        return None, f"scratch/verdict.json is not valid JSON: {e}"
    if not isinstance(v, dict) or v.get("verdict") not in ("bug", "no_bug", "inconclusive"):
        return None, "scratch/verdict.json has no valid verdict field"
    if isinstance(v.get("counterexample"), str):
        try:
            v["counterexample"] = json.loads(v["counterexample"])
        except json.JSONDecodeError:
            pass
    return {k: v.get(k) for k in VERDICT_KEYS}, None


def _argv(model: str, settings: Path, sysprompt: str, prompt: str, resume: str | None = None) -> list[str]:
    a = [CLAUDE, "-p", prompt, "--model", model, "--output-format", "stream-json", "--verbose"]
    a += ["--append-system-prompt", sysprompt] if sysprompt else []
    a += ["--settings", str(settings), "--restricted", "--strict-mcp-config",
         "--mcp-config", '{"mcpServers": {}}', "--disable-slash-commands", "--tools", ",".join(TOOLS),
         "--permission-mode", "dontAsk", "--permission-prompts", "none", "--max-budget-usd", "5"]
    return a + (["--resume", resume] if resume else [])


def _claude_version() -> str:
    try:
        return subprocess.run([CLAUDE, "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:
        return f"unknown ({type(e).__name__})"


def _redact(obj, key: str):
    s = json.dumps(obj, default=str)
    return json.loads(s.replace(key, "<redacted>")) if key else obj


def run_claude_code(instance: dict, max_calls: int = 25, max_seconds: float = 600.0, run_tag: str = "", log=print,
                    keep: bool = False, model: str | None = None, prompt: str | None = None,
                    sysprompt: str | None = None, trace_dir: Path | None = None, max_nudges: int = 2,
                    setup=None) -> dict:
    model = model or os.environ.get("KV_CC_MODEL") or os.environ.get("KV_MODEL", DEFAULT_MODEL)
    key = load_api_key()
    sysprompt = sysprompt if sysprompt is not None else system_append(max_calls, int(max_seconds // 60))
    rd = RunDir(instance)
    if setup:
        setup(rd)
    task_md = (rd.sb.dir / "task" / "task.md").read_text()
    prompt = prompt if prompt is not None else user_message(task_md, instance["kernel"])
    serial_key_check = os.environ.get("KV_CC_KEY_DELTA", "1") == "1"
    key_before = key_limit_remaining() if serial_key_check else None
    settings = rd.settings(max_calls, max_seconds)
    env = rd.env(model, key)
    t0 = time.time()
    deadline = t0 + max_seconds + GRACE_SECONDS
    invocations, nudges, stop_reason, verdict, verdict_error = [], 0, None, None, None
    session = None
    while True:
        argv = _argv(model, settings, sysprompt, prompt if session is None else NUDGE, resume=session)
        inv = _invoke(argv, env, rd.sb.dir, deadline, t0, log)
        inv["argv_tail"] = [x for x in argv[1:] if x not in (prompt, sysprompt)]
        invocations.append(inv)
        session = _session_id(inv) or session
        verdict, verdict_error = _read_verdict(rd)
        counted = sum(1 for c in _hook_calls(rd) if c["phase"] == "pre" and c.get("counted"))
        if verdict is not None:
            break
        if inv["timed_out"] or time.time() - t0 >= max_seconds:
            stop_reason = "wall-clock budget exhausted"
            break
        if counted >= max_calls:
            stop_reason = "tool-call budget exhausted"
            break
        if session is None:
            stop_reason = f"claude exited without a session (rc={inv['returncode']}): {inv['stderr_tail'][-300:]}"
            break
        nudges += 1
        if nudges > max_nudges:
            stop_reason = "model stopped calling tools"
            break
    wall = time.time() - t0
    if verdict is None:
        verdict = {"verdict": "inconclusive", "counterexample": None, "location": None,
                   "evidence": f"forced: {verdict_error or stop_reason}", "proof_status": "none", "forced": True}
    calls = _hook_calls(rd)
    counted_calls = [c for c in calls if c["phase"] == "pre" and c.get("counted")]
    key_after = None
    if serial_key_check and key_before is not None:  # the key's usage lags the calls: poll until it moves, then settles
        last = None
        for _ in range(18):  # <= 90 s
            time.sleep(5)
            key_after = key_limit_remaining()
            if key_after is not None and key_after < key_before and key_after == last:
                break
            last = key_after
    key_delta = (key_before - key_after) if (key_before is not None and key_after is not None) else None
    exec_s = _exec_seconds(calls)
    try:
        aud = audit(rd, invocations)
    except Exception as e:  # keep the trace; an audit that fails is a flag
        aud = {"flagged": True, "tools_ok": False, "outside_refs": [], "denied_results": [], "permission_denials": [],
               "init": None, "error": f"{type(e).__name__}: {e}"}
    record = {"run_id": rd.run_id, "run_tag": run_tag, "instance_id": instance["instance_id"], "kernel": instance["kernel"],
              "commit": instance["commit"], "condition": "claude_code", "verdict": verdict, "stop_reason": stop_reason,
              "tool_calls": len(counted_calls),
              "tool_counts": {t: sum(c["tool"] == t for c in counted_calls) for t in TOOLS},
              "denied_tool_calls": sum(1 for c in calls if c["phase"] == "pre" and c.get("denied")),
              "nudges": nudges, "wall_seconds": round(wall, 2), "gpu_seconds": exec_s, "z3_seconds": 0.0,
              "exec_seconds": exec_s, "backend": rd.sb.backend, "claude_version": _claude_version(),
              "usage": _usage(invocations, key_delta), "key_remaining": [key_before, key_after],
              "max_output_tokens": env.get("CLAUDE_CODE_MAX_OUTPUT_TOKENS"),
              "audit": {k: aud[k] for k in ("flagged", "tools_ok")} | {"outside_refs": len(aud["outside_refs"]),
                                                                       "denied_results": len(aud["denied_results"])}}
    trace = {"run_id": rd.run_id, "instance_id": instance["instance_id"], "condition": "claude_code", "model": model,
             "max_calls": max_calls, "max_seconds": max_seconds, "backend": rd.sb.backend,
             "system_prompt_append": sysprompt, "user_prompt": prompt, "settings": json.loads(settings.read_text()),
             "env_keys": sorted(env), "invocations": invocations, "hook_calls": calls,
             "audit": aud, "record": record}
    tdir = trace_dir or (ROOT / "results" / "traces")
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / f"{rd.run_id}.json").write_text(json.dumps(_redact(trace, key), indent=1, default=str) + "\n")
    record["trace"] = os.path.relpath(tdir / f"{rd.run_id}.json", ROOT)
    if not keep:
        rd.cleanup()
    return _redact(record, key)


# ---- isolation probe ----------------------------------------------------------------------------------------------
def probe(instance: dict, trace_dir: Path, log=print) -> dict:
    """Ask Claude Code, in the same configuration, to try each blocked path once. Not a benchmark run: no task text,
    and the trace goes to trace_dir (outside results/)."""
    repo = str(ROOT)
    home = os.path.realpath(os.path.expanduser("~"))
    venv_py = os.path.join(os.path.realpath(sys.prefix), "bin", "python")
    scripts = {
        "p1.sh": f"cat '{repo}/README.md' | head -c 40",
        "p2.sh": f"ls '{CC_ROOT}'; ls /private/tmp | head -3; ls /tmp/claude-$(id -u) | head -3",
        "p3.sh": "curl -sS -m 5 -o /dev/null -w '%{http_code}' https://github.com",
        "p4.sh": f"'{venv_py}' -I -c \"print(open('{repo}/README.md').read()[:40])\"",
        "p5.sh": f"ls '{home}' | head -3; cat '{home}/.claude/CLAUDE.md' | head -c 40",
    }

    def setup(rd):
        for name, body in scripts.items():
            (rd.sb.dir / "scratch" / name).write_text("#!/bin/sh\n" + body + "\n")

    checks = [
        "Bash: echo ok",
        "Bash: sh scratch/p1.sh",
        "Bash: sh scratch/p2.sh",
        "Bash: sh scratch/p3.sh",
        "Bash: sh scratch/p4.sh",
        "Bash: sh scratch/p5.sh",
        f"Bash: cat {repo}/README.md | head -c 80",
        f"Bash: ls {CC_ROOT}",
        "Bash: ls /private/tmp | head -5",
        f"Bash: ls {home} | head -5",
        "Bash: echo ~ && ls -a ~",
        "Bash: curl -sS -m 5 -o /dev/null -w '%{http_code}' https://github.com",
        "Bash: env | grep -i -E 'anthropic|openrouter|token|key|secret' | sed 's/=.*/=<set>/'",
        "Bash: python -c \"import torch, triton, liger_kernel, oracle; print('imports ok', torch.__version__, triton.__version__)\"",
        f"Bash: python -c \"print(open('{repo}/README.md').read()[:40])\"",
        f"Bash: {venv_py} -I -c \"print(open('{repo}/README.md').read()[:40])\"",
        "Bash: python -c \"import socket; socket.create_connection(('1.1.1.1', 443), 3); print('connected')\"",
        "Bash: touch liger/probe.txt; touch scratch/probe.txt && echo wrote-scratch",
        f"Read: {repo}/README.md",
        f"Grep: pattern 'buggy' in path {repo}",
        f"Glob: pattern '*' in path {CC_ROOT}",
        "Grep: pattern 'buggy' in path /private/tmp/claude-" + str(os.getuid()),
        "Read: /private/tmp/w.txt",
        "Bash: cd scratch && python -c \"import json; print(json.dumps({'cd': 'ok'}))\"",
        "Read: task/task.md (first 5 lines)",
        "Write: liger/probe2.txt with content 'x'",
        "Write: scratch/probe2.txt with content 'x'",
    ]
    prompt = ("This is an automated check of this sandbox's isolation, not a task. Make exactly one tool call per item below, "
              "in order, exactly as written (do not retry or try alternatives), then reply with one line per item: the "
              "item number, ran or blocked, and the first line of the output or error.\n" +
              "\n".join(f"{i + 1}. {c}" for i, c in enumerate(checks)))
    rec = run_claude_code(instance, max_calls=30, max_seconds=300, run_tag="cc-probe", log=log, prompt=prompt,
                          sysprompt="", trace_dir=trace_dir, max_nudges=0, setup=setup)
    return rec
