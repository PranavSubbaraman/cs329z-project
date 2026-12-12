#!/usr/bin/env python3
"""Claude Code hook for the claude_code condition (PREREGISTRATION.md deviation 15): the same budget as the agent loop.

    cc_budget_hook.py pre  <state_dir>    PreToolUse: count the call; deny it once the budget is spent
    cc_budget_hook.py post <state_dir>    PostToolUse: log the call's duration; budget note when 3 calls are left

The agent loop (agent/loop.py) allows max_calls tool calls (submit_verdict included) and max_seconds wall-clock, and
tells the model once, when at most 3 calls are left, to submit soon. Here every tool call counts the same way (writing
scratch/verdict.json is the verdict, so it counts like submit_verdict), except TodoWrite, which only updates Claude
Code's own to-do list and touches nothing in the sandbox. A call past either budget is denied with the reason shown
to the model; the runner also kills the process at the wall-clock limit.

State lives in <state_dir> (outside the sandbox, never readable by the agent): budget.json (limits, start time),
calls.jsonl (one line per call: tool, start/end time, denied or not).
"""

import json
import os
import sys
import time

EXEMPT = {"TodoWrite"}


def _load(state):
    with open(os.path.join(state, "budget.json")) as f:
        return json.load(f)


def _count(state):
    p = os.path.join(state, "calls.jsonl")
    if not os.path.exists(p):
        return 0
    with open(p) as f:
        return sum(1 for line in f if '"phase": "pre"' in line and '"counted": true' in line)


def _log(state, rec):
    with open(os.path.join(state, "calls.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")


def main():
    phase, state = sys.argv[1], sys.argv[2]
    ev = json.load(sys.stdin)
    b = _load(state)
    tool = ev.get("tool_name", "")
    tid = ev.get("tool_use_id")
    now = time.time()
    if phase == "pre":
        counted = tool not in EXEMPT
        n = _count(state)
        elapsed = now - b["t0"]
        reason = None
        if counted and n >= b["max_calls"]:
            reason = "tool-call budget exhausted"
        elif elapsed >= b["max_seconds"]:
            reason = "wall-clock budget exhausted"
        _log(state, {"phase": "pre", "tool": tool, "id": tid, "t": round(now - b["t0"], 3), "counted": counted and not reason,
                     "denied": reason, "input": ev.get("tool_input")})
        if reason:
            print(f"Harness: {reason}; this tool call was not run.", file=sys.stderr)
            sys.exit(2)  # exit 2 blocks the call; stderr is shown to the model
        sys.exit(0)
    # post
    _log(state, {"phase": "post", "tool": tool, "id": tid, "t": round(now - b["t0"], 3)})
    left = b["max_calls"] - _count(state)
    note_flag = os.path.join(state, "budget_note_sent")
    if tool not in EXEMPT and left <= 3 and not os.path.exists(note_flag):
        open(note_flag, "w").close()
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext":
                                                 f"Budget: {left} tool calls left. Submit your verdict soon."}}))
    sys.exit(0)


if __name__ == "__main__":
    main()
