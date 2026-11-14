"""Tell when an agent program's own service ended or limited a run, as opposed to the agent.

An agent program runs on a subscription, and the subscription has limits. A run that the service cut
off (a usage limit, a server error, an expired sign-in) says nothing about the agent: it did not get
its budget. `status` reads the event stream a run saved and reports that, so that the run matrix can
set such a run aside, wait, and make it again. It decides nothing about the agent's answer.

What it knows about each program's events:
    claude-code   `rate_limit_event` lines carry the subscription's windows: status, how much is used,
                  when each resets, and whether use beyond the plan ("overage") has begun. The final
                  `result` line says whether the run ended in an error, with the service's status code.
    antigravity   the final `result` event has a status and, on failure, an error text.
    codex         `error` and `turn.failed` events carry a message.
Only Claude Code's limit event was seen here in its normal state; none of the three has been seen at
its limit. The patterns for the limit itself come from each program's documentation and are a best
effort: a run they miss is recorded as it ended, and its saved stream shows what happened.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

LIMIT = re.compile(r"usage limit|rate.?limit|limit (was |has been )?reached|limit will reset|quota|resource.?exhausted"
                   r"|too many requests|\b429\b|out of (extra )?usage|capacity", re.I)
OK_STATES = ("allowed", "allowed_warning")


def _events(path: Path):
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            yield row


def status(program: str | None, d: Path, stop: str) -> dict:
    """What the service did in the run saved at `d`, which stopped with `stop`.

    limit        the subscription's limit ended the run
    reset        when that limit resets, in seconds since 1970, where the program says
    fault        another failure of the service or of the sign-in (text), where the run ended in an error
    wait_until   the run was not cut off, but the next one should wait until then: the plan's short
                 window is nearly used, or use beyond the plan has begun
    evidence     the line that says so
    """
    out = {"limit": False, "reset": None, "fault": None, "wait_until": None, "evidence": None}
    stdout, stderr = d / "agent.stdout", d / "agent.stderr"
    err = stderr.read_text(encoding="utf-8", errors="replace")[-4000:] if stderr.is_file() else ""
    ended_badly = stop == "agent_error"
    if program == "claude-code":
        result = None
        for e in _events(stdout):
            if e.get("type") == "rate_limit_event":
                info = e.get("rate_limit_info") or {}
                short = (info.get("unifiedWindows") or {}).get("five_hour") or {}
                if info.get("status") not in OK_STATES or short.get("status", "allowed") not in OK_STATES:
                    out.update(limit=True, reset=short.get("resetsAt") if short.get("status", "allowed") not in OK_STATES else info.get("resetsAt"),
                               evidence=json.dumps(info)[:600])
                elif info.get("isUsingOverage") or (short.get("utilization") or 0) >= 0.95:
                    out.update(wait_until=short.get("resetsAt") or info.get("resetsAt"), evidence=json.dumps(info)[:600])
            elif e.get("type") == "result":
                result = e
        if result is not None and result.get("is_error"):
            text = str(result.get("result") or "")
            if result.get("api_error_status") == 429 or LIMIT.search(text):
                out.update(limit=True, evidence=out["evidence"] or text[:600])
            elif result.get("api_error_status") or ended_badly:
                out.update(fault=f"service error {result.get('api_error_status')}: {text[:300]}", evidence=text[:600])
        elif result is None and ended_badly:
            out.update(fault="the program ended without a result: " + err[-300:], evidence=err[-600:])
    elif program == "antigravity":
        result = next((e["result"] for e in reversed(list(_events(stdout))) if e.get("event") == "result"), None)
        text = (str((result or {}).get("error") or "") + " " + err).strip()
        if result is not None and result.get("status") != "SUCCESS" or (result is None and ended_badly):
            if LIMIT.search(text):
                out.update(limit=True, evidence=text[:600])
            elif ended_badly or result is not None:
                out.update(fault=text[:300] or "the program ended without a result", evidence=text[:600])
    elif program == "codex":
        messages = [str(e.get("message") or (e.get("error") or {}).get("message") or "") for e in _events(stdout)
                    if e.get("type") in ("error", "turn.failed")]
        text = (" ".join(messages[-3:]) + " " + err[-600:]).strip()
        if ended_badly:
            if LIMIT.search(text):
                out.update(limit=True, evidence=text[:600])
            else:
                out.update(fault=text[:300] or "the program ended without a result", evidence=text[:600])
    return out
