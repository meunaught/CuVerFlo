"""Turn a verifier record (stages 1 to 4) into the text the agent reads.

A fixed function of the record: the same record always gives the same text, and the text shown is
saved beside the record. It names no hidden test and no machine path.
"""
from __future__ import annotations

import re

from .common import first_cpu_failure

OUTPUT_CAP = 24000
REFUSED = "BUDGET EXHAUSTED"


def _paths(text: str, task: str) -> str:
    """Rewrite the verifier's workspace paths as the agent's own pack paths."""
    text = text.replace("<workspace>/build/grade/kernel.rs", "kernel.rs")
    text = text.replace(f"<workspace>/entries/{task}/kernel/kernel.rs", "kernel.rs")
    text = text.replace(f"<workspace>/entries/{task}/spec/spec.rs", "task/spec.rs")
    text = text.replace("<workspace>/gpu_model/src/", "api/gpu_model/")
    return re.sub(r"<workspace>/lib/([A-Za-z0-9_]+)/src/lib\.rs", r"api/\1/lib.rs", text)


def _cap(text: str) -> str:
    if len(text) <= OUTPUT_CAP:
        return text
    head, tail = OUTPUT_CAP * 2 // 3, OUTPUT_CAP // 3
    return text[:head] + f"\n... [{len(text) - head - tail} characters omitted] ...\n" + text[-tail:]


def render(record: dict, budget: int) -> str:
    S, task, n = record["stages"], record["task"], record["call"]
    failure = first_cpu_failure(record)
    lines = [f"== verifier call {n} of {budget} ==",
             "result: ACCEPTED by stages 1-4" if failure is None else f"result: NOT ACCEPTED (first failure: {failure})"]
    if record.get("infra_error"):
        lines.append("verifier error (not your kernel): " + record["infra_error"][:2000])
    lines.append(f"intake: {S['intake']['outcome']}" + (f" -- {S['intake'].get('detail', '')}" if S["intake"]["outcome"] != "PASS" else ""))
    for gate, g in S.get("gates", {}).items():
        detail = g.get("violations") or g.get("errors") or ([g["detail"]] if g.get("detail") else [])
        shown = f" (declared {g['declared']})" if g.get("declared") else ""
        lines.append(f"{gate}: {g['outcome']}{shown}")
        lines += [f"  - {str(d)[:1000]}" for d in detail[:40]]
    if "proof" in S:
        p = S["proof"]
        lines.append(f"proof: {p['outcome']} ({p.get('verified')} verified, {p.get('errors')} errors)")
        if p["outcome"] != "PROVED":
            lines += ["--- Verus output ---", _cap(p.get("output", "")).rstrip(), "--- end of Verus output ---"]
    if "build" in S:
        b = S["build"]
        lines.append(f"build: {b['outcome']}")
        if b["outcome"] != "PASS":
            lines.append(_cap(b.get("detail", "")).rstrip())
    if "ptx" in S and S["ptx"]["outcome"] != "SKIP":
        x = S["ptx"]
        lines.append(f"PTX scan: {x['outcome']}")
        lines += [f"  - {str(v)[:1000]}" for v in x.get("violations", [])[:40]]
    lines.append("Tests on the GPU are not run here. They run once, on the kernel.rs left in this directory when you stop.")
    lines.append(f"verifier calls left: {budget - n}")
    return _paths("\n".join(lines), task) + "\n"


def refused(budget: int) -> str:
    return (f"{REFUSED}: all {budget} verifier calls are used. No further feedback is available.\n"
            "The kernel.rs left in this directory when you stop is your answer.\n")


def not_counted(detail: str) -> str:
    return ("VERIFIER ERROR: the verifier itself failed, so this call was not counted. Call it again.\n"
            + detail[:2000] + "\n")
