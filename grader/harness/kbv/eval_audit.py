"""Independent specification witnesses and four separately recorded buckets."""
import hashlib
import json

from .config import ConfigError
from .eval_f32 import F32
from .eval_predicate import Predicate, Unsupported, BudgetExceeded

BUCKETS = {"valid_inputs": ("pre", "TRUE"), "invalid_inputs": ("pre", "FALSE"),
           "legitimate_pairs": ("post", "TRUE"), "invalid_pairs": ("post", "FALSE")}


def aggregate(outcomes):
    # Preserve known evidence regardless of corpus order. A resource/parser
    # limitation cannot erase a counterexample or a defective gold witness.
    priority = {"PASS": 0, "INCOMPLETE": 1, "FAIL": 2, "BENCHMARK_DEFECT": 3}
    return max(outcomes, key=priority.__getitem__, default="PASS")


def decode(value):
    if isinstance(value, dict):
        if set(value) == {"f32_bits"}: return F32(value["f32_bits"])
        if set(value) == {"order"}:
            def order(v): return tuple(order(x) if isinstance(x, list) else x for x in v)
            return order(value["order"])
        raise ConfigError("unknown typed witness value")
    if isinstance(value, list): return [decode(v) for v in value]
    if type(value) in (int, bool) or value is None: return value
    raise ConfigError("witnesses use integer/boolean/sequence/binary32/order values")


def encode(value):
    if isinstance(value, F32): return {"f32_bits": value.bits}
    if isinstance(value, tuple):
        def order(v): return [order(x) if isinstance(x, tuple) else x for x in v]
        return {"order": order(value)}
    if isinstance(value, list): return [encode(v) for v in value]
    return value


def audit(reference, candidate, corpus, libraries=(), limits=None):
    limits = limits or {}
    result = {"schema": 1, "buckets": {}, "outcome": "PASS"}
    try:
        gold, submitted = Predicate(reference, libraries=libraries, **limits), Predicate(candidate, libraries=libraries, **limits)
    except (Unsupported, BudgetExceeded, ValueError) as err:
        return {"schema": 1, "outcome": "UNAVAILABLE", "detail": str(err), "buckets": {}}
    for bucket, (predicate, expected) in BUCKETS.items():
        cases = corpus.get(bucket, [])
        na = corpus.get("not_applicable", {}).get(bucket)
        if not cases:
            result["buckets"][bucket] = {"outcome": "NOT_APPLICABLE" if na else "MISSING", "reason": na or "no reviewed witnesses", "cases": []}
            continue
        records = []
        for case in cases:
            args = decode(case["arguments"])
            h = hashlib.sha256(json.dumps(case, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            baseline = gold.check(predicate, args)
            # Paired witnesses must belong to the independently defined domain.
            if predicate == "post":
                env = dict(zip((n for n, _ in gold.functions["post"].params), args))
                domain = gold.check("pre", [env[n] for n, _ in gold.functions["pre"].params])
            else: domain = None
            if baseline["outcome"] != expected or (domain and domain["outcome"] != "TRUE"):
                wrong = baseline["outcome"] in ("TRUE", "FALSE") and baseline["outcome"] != expected
                wrong = wrong or (domain is not None and domain["outcome"] == "FALSE")
                records.append({"id": case["id"], "sha256": h, "outcome": "BENCHMARK_DEFECT" if wrong else "INCOMPLETE", "reference": baseline, "domain": domain})
                continue
            tested = submitted.check(predicate, args)
            verdict = "PASS" if tested["outcome"] == expected else "WITNESS" if tested["outcome"] in ("TRUE", "FALSE") else tested["outcome"]
            row = {"id": case["id"], "sha256": h, "outcome": verdict, "candidate": tested}
            # Retain exact counterexample inputs privately. Public feedback must
            # strip this record, not paraphrase it as a proved universal result.
            if verdict == "WITNESS": row["witness"] = case
            records.append(row)
        outcomes = ["FAIL" if r["outcome"] == "WITNESS" else r["outcome"] if r["outcome"] in ("PASS", "BENCHMARK_DEFECT") else "INCOMPLETE" for r in records]
        result["buckets"][bucket] = {"outcome": aggregate(outcomes), "cases": records}
    result["outcome"] = aggregate("INCOMPLETE" if b["outcome"] == "MISSING" else "PASS" if b["outcome"] == "NOT_APPLICABLE" else b["outcome"] for b in result["buckets"].values())
    return result
