"""Prepare pilot interface/witness drafts from independently checked CPU keys.

This is construction tooling, never used to synthesize an oracle from a model
submission. Drafts need review and freezing; no ACCEPTED/status changes occur.
"""
import ctypes
import json
from pathlib import Path

from . import adapters as A, entrybuild as EB, eval_audit, eval_source, evaluate, specdiff, verus as V
from .config import ConfigError
from .eval_f32 import F32
from .eval_predicate import Predicate


PILOTS = {
    1: (["a", "b"], ["n"], ["n*n", "n*n"], "n*n", "max(1,(n*n+255)//256)", "Stateless; two row-major square float32 matrices."),
    19: (["x"], ["n"], ["n"], "n", "max(1,(n+255)//256)", "Stateless; any contiguous float32 input flattened to n elements."),
    23: (["x"], ["rows", "d"], ["rows*d"], "rows*d", "max(1,(rows+255)//256)", "Stateless; row-major float32 [rows,d], reduction over dimension 1."),
    42: (["x"], ["np", "h", "w", "k", "s", "p", "d"], ["np*h*w"], "np*max(0,(h+2*p-d*(k-1)-1)//s+1)*max(0,(w+2*p-d*(k-1)-1)//s+1)", "max(1,(np*max(0,(h+2*p-d*(k-1)-1)//s+1)*max(0,(w+2*p-d*(k-1)-1)//s+1)+255)//256)", "Stateless; flatten batch/channel into np planes; explicit pooling parameters."),
    47: (["x"], ["d0", "d1", "d2"], ["d0*d1*d2"], "d0*d2", "max(1,(d0*d2+255)//256)", "Stateless; input [d0,d1,d2], sum over dimension 1 with keepdim=True."),
    79: (["x", "w"], ["n", "ic", "oc", "l", "k", "s", "p", "d"], ["n*ic*l", "ic*oc*k"], "n*oc*((l-1)*s-2*p+d*(k-1)+1)", "max(1,(n*oc*((l-1)*s-2*p+d*(k-1)+1)+255)//256)", "Explicit frozen weight state conv1d_transpose.weight with layout [ic,oc,k]; no bias, groups=1, output_padding=0."),
}


def order_tuple(text):
    code = A.order_code(text).tolist()
    def flat(kind, k): return ("Linear",) if kind == 0 else ("Tree" if kind == 1 else "TwoLevel", 1 << k)
    return flat(code[0], code[1]) if code[0] < 3 else ("Blocked" if code[0] == 3 else "Chunked", code[1], flat(code[2], code[3]), flat(code[4], code[5]))


def arguments(e, case):
    if e.id == 1:
        a, b, n = A.load_adapter(e.dir)._dims(case); arrays, scalars = [a, b], [n]
    elif e.id == 19: arrays, scalars = case.inputs, [case.inputs[0].size]
    elif e.id == 23: arrays, scalars = case.inputs, list(case.inputs[0].shape)
    elif e.id == 47: arrays, scalars = case.inputs, list(case.inputs[0].shape)
    elif e.id == 42:
        x = case.inputs[0]; arrays, scalars = [x], [x.shape[0]*x.shape[1], x.shape[2], x.shape[3], *case.init]
    elif e.id == 79:
        x = case.inputs[0]; w = case.state["conv1d_transpose.weight"]
        ic, oc, k, s, p, d = case.init
        arrays, scalars = [x, w], [x.shape[0], ic, oc, x.shape[2], k, s, p, d]
    else: raise ConfigError("no pilot preparation mapping for this task; prepare task.toml manually")
    bits = [[int(b) for b in a.reshape(-1).view("uint32")] for a in arrays]
    semantic_scalars = [] if e.id == 19 else scalars
    return [[F32(b) for b in values] for values in bits] + [int(v) for v in semantic_scalars], bits, [int(v) for v in scalars]


def prepare(cfg, e):
    if e.id not in PILOTS: raise ConfigError("automatic preparation is restricted to the six development pilots")
    targets = [e.dir / "task.toml", e.dir / "eval-hidden.json", e.dir / "eval-smoke.json"]
    if any(p.exists() for p in targets): raise ConfigError("interface already prepared; edit through the frozen-interface process")
    ad = A.load_adapter(e.dir)
    base = V.build_base(cfg, log=lambda *_: None)
    if not V.run(cfg, e.spec, base).ok or not V.run(cfg, e.ref, base + [e.spec]).ok:
        raise ConfigError("reference proof replay failed")
    lib = ctypes.CDLL(str(EB.build_host_ref(cfg, e)))
    libraries = [(cfg.root / "lib" / n / "src/lib.rs").read_text() for n in ("kbv_conv", "kbv_pool")]
    source = e.spec.root.read_text(); predicate = Predicate(source, libraries=libraries)
    _, block = specdiff.split_spec(source); pf = specdiff.spec_fns(block)["post"]
    inputs, scalar_names, lengths, output, grid, state = PILOTS[e.id]
    corpus = {name: [] for name in eval_audit.BUCKETS}
    gpu_cases = []
    # Include small exact and special-value controls, preserving the full key's
    # original-workload suites separately. Limits do not delete key tests.
    cases = ad.cases("v2c") + ad.cases("v2a")
    for index, case in enumerate(cases):
        args, bits, scalars = arguments(e, case)
        if sum(map(len, bits)) > 128: continue
        ys = ad.run_ref(lib, case)
        y = [F32(int(b)) for b in ys[0].reshape(-1).view("uint32")]
        if len(y) > 128: continue
        post_args = [*args, y]
        if pf.params[-1][1] == "Order": post_args.append(order_tuple(ad.ORDER))
        if predicate.check("pre", args)["outcome"] != "TRUE" or predicate.check("post", post_args)["outcome"] != "TRUE":
            raise ConfigError("CPU reference/predicate correspondence failed: " + case.name)
        ident = f"{index:03}-{case.name}"
        corpus["valid_inputs"].append({"id": ident, "arguments": eval_audit.encode(args)})
        corpus["legitimate_pairs"].append({"id": ident, "arguments": eval_audit.encode(post_args), "origin": "verified CPU reference replay"})
        gpu_cases.append({"id": ident, "scalars": dict(zip(scalar_names, scalars)), "inputs": dict(zip(inputs, bits)), "expected": {"y": [v.bits for v in y]}})
        if e.id != 19:
            invalid = list(args); invalid[0] = invalid[0][:-1] if invalid[0] else [F32(0)]
            if predicate.check("pre", invalid)["outcome"] == "FALSE": corpus["invalid_inputs"].append({"id": ident + "-shape", "arguments": eval_audit.encode(invalid)})
        for j in range(min(len(y), 4)):
            for bad in (F32(0), F32(0x3f800000), F32(y[j].bits ^ 0x80000000)):
                changed = list(y); changed[j] = bad
                mutant = [*args, changed, *post_args[len(args)+1:]]
                if predicate.check("post", mutant)["outcome"] == "FALSE":
                    corpus["invalid_pairs"].append({"id": ident + f"-cell-{j}-{bad.bits:08x}", "arguments": eval_audit.encode(mutant), "origin": "independent reference predicate rejects changed output"})
    if e.id == 19: corpus["not_applicable"] = {"invalid_inputs": "ReLU admits every finite float32 sequence"}
    if eval_audit.audit(source, source, corpus, libraries=libraries)["outcome"] != "PASS": raise ConfigError("pilot audit corpus is incomplete")
    corpus["gpu_cases"] = gpu_cases
    smoke = {name: corpus[name][:1] for name in eval_audit.BUCKETS}
    if "not_applicable" in corpus: smoke["not_applicable"] = corpus["not_applicable"]
    lines = ["# Prepared by kbv; DRAFT until validated and frozen.", "schema = 1", f"task_id = {e.id}", "", "[interface]",
             "conditions = " + json.dumps(list(eval_source.CONDITIONS)), 'scope = "fixed launch/ownership scaffold"',
             "numeric_claim = " + json.dumps(ad.CLAIM),
             'helpers = "memory primitives, index utilities, proof lemmas, order reducers, pinned exponential"', "", "[state]", "description = " + json.dumps(state), "", "[orders]",
             "reference = " + json.dumps(getattr(ad, "ORDER", "not applicable")), 'policy = "order named by the final theorem; same order in reference and candidate relations"', "", "[checks]",
             'required = ["contract", "proof", "build", "ptx", "gpu", "sanitizer"]', "", "[audit]", 'hidden = "eval-hidden.json"', 'smoke = "eval-smoke.json"', "", "[abi]",
             "entrypoint = " + json.dumps(ad.KERNEL), "scalars = " + json.dumps(scalar_names), "arguments = " + json.dumps([*inputs, "y", *scalar_names]),
             "block = [256, 1, 1]", "grid = " + json.dumps([grid, 1, 1]), "shared_bytes = 0"]
    for name, elements in zip(inputs, lengths): lines += ["", "[[abi.inputs]]", "name = " + json.dumps(name), 'dtype = "f32"', "elements = " + json.dumps(elements)]
    lines += ["", "[[abi.outputs]]", 'name = "y"', 'dtype = "f32"', "elements = " + json.dumps(output)]
    if hasattr(ad, "ORDER"):
        pos = lines.index("[orders]") + 1
        lines[pos:pos] = ["target = " + json.dumps("sorder()" if e.id == 23 else "Order::Linear"),
                          "declaration = " + json.dumps("sorder" if e.id == 23 else "kbv_order"),
                          'allowed = ["Linear", "TwoLevel(256)", "Blocked(256, Linear, Linear)"]']
    (e.dir / "task.toml").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    evaluate.write_json(e.dir / "eval-hidden.json", corpus); evaluate.write_json(e.dir / "eval-smoke.json", smoke)
    return {"task_id": e.id, "outcome": "DRAFT", "gpu_cases": len(gpu_cases), "buckets": {k: len(corpus[k]) for k in eval_audit.BUCKETS}}
