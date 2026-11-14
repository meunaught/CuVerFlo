"""Minimal GPU-only worker. Reads PTX and ABI/cases, never an oracle or host module.

The trusted controller runs this in a separate GPU process,
under compute-sanitizer for the sanitizer axis. Model Python is never accepted.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re

from .config import ConfigError


def integer(expression, variables):
    """Bounded arithmetic for reviewed allocation/launch metadata; no eval()."""
    if type(expression) is int: return expression
    if not isinstance(expression, str) or len(expression) > 256: raise ConfigError("invalid ABI dimension expression")
    tree = ast.parse(expression, mode="eval")
    if len(list(ast.walk(tree))) > 128: raise ConfigError("ABI expression budget")
    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) is int: value = node.value
        elif isinstance(node, ast.Name) and node.id in variables: value = variables[node.id]
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv)):
            a, b = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add): value = a + b
            elif isinstance(node.op, ast.Sub): value = a - b
            elif isinstance(node.op, ast.Mult): value = a * b
            else:
                if b <= 0: raise ConfigError("invalid ABI divisor")
                value = a // b
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("min", "max") and len(node.args) == 2 and not node.keywords:
            values = [visit(n) for n in node.args]; value = min(values) if node.func.id == "min" else max(values)
        else: raise ConfigError("unsupported ABI expression")
        if type(value) is not int or abs(value) > 1 << 48: raise ConfigError("ABI integer budget")
        return value
    return visit(tree.body)


def validate(abi, case):
    scalars = case["scalars"]
    if set(scalars) != set(abi["scalars"]) or any(type(v) is not int or not 0 <= v < 1 << 64 for v in scalars.values()):
        raise ConfigError("ABI scalar mismatch")
    if not re.fullmatch(r"[a-zA-Z_]\w*", abi["entrypoint"]): raise ConfigError("invalid GPU entrypoint")
    if set(case["inputs"]) != {t["name"] for t in abi["inputs"]}: raise ConfigError("ABI input mismatch")
    sizes = {}
    for tensor in [*abi["inputs"], *abi["outputs"]]:
        n = integer(tensor["elements"], scalars)
        if not 0 <= n <= 1 << 26: raise ConfigError("GPU allocation budget")
        if tensor["name"] in sizes: raise ConfigError("duplicate ABI tensor")
        if tensor.get("dtype", "f32") != "f32": raise ConfigError("unsupported GPU dtype")
        sizes[tensor["name"]] = n
    if sum(sizes.values()) * 4 > 256 << 20: raise ConfigError("GPU total allocation budget")
    for name, values in case["inputs"].items():
        if len(values) != sizes[name] or any(type(v) is not int or not 0 <= v < 1 << 32 for v in values): raise ConfigError("invalid float32 tensor bits")
    arguments = abi["arguments"]
    if len(arguments) != len(set(arguments)) or set(arguments) != set(sizes) | set(scalars): raise ConfigError("ABI argument order mismatch")
    block = abi["block"]
    grid = [integer(expr, scalars) for expr in abi["grid"]]
    if len(block) != 3 or any(type(n) is not int or n < 1 for n in block) or block[0] * block[1] * block[2] > 1024:
        raise ConfigError("invalid GPU block")
    if len(grid) != 3 or not 1 <= grid[0] <= 0x7fffffff or any(not 1 <= n <= 65535 for n in grid[1:]): raise ConfigError("invalid GPU grid")
    shared = abi.get("shared_bytes", 0)
    if type(shared) is not int or not 0 <= shared <= 49152: raise ConfigError("shared memory budget")
    return sizes, tuple(grid), tuple(block), shared


def execute(request, ptx):
    from .cuda import Gpu
    import ctypes
    import numpy as np
    if hashlib.sha256(ptx.read_bytes()).hexdigest() != request["ptx_sha256"]: raise ConfigError("GPU request PTX mismatch")
    if not 1 <= len(request["cases"]) <= 64: raise ConfigError("GPU case count budget")
    abi = request["abi"]
    prepared = [(case, validate(abi, case)) for case in request["cases"]]
    records = []
    with Gpu() as gpu:
        module = gpu.load_ptx(ptx)
        fn = gpu.function(module, abi["entrypoint"])
        for case, (sizes, grid, block, shared) in prepared:
            addresses = {}
            try:
                for name, size in sizes.items():
                    data = case["inputs"].get(name, [0xdeadbeef] * size)
                    addresses[name] = gpu.upload_bytes(np.array(data or [0], dtype=np.uint32))
                params = [ctypes.c_uint64(addresses[name] if name in addresses else case["scalars"][name]) for name in abi["arguments"]]
                gpu.launch(fn, grid, block, shared, params)
                outputs = {t["name"]: gpu.download_array(addresses[t["name"]], (sizes[t["name"]],), np.uint32).tolist() for t in abi["outputs"]}
                records.append({"id": case["id"], "outputs": outputs})
            finally:
                for address in addresses.values(): gpu.free(address)
        info = gpu.info()
        hardware = {"name": info.name, "sm": info.sm}
    return {"outcome": "PASS", "cases": records, "hardware": hardware, "ptx_sha256": request["ptx_sha256"]}


def main():
    p = argparse.ArgumentParser(); p.add_argument("--request", required=True); p.add_argument("--ptx", required=True); p.add_argument("--nonce", default="")
    args = p.parse_args()
    try:
        request = json.loads(Path(args.request).read_text())
        print("KBV_EVAL_RESULT:" + args.nonce + ":" + json.dumps(execute(request, Path(args.ptx)), separators=(",", ":")))
        return 0
    except (ConfigError, RuntimeError, OSError, ValueError) as err:
        print("KBV_EVAL_RESULT:" + args.nonce + ":" + json.dumps({"outcome": "FAIL", "detail": str(err)})); return 1


if __name__ == "__main__": raise SystemExit(main())
