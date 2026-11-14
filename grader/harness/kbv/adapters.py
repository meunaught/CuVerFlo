"""Per-entry adapters and the shared helpers they use (docs/06 §2, docs/07 §2-§3).

An entry's `adapter.py` (frozen with the spec) tells the harness how to feed a case to the PyTorch
reference, the verified host reference and the GPU kernel. It must define:

    CLAIM      "G2E" (bitwise) or "G2" (modulo NaN, declared order)
    KERNEL     PTX entry-point name
    ORDER      (G2 entries with an order parameter) the declared order, e.g. "Linear", "TwoLevel(256)";
               fixed arithmetic graphs omit this field and the order-code ABI argument
    cases(suite) -> list[Case]            suites: "v2a" (exact probes), "v2c" (rule confirmations),
                                           "stress" (GPU vs reference); optional "v2b" (tolerance
                                           diagnostics, needs V2B_TOL)
    run_ref(lib, case) -> list[ndarray]   outputs of the verified reference (host library), in ORDER; the output
                                          dtype follows the case's float inputs (float64 for V2b-f64, where `lib`
                                          is the float64 twin of the reference, harness/kbv/v2b64.py)
    run_gpu(gpu, fn, case) -> list[ndarray]
    post_check(lib, case, outputs) -> bool   the verified executable postcondition (for ORDER)
required for V1 (original workload on the KernelBench harness):
    run_torch_cuda(gpu, fn, args, init, module) -> torch.Tensor   launch on PyTorch CUDA tensors (shared primary
                                          context); `module` is the ModelNew instance (its parameters, if any)
optional:
    init_module(module, init)             create the task's parameters on ModelNew exactly as the reference
                                          Model does (same modules, same order), so KernelBench's seeding gives
                                          both the same weights
    EXHAUSTIVE_UNARY = True               also test all 2^32 float32 inputs (unary elementwise kernels)
    V2B_TOL = (rtol, atol)                tolerance of the "v2b" suite (tasks using pinned transcendentals,
                                          whose results PyTorch computes with a different exponential)
    V2B64_TOL = (rtol, atol)              tolerance of V2b-f64 (the float64 twin against PyTorch float64, docs/07 §2),
                                          justified in semantics.md
    V2B64_NA = "reason"                   why V2b-f64 does not apply (one of the two is required)
    exhaustive_case(start, count) -> Case
    output_mutants(case, outputs) -> list[(name, outputs)]   (default: generic mutants below)

"""
from __future__ import annotations

import ctypes
import importlib.util
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import ConfigError


@dataclass
class Case:
    name: str
    inputs: list          # numpy arrays (float32 / int64 / bool) in the task's argument order
    init: list = field(default_factory=list)   # get_init_inputs() values
    note: str = ""
    state: dict = field(default_factory=dict)  # parameters/buffers of the reference Model (name -> array), loaded
                                               # with load_state_dict(strict=True); the reference sees the same
    cudnn_tf32: bool = False  # explicit backend state; V1 uses actual caller flags
    cudnn_deterministic: bool = False  # preserve the original default state in baseline diagnostics


def load_adapter(entry_dir: Path):
    p = entry_dir / "adapter.py"
    spec = importlib.util.spec_from_file_location(f"adapter_{entry_dir.name.replace('-', '_')}", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    for need in ("CLAIM", "KERNEL", "cases", "run_ref", "run_gpu", "post_check"):
        if not hasattr(mod, need):
            raise AttributeError(f"{p}: adapter must define {need}")
    return mod


# ---------------- PyTorch reference (the task's own program) ----------------

def load_reference_model(entry_dir: Path):
    """Import provenance/reference.py as a module (it defines Model, get_inputs, get_init_inputs)."""
    p = entry_dir / "provenance" / "reference.py"
    spec = importlib.util.spec_from_file_location(f"reference_{entry_dir.name.replace('-', '_')}", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def to_dtype(case: Case, dtype) -> Case:
    """The case with every float32 input and parameter converted to `dtype` (exact for float64); integer and bool
    arrays keep their dtype."""
    conv = lambda a: a.astype(dtype) if isinstance(a, np.ndarray) and a.dtype == np.float32 else a
    return Case(case.name, [conv(a) for a in case.inputs], list(case.init), case.note,
                {k: conv(v) for k, v in case.state.items()}, case.cudnn_tf32, getattr(case, 'cudnn_deterministic', False))


def require_cuda():
    """Fidelity is measured against CUDA PyTorch; never fall back to CPU."""
    try:
        import torch
    except ImportError as exc:
        raise ConfigError("CUDA PyTorch is not installed") from exc
    if not torch.cuda.is_available():
        raise ConfigError("CUDA PyTorch has no usable GPU; run semantic validation on the GPU worker")
    return torch


def _cuda_model_inputs(torch, entry_dir, case):
    ref = load_reference_model(entry_dir)
    model = ref.Model(*case.init)
    if any(isinstance(a, np.ndarray) and a.dtype == np.float64 for a in case.inputs):
        model = model.double()
    if case.state:
        model.load_state_dict({k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in case.state.items()}, strict=True)
    model = model.to("cuda")
    args = [torch.from_numpy(np.ascontiguousarray(a)).to("cuda") for a in case.inputs]
    return model, args


def run_torch(entry_dir: Path, case: Case) -> list[np.ndarray]:
    from .framework_memory import case_math_settings
    torch = require_cuda()
    with case_math_settings(torch, case.cudnn_tf32, getattr(case, 'cudnn_deterministic', False)):
        model, args = _cuda_model_inputs(torch, entry_dir, case)
        with torch.no_grad():
            out = model(*args)
        outs = out if isinstance(out, (tuple, list)) else [out]
        return [o.detach().to('cpu').contiguous().numpy() for o in outs]


def tf32_operand_cuda64(torch, value):
    """Independent numerical conversion: frexp/ldexp and integer rounding on CUDA."""
    if value.dtype != torch.float64 or value.device.type != 'cuda':
        raise ConfigError('TF32 formula diagnostic needs CUDA float64 operands')
    magnitude = value.abs()
    mantissa, exponent = torch.frexp(magnitude)
    scaled = mantissa * 2048.0
    whole = torch.floor(scaled)
    rounded = whole + ((scaled - whole) >= 0.5).to(value.dtype)
    normal = torch.ldexp(rounded / 2048.0, exponent)
    scaled_sub = magnitude * (2.0 ** 136)
    whole_sub = torch.floor(scaled_sub)
    rounded_sub = whole_sub + ((scaled_sub - whole_sub) >= 0.5).to(value.dtype)
    sub = rounded_sub * (2.0 ** -136)
    result = torch.where(magnitude < (2.0 ** -126), sub, normal)
    result = torch.where(result >= (2.0 ** 128), torch.full_like(result, float('inf')), result)
    result = torch.copysign(result, value)
    return torch.where(torch.isfinite(value), result, value)


def _tf32_convolution_formula64(entry_dir, case):
    # A direct one-convolution forward is checked from the immutable source;
    # this oracle must not pre-quantize an unknown composition of operators.
    import ast, inspect, textwrap
    from .framework_memory import case_math_settings
    torch = require_cuda()
    if not case.inputs or any(a.dtype != np.float64 for a in case.inputs):
        raise ConfigError('TF32 formula requires exactly promoted float64 cases')
    with case_math_settings(torch, True, getattr(case, 'cudnn_deterministic', False)):
        model, args = _cuda_model_inputs(torch, entry_dir, case)
        kinds = (torch.nn.Conv1d,torch.nn.Conv2d,torch.nn.Conv3d,
                 torch.nn.ConvTranspose1d,torch.nn.ConvTranspose2d,torch.nn.ConvTranspose3d)
        convs = [(name,m) for name,m in model.named_modules() if name and isinstance(m,kinds)]
        if len(convs) != 1 or len(args) != 1:
            raise ConfigError('TF32 formula requires one direct convolution')
        name, conv = convs[0]
        tree = ast.parse(textwrap.dedent(inspect.getsource(type(model).forward)))
        forward = tree.body[0]
        body = list(forward.body)
        if body and isinstance(body[0],ast.Expr) and isinstance(body[0].value,ast.Constant) and isinstance(body[0].value.value,str):
            body.pop(0)
        call = body[0].value if len(body)==1 and isinstance(body[0],ast.Return) else None
        target = ast.unparse(call.func) if isinstance(call,ast.Call) else ''
        arg = forward.args.args[1].arg if len(forward.args.args)==2 else ''
        if (target!='self.'+name or len(call.args)!=1 or call.keywords
                or not isinstance(call.args[0],ast.Name) or call.args[0].id!=arg):
            raise ConfigError('TF32 formula only supports an unchanged direct convolution forward')
        native = (isinstance(conv,(torch.nn.Conv2d,torch.nn.Conv3d))
                  and conv.in_channels>1 and conv.groups==conv.in_channels
                  and args[0].numel()<2147483647 and conv.weight.numel()<2147483647)
        with torch.no_grad():
            if not native:
                args=[tf32_operand_cuda64(torch,args[0])]
                conv.weight.copy_(tf32_operand_cuda64(torch,conv.weight))
            out=model(*args)
        return [out.detach().cpu().contiguous().numpy()]


def run_torch64_formula(task_id: int, entry_dir: Path, case: Case, *, formula: str | None = None) -> list[np.ndarray]:
    """Independent CUDA formula oracle for the float64 diagnostic, not task fidelity.

    SDPA's float64 dispatch uses safe-softmax and changes all-minus-infinity rows
    to zero. Its declared float32 graph has ordinary softmax. Compose that formula
    explicitly in double precision rather than silently changing the operator.
    The original float32 forward is always checked separately by V2.
    """
    if formula is not None:
        if formula != 'zero-seeded-convolution':
            raise ConfigError(f'unknown float64 formula diagnostic: {formula}')
        from .convolution_formula import zero_seeded_convolution64
        return zero_seeded_convolution64(entry_dir, case)
    if case.cudnn_tf32:
        return _tf32_convolution_formula64(entry_dir, case)
    if task_id != 97:
        return run_torch(entry_dir, case)
    if any(a.dtype != np.float64 for a in case.inputs):
        raise ConfigError("the SDPA formula diagnostic requires float64 inputs")
    torch = require_cuda()
    q, k, v = [torch.from_numpy(np.ascontiguousarray(a)).to("cuda") for a in case.inputs]
    with torch.no_grad():
        scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / q.shape[-1] ** 0.5)
        out = torch.matmul(torch.softmax(scores, dim=-1), v)
    return [out.cpu().contiguous().numpy()]


# ---------------- comparisons ----------------

def bits_equal(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Element mask: identical bit patterns (float32) / identical values (other dtypes)."""
    if a.dtype == np.float32 and b.dtype == np.float32:
        return a.view(np.uint32) == b.view(np.uint32)
    return a == b


def feq(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Element mask: equal modulo NaN sign/payload (docs/03 §3.1)."""
    if a.dtype == np.float32 and b.dtype == np.float32:
        return (a.view(np.uint32) == b.view(np.uint32)) | (np.isnan(a) & np.isnan(b))
    return a == b


def tol_equal(a: np.ndarray, b: np.ndarray, rtol: float, atol: float) -> np.ndarray:
    """Element mask for V2b diagnostics: |a - b| <= atol + rtol*|b| for finite values, and NaN, +-inf and +-0
    matching categorically (NaN-ness, infinity sign, zero sign)."""
    if not (a.dtype == b.dtype and a.dtype in (np.float32, np.float64)):
        return a == b
    with np.errstate(invalid="ignore", over="ignore"):
        close = np.abs(a.astype(np.float64) - b.astype(np.float64)) <= atol + rtol * np.abs(b.astype(np.float64))
    fin = np.isfinite(a) & np.isfinite(b)
    zero = (a == 0) & (b == 0)
    same_zero = ~zero | (np.signbit(a) == np.signbit(b))
    special = (np.isnan(a) & np.isnan(b)) | (np.isinf(a) & np.isinf(b) & (np.signbit(a) == np.signbit(b)))
    return (fin & close & same_zero) | special


def err_stats(got: list[np.ndarray], want: list[np.ndarray]) -> dict:
    """Diagnostics for tolerance checks: the largest absolute and relative error over finite pairs."""
    ae, re_ = 0.0, 0.0
    for g, w in zip(got, want):
        if g.shape != w.shape or g.size == 0:
            continue
        g64, w64 = g.astype(np.float64).reshape(-1), w.astype(np.float64).reshape(-1)
        fin = np.isfinite(g64) & np.isfinite(w64)
        with np.errstate(all="ignore"):
            d = np.abs(g64[fin] - w64[fin])
            r = d[w64[fin] != 0] / np.abs(w64[fin][w64[fin] != 0])
        ae = max(ae, float(d.max()) if d.size else 0.0)
        re_ = max(re_, float(r.max()) if r.size else 0.0)
    return {"max_abs_err": ae, "max_rel_err": re_}


def compare(kind: str, got: list[np.ndarray], want: list[np.ndarray], tol: tuple[float, float] | None = None) -> tuple[bool, str]:
    """kind: "bits" (bitwise), "feq" (modulo NaN sign/payload) or "tol" (V2b diagnostics, `tol` = (rtol, atol))."""
    if len(got) != len(want):
        return False, f"{len(got)} outputs vs {len(want)}"
    for i, (g, w) in enumerate(zip(got, want)):
        if g.shape != w.shape:
            return False, f"output {i}: shape {g.shape} vs {w.shape}"
        if g.dtype != w.dtype:
            return False, f"output {i}: dtype {g.dtype} vs {w.dtype}"
        if kind == "tol":
            mask = tol_equal(g, w, *tol)
        else:
            mask = bits_equal(g, w) if kind == "bits" else feq(g, w)
        bad = int((~mask).sum())
        if bad:
            j = int(np.flatnonzero(~mask.reshape(-1))[0])
            return False, f"output {i}: {bad} mismatching element(s); first at {j}: got {g.reshape(-1)[j]!r} want {w.reshape(-1)[j]!r}"
    return True, "equal"


# ---------------- generic output mutants (V3 spec strength) ----------------

def generic_output_mutants(outputs: list[np.ndarray]) -> list[tuple[str, list[np.ndarray]]]:
    out = []
    y = outputs[0]
    flat = y.reshape(-1)
    if flat.size == 0:
        return out
    if y.dtype == np.float32:
        m = flat.copy().view(np.uint32)
        m[flat.size // 2] ^= 1
        out.append(("flip-lowest-bit", [m.view(np.float32).reshape(y.shape)] + outputs[1:]))
        m = flat.copy().view(np.uint32)
        m[0] ^= 0x8000_0000
        out.append(("flip-sign-first", [m.view(np.float32).reshape(y.shape)] + outputs[1:]))
        out.append(("all-zeros", [np.zeros_like(y)] + outputs[1:]))
    if flat.size > 1:
        m = flat.copy()
        m[[0, -1]] = m[[-1, 0]]
        out.append(("swap-first-last", [m.reshape(y.shape)] + outputs[1:]))
        out.append(("shift-by-one", [np.roll(flat, 1).reshape(y.shape)] + outputs[1:]))
    # keep only mutants that actually differ bitwise from the correct output
    return [(n, o) for n, o in out if not bits_equal(o[0], y).all()]


# ---------------- declared orders (kbv_orders::order_from_code) ----------------

_FLAT = {"Linear": 0, "Tree": 1, "TwoLevel": 2}
_SEGMENTED = {"Blocked": 3, "Chunked": 4}
_KIND_NAMES = {v: k for k, v in {**_FLAT, **_SEGMENTED}.items()}


def _split_args(text: str) -> list[str]:
    out, depth, cur = [], 0, ""
    for ch in text:
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
            continue
        depth += ch == "("
        depth -= ch == ")"
        cur += ch
    out.append(cur.strip())
    return out


def _log2(n: int, what: str) -> int:
    if n < 1 or n & (n - 1):
        raise ValueError(f"{what}: {n} is not a power of two")
    return n.bit_length() - 1


def _flat(text: str) -> tuple[int, int]:
    text = text.strip()
    if text == "Linear":
        return 0, 0
    for name in ("Tree", "TwoLevel"):
        if text.startswith(name + "(") and text.endswith(")"):
            return _FLAT[name], _log2(int(text[len(name) + 1:-1]), text)
    raise ValueError(f"not a flat order: {text!r} (Linear, Tree(2^k), TwoLevel(2^k))")


def order_code(order: str):
    """The six-word code `[kind, a, inner kind, inner a, outer kind, outer a]` that the verified decoder
    `kbv_orders::order_from_code` reads, for an order written as in docs/03 §3.2:

        Linear | Tree(N) | TwoLevel(P) | Blocked(T, F, F) | Chunked(C, F, F)

    where N and P are powers of two (the code stores their log2), T is the tile size, C the chunk count and
    F a flat order (Linear, Tree(N) or TwoLevel(P)) for the inner and outer reduction."""
    text = order.strip()
    for name, kind in _SEGMENTED.items():
        if text.startswith(name + "(") and text.endswith(")"):
            args = _split_args(text[len(name) + 1:-1])
            if len(args) != 3:
                raise ValueError(f"{text!r}: {name} takes (size, inner, outer)")
            size = int(args[0])
            if size < 1:
                raise ValueError(f"{text!r}: {name} size must be >= 1")
            ik, ia = _flat(args[1])
            ok, oa = _flat(args[2])
            return np.array([kind, size, ik, ia, ok, oa], dtype=np.uint64)
    kind, a = _flat(text)
    return np.array([kind, a, 0, 0, 0, 0], dtype=np.uint64)


def order_str(code) -> str:
    """Inverse of `order_code` (for reports)."""
    c = [int(v) for v in code]

    def flat(kind, a):
        return "Linear" if kind == 0 else f"{_KIND_NAMES[kind]}({1 << a})"
    if c[0] in (3, 4):
        return f"{_KIND_NAMES[c[0]]}({c[1]}, {flat(c[2], c[3])}, {flat(c[4], c[5])})"
    return flat(c[0], c[1])


# ---------------- ctypes helpers ----------------

def ptr(a: np.ndarray) -> ctypes.c_void_p:
    assert a.flags["C_CONTIGUOUS"]
    return ctypes.c_void_p(a.ctypes.data)


def call_reference(lib, source, arguments, arrays, scalars, orders):
    """Call the verified host ABI, including its typed scalars and order codes."""
    signatures = re.findall(r'\bfn\s+kbv_ref\s*\(([^)]*)\)\s*->\s*i32\b', source)
    if len(signatures) != 1:
        raise ConfigError('reference must expose one kbv_ref C signature')
    types = [re.sub(r'\s+', '', p.split(':', 1)[1]) for p in _split_args(signatures[0])]
    if len(types) != len(arguments) + len(orders) or any(t != '*constu64' for t in types[len(arguments):]):
        raise ConfigError('reference argument/order count differs from its trusted signature')
    integer_types = {'u64': (ctypes.c_uint64, 0, 1 << 64), 'i64': (ctypes.c_int64, -(1 << 63), 1 << 63),
                     'bool': (ctypes.c_bool, 0, 2),
                     'usize': (ctypes.c_size_t, 0, 1 << (ctypes.sizeof(ctypes.c_size_t) * 8))}
    pointer_types = {'*constf32', '*mutf32', '*consti64', '*muti64', '*constu64'}
    params, ctypes_types = [], []
    for name, typ in zip(arguments, types):
        if name in arrays:
            if typ not in pointer_types:
                raise ConfigError('reference tensor argument is not a supported pointer')
            params.append(ptr(arrays[name])); ctypes_types.append(ctypes.c_void_p)
        elif name in scalars:
            value = scalars[name]
            if typ == 'f32':
                if not name.endswith('_bits') or type(value) is not int or not 0 <= value < 1 << 32:
                    raise ConfigError('reference f32 scalar requires an explicit 32-bit carrier')
                scalar = ctypes.c_float.from_buffer_copy(value.to_bytes(4, 'little'))
                params.append(scalar); ctypes_types.append(ctypes.c_float)
            elif typ in integer_types:
                ctype, lo, hi = integer_types[typ]
                if type(value) is not int or not lo <= value < hi:
                    raise ConfigError('reference integer scalar is outside its ABI type')
                params.append(ctype(value)); ctypes_types.append(ctype)
            else:
                raise ConfigError('unsupported reference scalar type: ' + typ)
        else:
            raise ConfigError('reference argument is missing from the reviewed ABI')
    for code in orders:
        if code.dtype != np.uint64 or code.shape != (6,):
            raise ConfigError('reference order code must contain six uint64 words')
        params.append(ptr(code)); ctypes_types.append(ctypes.c_void_p)
    lib.kbv_ref.argtypes = ctypes_types
    lib.kbv_ref.restype = ctypes.c_int32
    return lib.kbv_ref(*params)
