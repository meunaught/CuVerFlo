"""Minimal CUDA driver-API runner (ctypes, no third-party packages).

It uses the device's *primary* context, so buffers can later be shared with PyTorch (which uses the same
context) for the original-workload checks (V1). Only what the harness needs is bound.
"""
from __future__ import annotations

import ctypes
import os
import struct
import sys
from array import array
from dataclasses import dataclass
from pathlib import Path

CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75
CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76


class CudaError(RuntimeError):
    pass


def _load_driver():
    names = ["nvcuda.dll"] if os.name == "nt" else ["libcuda.so.1", "libcuda.so"]
    if sys.platform == "darwin":
        return None
    for n in names:
        try:
            return ctypes.WinDLL(n) if os.name == "nt" else ctypes.CDLL(n)
        except OSError:
            continue
    return None


_lib = None


def driver():
    global _lib
    if _lib is None:
        _lib = _load_driver()
    return _lib


def available() -> tuple[bool, str]:
    lib = driver()
    if lib is None:
        return False, "CUDA driver library not found"
    if lib.cuInit(0) != 0:
        return False, "cuInit failed (no usable GPU)"
    n = ctypes.c_int()
    if lib.cuDeviceGetCount(ctypes.byref(n)) != 0 or n.value == 0:
        return False, "no CUDA device"
    return True, "ok"


def _ck(res: int, what: str):
    if res != 0:
        raise CudaError(f"{what} failed with CUresult {res}")


@dataclass
class DeviceInfo:
    name: str
    sm: str
    driver_version: int


class Gpu:
    """Context manager bound to device `ordinal`'s primary context."""

    def __init__(self, ordinal: int = 0):
        self.lib = driver()
        if self.lib is None:
            raise CudaError("CUDA driver library not found")
        _ck(self.lib.cuInit(0), "cuInit")
        self.dev = ctypes.c_int()
        _ck(self.lib.cuDeviceGet(ctypes.byref(self.dev), ordinal), "cuDeviceGet")
        self.ctx = ctypes.c_void_p()
        self.lib.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        self.lib.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
        self.lib.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
        self.lib.cuMemFree_v2.argtypes = [ctypes.c_uint64]
        self.lib.cuMemsetD8_v2.argtypes = [ctypes.c_uint64, ctypes.c_ubyte, ctypes.c_size_t]
        self._allocs: list[int] = []
        # integrity records read by the stages (docs/07 §4): launches issued, SHA-256 of every PTX loaded
        self.launches = 0
        self.loaded_ptx: list[str] = []

    def __enter__(self):
        _ck(self.lib.cuDevicePrimaryCtxRetain(ctypes.byref(self.ctx), self.dev), "cuDevicePrimaryCtxRetain")
        _ck(self.lib.cuCtxPushCurrent_v2(self.ctx), "cuCtxPushCurrent")
        return self

    def __exit__(self, *exc):
        for p in self._allocs:
            self.lib.cuMemFree_v2(p)
        self._allocs.clear()
        old = ctypes.c_void_p()
        self.lib.cuCtxPopCurrent_v2(ctypes.byref(old))
        self.lib.cuDevicePrimaryCtxRelease_v2(self.dev)
        return False

    def info(self) -> DeviceInfo:
        buf = ctypes.create_string_buffer(256)
        _ck(self.lib.cuDeviceGetName(buf, 256, self.dev), "cuDeviceGetName")
        ma, mi, dv = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        self.lib.cuDeviceGetAttribute(ctypes.byref(ma), CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, self.dev)
        self.lib.cuDeviceGetAttribute(ctypes.byref(mi), CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, self.dev)
        self.lib.cuDriverGetVersion(ctypes.byref(dv))
        return DeviceInfo(buf.value.decode(), f"sm_{ma.value}{mi.value}", dv.value)

    # ---- memory ----
    def alloc(self, nbytes: int) -> int:
        """Device memory filled with 0xFF bytes (float32 NaN 0xFFFFFFFF), so an output the kernel never writes
        cannot agree with a reference by accident."""
        p = ctypes.c_uint64()
        _ck(self.lib.cuMemAlloc_v2(ctypes.byref(p), max(nbytes, 4)), "cuMemAlloc")
        self._allocs.append(p.value)
        _ck(self.lib.cuMemsetD8_v2(p.value, 0xFF, max(nbytes, 4)), "cuMemsetD8")
        return p.value

    def upload_f32(self, values: array) -> int:
        assert values.typecode == "f"
        p = self.alloc(len(values) * 4)
        addr, _ = values.buffer_info()
        _ck(self.lib.cuMemcpyHtoD_v2(p, addr, len(values) * 4), "cuMemcpyHtoD")
        return p

    def download_f32(self, ptr: int, n: int) -> array:
        out = array("f", bytes(4 * n))
        addr, _ = out.buffer_info()
        _ck(self.lib.cuMemcpyDtoH_v2(addr, ptr, n * 4), "cuMemcpyDtoH")
        return out

    def free(self, ptr: int) -> None:
        if ptr in self._allocs:
            self._allocs.remove(ptr)
            _ck(self.lib.cuMemFree_v2(ptr), "cuMemFree")

    def upload_bytes(self, arr) -> int:
        """Copy a C-contiguous numpy array (or any object with .ctypes.data and .nbytes) to the device."""
        p = self.alloc(arr.nbytes)
        _ck(self.lib.cuMemcpyHtoD_v2(p, arr.ctypes.data, arr.nbytes), "cuMemcpyHtoD")
        return p

    def download_array(self, ptr: int, shape, dtype):
        import numpy as np
        out = np.empty(shape, dtype=dtype)
        _ck(self.lib.cuMemcpyDtoH_v2(out.ctypes.data, ptr, out.nbytes), "cuMemcpyDtoH")
        return out

    # ---- modules and launches ----
    def load_ptx(self, ptx: Path) -> ctypes.c_void_p:
        import hashlib
        mod = ctypes.c_void_p()
        raw = ptx.read_bytes()
        data = ctypes.create_string_buffer(raw + b"\0")
        _ck(self.lib.cuModuleLoadData(ctypes.byref(mod), data), f"cuModuleLoadData({ptx.name})")
        self.loaded_ptx.append(hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest())
        return mod

    def function(self, module: ctypes.c_void_p, name: str) -> ctypes.c_void_p:
        fn = ctypes.c_void_p()
        _ck(self.lib.cuModuleGetFunction(ctypes.byref(fn), module, name.encode()), f"cuModuleGetFunction({name})")
        return fn

    def launch(self, fn, grid: tuple[int, int, int], block: tuple[int, int, int], shared_bytes: int, args: list):
        """`args` are ctypes scalars (c_uint64 pointers, c_uint32 ...), passed by address as CUDA expects."""
        holders = [a if isinstance(a, ctypes._SimpleCData) else ctypes.c_uint64(a) for a in args]
        argv = (ctypes.c_void_p * len(holders))(*[ctypes.cast(ctypes.byref(h), ctypes.c_void_p) for h in holders])
        _ck(self.lib.cuLaunchKernel(fn, *grid, *block, shared_bytes, None, argv, None), "cuLaunchKernel")
        _ck(self.lib.cuCtxSynchronize(), "cuCtxSynchronize (kernel execution)")
        if all(v > 0 for v in (*grid, *block)):
            self.launches += 1


# ---- exact IEEE-754 binary32 helpers for host oracles ----
# Python floats are binary64. For +, -, *, / and sqrt of binary32 operands, computing in binary64 and rounding
# once to binary32 gives the correctly rounded binary32 result (binary64 has >= 2*24+2 bits).

_F = struct.Struct("<f")
_I = struct.Struct("<I")


def f32(x: float) -> float:
    return _F.unpack(_F.pack(x))[0]


def bits(x: float) -> int:
    return _I.unpack(_F.pack(x))[0]


def from_bits(u: int) -> float:
    return _F.unpack(_I.pack(u & 0xFFFFFFFF))[0]


def is_nan32(x: float) -> bool:
    return x != x


def feq(a: float, b: float) -> bool:
    """Equality modulo NaN sign/payload (docs/03-semantics.md §3.1), compared bitwise otherwise."""
    return (is_nan32(a) and is_nan32(b)) or bits(a) == bits(b)
