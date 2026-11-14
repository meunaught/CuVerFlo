"""Full-residency regression: more than VRAM, CUDA arithmetic, exact checksum."""
from pathlib import Path
import ctypes
import sys

import pytest

from kbv.config import Config
from kbv import framework_memory as M


class PointerAttributes13(ctypes.Structure):
    # Pinned CUDA 13 driver_types.h: the reserved tail is part of the ABI.
    _fields_ = [('type', ctypes.c_int), ('device', ctypes.c_int),
                ('devicePointer', ctypes.c_void_p), ('hostPointer', ctypes.c_void_p),
                ('reserved', ctypes.c_long * 8)]


def test_cuda_managed_oversubscription_and_hard_limit():
    torch = pytest.importorskip('torch')
    if not sys.platform.startswith('linux') or not torch.cuda.is_available():
        pytest.skip('managed CUDA regression requires a Linux CUDA worker')
    config = Config(Path(__file__).resolve().parents[2])
    mode, limit, reserve = M.settings(config)
    assert mode == 'managed'
    # int64 input avoids a hidden widening allocation during reduction.
    with M.allocation_scope(config, torch) as report:
        n = torch.cuda.get_device_properties(0).total_memory // 8 + 1048576
        assert n * 8 < limit
        tensor = torch.empty(n, dtype=torch.int64, device='cuda')
        runtime = ctypes.CDLL(str(M._runtime_library(torch)))
        assert ctypes.sizeof(PointerAttributes13) == 88
        attrs = PointerAttributes13()
        runtime.cudaPointerGetAttributes.argtypes = [ctypes.POINTER(PointerAttributes13), ctypes.c_void_p]
        runtime.cudaPointerGetAttributes.restype = ctypes.c_int
        assert runtime.cudaPointerGetAttributes(ctypes.byref(attrs), ctypes.c_void_p(tensor.data_ptr())) == 0
        assert attrs.type == 3  # cudaMemoryTypeManaged
        tensor.fill_(1)
        assert tensor.sum().item() == n
        del tensor
        # cuBLAS keeps handle/stream workspaces beyond local tensor lifetimes;
        # scope cleanup must release these rather than retaining the pool.
        a = torch.ones((32, 32), dtype=torch.float64, device='cuda')
        y = a @ a
        assert bool((y == 32).all())
        del a, y
        with pytest.raises(torch.OutOfMemoryError):
            torch.empty(limit + 512, dtype=torch.uint8, device='cuda')
    assert report['peak_backing_bytes'] > report['device_capacity_bytes']
    assert report['live_backing_bytes_after_cleanup'] == 0
    assert report['cuda_allocator_error'] == 0
    assert report['cublas_workspaces_released_after_execution']
