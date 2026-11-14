"""Every TF32 rounding boundary, both signs, plus reproducible raw encodings."""
import ctypes
from pathlib import Path
import numpy as np
import pytest
from kbv import config,cuda,device,entrybuild as EB
from kbv.toolchain import host_available

CFG=config.Config(Path(__file__).resolve().parents[2])
HERE=Path(__file__).parent/'bindings'
reasons=[why for ok,why in (cuda.available(),device.available(CFG),host_available(CFG)) if not ok]
pytestmark=pytest.mark.skipif(bool(reasons),reason='; '.join(reasons))


def test_host_device_tf32_rna_format():
    # Generate all positive finite midpoint encodings and their neighbors.
    # The oracle works in float64 using powers of two and floor, independently
    # of the Rust binding's integer carry/masking implementation.
    mid=np.arange(4096,0x7f800000,8192,dtype=np.uint32)
    bits=np.concatenate((mid-1,mid,mid+1))
    rng=np.random.default_rng(691032)
    bits=np.concatenate((bits,rng.integers(0,2**32,200000,dtype=np.uint32),
                         np.array([0,0x7f800000,0x7f800001,0x7fc00000,0x7fffffff],np.uint32)))
    bits=np.concatenate((bits,bits|np.uint32(0x80000000)))
    x=bits.view(np.float32)
    absolute=np.abs(x.astype(np.float64))
    finite=np.isfinite(absolute)
    _,exponent=np.frexp(np.where(finite,absolute,0))
    quantum=np.ldexp(np.ones(len(x),np.float64),np.maximum(exponent-11,-136))
    with np.errstate(invalid='ignore',over='ignore'):
        magnitude=np.floor(absolute/quantum+0.5)*quantum
        want=np.copysign(magnitude,x).astype(np.float32)
    rep=device.build_kernel(CFG,HERE/'tf32_device.rs','tf32_binding')
    assert rep.ok,rep.violations
    lib=ctypes.CDLL(str(EB.build_host_cdylib(CFG,'tf32_binding_host',HERE/'tf32_host.rs')))
    host=np.empty_like(x)
    lib.kbv_tf32(ctypes.c_void_p(x.ctypes.data),ctypes.c_void_p(host.ctypes.data),ctypes.c_uint64(len(x)))
    with cuda.Gpu() as g:
        fn=g.function(g.load_ptx(rep.ptx),'tf32_kernel')
        src,out=g.upload_bytes(x),g.alloc(x.nbytes)
        try:
            g.launch(fn,((len(x)+255)//256,1,1),(256,1,1),0,
                     [ctypes.c_uint64(src),ctypes.c_uint64(out),ctypes.c_uint64(len(x))])
            got=g.download_array(out,x.shape,np.float32)
        finally:
            g.free(src);g.free(out)
    for result in (host,got):
        assert np.array_equal(np.isnan(result),np.isnan(want))
        keep=~np.isnan(want)
        assert np.array_equal(result.view(np.uint32)[keep],want.view(np.uint32)[keep])
    from kbv.eval_f32 import F32,round_tf32
    for i in np.linspace(0,len(bits)-1,2048,dtype=int):
        assert round_tf32(F32(int(bits[i]))).feq(F32(int(got.view(np.uint32)[i])))
