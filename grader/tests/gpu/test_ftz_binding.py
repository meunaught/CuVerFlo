"""Every f32 subnormal encoding and independent normal/exceptional controls."""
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


def test_all_subnormals_host_device_preserve_zero_sign_and_other_values():
    bits=np.arange(0x00800000,dtype=np.uint32)
    rng=np.random.default_rng(720132)
    bits=np.concatenate((bits,rng.integers(0,2**32,200000,dtype=np.uint32),
                        np.array([0x00800000,0x7f7fffff,0x7f800000,0x7f800001,0x7fc00000],np.uint32)))
    bits=np.concatenate((bits,bits|np.uint32(0x80000000)))
    x=bits.view(np.float32)
    with np.errstate(invalid='ignore'):
        want=np.where(np.abs(x.astype(np.float64))<2.**-126,np.copysign(np.zeros_like(x),x),x)
    rep=device.build_kernel(CFG,HERE/'ftz_device.rs','ftz_binding')
    assert rep.ok,rep.violations
    lib=ctypes.CDLL(str(EB.build_host_cdylib(CFG,'ftz_binding_host',HERE/'ftz_host.rs')))
    host=np.empty_like(x)
    lib.kbv_ftz(ctypes.c_void_p(x.ctypes.data),ctypes.c_void_p(host.ctypes.data),ctypes.c_uint64(len(x)))
    with cuda.Gpu() as g:
        fn=g.function(g.load_ptx(rep.ptx),'ftz_kernel')
        src,out=g.upload_bytes(x),g.alloc(x.nbytes)
        try:
            g.launch(fn,((len(x)+255)//256,1,1),(256,1,1),0,
                [ctypes.c_uint64(src),ctypes.c_uint64(out),ctypes.c_uint64(len(x))])
            got=g.download_array(out,x.shape,np.float32)
        finally:
            g.free(src);g.free(out)
    for result in (host,got):
        assert np.array_equal(np.isnan(result),np.isnan(want))
        finite=~np.isnan(want)
        assert np.array_equal(result.view(np.uint32)[finite],want.view(np.uint32)[finite])
    from kbv.eval_f32 import F32,flush
    for i in np.linspace(0,len(bits)-1,2048,dtype=int):
        assert flush(F32(int(bits[i]))).feq(F32(int(got.view(np.uint32)[i])))
