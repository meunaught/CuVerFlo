"""Exercise precision, zero signs, NaNs, scale rounding and exact int64 stores."""
import ctypes
import ctypes.util
from pathlib import Path
import pytest
from kbv import config,cuda,device,entrybuild as EB
from kbv.toolchain import host_available
CFG=config.Config(Path(__file__).resolve().parents[2])
HERE=Path(__file__).parent/'bindings'
reasons=[why for ok,why in (cuda.available(),device.available(CFG),host_available(CFG)) if not ok]
pytestmark=pytest.mark.skipif(bool(reasons),reason='; '.join(reasons))


def test_fma_is_single_rounded_on_host_and_device():
    np=pytest.importorskip('numpy')
    x=np.array([[1+2**-23,1-2**-23,-1], [3e38,316.0,-np.inf],
                [123.456,316.22778,-np.float32(123.456)*np.float32(316.22778)],
                [np.inf,0,1], [np.nan,1,2], [-0.,1,-0.],
                [np.finfo(np.float32).smallest_subnormal,0.5,0.]],np.float32)
    oracle=ctypes.CDLL(ctypes.util.find_library('m') or 'ucrtbase').fmaf
    oracle.argtypes=[ctypes.c_float]*3
    oracle.restype=ctypes.c_float
    expected=np.array([oracle(*map(float,row)) for row in x],np.float32)
    from kbv.eval_f32 import F32,fused_multiply_add
    for row,want in zip(x.view(np.uint32),expected.view(np.uint32)):
        assert fused_multiply_add(*(F32(int(b)) for b in row)).feq(F32(int(want)))
    assert expected[0]!=np.float32(np.float32(x[0,0]*x[0,1])+x[0,2])
    rep=device.build_kernel(CFG,HERE/'device.rs','numeric_fma')
    assert rep.ok,rep.violations
    lib=ctypes.CDLL(str(EB.build_host_cdylib(CFG,'numeric_fma_host',HERE/'host.rs')))
    host=np.empty(len(x),np.float32)
    lib.kbv_fma(ctypes.c_void_p(x.ctypes.data),ctypes.c_void_p(host.ctypes.data),ctypes.c_uint64(len(x)))
    with cuda.Gpu() as g:
        fn=g.function(g.load_ptx(rep.ptx),'fma_kernel')
        src,out=g.upload_bytes(x),g.alloc(host.nbytes)
        try:
            g.launch(fn,(1,1,1),(256,1,1),0,[ctypes.c_uint64(src),ctypes.c_uint64(out),ctypes.c_uint64(len(x))])
            got=g.download_array(out,host.shape,np.float32)
        finally:
            g.free(src);g.free(out)
    for result in (host,got):
        finite=~np.isnan(expected)
        assert np.array_equal(np.isnan(result),np.isnan(expected))
        assert np.array_equal(result.view(np.uint32)[finite],expected.view(np.uint32)[finite])

def test_shape_scalar_and_int64_host_device():
    np=pytest.importorskip('numpy')
    shape=np.array([1,3,4,17,1024,2**24+1,2**32+1,2**63+1],np.uint64)
    n=len(shape)
    rep=device.build_kernel(CFG,HERE/'device.rs','numeric_bindings')
    assert rep.ok,rep.violations
    lib=ctypes.CDLL(str(EB.build_host_cdylib(CFG,'numeric_bindings_host',HERE/'host.rs')))
    host=np.empty(n,np.float32)
    lib.kbv_bindings(ctypes.c_void_p(shape.ctypes.data),ctypes.c_void_p(host.ctypes.data),ctypes.c_uint64(n))
    with cuda.Gpu() as g:
        fn=g.function(g.load_ptx(rep.ptx),'bindings_kernel')
        src,scale,index=g.upload_bytes(shape),g.alloc(host.nbytes),g.alloc(n*8)
        try:
            g.launch(fn,(1,1,1),(256,1,1),0,[ctypes.c_uint64(p) for p in (src,scale,index,n)])
            got=g.download_array(scale,(n,),np.float32)
            indices=g.download_array(index,(n,),np.int64)
        finally:
            for p in (src,scale,index):g.free(p)
    expected=(1.0/np.sqrt(shape.astype(np.float64))).astype(np.float32)
    assert np.array_equal(host.view(np.uint32),expected.view(np.uint32))
    assert np.array_equal(got.view(np.uint32),expected.view(np.uint32))
    assert np.array_equal(indices,np.arange(n,dtype=np.int64)+9007199254740993)
