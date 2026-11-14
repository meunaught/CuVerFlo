"""Explicit unary graph suites, kept distinct from the GPU implementation."""
import ctypes
import numpy as np
from kbv.adapters import Case,ptr,generic_output_mutants
TASK=21
PARAM=False
DEFAULT=1.0
CLAIM='G2'
KERNEL='unary_kernel'
BLOCK=256
V2B64_TOL=(1e-9,0.0)
V2B_TOL=(1e-5,1e-7)

def make(name,values,scalar=None):
    a=np.asarray(values,dtype=np.float32)
    if a.ndim!=2:a=a.reshape(1,-1)
    return Case(name,[np.ascontiguousarray(a)],init=([DEFAULT if scalar is None else scalar] if PARAM else []))

def cases(suite):
    rng=np.random.default_rng(TASK)
    if suite=='v2a':
        exact={20:[-8,-4,0,4,8],21:[0],22:[0,-0.],25:[0,-0.],27:[0,1,2,4],28:[-3,0,3],29:[21,22,32],30:[-3,-1,0,1,3],31:[0,1,2,4]}[TASK]
        return [make('exact-graph-points',exact,.25 if TASK==20 else None)]
    if suite=='v2c':
        a=np.array([0,0x80000000,1,0x80000001,0x007fffff,0x807fffff,0x7f800000,0xff800000,0x7fc00001,0xffc12345],dtype=np.uint32).view(np.float32)
        rows=[make('categories-zero-sign-subnormals',a),make('empty',np.empty((0,3),np.float32))]
        if PARAM:rows += [make('nondefault-scalar-'+str(s),a,s) for s in (0.,.25,2.,-1.)]
        if TASK==28:rows.append(make('clamp-boundaries-and-neighbours',np.array([0xc0400001,0xc0400000,0xc03fffff,0x403fffff,0x40400000,0x40400001],np.uint32).view(np.float32)))
        if TASK==29:rows.append(make('threshold-neighbours',np.array([0x419fffff,0x41a00000,0x41a00001],np.uint32).view(np.float32)))
        return rows
    if suite=='v2b':
        return [make('original-range',rng.random((7,257),dtype=np.float32)),make('negative-positive',np.linspace(-10,10,4097,dtype=np.float32))]
    if suite=='stress':
        rows=cases('v2a')+cases('v2c')+[make('tail257',rng.standard_normal(257)),make('large',rng.standard_normal((1<<20)+7)),make('wide',np.array([-1e30,-100,-20,-3,-1,0,1,3,20,100,1e30],np.float32))]
        if PARAM: rows += [make('nondefault-branches',np.arange(-8,9),.5)]
        return rows
    raise KeyError(suite)

def scalar(case):return float(case.init[0]) if case.init else DEFAULT
def run_ref(lib,case):
    x=np.ascontiguousarray(case.inputs[0]);y=np.empty_like(x)
    args=[ptr(x),ptr(y),ctypes.c_uint64(x.size)]
    if PARAM:args.append((ctypes.c_double if x.dtype==np.float64 else ctypes.c_float)(scalar(case)))
    assert lib.kbv_ref(*args)==0
    return [y]
def post_check(lib,case,outputs):
    x=np.ascontiguousarray(case.inputs[0]);y=np.ascontiguousarray(outputs[0])
    if y.shape!=x.shape or y.dtype!=x.dtype:return False
    args=[ptr(x),ptr(y),ctypes.c_uint64(x.size)]
    if PARAM:args.append(ctypes.c_float(scalar(case)))
    return lib.kbv_post_check(*args)==1
def run_gpu(gpu,fn,case):
    x=np.ascontiguousarray(case.inputs[0],dtype=np.float32);n=x.size
    dx=gpu.upload_bytes(x) if n else gpu.alloc(4);dy=gpu.alloc(max(1,n)*4)
    try:
        args=[ctypes.c_uint64(dx),ctypes.c_uint64(dy),ctypes.c_uint64(n)]
        if PARAM:args.append(ctypes.c_float(scalar(case)))
        gpu.launch(fn,(max(1,(n+255)//256),1,1),(256,1,1),0,args)
        return [gpu.download_array(dy,x.shape,np.float32)]
    finally:gpu.free(dx);gpu.free(dy)
def run_torch_cuda(gpu,fn,args,init,module=None):
    import torch
    x=args[0].contiguous();y=torch.empty_like(x);n=x.numel();torch.cuda.synchronize()
    abi=[ctypes.c_uint64(x.data_ptr()),ctypes.c_uint64(y.data_ptr()),ctypes.c_uint64(n)]
    if PARAM:abi.append(ctypes.c_float(float(init[0]) if init else DEFAULT))
    gpu.launch(fn,(max(1,(n+255)//256),1,1),(256,1,1),0,abi)
    return y
def output_mutants(case,outputs):
    muts=generic_output_mutants(outputs)
    if not np.array_equal(outputs[0],case.inputs[0],equal_nan=True):muts.append(('identity',[case.inputs[0].copy()]))
    return muts
