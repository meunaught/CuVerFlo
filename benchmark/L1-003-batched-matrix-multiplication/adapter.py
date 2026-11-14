"""Declared-order matrix products; separate float multiplication and addition."""
import ctypes
import numpy as np
from kbv.adapters import Case,ptr,order_code,generic_output_mutants
CLAIM="G2"
KERNEL="matmul_kernel"
ORDER="Linear"
V2B64_TOL=(1e-9,0.0)
BLOCK=256
TASK=3
def c(name,a,b):return Case(name,[np.ascontiguousarray(a,dtype=np.float32),np.ascontiguousarray(b,dtype=np.float32)])
def shaped(a):return a[0] if TASK==2 else a
def cases(suite):
    rng=np.random.default_rng(TASK)
    def ints(name,batch,m,k,n):return c(name,shaped(rng.integers(-8,9,(batch,m,k))),shaped(rng.integers(-8,9,(batch,k,n))))
    if suite=="v2a":return [ints("unequal-axes",1,3,7,5),ints("tail257",1,2,257,3),ints("original-reduction-length",1,2,8192 if TASK==2 else 1024,3),ints("empty-output",1,0,3,5),ints("empty-reduction",1,2,0,3)]+([ints("independent-batches",3,2,7,5)] if TASK==3 else [])
    if suite=="v2c":
        def pair(name,a,b):return c(name,shaped(np.array(a,np.float32).reshape(1,1,-1)),shaped(np.array(b,np.float32).reshape(1,-1,1)))
        rows=[pair("single-negative-zero",[-0.],[1.]),pair("negative-zero-products",[-0.,-0.],[1.,1.]),pair("infinity-times-zero",[np.inf,1.],[0.,1.]),pair("opposite-infinities",[np.inf,-np.inf],[1.,1.]),pair("nan-propagation",[1.,np.nan],[1.,1.]),pair("subnormal-product",[np.finfo(np.float32).smallest_subnormal],[1.])]
        for batch,m,n in tuple((batch,m,n) for batch in (1,2,3) for m,n in ((1,1),(1,2),(2,1),(2,3))):
            rows.append(c(f"K1-row-column-batch-{batch}-{m}-{n}",shaped(np.full((batch,m,1),-0.,np.float32)),shaped(np.ones((batch,1,n),np.float32))))
        return rows
    if suite=="stress":
        return cases("v2a")+cases("v2c")+[c("normal",shaped(rng.standard_normal((1,7,257))),shaped(rng.standard_normal((1,257,5)))),c("wide-range",shaped(rng.standard_normal((1,3,17))*1e19),shaped(rng.standard_normal((1,17,5))*1e19))]
    raise KeyError(suite)
def dims(case):
    a,b=case.inputs
    if TASK==2:
        m,k=a.shape;kk,n=b.shape;batch=1;shape=(m,n)
    else:
        batch,m,k=a.shape;bb,kk,n=b.shape;assert bb==batch;shape=(batch,m,n)
    assert kk==k
    return a,b,(batch,m,k,n),shape
def params(ds):return [ctypes.c_uint64(d) for d in ds]
def run_ref(lib,case,order=ORDER):
    a,b,ds,shape=dims(case);y=np.empty(shape,a.dtype);code=order_code(order)
    assert lib.kbv_ref(ptr(a),ptr(b),ptr(y),*params(ds),ptr(code))==0
    return [y]
def post_check(lib,case,outputs,order=ORDER):
    a,b,ds,shape=dims(case);y=np.ascontiguousarray(outputs[0]);code=order_code(order)
    if y.shape!=shape or y.dtype!=a.dtype:return False
    return lib.kbv_post_check(ptr(a),ptr(b),ptr(y),*params(ds),ptr(code))==1
def run_gpu(gpu,fn,case):
    a,b,ds,shape=dims(case);nout=int(np.prod(shape))
    da=gpu.upload_bytes(a) if a.size else gpu.alloc(4);db=gpu.upload_bytes(b) if b.size else gpu.alloc(4);dy=gpu.alloc(max(1,nout)*4)
    try:
        gpu.launch(fn,(max(1,(nout+255)//256),1,1),(256,1,1),0,[ctypes.c_uint64(da),ctypes.c_uint64(db),ctypes.c_uint64(dy),*params(ds)])
        return [gpu.download_array(dy,shape,np.float32)]
    finally:gpu.free(da);gpu.free(db);gpu.free(dy)
def output_mutants(case,outputs):
    a,b,ds,shape=dims(case);y=outputs[0]
    muts=generic_output_mutants(outputs)
    if y.size and shape[-1]>1:muts.append(("wrong-column",[np.roll(y,1,axis=-1)]))
    if TASK==3 and shape[0]>1:muts.append(("broadcast-first-batch",[np.repeat(y[:1],shape[0],axis=0)]))
    return [(name,ys) for name,ys in muts if ys[0].shape!=y.shape or not np.array_equal(ys[0].view(np.uint32),y.view(np.uint32))]
def run_torch_cuda(gpu,fn,args,init,module=None):
    import torch
    a,b=[t.contiguous() for t in args]
    if TASK==2:m,k=a.shape;kk,n=b.shape;batch=1;shape=(m,n)
    else:batch,m,k=a.shape;bb,kk,n=b.shape;shape=(batch,m,n)
    assert k==kk
    y=torch.empty(shape,dtype=a.dtype,device=a.device);nout=y.numel();torch.cuda.synchronize()
    gpu.launch(fn,(max(1,(nout+255)//256),1,1),(256,1,1),0,[ctypes.c_uint64(a.data_ptr()),ctypes.c_uint64(b.data_ptr()),ctypes.c_uint64(y.data_ptr()),*params((batch,m,k,n))])
    return y
