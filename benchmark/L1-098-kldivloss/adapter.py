import ctypes
import numpy as np
from kbv.adapters import Case,ptr,order_code,generic_output_mutants
CLAIM='G2'
KERNEL='candidate_kernel'
ORDER='Blocked(256, TwoLevel(256), TwoLevel(256))'
BLOCK=256
V2B_TOL=(1e-5,1e-7)
V2B64_TOL=(1e-9,0.)
def c(name,a,b):return Case(name,[np.ascontiguousarray(a,dtype=np.float32),np.ascontiguousarray(b,dtype=np.float32)])
def cases(suite):
 r=np.random.default_rng(98)
 if suite=='v2a':return [c('unit-zero-terms',np.ones((2,3)),[[0,1,0],[1,0,1]]),c('equal-self-log-cancellation',np.full((2,3),2),np.full((2,3),2)),c('empty-nonbatch',np.empty((2,0)),np.empty((2,0)))]
 if suite=='v2c':return [c('zero-target-nonfinite-log',[[0.,np.inf,np.nan]],[[0.,0.,0.]]),c('zero-target-finite-log',[[1.,2.,.5]],[[-0.,0.,0.]]),c('invalid-target',[[1.,1.,1.]],[[-1.,np.nan,np.inf]]),c('zero-batch',np.empty((0,3)),np.empty((0,3)))]
 if suite=='v2b':return [c('original-flat-reduction-length',np.full((16384,16384),1/16384,np.float32),np.full((16384,16384),1/16384,np.float32)),c('batchmean-versus-element-mean',[[.1,.2,.7],[.5,.25,.25]],[[.3,.3,.4],[.25,.25,.5]]),c('finite-negative-target-nan',r.random((2,257),dtype=np.float32)+.01,r.standard_normal((2,257))),c('subnormal-probabilities',np.full((1,3),np.finfo(np.float32).smallest_subnormal),[[1e-30,0.,1.]])]
 if suite=='stress':return cases('v2a')+cases('v2c')+[c('width-'+str(n),r.random((3,n),dtype=np.float32)+.01,r.random((3,n),dtype=np.float32)) for n in (1,255,256,257,4097)]
 raise KeyError(suite)
def layout(case):
 a,b=np.broadcast_arrays(*case.inputs);assert a.ndim>=1
 return [np.ascontiguousarray(a),np.ascontiguousarray(b)],a.size,a.shape[0]
def run_ref(lib,case):
 xs,n,rows=layout(case);y=np.empty((),xs[0].dtype);code=order_code(ORDER)
 assert lib.kbv_ref(*[ptr(x) for x in xs],ptr(y),ctypes.c_uint64(n),ctypes.c_uint64(rows),ptr(code))==0
 return [y]
def post_check(lib,case,outputs):
 xs,n,rows=layout(case);y=np.ascontiguousarray(outputs[0]);code=order_code(ORDER)
 if outputs[0].shape!=() or y.dtype!=xs[0].dtype:return False
 return lib.kbv_post_check(*[ptr(x) for x in xs],ptr(y),ctypes.c_uint64(n),ctypes.c_uint64(rows),ptr(code))==1
def run_gpu(gpu,fn,case):
 xs,n,rows=layout(case);ps=[]
 try:
  ps=[gpu.upload_bytes(x) if n else gpu.alloc(4) for x in xs];ps.append(gpu.alloc(4))
  gpu.launch(fn,(1,1,1),(256,1,1),0,[ctypes.c_uint64(p) for p in ps]+[ctypes.c_uint64(n),ctypes.c_uint64(rows)])
  return [gpu.download_array(ps[-1],(),np.float32)]
 finally:
  for p in ps:gpu.free(p)
def run_torch_cuda(gpu,fn,args,init,module=None):
 import torch
 xs=[x.contiguous() for x in torch.broadcast_tensors(*args)];n=xs[0].numel();rows=xs[0].shape[0];y=torch.empty((),dtype=xs[0].dtype,device=xs[0].device);torch.cuda.synchronize()
 gpu.launch(fn,(1,1,1),(256,1,1),0,[ctypes.c_uint64(x.data_ptr()) for x in xs+[y]]+[ctypes.c_uint64(n),ctypes.c_uint64(rows)])
 return y
def output_mutants(case,outputs):
 return generic_output_mutants(outputs)+[('element-mean-instead-of-batchmean',[np.asarray(outputs[0]/max(1,np.prod(case.inputs[0].shape[1:])),dtype=outputs[0].dtype)])]
