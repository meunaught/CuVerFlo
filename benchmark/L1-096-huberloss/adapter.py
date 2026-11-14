import ctypes
import numpy as np
from kbv.adapters import Case,ptr,order_code,generic_output_mutants
CLAIM='G2'
KERNEL='candidate_kernel'
ORDER='Chunked(65536, TwoLevel(256), TwoLevel(256))'
BLOCK=256
V2B64_TOL=(1e-9,0.)
def c(name,a,b):return Case(name,[np.ascontiguousarray(a,dtype=np.float32),np.ascontiguousarray(b,dtype=np.float32)])
def cases(suite):
 r=np.random.default_rng(96)
 if suite=='v2a':return [c('quadratic-linear-boundaries',[[0,.5,1,2],[-.5,-1,-2,3]],np.zeros((2,4))),c('dyadic-original-range',r.integers(0,17,(3,257))/16,r.integers(0,17,(3,257))/16),c('broadcast-target',[[0,1,2],[3,4,5]],[0,1,2])]
 if suite=='v2c':
  a=np.zeros((1,16777217),np.float32);a[0,0]=1
  return [c('nonrepresentable-mean-count-single-half-term',a,np.zeros_like(a)),c('signed-zero-and-categories',[[0.,-0.,np.inf,-np.inf,np.nan,1e-30]],[[0.,0.,np.inf,0.,1.,0.]]),c('branch-neighbours',np.array([0x3f7fffff,0x3f800000,0x3f800001],np.uint32).view(np.float32),np.zeros(3)),c('empty-mean',np.empty((0,3)),np.empty((0,3)))]
 if suite=='v2b':return [c('original-reduction-length',r.random((32768,32768),dtype=np.float32),r.random((32768,32768),dtype=np.float32)),c('mixed-branches',r.standard_normal((3,257))*3,r.standard_normal((3,257)))]
 if suite=='stress':return cases('v2a')+[c('nonfinite',[[np.nan,np.inf,-np.inf,-0.]],[[0.,0.,0.,0.]])]+[c('length-'+str(n),r.standard_normal((1,n))*2,r.standard_normal((1,n))) for n in (1,255,256,257,65537)]
 raise KeyError(suite)
def layout(case):
 a,b=np.broadcast_arrays(*case.inputs);return [np.ascontiguousarray(a),np.ascontiguousarray(b)],a.size
def run_ref(lib,case):
 xs,n=layout(case);y=np.empty((),xs[0].dtype);code=order_code(ORDER)
 assert lib.kbv_ref(*[ptr(x) for x in xs],ptr(y),ctypes.c_uint64(n),ptr(code))==0
 return [y]
def post_check(lib,case,outputs):
 xs,n=layout(case);y=np.ascontiguousarray(outputs[0]);code=order_code(ORDER)
 if outputs[0].shape!=() or y.dtype!=xs[0].dtype:return False
 return lib.kbv_post_check(*[ptr(x) for x in xs],ptr(y),ctypes.c_uint64(n),ptr(code))==1
def run_gpu(gpu,fn,case):
 xs,n=layout(case);ps=[]
 try:
  ps=[gpu.upload_bytes(x) if n else gpu.alloc(4) for x in xs];ps.append(gpu.alloc(4))
  gpu.launch(fn,(1,1,1),(256,1,1),0,[ctypes.c_uint64(p) for p in ps]+[ctypes.c_uint64(n)])
  return [gpu.download_array(ps[-1],(),np.float32)]
 finally:
  for p in ps:gpu.free(p)
def run_torch_cuda(gpu,fn,args,init,module=None):
 import torch
 xs=[x.contiguous() for x in torch.broadcast_tensors(*args)];n=xs[0].numel();y=torch.empty((),dtype=xs[0].dtype,device=xs[0].device);torch.cuda.synchronize()
 gpu.launch(fn,(1,1,1),(256,1,1),0,[ctypes.c_uint64(x.data_ptr()) for x in xs+[y]]+[ctypes.c_uint64(n)])
 return y
def output_mutants(case,outputs):
 return generic_output_mutants(outputs)+[('missing-mean',[np.asarray(outputs[0]*max(1,layout(case)[1]),dtype=outputs[0].dtype)])]
