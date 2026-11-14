import ctypes,math
import numpy as np
from kbv.adapters import Case,ptr,order_code,generic_output_mutants
CLAIM='G2'
KERNEL='triplet_kernel'
ORDER='Blocked(256, TwoLevel(256), TwoLevel(256))'
V2B_TOL=(1e-5,1e-7)
V2B64_TOL=(1e-9,0.)
BLOCK=256
def c(name,a,p,b,margin=1.):return Case(name,[np.ascontiguousarray(v,dtype=np.float32) for v in (a,p,b)],init=[margin])
def cases(suite):
 r=np.random.default_rng(99)
 def zeros(name,b,d,margin=1.):return c(name,np.full((b,d),-np.float32(1e-6)),np.zeros((b,d)),np.zeros((b,d)),margin)
 if suite=='v2a':return [zeros('unequal-axes-exact-zero-distances',3,7),zeros('nondefault-margin',2,5,.5),zeros('empty-feature-norm',3,0),zeros('singleton-exact-zero-distance',1,1)]
 if suite=='v2c':
  n=16777217;a=np.zeros((n,1),np.float32);p=a.copy();b=np.full((n,1),4.,np.float32);b[0]=0
  return [c('nonrepresentable-mean-count-single-rounded-loss',a,p,b),c('eps-inside-each-difference',[[0,0]],[[0,0]],[[1,1]]),c('both-clamp-branches',[[0],[0]],[[0],[0]],[[0],[4]]),c('nonfinite',[[np.nan],[np.inf],[-np.inf]],[[0],[np.inf],[0]],[[0],[0],[-np.inf]]),c('finite-square-overflow',[[1e38,1e38]],[[0,0]],[[-1e38,-1e38]]),c('one-dimensional-input',[0,0],[0,0],[1,1]),c('broadcasted-inputs',np.zeros((2,3)),np.zeros((1,3)),np.ones((2,1))),c('empty-batch',np.empty((0,3)),np.empty((0,3)),np.empty((0,3))),c('signed-zero-inputs',[[-0.,0.]],[[0.,-0.]],[[-0.,-0.]]),c('subnormal-inputs',[[np.finfo(np.float32).smallest_subnormal]],[[0]],[[0]])]
 if suite=='v2b':return [c('original-inner-length',r.random((2,8192),dtype=np.float32),r.random((2,8192),dtype=np.float32),r.random((2,8192),dtype=np.float32)),c('original-outer-length',r.random((32768,3),dtype=np.float32),r.random((32768,3),dtype=np.float32),r.random((32768,3),dtype=np.float32))]
 if suite=='stress':return cases('v2a')+cases('v2b')+[c('width-'+str(n),r.standard_normal((3,n)),r.standard_normal((3,n)),r.standard_normal((3,n))) for n in (1,255,256,257)]
 raise KeyError(suite)
def layout(case):
 xs=np.broadcast_arrays(*case.inputs);assert xs[0].ndim>=1
 d=xs[0].shape[-1];rows=math.prod(xs[0].shape[:-1]);return [np.ascontiguousarray(x) for x in xs],rows,d,float(case.init[0])
def inner(d):return 'Linear' if d<=256 else ORDER
def run_ref(lib,case):
 xs,rows,d,margin=layout(case);y=np.empty((),xs[0].dtype);ic=order_code(inner(d));oc=order_code(ORDER);scalar=ctypes.c_double if xs[0].dtype==np.float64 else ctypes.c_float
 assert lib.kbv_ref(*[ptr(x) for x in xs],ptr(y),ctypes.c_uint64(rows),ctypes.c_uint64(d),scalar(margin),ptr(ic),ptr(oc))==0;return [y]
def post_check(lib,case,outputs):
 xs,rows,d,margin=layout(case);y=np.ascontiguousarray(outputs[0]);ic=order_code(inner(d));oc=order_code(ORDER)
 if outputs[0].shape!=() or y.dtype!=xs[0].dtype:return False
 return lib.kbv_post_check(*[ptr(x) for x in xs],ptr(y),ctypes.c_uint64(rows),ctypes.c_uint64(d),ctypes.c_float(margin),ptr(ic),ptr(oc))==1
def run_gpu(gpu,fn,case):
 xs,rows,d,margin=layout(case);ps=[]
 try:
  ps=[gpu.upload_bytes(x) if x.size else gpu.alloc(4) for x in xs];ps.append(gpu.alloc(4))
  gpu.launch(fn,(1,1,1),(256,1,1),0,[ctypes.c_uint64(p) for p in ps]+[ctypes.c_uint64(rows),ctypes.c_uint64(d),ctypes.c_float(margin)])
  return [gpu.download_array(ps[-1],(),np.float32)]
 finally:
  for p in ps:gpu.free(p)
def run_torch_cuda(gpu,fn,args,init,module=None):
 import torch
 xs=[x.contiguous() for x in torch.broadcast_tensors(*args)];d=xs[0].shape[-1];rows=math.prod(xs[0].shape[:-1]);y=torch.empty((),device=xs[0].device,dtype=xs[0].dtype);torch.cuda.synchronize()
 gpu.launch(fn,(1,1,1),(256,1,1),0,[ctypes.c_uint64(t.data_ptr()) for t in xs+[y]]+[ctypes.c_uint64(rows),ctypes.c_uint64(d),ctypes.c_float(float(init[0]))]);return y
def output_mutants(case,outputs):return generic_output_mutants(outputs)+[('missing-outer-mean',[np.asarray(outputs[0]*max(1,layout(case)[1]),dtype=outputs[0].dtype)])]
