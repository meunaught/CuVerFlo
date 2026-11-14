import ctypes
import numpy as np
from kbv.adapters import Case,ptr,order_code,generic_output_mutants
CLAIM='G2'
KERNEL='cross_entropy_kernel'
ORDER='Blocked(256, TwoLevel(256), TwoLevel(256))'
V2B_TOL=(1e-5,1e-7)
V2B64_TOL=(1e-9,0.)
BLOCK=256
def c(name,x,t):return Case(name,[np.ascontiguousarray(x,dtype=np.float32),np.ascontiguousarray(t,dtype=np.int64)])
def cases(suite):
 r=np.random.default_rng(95)
 if suite=='v2a':return [c('finite-exact-wrong-class',[[0,-100],[-100,0]],[1,0]),c('stable-large-shift',[[512,412],[412,512]],[1,0]),c('single-supported-class',[[0,-np.inf,-np.inf],[-np.inf,0,-np.inf]],[0,1]),c('ignore-one-row',[[0,-100],[np.nan,np.inf]],[1,-100])]
 if suite=='v2c':
  rows=16777217;x=np.empty((rows,2),np.float32);x[:,0]=0;x[:,1]=-np.inf;t=np.zeros(rows,np.int64);x[0,1]=-100;t[0]=1
  large_rows=33554435;large_x=np.empty((large_rows,2),np.float32);large_x[:,0]=0;large_x[:,1]=-np.inf;large_t=np.zeros(large_rows,np.int64);large_x[0,1]=-100;large_t[0]=1
  return [c('nonrepresentable-valid-count-single-exact-loss',x,t),c('floating-count-tree-rounding',large_x,large_t),c('all-ignored',[[np.nan,np.inf],[0,-100]],[-100,-100]),c('empty-batch',np.empty((0,3)),np.empty(0,np.int64)),c('nonfinite-rows',[[np.inf,0],[-np.inf,-np.inf],[np.nan,1]],[0,1,1]),c('finite-extreme-logits',[[1e38,-1e38],[-1e38,1e38]],[1,0]),c('negative-infinite-selected',[[0,-np.inf]],[1]),c('single-class-zero-sign',[[0],[-0.]],[0,0]),c('subnormal-logits',[[0,np.finfo(np.float32).smallest_subnormal]],[1])]
 if suite=='v2b':return [c('original-class-count',r.random((2,4096),dtype=np.float32),[0,4095]),c('original-batch-count',r.random((32768,3),dtype=np.float32),r.integers(0,3,32768,dtype=np.int64))]
 if suite=='stress':return cases('v2a')+cases('v2b')+[c('width-'+str(n),r.standard_normal((3,n)),[0,n-1,n//2]) for n in (1,255,256,257)]
 raise KeyError(suite)
def layout(case):
 x,t=case.inputs;assert x.ndim==2 and t.shape==(x.shape[0],) and t.dtype==np.int64
 rows,d=x.shape;assert d>0 and np.all((t==-100)|((t>=0)&(t<d)));return x,t,rows,d
def inner(d):return 'Linear' if d<=256 else ORDER
def run_ref(lib,case):
 x,t,rows,d=layout(case);y=np.empty((),x.dtype);ic=order_code(inner(d));oc=order_code(ORDER)
 assert lib.kbv_ref(ptr(x),ptr(t),ptr(y),ctypes.c_uint64(rows),ctypes.c_uint64(d),ptr(ic),ptr(oc))==0;return [y]
def post_check(lib,case,outputs):
 x,t,rows,d=layout(case);y=np.ascontiguousarray(outputs[0]);ic=order_code(inner(d));oc=order_code(ORDER)
 if outputs[0].shape!=() or y.dtype!=x.dtype:return False
 return lib.kbv_post_check(ptr(x),ptr(t),ptr(y),ctypes.c_uint64(rows),ctypes.c_uint64(d),ptr(ic),ptr(oc))==1
def run_gpu(gpu,fn,case):
 x,t,rows,d=layout(case);ps=[]
 try:
  ps=[gpu.upload_bytes(v) if v.size else gpu.alloc(4) for v in (x,t)];ps.append(gpu.alloc(4))
  gpu.launch(fn,(1,1,1),(256,1,1),0,[ctypes.c_uint64(p) for p in ps]+[ctypes.c_uint64(rows),ctypes.c_uint64(d)])
  return [gpu.download_array(ps[-1],(),np.float32)]
 finally:
  for p in ps:gpu.free(p)
def run_torch_cuda(gpu,fn,args,init,module=None):
 import torch
 x,t=[a.contiguous() for a in args]
 if t.dtype!=torch.int64:raise TypeError('cross_entropy targets must remain int64 at the native ABI')
 rows,d=x.shape;y=torch.empty((),device=x.device,dtype=x.dtype);torch.cuda.synchronize()
 gpu.launch(fn,(1,1,1),(256,1,1),0,[ctypes.c_uint64(v.data_ptr()) for v in (x,t,y)]+[ctypes.c_uint64(rows),ctypes.c_uint64(d)]);return y
def output_mutants(case,outputs):
 out=generic_output_mutants(outputs);x,t,rows,d=layout(case)
 if rows>1 and np.isfinite(outputs[0]) and outputs[0]!=0:out.append(('missing-final-divisor',[np.asarray(outputs[0]*rows,dtype=outputs[0].dtype)]))
 return out
