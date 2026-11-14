import ctypes
import numpy as np
from kbv.adapters import Case,ptr,generic_output_mutants
CLAIM='G2'
KERNEL='diag_kernel'
BLOCK=256
V2B64_TOL=(1e-9,0.)
def c(name,a,x):return Case(name,[np.ascontiguousarray(a,dtype=np.float32),np.ascontiguousarray(x,dtype=np.float32)])
def cases(suite):
 r=np.random.default_rng(12)
 if suite=='v2a':return [c('row-sentinels',[-2,0,3],np.arange(15).reshape(3,5)),c('empty-rows',[],np.empty((0,7))),c('empty-columns',[1,2],np.empty((2,0))),c('singleton',[-2],[[4]])]
 if suite=='v2c':
  a=np.array([0,0x80000000,1,0x80000001,0x7f800000,0xff800000,0x7fc00001],np.uint32).view(np.float32)
  return [c('all-category-products',a,np.tile(a,(a.size,1))),c('direct-versus-dense-diagonal',[1,2],[[1,np.inf],[np.inf,3]])]
 if suite=='v2b':return [c('original-range',r.random(17,dtype=np.float32),r.random((17,257),dtype=np.float32))]
 if suite=='stress':return cases('v2a')+cases('v2c')+[c('boundary-'+str(m),r.standard_normal(7),r.standard_normal((7,m))) for m in (1,255,256,257,4096)]
 raise KeyError(suite)
def dims(case):
 a,x=case.inputs;n,m=x.shape;assert a.shape==(n,);return a,x,n,m
def run_ref(lib,case):
 a,x,n,m=dims(case);y=np.empty_like(x);assert lib.kbv_ref(ptr(a),ptr(x),ptr(y),ctypes.c_uint64(n),ctypes.c_uint64(m))==0;return [y]
def post_check(lib,case,outputs):
 a,x,n,m=dims(case);y=np.ascontiguousarray(outputs[0])
 if y.shape!=x.shape or y.dtype!=x.dtype:return False
 return lib.kbv_post_check(ptr(a),ptr(x),ptr(y),ctypes.c_uint64(n),ctypes.c_uint64(m))==1
def run_gpu(gpu,fn,case):
 a,x,n,m=dims(case);ps=[]
 try:
  ps=[gpu.upload_bytes(z) if z.size else gpu.alloc(4) for z in (a,x)];ps.append(gpu.alloc(max(1,x.size)*4))
  gpu.launch(fn,(max(1,(x.size+255)//256),1,1),(256,1,1),0,[ctypes.c_uint64(p) for p in ps]+[ctypes.c_uint64(n),ctypes.c_uint64(m)])
  return [gpu.download_array(ps[-1],x.shape,np.float32)]
 finally:
  for p in ps:gpu.free(p)
def run_torch_cuda(gpu,fn,args,init,module=None):
 import torch
 a,x=[z.contiguous() for z in args];n,m=x.shape;y=torch.empty_like(x);torch.cuda.synchronize()
 gpu.launch(fn,(max(1,(x.numel()+255)//256),1,1),(256,1,1),0,[ctypes.c_uint64(z.data_ptr()) for z in (a,x,y)]+[ctypes.c_uint64(n),ctypes.c_uint64(m)])
 return y
def output_mutants(case,outputs):
 out=generic_output_mutants(outputs);a,x,n,m=dims(case)
 if n>1:out.append(('wrong-broadcast-row',[np.roll(outputs[0],1,axis=0)]))
 return out
