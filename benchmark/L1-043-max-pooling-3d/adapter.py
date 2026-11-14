import ctypes,math
import numpy as np
from kbv.adapters import Case,ptr,generic_output_mutants
CLAIM='G2E'
KERNEL='pool3d_kernel'
BLOCK=256
V2B64_NA='Bit-defined float32 selection and exact int64 movement; no arithmetic float64 diagnostic.'
def c(name,x,init):return Case(name,[np.ascontiguousarray(x,dtype=np.float32)],init=list(init))
def cases(suite):
 r=np.random.default_rng(43)
 if suite=='v2a':return [c('original-window-parameters',r.integers(-9,4,(1,2,11,12,13)),[3,2,1,3]),c('asymmetric-axes-indices',r.integers(-9,4,(2,3,5,6,7)),[(2,3,2),(1,2,2),(0,1,0),(1,1,2),True,False]),c('ceil-and-default-stride',r.integers(-9,4,(2,5,6,7)),[2,None,0,1,True,True]),c('empty-batch',np.empty((0,2,5,6,7)),[2,1,0,1,True,False])]
 if suite=='v2c':
  nan=np.arange(8,dtype=np.float32).reshape(1,1,2,2,2);nan.view(np.uint32).reshape(-1)[[1,6]]=[0x7fc00001,0x7fc00002]
  snan=nan.copy();snan.view(np.uint32).reshape(-1)[[1,6]]=[0x7f800001,0xff800002]
  neg=np.zeros((1,1,2,2,2),np.float32);neg.reshape(-1)[0]=-0.
  pos=neg.copy();pos.reshape(-1)[0]=0.;pos.reshape(-1)[1]=-0.
  return [c('last-nan-payload-and-index',nan,[2,1,0,1,True,False]),c('signaling-nan-payload',snan,[2,1,0,1,True,False]),c('negative-zero-tie-first',neg,[2,1,0,1,True,False]),c('positive-zero-tie-first',pos,[2,1,0,1,True,False]),c('negative-borders',-np.ones((1,1,3,3,3),np.float32),[3,1,1,1,True,False]),c('all-negative-infinity',np.full((1,1,3,3,3),-np.inf),[2,1,0,1,True,False]),c('all-padding-sampled-window',np.ones((1,1,1,1,1)),[2,2,1,3,True,True]),c('subnormal-selection',np.full((1,1,2,2,2),np.finfo(np.float32).smallest_subnormal),[2,1,0,1,True,False])]
 if suite=='v2b':return []
 if suite=='stress':return cases('v2a')+cases('v2c')+[c('tile-tail-'+str(n),r.standard_normal((1,2,4,5,n)),[2,1,0,1,True,False]) for n in (17,32,33)]
 raise KeyError(suite)
def triple(v):return tuple(v) if isinstance(v,(list,tuple)) else (v,v,v)
def shape_layout(shape,init):
 k=triple(init[0]);s=triple(init[1] if len(init)>1 and init[1] is not None else init[0]);p=triple(init[2] if len(init)>2 else 0);d=triple(init[3] if len(init)>3 else 1);indices=bool(init[4]) if len(init)>4 else False;ceil=bool(init[5]) if len(init)>5 else False
 assert len(shape) in (4,5);spatial=shape[-3:];outs=[]
 for i,kk,ss,pp,dd in zip(spatial,k,s,p,d):
  raw=(i+2*pp-dd*(kk-1)-1+(ss-1 if ceil else 0))//ss+1
  if ceil and (raw-1)*ss>=i+pp:raw-=1
  assert raw>0;outs.append(raw)
 dims=[math.prod(shape[:-3]),1,1,1]+list(spatial)+list(k)+list(s)+list(p)+list(d)+[0,0,0]+outs
 return dims,ceil,indices,tuple(shape[:-3])+tuple(outs)
def abi(ds,ceil,indices):return [ctypes.c_uint64(int(v)) for v in ds]+[ctypes.c_bool(ceil),ctypes.c_bool(indices)]
def unpack(flat,shape,indices):
 if not indices:return [flat.reshape(shape)]
 p=flat.reshape(-1,4);return [np.ascontiguousarray(p[:,0]).reshape(shape),np.ascontiguousarray(p[:,2:4]).view(np.int64).reshape(shape)]
def pack(outputs,shape,indices):
 if len(outputs)!=(2 if indices else 1) or outputs[0].dtype!=np.float32 or outputs[0].shape!=shape:return None
 if not indices:return np.ascontiguousarray(outputs[0]).reshape(-1)
 if outputs[1].dtype!=np.int64 or outputs[1].shape!=shape:return None
 p=np.zeros((math.prod(shape),4),np.float32);p[:,0]=outputs[0].reshape(-1);p[:,2:4]=np.ascontiguousarray(outputs[1]).reshape(-1).view(np.float32).reshape(-1,2);return p.reshape(-1)
def run_ref(lib,case):
 x=case.inputs[0];ds,ceil,indices,shape=shape_layout(x.shape,case.init);flat=np.empty(math.prod(shape)*(4 if indices else 1),np.float32)
 assert lib.kbv_ref(ptr(x),ptr(flat),*abi(ds,ceil,indices))==0;return unpack(flat,shape,indices)
def post_check(lib,case,outputs):
 x=case.inputs[0];ds,ceil,indices,shape=shape_layout(x.shape,case.init);flat=pack(outputs,shape,indices)
 return flat is not None and lib.kbv_post_check(ptr(x),ptr(flat),*abi(ds,ceil,indices))==1
def run_gpu(gpu,fn,case):
 x=case.inputs[0];ds,ceil,indices,shape=shape_layout(x.shape,case.init);n=math.prod(shape);nw=n*(4 if indices else 1);ps=[]
 try:
  ps=[gpu.upload_bytes(x) if x.size else gpu.alloc(4),gpu.alloc(max(1,nw)*4)]
  gpu.launch(fn,(max(1,(n+255)//256),1,1),(256,1,1),0,[ctypes.c_uint64(v) for v in ps]+abi(ds,ceil,indices))
  return unpack(gpu.download_array(ps[-1],(nw,),np.float32),shape,indices)
 finally:
  for p in ps:gpu.free(p)
def run_torch_cuda(gpu,fn,args,init,module=None):
 import torch
 x=args[0].contiguous();ds,ceil,indices,shape=shape_layout(x.shape,init);n=math.prod(shape);flat=torch.empty(n*(4 if indices else 1),device=x.device,dtype=x.dtype);torch.cuda.synchronize()
 gpu.launch(fn,(max(1,(n+255)//256),1,1),(256,1,1),0,[ctypes.c_uint64(x.data_ptr()),ctypes.c_uint64(flat.data_ptr())]+abi(ds,ceil,indices))
 if not indices:return flat.reshape(shape)
 return flat.reshape(-1,4)[:,0].reshape(shape),flat.view(torch.int64).reshape(-1,2)[:,1].reshape(shape)
def output_mutants(case,outputs):
 out=generic_output_mutants(outputs)
 if len(outputs)>1 and outputs[1].size:
  index=outputs[1].copy();index.reshape(-1)[0]^=1;out.append(('wrong-selected-index',[outputs[0],index]))
 return out
