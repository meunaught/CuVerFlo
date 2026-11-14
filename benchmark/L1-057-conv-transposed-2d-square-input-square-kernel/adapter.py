"""Task ABI and independent suites; all framework comparisons run through kbv on CUDA."""
import ctypes,importlib.util,inspect,pathlib,math
import numpy as np
from kbv.adapters import Case,ptr,order_code,generic_output_mutants
TASK=57
CLAIM='G2'
KERNEL='conv_kernel'
ORDER='Linear'
BLOCK=256
V2B64_TOL=(1e-9,0.)
_source=None
_configs={}
def source():
 global _source
 if _source is None:
  p=pathlib.Path(__file__).parent/'provenance/reference.py';spec=importlib.util.spec_from_file_location('original_conv_'+str(TASK),p);_source=importlib.util.module_from_spec(spec);spec.loader.exec_module(_source)
 return _source
def init_module(module,init):
 original=source().Model(*init)
 for name,child in original.named_children():module.add_module(name,child)
def config(init):
 key=repr(init)
 if key not in _configs:
  model=source().Model(*init)
  convs=[(name,m) for name,m in model.named_modules() if name and hasattr(m,'kernel_size') and hasattr(m,'weight')]
  assert len(convs)==1
  _configs[key]=(model,*convs[0])
 return _configs[key]
def changed(original,updates,small_kernel=False):
 sig=inspect.signature(source().Model);bound=sig.bind(*original);bound.apply_defaults()
 for name,value in updates.items():
  if name in bound.arguments:
   old=bound.arguments[name];bound.arguments[name]=tuple([value]*len(old)) if isinstance(old,(tuple,list)) else value
 if small_kernel:
  for name,old in list(bound.arguments.items()):
   if name.startswith('kernel_size'):bound.arguments[name]=tuple([2]*len(old)) if isinstance(old,(tuple,list)) else 2
 return list(bound.arguments.values())
def make(name,init,kind='integer',batch=1,spatial=None):
 model,child,conv=config(init);rank=len(conv.kernel_size);tr='Transpose' in type(conv).__name__
 if spatial is None:
  spatial=[]
  for k,s,p,d in zip(conv.kernel_size,conv.stride,conv.padding,conv.dilation):
   extent=d*(k-1)+1
   low=max(1,(2*p-extent+s-1)//s+1) if tr else max(1,extent-2*p)
   spatial.append(max(extent,low)+1)
 seed=TASK*1009+sum(map(ord,name));r=np.random.default_rng(seed)
 shape=(batch,conv.in_channels,*spatial);x=r.integers(-2,3,shape).astype(np.float32)
 state={key:r.integers(-2,3,tuple(v.shape)).astype(np.float32) for key,v in model.state_dict().items()}
 if kind=='dyadic':
  x=r.integers(0,8,shape).astype(np.float32)/8
  state={key:r.integers(-8,9,v.shape).astype(np.float32)/8 for key,v in state.items()}
 if kind in ('negative-zero','subnormal','nan-input','nan-input-times-zero','zero-times-inf','inf-input-times-zero'):
  x.fill(-0. if kind=='negative-zero' else np.finfo(np.float32).smallest_subnormal if kind=='subnormal' else np.nan if kind in ('nan-input','nan-input-times-zero') else np.inf if kind=='inf-input-times-zero' else 0.)
  for key,v in state.items():v.fill(0. if key.endswith('.bias') or kind in ('inf-input-times-zero','nan-input-times-zero') else np.inf if kind=='zero-times-inf' else 1.)
 return Case(name,[np.ascontiguousarray(x)],init=list(init),state={key:np.ascontiguousarray(v) for key,v in state.items()})

WEIGHT="conv_transpose2d.weight"

def c(name,x,weight,init):return Case(name,[np.ascontiguousarray(x,np.float32)],init=list(init),state={WEIGHT:np.ascontiguousarray(weight,np.float32)})

def dims(case):
    x=case.inputs[0];weight=case.state[WEIGHT]
    batch,ic,h,w=x.shape;ic2,oc,k=case.init
    assert ic2==ic and weight.shape==(ic,oc,k,k)
    return x,weight,(batch,ic,oc,h,w,k),(batch,oc,h+k-1,w+k-1)

def legacy_cases(suite):
    rng=np.random.default_rng(57)
    def small(name,ds,kind="integer"):
        b,ic,oc,h,w,k=ds
        make=lambda shape:rng.integers(-8,9,shape).astype(np.float32) if kind=="integer" else rng.standard_normal(shape).astype(np.float32)
        return c(name,make((b,ic,h,w)),make((ic,oc,k,k)),[ic,oc,k])
    if suite=="v2a":return [small("asymmetric-channels-and-spatial",(2,3,5,7,9,3)),small("original-count576",(1,64,2,5,7,3)),small("single-pixel",(1,2,3,1,1,3)),small("identity-width",(1,2,3,7,9,1)),small("empty-batch",(0,2,3,5,7,3)),c("non-palindromic-filter",np.array([1,2,3,4]).reshape(1,1,2,2),np.array([1,2,3,4]).reshape(1,1,2,2),[1,1,2])]
    if suite=="v2c":return [c("negative-zero",np.full((1,1,2,2),-0.),np.ones((1,1,2,2)),[1,1,2]),c("nan-spatial-influence",np.array([np.nan,1.,2.,3.]).reshape(1,1,2,2),np.ones((1,1,2,2)),[1,1,2]),c("infinity-times-zero",np.full((1,1,2,2),np.inf),np.zeros((1,1,2,2)),[1,1,2]),c("opposite-infinite-channels",np.array([np.inf,-np.inf]).reshape(1,2,1,1),np.ones((2,1,1,1)),[2,1,1]),c("subnormal-contributions",np.array([1,2,3,4],np.uint32).view(np.float32).reshape(1,1,2,2),np.ones((1,1,2,2)),[1,1,2])]
    if suite=="stress":return legacy_cases("v2a")+legacy_cases("v2c")+[small("normal-spatial",(2,3,5,17,19,3),"normal"),small("original-axis-length",(1,1,1,1024,3,3),"normal")]
    raise KeyError(suite)

def params(ds):return [ctypes.c_uint64(v) for v in ds]


def cases(suite):
 rows=legacy_cases(suite)
 if suite=='v2c':
  init=changed(source().get_init_inputs(),dict(in_channels=1,out_channels=1,kernel_size=1))
  rows.append(make('minimum-forwarded-kernel-negative-zero',init,'negative-zero'))
 return rows

def layout(case):
 x=case.inputs[0];_,name,c=config(case.init);rank=len(c.kernel_size);tr='Transpose' in type(c).__name__
 assert x.ndim==rank+2 and x.shape[1]==c.in_channels
 pad=lambda values,fill:[fill]*(3-rank)+list(values)
 spatial=list(x.shape[2:]);op=list(c.output_padding) if tr else [0]*rank
 outs=[(i-1)*s-2*p+d*(k-1)+o+1 if tr else (i+2*p-d*(k-1)-1)//s+1 for i,k,s,p,d,o in zip(spatial,c.kernel_size,c.stride,c.padding,c.dilation,op)]
 assert all(v>0 for v in outs)
 shape=(x.shape[0],c.out_channels,*outs)
 dims=[x.shape[0],c.in_channels,c.out_channels,c.groups]+pad(spatial,1)+pad(c.kernel_size,1)+pad(c.stride,1)+pad(c.padding,0)+pad(c.dilation,1)+pad(op,0)+pad(outs,1)
 weight=np.ascontiguousarray(case.state[name+'.weight']);bias=np.ascontiguousarray(case.state[name+'.bias']) if c.bias is not None else np.empty(0,x.dtype)
 return [x,weight,bias],dims,c.bias is not None,shape
def abi(dims,bias,tf32=False):return [ctypes.c_uint64(int(d)) for d in dims]+[ctypes.c_bool(bias),ctypes.c_bool(tf32)]
def run_ref(lib,case):
 xs,ds,bias,shape=layout(case);y=np.empty(shape,xs[0].dtype);code=order_code(ORDER)
 assert lib.kbv_ref(*[ptr(x) for x in xs],ptr(y),*abi(ds,bias,case.cudnn_tf32),ptr(code))==0
 return [y]
def run_fma_ref(lib,case):
 xs,ds,bias,shape=layout(case);y=np.empty(shape,xs[0].dtype);code=order_code(ORDER)
 status=lib.kbv_fma_ref(*[ptr(x) for x in xs],ptr(y),*abi(ds,bias,case.cudnn_tf32),ptr(code))
 if status==1:return None
 assert status==0
 return [y]
def run_ftz_ref(lib,case):
 xs,ds,bias,shape=layout(case);y=np.empty(shape,xs[0].dtype);code=order_code(ORDER)
 status=lib.kbv_ftz_ref(*[ptr(x) for x in xs],ptr(y),*abi(ds,bias,case.cudnn_tf32),ptr(code))
 if status==1:return None
 assert status==0
 return [y]
def run_single_ref(lib,case):
 xs,ds,bias,shape=layout(case);y=np.empty(shape,xs[0].dtype);code=order_code(ORDER)
 status=lib.kbv_single_ref(*[ptr(x) for x in xs],ptr(y),*abi(ds,bias,case.cudnn_tf32),ptr(code))
 if status==1:return None
 assert status==0
 return [y]
def run_task_variants(lib,case):
 from dataclasses import replace
 rows=[]
 for flag in ((False,True) if case.cudnn_tf32 else (False,)):
  selected=replace(case,cudnn_tf32=flag)
  y=run_fma_ref(lib,selected)
  if y is not None:rows.append(('fma.'+('tf32-rna' if flag else 'ieee'),y))
  if case.cudnn_tf32:
   y=run_single_ref(lib,selected)
   if y is not None:rows.append(('single-product.'+('tf32-rna' if flag else 'ieee'),y))
 return rows

def post_check(lib,case,outputs):
 xs,ds,bias,shape=layout(case);y=np.ascontiguousarray(outputs[0]);code=order_code(ORDER)
 if y.shape!=shape or y.dtype!=xs[0].dtype:return False
 return lib.kbv_post_check(*[ptr(x) for x in xs],ptr(y),*abi(ds,bias,case.cudnn_tf32),ptr(code))==1
def task_post_check(lib,case,outputs):
 xs,ds,bias,shape=layout(case);y=np.ascontiguousarray(outputs[0]);code=order_code(ORDER)
 if y.shape!=shape or y.dtype!=xs[0].dtype:return False
 return lib.kbv_task_post_check(*[ptr(x) for x in xs],ptr(y),*abi(ds,bias,case.cudnn_tf32),ptr(code))==1
def run_gpu(gpu,fn,case):
 xs,ds,bias,shape=layout(case);n=math.prod(shape);ps=[]
 try:
  ps=[gpu.upload_bytes(x) if x.size else gpu.alloc(4) for x in xs];ps.append(gpu.alloc(max(1,n)*4))
  gpu.launch(fn,(max(1,(n+255)//256),1,1),(256,1,1),0,[ctypes.c_uint64(p) for p in ps]+abi(ds,bias,case.cudnn_tf32))
  return [gpu.download_array(ps[-1],shape,np.float32)]
 finally:
  for p in ps:gpu.free(p)
def run_torch_cuda(gpu,fn,args,init,module=None):
 import torch
 original,child,c=config(init);actual=dict(module.named_modules())[child];x=args[0].contiguous();rank=len(c.kernel_size);tr='Transpose' in type(c).__name__
 pad=lambda values,fill:[fill]*(3-rank)+list(values)
 spatial=list(x.shape[2:]);op=list(c.output_padding) if tr else [0]*rank
 outs=[(i-1)*s-2*p+d*(k-1)+o+1 if tr else (i+2*p-d*(k-1)-1)//s+1 for i,k,s,p,d,o in zip(spatial,c.kernel_size,c.stride,c.padding,c.dilation,op)]
 shape=(x.shape[0],c.out_channels,*outs);dims=[x.shape[0],c.in_channels,c.out_channels,c.groups]+pad(spatial,1)+pad(c.kernel_size,1)+pad(c.stride,1)+pad(c.padding,0)+pad(c.dilation,1)+pad(op,0)+pad(outs,1)
 w=actual.weight.contiguous();b=actual.bias.contiguous() if actual.bias is not None else torch.empty(1,device=x.device,dtype=x.dtype);y=torch.empty(shape,device=x.device,dtype=x.dtype);n=y.numel();torch.cuda.synchronize()
 gpu.launch(fn,(max(1,(n+255)//256),1,1),(256,1,1),0,[ctypes.c_uint64(t.data_ptr()) for t in (x,w,b,y)]+abi(dims,actual.bias is not None,bool(torch.backends.cudnn.allow_tf32)))
 return y
def output_mutants(case,outputs):
 out=generic_output_mutants(outputs);y=outputs[0]
 if y.shape[-1]>1:out.append(('wrong-spatial-index',[np.roll(y,1,axis=-1)]))
 return out


_before_denormal_cases=cases

def _denormal_path_controls():
 updates=dict(in_channels=1,out_channels=1,groups=1,bias=False,stride=1,stride_h=1,stride_w=1,padding=0,padding_h=0,padding_w=0,dilation=1,dilation_h=1,dilation_w=1,output_padding=0)
 base=changed(source().get_init_inputs(),updates,True)
 rows=[]
 values=(('subnormal-input-normal-product',np.finfo(np.float32).smallest_subnormal,2.**100),('subnormal-weight-normal-product',2.**100,np.finfo(np.float32).smallest_subnormal),('normal-operands-subnormal-product',2.**-70,2.**-70))
 for name,xvalue,wvalue in values:
  row=make(name,base);row.inputs[0].fill(xvalue)
  for key,v in row.state.items():
   v.fill(0.)
   if key.endswith('.weight'):v.reshape(v.shape[0],-1)[:,0]=wvalue
  rows.append(row)
 cancel=changed(base,dict(in_channels=2,out_channels=1,groups=1))
 bound=inspect.signature(source().Model).bind(*cancel);bound.apply_defaults()
 for name,old in list(bound.arguments.items()):
  if name.startswith('kernel_size'):bound.arguments[name]=tuple([1]*len(old)) if isinstance(old,(tuple,list)) else 1
 cancel=list(bound.arguments.values());rank=len(config(cancel)[2].kernel_size)
 row=make('normal-products-cancel-to-subnormal',cancel,spatial=[1]*rank)
 row.inputs[0].reshape(1,2,-1)[:,0,:]=np.array([0x00800000],np.uint32).view(np.float32)[0]
 row.inputs[0].reshape(1,2,-1)[:,1,:]=np.array([0x80800001],np.uint32).view(np.float32)[0]
 for key,v in row.state.items():v.fill(0. if key.endswith('.bias') else 1.)
 rows.append(row)
 exact=Case('tf32-exact-normal-products-cancel-to-subnormal',[row.inputs[0].copy()],init=list(row.init),state={k:v.copy() for k,v in row.state.items()})
 exact.inputs[0].reshape(1,2,-1)[:,1,:]=np.array([0x80802000],np.uint32).view(np.float32)[0]
 rows.append(exact)
 return rows

def cases(suite):
 rows=_before_denormal_cases(suite)
 if suite=='v2c':rows+=_denormal_path_controls()
 return rows

V2B64_FORMULA='zero-seeded-convolution'
_before_precision_cases=cases
def cases(suite):
 from dataclasses import replace
 rows=_before_precision_cases(suite)
 have={(c.name,c.cudnn_tf32) for c in rows}
 return rows+[replace(c,name=c.name+'.cudnn-tf32',cudnn_tf32=True) for c in rows if not c.cudnn_tf32 and (c.name+'.cudnn-tf32',True) not in have]


_before_single_controls=cases

def cases(suite):
 from dataclasses import replace
 rows=_before_single_controls(suite)
 if suite not in ('v2c','stress'):return rows
 template=next(c for c in _before_single_controls('v2c') if c.name=='minimum-forwarded-kernel-negative-zero' and not c.cudnn_tf32)
 have={(c.name,c.cudnn_tf32) for c in rows}
 values=np.array([0.,-0.,np.finfo(np.float32).smallest_subnormal,-np.finfo(np.float32).smallest_subnormal,1+2.**-11,-1-2.**-11,np.inf,np.nan],np.float32)
 for suffix,weight in (('categories',1.),('scaled-subnormals',2.**100),('underflow',0.5)):
  x=np.resize(values,template.inputs[0].size).reshape(template.inputs[0].shape).copy()
  state={k:v.copy() for k,v in template.state.items()}
  for key,value in state.items():value.fill(0. if key.endswith('.bias') else weight)
  for allow in (False,True):
   name='single-product-'+suffix+('.cudnn-tf32' if allow else '')
   if (name,allow) not in have:rows.append(replace(template,name=name,inputs=[x.copy()],state={k:v.copy() for k,v in state.items()},cudnn_tf32=allow))
 return rows

_before_ftz_variants=run_task_variants

def run_task_variants(lib,case):
 from dataclasses import replace
 rows=_before_ftz_variants(lib,case)
 for flag in ((False,True) if case.cudnn_tf32 else (False,)):
  outputs=run_ftz_ref(lib,replace(case,cudnn_tf32=flag))
  if outputs is not None:rows.append(('ftz-add.'+('tf32-rna' if flag else 'ieee'),outputs))
 return rows

_before_backend_states=cases

def cases(suite):
 from dataclasses import replace
 rows=_before_backend_states(suite)
 have={(c.name,c.cudnn_tf32,c.cudnn_deterministic) for c in rows}
 return rows+[replace(c,name=c.name+'.cudnn-deterministic',cudnn_deterministic=True) for c in rows if not c.cudnn_deterministic and (c.name+'.cudnn-deterministic',c.cudnn_tf32,True) not in have]
