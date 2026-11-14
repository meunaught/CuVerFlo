"""Task ABI and independent suites; all framework comparisons run through kbv on CUDA."""
import ctypes,importlib.util,inspect,pathlib,math
import numpy as np
from kbv.adapters import Case,ptr,order_code,generic_output_mutants
TASK=82
WEIGHT="conv2d.weight"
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
def cases(suite):
 original=source().get_init_inputs();_,_,orig=config(original)
 basic=changed(original,dict(in_channels=2,out_channels=4,groups=1,stride=1,stride_h=1,stride_w=1,padding=0,padding_h=0,padding_w=0,dilation=1,dilation_h=1,dilation_w=1,output_padding=0),True)
 special=changed(basic,{'bias':True})
 per_group=orig.in_channels//orig.groups
 full_terms=changed(original,dict(in_channels=per_group,out_channels=1,groups=1))
 _,_,full=config(full_terms)
 assert full.in_channels//full.groups*math.prod(full.kernel_size)==per_group*math.prod(orig.kernel_size),'original contraction length changed'
 if suite=='v2a':return [make('unequal-axis-integers',basic,batch=2),make('nonzero-bias-when-forwarded',special),make('original-contraction-length-dyadic',full_terms,'dyadic'),make('original-constructor-small-spatial',original),make('empty-batch',basic,batch=0)]
 if suite=='v2c':
  one=changed(basic,dict(in_channels=1,out_channels=1,groups=1));sig=inspect.signature(source().Model)
  single=changed(one,{},True)
  b=sig.bind(*single);b.apply_defaults()
  for name,old in list(b.arguments.items()):
   if name.startswith('kernel_size'):b.arguments[name]=tuple([1]*len(old)) if isinstance(old,(tuple,list)) else 1
  single=list(b.arguments.values())
  rows=[make('all-negative-zero-products',basic,'negative-zero'),make('minimum-forwarded-kernel-negative-zero',single,'negative-zero'),make('inf-read-with-zero-weight',basic,'inf-input-times-zero'),make('nan-read-with-zero-weight',basic,'nan-input-times-zero'),make('nan-input-propagation',basic,'nan-input'),make('subnormal-read-products',one,'subnormal'),make('zero-times-infinite-weights',basic,'zero-times-inf')]
  pads=changed(one,dict(stride=3,stride_h=3,stride_w=3,padding=2,padding_h=2,padding_w=2,dilation=2,dilation_h=2,dilation_w=2,output_padding=0))
  _,_,pc=config(pads)
  spatial=[]
  for k,s,p,d in zip(pc.kernel_size,pc.stride,pc.padding,pc.dilation):spatial.append(max(1,d*(k-1)+1,2*p+1))
  rows.append(make('padding-and-stride-holes-zero-times-inf',pads,'zero-times-inf',spatial=spatial))
  directed=make('padded-infinite-first-tap',pads,spatial=spatial)
  directed.inputs[0].fill(1.)
  for key,value in directed.state.items():
   value.fill(0.)
   if key.endswith('.weight'):value[(slice(None),slice(None))+(0,)*(value.ndim-2)]=np.inf
  rows.append(directed)
  original_pads=changed(original,dict(stride=3,stride_h=3,stride_w=3,padding=2,padding_h=2,padding_w=2,dilation=2,dilation_h=2,dilation_w=2,output_padding=0),True)
  original_pc=config(original_pads)[2]
  original_spatial=[max(1,d*(k-1)+1,2*p+1) for k,d,p in zip(original_pc.kernel_size,original_pc.dilation,original_pc.padding)]
  original_directed=make('original-channels-padded-infinite-first-tap',original_pads,spatial=original_spatial)
  original_directed.inputs[0].fill(1.)
  for key,value in original_directed.state.items():
   value.fill(0.)
   if key.endswith('.weight'):value[(slice(None),slice(None))+(0,)*(value.ndim-2)]=np.inf
  rows.append(original_directed)
  zero_bias=make('negative-zero-bias-zero-convolution',special)
  zero_bias.inputs[0].fill(1.)
  for key,value in zero_bias.state.items():value.fill(-0. if key.endswith('.bias') else 0.)
  rows.append(zero_bias)
  for channels in (1,2):
   init=changed(special,dict(in_channels=channels,out_channels=channels,groups=channels,padding=0,padding_h=0,padding_w=0),True)
   for kind in ('fused-cancellation','bias-first-cancellation'):
    witness=make(str(channels)+'-channel-'+kind,init)
    witness.inputs[0].fill(1.)
    for key,value in witness.state.items():
     value.fill(-1. if kind=='fused-cancellation' and key.endswith('.bias') else 1e10 if key.endswith('.bias') else 0.)
     if key.endswith('.weight'):
      flat=value.reshape(value.shape[0],-1)
      flat[:,0]=1.-2.**-23 if kind=='fused-cancellation' else -1e10
      if kind=='bias-first-cancellation':flat[:,1]=3.
    if kind=='fused-cancellation':
     witness.inputs[0].fill(0.);witness.inputs[0][(slice(None),slice(None))+(0,)*(witness.inputs[0].ndim-2)]=1.+2.**-23
    rows.append(witness)
  return rows
 if suite=='v2b':return [make('original-contraction-dyadic',full_terms,'dyadic')]
 if suite=='stress':return cases('v2a')+cases('v2c')+[make('group-isolation',changed(basic,dict(in_channels=4,out_channels=4,groups=2))),make('tile-tail-spatial',basic,spatial=[17+2*j for j in range(len(config(basic)[2].kernel_size))])]
 raise KeyError(suite)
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
def abi(dims,bias):return [ctypes.c_uint64(int(d)) for d in dims]+[ctypes.c_bool(bias)]
def run_ref(lib,case):
 xs,ds,bias,shape=layout(case);y=np.empty(shape,xs[0].dtype);code=order_code(ORDER)
 assert lib.kbv_ref(*[ptr(x) for x in xs],ptr(y),*abi(ds,bias),ptr(code))==0
 return [y]
def post_check(lib,case,outputs):
 xs,ds,bias,shape=layout(case);y=np.ascontiguousarray(outputs[0]);code=order_code(ORDER)
 if y.shape!=shape or y.dtype!=xs[0].dtype:return False
 return lib.kbv_post_check(*[ptr(x) for x in xs],ptr(y),*abi(ds,bias),ptr(code))==1
def run_gpu(gpu,fn,case):
 xs,ds,bias,shape=layout(case);n=math.prod(shape);ps=[]
 try:
  ps=[gpu.upload_bytes(x) if x.size else gpu.alloc(4) for x in xs];ps.append(gpu.alloc(max(1,n)*4))
  gpu.launch(fn,(max(1,(n+255)//256),1,1),(256,1,1),0,[ctypes.c_uint64(p) for p in ps]+abi(ds,bias))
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
 gpu.launch(fn,(max(1,(n+255)//256),1,1),(256,1,1),0,[ctypes.c_uint64(t.data_ptr()) for t in (x,w,b,y)]+abi(dims,actual.bias is not None))
 return y
def output_mutants(case,outputs):
 out=generic_output_mutants(outputs);y=outputs[0]
 if y.shape[-1]>1:out.append(('wrong-spatial-index',[np.roll(y,1,axis=-1)]))
 return out


def legacy_c(name,x,weight,init):return Case(name,[np.ascontiguousarray(x,np.float32)],init=list(init),state={WEIGHT:np.ascontiguousarray(weight,np.float32)})

def legacy_cases(suite):
    rng=np.random.default_rng(TASK)
    def small(name,ds,kind="integer"):
        if TASK==67:
            b,ic,oc,l,k=ds;xs=(b,ic,l);ws=(oc,ic,k);init=[ic,oc,k]
        else:
            b,ch,h,w,k=ds;xs=(b,ch,h,w);ws=(ch,1,k,k);init=[ch,k,1,0]
        make=lambda shape:rng.integers(-8,9,shape).astype(np.float32) if kind=="integer" else rng.standard_normal(shape).astype(np.float32)
        return legacy_c(name,make(xs),make(ws),init)
    if suite=="v2a":
        if TASK==67:return [small("asymmetric-channels",(2,3,5,17,3)),small("original-count192",(1,64,2,17,3)),small("singleton-output",(1,2,3,3,3)),small("empty-batch",(0,2,3,7,3)),legacy_c("non-reversed-filter",np.array([[[1,2,3]]]),np.array([[[4,5]]]),[1,1,2])]
        return [small("rectangular-spatial",(2,3,7,9,3)),small("original-count9",(1,2,5,5,3)),small("singleton-output",(1,2,3,3,3)),small("empty-batch",(0,2,7,9,3)),legacy_c("distinct-channel-filters",np.arange(1,9).reshape(1,2,2,2),np.array([1,0,0,0,0,0,0,2]).reshape(2,1,2,2),[2,2,1,0])]
    if suite=="v2c":
        if TASK==67:
            return [legacy_c("negative-zero",np.full((1,1,3),-0.),np.ones((1,1,2)),[1,1,2]),legacy_c("nan-spatial-influence",np.array([[[np.nan,1.,2.]]]),np.ones((1,1,2)),[1,1,2]),legacy_c("infinity-times-zero",np.array([[[np.inf,1.,2.]]]),np.zeros((1,1,2)),[1,1,2]),legacy_c("opposite-infinite-channels",np.array([[[np.inf],[-np.inf]]]),np.ones((1,2,1)),[2,1,1]),legacy_c("subnormal-contributions",np.array([1,2,3],np.uint32).view(np.float32).reshape(1,1,3),np.ones((1,1,2)),[1,1,2])]
        return [legacy_c("negative-zero",np.full((1,1,3,3),-0.),np.ones((1,1,2,2)),[1,2,1,0]),legacy_c("nan-channel-isolation",np.array([np.nan,1.,2.,3.,4.,5.,6.,7.]).reshape(1,2,2,2),np.ones((2,1,2,2)),[2,2,1,0]),legacy_c("infinity-times-zero",np.full((1,1,2,2),np.inf),np.zeros((1,1,2,2)),[1,2,1,0]),legacy_c("opposite-infinite-taps",np.array([np.inf,-np.inf,1.,1.]).reshape(1,1,2,2),np.ones((1,1,2,2)),[1,2,1,0]),legacy_c("subnormal-contributions",np.array([1,2,3,4],np.uint32).view(np.float32).reshape(1,1,2,2),np.ones((1,1,2,2)),[1,2,1,0])]
    if suite=="stress":return legacy_cases("v2a")+legacy_cases("v2c")+[small("normal-tail257",(2,3,5,257,3) if TASK==67 else (2,3,17,19,3),"normal"),small("original-spatial",(1,1,1,131072,3) if TASK==67 else (1,1,512,512,3),"normal")]
    raise KeyError(suite)

_geometry_cases=cases
def cases(suite):
 rows=_geometry_cases(suite)
 for case in (legacy_cases(suite) if suite in ("v2a","v2c","stress") else []):
  case.name='retained-82-'+case.name
  if case.name not in {row.name for row in rows}:rows.append(case)
 return rows
