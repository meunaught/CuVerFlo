
import ctypes
import numpy as np
from kbv.adapters import Case, ptr, order_code, generic_output_mutants
TASK=49
CLAIM='G2E'
KERNEL='candidate_kernel'
ORDER='Linear'
BLOCK=256
V2B64_NA="Bit-defined selection has no arithmetic float64 twin."


def case(name,x,init=None,state=None,other=None,note=''):
    arrays=[x] if other is None else [x]+list(other)
    return Case(name,[np.ascontiguousarray(v,dtype=np.float32) for v in arrays],
                list(init or []),note,dict(state or {}))

def layout(c):
    x=c.inputs[0]
    if TASK in (48,49,51,52,53):
        d0,d1,d2=x.shape
        return c.inputs,(d0,d1,d2),(d0,d2)
    if TASK==44:
        b,ch,length=x.shape; k,stride,pad=c.init
        assert ch>0 and length>0 and k>0 and stride>0 and 0<=pad<=k//2
        ow=(length+2*pad-k)//stride+1; assert ow>0
        return c.inputs,(b*ch,length,k,stride,pad,ow),(b,ch,ow)
    if TASK==89:
        return c.inputs,x.shape,x.shape
    if TASK==34:
        b,ch,h,w=x.shape; assert c.init==[ch] and h*w>1
        return c.inputs,(b*ch,h*w),x.shape
    if TASK==35:
        b,ch,h,w=x.shape; channels,groups=c.init; assert channels==ch and ch%groups==0
        gamma=c.state.get('gn.weight',np.ones(ch,x.dtype)); beta=c.state.get('gn.bias',np.zeros(ch,x.dtype))
        assert gamma.shape==beta.shape==(ch,) and gamma.dtype==beta.dtype==x.dtype
        return [x,gamma,beta],(b,ch,h*w,groups),x.shape
    if TASK==94:
        assert x.ndim==2 and x.shape==c.inputs[1].shape
        return c.inputs,(x.size,),()
    a,b,v=c.inputs; batch,heads,l,e=a.shape; bb,hh,s,ee=b.shape; bbb,hhh,ss,ev=v.shape
    assert batch==bb==bbb and heads==hh==hhh and e==ee and s==ss and e>0 and ev>0
    return c.inputs,(batch,heads,l,s,e,ev),(batch,heads,l,ev)

def output_dtype(c):
    return np.dtype(np.int64) if TASK in (51,52) else c.inputs[0].dtype

def run_ref(lib,c,order=ORDER):
    xs,ds,shape=layout(c); y=np.empty(shape,output_dtype(c)); code=order_code(order)
    rc=lib.kbv_ref(*[ptr(x) for x in xs],ptr(y),*[ctypes.c_uint64(int(d)) for d in ds],ptr(code))
    assert rc==0,rc
    return [y]

def post_check(lib,c,outputs,order=ORDER):
    xs,ds,shape=layout(c); y=np.ascontiguousarray(outputs[0]); code=order_code(order)
    if outputs[0].shape!=shape or outputs[0].dtype!=output_dtype(c):return False
    return lib.kbv_post_check(*[ptr(x) for x in xs],ptr(y),*[ctypes.c_uint64(int(d)) for d in ds],ptr(code))==1

def run_gpu(gpu,fn,c):
    xs,ds,shape=layout(c); dtype=output_dtype(c); n=int(np.prod(shape))
    allocations=[]
    try:
        for x in xs:allocations.append(gpu.upload_bytes(x) if x.size else gpu.alloc(x.dtype.itemsize))
        y=gpu.alloc(max(1,n)*dtype.itemsize); allocations.append(y)
        gpu.launch(fn,(max(1,(n+255)//256),1,1),(256,1,1),0,
                   [ctypes.c_uint64(p) for p in allocations]+[ctypes.c_uint64(int(d)) for d in ds])
        return [gpu.download_array(y,shape,dtype)]
    finally:
        for p in allocations:gpu.free(p)

def cases(suite):
    rng=np.random.default_rng(TASK)
    if TASK in (48,49,51,52,53):
        def c(name,x):return case(name,x,[1])
        if suite=='v2a':
            out=[c('axis-sentinels',np.array([[[2,6],[4,4],[6,2]]],np.float32)),
                 c('singleton',np.array([[[3,-2,7]]],np.float32)),
                 c('original-reduction-length',np.zeros((1,4096,3),np.float32)),
                 c('empty-outer',np.zeros((0,3,5),np.float32))]
            if TASK in (49,51,52,53):out.append(c('first-tie-index',np.array([[[3,4],[3,2],[1,4]]],np.float32)))
            return out
        if suite=='v2c':
            out=[c('negative-zero',np.full((1,2,2),-0.,np.float32)),
                 c('nan-priority',np.array([[[1,np.nan],[np.nan,2],[np.nan,3]]],np.float32)),
                 c('opposite-infinities',np.array([[[np.inf,-np.inf],[-np.inf,np.inf]]],np.float32)),
                 c('zero-tie-signs',np.array([[[0.,-0.],[-0.,0.]]],np.float32)),c('nan-payload-ties',np.array([[[0x7fc00001,0xffc12345],[0x7fc12345,0x7fc00001]]],np.uint32).view(np.float32)),c('subnormals',np.full((1,1,1),np.finfo(np.float32).smallest_subnormal,np.float32))]
            if TASK==48:out.append(c('empty-axis',np.zeros((2,0,3),np.float32)))
            return out
        if suite=='stress':return cases('v2a')+cases('v2c')+[c('boundary-'+str(n),rng.integers(-8,9,(2,n,3))) for n in (1,3,255,256,257,4097)]
    if TASK==44:
        def c(name,x,k=8,stride=1,pad=4):return case(name,x,[k,stride,pad])
        if suite=='v2a':return [c('padded-divisor',np.ones((1,1,8))),c('unequal-channel-impulses',np.arange(24).reshape(2,3,4),4,1,2),c('original-output-length',np.ones((1,1,65536))),c('empty-batch',np.zeros((0,2,8)))]
        if suite=='v2c':return [c('negative-zero',np.full((1,1,8),-0.)),c('underflow-negative-zero',np.full((1,1,8),-np.finfo(np.float32).smallest_subnormal)),c('nan',np.array([[[1,np.nan,2,3,4,5,6,7]]])),c('opposite-infinities',np.array([[[np.inf,-np.inf,0,0,0,0,0,0]]]))]
        if suite=='stress':return cases('v2a')+cases('v2c')+[c('odd-divisor',rng.integers(-6,7,(2,3,17))*3,3,2,1),c('normal',rng.standard_normal((2,3,257)))]
    if TASK==89:
        def c(name,x):return case(name,x,[1])
        if suite=='v2a':return [c('inclusive-row-sentinels',[[1,0,0,3],[0,2,-1,0]]),c('original-length',rng.integers(-8,9,(1,32768))/256),c('empty-rows',np.zeros((2,0))),c('empty-batch',np.zeros((0,3)))]
        if suite=='v2c':return [c('zero-sign',[[-0.,-0.,0.]]),c('nan-transition',[[1,2,np.nan,4]]),c('opposite-infinities',[[1,np.inf,-np.inf,3]]),c('catastrophic-cancellation',[[2**24,1,-2**24]]),c('overflow-recovery',[[3e38,3e38,-3e38]])]
        if suite=='stress':return cases('v2a')+cases('v2c')+[c('tile-carry-'+str(n),rng.integers(-8,9,(2,n))) for n in (1,255,256,257)]+[c('original-normal',rng.random((1,32768),dtype=np.float32))]
    if TASK in (34,35):
        def c(name,x,groups=1,affine=False):
            x=np.asarray(x,np.float32); ch=x.shape[1]
            state={'gn.weight':np.linspace(-1,2,ch,dtype=np.float32),'gn.bias':np.linspace(0,1,ch,dtype=np.float32)} if affine and TASK==35 else {}
            return case(name,x,[ch,groups] if TASK==35 else [ch],state)
        if suite=='v2a':return [c('constant-zero',np.zeros((2,4,1,4)),2),c('plane-sentinels',np.broadcast_to(np.arange(4)[None,:,None,None],(2,4,1,4)),4),c('affine-state',np.zeros((2,4,1,4)),2,True),c('empty-batch',np.zeros((0,4,1,4)),2)]
        if suite=='v2c':return [c('moderate-constant',np.full((1,2,1,4),123.456),2),c('extreme-constant',np.full((1,2,1,4),3e38),2),c('nan-plane',np.array([[[[1,np.nan,2,3]],[[0,0,0,0]]]]),2),c('opposite-large-values',np.array([[[[3e38,-3e38,3e38,-3e38]],[[0,0,0,0]]]]),2),c('signed-zero',np.full((1,2,1,4),-0.),2)]
        if suite=='v2b':
            n=262144 if TASK==34 else 2097152
            # One isolated plane/group retains the task's original reduction count.
            return [c('original-statistic-length',rng.random((1,1,1,n),dtype=np.float32)),c('original-constant',np.full((1,1,1,n),123.456)),c('near-constant-offset',np.float32(1e5)+rng.integers(-2,3,(1,2,1,257)).astype(np.float32)/128,2,True),c('normal-affine',rng.standard_normal((2,4,1,257)),2,True)]
        if suite=='stress':return cases('v2a')+cases('v2c')+[c('boundary-'+str(n),rng.standard_normal((1,4,1,n)),2,True) for n in (2,3,255,256,257)]
    if TASK==94:
        def c(name,x,y):return case(name,x,other=[y])
        if suite=='v2a':return [c('exact-square',[[1,2],[3,4]],np.zeros((2,2))),c('zero-loss',np.ones((1,3)),np.ones((1,3))),c('scalar-shape',[[2]],[[1]])]
        if suite=='v2c':return [c('empty-mean',np.zeros((0,3)),np.zeros((0,3))),c('inf-minus-inf',[[np.inf]],[[np.inf]]),c('nan',[[np.nan]],[[0]]),c('overflow-square',[[3e38]],[[0]]),c('signed-zero',[[-0.]],[[0.]])]
        if suite=='stress':return cases('v2a')+cases('v2c')+[c('chunk-boundary-'+str(n),rng.integers(-2,3,(1,n)),rng.integers(-2,3,(1,n))) for n in (255,256,257,65535,65536,65537)]
    if TASK==97:
        def c(name,q,k,v):return case(name,q,other=[k,v])
        if suite=='v2a':return [c('equal-scores-uniform',np.zeros((1,1,2,4)),np.zeros((1,1,2,4)),np.array([[[[2,4,6],[4,6,8]]]])),c('head-sentinels',np.zeros((1,2,1,4)),np.zeros((1,2,2,4)),np.array([[[[1],[3]],[[6],[8]]]])),c('empty-query',np.zeros((1,1,0,4)),np.zeros((1,1,2,4)),np.ones((1,1,2,3)))]
        if suite=='v2c':return [c('nan-query',np.full((1,1,1,4),np.nan),np.ones((1,1,2,4)),np.ones((1,1,2,4))),c('all-minus-inf-scores',np.full((1,1,1,4),-np.inf),np.ones((1,1,2,4)),np.ones((1,1,2,4))),c('empty-key',np.ones((1,1,2,4)),np.zeros((1,1,0,4)),np.zeros((1,1,0,3))),c('nonfinite-values',np.zeros((1,1,1,4)),np.zeros((1,1,2,4)),np.full((1,1,2,3),np.inf))]
        if suite=='v2b':return [c('original-widths',rng.random((1,1,512,1024),dtype=np.float32),rng.random((1,1,512,1024),dtype=np.float32),rng.standard_normal((1,1,512,1024))),c('no-max-shift-overflow',np.full((1,1,1,4),10.),np.full((1,1,2,4),5.),np.array([[[[1,2],[3,4]]]])),c('generic-scale',rng.standard_normal((1,1,2,3)),rng.standard_normal((1,1,3,3)),rng.standard_normal((1,1,3,2)))]
        if suite=='stress':return cases('v2a')+cases('v2c')+[c('large-score-control',np.full((1,1,1,4),10.),np.full((1,1,2,4),5.),np.array([[[[1,2],[3,4]]]]))]
    raise KeyError(suite)

def output_mutants(c,outputs):
    y=outputs[0]; out=generic_output_mutants(outputs)
    if TASK in (51,52):
        out += [('wrong-dtype',[y.astype(np.float32)]),('maximum-not-index',[np.max(c.inputs[0],axis=1)])]
        if y.size:out.append(('last-index-on-tie',[np.full(y.shape,c.inputs[0].shape[1]-1,np.int64)]))
    elif TASK==89 and y.shape[1]>0:out += [('exclusive-scan',[np.concatenate([np.zeros_like(y[:,:1]),y[:,:-1]],axis=1)]),('reverse-scan',[y[:,::-1].copy()])]
    elif TASK==94:out += [('unscaled-sum',[np.asarray(y*c.inputs[0].size,dtype=y.dtype)]),('rank-one-result',[y.reshape(1)])]
    elif TASK==44:out += [('lost-padded-tail',[y[...,:-1]]),('wrong-divisor',[y*np.float32(2)])]
    elif TASK in (34,35):out += [('missing-normalization',[c.inputs[0].copy()])]
    elif TASK==97:out += [('zero-output',[np.zeros_like(y)]),('wrong-value-axis',[np.flip(y,axis=-1).copy()])]
    return [(name,mut) for name,mut in out if
        mut[0].dtype!=y.dtype or mut[0].shape!=y.shape or
        not np.array_equal(np.ascontiguousarray(mut[0]).reshape(-1).view(np.uint8),
                           np.ascontiguousarray(y).reshape(-1).view(np.uint8))]

def init_module(module,init):
    if TASK==35:
        import torch
        module.gn=torch.nn.GroupNorm(num_groups=init[1],num_channels=init[0])

def run_torch_cuda(gpu,fn,args,init,module=None):
    import torch
    xs=[x.contiguous() for x in args]; x=xs[0]
    if TASK in (48,49,51,52,53):ds=tuple(x.shape); shape=(ds[0],ds[2])
    elif TASK==44:
        b,ch,length=x.shape;k,stride,pad=init;ow=(length+2*pad-k)//stride+1;ds=(b*ch,length,k,stride,pad,ow);shape=(b,ch,ow)
    elif TASK==89:ds=tuple(x.shape);shape=tuple(x.shape)
    elif TASK==34:b,ch,h,w=x.shape;ds=(b*ch,h*w);shape=tuple(x.shape)
    elif TASK==35:
        b,ch,h,w=x.shape;ds=(b,ch,h*w,init[1]);shape=tuple(x.shape);xs += [module.gn.weight.contiguous(),module.gn.bias.contiguous()]
    elif TASK==94:ds=(x.numel(),);shape=()
    else:
        batch,heads,l,e=x.shape;s=xs[1].shape[2];ev=xs[2].shape[3];ds=(batch,heads,l,s,e,ev);shape=(batch,heads,l,ev)
    y=torch.empty(shape,dtype=torch.int64 if TASK in (51,52) else x.dtype,device=x.device);n=y.numel();torch.cuda.synchronize()
    gpu.launch(fn,(max(1,(n+255)//256),1,1),(256,1,1),0,[ctypes.c_uint64(t.data_ptr()) for t in xs+[y]]+[ctypes.c_uint64(int(d)) for d in ds])
    return y
