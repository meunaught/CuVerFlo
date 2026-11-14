"""An independent boundary oracle for the fixed format, including double rounding traps."""
import ctypes,hashlib,math,subprocess
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from kbv import adapters as A,entrybuild as EB,v2b64 as V64
from kbv.config import Config
from kbv.framework_memory import case_math_settings

ROOT=Path(__file__).resolve().parents[2]

def test_promotion_preserves_backend_state_and_discrete_inputs():
 c=A.Case('state',[np.array([1.],np.float32),np.array([2],np.int64)],cudnn_tf32=True)
 promoted=A.to_dtype(c,np.float64)
 assert promoted.cudnn_tf32 is True
 assert promoted.inputs[0].dtype==np.float64 and promoted.inputs[1].dtype==np.int64

@pytest.mark.parametrize('allow',[False,True])
def test_case_state_is_explicit_and_restored(allow):
 mm=SimpleNamespace(allow_tf32=True);conv=SimpleNamespace(allow_tf32=False)
 torch=SimpleNamespace(backends=SimpleNamespace(cuda=SimpleNamespace(matmul=mm),cudnn=conv))
 with pytest.raises(RuntimeError):
  with case_math_settings(torch,allow):
   assert mm.allow_tf32 is False and conv.allow_tf32 is allow
   raise RuntimeError('diagnostic failed')
 assert mm.allow_tf32 is True and conv.allow_tf32 is False

def test_float64_fixed_format_rounds_exact_midpoints_and_neighbors():
 cfg=Config(ROOT);base,ht=EB._host_rustc(cfg)
 source=V64.SHIM+'''
#[no_mangle]
pub unsafe extern "C" fn convert(x:*const f64,y:*mut f64,n:usize) {
 for i in 0..n {unsafe{*y.add(i)=f_round_tf32(*x.add(i));}}
}
'''
 directory=cfg.build/'tf32-shim-test'/hashlib.sha256(source.encode()).hexdigest()[:16]
 directory.mkdir(parents=True,exist_ok=True);src=directory/'test.rs';src.write_text(source,encoding='utf-8')
 output=directory/('test'+ht.dylib)
 EB._run([*base,*ht.link_args,'--crate-type','cdylib','-o',str(output),str(src)],ht.env,'TF32 format regression')
 lib=ctypes.CDLL(str(output));lib.convert.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t]
 points=[];expected=[]
 def add_triplet(mid,low,high):
  for value,want in ((math.nextafter(mid,-math.inf),low),(mid,high),(math.nextafter(mid,math.inf),high)):
   points.extend((value,-value));expected.extend((want,-want))
 rng=np.random.default_rng(8027)
 for _ in range(2500):
  exponent=int(rng.integers(-126,128));mantissa=int(rng.integers(0,1024))
  low=math.ldexp(1+mantissa/1024,exponent)
  high=math.ldexp(1+(mantissa+1)/1024,exponent)
  mid=(low+high)/2
  add_triplet(mid,low,math.inf if high>=2.**128 else high)
 for mantissa in range(1024):
  low=math.ldexp(mantissa,-136);high=math.ldexp(mantissa+1,-136)
  add_triplet((low+high)/2,low,high)
 add_triplet(2.**128-2.**116,2.**128-2.**117,math.inf)
 points.extend((0.,-0.,math.inf,-math.inf));expected.extend((0.,-0.,math.inf,-math.inf))
 x=np.array(points,np.float64);want=np.array(expected,np.float64);got=np.empty_like(x)
 lib.convert(x.ctypes.data,got.ctypes.data,x.size)
 bad=np.flatnonzero(got.view(np.uint64)!=want.view(np.uint64))
 assert not len(bad),[(float(x[i]),float(got[i]),float(want[i])) for i in bad[:5]]
