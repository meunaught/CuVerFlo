"""Exact graph alternatives do not permit mixtures, wrong types or fake witnesses."""
from types import SimpleNamespace
import numpy as np
import pytest
from kbv import adapters as A,stages as S


@pytest.mark.parametrize('name,permission,single,witness,expected',[
 ('ieee',False,True,True,S.PASS),('fma-ieee',False,True,True,S.PASS),
 ('tf32',False,True,True,S.FAIL),('single-ieee',False,True,True,S.FAIL),
 ('ieee',True,True,True,S.PASS),('tf32',True,True,True,S.PASS),
 ('fma-ieee',True,True,True,S.PASS),('fma-tf32',True,True,True,S.PASS),
 ('single-ieee',True,True,True,S.PASS),('single-tf32',True,True,True,S.PASS),
 ('single-tf32',True,False,True,S.FAIL),
 ('mixed-precision',True,True,True,S.FAIL),('mixed-fusion',True,True,True,S.FAIL),
 ('mixed-seed',True,True,True,S.FAIL),('dtype',True,True,True,S.FAIL),
 ('shape',True,True,True,S.FAIL),('wrong',True,True,True,S.FAIL),
 ('fma-ieee',False,True,False,S.FAIL),
 ('ftz-ieee',False,True,True,S.PASS),('ftz-tf32',False,True,True,S.FAIL),
 ('ftz-ieee',True,True,True,S.PASS),('ftz-tf32',True,True,True,S.PASS),
 ('mixed-ftz',True,True,True,S.FAIL),('mixed-ftz',False,True,True,S.FAIL),
])
def test_one_complete_graph_is_required(monkeypatch,name,permission,single,witness,expected):
 lo=1+2**-11;hi=1+2**-10
 values={
  'ieee':np.array([lo,lo,0.,0.,0.,0.],np.float32),
  'tf32':np.array([hi,hi,0.,0.,0.,0.],np.float32),
  'fma-ieee':np.array([lo,lo,-0.,-0.,0.,0.],np.float32),
  'fma-tf32':np.array([hi,hi,-0.,-0.,0.,0.],np.float32),
  'single-ieee':np.array([lo,lo,-0.,-0.,-0.,-0.],np.float32),
  'single-tf32':np.array([hi,hi,-0.,-0.,-0.,-0.],np.float32),
  'mixed-precision':np.array([lo,hi,-0.,-0.,0.,0.],np.float32),
  'mixed-fusion':np.array([lo,lo,-0.,0.,0.,0.],np.float32),
  'mixed-seed':np.array([hi,hi,-0.,-0.,-0.,0.],np.float32),
  'wrong':np.full(6,321,np.float32),
 }
 tiny=np.finfo(np.float32).smallest_subnormal
 values={k:np.concatenate((v,np.array([tiny,tiny],np.float32))) for k,v in values.items()}
 values['ftz-ieee']=values['ieee'].copy();values['ftz-ieee'][-2:]=0.
 values['ftz-tf32']=values['tf32'].copy();values['ftz-tf32'][-2:]=0.
 values['mixed-ftz']=values['ieee'].copy();values['mixed-ftz'][-1]=0.
 values['dtype']=values['fma-tf32'].astype(np.float64)
 values['shape']=values['fma-tf32'].reshape(2,4)
 case=A.Case('graph-control',[np.ones(8,np.float32)],cudnn_tf32=permission)
 def alternatives(lib,c):
  names=['fma-ieee','ftz-ieee']
  if c.cudnn_tf32:
   names+=['fma-tf32','ftz-tf32']
   if single:names+=['single-ieee','single-tf32']
  return [(n,[values[n]]) for n in names]
 ad=SimpleNamespace(CLAIM='G2',ORDER='Linear',cases=lambda suite:[case] if suite=='v2a' else [],
  run_ref=lambda lib,c:[values['tf32' if c.cudnn_tf32 else 'ieee']],run_task_variants=alternatives,
  post_check=lambda *a:True,task_post_check=lambda *a:witness,output_mutants=lambda *a:[])
 monkeypatch.setattr(S,'host_available',lambda cfg:(True,'available'))
 monkeypatch.setattr(S.V,'build_base',lambda *a,**k:[])
 monkeypatch.setattr(S.EB,'verify',lambda *a:[('spec',SimpleNamespace(ok=True)),('ref',SimpleNamespace(ok=True))])
 monkeypatch.setattr(S.EB,'build_host_ref',lambda *a:'unused')
 monkeypatch.setattr(S.ctypes,'CDLL',lambda *a:object())
 monkeypatch.setattr(A,'load_adapter',lambda *a:ad)
 monkeypatch.setattr(A,'run_torch',lambda *a:[values[name]])
 monkeypatch.setattr(S,'v2b64_check',lambda *a:{'result':S.PASS,'cases':[],'reason':'separate test'})
 monkeypatch.setattr(S,'specdiff_report',lambda *a:{'self_check':{'verdict':'EQUIVALENT'}})
 torch=SimpleNamespace(__version__='test',cuda=SimpleNamespace(get_device_name=lambda _: 'test'),
  backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False)),
   cudnn=SimpleNamespace(allow_tf32=False,deterministic=True,benchmark=False)))
 records=[]
 assert S._spec_check_ieee(None,SimpleNamespace(dir=None),torch,lambda *a:None,lambda *a:records.append(a))==expected
 assert records[-1][3]==expected
 if not witness:
  assert records[-1][4]['v2'][0]['result']==S.PASS
  assert records[-1][4]['v3'][0]['framework_witness_satisfies_post'] is False


@pytest.mark.parametrize('deterministic',[False,True])
@pytest.mark.parametrize('benchmark',[False,True])
def test_reproducible_math_scope_restores_all_settings(deterministic,benchmark):
 from kbv.framework_memory import full_precision_semantics
 mm=SimpleNamespace(allow_tf32=True)
 conv=SimpleNamespace(allow_tf32=True,deterministic=deterministic,benchmark=benchmark)
 torch=SimpleNamespace(backends=SimpleNamespace(cuda=SimpleNamespace(matmul=mm),cudnn=conv))
 with pytest.raises(RuntimeError):
  with full_precision_semantics(torch):
   assert mm.allow_tf32 is False and conv.allow_tf32 is False
   assert conv.deterministic is False and conv.benchmark is False
   raise RuntimeError('body failed')
 assert mm.allow_tf32 is True and conv.allow_tf32 is True
 assert conv.deterministic is deterministic and conv.benchmark is benchmark


@pytest.mark.parametrize('allow_tf32',[False,True])
@pytest.mark.parametrize('deterministic',[False,True])
def test_each_backend_state_is_explicit_and_restored(allow_tf32,deterministic):
 from kbv.framework_memory import case_math_settings
 mm=SimpleNamespace(allow_tf32=True)
 conv=SimpleNamespace(allow_tf32=False,deterministic=not deterministic,benchmark=True)
 torch=SimpleNamespace(backends=SimpleNamespace(cuda=SimpleNamespace(matmul=mm),cudnn=conv))
 with pytest.raises(RuntimeError):
  with case_math_settings(torch,allow_tf32,deterministic):
   assert mm.allow_tf32 is False and conv.allow_tf32 is allow_tf32
   assert conv.deterministic is deterministic and conv.benchmark is False
   raise RuntimeError('probe failed')
 assert mm.allow_tf32 is True and conv.allow_tf32 is False
 assert conv.deterministic is (not deterministic) and conv.benchmark is True


def test_dtype_promotion_preserves_backend_state():
 from kbv import adapters as A
 for det in (False,True):
  for tf in (False,True):
   case=A.Case('backend-state',[np.ones(2,np.float32)],cudnn_tf32=tf,cudnn_deterministic=det)
   promoted=A.to_dtype(case,np.float64)
   assert promoted.inputs[0].dtype==np.float64
   assert promoted.cudnn_tf32 is tf and promoted.cudnn_deterministic is det
