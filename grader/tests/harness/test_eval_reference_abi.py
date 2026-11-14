"""The evaluation caller preserves the construction reference's native ABI."""
import ctypes
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kbv import adapters as A, entrybuild as EB, eval_order, evaluate, eval_native, device
from kbv.config import Config, ConfigError
from kbv.eval_f32 import F32

ROOT = Path(__file__).resolve().parents[2]


def test_int64_carriers_and_two_orders_reach_the_reference():
    seen = {}
    prototype = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p)
    @prototype
    def reference(x, t, y, rows, d, inner, outer):
        seen.update(labels=list((ctypes.c_int64 * rows).from_address(t)), rows=rows, d=d,
                    inner=list((ctypes.c_uint64 * 6).from_address(inner)),
                    outer=list((ctypes.c_uint64 * 6).from_address(outer)))
        ctypes.c_float.from_address(y).value = 3.5
        return 0
    source = 'pub unsafe extern "C" fn kbv_ref(x:*const f32,t:*const i64,y:*mut f32,rows:u64,d:u64,ic:*const u64,oc:*const u64)->i32 {0}'
    arrays = {'x': np.zeros(4, np.float32), 't': np.array([-100, 1], np.int64).view(np.float32),
              'y': np.empty(1, np.float32)}
    codes = [A.order_code('Linear'), A.order_code('TwoLevel(256)')]
    assert A.call_reference(SimpleNamespace(kbv_ref=reference), source, ['x','t','y','rows','d'],
                            arrays, {'rows':2,'d':2}, codes) == 0
    assert seen == {'labels':[-100,1], 'rows':2, 'd':2, 'inner':codes[0].tolist(), 'outer':codes[1].tolist()}
    assert arrays['y'].tolist() == [3.5]


@pytest.mark.parametrize('bits', [0x3f000000, 0x80000000])
def test_float_scalar_uses_its_native_calling_convention(bits):
    prototype = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p)
    @prototype
    def reference(y, margin, inner, outer):
        ctypes.c_float.from_address(y).value = margin
        return 0
    source = 'pub unsafe extern "C" fn kbv_ref(y:*mut f32,margin:f32,ic:*const u64,oc:*const u64)->i32 {0}'
    y = np.empty(1, np.float32)
    assert A.call_reference(SimpleNamespace(kbv_ref=reference), source, ['y','margin_bits'], {'y':y},
                            {'margin_bits':bits}, [A.order_code('Linear'),A.order_code('TwoLevel(256)')]) == 0
    assert y.view(np.uint32).tolist() == [bits]


def test_missing_order_is_rejected_before_entering_native_code():
    def forbidden(*args): raise AssertionError('native call must not happen')
    source = 'pub unsafe extern "C" fn kbv_ref(ic:*const u64,oc:*const u64)->i32 {0}'
    with pytest.raises(ConfigError, match='argument/order count'):
        A.call_reference(SimpleNamespace(kbv_ref=forbidden), source, [], {}, {}, [A.order_code('Linear')])


def test_boolean_scalar_preserves_both_values_and_rejects_non_boolean_words():
    seen = []
    prototype = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_bool)
    @prototype
    def reference(flag): seen.append(flag); return 0
    source = 'pub unsafe extern "C" fn kbv_ref(flag:bool)->i32 {0}'
    lib = SimpleNamespace(kbv_ref=reference)
    for value in (0,1): assert A.call_reference(lib,source,['flag'],{}, {'flag':value},[]) == 0
    assert seen == [False,True]
    with pytest.raises(ConfigError, match='outside its ABI type'):
        A.call_reference(lib,source,['flag'],{}, {'flag':2},[])


def test_unsupported_scalar_is_rejected_before_entering_native_code():
    def forbidden(*args): raise AssertionError('native call must not happen')
    source = 'pub unsafe extern "C" fn kbv_ref(x:f64)->i32 {0}'
    with pytest.raises(ConfigError, match='unsupported reference scalar'):
        A.call_reference(SimpleNamespace(kbv_ref=forbidden), source, ['x_bits'], {}, {'x_bits':0}, [])


def test_shape_dependent_inner_orders_preserve_the_selected_outer_order():
    from kbv import specdiff
    cfg = Config(ROOT)
    for tid in (95,99):
        e = next(e for e in EB.entries(cfg) if e.id == tid)
        source = e.kernel.root.read_text(); selected = eval_order.declared(cfg,e,source)
        for d, inner in ((256,('Linear',)), (257,selected)):
            assert eval_order.reference_orders(cfg,e,source,{'rows':2,'d':d},selected) == [inner,selected]
        _, block = specdiff.split_spec(source)
        declaration = specdiff.spec_fns(block)['stream_order'].text
        changed = source.replace(declaration, declaration[:declaration.index('{')] + '{ Order::Linear }')
        alternate = eval_order.declared(cfg,e,changed)
        assert alternate == ('Linear',)
        assert eval_order.reference_orders(cfg,e,changed,{'rows':2,'d':257},alternate) == [selected,alternate]


def test_every_accepted_reference_matches_its_reviewed_argument_types():
    import tomllib
    from kbv.eval_gpu_worker import validate
    class Reference:
        calls = 0
        def __call__(self, *params):
            assert len(params) == len(self.argtypes)
            self.calls += 1
            return 0
    cfg = Config(ROOT)
    for e in EB.entries(cfg):
        if tomllib.loads((e.dir/'manifest.toml').read_text())['status']['value'] != 'ACCEPTED': continue
        metadata = evaluate.task(e); abi = metadata['abi']
        case = json.loads((e.dir/metadata['audit']['hidden']).read_text())['gpu_cases'][0]
        sizes, *_ = validate(abi,case)
        arrays = {n:np.array(v or [0],np.uint32).view(np.float32) for n,v in case['inputs'].items()}
        for output in abi['outputs']: arrays[output['name']] = np.empty(max(1,sizes[output['name']]),np.float32)
        source = e.kernel.root.read_text(); selected = eval_order.declared(cfg,e,source)
        codes = [A.order_code(eval_order.text(o)) for o in eval_order.reference_orders(cfg,e,source,case['scalars'],selected)]
        reference = Reference()
        assert A.call_reference(SimpleNamespace(kbv_ref=reference), e.ref.root.read_text(), abi['arguments'],
                                arrays,case['scalars'],codes) == 0
        assert reference.calls == 1


@pytest.mark.parametrize('tid', [95,99])
def test_known_good_reference_abi_in_native_worker(tid):
    import shutil, uuid
    cfg = Config(ROOT)
    ok, why = device.available(cfg)
    if not ok: pytest.skip(why)
    e = next(e for e in EB.entries(cfg) if e.id == tid)
    pack = evaluate.pack(cfg,e,'E1-E',development=True)
    root = cfg.build/'eval/native-reference-regression'/uuid.uuid4().hex
    candidate = root/'candidate'; candidate.mkdir(parents=True)
    for name, source in (('spec.rs',e.spec.root),('kernel.rs',e.kernel.root)):
        shutil.copyfile(source,candidate/name)
    result = eval_native.run(cfg,pack,candidate,root/'execution')
    assert result['outcome'] == 'PASS', result
    record = result['record']
    assert 'axes' in record, record
    for name in ('kernel_reference','kernel_submitted_spec','public_domain'):
        assert record['axes'][name]['outcome'] == 'PROVED'
    for name in ('build','ptx'): assert record['axes'][name]['outcome'] == 'PASS'
    corpus = json.loads((e.dir/evaluate.task(e)['audit']['hidden']).read_text())
    expected = {c['id']:c['expected'] for c in corpus['gpu_cases']}
    assert len(record['gpu_expectations']) == len(expected)
    for case in record['gpu_expectations']:
        for name, bits in case['expected'].items():
            gold = expected[case['id']][name]
            assert len(bits) == len(gold)
            assert all(F32(a).feq(F32(b)) for a,b in zip(bits,gold))
