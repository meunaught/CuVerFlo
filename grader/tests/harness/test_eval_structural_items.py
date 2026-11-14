"""Fixed structural types are permitted without contributing reference answer bodies."""
from pathlib import Path
import pytest
from kbv import config,entrybuild,eval_source as E
from kbv.config import ConfigError

ROOT=Path(__file__).resolve().parents[2]
CFG=config.Config(ROOT)

def entry(tid):
    return next(e for e in entrybuild.entries(CFG) if e.id==tid)

def test_inequality_is_not_a_macro():
    e=entry(19);source=e.spec.root.read_text(encoding='utf-8')
    candidate=source.replace('verus! {','verus! {\npub open spec fn unequal(x:int)->bool {x!=0}')
    result=E.assemble_spec(CFG,source,candidate)
    assert 'x!=0' in result

def test_alias_is_fixed_to_the_supplied_structure():
    e=entry(54);source=e.spec.root.read_text(encoding='utf-8')
    assert 'type Geo' in source
    assert E.assemble_spec(CFG,source,source)
    candidate=source.replace('type Geo = (u64','type Geo = (u32',1)
    if candidate==source:candidate=source.replace('type Geo=(u64','type Geo=(u32',1)
    assert candidate!=source
    with pytest.raises(ConfigError,match='structural declarations differ'):
        E.assemble_spec(CFG,source,candidate)

def test_impl_computation_is_candidate_owned_and_never_replaced_by_gold():
    e=entry(99);source=e.kernel.root.read_text(encoding='utf-8')
    candidate=source.replace('let v1=x - y;','let v1=x + y;',1)
    assert candidate!=source
    result=E.assemble_kernel(CFG,e,candidate)
    assert 'let v1=x + y;' in result
    scaffold=E.kernel_scaffold(CFG,e)
    assert 'impl<' in scaffold
    assert 'let v1=x - y;' not in scaffold
    assert 'out.write(' not in scaffold

def test_fixed_material_rejects_unparsed_executable_code():
    with pytest.raises(ConfigError,match='unparsed'):
        E.fixed_material('let stolen_answer = f_add(x,y);',[])
    with pytest.raises(ConfigError,match='unparsed implementation'):
        E.fixed_material('impl T for X { let stolen_answer = f_add(x,y); }',[])

@pytest.mark.parametrize('tid',[e.id for e in entrybuild.entries(CFG) if e.kernel.root.is_file()])
def test_constructed_kernel_fragment(tid):
    e=entry(tid);source=e.kernel.root.read_text(encoding='utf-8')
    E.functions(CFG,source,True,reference=source)
