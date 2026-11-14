"""Regression for the five accepted entries whose release mutation sets were empty."""
from pathlib import Path
import pytest
from kbv import stages as S

ROOT=Path(__file__).resolve().parents[2]

@pytest.mark.parametrize('task',[50,75,83,85,99])
def test_real_helper_kernels_generate_arithmetic_and_memory_mutants(task):
    entry=next((ROOT/'entries').glob(f'L1-{task:03d}-*'))
    src=(entry/'kernel/kernel.rs').read_text(encoding='utf-8')
    mutants=S.generate_mutants(src)
    names={name.split('#')[0] for name,_,_ in mutants}
    assert 'index-plus-one' in names
    assert names.intersection({'add-to-sub','mul-to-add','loop-skip-last'})

def test_generic_helper_impl_method_and_ghost_exclusion():
    src='''verus! {
pub open spec fn formula(x:f32)->f32 { f_add(x,x) }
pub proof fn lemma(x:f32) { let y=f_add(x,x); }
pub trait T { fn read(&self,i:u64)->f32; }
pub fn helper<S:T>(s:&S, n:u64)->(r:f32)
  requires n < 10,
  ensures true,
{
    let mut acc=0.0f32;
    let mut i=0;
    while i < n
        invariant i<=n, f_add(acc,acc)==acc,
        decreases n-i,
    {
        proof { let z=f_add(acc,acc); }
        acc=f_add(acc,s.read(i)); // f_add(acc,acc)
        i=i+1;
    }
    acc
}
impl T for X {
    open spec fn values(&self)->f32 { f_add(0.0f32,0.0f32) }
    fn read(&self,i:u64)->f32 {
        f_add(self.x,self.x)
    }
}
pub fn candidate_body(x:f32)->f32 { helper(x) }
}
fn host_glue(x:f32)->f32 { f_add(x,x) }
'''
    muts=S.generate_mutants(src)
    for _,line,text in muts:
        old=src.splitlines()[line-1]
        assert not any(word in old for word in ('spec fn','proof fn','proof {','invariant','host_glue'))
        assert '// f_add(acc,acc)' in text
    assert any('f_sub(acc,s.read(i))' in text for _,_,text in muts)
    assert any('f_sub(self.x,self.x)' in text for _,_,text in muts)
    assert any('while i + 1 < n' in text for _,_,text in muts)

@pytest.mark.parametrize('invalid_count',[0,1])
def test_no_rejected_mutants_is_not_a_pass(tmp_path,monkeypatch,invalid_count):
    from kbv import commands,config,entrybuild
    d=tmp_path/'L1-999-example'
    (d/'kernel').mkdir(parents=True)
    (d/'kernel/kernel.rs').write_text('verus! { pub fn candidate_body() {} }')
    monkeypatch.setattr(commands,'load_lint',lambda cfg: object())
    monkeypatch.setattr(S.V,'build_base',lambda *a,**k: [])
    monkeypatch.setattr(S.V,'run',lambda *a,**k: None)
    monkeypatch.setattr(S,'generate_mutants',lambda src: [('bad',1,src)]*invalid_count)
    monkeypatch.setattr(S,'judge_mutant',lambda *a:'invalid (does not compile)')
    records=[]
    monkeypatch.setattr(S,'write_evidence',lambda cfg,e,stage,result,details: records.append((result,details)))
    assert S.mutate(config.Config(tmp_path),entrybuild.Entry(d),log=lambda *_:None)==S.FAIL
    assert len(records[0][1]['mutants'])==invalid_count
