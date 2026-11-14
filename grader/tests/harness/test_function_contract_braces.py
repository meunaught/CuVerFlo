"""Braced Verus contract expressions must never be mistaken for executable bodies."""
from pathlib import Path
import pytest
from kbv import config
from kbv.commands import load_lint

ROOT=Path(__file__).resolve().parents[2]

@pytest.mark.parametrize('predicate',[
    'r == if flag { 1 } else { 2 },',
    'r == match flag { true => 1, false => 2 },',
    'r == { let a=1; a },',
    '(r == if flag { 1 } else { 2 }),',
])
def test_executable_body_follows_complete_contract(predicate):
    lint=load_lint(config.Config(ROOT))
    text='pub fn helper(flag:bool)->(r:u64) ensures '+predicate+'\n{ 17 }'
    (f,)=lint.functions(text)
    assert f.body=='{ 17 }'
    assert predicate in f.sig

def test_trait_declaration_with_braced_contract_has_no_body():
    lint=load_lint(config.Config(ROOT))
    text='trait T { fn value(&self)->(r:u64) ensures r == if flag {1} else {2}; }'
    assert lint.functions(text)==[]
