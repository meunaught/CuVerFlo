"""Interpreter regressions found by replaying the accepted answer keys."""
from kbv.eval_predicate import Predicate
from kbv.eval_f32 import F32


def check(expr, arguments='', values=()):
    source='use vstd::prelude::*; verus! { pub open spec fn pre() -> bool { true } pub open spec fn post('+arguments+') -> bool { '+expr+' } }'
    return Predicate(source).check('post', list(values))['outcome']


def test_tuple_field_access_preserves_false_and_invalid_index():
    assert check('g.0 == 7 && g.1 == 9', 'g: (int, int)', [(7,9)])=='TRUE'
    assert check('g.0 == 9', 'g: (int, int)', [(7,9)])=='FALSE'
    assert check('g.2 == 0', 'g: (int, int)', [(7,9)])=='UNDEFINED'
    assert check('g.0 == 7 && g.1 == 9', 'g: (int, int)', [[7,9]])=='TRUE'
    assert check('g.0 == 7', 'g: Seq<int>', [[7,9]])=='UNSUPPORTED'


def test_triangular_guard_enumerates_rectangle_and_keeps_full_guard():
    assert check('forall|i: int, j: int| 0 <= i < 3 && 0 <= j < 3 && i < j ==> i + 1 <= j')=='TRUE'
    assert check('forall|i: int, j: int| 0 <= i < 3 && 0 <= j < 3 && i < j ==> i + 2 <= j')=='FALSE'


def test_integer_casts_use_twos_complement():
    assert check('(-1int as u64) == 18446744073709551615int')=='TRUE'
    assert check('(4294967295int as i32) == -1int')=='TRUE'
    assert check('(18446744073709551615int as i64) == -1int')=='TRUE'
    assert check('(4294967296int as u32) == 0int')=='TRUE'
    assert check('(18446744073709551615u64 >> 32) == 4294967295u64')=='TRUE'
    assert check('(1int << 2 + 1) == 8int')=='TRUE'
    assert check('(1int << -1int) == 0int')=='UNDEFINED'


def test_negative_nat_cast_is_undefined_instead_of_clamped_to_zero():
    assert check('(-1int as nat) == 0nat')=='UNDEFINED'
    assert check('(7int as nat) == 7nat')=='TRUE'


def test_option_tuple_pattern_and_discriminant():
    expr='if x is Some { match x { Some((i,j)) => i < j, None => false } } else { true }'
    assert check(expr,'x: Option<(int,int)>',[('Some',(1,2))])=='TRUE'
    assert check(expr,'x: Option<(int,int)>',[('Some',(2,1))])=='FALSE'
    assert check(expr,'x: Option<(int,int)>',[None])=='TRUE'


def test_trailing_operations_apply_to_the_whole_conditional():
    # Pinned Verus proves the first expression; the old parser returned FALSE.
    for a,b,n in [(True,True,1),(True,False,1),(False,True,2),(False,False,3)]:
        arguments='a: bool,b: bool,n: int'
        values=[a,b,n]
        assert check('(if a {1int} else if b {2int} else {3int} * 4int) == n*4',arguments,values)=='TRUE'
        assert check('((if a {-1int} else if b {-2int} else {-3int} as u32) as int) == 4294967296int-n',arguments,values)=='TRUE'
        assert check('(if a {(1int,4int)} else if b {(2int,5int)} else {(3int,6int)}.0) == n',arguments,values)=='TRUE'


def test_additional_numeric_primitives_known_vectors():
    for expr in ('bits(flog(a)) == 0x3f317218u32', 'bits(fsqrt(a)) == 0x3fb504f3u32'):
        assert check(expr,'a: f32',[F32(0x40000000)])=='TRUE'
    assert check('bits(u64_to_f32(16777217u64)) == 0x4b800000u32')=='TRUE'
    assert check('bits(fround_tf32(a)) == 0x3f802000u32','a: f32',[F32(0x3f801000)])=='TRUE'
    assert check('bits(fflush(a)) == 0x80000000u32','a: f32',[F32(0x80000001)])=='TRUE'
    assert check('bits(ffma(a,b,c)) == 0xa8800000u32','a: f32,b: f32,c: f32',
                 [F32(0x3f800001),F32(0x3f7ffffe),F32(0xbf800000)])=='TRUE'
