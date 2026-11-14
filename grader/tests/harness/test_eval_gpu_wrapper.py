import pytest
from kbv.config import ConfigError
from kbv.eval_gpu_worker import integer, validate


def abi():
    return {"entrypoint": "relu_kernel", "scalars": ["n"], "arguments": ["x", "y", "n"],
            "inputs": [{"name": "x", "elements": "n"}], "outputs": [{"name": "y", "elements": "n"}],
            "block": [256, 1, 1], "grid": ["max(1,(n+255)//256)", 1, 1], "shared_bytes": 0}


def test_bounded_dimension_language_and_empty_launch():
    assert integer("max(1,(n+255)//256)", {"n": 0}) == 1
    sizes, grid, block, shared = validate(abi(), {"scalars": {"n": 0}, "inputs": {"x": []}})
    assert sizes == {"x": 0, "y": 0} and grid == (1, 1, 1)


@pytest.mark.parametrize("expr", ["__import__('os').system('bad')", "x[0]", "2**100", "sum([1,2])", "n/2", "n//0", "True", "unknown"])
def test_no_python_or_unbounded_arithmetic(expr):
    with pytest.raises((ConfigError, SyntaxError)): integer(expr, {"n": 3})


def test_wrong_abi_or_resource_requests_rejected():
    for change in ({"block": [1025, 1, 1]}, {"grid": [0, 1, 1]}, {"arguments": ["x", "y", "y", "n"]}, {"shared_bytes": 999999}):
        a = abi() | change
        with pytest.raises(ConfigError): validate(a, {"scalars": {"n": 1}, "inputs": {"x": [0]}})
    with pytest.raises(ConfigError): validate(abi(), {"scalars": {"n": 2}, "inputs": {"x": [0]}})


def test_pooling_output_and_launch_dimensions_fit_bounded_language():
    # Real two-axis pooling metadata: no additional operators or allocation budget.
    dimensions = "np*max(0,(h+2*p-d*(k-1)-1)//s+1)*max(0,(w+2*p-d*(k-1)-1)//s+1)"
    scalars = {"np": 2, "h": 5, "w": 7, "p": 1, "d": 1, "k": 3, "s": 2}
    assert integer(dimensions, scalars) == 24
    assert integer("max(1,(" + dimensions + "+255)//256)", scalars) == 1
    assert integer(dimensions, scalars | {"np": 0}) == 0


def test_dimension_ast_budget_remains_bounded():
    with pytest.raises(ConfigError, match="ABI expression budget"):
        integer("+".join(["n"] * 44), {"n": 1})
