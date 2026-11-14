"""Restricted order declarations bound to the final target, never inferred from code."""
import json
import re
import tomllib

from .config import ConfigError
from . import contracts, eval_prepare, specdiff
from .eval_predicate import Predicate, Parser


def policy(e):
    p = e.dir / "task.toml"
    return tomllib.loads(p.read_text()).get("orders", {}) if p.is_file() else {}


def signature_options(e, name, signature):
    p = policy(e)
    target, declaration = p.get("target"), p.get("declaration")
    if name != "launch_meets_spec" or not target or not declaration or target == declaration + "()": return [signature]
    if not re.fullmatch(r"[A-Za-z_]\w*", declaration): raise ConfigError("invalid public order declaration name")
    return [signature, signature.replace(target, declaration + "()")]


def declared(cfg, e, source):
    p = policy(e)
    if p.get("reference") == "not applicable": return None
    expression = final_arguments(cfg, source)[-1]
    # Only the literal fixed target or the designated no-argument declaration
    # can select the order. Values supplied to the host oracle come from this
    # exact final-theorem argument, rather than an unrelated declaration.
    allowed_expressions = {p.get("target"), p.get("declaration", "") + "()"}
    if expression.strip() not in allowed_expressions: raise ConfigError("order is outside the public final-obligation interface")
    _, block = specdiff.split_spec(source)
    synthetic = "use vstd::prelude::*; verus! { pub open spec fn pre() -> bool {true} pub open spec fn post() -> bool {true} "
    synthetic += "\n".join(f.text for f in specdiff.spec_fns(block).values()) + "}"
    predicate = Predicate(synthetic)
    try: result = predicate.evaluate(Parser("{" + expression + "}").parse(), {})
    except (ValueError, KeyError, TypeError) as err: raise ConfigError("unsupported order declaration: " + str(err)) from err
    allowed = [eval_prepare.order_tuple(s) for s in p.get("allowed", [])]
    if result not in allowed: raise ConfigError("declared order is not in the reviewed allowlist")
    return result


def final_arguments(cfg, source):
    _, _, _, functions = contracts.items(cfg, source)
    theorem = next(f for f in functions if f.name == "launch_meets_spec")
    m = re.search(r"\bpost\s*\(", theorem.sig.split("ensures", 1)[-1])
    if not m: raise ConfigError("final obligation lacks the reference target")
    head = theorem.sig.split("ensures", 1)[-1]
    end = specdiff._match(head, m.end() - 1, "(", ")")
    from .adapters import _split_args
    return _split_args(head[m.end():end])


def reference_orders(cfg, e, source, scalars, selected):
    """Preserve every Order argument in the independent target postcondition."""
    if selected is None: return []
    gold = e.spec.root.read_text()
    _, block = specdiff.split_spec(gold)
    params = specdiff.spec_fns(block)['post'].params
    expressions = final_arguments(cfg, source)
    if len(params) != len(expressions): raise ConfigError('reference postcondition argument count mismatch')
    predicate = Predicate(gold)
    orders = []
    for i, ((_, typ), expression) in enumerate(zip(params, expressions)):
        if typ != 'Order': continue
        try:
            value = selected if i == len(params) - 1 else predicate.evaluate(Parser('{' + expression + '}').parse(), scalars)
            text(value)
        except (ValueError, KeyError, TypeError, IndexError) as err:
            raise ConfigError('unsupported reference order argument: ' + str(err)) from err
        orders.append(value)
    return orders


def text(order):
    if order[0] == "Linear": return "Linear"
    if order[0] in ("Tree", "TwoLevel"): return f"{order[0]}({order[1]})"
    return f"{order[0]}({order[1]}, {text(order[2])}, {text(order[3])})"
