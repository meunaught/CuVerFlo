"""Bounded interpreter for a declared fragment of Verus specification expressions.

Source is parsed to data, never eval/exec/imported. Quantifiers need explicit
finite guards. Unsupported constructs, undefined accesses and resource exhaustion
are distinct outcomes; no default truth value or integer replacement for f32.
"""
from __future__ import annotations

from dataclasses import dataclass
import itertools
import re
import time

from .eval_f32 import F32, ZERO, pinned_exp, pinned_log, sqrt_rn, fused_multiply_add, flush, round_tf32, reduce_order
from . import specdiff


class Unsupported(ValueError):
    pass


class Undefined(ValueError):
    pass


class BudgetExceeded(ValueError):
    pass


def tuple_argument(value,typ):
    """JSON arrays represent tuples only where the declared parameter is a tuple."""
    if not typ.startswith('(') or not typ.endswith(')'): return value
    fields=[];start=1;depth=0
    for i,c in enumerate(typ[1:-1],1):
        if c in '(<[': depth+=1
        elif c in ')>]': depth-=1
        elif c==',' and depth==0:
            fields.append(typ[start:i].strip());start=i+1
    if typ[start:-1].strip(): fields.append(typ[start:-1].strip())
    if not isinstance(value,(tuple,list)) or len(value)!=len(fields): raise Undefined('tuple argument arity')
    return tuple(tuple_argument(v,t) for v,t in zip(value,fields))


TOKEN = re.compile(r"\s+|#\[trigger\]|==>|<==>|&&&|\|\|\||&&|\|\||==|!=|<=|>=|<<|>>|::|->|=>|"
                   r"(?:0x[0-9a-fA-F_]+|[0-9][0-9_]*(?:\.[0-9_]+)?(?:[eE][+-]?[0-9]+)?)(?:f32|u32|u64|i32|i64|int|nat)?|"
                   r"[A-Za-z_][A-Za-z_0-9]*|[(){}\[\],:;|+*/%<>=!&^.-]")
PREC = {"<==>": 1, "==>": 2, "||": 3, "&&": 4, "==": 5, "!=": 5,
        "<": 6, "<=": 6, ">": 6, ">=": 6, "|": 7, "^": 8, "&": 9,
        '<<':10,'>>':10,"+": 11, "-": 11, "*": 12, "/": 12, "%": 12}
COMPS = {"<", "<=", ">", ">="}


class Parser:
    def __init__(self, source):
        self.tokens = []
        i = 0
        while i < len(source):
            m = TOKEN.match(source, i)
            if not m:
                raise Unsupported(f"unsupported token at offset {i}")
            if not m[0].isspace() and m[0] != "#[trigger]":
                self.tokens.append(m[0])
            i = m.end()
        if len(self.tokens) > 50000:
            raise BudgetExceeded("predicate token budget")
        self.i = 0

    def peek(self):
        return self.tokens[self.i] if self.i < len(self.tokens) else ""

    def pop(self, expected=None):
        token = self.peek()
        if not token or (expected is not None and token != expected):
            raise Unsupported(f"expected {expected!r}, found {token!r}")
        self.i += 1
        return token

    def expression(self, minimum=0):
        token = self.pop()
        if token in ("&&&", "|||", "{"):
            if token == "{":
                self.i -= 1
                left = self.block()
            else:
                values = [self.expression()]
                while self.peek() == token:
                    self.pop(); values.append(self.expression())
                left = values[0]
                for value in values[1:]: left = ("binary", "&&" if token == "&&&" else "||", left, value)
        elif token in ("!", "-"):
            left = ("unary", token, self.expression(14))
        elif token == "if":
            left = self.conditional()
        elif token == "match":
            value = self.expression()
            self.pop("{")
            arms = []
            while self.peek() != "}":
                kind = self.pop()
                name = None
                if self.peek() == "(":
                    self.pop("("); name = self.pop()
                    if name == '(':
                        name=[self.pop()]
                        while self.peek()==',': self.pop(); name.append(self.pop())
                        self.pop(')')
                    self.pop(")")
                if kind not in ("None", "Some"):
                    raise Unsupported("only Option match is supported")
                self.pop("=>")
                arm = self.block() if self.peek() == "{" else self.expression()
                arms.append((kind, name, arm))
                if self.peek() == ",": self.pop()
            self.pop("}")
            left = ("match", value, arms)
        elif token in ("forall", "exists", "|"):
            quant = token != "|"
            if quant: self.pop("|")
            names = []
            while True:
                name = self.pop(); self.pop(":"); typ = self.pop()
                if typ not in ("int", "nat"):
                    raise Unsupported("bounded integer binders only")
                names.append((name, typ))
                if self.peek() != ",": break
                self.pop()
            self.pop("|")
            left = (token if quant else "lambda", names, self.expression())
        elif token == "(":
            left = self.expression()
            if self.peek() == ",":
                values = [left]
                while self.peek() == ",":
                    self.pop(); values.append(self.expression())
                left = ("tuple", values)
            self.pop(")")
        elif token in ("true", "false", "None"):
            left = ("literal", {"true": True, "false": False, "None": None}[token])
        elif token[0].isdigit():
            if len(token) > 128: raise BudgetExceeded("numeric literal budget")
            if token.endswith("f32"):
                value = F32.literal(token)
            elif not token.startswith("0x") and ("." in token or re.search(r"[eE][+-]?\d", token)):
                raise Unsupported("float literals must declare f32")
            else:
                number = re.sub(r"(?:u32|u64|i32|i64|int|nat)$", "", token).replace("_", "")
                value = int(number, 16 if number.startswith("0x") else 10)
            left = ("literal", value)
        elif re.fullmatch(r"[A-Za-z_]\w*", token):
            while self.peek() == "::":
                self.pop(); token += "::" + self.pop()
            left = ("name", token)
        else:
            raise Unsupported(f"unexpected {token!r}")
        while True:
            token = self.peek()
            if token == "(":
                self.pop(); args = []
                while self.peek() != ")":
                    args.append(self.expression())
                    if self.peek() != ",": break
                    self.pop()
                self.pop(")"); left = ("call", left, args)
            elif token == "[":
                self.pop(); index = self.expression(); self.pop("]")
                left = ("index", left, index)
            elif token == ".":
                self.pop(); left = ("method", left, self.pop())
            elif token == "->":
                self.pop(); self.pop("Some_0"); left = ("some_value", left)
            elif token == 'is':
                self.pop();tag=self.pop()
                if tag not in ('Some','None'): raise Unsupported('only Option discriminants are supported')
                left=('is_option',left,tag)
            elif token == "as":
                if minimum > 13: break
                self.pop(); typ = self.pop()
                if typ not in ("int", "nat", "u32", "u64", "i32", "i64", "f32"):
                    raise Unsupported("unsupported cast")
                left = ("cast", left, typ)
            elif token == "{" and left[0] == "name" and left[1].startswith(("Order::", "Flat::")):
                self.pop(); fields = {}
                while self.peek() != "}":
                    name = self.pop(); self.pop(":"); fields[name] = self.expression()
                    if self.peek() != ",": break
                    self.pop()
                self.pop("}"); left = ("order", left[1].split("::")[-1], fields)
            elif token in PREC and PREC[token] >= minimum:
                self.pop()
                right = self.expression(PREC[token] + (0 if token == "==>" else 1))
                if token in COMPS:
                    left = ("chain", left[1] + [(token, right)]) if left[0] == "chain" else ("chain", [(None, left), (token, right)])
                else:
                    left = ("binary", token, left, right)
            else:
                break
        return left

    def conditional(self):
        cond=self.expression();yes=self.block();self.pop('else')
        if self.peek()=='if':self.pop();no=self.conditional()
        else:no=self.block()
        return ('if',cond,yes,no)

    def block(self):
        self.pop("{")
        bindings = []
        while self.peek() == "let":
            self.pop(); name = self.pop()
            if name == "(":
                name = [self.pop()]
                while self.peek() == ",": self.pop(); name.append(self.pop())
                self.pop(")")
            if not all(re.fullmatch(r"[A-Za-z_]\w*", x) for x in (name if isinstance(name, list) else [name])):
                raise Unsupported("simple immutable let bindings only")
            if self.peek() == ":":
                self.pop(); self.pop()
            self.pop("="); value = self.expression(); self.pop(";")
            bindings.append((name, value))
        result = self.expression()
        self.pop("}")
        return ("block", bindings, result)

    def parse(self):
        result = self.block()
        if self.peek():
            raise Unsupported("trailing predicate tokens")
        return result


@dataclass
class Closure:
    names: list
    expression: tuple
    environment: dict


class Predicate:
    def __init__(self, source, max_steps=1000000, seconds=5, max_length=65536, libraries=()):
        if len(source.encode()) > 1 << 20:
            raise BudgetExceeded("specification byte budget")
        uses, block = specdiff.split_spec(source)
        self.functions = {}
        for library in libraries:
            _, lib_block = specdiff.split_spec(library)
            self.functions.update(specdiff.spec_fns(lib_block))
        self.functions.update(specdiff.spec_fns(block))
        if not {"pre", "post"} <= self.functions.keys():
            raise Unsupported("pre and post must be defined")
        self.parsed = {}
        self.max_steps, self.seconds, self.max_length = max_steps, seconds, max_length
        self.steps = self.depth = 0
        self.deadline = time.monotonic() + seconds

    def tick(self):
        self.steps += 1
        if self.steps > self.max_steps or time.monotonic() > self.deadline or self.depth > 128:
            raise BudgetExceeded("predicate execution budget")

    def call(self, name, arguments):
        self.tick()
        if name in self.functions:
            fn = self.functions[name]
            if len(arguments) != len(fn.params):
                raise Unsupported(f"arity mismatch for {name}")
            if name not in self.parsed:
                self.parsed[name] = Parser(fn.body).parse()
            self.depth += 1
            try:
                return self.evaluate(self.parsed[name], {n:tuple_argument(v,t) for (n,t),v in zip(fn.params,arguments)})
            finally:
                self.depth -= 1
        a = arguments
        if name == "Seq::new":
            length, closure = a
            if type(length) is not int or not 0 <= length <= self.max_length:
                raise BudgetExceeded("sequence length budget")
            return [self.apply(closure, [i]) for i in range(length)]
        if name == "Seq::empty" and not a: return []
        if name == "Some": return ("Some", a[0])
        if name == "bits": return a[0].bits
        if name == "is_nan": return a[0].nan
        if name == "is_zero": return a[0].zero
        if name == "sign_neg": return bool(a[0].sign)
        if name == "mag": return a[0].bits & 0x7fffffff
        if name == "feq": return a[0].feq(a[1])
        if name == "ieee_lt": return a[0].lt(a[1])
        if name == "ieee_le": return a[0].lt(a[1]) or (not a[0].nan and not a[1].nan and (a[0].bits == a[1].bits or a[0].zero and a[1].zero))
        if name in ("fadd", "fsub", "fmul", "fdiv"):
            return getattr(a[0], {"fadd": "add", "fsub": "sub", "fmul": "mul", "fdiv": "div"}[name])(a[1])
        if name == "fneg": return a[0].neg()
        if name == "fexp": return pinned_exp(a[0])
        if name == 'flog': return pinned_log(a[0])
        if name == 'fsqrt': return sqrt_rn(a[0])
        if name == 'ffma': return fused_multiply_add(*a)
        if name == 'fflush': return flush(a[0])
        if name == 'fround_tf32': return round_tf32(a[0])
        if name in ('fftz_add','fftz_mul'):
            return flush(getattr(flush(a[0]),'add' if name=='fftz_add' else 'mul')(flush(a[1])))
        if name == 'u64_to_f32':
            if type(a[0]) is not int or not 0<=a[0]<1<<64: raise Undefined('u64_to_f32 argument outside domain')
            return F32.rounded(a[0])
        if name == "idx2": return a[0] * a[1] + a[2]
        if name == "idx3": return (a[2] * a[0] + a[3]) * a[1] + a[4]
        if name == "reduce":
            self.steps += len(a[1])
            return reduce_order(a[0], a[1])
        if name == "in_order":
            self.steps += len(a[1])
            return a[0].feq(reduce_order(a[2], a[1]))
        if name == "valid":
            length = self.length(a[1])  # exhaustion must not be swallowed as an invalid order
            try: reduce_order(a[0], [ZERO] * length); return True
            except ValueError: return False
        raise Unsupported(f"unsupported specification primitive: {name}")

    def length(self, n):
        if type(n) is not int or not 0 <= n <= self.max_length:
            raise BudgetExceeded("sequence length budget")
        return n

    def apply(self, closure, args):
        if not isinstance(closure, Closure) or len(closure.names) != len(args):
            raise Unsupported("invalid closure application")
        return self.evaluate(closure.expression, closure.environment | dict(zip((n for n, _ in closure.names), args)))

    def bounds(self, names, expr, env):
        guard = expr[2] if expr[0] == "binary" and expr[1] == "==>" else None
        if guard is None:
            raise Unsupported("quantifier requires an explicit bounded implication")
        atoms = []
        def visit(node):
            if node[0] == "binary" and node[1] == "&&": visit(node[2]); visit(node[3])
            elif node[0] == "chain": atoms.append(node[1])
        visit(guard)
        binders={name for name,_ in names}
        def independent(node):
            if isinstance(node,tuple) and len(node)==2 and node[0]=='name' and node[1] in binders: return False
            return not isinstance(node,(tuple,list)) or all(independent(x) for x in node)
        ranges = []
        for name, typ in names:
            lo, hi = (0 if typ == "nat" else None), None
            for chain in atoms:
                for index in range(1, len(chain)):
                    op, rhs = chain[index]
                    lhs = chain[index - 1][1]
                    if lhs == ("name", name) and op in ("<", "<=") and independent(rhs):
                        bound = self.evaluate(rhs, env)
                        if type(bound) is not int: raise Unsupported('noninteger quantifier bound')
                        bound += (op == "<=")
                        hi = bound if hi is None else min(hi,bound)
                    if rhs == ("name", name) and op in ("<", "<=") and independent(lhs):
                        bound = self.evaluate(lhs, env)
                        if type(bound) is not int: raise Unsupported('noninteger quantifier bound')
                        bound += (op == "<")
                        lo = bound if lo is None else max(lo,bound)
            if lo is None or hi is None or type(lo) is not int or type(hi) is not int:
                raise Unsupported(f"finite bounds unavailable for {name}")
            if hi - lo > self.max_length:
                raise BudgetExceeded("quantifier extent budget")
            ranges.append(range(lo, hi))
        return ranges

    def evaluate(self, n, env):
        self.tick()
        kind = n[0]
        if kind == "literal": return n[1]
        if kind == "name":
            if n[1] in env: return env[n[1]]
            if n[1] in ("Order::Linear", "Flat::Linear"): return ("Linear",)
            return n[1]  # call target only; predicate results are checked as bool
        if kind == "block":
            local = dict(env)
            for name, expr in n[1]:
                value = self.evaluate(expr, local)
                if isinstance(name, list):
                    if not isinstance(value, tuple) or len(name) != len(value): raise Unsupported("tuple binding arity")
                    local.update(zip(name, value))
                else: local[name] = value
            return self.evaluate(n[2], local)
        if kind == "if": return self.evaluate(n[2] if self.truth(self.evaluate(n[1], env)) else n[3], env)
        if kind == "lambda": return Closure(n[1], n[2], dict(env))
        if kind in ("forall", "exists"):
            if kind == "exists":
                # Restricting an existential implication to its guard changes
                # its meaning: values outside the guard satisfy it vacuously.
                raise Unsupported("existential quantifiers are outside the supported fragment")
            ranges = self.bounds(n[1], n[2], env)
            for values in itertools.product(*ranges):
                result = self.truth(self.evaluate(n[2], env | dict(zip((x for x, _ in n[1]), values))))
                if result == (kind == "exists"): return result
            return kind == "forall"
        if kind == "call":
            target = n[1]
            args = [self.evaluate(x, env) for x in n[2]]
            if target[0] == "method":
                value = self.evaluate(target[1], env)
                method = target[2]
                if method == "len" and not args: return len(value)
                if method == "push" and len(args) == 1:
                    self.length(len(value) + 1)
                    return [*value, args[0]]
                if method == "drop_last" and not args:
                    if not value: raise Undefined("drop_last on empty sequence")
                    return value[:-1]
                if method == "last" and not args:
                    if not value: raise Undefined("last on empty sequence")
                    return value[-1]
                if method == "subrange" and len(args) == 2:
                    if not 0 <= args[0] <= args[1] <= len(value): raise Undefined("invalid subrange")
                    return value[args[0]:args[1]]
                raise Unsupported(f"unsupported sequence method: {method}")
            value = self.evaluate(target, env)
            return self.apply(value, args) if isinstance(value, Closure) else self.call(value, args)
        if kind == "index":
            value, index = self.evaluate(n[1], env), self.evaluate(n[2], env)
            if type(index) is not int or not 0 <= index < len(value): raise Undefined("sequence index outside domain")
            return value[index]
        if kind == "some_value":
            value = self.evaluate(n[1], env)
            if not isinstance(value,tuple) or len(value)!=2 or value[0]!='Some': raise Undefined("value has no Some_0")
            return value[1]
        if kind == 'is_option':
            value=self.evaluate(n[1],env)
            if value is not None and not (isinstance(value,tuple) and len(value)==2 and value[0]=='Some'): raise Unsupported('Option value required')
            return (value is None)==(n[2]=='None')
        if kind == "match":
            value = self.evaluate(n[1], env)
            for tag, name, expr in n[2]:
                if (tag == "None" and value is None) or (tag == "Some" and isinstance(value,tuple) and len(value)==2 and value[0]=='Some'):
                    local=dict(env)
                    if isinstance(name,list):
                        if not isinstance(value[1],tuple) or len(value[1])!=len(name): raise Undefined('Option tuple arity')
                        local.update(zip(name,value[1]))
                    elif name: local[name]=value[1]
                    return self.evaluate(expr, local)
            raise Unsupported("nonexhaustive Option match")
        if kind == "tuple": return tuple(self.evaluate(x, env) for x in n[1])
        if kind == "method" and n[2].isdigit():
            value=self.evaluate(n[1],env);index=int(n[2])
            if not isinstance(value,tuple): raise Unsupported('tuple field requires a tuple')
            if index>=len(value): raise Undefined('tuple field outside domain')
            return value[index]
        if kind == "cast":
            value = self.evaluate(n[1], env)
            if n[2] == "f32": return F32.rounded(value)
            if isinstance(value, F32):
                if n[2] in ('u32','u64','i32','i64'): raise Unsupported('float to machine integer cast')
                if value.nan or value.inf: raise Undefined("unsupported special float cast")
                value = int(value.rational())
            if n[2] == "nat":
                if value<0: raise Undefined('negative int-to-nat cast is unspecified')
                return value
            if n[2] in ('u32','u64','i32','i64'):
                if type(value) is not int: raise Unsupported('integer cast requires an integer')
                width=int(n[2][1:]);value %= 1 << width
                if n[2].startswith('i') and value >= 1 << (width-1): value -= 1 << width
            return value
        if kind == "order":
            fields = {k: self.evaluate(v, env) for k, v in n[2].items()}
            if n[1] in ("Tree", "TwoLevel"):
                k = fields["k"]
                if type(k) is not int or not 0 <= k <= 16: raise BudgetExceeded("order width")
                return (n[1], 1 << k)
            if n[1] in ("Blocked", "Chunked"):
                return (n[1], fields["t" if n[1] == "Blocked" else "c"], fields["inner"], fields["outer"])
            raise Unsupported("unsupported order constructor")
        if kind == "unary":
            value = self.evaluate(n[2], env)
            return not self.truth(value) if n[1] == "!" else value.neg() if isinstance(value, F32) else -value
        if kind == "chain":
            lhs = self.evaluate(n[1][0][1], env)
            for op, rhs_node in n[1][1:]:
                rhs = self.evaluate(rhs_node, env)
                if not self.compare(op, lhs, rhs): return False
                lhs = rhs
            return True
        if kind == "binary":
            op, left, right = n[1:]
            a = self.evaluate(left, env)
            if op == "&&" and not self.truth(a): return False
            if op == "||" and self.truth(a): return True
            if op == "==>" and not self.truth(a): return True
            b = self.evaluate(right, env)
            if op in ("&&", "||", "==>"): return self.truth(b)
            if op == "<==>": return self.truth(a) == self.truth(b)
            if op == "==": return a == b
            if op == "!=": return a != b
            if isinstance(a, F32) or isinstance(b, F32): raise Unsupported("use explicit f32 primitives")
            if type(a) is not int or type(b) is not int: raise Unsupported("integer arithmetic requires integers")
            if a.bit_length() + b.bit_length() > 4096: raise BudgetExceeded("integer arithmetic bit budget")
            if op == "+": return a + b
            if op == "-": return a - b
            if op == "*": return a * b
            if op in ("/", "%"):
                if b <= 0: raise Undefined("integer division requires a positive divisor")
                return a // b if op == "/" else a % b
            if op == "&": return a & b
            if op == "|": return a | b
            if op == "^": return a ^ b
            if op in ('<<','>>'):
                if b<0: raise Undefined('negative shift')
                if b>4096: raise BudgetExceeded('shift bit budget')
                return a << b if op=='<<' else a >> b
        raise Unsupported(f"unsupported expression kind: {kind}")

    @staticmethod
    def truth(value):
        if type(value) is not bool: raise Unsupported("predicate did not return bool")
        return value

    @staticmethod
    def compare(op, a, b):
        if isinstance(a, F32) or isinstance(b, F32): raise Unsupported("use ieee_lt/ieee_le for floats")
        if type(a) is not int or type(b) is not int: raise Unsupported("comparison requires integers")
        return {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b}[op]

    def check(self, name, args):
        self.steps = self.depth = 0
        self.deadline = time.monotonic() + self.seconds
        try:
            result = self.truth(self.call(name, args))
            return {"outcome": "TRUE" if result else "FALSE", "steps": self.steps}
        except Unsupported as err: return {"outcome": "UNSUPPORTED", "detail": str(err), "steps": self.steps}
        except BudgetExceeded as err: return {"outcome": "TIMEOUT", "detail": str(err), "steps": self.steps}
        except (Undefined, IndexError, ZeroDivisionError, KeyError, TypeError, RecursionError, ValueError) as err:
            return {"outcome": "UNDEFINED", "detail": str(err), "steps": self.steps}
