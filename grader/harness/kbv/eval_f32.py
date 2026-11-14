"""Binary32 interpreter: exact rational basic arithmetic, one nearest-even rounding.

No host double arithmetic stands in for f32. NaN-producing arithmetic uses a
canonical encoding; G2 identifies all NaNs, while G2E selection preserves bits.
Pinned exp follows gpu_model/src/pinned.rs's expression tree, not math.exp.
This implementation is tested correspondence evidence, not a compiler proof.
"""
from dataclasses import dataclass
from fractions import Fraction


def round_even(x):
    q, r = divmod(x.numerator, x.denominator)
    twice = 2 * r
    return q + (twice > x.denominator or (twice == x.denominator and q % 2 == 1))


def pow2(k):
    return Fraction(1 << k) if k >= 0 else Fraction(1, 1 << -k)


@dataclass(frozen=True)
class F32:
    bits: int

    def __post_init__(self):
        if type(self.bits) is not int or not 0 <= self.bits < 1 << 32:
            raise ValueError("binary32 requires a u32 encoding")

    @property
    def nan(self):
        return self.bits & 0x7fffffff > 0x7f800000

    @property
    def inf(self):
        return self.bits & 0x7fffffff == 0x7f800000

    @property
    def zero(self):
        return self.bits & 0x7fffffff == 0

    @property
    def sign(self):
        return self.bits >> 31

    def rational(self):
        if self.nan or self.inf:
            raise ValueError("special value has no rational encoding")
        exponent = (self.bits >> 23) & 255
        mantissa = self.bits & 0x7fffff
        value = (mantissa if exponent == 0 else mantissa + (1 << 23)) * pow2(-149 if exponent == 0 else exponent - 150)
        return -value if self.sign else value

    @classmethod
    def rounded(cls, value, zero_sign=0):
        value = Fraction(value)
        sign = int(value < 0) if value else zero_sign
        value = abs(value)
        if not value:
            return cls(sign << 31)
        e = value.numerator.bit_length() - value.denominator.bit_length()
        if value < pow2(e):
            e -= 1
        if e < -126:
            n = round_even(value * pow2(149))
            return cls((sign << 31) | n)
        if e > 127:
            return cls((sign << 31) | 0x7f800000)
        n = round_even(value * pow2(23 - e))
        if n == 1 << 24:
            e += 1
            n >>= 1
        if e > 127:
            return cls((sign << 31) | 0x7f800000)
        return cls((sign << 31) | ((e + 127) << 23) | (n - (1 << 23)))

    @classmethod
    def literal(cls, text):
        text = text.removesuffix("f32").replace("_", "")
        return cls.rounded(Fraction(text), int(text.startswith("-")))

    def neg(self):
        return F32(self.bits ^ 0x80000000)

    def add(self, other):
        if self.nan or other.nan:
            return NAN
        if self.inf or other.inf:
            return NAN if self.inf and other.inf and self.sign != other.sign else self if self.inf else other
        return F32.rounded(self.rational() + other.rational(), self.sign & other.sign)

    def sub(self, other):
        return self.add(other.neg())

    def mul(self, other):
        sign = self.sign ^ other.sign
        if self.nan or other.nan or (self.inf and other.zero) or (other.inf and self.zero):
            return NAN
        if self.inf or other.inf:
            return F32((sign << 31) | 0x7f800000)
        return F32.rounded(self.rational() * other.rational(), sign)

    def div(self, other):
        sign = self.sign ^ other.sign
        if self.nan or other.nan or (self.zero and other.zero) or (self.inf and other.inf):
            return NAN
        if self.inf or other.zero:
            return F32((sign << 31) | 0x7f800000)
        if other.inf:
            return F32(sign << 31)
        return F32.rounded(self.rational() / other.rational(), sign)

    def lt(self, other):
        if self.nan or other.nan or (self.zero and other.zero):
            return False
        if self.inf:
            return bool(self.sign and self.bits != other.bits)
        if other.inf:
            return not bool(other.sign)
        return self.rational() < other.rational()

    def feq(self, other):
        return self.bits == other.bits or (self.nan and other.nan)


ZERO = F32(0)
NAN = F32(0x7fc00000)


def sqrt_rn(x):
    if x.nan or x.zero: return x
    if x.sign: return NAN
    if x.inf: return x
    value=x.rational();lo=0;hi=0x7f800000
    while hi-lo>1:
        mid=(lo+hi)//2
        if F32(mid).rational()**2<=value: lo=mid
        else: hi=mid
    midpoint=(F32(lo).rational()+F32(hi).rational())/2
    return F32(hi if value>midpoint**2 or value==midpoint**2 and lo%2 else lo)


def fused_multiply_add(a,b,c):
    if a.nan or b.nan or c.nan or a.inf and b.zero or b.inf and a.zero: return NAN
    sign=a.sign^b.sign
    if a.inf or b.inf:
        return NAN if c.inf and c.sign!=sign else F32((sign<<31)|0x7f800000)
    if c.inf: return c
    return F32.rounded(a.rational()*b.rational()+c.rational(),int((a.zero or b.zero) and sign and c.zero and c.sign))


def flush(x):
    return F32(x.bits & 0x80000000) if x.bits & 0x7fffffff < 0x800000 else x


def round_tf32(x):
    if x.nan or x.inf: return x
    return F32((x.bits&0x80000000)|(((x.bits&0x7fffffff)+0x1000)&~0x1fff))


def pinned_log(x):
    """The logf_pinned expression tree in gpu_model/src/pinned.rs."""
    if x.nan: return x
    if x.zero: return F32(0xff800000)
    if x.sign: return NAN
    if x.inf: return x
    k=0;ix=x.bits
    if ix<0x800000:
        k-=25;x=x.mul(F32(0x4c000000));ix=x.bits
    k+=(ix>>23)-127;ix&=0x7fffff
    i=(ix+(0x95f64<<3))&0x800000
    x=F32(ix|(i^0x3f800000));k+=i>>23
    f=x.sub(F32.literal('1'));dk=F32.rounded(k)
    hi=F32(0x3f317180);low=F32(0x3717f7d1);half=F32.literal('.5')
    if (0x7fffff&(0x8000+ix))<0xc000:
        if f.zero: return ZERO if k==0 else dk.mul(hi).add(dk.mul(low))
        r=f.mul(f).mul(half.sub(F32(0x3eaaaaab).mul(f)))
        return f.sub(r) if k==0 else dk.mul(hi).sub(r.sub(dk.mul(low)).sub(f))
    s=f.div(F32.literal('2').add(f));z=s.mul(s);w=z.mul(z)
    t1=w.mul(F32(0x3eccce13).add(w.mul(F32(0x3e789e26))))
    t2=z.mul(F32(0x3f2aaaaa).add(w.mul(F32(0x3e91e9ee))))
    r=t2.add(t1)
    if (ix-(0x6147a<<3))|((0x6b851<<3)-ix)>0:
        hfsq=half.mul(f).mul(f)
        return f.sub(hfsq.sub(s.mul(hfsq.add(r)))) if k==0 else dk.mul(hi).sub(hfsq.sub(s.mul(hfsq.add(r)).add(dk.mul(low))).sub(f))
    return f.sub(s.mul(f.sub(r))) if k==0 else dk.mul(hi).sub(s.mul(f.sub(r)).sub(dk.mul(low)).sub(f))


def pinned_exp(x):
    c = F32.literal
    if x.nan:
        return x
    if c("88.72283935546875").lt(x):
        return F32(0x7f800000)
    if x.lt(c("-103.972076416015625")):
        return ZERO
    t = x.mul(c("1.44269502162933349609375")).add(c("12582912.0"))
    kf = t.sub(c("12582912.0"))
    r = x.sub(kf.mul(c("0.693359375"))).add(kf.mul(c("2.12194440e-4")))
    z = r.mul(r)
    p = c("1.9875691500e-4")
    for coefficient in ("1.3981999507e-3", "8.3334519073e-3", "4.1665795894e-2", "1.6666665459e-1", "5.0000001201e-1"):
        p = p.mul(r).add(c(coefficient))
    y = p.mul(z).add(r).add(c("1.0"))
    k = int(kf.rational())
    k1 = abs(k) // 2 * (-1 if k < 0 else 1)
    k2 = k - k1
    return y.mul(F32((k1 + 127) << 23)).mul(F32((k2 + 127) << 23))


def reduce_order(order, values):
    """Public order tuple: Linear; Tree/TwoLevel width; Blocked/Chunked extent/inner/outer."""
    kind = order[0]
    def fold(seq):
        result = ZERO
        for value in seq:
            result = result.add(value)
        return result
    def tree(seq):
        if not seq or len(seq) & (len(seq) - 1):
            raise ValueError("tree requires a nonempty power-of-two leaf count")
        while len(seq) > 1:
            h = len(seq) // 2
            seq = [seq[i].add(seq[i + h]) for i in range(h)]
        return seq[0]
    if kind == "Linear":
        return fold(values)
    if kind in ("Tree", "TwoLevel"):
        width = order[1]
        if type(width) is not int or not 1 <= width <= 65536 or width & (width - 1):
            raise ValueError("invalid tree width")
        if kind == "Tree":
            if len(values) != width:
                raise ValueError("Tree order does not match term count")
            return ZERO.add(tree(values))
        return tree([fold(values[t::width]) for t in range(width)])
    if kind in ("Blocked", "Chunked"):
        size, inner, outer = order[1:]
        if type(size) is not int or not 1 <= size <= 65536:
            raise ValueError("invalid segmentation")
        length = size if kind == "Blocked" else (len(values) + size - 1) // size
        count = (len(values) + size - 1) // size if kind == "Blocked" else size
        partials = [reduce_order(inner, values[i * length:(i + 1) * length]) for i in range(count)]
        return reduce_order(outer, partials)
    raise ValueError("unsupported evaluation order")
