"""equivalence_check: one model source, two interpretations (numeric conformance + bounded Z3 equivalence).

The agent writes ONE Python source that defines two functions over the same small op vocabulary:

    def kernel_model(x, ops):      # the kernel's backward as read from the source (branches, masks, scaling order)
        ...
        return {"grad_p": ...}
    def reference_model(x, ops):   # the derivative of the reference's math (autograd conventions at kinks)
        ...
        return {"grad_p": ...}
    def assumptions(x, ops):       # optional: extra domain constraints (list of boolean expressions)
        return []

x maps every tensor argument to its values, every kwarg to its value, and "upstream" to the upstream gradient (a
0-d value for a reduced loss, a tensor of the output's shape otherwise). The functions may use + - * / ** (integer
powers), comparisons, & | ~, indexing, the tensor methods listed in OPS_DOC, and the ops.* functions. They must not
call torch directly and must not branch in Python on floating values (use ops.where).

The same source is evaluated twice:
  1. numerically (ops = TorchOps, float64 tensors): kernel_model against the real kernel (oracle.conformance, random
     in-domain inputs with injected ties/zeros) and reference_model against the float64 autograd of the reference;
  2. symbolically (ops = Z3Ops): on small "cases" (concrete shapes, integer tensors and kwargs), every floating
     argument and the upstream gradient become Z3 reals, and Z3 is asked whether any returned entry of the two
     models can differ. exp/log are uninterpreted (exp > 0); softmax/log_softmax/logsumexp are built from an
     uninterpreted per-row log-sum-exp, so both models must use the same abstraction for UNSAT.

Verdicts:
  * SAT  -> the witness is turned into an input spec (oracle.inputs format) and replayed on the real kernel.
  * UNSAT on every case, both conformance checks pass, and the compared keys cover every differentiable argument
    -> "proof": a bounded proof of equivalence relative to the two conformance-checked models (real arithmetic, the
    cases' shapes and integer values, transcendental functions abstracted). It says nothing about floating-point
    rounding, larger shapes, or behaviour the models do not capture (e.g. memory layout).
"""

from __future__ import annotations

import ast
import copy
import math
import operator
import random
import time
import traceback
from fractions import Fraction

import numpy as np
import torch
import z3

from .compare import _as_tuple, _ref_copy
from .conformance import _inject, _small, conformance_check
from .inputs import build_inputs, make_upstream
from .spaces import ARGS, diff_args, sample

OPS_DOC = """ops (identical names in both interpretations):
  ops.where(cond, a, b)  ops.abs  ops.sign  ops.exp  ops.log  ops.maximum(a, b)  ops.minimum(a, b)  ops.clamp(x, lo, hi)
  ops.sum(x, dim=None, keepdim=False)  ops.mean(...)  ops.max(x, dim=None, keepdim=False) (values)  ops.min(...)
  ops.softmax(x, dim=-1)  ops.log_softmax(x, dim=-1)  ops.logsumexp(x, dim=-1, keepdim=False)  ops.matmul(a, b)
  ops.onehot(int_tensor, V) (rows of 0/1; any value outside [0, V) gives a zero row)  ops.arange(n)
  ops.zeros_like(x)  ops.ones_like(x)  ops.full_like(x, v)  ops.tofloat(bool_tensor)
tensor methods: .sum/.mean/.max/.min(dim, keepdim)  .unsqueeze(d)  .t() .T  .transpose(0, 1)  .reshape(...)
  .expand(...)  .gather(dim, idx)  .shape  .size(d)  .dim()  .numel()  .clone()  .detach()  indexing x[i], x[:, j], x[mask]
operators: + - * / ** (integer powers)  @  comparisons (> >= < <= == !=, elementwise)  & | ~ on boolean tensors"""

MAX_CASES = 8
MAX_SYMBOLS = 96


# ---------------------------------------------------------------------------------------------------------------------
# Numeric interpretation
# ---------------------------------------------------------------------------------------------------------------------
def _tt(v, like=None):
    if isinstance(v, torch.Tensor):
        return v
    dev = like.device if isinstance(like, torch.Tensor) else "cpu"
    return torch.tensor(v, dtype=torch.float64, device=dev)


class TorchOps:
    backend = "torch"

    @staticmethod
    def where(c, a, b):
        ref = a if isinstance(a, torch.Tensor) else (b if isinstance(b, torch.Tensor) else c)
        return torch.where(_tt(c, ref) if not isinstance(c, torch.Tensor) else c, _tt(a, ref), _tt(b, ref))

    abs = staticmethod(lambda x: torch.abs(_tt(x)))
    sign = staticmethod(lambda x: torch.sign(_tt(x)))
    exp = staticmethod(lambda x: torch.exp(_tt(x)))
    log = staticmethod(lambda x: torch.log(_tt(x)))
    maximum = staticmethod(lambda a, b: torch.maximum(_tt(a, b), _tt(b, a)))
    minimum = staticmethod(lambda a, b: torch.minimum(_tt(a, b), _tt(b, a)))

    @staticmethod
    def clamp(x, lo=None, hi=None):
        return torch.clamp(_tt(x), min=lo, max=hi)

    @staticmethod
    def sum(x, dim=None, keepdim=False):
        x = _tt(x)
        return x.sum() if dim is None else x.sum(dim=dim, keepdim=keepdim)

    @staticmethod
    def mean(x, dim=None, keepdim=False):
        x = _tt(x).to(torch.float64) if not _tt(x).dtype.is_floating_point else _tt(x)
        return x.mean() if dim is None else x.mean(dim=dim, keepdim=keepdim)

    @staticmethod
    def max(x, dim=None, keepdim=False):
        x = _tt(x)
        return x.max() if dim is None else x.max(dim=dim, keepdim=keepdim).values

    @staticmethod
    def min(x, dim=None, keepdim=False):
        x = _tt(x)
        return x.min() if dim is None else x.min(dim=dim, keepdim=keepdim).values

    softmax = staticmethod(lambda x, dim=-1: torch.softmax(_tt(x), dim=dim))
    log_softmax = staticmethod(lambda x, dim=-1: torch.log_softmax(_tt(x), dim=dim))
    logsumexp = staticmethod(lambda x, dim=-1, keepdim=False: torch.logsumexp(_tt(x), dim=dim, keepdim=keepdim))
    matmul = staticmethod(lambda a, b: torch.matmul(a, b))

    @staticmethod
    def onehot(t, V):
        t = torch.as_tensor(t)
        return (torch.arange(int(V), device=t.device) == t.unsqueeze(-1)).to(torch.float64)

    arange = staticmethod(lambda n: torch.arange(int(n)))
    zeros_like = staticmethod(lambda x: torch.zeros_like(_tt(x), dtype=torch.float64))
    ones_like = staticmethod(lambda x: torch.ones_like(_tt(x), dtype=torch.float64))
    full_like = staticmethod(lambda x, v: torch.full_like(_tt(x), float(v), dtype=torch.float64))
    tofloat = staticmethod(lambda m: torch.as_tensor(m).to(torch.float64))


# ---------------------------------------------------------------------------------------------------------------------
# Symbolic interpretation: numpy object arrays of Z3 expressions / Python numbers
# ---------------------------------------------------------------------------------------------------------------------
def _is_sym(v):
    return isinstance(v, z3.ExprRef)


def _exact(v):
    """Concrete numbers stay exact in the symbolic interpretation: floats become Fractions, numpy scalars Python ones."""
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return Fraction(float(v))
    return v


def _zv(v):
    if isinstance(v, Fraction):
        return z3.RealVal(str(v))
    if isinstance(v, bool):
        return z3.BoolVal(v)
    return v


def _mk(op):
    def f(a, b):
        a, b = _exact(a), _exact(b)
        if _is_sym(a) or _is_sym(b):
            a, b = _zv(a), _zv(b)
        return op(a, b)
    return f


def _and(a, b):
    if not _is_sym(a) and not _is_sym(b):
        return bool(a) and bool(b)
    return z3.And(_zv(_exact(a)), _zv(_exact(b)))


def _or(a, b):
    if not _is_sym(a) and not _is_sym(b):
        return bool(a) or bool(b)
    return z3.Or(_zv(_exact(a)), _zv(_exact(b)))


def _not(a):
    return z3.Not(a) if _is_sym(a) else (not bool(a))


def _if(c, a, b):
    a, b = _exact(a), _exact(b)
    if not _is_sym(c):
        return a if bool(c) else b
    return z3.If(c, _zv(a), _zv(b))


def _num(v):
    return _exact(v)


_ge, _le = _mk(operator.ge), _mk(operator.le)


def _max2(a, b):
    return _if(_ge(a, b), a, b) if (_is_sym(a) or _is_sym(b)) else max(_exact(a), _exact(b))


def _min2(a, b):
    return _if(_le(a, b), a, b) if (_is_sym(a) or _is_sym(b)) else min(_exact(a), _exact(b))


def _neg(a):
    return -_exact(a)


def _pow(a, k):
    return _exact(a) ** k


_U = {name: np.frompyfunc(f, n, 1) for name, f, n in [
    ("add", _mk(operator.add), 2), ("sub", _mk(operator.sub), 2), ("mul", _mk(operator.mul), 2),
    ("div", _mk(operator.truediv), 2), ("pow", _pow, 2), ("neg", _neg, 1), ("gt", _mk(operator.gt), 2),
    ("ge", _ge, 2), ("lt", _mk(operator.lt), 2), ("le", _le, 2), ("eq", _mk(operator.eq), 2),
    ("ne", _mk(operator.ne), 2), ("and", _and, 2), ("or", _or, 2), ("not", _not, 1), ("if", _if, 3),
    ("max2", _max2, 2), ("min2", _min2, 2), ("num", _num, 1)]}


def _reduce(name, a, axis):
    if a.shape[axis] == 0:
        return np.zeros(a.shape[:axis] + a.shape[axis + 1:], dtype=object)
    return np.asarray(_U[name].reduce(a, axis=axis), dtype=object)


def _matmul(A, B):
    A1, B1 = A.ndim == 1, B.ndim == 1
    A = A[None, :] if A1 else A
    B = B[:, None] if B1 else B
    r = _reduce("add", _U["mul"](A[..., :, :, None], B[..., None, :, :]), -2)
    if A1:
        r = r[..., 0, :]
    if B1:
        r = r[..., 0]
    return r


def _arr(v):
    if isinstance(v, ZArr):
        return v.a
    if isinstance(v, np.ndarray):
        return _U["num"](v.astype(object)) if v.dtype != object else v
    if isinstance(v, torch.Tensor):
        raise TypeError("symbolic interpretation: got a torch tensor; use ops.* and the given inputs, not torch")
    return np.asarray(_num(v), dtype=object) if not isinstance(v, (list, tuple)) else np.asarray(v, dtype=object)


def _wrap(r):
    return ZArr(np.asarray(r, dtype=object) if not isinstance(r, np.ndarray) else r)


def _norm_dim(dim, nd):
    if dim is None:
        return None
    if isinstance(dim, (tuple, list)):
        return tuple(d % nd for d in dim)
    return dim % nd if nd else 0


class ZArr:
    """A numpy object array of Z3 expressions and Python numbers, with a torch-like surface."""
    __array_priority__ = 1000

    def __init__(self, a):
        self.a = a if isinstance(a, np.ndarray) and a.dtype == object else np.asarray(a, dtype=object)

    # shape helpers
    @property
    def shape(self):
        return tuple(self.a.shape)

    def size(self, d=None):
        return self.shape if d is None else self.shape[d]

    def dim(self):
        return self.a.ndim

    ndim = property(lambda self: self.a.ndim)

    def numel(self):
        return int(self.a.size)

    def __len__(self):
        return self.shape[0]

    def __repr__(self):
        return f"ZArr(shape={self.shape})"

    # arithmetic
    def _b(self, o, name, rev=False):
        A, B = self.a, _arr(o)
        return _wrap(_U[name](B, A) if rev else _U[name](A, B))

    __add__ = lambda s, o: s._b(o, "add")
    __radd__ = lambda s, o: s._b(o, "add", True)
    __sub__ = lambda s, o: s._b(o, "sub")
    __rsub__ = lambda s, o: s._b(o, "sub", True)
    __mul__ = lambda s, o: s._b(o, "mul")
    __rmul__ = lambda s, o: s._b(o, "mul", True)
    __truediv__ = lambda s, o: s._b(o, "div")
    __rtruediv__ = lambda s, o: s._b(o, "div", True)
    __gt__ = lambda s, o: s._b(o, "gt")
    __ge__ = lambda s, o: s._b(o, "ge")
    __lt__ = lambda s, o: s._b(o, "lt")
    __le__ = lambda s, o: s._b(o, "le")
    __eq__ = lambda s, o: s._b(o, "eq")
    __ne__ = lambda s, o: s._b(o, "ne")
    __and__ = lambda s, o: s._b(o, "and")
    __rand__ = lambda s, o: s._b(o, "and", True)
    __or__ = lambda s, o: s._b(o, "or")
    __ror__ = lambda s, o: s._b(o, "or", True)
    __hash__ = None

    def __pow__(self, k):
        if not isinstance(k, int):
            raise TypeError("symbolic interpretation supports integer powers only")
        return _wrap(_U["pow"](self.a, k))

    def __neg__(self):
        return _wrap(_U["neg"](self.a))

    def __pos__(self):
        return self

    def __invert__(self):
        return _wrap(_U["not"](self.a))

    def __matmul__(self, o):
        return _wrap(_matmul(self.a, _arr(o)))

    def __rmatmul__(self, o):
        return _wrap(_matmul(_arr(o), self.a))

    # Python control flow on concrete values only
    def _scalar(self):
        if self.a.size != 1:
            raise TypeError(f"a tensor of shape {self.shape} has no single truth/number value")
        v = self.a.reshape(-1)[0]
        if _is_sym(v):
            raise TypeError("symbolic value used in Python control flow or conversion; use ops.where instead of if/else "
                            "on floating values")
        return v

    def __bool__(self):
        return bool(self._scalar())

    def __float__(self):
        return float(self._scalar())

    def __int__(self):
        return int(self._scalar())

    def __index__(self):
        return int(self._scalar())

    def item(self):
        return self._scalar()

    # indexing
    @staticmethod
    def _idx(i):
        if isinstance(i, ZArr):
            vals = i.a
            if vals.size and all(isinstance(v, (bool, np.bool_)) for v in vals.reshape(-1)):
                return vals.astype(bool)
            if any(_is_sym(v) for v in vals.reshape(-1)):
                raise TypeError("symbolic index/mask: use ops.where instead of boolean indexing on floating values")
            return vals.astype(np.int64)
        if isinstance(i, tuple):
            return tuple(ZArr._idx(j) for j in i)
        if isinstance(i, torch.Tensor):
            return i.numpy()
        return i

    def __getitem__(self, i):
        return _wrap(self.a[self._idx(i)])

    def __setitem__(self, i, v):
        self.a[self._idx(i)] = _arr(v)

    # torch-like methods
    def sum(self, dim=None, keepdim=False):
        d = _norm_dim(dim, self.a.ndim)
        if d is None:
            flat = self.a.reshape(-1)
            return _wrap(_reduce("add", flat, 0) if flat.size else np.asarray(0, dtype=object))
        r = self.a
        for ax in sorted(d if isinstance(d, tuple) else (d,), reverse=True):
            r = _reduce("add", r, ax)
            if keepdim:
                r = np.expand_dims(r, ax)
        return _wrap(r)

    def mean(self, dim=None, keepdim=False):
        d = _norm_dim(dim, self.a.ndim)
        n = self.a.size if d is None else (np.prod([self.shape[k] for k in d]) if isinstance(d, tuple) else self.shape[d])
        return self.sum(dim, keepdim) / int(n)

    def _red(self, f, dim, keepdim):
        d = _norm_dim(dim, self.a.ndim)
        if d is None:
            vals = self.a.reshape(-1).tolist()
            out = vals[0]
            for v in vals[1:]:
                out = f(out, v)
            return _wrap(np.asarray(out, dtype=object))
        r = _reduce("max2" if f is _max2 else "min2", self.a, d)
        return _wrap(np.expand_dims(r, d) if keepdim else r)

    def max(self, dim=None, keepdim=False):
        return self._red(_max2, dim, keepdim)

    def min(self, dim=None, keepdim=False):
        return self._red(_min2, dim, keepdim)

    def unsqueeze(self, d):
        return _wrap(np.expand_dims(self.a, d if d >= 0 else self.a.ndim + 1 + d))

    def squeeze(self, d=None):
        return _wrap(np.squeeze(self.a, axis=d))

    def t(self):
        return _wrap(self.a.T)

    T = property(lambda self: _wrap(self.a.T))
    mT = property(lambda self: _wrap(np.swapaxes(self.a, -1, -2)))

    def transpose(self, d0, d1):
        return _wrap(np.swapaxes(self.a, d0, d1))

    def reshape(self, *s):
        s = s[0] if len(s) == 1 and isinstance(s[0], (tuple, list)) else s
        return _wrap(self.a.reshape(s))

    view = reshape

    def expand(self, *s):
        s = s[0] if len(s) == 1 and isinstance(s[0], (tuple, list)) else s
        s = tuple(self.shape[i - (len(s) - self.a.ndim)] if v == -1 else v for i, v in enumerate(s))
        return _wrap(np.broadcast_to(self.a, s).copy())

    def gather(self, dim, idx):
        return _wrap(np.take_along_axis(self.a, self._idx(idx) if isinstance(idx, ZArr) else np.asarray(idx), axis=dim))

    def clone(self):
        return _wrap(self.a.copy())

    def detach(self):
        return self

    def contiguous(self):
        return self

    def float(self):
        return self

    double = float

    def to(self, *a, **k):
        return self

    def abs(self):
        return Z3Ops.abs(self)

    def exp(self):
        return Z3Ops._self.exp(self) if Z3Ops._self else Z3Ops().exp(self)

    def log(self):
        return Z3Ops._self.log(self) if Z3Ops._self else Z3Ops().log(self)


class Z3Ops:
    backend = "z3"
    _self = None

    def __init__(self):
        self.axioms = []
        self._exp = z3.Function("exp", z3.RealSort(), z3.RealSort())
        self._log = z3.Function("log", z3.RealSort(), z3.RealSort())
        self._lse = {}
        Z3Ops._self = self

    # elementwise
    @staticmethod
    def where(c, a, b):
        return _wrap(_U["if"](_arr(c), _arr(a), _arr(b)))

    @staticmethod
    def abs(x):
        A = _arr(x)
        return _wrap(_U["if"](_U["ge"](A, 0), A, _U["neg"](A)))

    @staticmethod
    def sign(x):
        A = _arr(x)
        return _wrap(_U["if"](_U["gt"](A, 0), 1, _U["if"](_U["lt"](A, 0), -1, 0)))

    def _unary(self, f, x, pos=False):
        def g(v):
            if not _is_sym(v):
                v = _zv(Fraction(_exact(v)))
            r = f(v)
            if pos:
                self.axioms.append(r > 0)
            return r
        return _wrap(np.frompyfunc(g, 1, 1)(_arr(x)))

    def exp(self, x):
        return self._unary(self._exp, x, pos=True)

    def log(self, x):
        return self._unary(self._log, x)

    @staticmethod
    def maximum(a, b):
        return _wrap(_U["max2"](_arr(a), _arr(b)))

    @staticmethod
    def minimum(a, b):
        return _wrap(_U["min2"](_arr(a), _arr(b)))

    @staticmethod
    def clamp(x, lo=None, hi=None):
        r = _wrap(_arr(x))
        if lo is not None:
            r = Z3Ops.maximum(r, lo)
        if hi is not None:
            r = Z3Ops.minimum(r, hi)
        return r

    # reductions
    sum = staticmethod(lambda x, dim=None, keepdim=False: _wrap(_arr(x)).sum(dim, keepdim))
    mean = staticmethod(lambda x, dim=None, keepdim=False: _wrap(_arr(x)).mean(dim, keepdim))
    max = staticmethod(lambda x, dim=None, keepdim=False: _wrap(_arr(x)).max(dim, keepdim))
    min = staticmethod(lambda x, dim=None, keepdim=False: _wrap(_arr(x)).min(dim, keepdim))

    # softmax family: one uninterpreted log-sum-exp per row length; softmax = exp(x - lse), log_softmax = x - lse
    def _lse_fn(self, n):
        if n not in self._lse:
            self._lse[n] = z3.Function(f"logsumexp{n}", *([z3.RealSort()] * n), z3.RealSort())
        return self._lse[n]

    def logsumexp(self, x, dim=-1, keepdim=False):
        A = np.moveaxis(_arr(x), dim, -1)
        n = A.shape[-1]
        f = self._lse_fn(n)
        flat = A.reshape(-1, n)
        out = np.empty(flat.shape[0], dtype=object)
        for i, row in enumerate(flat):
            out[i] = f(*[v if _is_sym(v) else _zv(Fraction(_exact(v))) for v in row])
        out = out.reshape(A.shape[:-1])
        if keepdim:
            out = np.expand_dims(out, dim if dim >= 0 else out.ndim + 1 + dim)
        return _wrap(out)

    def log_softmax(self, x, dim=-1):
        return _wrap(_arr(x)) - self.logsumexp(x, dim, keepdim=True)

    def softmax(self, x, dim=-1):
        s = self.exp(self.log_softmax(x, dim))
        tot = s.sum(dim)  # axiom: each softmax row sums to 1
        for v in tot.a.reshape(-1):
            self.axioms.append(_mk(operator.eq)(v, 1))
        return s

    matmul = staticmethod(lambda a, b: _wrap(_matmul(_arr(a), _arr(b))))

    @staticmethod
    def onehot(t, V):
        T = _arr(t)
        return _wrap(_U["if"](_U["eq"](np.arange(int(V)).astype(object), T[..., None]), 1, 0))

    arange = staticmethod(lambda n: _wrap(np.arange(int(n)).astype(object)))
    zeros_like = staticmethod(lambda x: _wrap(np.full(_arr(x).shape, 0, dtype=object)))
    ones_like = staticmethod(lambda x: _wrap(np.full(_arr(x).shape, 1, dtype=object)))
    full_like = staticmethod(lambda x, v: _wrap(np.full(_arr(x).shape, _exact(v), dtype=object)))
    tofloat = staticmethod(lambda m: _wrap(_U["if"](_arr(m), 1, 0)))


# ---------------------------------------------------------------------------------------------------------------------
# Default cases per kernel (small shapes; floats become symbolic, integers and kwargs stay as given)
# ---------------------------------------------------------------------------------------------------------------------
def _t(shape, dtype="float32", **kw):
    return {"shape": shape, "dtype": dtype, **kw}


def _ints(vals):
    return {"shape": [len(vals)], "dtype": "int64", "init": {"kind": "values", "values": vals}}


def default_cases(kernel: str) -> list[dict]:
    from .spaces import _EXT
    if kernel in _EXT:
        return _EXT[kernel].default_cases()
    if kernel == "tvd":
        cs = []
        for red in ("none", "sum", "mean", "batchmean"):
            cs.append({"tensors": {"p": _t([2, 3]), "q": _t([2, 3])}, "kwargs": {"reduction": red}})
            cs.append({"tensors": {"p": _t([2, 3]), "q": _t([2, 3]), "shift_labels": _ints([1, -100])},
                       "kwargs": {"reduction": red, "ignore_index": -100}})
        return cs
    if kernel == "ce":
        cs = []
        for red in ("mean", "sum", "none"):
            cs.append({"tensors": {"input": _t([2, 3]), "target": _ints([0, 2])}, "kwargs": {"reduction": red}})
            cs.append({"tensors": {"input": _t([2, 3]), "target": _ints([1, -100])},
                       "kwargs": {"reduction": red, "ignore_index": -100, "label_smoothing": 0.25,
                                  "lse_square_scale": 0.01}})
        return cs
    if kernel == "flce":
        cs = []
        for red in ("mean", "sum", "none"):
            cs.append({"tensors": {"input": _t([2, 2]), "weight": _t([3, 2]), "target": _ints([0, 2]), "bias": _t([3])},
                       "kwargs": {"reduction": red}})
            cs.append({"tensors": {"input": _t([2, 2]), "weight": _t([3, 2]), "target": _ints([1, -100])},
                       "kwargs": {"reduction": red, "ignore_index": -100, "label_smoothing": 0.25,
                                  "lse_square_scale": 0.01}})
        return cs
    if kernel == "fljsd":
        cs = []
        for beta in (0.0, 1.0, 0.5):
            base = {"student_input": _t([2, 2]), "student_weight": _t([3, 2]), "teacher_input": _t([2, 2]),
                    "teacher_weight": _t([3, 2])}
            cs.append({"tensors": dict(base), "kwargs": {"jsd_beta": beta}})
            cs.append({"tensors": {**base, "shift_labels": _ints([0, -100])},
                       "kwargs": {"jsd_beta": beta, "ignore_index": -100, "temperature": 2.0}})
        return cs
    raise KeyError(kernel)


# ---------------------------------------------------------------------------------------------------------------------
# The check
# ---------------------------------------------------------------------------------------------------------------------
class _Exactify(ast.NodeTransformer):
    """Symbolic interpretation only: float literals become Fractions and `/` exact division, so concrete arithmetic in
    the model source (scales such as 1/N) is real arithmetic, as in the Z3 part, rather than rounded floats."""

    def visit_Constant(self, node):
        if isinstance(node.value, float):
            return ast.copy_location(ast.Call(ast.Name("_F", ast.Load()), [ast.Constant(repr(node.value))], []), node)
        return node

    def visit_BinOp(self, node):
        self.generic_visit(node)
        if isinstance(node.op, ast.Div):
            return ast.copy_location(ast.Call(ast.Name("_DIV", ast.Load()), [node.left, node.right], []), node)
        return node

    def visit_AugAssign(self, node):
        self.generic_visit(node)
        if isinstance(node.op, ast.Div):
            tgt = copy.deepcopy(node.target)
            tgt.ctx = ast.Load()
            return ast.copy_location(ast.Assign([node.target], ast.Call(ast.Name("_DIV", ast.Load()), [tgt, node.value], [])), node)
        return node


def _exact_div(a, b):
    if isinstance(a, (int, Fraction, float)) and isinstance(b, (int, Fraction, float)) and not isinstance(a, bool):
        return Fraction(_exact(a)) / Fraction(_exact(b))
    return a / b


def compile_models(src: str, exact: bool = False) -> dict:
    ns = {"math": math, "_F": Fraction, "_DIV": _exact_div}
    code = src
    if exact:
        tree = ast.fix_missing_locations(_Exactify().visit(ast.parse(src)))
        code = tree
    exec(compile(code, "<models>", "exec"), ns)
    for f in ("kernel_model", "reference_model"):
        if not callable(ns.get(f)):
            raise ValueError(f"the model source must define `def {f}(x, ops): ...`")
    return {"kernel_model": ns["kernel_model"], "reference_model": ns["reference_model"],
            "assumptions": ns.get("assumptions")}


def _symbolic_inputs(case: dict, kernel: str, ref_fn):
    """Concrete integers/kwargs from the case, Z3 reals for every floating tensor and for the upstream gradient."""
    built = build_inputs(case, device="cpu", diff_args=diff_args(kernel))
    x, symbols = {}, {}
    for name, t in built.tensors.items():
        if t is None:
            x[name] = None
        elif t.dtype.is_floating_point:
            arr = np.empty(tuple(t.shape), dtype=object)
            for idx in np.ndindex(*arr.shape):
                v = z3.Real(f"{name}[{','.join(map(str, idx))}]")
                arr[idx] = v
                symbols[v.decl().name()] = (name, idx)
            x[name] = ZArr(arr)
        else:
            x[name] = ZArr(np.asarray(t.tolist(), dtype=object))
    x.update({k: (_exact(v) if isinstance(v, float) else v) for k, v in built.kwargs.items()})
    with torch.no_grad():
        out = _as_tuple(ref_fn(**{k: (_ref_copy(v, torch.float64).detach() if isinstance(v, torch.Tensor) else v)
                                  for k, v in built.call_args().items()}))[0]
    up = np.empty(tuple(out.shape), dtype=object)
    for idx in np.ndindex(*up.shape) if up.ndim else [()]:
        v = z3.Real("upstream" + (f"[{','.join(map(str, idx))}]" if idx else ""))
        up[idx] = v
        symbols[v.decl().name()] = ("upstream", idx)
    x["upstream"] = ZArr(up)
    return x, symbols, built


def _flat(v):
    if isinstance(v, ZArr):
        return v.a.reshape(-1).tolist(), v.shape
    if isinstance(v, (int, float)):
        return [v], ()
    raise TypeError(f"model returned {type(v).__name__}; return tensors built from the inputs and ops")


def _z3num(m, v):
    r = m.eval(v, model_completion=True)
    try:
        if z3.is_rational_value(r):
            return float(r.numerator_as_long()) / float(r.denominator_as_long())
        if z3.is_algebraic_value(r):
            return float(r.approx(20).as_fraction())
    except Exception:
        pass
    return float(str(r).rstrip("?"))


def _witness_spec(case: dict, m, symbols: dict, built, n_out_shape) -> dict:
    spec = copy.deepcopy({k: v for k, v in case.items() if k != "upstream"})
    vals = {}
    for decl_name, (arg, idx) in symbols.items():
        vals.setdefault(arg, {})[idx] = _z3num(m, z3.Real(decl_name))
    for arg, d in vals.items():
        if arg == "upstream":
            continue
        shape = tuple(built.tensors[arg].shape)
        a = np.zeros(shape)
        for idx, v in d.items():
            a[idx] = v
        t = spec["tensors"][arg]
        t["init"] = {"kind": "values", "values": a.tolist()}
        t.pop("edits", None)
    u = vals.get("upstream", {})
    if () in u:
        spec["upstream"] = {"kind": "scalar", "value": u[()]}
    elif u:
        a = np.zeros(n_out_shape)
        for idx, v in u.items():
            a[idx] = v
        spec["upstream"] = {"kind": "values", "values": a.tolist()}
    spec.setdefault("seed", 0)
    return spec


def symbolic_case(models: dict, case: dict, kernel: str, ref_fn, timeout_ms: int = 20000) -> dict:
    t0 = time.time()
    ops = Z3Ops()
    x, symbols, built = _symbolic_inputs(case, kernel, ref_fn)
    if len(symbols) > MAX_SYMBOLS:
        return {"z3": "error", "error": f"{len(symbols)} symbolic scalars (max {MAX_SYMBOLS}): use smaller shapes"}
    try:
        km = models["kernel_model"](dict(x), ops)
    except Exception as e:
        return {"z3": "error", "error": "kernel_model (symbolic): " + _tb(e)}
    try:
        rm = models["reference_model"](dict(x), ops)
    except Exception as e:
        return {"z3": "error", "error": "reference_model (symbolic): " + _tb(e)}
    keys = sorted(k for k in km if k in rm and (k.startswith("grad_") or k == "output"))
    if not keys:
        return {"z3": "error", "error": f"no common grad_<arg>/output keys (kernel_model: {sorted(km)}, "
                                        f"reference_model: {sorted(rm)})"}
    diffs, where = [], []
    for k in keys:
        a, sa = _flat(km[k])
        b, sb = _flat(rm[k])
        if len(a) != len(b):
            return {"z3": "error", "error": f"{k}: kernel_model shape {sa} vs reference_model shape {sb}"}
        shp = sa if len(sa) else sb
        for i, (u, v) in enumerate(zip(a, b)):
            if not _is_sym(u) and not _is_sym(v):
                if u != v:
                    diffs.append(z3.BoolVal(True))
                    where.append((k, tuple(int(j) for j in np.unravel_index(i, shp)) if shp else ()))
                continue
            diffs.append(u != v)
            where.append((k, tuple(int(j) for j in np.unravel_index(i, shp)) if shp else ()))
    s = z3.Solver()
    s.set("timeout", int(timeout_ms))
    for ax in ops.axioms:
        s.add(ax)
    assum = []
    if models.get("assumptions"):
        try:
            for c in models["assumptions"](dict(x), ops) or []:
                for v in _flat(c if isinstance(c, ZArr) else ZArr(np.asarray(c, dtype=object)))[0]:
                    s.add(v if _is_sym(v) else z3.BoolVal(bool(v)))
                    assum.append(str(v)[:80])
        except Exception as e:
            return {"z3": "error", "error": "assumptions (symbolic): " + _tb(e)}
    s.add(z3.Or(diffs) if diffs else z3.BoolVal(False))
    r = s.check()
    out = {"z3": str(r), "keys": keys, "n_symbols": len(symbols), "kwargs": case.get("kwargs", {}),
           "integer_args": {k: v.tolist() for k, v in built.tensors.items()
                            if v is not None and not v.dtype.is_floating_point},
           "shapes": {k: list(v.shape) for k, v in built.tensors.items() if v is not None},
           "n_assumptions": len(assum), "seconds": round(time.time() - t0, 3)}
    if r == z3.sat:
        m = s.model()
        diff_at = []
        for d, w in zip(diffs, where):
            if z3.is_true(m.eval(d, model_completion=True)):
                diff_at.append(f"{w[0]}{list(w[1])}")
        out["differs_at"] = diff_at[:12]
        up_shape = tuple(x["upstream"].shape)
        out["witness_spec"] = _witness_spec(case, m, symbols, built, up_shape)
        out["witness_values"] = {name: _z3num(m, z3.Real(name)) for name in list(symbols)[:24]}
    elif r == z3.unknown:
        out["reason"] = s.reason_unknown()
    return out


def _tb(e) -> str:
    tb = traceback.format_exception(type(e), e, e.__traceback__)
    frames = [l for l in tb if "<models>" in l]
    return (f"{type(e).__name__}: {e}" + (" | at " + frames[-1].strip().replace("\n", " ") if frames else ""))[:600]


def reference_conformance(fn, ref_fn, kernel: str, n_trials: int = 24, seed: int = 1) -> dict:
    """Does reference_model (numeric interpretation) equal the float64 autograd of the reference?"""
    t0 = time.time()
    rng = random.Random(seed)
    trials = []
    for i in range(n_trials):
        spec = _inject(_small(sample(kernel, rng, seed * 1000 + i), cap=48), kernel, rng)
        built = build_inputs(spec, device="cpu", diff_args=diff_args(kernel))
        a64 = {k: _ref_copy(v, torch.float64) for k, v in built.call_args().items()}
        try:
            out = _as_tuple(ref_fn(**a64))[0]
        except Exception as e:  # spec outside the reference's domain (e.g. every row ignored under mean)
            trials.append({"trial": i, "agree": True, "skipped": f"reference raised {type(e).__name__}"})
            continue
        diff = [k for k, v in a64.items() if isinstance(v, torch.Tensor) and v.requires_grad]
        if not diff or not out.requires_grad:
            trials.append({"trial": i, "agree": True, "skipped": "no input requires grad"})
            continue
        up = make_upstream(built.upstream, out, torch.float64, int(spec.get("seed", 0)))
        res = {"output": out.detach()}
        if diff and out.requires_grad:
            for k, g in zip(diff, torch.autograd.grad(out, [a64[k] for k in diff], up, allow_unused=True)):
                res[f"grad_{k}"] = g if g is not None else torch.zeros_like(a64[k])
        minputs = {k: (v.detach() if isinstance(v, torch.Tensor) else v) for k, v in a64.items()}
        minputs["upstream"] = up.detach()
        try:
            mres = fn(minputs)
        except Exception as e:
            trials.append({"trial": i, "agree": False, "reason": "reference_model raised " + _tb(e)})
            continue
        cmp = {}
        for k in [k for k in mres if k in res]:
            R = res[k].to(torch.float64)
            M = torch.as_tensor(mres[k], dtype=torch.float64)
            if M.numel() != R.numel():
                cmp[k] = {"agree": False, "reason": f"shape {list(M.shape)} vs reference {list(R.shape)}"}
                continue
            M = M.reshape(R.shape)
            err = float((M - R).abs().max()) if R.numel() else 0.0
            allowed = 1e-9 * max(float(R.abs().max()) if R.numel() else 0.0, 1e-3)
            cmp[k] = {"agree": err <= allowed, "max_abs_err": err, "allowed": allowed}
            if err > allowed:
                j = [int(t) for t in torch.unravel_index((M - R).abs().argmax(), R.shape)] if R.dim() else []
                cmp[k].update(where=j, model_at=float(M[tuple(j)]), reference_at=float(R[tuple(j)]))
        if not any(k.startswith("grad_") for k in cmp):
            trials.append({"trial": i, "agree": False, "reason": f"no comparable grad_<arg> key (model returned {list(mres)})"})
            continue
        trials.append({"trial": i, "agree": all(c["agree"] for c in cmp.values()), "compared": cmp,
                       "kwargs": spec.get("kwargs"), "shapes": {k: t["shape"] for k, t in spec["tensors"].items() if t},
                       "edits": {k: t.get("edits") for k, t in spec["tensors"].items() if t and t.get("edits")}})
    bad = [t for t in trials if not t["agree"]]
    used = [t for t in trials if not t.get("skipped")]
    return {"conformance": "pass" if used and not bad else "fail", "n_trials": len(used), "n_disagree": len(bad),
            "first_disagreements": bad[:2], "seconds": round(time.time() - t0, 3)}


def _brief_conf(c: dict) -> dict:
    out = {k: c.get(k) for k in ("conformance", "n_trials", "n_disagree", "seconds")}
    fd = []
    for t in c.get("first_disagreements", [])[:2]:
        d = {k: t.get(k) for k in ("trial", "reason", "kwargs", "shapes", "edits") if t.get(k) is not None}
        if t.get("compared"):
            d["compared"] = {k: v for k, v in t["compared"].items() if not v.get("agree", True)}
        fd.append(d)
    out["first_disagreements"] = fd
    return out


def _entry_defaults(kernel_fn) -> dict:
    import inspect
    try:
        return {k: p.default for k, p in inspect.signature(kernel_fn).parameters.items()
                if p.default is not inspect.Parameter.empty}
    except (TypeError, ValueError):
        return {}


def _with_defaults(models: dict, defaults: dict) -> dict:
    """Arguments the call leaves at their default (kwargs, optional tensors = None) appear in x with that default."""
    def wrap(f):
        return (lambda x, ops: f({**defaults, **x}, ops)) if f else None
    return {k: wrap(v) for k, v in models.items()}


def equivalence_check(src: str, kernel_fn, ref_fn, kernel: str, cases: list | None = None, n_trials: int = 24,
                      replay_witness: bool = True) -> dict:
    t0 = time.time()
    defaults = _entry_defaults(kernel_fn)
    try:
        models = _with_defaults(compile_models(src), defaults)
        smodels = _with_defaults(compile_models(src, exact=True), {k: (_exact(v) if isinstance(v, float) else v)
                                                                   for k, v in defaults.items()})
    except Exception as e:
        return {"error": "could not compile the model source: " + _tb(e)}
    cases = (cases or default_cases(kernel))[:MAX_CASES]
    res = {"cases": []}
    for i, case in enumerate(cases):
        try:
            r = symbolic_case(smodels, case, kernel, ref_fn)
        except Exception as e:
            r = {"z3": "error", "error": _tb(e)}
        r["case"] = i
        res["cases"].append(r)
    # numeric interpretation: both models against what they claim to describe
    kconf = conformance_check(lambda inp: models["kernel_model"](inp, TorchOps), kernel_fn, ref_fn, kernel,
                              n_trials=n_trials)
    rconf = reference_conformance(lambda inp: models["reference_model"](inp, TorchOps), ref_fn, kernel, n_trials=n_trials)
    res["kernel_conformance"] = _brief_conf(kconf)
    res["reference_conformance"] = _brief_conf(rconf)
    # replay the first SAT witness on the real kernel
    if replay_witness:
        from .replay import replay
        for r in res["cases"]:
            if r.get("z3") == "sat":
                rep = replay({"input_spec": r["witness_spec"], "checks": ["grad_compare"]}, kernel=kernel,
                             kernel_fn=kernel_fn, ref_fn=ref_fn)
                gc = rep.get("grad_compare", {})
                r["witness_replay"] = {"reproduces": rep["reproduces"], "violations": rep["violations"],
                                       "failed": gc.get("failed"), "errors": rep["errors"][:2],
                                       "items": [{k: it.get(k) for k in ("name", "max_abs_err", "allowed", "ratio",
                                                                         "where", "kernel_at", "ref_at")}
                                                 for it in gc.get("items", []) if not it.get("passed")][:3]}
                break
    zs = [r.get("z3") for r in res["cases"]]
    keys = sorted({k for r in res["cases"] for k in r.get("keys", [])})
    needed = sorted(f"grad_{a}" for a, m in ARGS[kernel].items() if m["differentiable"])
    res["keys_compared"] = keys
    res["uncovered_differentiable_args"] = [k for k in needed if k not in keys]
    res["summary"] = {"sat": zs.count("sat"), "unsat": zs.count("unsat"), "unknown": zs.count("unknown"),
                      "error": zs.count("error"), "n_cases": len(zs)}
    res["proof"] = bool(zs and all(z == "unsat" for z in zs) and kconf["conformance"] == "pass"
                        and rconf["conformance"] == "pass" and not res["uncovered_differentiable_args"])
    res["seconds"] = round(time.time() - t0, 3)
    if res["proof"]:
        res["note"] = ("bounded proof: the two models are equal on every case (real arithmetic, these shapes and integer "
                       "values, transcendentals abstracted) and each model agrees with what it describes on the "
                       "conformance trials")
    elif any(z == "sat" for z in zs):
        res["note"] = "the models can differ; see the witness replay (a witness that does not replay may be spurious)"
    return res
