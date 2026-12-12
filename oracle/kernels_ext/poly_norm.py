"""Kernel `poly_norm`: Liger-Kernel PolyNorm (LigerPolyNormFunction).

Domain (benchmark/kernels/poly_norm/task.md): X (N, H) or (B, T, H), float32 or float16, finite with |x| <= 1e4;
W (3,) and B (0-d) in X's dtype; 1e-12 <= eps <= 1e-1; in_place True or False. Sizes are
log-uniform as for the other kernels; the input scale is log-uniform on [0.1, 10]; layouts, upstream gradients and
frozen arguments are mixed in the same generic way (float16 upstreams are constants exactly representable in float16).
"""

from __future__ import annotations

import math

from oracle.spaces import _logu, _logu_int, _upstream

NAME = "poly_norm"

ARGS = {
    "X": dict(differentiable=True, matrix=True),
    "W": dict(differentiable=True, matrix=False),
    "B": dict(differentiable=True, matrix=False),
}
SCOPE_LAYOUTS = ["contiguous", "transposed", "row_strided:2", "col_strided:2", "offset:3"]


def _lay(rng, ndim):
    opts = SCOPE_LAYOUTS if ndim == 2 else [o for o in SCOPE_LAYOUTS if o != "transposed"]
    if ndim == 1:
        opts = ["contiguous", "offset:3", "strided"]
    return rng.choices(opts, [6 if o == "contiguous" else 1 for o in opts])[0]


def sample(rng, seed):
    H = _logu_int(rng, 1, 4096)
    shape = [_logu_int(rng, 1, 64), H] if rng.random() < 0.7 else [_logu_int(rng, 1, 4), _logu_int(rng, 1, 16), H]
    dx = rng.choice(["float32", "float16"])
    dw = dx  # W and B have X's dtype (task.md)
    mode = rng.choices(["all", "frozen_x", "frozen_params"], [8, 1, 1])[0]
    t = {"X": {"shape": shape, "dtype": dx, "init": {"kind": "randn", "std": round(_logu(rng, 0.1, 10.0), 3)},
               "layout": _lay(rng, len(shape)), "requires_grad": mode != "frozen_x"},
         "W": {"shape": [3], "dtype": dw, "init": {"kind": "randn", "std": 1.0}, "layout": _lay(rng, 1),
               "requires_grad": mode != "frozen_params"},
         "B": {"shape": [], "dtype": dw, "init": {"kind": "randn", "std": 1.0},
               "requires_grad": mode != "frozen_params"}}
    eps = rng.choice([1e-6, 1e-6, 1e-5, float(f"{10 ** rng.uniform(-8, -2):.3g}")])
    kw = {"eps": eps, "in_place": rng.random() < 0.5}
    return {"tensors": t, "kwargs": kw, "upstream": _upstream16(rng, math.prod(shape)) if dx == "float16" else _upstream(rng, False),
            "seed": seed}


def _upstream16(rng, numel):
    # y is float16, so its upstream gradient is a float16 tensor: only values exactly representable in float16 are in
    # scope (task.md). Constant upstreams k / 64 are exact in float16. Scope also requires every gradient to be
    # representable in float16; B.grad is the sum of the upstream over all numel elements, so |k / 64| * numel is
    # kept below 2^15. Layouts as in oracle.spaces.
    kmax = max(1, min(128, int(2 ** 15 * 64 // numel)))
    if numel <= 2 ** 15 and rng.random() < 0.5:
        up = {"kind": "ones"}
    else:
        up = {"kind": "scalar", "value": rng.choice([-1, 1]) * rng.randint(1, kmax) / 64}
    return {**up, "layout": rng.choice(["contiguous", "contiguous", "strided"])}


def example_spec():
    return {"tensors": {"X": {"shape": [4, 32], "dtype": "float32"},
                        "W": {"shape": [3], "dtype": "float32", "init": {"kind": "constant", "value": 1.0 / 3.0}},
                        "B": {"shape": [], "dtype": "float32", "init": {"kind": "constant", "value": 1.0}}},
            "kwargs": {"eps": 1e-6}}


def _t(shape, dtype="float32", **kw):
    return {"shape": shape, "dtype": dtype, **kw}


def default_cases():
    return [
        {"tensors": {"X": _t([2, 3]), "W": _t([3]), "B": _t([])}, "kwargs": {"eps": 1e-6}},
        {"tensors": {"X": _t([1, 4]), "W": _t([3]), "B": _t([])}, "kwargs": {"eps": 1e-6, "in_place": False}},
        {"tensors": {"X": _t([3, 1]), "W": _t([3]), "B": _t([])}, "kwargs": {"eps": 1e-5}},
        {"tensors": {"X": _t([1, 2, 2]), "W": _t([3]), "B": _t([])}, "kwargs": {"eps": 1e-6}},
    ]

