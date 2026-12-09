"""Kernel `rope`: Liger-Kernel rotary position embedding (LigerRopeFunction), q and k rotated together.

Domain (benchmark/kernels/rope/task.md): q (B, H_q, S, D) and k (B, H_kv, S, D), same floating dtype in {float32,
float16, bfloat16}; cos / sin float32, shape (S, W), (1, S, W) or (B, S, W) with W = R (rotary_dim omitted or R) or
W = R / 2 (rotary_dim = R); R even, 2 <= R <= D. Sizes are log-uniform as for the other kernels; layouts and
upstream gradients are mixed in the same generic way.
"""

from __future__ import annotations

from oracle.spaces import _logu_int, _upstream

NAME = "rope"

# 4-D q / k: every layout below applies to any number of dimensions (no 2-D-only "transposed")
ARGS = {
    "q": dict(differentiable=True, matrix=True),
    "k": dict(differentiable=True, matrix=True),
    "cos": dict(differentiable=False, matrix=True),
    "sin": dict(differentiable=False, matrix=True),
}
SCOPE_LAYOUTS = ["contiguous", "row_strided:2", "col_strided:2", "offset:3"]

DTYPES = ["float32", "float16", "bfloat16"]


def _lay(rng):
    return rng.choices(SCOPE_LAYOUTS, [6 if o == "contiguous" else 1 for o in SCOPE_LAYOUTS])[0]


def sample(rng, seed):
    B, S = _logu_int(rng, 1, 4), _logu_int(rng, 1, 32)
    Hq, Hk = _logu_int(rng, 1, 16), _logu_int(rng, 1, 16)
    D = _logu_int(rng, 2, 128)
    R = 2 * (D // 2) if rng.random() < 0.7 else 2 * _logu_int(rng, 1, D // 2)  # full or partial rotation
    form = rng.choices(["default", "explicit", "half"], [6, 2, 2])[0]
    W, rd = {"default": (R, None), "explicit": (R, R), "half": (R // 2, R)}[form]
    cshape = rng.choice([[S, W], [1, S, W], [B, S, W]])
    dt = rng.choice(DTYPES)
    mode = rng.choices(["both", "frozen_q", "frozen_k"], [8, 1, 1])[0]
    t = {"q": {"shape": [B, Hq, S, D], "dtype": dt, "init": {"kind": "randn"}, "layout": _lay(rng),
               "requires_grad": mode != "frozen_q"},
         "k": {"shape": [B, Hk, S, D], "dtype": dt, "init": {"kind": "randn"}, "layout": _lay(rng),
               "requires_grad": mode != "frozen_k"},
         "cos": {"shape": cshape, "dtype": "float32", "init": {"kind": "uniform", "low": -1.0, "high": 1.0},
                 "layout": _lay(rng)},
         "sin": {"shape": cshape, "dtype": "float32", "init": {"kind": "uniform", "low": -1.0, "high": 1.0},
                 "layout": _lay(rng)}}
    return {"tensors": t, "kwargs": {"rotary_dim": rd}, "upstream": _upstream(rng, False), "seed": seed}


def example_spec():
    return {"tensors": {"q": {"shape": [2, 4, 8, 16], "dtype": "float32"},
                        "k": {"shape": [2, 2, 8, 16], "dtype": "float32"},
                        "cos": {"shape": [1, 8, 16], "dtype": "float32", "init": {"kind": "uniform", "low": -1, "high": 1}},
                        "sin": {"shape": [1, 8, 16], "dtype": "float32", "init": {"kind": "uniform", "low": -1, "high": 1}}},
            "kwargs": {}}


def _t(shape, dtype="float32", **kw):
    return {"shape": shape, "dtype": dtype, **kw}


def default_cases():
    # Small symbolic cases chosen by one rule: one documented feature per case, all with S = 2 (the smallest sequence
    # length at which the cos / sin rows differ by position) and B = 1 or 2. The first case has H_q == H_kv, so an
    # explicit upstream built for q_out (a witness replay) also fits k_out.
    return [
        {"tensors": {"q": _t([2, 2, 2, 2]), "k": _t([2, 2, 2, 2]), "cos": _t([1, 2, 2]), "sin": _t([1, 2, 2])},
         "kwargs": {}},                                                      # (1, S, W) broadcast over B
        {"tensors": {"q": _t([1, 2, 2, 2]), "k": _t([1, 1, 2, 2]), "cos": _t([1, 2, 2]), "sin": _t([1, 2, 2])},
         "kwargs": {}},                                                      # H_kv != H_q
        {"tensors": {"q": _t([1, 2, 2, 4]), "k": _t([1, 1, 2, 4]), "cos": _t([2, 4]), "sin": _t([2, 4])},
         "kwargs": {}},                                                      # 2-D cos / sin
        {"tensors": {"q": _t([1, 1, 2, 6]), "k": _t([1, 1, 2, 6]), "cos": _t([1, 2, 4]), "sin": _t([1, 2, 4])},
         "kwargs": {}},                                                      # partial rotary (R < D)
        {"tensors": {"q": _t([1, 2, 2, 4]), "k": _t([1, 1, 2, 4]), "cos": _t([1, 2, 2]), "sin": _t([1, 2, 2])},
         "kwargs": {"rotary_dim": 4}},                                       # cos / sin of width R / 2
        {"tensors": {"q": _t([2, 1, 2, 2]), "k": _t([2, 1, 2, 2]), "cos": _t([2, 2, 2]), "sin": _t([2, 2, 2])},
         "kwargs": {}},                                                      # per-batch (B, S, W) cos / sin
    ]
