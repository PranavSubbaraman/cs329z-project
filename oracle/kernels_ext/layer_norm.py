"""Kernel `layer_norm` (Liger-Kernel LigerLayerNormFunction): argument metadata, example spec, sampler, symbolic cases.

The sampler draws from the in-scope domain of benchmark/kernels/layer_norm/task.md with the same generic distributions
as the other kernels: log-uniform sizes, mixed dtypes, mixed layouts, mixed upstream gradients. Inputs are Gaussian
activations with a log-uniform scale and, half of the time, a non-zero mean of up to 4 standard deviations (the
same activation distribution as `rms_norm` and `group_norm`).
"""

from __future__ import annotations

import random

from oracle.spaces import _layout, _logu, _logu_int, _upstream

NAME = "layer_norm"

ARGS = {
    "X": dict(differentiable=True, matrix=True),
    "W": dict(differentiable=True, matrix=False),
    "B": dict(differentiable=True, matrix=False),
}

SCOPE_LAYOUTS = ["contiguous", "transposed", "col_strided:2", "row_strided:2", "offset:3"]


def _activation(rng: random.Random) -> dict:
    std = round(_logu(rng, 0.1, 10.0), 3)
    mean = 0.0 if rng.random() < 0.5 else round(rng.uniform(-4.0, 4.0) * std, 3)
    return {"kind": "randn", "mean": mean, "std": std}


def sample(rng: random.Random, seed: int) -> dict:
    BT, H = _logu_int(rng, 1, 64), _logu_int(rng, 1, 2048)
    dx = rng.choice(["float32", "bfloat16", "float16"])
    dp = dx  # parameters in X's dtype (see task.md, Scope)
    mode = rng.choices(["all", "frozen_affine", "frozen_input"], [8, 1, 1])[0]
    t = {"X": {"shape": [BT, H], "dtype": dx, "init": _activation(rng), "layout": _layout(rng, NAME),
               "requires_grad": mode != "frozen_input"},
         "W": {"shape": [H], "dtype": dp, "init": {"kind": "randn", "mean": 1.0, "std": 0.5},
               "layout": _layout(rng, NAME, matrix=False), "requires_grad": mode != "frozen_affine"},
         "B": {"shape": [H], "dtype": dp, "init": {"kind": "randn", "std": 0.5},
               "layout": _layout(rng, NAME, matrix=False), "requires_grad": mode != "frozen_affine"}}
    kw = {"eps": float(f"{10 ** rng.uniform(-6, -3):.3g}")}
    return {"tensors": t, "kwargs": kw, "upstream": _upstream(rng, False), "seed": seed}


def example_spec() -> dict:
    return {"tensors": {"X": {"shape": [4, 16], "dtype": "float32"},
                        "W": {"shape": [16], "dtype": "float32", "init": {"kind": "randn", "mean": 1.0, "std": 0.5}},
                        "B": {"shape": [16], "dtype": "float32", "init": {"kind": "randn", "std": 0.5}}},
            "kwargs": {"eps": 1e-6}}


def _t(shape, dtype="float32"):
    return {"shape": shape, "dtype": dtype}


def default_cases() -> list[dict]:
    return [{"tensors": {"X": _t([2, 3]), "W": _t([3]), "B": _t([3])}, "kwargs": {"eps": 1e-5}},
            {"tensors": {"X": _t([1, 4]), "W": _t([4]), "B": _t([4])}, "kwargs": {"eps": 1e-6}},
            {"tensors": {"X": _t([3, 2]), "W": _t([2]), "B": _t([2])}, "kwargs": {"eps": 1e-5}}]
