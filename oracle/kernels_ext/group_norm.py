"""Kernel `group_norm` (Liger-Kernel LigerGroupNormFunction): argument metadata, example spec, sampler, symbolic cases.

The sampler draws from the in-scope domain of benchmark/kernels/group_norm/task.md with the same generic distributions
as the other kernels: log-uniform sizes (batch, groups, channels per group, and one to three trailing dimensions),
mixed dtypes, mixed layouts and mixed upstream gradients. Inputs are Gaussian activations with a log-uniform scale
and, half of the time, a non-zero mean of up to 4 standard deviations (the same activation distribution as
`layer_norm` and `rms_norm`).
"""

from __future__ import annotations

import random

from oracle.spaces import _layout, _logu, _logu_int, _upstream

NAME = "group_norm"

ARGS = {
    "X": dict(differentiable=True, matrix=False),  # (N, C, *): at least 3-D
    "W": dict(differentiable=True, matrix=False),
    "B": dict(differentiable=True, matrix=False),
}

SCOPE_LAYOUTS = ["contiguous", "row_strided:2", "col_strided:2", "offset:3"]

_TRAILING_MAX = {1: 256, 2: 16, 3: 8}  # per-dimension size cap by number of trailing dimensions (CPU budget)


def _activation(rng: random.Random) -> dict:
    std = round(_logu(rng, 0.1, 10.0), 3)
    mean = 0.0 if rng.random() < 0.5 else round(rng.uniform(-4.0, 4.0) * std, 3)
    return {"kind": "randn", "mean": mean, "std": std}


def _x_layout(rng: random.Random) -> str:
    opts = SCOPE_LAYOUTS
    return rng.choices(opts, [6 if o == "contiguous" else 1 for o in opts])[0]


def sample(rng: random.Random, seed: int) -> dict:
    N, G, cpg = _logu_int(rng, 1, 8), _logu_int(rng, 1, 8), _logu_int(rng, 1, 8)
    nd = rng.choice([1, 2, 3])
    spatial = [_logu_int(rng, 1, _TRAILING_MAX[nd]) for _ in range(nd)]
    C = G * cpg
    dt = rng.choice(["float32", "float16"])
    mode = rng.choices(["all", "frozen_affine", "frozen_input"], [8, 1, 1])[0]
    t = {"X": {"shape": [N, C] + spatial, "dtype": dt, "init": _activation(rng), "layout": _x_layout(rng),
               "requires_grad": mode != "frozen_input"},
         "W": {"shape": [C], "dtype": dt, "init": {"kind": "randn", "mean": 1.0, "std": 0.5},
               "layout": _layout(rng, NAME, matrix=False), "requires_grad": mode != "frozen_affine"},
         "B": {"shape": [C], "dtype": dt, "init": {"kind": "randn", "std": 0.5},
               "layout": _layout(rng, NAME, matrix=False), "requires_grad": mode != "frozen_affine"}}
    kw = {"num_channels": C, "num_groups": G, "eps": float(f"{10 ** rng.uniform(-6, -3):.3g}")}
    return {"tensors": t, "kwargs": kw, "upstream": _upstream(rng, False), "seed": seed}


def example_spec() -> dict:
    return {"tensors": {"X": {"shape": [2, 4, 8], "dtype": "float32"},
                        "W": {"shape": [4], "dtype": "float32", "init": {"kind": "randn", "mean": 1.0, "std": 0.5}},
                        "B": {"shape": [4], "dtype": "float32", "init": {"kind": "randn", "std": 0.5}}},
            "kwargs": {"num_channels": 4, "num_groups": 2, "eps": 1e-6}}


def _t(shape, dtype="float32"):
    return {"shape": shape, "dtype": dtype}


def default_cases() -> list[dict]:
    return [{"tensors": {"X": _t([1, 2, 2]), "W": _t([2]), "B": _t([2])},
             "kwargs": {"num_channels": 2, "num_groups": 1, "eps": 1e-6}},
            {"tensors": {"X": _t([2, 2, 2]), "W": _t([2]), "B": _t([2])},
             "kwargs": {"num_channels": 2, "num_groups": 2, "eps": 1e-5}},
            {"tensors": {"X": _t([1, 2, 1, 2]), "W": _t([2]), "B": _t([2])},
             "kwargs": {"num_channels": 2, "num_groups": 1, "eps": 1e-6}},
            {"tensors": {"X": _t([1, 4, 2]), "W": _t([4]), "B": _t([4])},
             "kwargs": {"num_channels": 4, "num_groups": 2, "eps": 1e-5}}]
