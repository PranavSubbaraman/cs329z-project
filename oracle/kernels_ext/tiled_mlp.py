"""Kernel `tiled_mlp`: Liger-Kernel tiled SwiGLU MLP (LigerTiledSwiGLUMLP -> apply_tiled_mlp).

Domain (benchmark/kernels/tiled_mlp/task.md): x (S, H) or (B, S, H) float32; gate_weight, up_weight (I, H) and
down_weight (H, I) float32; num_shards None or >= 1; any subset of the tensors requiring grad. Sizes are log-uniform
as for the other kernels; weights use a 1/sqrt(fan_in) scale; layouts, upstream gradients and frozen arguments are
mixed in the same generic way.
"""

from __future__ import annotations

import math

from oracle.spaces import _logu_int, _upstream

NAME = "tiled_mlp"

ARGS = {
    "x": dict(differentiable=True, matrix=True),
    "gate_weight": dict(differentiable=True, matrix=True),
    "up_weight": dict(differentiable=True, matrix=True),
    "down_weight": dict(differentiable=True, matrix=True),
}
SCOPE_LAYOUTS = ["contiguous", "transposed", "row_strided:2", "col_strided:2", "offset:3"]


def _lay(rng, ndim):
    opts = SCOPE_LAYOUTS if ndim == 2 else [o for o in SCOPE_LAYOUTS if o != "transposed"]
    return rng.choices(opts, [6 if o == "contiguous" else 1 for o in opts])[0]


def sample(rng, seed):
    S, H, I = _logu_int(rng, 1, 64), _logu_int(rng, 1, 32), _logu_int(rng, 1, 64)
    xs = [S, H] if rng.random() < 0.5 else [_logu_int(rng, 1, 4), S, H]
    mode = rng.choices(["all", "frozen_x", "frozen_weights"], [8, 1, 1])[0]
    t = {"x": {"shape": xs, "dtype": "float32", "init": {"kind": "randn"}, "layout": _lay(rng, len(xs)),
               "requires_grad": mode != "frozen_x"}}
    for name, shape, fan_in in (("gate_weight", [I, H], H), ("up_weight", [I, H], H), ("down_weight", [H, I], I)):
        t[name] = {"shape": shape, "dtype": "float32", "init": {"kind": "randn", "std": round(1 / math.sqrt(fan_in), 4)},
                   "layout": _lay(rng, 2), "requires_grad": mode != "frozen_weights"}
    kw = {"num_shards": None if rng.random() < 0.4 else _logu_int(rng, 1, 8)}
    return {"tensors": t, "kwargs": kw, "upstream": _upstream(rng, False), "seed": seed}


def example_spec():
    return {"tensors": {"x": {"shape": [2, 16, 8], "dtype": "float32"},
                        "gate_weight": {"shape": [32, 8], "dtype": "float32", "init": {"kind": "randn", "std": 0.35}},
                        "up_weight": {"shape": [32, 8], "dtype": "float32", "init": {"kind": "randn", "std": 0.35}},
                        "down_weight": {"shape": [8, 32], "dtype": "float32", "init": {"kind": "randn", "std": 0.18}}},
            "kwargs": {"num_shards": 4}}


def _t(shape, dtype="float32", **kw):
    return {"shape": shape, "dtype": dtype, **kw}


def default_cases():
    return [
        {"tensors": {"x": _t([2, 2]), "gate_weight": _t([2, 2]), "up_weight": _t([2, 2]), "down_weight": _t([2, 2])},
         "kwargs": {"num_shards": 2}},
        {"tensors": {"x": _t([1, 3, 2]), "gate_weight": _t([1, 2]), "up_weight": _t([1, 2]), "down_weight": _t([2, 1])},
         "kwargs": {}},
        {"tensors": {"x": _t([3, 1]), "gate_weight": _t([2, 1]), "up_weight": _t([2, 1]), "down_weight": _t([1, 2])},
         "kwargs": {"num_shards": 3}},
    ]
