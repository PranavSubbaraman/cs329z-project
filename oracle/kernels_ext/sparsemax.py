"""Kernel `sparsemax` (benchmark/kernels/sparsemax): argument metadata, scope layouts and sampler over task.md's domain."""

from __future__ import annotations

import torch

from ..spaces import _layout, _logu, _logu_int, _upstream

NAME = "sparsemax"

ARGS = {"input": dict(differentiable=True, matrix=True)}

# the Function makes its inputs contiguous, so every layout is in scope
SCOPE_LAYOUTS = ["contiguous", "transposed", "col_strided:2", "row_strided:2", "offset:3"]


def _nd_layout(rng):
    """Layouts valid for a tensor of any rank (transposed needs 2-D)."""
    opts = [o for o in SCOPE_LAYOUTS if o != "transposed"]
    return rng.choices(opts, [6 if o == "contiguous" else 1 for o in opts])[0]


def sample(rng, seed):
    nd = rng.choice([1, 2, 2, 2, 3])
    n = _logu_int(rng, 1, 4096)  # size along `dim`
    if nd == 1:
        other = []
    elif nd == 2:
        other = [_logu_int(rng, 1, 64)]
    else:
        other = [_logu_int(rng, 1, 8), _logu_int(rng, 1, 8)]
    pos = rng.randrange(nd)
    shape = other[:pos] + [n] + other[pos:]
    dim = pos if rng.random() < 0.5 else pos - nd
    dt = rng.choice(["float32", "bfloat16", "float16"])
    t = {"input": {"shape": shape, "dtype": dt, "init": {"kind": "randn", "std": round(_logu(rng, 0.5, 40.0), 3)},
                   "layout": _layout(rng, NAME) if nd == 2 else _nd_layout(rng)}}
    up = _upstream(rng, False)
    if dt != "float32":
        # task.md scope: a bfloat16/float16 output takes upstream values that its dtype represents exactly: standard
        # normal values rounded to that dtype.
        numel = 1
        for s in shape:
            numel *= s
        vals = torch.tensor([rng.gauss(0.0, 1.0) for _ in range(numel)], dtype=torch.float64)
        up = {"kind": "values", "values": vals.to(getattr(torch, dt)).double().tolist(), "layout": up["layout"]}
    return {"tensors": t, "kwargs": {"dim": dim}, "upstream": up, "seed": seed}


def example_spec():
    return {"tensors": {"input": {"shape": [4, 16], "dtype": "float32", "init": {"kind": "randn"}}},
            "kwargs": {"dim": -1}, "upstream": {"kind": "randn", "std": 1.0}, "seed": 0}


def _t(shape, dtype="float32"):
    return {"shape": shape, "dtype": dtype}


def default_cases():
    return [{"tensors": {"input": _t([2, 3])}, "kwargs": {"dim": -1}},
            {"tensors": {"input": _t([3, 2])}, "kwargs": {"dim": 0}},
            {"tensors": {"input": _t([4])}, "kwargs": {"dim": -1}},
            {"tensors": {"input": _t([1, 2, 3])}, "kwargs": {"dim": 1}}]
