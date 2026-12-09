"""Kernel `kl_div` (benchmark/kernels/kl_div): argument metadata, scope layouts and sampler over task.md's domain."""

from __future__ import annotations

from ..spaces import _layout, _logu, _logu_int, _upstream

NAME = "kl_div"

ARGS = {"input": dict(differentiable=True, matrix=True), "target": dict(differentiable=False, matrix=True)}

# the Function makes its inputs contiguous, so every layout is in scope
SCOPE_LAYOUTS = ["contiguous", "transposed", "col_strided:2", "row_strided:2", "offset:3"]

_DTYPES = ["float32", "bfloat16", "float16"]


def sample(rng, seed):
    BT, V = _logu_int(rng, 1, 64), _logu_int(rng, 1, 4096)
    di, dt = rng.choice(_DTYPES), rng.choice(_DTYPES)
    log_target = rng.random() < 0.5
    red = rng.choice(["none", "sum", "mean", "batchmean"])
    x_init = ({"kind": "log_softmax", "std": round(_logu(rng, 0.5, 40.0), 3)} if rng.random() < 0.7
              else {"kind": "randn", "std": 1.0})
    if rng.random() < 0.7:
        t_init = {"kind": "log_softmax" if log_target else "softmax", "std": round(_logu(rng, 0.5, 40.0), 3)}
    else:
        t_init = {"kind": "uniform", "low": -10.0, "high": 0.0} if log_target else {"kind": "uniform", "low": 0.0, "high": 1.0}
    t = {"input": {"shape": [BT, V], "dtype": di, "init": x_init, "layout": _layout(rng, NAME)},
         "target": {"shape": [BT, V], "dtype": dt, "init": t_init, "layout": _layout(rng, NAME)}}
    kw = {"reduction": red, "log_target": log_target}
    if rng.random() < 0.2:
        kw["eps"] = float(f"{10 ** rng.uniform(-12, -3):.3g}")
    return {"tensors": t, "kwargs": kw, "upstream": _upstream(rng, red != "none"), "seed": seed}


def example_spec():
    return {"tensors": {"input": {"shape": [4, 16], "dtype": "float32", "init": {"kind": "log_softmax"}},
                        "target": {"shape": [4, 16], "dtype": "float32", "init": {"kind": "softmax"}}},
            "kwargs": {"reduction": "batchmean", "log_target": False}, "upstream": {"kind": "ones"}, "seed": 0}


def _t(shape, dtype="float32"):
    return {"shape": shape, "dtype": dtype}


def default_cases():
    cs = []
    for red in ("none", "sum", "mean", "batchmean"):
        for lt in (False, True):
            cs.append({"tensors": {"input": _t([2, 3]), "target": _t([2, 3])},
                       "kwargs": {"reduction": red, "log_target": lt}})
    return cs
