"""Kernel `jsd` (benchmark/kernels/jsd): argument metadata, scope layouts and sampler over task.md's domain."""

from __future__ import annotations

from ..spaces import _labels, _layout, _logu, _logu_int, _upstream

NAME = "jsd"

ARGS = {"input": dict(differentiable=True, matrix=True), "target": dict(differentiable=False, matrix=True),
        "shift_labels": dict(differentiable=False, matrix=False, integer=True)}

# the Function makes its inputs contiguous, so every layout is in scope
SCOPE_LAYOUTS = ["contiguous", "transposed", "col_strided:2", "row_strided:2", "offset:3"]


def sample(rng, seed):
    BT, V = _logu_int(rng, 1, 64), _logu_int(rng, 1, 4096)
    dt = rng.choice(["float32", "bfloat16", "float16"])
    beta = rng.choices([0.0, 1.0, round(rng.uniform(0, 1), 3)], [15, 15, 70])[0]

    def dist():
        return {"kind": "log_softmax", "std": round(_logu(rng, 0.5, 40.0), 3)}

    t = {"input": {"shape": [BT, V], "dtype": dt, "init": dist(), "layout": _layout(rng, NAME)},
         "target": {"shape": [BT, V], "dtype": dt, "init": dist(), "layout": _layout(rng, NAME)}}
    kw = {"beta": beta}
    if rng.random() < 0.5:
        lab, ii = _labels(rng, BT, V, need_kept=False)
        t["shift_labels"] = lab
        kw["ignore_index"] = ii
    return {"tensors": t, "kwargs": kw, "upstream": _upstream(rng, True), "seed": seed}


def example_spec():
    return {"tensors": {"input": {"shape": [4, 16], "dtype": "float32", "init": {"kind": "log_softmax"}},
                        "target": {"shape": [4, 16], "dtype": "float32", "init": {"kind": "log_softmax"}}},
            "kwargs": {"beta": 0.5}, "upstream": {"kind": "ones"}, "seed": 0}


def _t(shape, dtype="float32"):
    return {"shape": shape, "dtype": dtype}


def _ints(vals):
    return {"shape": [len(vals)], "dtype": "int64", "init": {"kind": "values", "values": vals}}


def default_cases():
    cs = []
    for beta in (0.0, 1.0, 0.5):
        cs.append({"tensors": {"input": _t([2, 3]), "target": _t([2, 3])}, "kwargs": {"beta": beta}})
        cs.append({"tensors": {"input": _t([2, 3]), "target": _t([2, 3]), "shift_labels": _ints([0, -100])},
                   "kwargs": {"beta": beta, "ignore_index": -100}})
    return cs
