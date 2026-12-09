"""Kernel `rms_norm` (Liger-Kernel LigerRMSNormFunction): argument metadata, example spec, sampler, symbolic cases.

The sampler draws from the in-scope domain of benchmark/kernels/rms_norm/task.md with the same generic distributions
as the other kernels: log-uniform sizes (rows and hidden size, within the documented element budget), mixed dtypes,
casting modes, offsets, layouts and upstream gradients. Inputs are Gaussian activations with a log-uniform scale and,
half of the time, a non-zero mean of up to 4 standard deviations (the same activation distribution as `layer_norm`).
"""

from __future__ import annotations

import random

from oracle.spaces import _layout, _logu, _logu_int, _upstream

NAME = "rms_norm"

ARGS = {
    "X": dict(differentiable=True, matrix=True),
    "W": dict(differentiable=True, matrix=False),
}

SCOPE_LAYOUTS = ["contiguous", "transposed", "col_strided:2", "row_strided:2", "offset:3"]

MAX_ELEMENTS = 65536  # BT * H budget for the CPU interpreter (task.md)


def _activation(rng: random.Random) -> dict:
    std = round(_logu(rng, 0.1, 10.0), 3)
    mean = 0.0 if rng.random() < 0.5 else round(rng.uniform(-4.0, 4.0) * std, 3)
    return {"kind": "randn", "mean": mean, "std": std}


def sample(rng: random.Random, seed: int) -> dict:
    BT = _logu_int(rng, 1, MAX_ELEMENTS)
    H = _logu_int(rng, 1, max(1, min(4096, MAX_ELEMENTS // BT)))
    dt = rng.choice(["float32", "float16"])
    modes = ["llama", "gemma"] + (["none"] if dt == "float32" else [])
    grad_mode = rng.choices(["all", "frozen_weight", "frozen_input"], [8, 1, 1])[0]
    t = {"X": {"shape": [BT, H], "dtype": dt, "init": _activation(rng), "layout": _layout(rng, NAME),
               "requires_grad": grad_mode != "frozen_input"},
         "W": {"shape": [H], "dtype": dt, "init": {"kind": "randn", "mean": 1.0, "std": 0.5},
               "layout": _layout(rng, NAME, matrix=False), "requires_grad": grad_mode != "frozen_weight"}}
    kw = {"eps": float(f"{10 ** rng.uniform(-6, -3):.3g}"),
          "offset": rng.choice([0.0, 1.0, round(rng.uniform(-1.0, 1.0), 3)]),
          "casting_mode": rng.choice(modes),
          "in_place": rng.random() < 0.5}
    return {"tensors": t, "kwargs": kw, "upstream": _upstream(rng, False), "seed": seed}


def example_spec() -> dict:
    return {"tensors": {"X": {"shape": [4, 16], "dtype": "float32"},
                        "W": {"shape": [16], "dtype": "float32", "init": {"kind": "randn", "mean": 1.0, "std": 0.5}}},
            "kwargs": {"eps": 1e-6, "offset": 0.0, "casting_mode": "llama", "in_place": True}}


def _t(shape, dtype="float32"):
    return {"shape": shape, "dtype": dtype}


def default_cases() -> list[dict]:
    cs = []
    for mode in ("llama", "gemma"):
        cs.append({"tensors": {"X": _t([2, 3]), "W": _t([3])},
                   "kwargs": {"eps": 1e-6, "offset": 0.0, "casting_mode": mode, "in_place": True}})
        cs.append({"tensors": {"X": _t([3, 2]), "W": _t([2])},
                   "kwargs": {"eps": 1e-5, "offset": 1.0, "casting_mode": mode, "in_place": False}})
    return cs
