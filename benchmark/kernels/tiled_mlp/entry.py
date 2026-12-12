"""Entry point under test. Same signature and outputs as reference.reference()."""

import os
from types import SimpleNamespace


def kernel(x, gate_weight, up_weight, down_weight, num_shards=None):
    from liger_kernel.transformers.tiled_mlp import LigerTiledSwiGLUMLP

    _cpu_interpreter_compat()
    I, H = gate_weight.shape
    mlp = LigerTiledSwiGLUMLP(SimpleNamespace(hidden_size=H, intermediate_size=I, hidden_act="silu"),
                              num_shards=num_shards)
    # The three projections use the caller's tensors themselves (not copies) as their weights, so gradients flow to
    # them: the freshly initialized nn.Parameter is removed and the tensor is set as a plain attribute, which
    # nn.Linear.forward reads as self.weight (the same mechanism torch.nn.utils.stateless uses).
    for lin, w in ((mlp.gate_proj, gate_weight), (mlp.up_proj, up_weight), (mlp.down_proj, down_weight)):
        del lin.weight
        lin.weight = w
    return mlp(x)


# ---------------------------------------------------------------------------------------------------------------------
# CPU interpreter compatibility (TRITON_INTERPRET=1 only; nothing happens on GPU). No Liger source is changed.
# Under the Triton CPU interpreter (triton 3.9) a Python-float kernel argument (the SwiGLU kernels' `gate_multiplier`)
# reaches the kernel as a plain float, so `gate_multiplier.to(tl.float32)` raises AttributeError; compiled Triton
# passes it as an fp32 scalar, and so does this patch.
# ---------------------------------------------------------------------------------------------------------------------
def _cpu_interpreter_compat():
    if os.environ.get("TRITON_INTERPRET", "0") != "1":
        return
    import numpy as np
    import triton.language as tl
    from triton.runtime import interpreter as interp

    if getattr(interp._implicit_cvt, "_float_shim", False):
        return
    orig = interp._implicit_cvt

    def _implicit_cvt(arg):
        if isinstance(arg, float):
            return tl.tensor(interp.TensorHandle(np.array([arg], dtype=np.float32), tl.float32), tl.float32)
        return orig(arg)

    _implicit_cvt._float_shim = True
    interp._implicit_cvt = _implicit_cvt
