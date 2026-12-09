"""Entry point under test. Same signature and outputs as reference.reference()."""

import os

import triton
import triton.language as tl


def kernel(X, W, eps=1e-6, offset=0.0, casting_mode="llama", in_place=True):
    import liger_kernel.ops.rms_norm as op
    from liger_kernel.transformers.functional import liger_rms_norm

    _cpu_interpreter_compat(op)
    return liger_rms_norm(X, W, eps, offset=offset, casting_mode=casting_mode, in_place=in_place)


# ---------------------------------------------------------------------------------------------------------------------
# CPU interpreter compatibility (TRITON_INTERPRET=1 only; nothing happens on GPU). No Liger source is changed.
# The Triton CPU interpreter (triton 3.9) differs from compiled Triton in two ways that stop this op from running:
#   1. a Python-float kernel argument (`eps`, `offset`) reaches the kernel as a plain float, so `eps.to(...)` raises
#      AttributeError; compiled Triton passes it as an fp32 scalar, and so does this patch;
#   2. `triton.language.extra.libdevice.rsqrt` is a stub whose body returns None under the interpreter; the op
#      module's `rsqrt` is pointed at `tl.math.rsqrt`, which the interpreter implements (1/sqrt in the argument dtype).
# ---------------------------------------------------------------------------------------------------------------------
@triton.jit
def _interp_rsqrt(x):
    return tl.math.rsqrt(x)


def _cpu_interpreter_compat(op_module):
    if os.environ.get("TRITON_INTERPRET", "0") != "1" or getattr(op_module, "_kv_interp_compat", False):
        return
    import numpy as np
    from triton.runtime import interpreter as interp

    if not getattr(interp._implicit_cvt, "_float_shim", False):
        orig = interp._implicit_cvt

        def _implicit_cvt(arg):
            if isinstance(arg, float):
                return tl.tensor(interp.TensorHandle(np.array([arg], dtype=np.float32), tl.float32), tl.float32)
            return orig(arg)

        _implicit_cvt._float_shim = True
        interp._implicit_cvt = _implicit_cvt
    op_module.rsqrt = _interp_rsqrt
    op_module._kv_interp_compat = True
