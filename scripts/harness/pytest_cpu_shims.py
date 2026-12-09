"""HARNESS-ONLY pytest plugin: minimal shims so Liger-Kernel's own test files can be collected and run on CPU
under TRITON_INTERPRET=1. It never touches library source; it only adds CUDA-only torch APIs that the *tests*
call at module level and that torch.cpu lacks. Every shim is listed in NOTES.md.

Load with:  python -m pytest -p pytest_cpu_shims ...   (scripts/harness on PYTHONPATH)
"""
import os
import types

import torch

_RAM = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")

if not hasattr(torch.cpu, "get_device_properties"):
    # test_*.py files do getattr(torch, infer_device()).get_device_properties(0).total_memory to pick shapes.
    torch.cpu.get_device_properties = lambda device=0: types.SimpleNamespace(
        name="cpu", total_memory=_RAM, major=0, minor=0, multi_processor_count=os.cpu_count())

if os.environ.get("KV_INTERP_BRIDGES") == "1" and os.environ.get("TRITON_INTERPRET") == "1":
    # The two interpreter bridges that benchmark/kernels/<k>/entry.py applies for kernels that need them (group_norm,
    # layer_norm, poly_norm, rms_norm, tiled_mlp), so Liger's own tests run under the same conditions as the
    # benchmark: Python-float kernel arguments become fp32 scalars (as in compiled Triton), and libdevice `rsqrt`
    # (a stub returning None under the interpreter) is `tl.math.rsqrt`. Set by scripts/harness/liger_tests_pairs.py.
    import numpy as np
    import triton
    import triton.language as tl
    from triton.runtime import interpreter as _interp

    @triton.jit
    def _interp_rsqrt(x):
        return tl.math.rsqrt(x)

    if not getattr(_interp._implicit_cvt, "_float_shim", False):
        _orig_cvt = _interp._implicit_cvt

        def _implicit_cvt(arg):
            if isinstance(arg, float):
                return tl.tensor(_interp.TensorHandle(np.array([arg], dtype=np.float32), tl.float32), tl.float32)
            return _orig_cvt(arg)

        _implicit_cvt._float_shim = True
        _interp._implicit_cvt = _implicit_cvt
    for _mod in ("triton.language.extra.libdevice", "triton.language.extra.cuda.libdevice"):
        try:
            __import__(_mod)
            import sys as _sys
            _sys.modules[_mod].rsqrt = _interp_rsqrt
        except Exception:
            pass
