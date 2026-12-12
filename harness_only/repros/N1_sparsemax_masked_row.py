"""HARNESS-ONLY repro for N1_sparsemax_masked_row: a possible new bug in Liger-Kernel's sparsemax forward
(src/liger_kernel/ops/sparsemax.py, present from #1545 / 1baabcf8 through main at 48edc700; not reported upstream
as of 2026-12-08; draft issue in harness_only/issues/DRAFT_sparsemax_masked_row.md).

Bug: after #1545 the forward kernel subtracts the row max before the float32 prefix sum
(`z_sorted_block = z_sorted_block - z_max`, then `cssv = tl.cumsum(z_valid, 0)`), and it counts every sorted position
that passes `z_sorted > (cssv - 1) / r` as support (`k_int = tl.sum(support)`), not just the leading run. When a long
row holds one large entry and the rest are equal (a round mask fill such as -1e4, which the shift turns into a
non-round constant), the rounding error of the prefix sum grows along the row until positions far down the row pass
the test. k is then wrong, so tau is wrong, and the output sums to about |fill| instead of 1.

How much rounding error builds up depends on how tl.cumsum is evaluated:
  * TRITON_INTERPRET=1 (np.cumsum, sequential): fails widely, e.g. [30000] + 10824 zeros, or a -1e4 mask with
    1-16 unmasked entries at 65536 columns.
  * NVIDIA GPU (Triton's scan: warp shuffles, then a sequential fold of up to 2047 warp totals): not run on hardware.
    Under that evaluation order (N1_sparsemax_scan_model.py, checked against the LLVM IR Triton 3.9 emits for sm_80),
    cases "mask_v1.5" and "mask_v0.75" fail and "zeros_30000" passes; rows with 2+ unmasked entries pass.

Cases (float32, one row each), checked against an independent float64 sort-based sparsemax:
  mask_v1.5    [1.5]   + 65535 x -1e4   (row 0 of causal sparsemax attention over 65536 keys, -1e4 mask fill)
  mask_v0.75   [0.75]  + 65535 x -1e4
  zeros_30000  [30000] + 10824 x 0      (smallest n for this pattern under the interpreter)
The exact output of every case is 1 at the first entry and 0 elsewhere. Pass/fail: max |y - y_ref| > 1e-3.

Prints exactly one JSON line. Exit code 1 = the bug manifests in at least one case, 0 = it does not, 2 = error.
Run:  scripts/harness/in_tree.sh <sha-prefix> .venv/bin/python harness_only/repros/N1_sparsemax_masked_row.py
"""
import json
import os
import sys

PAIR_ID = "N1_sparsemax_masked_row"
THRESHOLD = 1e-3


def sparsemax64(z):
    """Independent float64 sparsemax (sort-based; Martins & Astudillo 2016, Alg. 1)."""
    import numpy as np

    z = np.asarray(z, dtype=np.float64)
    zs = np.sort(z)[::-1]
    css = np.cumsum(zs)
    j = np.arange(1, z.size + 1)
    k = j[1.0 + j * zs > css].max()
    tau = (css[k - 1] - 1.0) / k
    return np.maximum(z - tau, 0.0)


def main():
    import numpy as np
    import torch

    from liger_kernel.transformers.functional import liger_sparsemax

    device = "cuda" if torch.cuda.is_available() else "cpu"
    interp = os.environ.get("TRITON_INTERPRET", "0") == "1"
    backend = "triton-interpreter" if interp or device == "cpu" else torch.cuda.get_device_name(0)
    cases = {
        "mask_v1.5": [1.5] + [-1e4] * 65535,
        "mask_v0.75": [0.75] + [-1e4] * 65535,
        "zeros_30000": [30000.0] + [0.0] * 10824,
    }
    out = {}
    for name, row in cases.items():
        x = torch.tensor(row, dtype=torch.float32, device=device).reshape(1, -1)
        y = liger_sparsemax(x, dim=-1).double().cpu().numpy().reshape(-1)
        ref = sparsemax64(x.double().cpu().numpy().reshape(-1))
        err = float(np.abs(y - ref).max())
        out[name] = {"n": len(row), "y0": float(y[0]), "sum": float(y.sum()), "max_abs_err": err,
                     "manifests": bool(not np.isfinite(err) or err > THRESHOLD)}
    manifests = any(c["manifests"] for c in out.values())
    print(json.dumps({"pair": PAIR_ID, "backend": backend, "tree": os.environ.get("LIGER_TREE"),
                      "manifests": manifests, "cases": out}))
    return 1 if manifests else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"pair": PAIR_ID, "error": f"{type(e).__name__}: {e}"}))
        sys.exit(2)
