<!-- DRAFT, NOT FILED (2026-12-08). Evidence: harness_only/repros/N1_sparsemax_masked_row.py (in-tree repro),
     harness_only/repros/N1_sparsemax_scan_model.py (GPU scan-order model). Searched open and closed issues/PRs for
     "sparsemax" (+ cumsum, precision, numerical, sum, mask, inf, nan): nothing reports this. -->

**Title:** sparsemax: forward output sums to ~|mask value| on long rows with one unmasked entry (fp32 prefix-sum error after #1545)

### Summary

Since #1545, `_sparsemax_forward_kernel` subtracts the row max before the fp32 prefix sum. Take a long row with one unmasked entry, where every other entry holds the same large negative mask value. The shift turns that round mask value into a non-round constant, and the prefix sum then gathers rounding error along the row. Far enough down the row, masked positions start to pass the support test `z_sorted > (cssv - 1) / r`. `k = tl.sum(support)` counts them, so `tau` is wrong and the output sums to about |mask value| instead of 1. Row 0 of causal sparsemax attention over a long context has exactly this shape.

### Reproduction

main @ 48edc70 (`src/liger_kernel/ops/sparsemax.py` is unchanged since #1609)

```python
import torch
from liger_kernel.transformers.functional import liger_sparsemax

n = 65536
x = torch.full((1, n), -1e4, device="cuda")   # e.g. a causal mask filled with -1e4
x[0, 0] = 1.5                                  # the one unmasked score
y = liger_sparsemax(x, dim=-1)
print(y[0, 0].item(), y.sum().item())          # expected 1.0 1.0
```

Expected: `y[0, 0] == 1` and every other entry 0, because the gap to the next entry (10001.5) is more than 1. Actual: `y[0, 0] ≈ 10001` and `y.sum() ≈ 10001`. The next section says where I ran it.

### What I ran, and what I couldn't

I don't have a GPU.

- **Triton interpreter** (`TRITON_INTERPRET=1`, Triton 3.9.0, torch 2.15.0): the snippet returns `y[0, 0] = 10001.22`. The interpreter evaluates `tl.cumsum` sequentially, so it fails on many more rows than a GPU would. For example, `[30000] + [0] * 10824` returns 15000.5. A -1e4 mask with 2 to 16 unmasked entries at 65536 columns fails too.
- **GPU evaluation order (modelled, not run):** I replayed the kernel in numpy float32 with the scan order Triton generates for this `tl.cumsum`: a warp shuffle scan, then a sequential fold of the 2048 warp totals. I checked that order against the LLVM IR Triton 3.9 emits for sm_80 at 65536 columns (BLOCK_SIZE 65536, 32 warps).
  - The snippet gives `y[0, 0] ≈ 10001` under that order, and `x[0, 0] = 0.75` gives 9918.
  - Over 100 rows of 65536 columns with one unmasked `randn` entry, 15% fail with a -1e4 fill and 25% with a -1e3 fill.
  - Rows with 2 or more unmasked entries did not fail, and neither did the AMD order (64 lanes, 16 warps).

  Could someone confirm on hardware?

### Where it comes from

`src/liger_kernel/ops/sparsemax.py` on main:

```python
z_sorted_block = z_sorted_block - z_max      # L42, added by #1545
z_valid = tl.where(mask, z_sorted_block, 0.0)
cssv = tl.cumsum(z_valid, 0)                 # L45, fp32
...
support = (z_sorted_block > t_vec) & mask    # L50
k_int = tl.sum(support.to(tl.int32), 0)      # L52: counts every passing position, not just the leading run
```

With one unmasked entry and fill `c`, the sorted shifted row is `[0, c', c', ...]`, where `c' = c - z_max`. At position j the test is `c' > (c'(j-1) - 1)/j`, which is equivalent to `c' > -1`. It is false, but only by `(|c'| - 1)/j`. That margin shrinks as j grows, while the rounding error in `cssv` grows.

Before #1545 the prefix sum ran on the unshifted row. A round fill such as -1e4 kept the partial sums close to round numbers, so the error did not grow along the row: 0 of 100 such rows fail before #1545 in either evaluation order. The shift makes `c'` non-round. Adding the same non-round value thousands of times tends to round the same way each time, so the error grows linearly rather than as a random walk.

Commit 864fe14, just before #1545, returns the exact output on every row above. But it fails #1545's own example (bf16 `full(16, 9.437e7)`), so the shift itself is needed.

### Possible fixes

1. Keep only the leading run of the support. In exact arithmetic the support is a prefix of the sorted row, so the count then ignores rounding error far down the row:

   ```python
   support = (z_sorted_block > t_vec) & mask
   first_out = tl.min(tl.where(support, BLOCK_SIZE, offs), 0)
   support = (offs < first_out) & mask
   ```

   In the interpreter this fixes every failing row I have, and it also fixes the rows above under the GPU-order model. #1545's examples still give exactly `1/n`. `test/transformers/test_sparsemax.py` still passes (13 passed, 1 skipped, interpreter).
2. #1720 (open) removes the sort and the prefix sum. Its head (5a67948) returns the exact output on all of these rows in the interpreter. If it lands, a test with a long row that has one unmasked entry would keep this from coming back.

Related:
- #1545 introduced the shift.
- #1609 is the last change to this file.
- #1720 also fixes the separate `finfo.min` mask overflow to inf, which predates #1545.

Found with randomized differential testing against a float64 sparsemax.
