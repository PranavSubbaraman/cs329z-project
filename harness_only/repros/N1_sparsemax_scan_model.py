"""HARNESS-ONLY model of the sparsemax forward (1baabcf8 .. main 48edc700) on GPU, for N1_sparsemax_masked_row.

The Triton interpreter evaluates tl.cumsum with np.cumsum (sequential float32), but a GPU uses Triton's parallel scan,
which rounds differently. This replays the kernel in numpy float32 with the scan order Triton lowers tl.cumsum to
(lib/Conversion/TritonGPUToLLVM/ScanOpToLLVM.cpp), for the 1-D blocked layout the kernel gets
(sizePerThread=[1], threadsPerWarp=[32 | 64 on AMD], warpsPerCTA=[num_warps from calculate_settings]):
  1. Hillis-Steele inclusive scan across the lanes of each warp (shfl_up by 1, 2, 4, 8, 16);
  2. the warp totals (last lane) folded left in order (chunk 0 warps 0..W-1, chunk 1 warps 0..W-1, ...), and
     element = (fold of all earlier warp totals) + (its within-warp inclusive prefix).
Checked against Triton 3.9's LLVM IR for sm_80 at 65536 columns (BLOCK_SIZE 65536, 32 warps): 385 shfl.sync.up,
2047 shared-memory loads, and one dependent chain of 2046 fadds over the warp totals, none with fast-math flags.
Not modelled: the approximate division (div.full.f32) in t_vec and the reduction order of the support sum, both
far below the effect measured here. --scan seq reproduces the interpreter (its outputs match the interpreter's on
every failing case we ran), and shift=False models the kernel before #1545.

Run:  .venv/bin/python harness_only/repros/N1_sparsemax_scan_model.py
"""
import numpy as np

f32 = np.float32
def calc_settings(n, warp=32, hip=False):
    bs = 1 << (n - 1).bit_length()
    nw = 4
    if bs >= 32768:
        nw = 16 if hip else 32
    elif bs >= 8192:
        nw = 16
    elif bs >= 2048:
        nw = 8
    return bs, nw


def scan_gpu(v, nw, L=32):
    bs = v.size
    L = min(L, bs)              # lanes / warps holding unique data along the axis (the rest replicate)
    nw = max(1, min(nw, bs // L))
    R = bs // (nw * L)
    assert R * nw * L == bs, (bs, nw, L)
    a = v.reshape(R, nw, L).astype(f32).copy()
    i = 1
    while i <= L // 2:
        new = a.copy()
        new[:, :, i:] = (a[:, :, :-i] + a[:, :, i:]).astype(f32)
        a = new
        i <<= 1
    tot = a[:, :, L - 1].copy()
    out = a.copy()
    acc = None
    for r in range(R):
        masked = acc  # None only for chunk 0
        run = acc
        prefix = [None] * nw
        for w in range(nw):
            prefix[w] = run
            run = tot[r, w] if run is None else f32(run + tot[r, w])
        acc = run
        for w in range(nw):
            if prefix[w] is not None:
                out[r, w, :] = (f32(prefix[w]) + a[r, w, :]).astype(f32)
    return out.reshape(-1)


def scan_seq(v):
    return np.cumsum(v.astype(f32), dtype=f32)


def liger_fwd(x, scan="gpu", hip=False, shift=True):
    """x: float32 row (values as the kernel sees them after .to(float32))."""
    n = x.size
    L = 64 if hip else 32
    bs, nw = calc_settings(n, hip=hip)
    z = np.full(bs, -np.inf, dtype=f32)
    z[:n] = np.sort(x.astype(f32))[::-1]
    mask = np.arange(bs) < n
    zmax = (z[0] if np.isfinite(z[0]) else f32(0)) if shift else f32(0)  # shift=False: pre-#1545
    z = (z - zmax).astype(f32)
    zv = np.where(mask, z, f32(0)).astype(f32)
    cssv = scan_gpu(zv, nw, L) if scan == "gpu" else scan_seq(zv)
    r = (np.arange(bs) + 1).astype(f32)
    t = ((cssv - f32(1)) / r).astype(f32)
    support = (z > t) & mask
    k = f32(max(int(support.sum()), 1))
    s = np.sum(np.where(support, z, f32(0)).astype(np.float64))  # reduction order: exact-ish; not the cause
    tau = f32((f32(s) - f32(1)) / k)
    y = np.maximum((x.astype(f32) - zmax).astype(f32) - tau, f32(0)).astype(f32)
    return y, int(support.sum()), cssv[:n], t[:n], z[:n]


def sparsemax64(z):
    z = np.asarray(z, dtype=np.float64)
    zs = np.sort(z)[::-1]
    css = np.cumsum(zs)
    j = np.arange(1, len(z) + 1)
    k = j[1.0 + j * zs > css].max()
    tau = (css[k - 1] - 1.0) / k
    return np.maximum(z - tau, 0.0), tau, int(k)


def main():
    n = 65536
    print("Issue cases (float32; exact output is 1 at the first entry):")
    for name, row in [("[1.5] + 65535 x -1e4", [1.5] + [-1e4] * (n - 1)), ("[0.75] + 65535 x -1e4", [0.75] + [-1e4] * (n - 1)),
                      ("[30000] + 10824 x 0", [30000.0] + [0.0] * 10824)]:
        x = np.asarray(row, dtype=f32)
        cells = []
        for lab, kw in [("interpreter", dict(scan="seq")), ("NVIDIA", dict(scan="gpu")), ("AMD", dict(scan="gpu", hip=True)),
                        ("NVIDIA pre-#1545", dict(scan="gpu", shift=False))]:
            y, *_ = liger_fwd(x, **kw)
            cells.append(f"{lab}: sum={float(y.astype(np.float64).sum()):.6g}")
        print(f"  {name:24s} " + " | ".join(cells))
    rng = np.random.default_rng(1)
    print(f"\nRows of {n} with m unmasked randn entries, rest = fill: % of 100 rows wrong (max |y - y_ref| > 1e-3)")
    print("  fill    m   NVIDIA  NVIDIA pre-#1545  AMD  interpreter  interpreter pre-#1545")
    for fill in [-1e3, -1e4]:
        for m in [1, 2, 16, 64]:
            cnt = dict(nv=0, nvpre=0, amd=0, seq=0, seqpre=0)
            for _ in range(100):
                x = np.full(n, fill, dtype=f32)
                x[:m] = rng.standard_normal(m).astype(f32)
                p, *_ = sparsemax64(x.astype(np.float64))
                for key, kw in [("nv", dict(scan="gpu")), ("nvpre", dict(scan="gpu", shift=False)), ("amd", dict(scan="gpu", hip=True)),
                                ("seq", dict(scan="seq")), ("seqpre", dict(scan="seq", shift=False))]:
                    y, *_ = liger_fwd(x, **kw)
                    cnt[key] += float(np.abs(y.astype(np.float64) - p).max()) > 1e-3
            print(f"  {fill:<7.0e} {m:<3d} {cnt['nv']:>5d}%  {cnt['nvpre']:>15d}%  {cnt['amd']:>3d}%  {cnt['seq']:>10d}%  {cnt['seqpre']:>20d}%")


if __name__ == "__main__":
    main()
