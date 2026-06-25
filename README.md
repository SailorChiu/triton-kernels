# triton-kernels

From-scratch GPU kernels written in [Triton](https://github.com/triton-lang/triton),
benchmarked honestly against PyTorch's own fused backends on consumer hardware
(RTX 4060 Laptop, 8 GB).

The goal isn't to beat NVIDIA's hand-tuned libraries — it's to **re-derive the two
kernels that dominate LLM inference latency** (softmax and attention) from the math up,
and use the benchmark numbers to reason about *why* each one is fast or slow:
memory-bound vs. compute-bound, O(N) vs. O(N²) memory, on-chip SRAM tiling, online softmax.

| kernel | what it demonstrates | headline result (RTX 4060 Laptop) |
|---|---|---|
| [`fused_softmax.py`](fused_softmax.py) | a memory-bound kernel; one-pass row softmax | parity with `torch.softmax`, ~210 GB/s effective bandwidth, max\|Δ\| ~1e-8 |
| [`flash_attention.py`](flash_attention.py) | online-softmax tiling → O(N) instead of O(N²) memory | **7.4× vs. naive attention**, **129× less peak memory**, parity with PyTorch SDPA (d=64) |

---

## 1. Fused softmax — reading a memory-bound kernel correctly

Softmax over a row is a streaming, memory-bound op: every element is read once and written
once, with almost no arithmetic in between. So the right success metric is **not "× speedup"**
— it's **how close the kernel gets to the card's memory bandwidth**. A correct memory-bound
kernel *ties* the vendor library; it can't beat it, because both are limited by the same DRAM.

```
 n_cols | triton ms   GB/s |  torch ms   GB/s | speedup |  max_err
    256 |    0.0532    158 |    0.0490    171 |   0.92x |  2.2e-08
   1024 |    0.1702    197 |    0.1643    204 |   0.97x |  7.5e-09
   4096 |    0.6479    207 |    0.6552    205 |   1.01x |  3.7e-09
  16384 |    2.5480    211 |    2.4658    218 |   0.97x |  9.3e-10
```

Reaches ~210 GB/s effective (read+write) at large widths — close to this card's practical
bandwidth ceiling — and matches `torch.softmax` to ~1e-8. **Parity here is the win, not a
shortfall.** To go faster you have to stop being memory-bound, i.e. *fuse* softmax into the
surrounding op so the scores never round-trip through DRAM. That motivates the next kernel.

## 2. FlashAttention (forward) — fusing softmax to kill the O(N²) memory

Standard attention materializes the full `N×N` score matrix in HBM, so peak memory grows
O(N²) and the scores get written and re-read just to run softmax. FlashAttention tiles the
sequence, streams blocks through on-chip SRAM, and keeps only an **O(N) running state per
query row** (running max `m`, denominator `l`, output accumulator). The trick that makes
tiling exact is the **online softmax**: when a later block reveals a larger max, the partial
result is rescaled by `exp(m_old - m_new)` instead of restarting. The `N×N` matrix is never
written out.

**head_dim = 64** (the LLM-typical case):

| seq_len | naive ms | SDPA ms | flash ms | flash vs naive | flash vs SDPA | naive mem MB | flash mem MB | mem saved |
|--------:|---------:|--------:|---------:|:--------------:|:-------------:|-------------:|-------------:|----------:|
|     512 |    0.209 |   0.072 |    0.059 |  3.56x | 1.22x |   17.8 |  1.0 |  17.0x |
|    1024 |    1.003 |   0.198 |    0.164 |  6.11x | 1.20x |   69.2 |  2.1 |  33.0x |
|    2048 |    4.895 |   0.647 |    0.630 |  7.77x | 1.03x |  272.6 |  4.2 |  65.0x |
|    4096 |   15.322 |   2.450 |    2.419 |  6.34x | 1.01x | 1082.1 |  8.4 | 129.0x |

- **vs. naive (same math, O(N²) memory):** up to **7.4–7.8× faster** and **129× less peak
  memory** at seq 4096 — the gap widens with sequence length, exactly as the O(N²)→O(N)
  argument predicts.
- **vs. PyTorch SDPA** (which dispatches to a hand-tuned FlashAttention backend): **parity
  at d=64** (0.95–1.22×). Matching the vendor kernel from scratch is the honest target here.
- Correctness: `max|Δ|` vs. SDPA stayed `< 1e-2` (fp16) at every size.

### Honest limitation: head_dim = 128

The kernel uses a fixed `BLOCK_M = BLOCK_N = 64`, tuned for d=64. At **d=128 it trails SDPA
by ~30–40%** (see [`reports/flash_attention_bench.md`](reports/flash_attention_bench.md)).
The memory win still holds (O(N) vs O(N²)), but to close the latency gap at d=128 you'd
autotune `BLOCK_M / num_stages / num_warps` per shape. That tuning is deliberately left out
to keep the online-softmax math readable — and because chasing one block config is the kind
of work an autotuner should own, not a hand-picked constant.

---

## Run it

```bash
# CUDA GPU required (developed under WSL2 on an RTX 4060 Laptop)
pip install -r requirements.txt

python fused_softmax.py        # prints the bandwidth table
python flash_attention.py      # prints + writes reports/flash_attention_bench.md
```

Tested with `torch 2.5.1+cu121`, `triton 3.1.0`. Both scripts assert correctness against
the PyTorch reference before timing, so a wrong kernel fails loudly instead of reporting a
fast-but-incorrect number.

## What I took away from this

- **The metric depends on the bottleneck.** A memory-bound kernel (softmax) is judged by
  bandwidth and should *tie* the vendor lib; a kernel that changes the memory complexity
  (FlashAttention) is judged by the speedup *and* the memory curve. Reporting "7× faster"
  without saying against what (naive, not SDPA) would be misleading — so both columns are shown.
- **Fusion is a memory-traffic argument, not a FLOP argument.** FlashAttention does the same
  math as naive attention; it wins by never letting the `N×N` scores touch DRAM.
- **Know where you lose, too.** The d=128 regression is in the README on purpose — it's the
  next thing I'd profile (Nsight Compute) and autotune.
