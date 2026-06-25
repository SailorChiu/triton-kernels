# Fused softmax (Triton) — benchmark

GPU: NVIDIA GeForce RTX 4060 Laptop GPU | torch 2.5.1+cu121 | triton 3.1.0
input: (4096, n_cols) fp32, row-wise softmax. GB/s counts read+write traffic.

| n_cols | triton ms | triton GB/s | torch ms | torch GB/s | speedup | max_err |
|-------:|----------:|------------:|---------:|-----------:|:-------:|--------:|
|    256 |    0.0532 |         158 |   0.0490 |        171 |  0.92x  | 2.2e-08 |
|   1024 |    0.1702 |         197 |   0.1643 |        204 |  0.97x  | 7.5e-09 |
|   4096 |    0.6479 |         207 |   0.6552 |        205 |  1.01x  | 3.7e-09 |
|  16384 |    2.5480 |         211 |   2.4658 |        218 |  0.97x  | 9.3e-10 |

Notes:
- Softmax is **memory-bound**: every element is read once and written once with little
  arithmetic in between. The success metric is achieved bandwidth, not "× speedup".
- The kernel reaches ~210 GB/s effective at large widths — close to the card's practical
  bandwidth ceiling — and ties `torch.softmax` (0.92–1.01×). Parity is the expected ceiling
  for a memory-bound op; both implementations are limited by the same DRAM.
- Correctness: max|Δ| vs. `torch.softmax` stays ~1e-8 across all widths.
- To go faster you must stop being memory-bound — i.e. *fuse* softmax into the surrounding
  op so scores never round-trip through DRAM. That is exactly what `flash_attention.py` does.
