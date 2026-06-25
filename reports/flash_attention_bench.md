# FlashAttention-style Triton kernel — benchmark

GPU: NVIDIA GeForce RTX 4060 Laptop GPU | torch 2.5.1+cu121 | triton 3.1.0
dtype=fp16, non-causal, batch=2 heads=8 (batch*heads=16), BLOCK_M=BLOCK_N=64

## head_dim = 64

| seq_len | naive ms | SDPA ms | flash ms | flash vs naive | flash vs SDPA | naive mem MB | flash mem MB | mem saved |
|--------:|---------:|--------:|---------:|:--------------:|:-------------:|-------------:|-------------:|----------:|
|     512 |    0.209 |   0.072 |    0.059 |         3.56x |        1.22x |         17.8 |          1.0 |    17.0x |
|    1024 |    1.003 |   0.198 |    0.164 |         6.11x |        1.20x |         69.2 |          2.1 |    33.0x |
|    2048 |    4.895 |   0.647 |    0.630 |         7.77x |        1.03x |        272.6 |          4.2 |    65.0x |
|    4096 |   15.322 |   2.450 |    2.419 |         6.34x |        1.01x |       1082.1 |          8.4 |   129.0x |

_correctness: flash vs SDPA max|Δ| stayed < 1e-2 (fp16) for all seq_len above._

## head_dim = 128

| seq_len | naive ms | SDPA ms | flash ms | flash vs naive | flash vs SDPA | naive mem MB | flash mem MB | mem saved |
|--------:|---------:|--------:|---------:|:--------------:|:-------------:|-------------:|-------------:|----------:|
|     512 |    0.215 |   0.104 |    0.178 |         1.20x |        0.59x |         18.9 |          2.1 |     9.0x |
|    1024 |    1.036 |   0.338 |    0.493 |         2.10x |        0.69x |         71.3 |          4.2 |    17.0x |
|    2048 |    5.052 |   1.221 |    1.890 |         2.67x |        0.65x |        276.8 |          8.4 |    33.0x |
|    4096 |   15.952 |   4.852 |    7.257 |         2.20x |        0.67x |       1090.5 |         16.8 |    65.0x |

_correctness: flash vs SDPA max|Δ| stayed < 1e-2 (fp16) for all seq_len above._

Notes:
- **flash vs naive** is the headline: same math, but online-softmax tiling avoids the N×N score matrix, so the gap widens with seq_len (naive is O(N²) compute *and* memory).
- **flash vs SDPA**: SDPA already dispatches to a hand-tuned FlashAttention backend, so parity / slightly slower is the honest, expected result — this kernel is a from-scratch reimplementation, not a vendor-beater.
- **memory** is the hard win: naive peak ≈ O(N²) (materialized scores+probs), flash peak ≈ O(N) (just the output + O(BLOCK) on-chip state).
