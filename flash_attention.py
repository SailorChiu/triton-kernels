"""
FlashAttention-style fused attention kernel in Triton (forward, non-causal).

What it does, and why it saves memory
-------------------------------------
Standard attention computes  softmax(Q @ K^T / sqrt(d)) @ V.  The naive way
materializes the full N x N score matrix in HBM (global memory), so peak memory
is O(N^2). FlashAttention never writes that matrix out: it tiles the sequence
into blocks and streams them through the GPU's on-chip SRAM, keeping only an
O(N) running state per query row (running max `m`, running denominator `l`,
and the output accumulator `acc`). The trick that makes tiling correct is the
*online softmax*: when a new K/V block arrives we may discover a larger max, so
we rescale the partial result accumulated so far by exp(m_old - m_new) instead
of restarting. Across all blocks this reproduces the exact softmax while only
ever holding one (BLOCK_M x BLOCK_N) tile of scores in registers/SRAM -> O(N)
HBM instead of O(N^2). (Forward only here; the training-time backward recomputes
tiles instead of storing them, trading FLOPs for memory -- not needed for an
inference latency/memory demo.)

This is the classic Triton flash-attention forward; kept minimal (non-causal,
divisible shapes) so the online-softmax math stays readable.
"""

import math
import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _attn_fwd_kernel(
    Q, K, V, sm_scale, Out,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vn, stride_vk,
    stride_oz, stride_oh, stride_om, stride_ok,
    H, N_CTX,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_DMODEL: tl.constexpr,
):
    # one program handles a BLOCK_M tile of query rows for one (batch, head)
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    off_z = off_hz // H
    off_h = off_hz % H

    q_off = off_z * stride_qz + off_h * stride_qh
    k_off = off_z * stride_kz + off_h * stride_kh
    v_off = off_z * stride_vz + off_h * stride_vh

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_DMODEL)

    # Q tile stays resident the whole loop: (BLOCK_M, D)
    q_ptrs = Q + q_off + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk
    q = tl.load(q_ptrs)

    # online-softmax running state (O(BLOCK_M), i.e. O(N) overall)
    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)   # running row max
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)                 # running denominator
    acc = tl.zeros([BLOCK_M, BLOCK_DMODEL], dtype=tl.float32)   # running output

    for start_n in range(0, N_CTX, BLOCK_N):
        offs_n_curr = start_n + offs_n
        # load K^T tile (D, BLOCK_N) so tl.dot(q, k) = Q @ K^T -> (BLOCK_M, BLOCK_N)
        k_ptrs = K + k_off + offs_d[:, None] * stride_kk + offs_n_curr[None, :] * stride_kn
        k = tl.load(k_ptrs)
        qk = tl.dot(q, k) * sm_scale                            # scores tile, fp32, never leaves SRAM

        # --- online softmax update ---
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))              # new running max
        p = tl.exp(qk - m_ij[:, None])                          # unnormalized probs for this tile
        alpha = tl.exp(m_i - m_ij)                              # rescale factor for old state
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        # accumulate P @ V for this tile
        v_ptrs = V + v_off + offs_n_curr[:, None] * stride_vn + offs_d[None, :] * stride_vk
        v = tl.load(v_ptrs)                                     # (BLOCK_N, D)
        acc += tl.dot(p.to(tl.float16), v)
        m_i = m_ij

    acc = acc / l_i[:, None]                                    # finalize normalization once
    o_ptrs = (Out + off_z * stride_oz + off_h * stride_oh
              + offs_m[:, None] * stride_om + offs_d[None, :] * stride_ok)
    tl.store(o_ptrs, acc.to(tl.float16))


def flash_attention(q, k, v):
    """q,k,v: (Z, H, N, d) fp16 on cuda. Non-causal. Returns (Z, H, N, d)."""
    Z, H, N, d = q.shape
    assert q.dtype == torch.float16 and q.is_cuda
    BLOCK_M, BLOCK_N = 64, 64
    assert N % BLOCK_M == 0 and N % BLOCK_N == 0, "demo assumes divisible seq_len"
    # NOTE: fixed config tuned for d=64; d=128 trails SDPA here and would want
    # autotuned BLOCK_M / num_stages -- left out on purpose to keep the kernel readable.
    num_warps = 4
    sm_scale = 1.0 / math.sqrt(d)
    o = torch.empty_like(q)
    grid = (triton.cdiv(N, BLOCK_M), Z * H)
    _attn_fwd_kernel[grid](
        q, k, v, sm_scale, o,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        H, N,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_DMODEL=d,
        num_warps=num_warps, num_stages=2,
    )
    return o


def naive_attention(q, k, v):
    """Baseline to beat: explicitly materializes the N x N score matrix -> O(N^2) HBM."""
    sm_scale = 1.0 / math.sqrt(q.shape[-1])
    scores = torch.matmul(q, k.transpose(-2, -1)) * sm_scale     # (Z, H, N, N)
    attn = torch.softmax(scores, dim=-1)                         # (Z, H, N, N)
    return torch.matmul(attn, v)


def sdpa_attention(q, k, v):
    """Honest reference: PyTorch's own fused FlashAttention/efficient backend."""
    return F.scaled_dot_product_attention(q, k, v)


def peak_extra_mb(fn, *args):
    """Extra GPU memory (MB) allocated *during* fn, on top of already-resident inputs."""
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = fn(*args)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    del out
    return (peak - base) / 1e6


def main():
    assert torch.cuda.is_available(), "need CUDA (run inside WSL)"
    torch.manual_seed(0)
    dev = "cuda"
    BATCH, HEADS = 2, 8          # one fixed batch*heads group = 16
    ZH = BATCH * HEADS

    lines = []
    def out(s=""):
        print(s)
        lines.append(s)

    out(f"# FlashAttention-style Triton kernel — benchmark")
    out()
    out(f"GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__} | triton {triton.__version__}")
    out(f"dtype=fp16, non-causal, batch={BATCH} heads={HEADS} (batch*heads={ZH}), BLOCK_M=BLOCK_N=64")
    out()

    for d in (64, 128):
        out(f"## head_dim = {d}")
        out()
        out("| seq_len | naive ms | SDPA ms | flash ms | flash vs naive | flash vs SDPA | naive mem MB | flash mem MB | mem saved |")
        out("|--------:|---------:|--------:|---------:|:--------------:|:-------------:|-------------:|-------------:|----------:|")
        for N in (512, 1024, 2048, 4096):
            q = torch.randn(BATCH, HEADS, N, d, device=dev, dtype=torch.float16)
            k = torch.randn(BATCH, HEADS, N, d, device=dev, dtype=torch.float16)
            v = torch.randn(BATCH, HEADS, N, d, device=dev, dtype=torch.float16)

            # correctness vs SDPA (atol 1e-2 for fp16)
            ref = sdpa_attention(q, k, v)
            o_flash = flash_attention(q, k, v)
            o_naive = naive_attention(q, k, v)
            err_flash = (o_flash - ref).abs().max().item()
            err_naive = (o_naive - ref).abs().max().item()
            ok = torch.allclose(o_flash, ref, atol=1e-2, rtol=0)
            assert ok, f"flash mismatch at N={N}, d={d}: max_err={err_flash:.3e}"

            # latency
            t_naive = triton.testing.do_bench(lambda: naive_attention(q, k, v))
            t_sdpa = triton.testing.do_bench(lambda: sdpa_attention(q, k, v))
            t_flash = triton.testing.do_bench(lambda: flash_attention(q, k, v))

            # peak working memory
            m_naive = peak_extra_mb(naive_attention, q, k, v)
            m_flash = peak_extra_mb(flash_attention, q, k, v)

            out(f"| {N:>7} | {t_naive:>8.3f} | {t_sdpa:>7.3f} | {t_flash:>8.3f} "
                f"| {t_naive / t_flash:>12.2f}x | {t_sdpa / t_flash:>11.2f}x "
                f"| {m_naive:>12.1f} | {m_flash:>12.1f} | {m_naive / max(m_flash, 1e-9):>7.1f}x |")

            del q, k, v, ref, o_flash, o_naive
            torch.cuda.empty_cache()
        out()
        out(f"_correctness: flash vs SDPA max|Δ| stayed < 1e-2 (fp16) for all seq_len above._")
        out()

    out("Notes:")
    out("- **flash vs naive** is the headline: same math, but online-softmax tiling avoids the "
        "N×N score matrix, so the gap widens with seq_len (naive is O(N²) compute *and* memory).")
    out("- **flash vs SDPA**: SDPA already dispatches to a hand-tuned FlashAttention backend, so "
        "parity / slightly slower is the honest, expected result — this kernel is a from-scratch "
        "reimplementation, not a vendor-beater.")
    out("- **memory** is the hard win: naive peak ≈ O(N²) (materialized scores+probs), flash peak "
        "≈ O(N) (just the output + O(BLOCK) on-chip state).")

    report = os.path.expanduser("~/car-llm/reports/flash_attention_bench.md")
    with open(report, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n[saved] {report}")


if __name__ == "__main__":
    main()
