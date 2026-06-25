import torch, triton
import triton.language as tl

@triton.jit
def _softmax_kernel(out_ptr, in_ptr, in_stride, out_stride, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(in_ptr + row * in_stride + cols, mask=mask, other=-float("inf"))
    x = x - tl.max(x, axis=0)
    num = tl.exp(x)
    out = num / tl.sum(num, axis=0)
    tl.store(out_ptr + row * out_stride + cols, out, mask=mask)

def triton_softmax(x):
    n_rows, n_cols = x.shape
    y = torch.empty_like(x)
    _softmax_kernel[(n_rows,)](y, x, x.stride(0), y.stride(0), n_cols,
                               BLOCK_SIZE=triton.next_power_of_2(n_cols))
    return y

def main():
    assert torch.cuda.is_available(), "需要在 WSL 里有 CUDA"
    print("GPU:", torch.cuda.get_device_name(0))
    torch.manual_seed(0)
    print(f"{'n_cols':>7} | {'triton ms':>9} {'GB/s':>6} | {'torch ms':>9} {'GB/s':>6} | {'speedup':>7} | {'max_err':>8}")
    for n_cols in (256, 1024, 4096, 16384):
        x = torch.randn(4096, n_cols, device="cuda", dtype=torch.float32)
        max_err = (triton_softmax(x) - torch.softmax(x, dim=1)).abs().max().item()
        assert max_err < 1e-4, f"结果不一致 max_err={max_err}"
        t = triton.testing.do_bench(lambda: triton_softmax(x))
        r = triton.testing.do_bench(lambda: torch.softmax(x, dim=1))
        gbps = lambda ms: 2 * x.numel() * x.element_size() / (ms * 1e-3) / 1e9
        print(f"{n_cols:>7} | {t:>9.4f} {gbps(t):>6.0f} | {r:>9.4f} {gbps(r):>6.0f} | {r/t:>6.2f}x | {max_err:>8.1e}")
    print("\n注:softmax 访存受限,有效带宽越接近 4060 理论带宽(~272 GB/s)kernel 越优。")

if __name__ == "__main__":
    main()
