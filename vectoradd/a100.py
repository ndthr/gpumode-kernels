import triton
import triton.language as tl
from task import input_t, output_t


@triton.jit
def _add(a, b, c, n, cut, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    per = tl.num_programs(0) // K
    t = (pid % K) * per + pid // K
    i = t * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    if pid >= cut:
        x = tl.load(a + i, mask=m, eviction_policy="evict_first")
        y = tl.load(b + i, mask=m, eviction_policy="evict_first")
        tl.store(c + i, x + y, mask=m, eviction_policy="evict_last")
    else:
        tl.store(c + i, tl.load(a + i, mask=m) + tl.load(b + i, mask=m), mask=m)


def custom_kernel(data: input_t) -> output_t:
    a, b, c = data
    n = c.numel()
    g = triton.cdiv(n, 2048)
    k = 4 if g % 4 == 0 else 1
    _add[(g,)](a, b, c, n, g - (24 << 20) // (2048 * 2), k, BLOCK=2048, num_warps=2)
    return c
