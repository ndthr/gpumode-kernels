import triton
import triton.language as tl
from triton.experimental import gluon
import triton.experimental.gluon.language as gl

@triton.jit
def _masked(a, b, c, n):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    m = i < n
    tl.store(c + i, tl.load(a + i, m) + tl.load(b + i, m), m)

@gluon.jit
def _add(a, b, c):
    p = gl.program_id(0)
    L: gl.constexpr = gl.BlockedLayout([8], [32], [4], [0], [[2], [4], [8], [1]])
    j = gl.arange(0, 32768, layout=L)
    i = p // 2 * 65536 + (j // 4096 * 2 + p % 2) * 4096 + j % 4096
    if p >= 7680:
        x = gl.load(a + i, eviction_policy="evict_first")
        y = gl.load(b + i, eviction_policy="evict_first")
        gl.store(c + i, x + y, eviction_policy="evict_last")
    else:
        gl.store(c + i, gl.load(a + i) + gl.load(b + i))

def custom_kernel(data):
    a, b, c = data
    n = c.numel()
    if n == 268435456:
        _add[(8192,)](a, b, c, num_warps=4, num_ctas=16)
    else:
        _masked[(triton.cdiv(n, 1024),)](a, b, c, n)
    return c
