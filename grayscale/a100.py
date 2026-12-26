import triton
import triton.language as tl
from task import input_t, output_t


@triton.jit
def _gray(x, out, n, FULL: tl.constexpr, K: tl.constexpr):
    pid = tl.program_id(0)
    per = tl.num_programs(0) // K
    base = ((pid % K) * per + pid // K) * 256
    if FULL:
        t = tl.arange(0, 32)
        start = base + (t // 32) * 256
        lane = (t % 32) * 4
        tl.inline_asm_elementwise("""{
        .shared .align 16 .b8 rgb[3072];
        .reg .u32 s, d, warp, lane;
        .reg .f32 v<12>, y<4>;
        .reg .pred tail, keep;
        .reg .b32 remaining, block;
        .reg .b64 read_policy, write_policy;
        mov.u32 remaining, %nctaid.x;
        mov.u32 block, %ctaid.x;
        sub.u32 remaining, remaining, block;
        setp.le.u32 tail, remaining, 28672;
        @tail createpolicy.fractional.L2::evict_first.b64 read_policy, 1.0;
        @!tail createpolicy.fractional.L2::evict_normal.b64 read_policy, 1.0;
        setp.lt.or.u32 keep, block, 12288, tail;
        @keep createpolicy.fractional.L2::evict_last.b64 write_policy, 1.0;
        @!keep createpolicy.fractional.L2::evict_normal.b64 write_policy, 1.0;
        mov.u32 s, rgb;
        mov.u32 lane, %laneid;
        mov.u32 warp, %tid.x;
        shr.u32 warp, warp, 5;
        mad.lo.u32 s, warp, 3072, s;
        mad.lo.u32 d, lane, 48, s;
        mad.lo.u32 s, lane, 16, s;
        cp.async.cg.shared.global.L2::cache_hint [s+0], [$1+0], 16, read_policy;
        cp.async.cg.shared.global.L2::cache_hint [s+512], [$1+512], 16, read_policy;
        cp.async.cg.shared.global.L2::cache_hint [s+1024], [$1+1024], 16, read_policy;
        cp.async.cg.shared.global.L2::cache_hint [s+1536], [$1+1536], 16, read_policy;
        cp.async.cg.shared.global.L2::cache_hint [s+2048], [$1+2048], 16, read_policy;
        cp.async.cg.shared.global.L2::cache_hint [s+2560], [$1+2560], 16, read_policy;
        cp.async.commit_group;
        cp.async.wait_group 0;
        bar.warp.sync 0xffffffff;
        ld.shared.v4.f32 {v0,v1,v2,v3}, [d+0];
        ld.shared.v4.f32 {v4,v5,v6,v7}, [d+16];
        ld.shared.v4.f32 {v8,v9,v10,v11}, [d+32];
        mul.rn.f32    y0, v0, 0f3e99096c;
        fma.rn.f32    y0, v1, 0f3f1645a2, y0;
        fma.rn.f32    y0, v2, 0f3de978d5, y0;
        mul.rn.f32    y1, v3, 0f3e99096c;
        fma.rn.f32    y1, v4, 0f3f1645a2, y1;
        fma.rn.f32    y1, v5, 0f3de978d5, y1;
        mul.rn.f32    y2, v6, 0f3e99096c;
        fma.rn.f32    y2, v7, 0f3f1645a2, y2;
        fma.rn.f32    y2, v8, 0f3de978d5, y2;
        mul.rn.f32    y3, v9, 0f3e99096c;
        fma.rn.f32    y3, v10, 0f3f1645a2, y3;
        fma.rn.f32    y3, v11, 0f3de978d5, y3;
        st.global.L2::cache_hint.v4.f32 [$2+0], {y0,y1,y2,y3}, write_policy;
        ld.shared.v4.f32 {v0,v1,v2,v3}, [d+1536];
        ld.shared.v4.f32 {v4,v5,v6,v7}, [d+1552];
        ld.shared.v4.f32 {v8,v9,v10,v11}, [d+1568];
        mul.rn.f32    y0, v0, 0f3e99096c;
        fma.rn.f32    y0, v1, 0f3f1645a2, y0;
        fma.rn.f32    y0, v2, 0f3de978d5, y0;
        mul.rn.f32    y1, v3, 0f3e99096c;
        fma.rn.f32    y1, v4, 0f3f1645a2, y1;
        fma.rn.f32    y1, v5, 0f3de978d5, y1;
        mul.rn.f32    y2, v6, 0f3e99096c;
        fma.rn.f32    y2, v7, 0f3f1645a2, y2;
        fma.rn.f32    y2, v8, 0f3de978d5, y2;
        mul.rn.f32    y3, v9, 0f3e99096c;
        fma.rn.f32    y3, v10, 0f3f1645a2, y3;
        fma.rn.f32    y3, v11, 0f3de978d5, y3;
        st.global.L2::cache_hint.v4.f32 [$2+512], {y0,y1,y2,y3}, write_policy;
        mov.u32 $0, lane;
        }""", constraints="=r,l,l", args=[x + start * 3 + lane, out + start + lane],
            dtype=tl.int32, is_pure=False, pack=1)
    else:
        i = base + tl.arange(0, 256)
        r = tl.load(x + 3 * i, i < n)
        g = tl.load(x + 3 * i + 1, i < n)
        b = tl.load(x + 3 * i + 2, i < n)
        tl.store(out + i, 0.2989 * r + 0.5870 * g + 0.1140 * b, i < n)


def custom_kernel(data: input_t) -> output_t:
    x, out = data
    n = out.numel()
    g = triton.cdiv(n, 256)
    _gray[(g,)](x, out, n, n % 256 == 0, 4 if g % 4 == 0 else 1, num_warps=1)
    return out
