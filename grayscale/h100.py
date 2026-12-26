import triton
import triton.language as tl


@triton.jit
def _gray(x, y, cut):
    pid = tl.program_id(0)
    tl.inline_asm_elementwise(
        """{
        .shared .align 128 .b8 tile[24576];
        .shared .align 8 .b64 ready;
        .reg .pred leader, tail, done;
        .reg .b32 t, sm, mb, pos;
        .reg .b64 outp, pol;
        .reg .f32 a<12>, v<4>;
        mov.u32 t, %tid.x;
        mov.u32 sm, tile;
        setp.ge.s32 tail, $3, $4;
        setp.eq.u32 leader, t, 0;
        @!leader bra publish;
        mov.u32 mb, ready;
        mbarrier.init.shared::cta.b64 [mb], 1;
        fence.proxy.async.shared::cta;
        mbarrier.arrive.expect_tx.shared::cta.b64 _, [mb], 24576;
        @tail createpolicy.fractional.L2::evict_first.b64 pol, 1.0;
        @!tail createpolicy.fractional.L2::evict_normal.b64 pol, 1.0;
        cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [sm], [$1], 24576, [mb], pol;
    wait_tile:
        mbarrier.try_wait.parity.shared::cta.b64 done, [mb], 0;
        @!done bra wait_tile;
    publish:
        bar.sync 0;
        mad.lo.u32 pos, t, 48, sm;
        ld.shared.v4.f32 {a0,a1,a2,a3}, [pos];
        ld.shared.v4.f32 {a4,a5,a6,a7}, [pos+16];
        ld.shared.v4.f32 {a8,a9,a10,a11}, [pos+32];
        mul.rn.f32 v0, a1, 0f3f1645a2;
        fma.rn.f32 v0, a0, 0f3e99096c, v0;
        fma.rn.f32 v0, a2, 0f3de978d5, v0;
        mul.rn.f32 v1, a4, 0f3f1645a2;
        fma.rn.f32 v1, a3, 0f3e99096c, v1;
        fma.rn.f32 v1, a5, 0f3de978d5, v1;
        mul.rn.f32 v2, a7, 0f3f1645a2;
        fma.rn.f32 v2, a6, 0f3e99096c, v2;
        fma.rn.f32 v2, a8, 0f3de978d5, v2;
        mul.rn.f32 v3, a10, 0f3f1645a2;
        fma.rn.f32 v3, a9, 0f3e99096c, v3;
        fma.rn.f32 v3, a11, 0f3de978d5, v3;
        mad.wide.u32 outp, t, 16, $2;
        @!tail st.global.v4.f32 [outp], {v0,v1,v2,v3};
        @tail createpolicy.fractional.L2::evict_last.b64 pol, 1.0;
        @tail st.global.L2::cache_hint.v4.f32 [outp], {v0,v1,v2,v3}, pol;
        mov.u32 $0, 0;
        }""",
        constraints="=r,l,l,r,r", args=[x + pid * 6144, y + pid * 2048, pid, cut],
        dtype=tl.int32, is_pure=False, pack=1,
    )


def custom_kernel(data):
    x, y = data
    blocks, rem = divmod(y.numel(), 2048)
    if rem or not (x.is_contiguous() and y.is_contiguous()) or (x.data_ptr() | y.data_ptr()) & 15:
        return y.copy_((x * x.new_tensor([0.2989, 0.5870, 0.1140])).sum(-1))
    _gray[(blocks,)](x, y, blocks - 3840, num_warps=16, maxnreg=32)
    return y
