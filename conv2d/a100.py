import ctypes as ct
import math
import sys
from functools import lru_cache
from glob import glob

import torch
import triton
import triton.language as tl
from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl


@triton.jit
def exact_conv(X, W, Y, C: tl.constexpr, S: tl.constexpr, K: tl.constexpr):
    O: tl.constexpr = S - K + 1
    R: tl.constexpr = C * K * K
    p = tl.program_id(0) * 64 + tl.arange(0, 64)
    co = tl.program_id(1) * 64 + tl.arange(0, 64)
    b = tl.program_id(2)
    x = X + b * C * S * S + (p // O * S + p % O)
    acc = tl.full((64, 64), 0, tl.float64)
    for i in range(0, R, 32):
        r = i + tl.arange(0, 32)
        offset = r // (K * K) * S * S + r // K % K * S + r % K
        w = tl.load(W + co[:, None] * R + r[None, :], (co[:, None] < C) & (r[None, :] < R), 0.)
        v = tl.load(x[None, :] + offset[:, None], (p[None, :] < O * O) & (r[:, None] < R), 0.)
        acc += tl.dot(w, v, input_precision="ieee").to(tl.float64)
    y = Y + (b * C + co[:, None]) * O * O + p[None, :]
    tl.store(y, acc.to(tl.float32), (co[:, None] < C) & (p[None, :] < O * O))


def check(code):
    if code:
        raise RuntimeError(f"CUDA error {code}")


@lru_cache(None)
def runtime():
    roots = sorted({p for p in sys.path if p.endswith("site-packages")})
    for root in [f"{p}/nvidia/**" for p in roots] + ["/usr/local/cuda*/lib64"]:
        for path in sorted(glob(f"{root}/libnvrtc.so*", recursive=True)):
            try:
                return ct.CDLL(path), ct.CDLL("libcuda.so.1")
            except OSError:
                continue
    raise RuntimeError("Cannot load NVRTC and CUDA driver")


@lru_cache(None)
def compile_kernel(name, smem):
    rtc, driver = runtime()
    major, minor = torch.cuda.get_device_capability()
    opts = (ct.c_char_p * 2)(f"--gpu-architecture=sm_{major}{minor}".encode(), b"-std=c++17")
    prog, mod, fn = ct.c_void_p(), ct.c_void_p(), ct.c_void_p()
    source = {"combo": COMBO, "fused_cu": FUSED, "inv88": INVERSE}[name]
    check(rtc.nvrtcCreateProgram(ct.byref(prog), source.encode(), b"k.cu", 0, None, None))
    try:
        size = ct.c_size_t()
        if rtc.nvrtcCompileProgram(prog, len(opts), opts):
            check(rtc.nvrtcGetProgramLogSize(prog, ct.byref(size)))
            log = ct.create_string_buffer(size.value)
            check(rtc.nvrtcGetProgramLog(prog, log))
            raise RuntimeError(log.value.decode())
        check(rtc.nvrtcGetPTXSize(prog, ct.byref(size)))
        ptx = ct.create_string_buffer(size.value)
        check(rtc.nvrtcGetPTX(prog, ptx))
    finally:
        rtc.nvrtcDestroyProgram(ct.byref(prog))
    check(driver.cuModuleLoadData(ct.byref(mod), ptx))
    check(driver.cuModuleGetFunction(ct.byref(fn), mod, name.encode()))
    check(driver.cuFuncSetAttribute(fn, 8, smem))
    return driver.cuLaunchKernel, fn


def launch(name, blocks, threads, smem, *args):
    call, fn = compile_kernel(name, smem)
    ptrs = [ct.c_void_p(t.data_ptr()) for t in args]
    params = (ct.c_void_p * len(args))(*map(ct.addressof, ptrs))
    check(call(fn, blocks, 1, 1, threads, 1, 1, smem, None, params, None))


def twiddles(n, name, func):
    values = ",".join(f"{func(2 * math.pi * i / n):.9e}f" for i in range(n))
    return f"__constant__ float {name}{n}[{n}] = {{{values}}};\n"


MMA = r"""
#define MMA(d, a0, a1, a2, a3, b0, b1) asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};" : "=f"((d)[0]), "=f"((d)[1]), "=f"((d)[2]), "=f"((d)[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"((d)[0]), "f"((d)[1]), "f"((d)[2]), "f"((d)[3]))
#define CVT2(o, hi, lo) asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(o) : "f"(hi), "f"(lo))
static __device__ __forceinline__ unsigned f2u(float v) { unsigned u; asm("mov.b32 %0, %1;" : "=r"(u) : "f"(v)); return u; }
static __device__ __forceinline__ float u2f(unsigned u) { float v; asm("mov.b32 %0, %1;" : "=f"(v) : "r"(u)); return v; }
"""

ROUND = r"""
static __device__ __forceinline__ float rn11(float v) {
    unsigned u = f2u(v);
    u = (u + 0x1000u) & 0xFFFFE000u;
    return u2f(u);
}
"""

FFT = "".join(twiddles(n, "C", math.cos) + twiddles(n, "S", math.sin) for n in (88, 11)) + r"""
#define RS 91
struct cf { float x, y; };
__device__ __forceinline__ cf cadd(cf a, cf b) { return {a.x + b.x, a.y + b.y}; }
__device__ __forceinline__ cf csub(cf a, cf b) { return {a.x - b.x, a.y - b.y}; }
template <int SG> __device__ __forceinline__ void dft4(cf &a0, cf &a1, cf &a2, cf &a3) {
    cf t0 = cadd(a0, a2), t1 = csub(a0, a2), t2 = cadd(a1, a3), d = csub(a1, a3);
    cf t3 = {-SG * d.y, SG * d.x};
    a0 = cadd(t0, t2); a2 = csub(t0, t2); a1 = cadd(t1, t3); a3 = csub(t1, t3);
}
template <int SG> __device__ __forceinline__ void dft8(cf *a) {
    const float r = 0.70710678118654752f;
    cf u0 = cadd(a[0], a[4]), u1 = cadd(a[1], a[5]), u2 = cadd(a[2], a[6]), u3 = cadd(a[3], a[7]);
    cf v0 = csub(a[0], a[4]), v1 = csub(a[1], a[5]), v2 = csub(a[2], a[6]), v3 = csub(a[3], a[7]);
    v1 = {r * (v1.x - SG * v1.y), r * (SG * v1.x + v1.y)};
    v2 = {-SG * v2.y, SG * v2.x};
    v3 = {r * (-v3.x - SG * v3.y), r * (SG * v3.x - v3.y)};
    dft4<SG>(u0, u1, u2, u3); dft4<SG>(v0, v1, v2, v3);
    a[0] = u0; a[2] = u1; a[4] = u2; a[6] = u3; a[1] = v0; a[3] = v1; a[5] = v2; a[7] = v3;
}
template <int SG> __device__ __forceinline__ void dft11(cf *a) {
    cf s[5], d[5];
#pragma unroll
    for (int n = 1; n <= 5; ++n) { s[n - 1] = cadd(a[n], a[11 - n]); d[n - 1] = csub(a[n], a[11 - n]); }
    cf x0 = a[0], y0 = a[0];
#pragma unroll
    for (int n = 0; n < 5; ++n) y0 = cadd(y0, s[n]);
#pragma unroll
    for (int k = 1; k <= 5; ++k) {
        float cr = x0.x, ci = x0.y, sr = 0.f, si = 0.f;
#pragma unroll
        for (int n = 1; n <= 5; ++n) {
            const int m = (n * k) % 11;
            cr += s[n - 1].x * C11[m]; ci += s[n - 1].y * C11[m];
            sr += d[n - 1].y * S11[m]; si += d[n - 1].x * S11[m];
        }
        a[k] = {cr - SG * sr, ci + SG * si};
        a[11 - k] = {cr + SG * sr, ci - SG * si};
    }
    a[0] = y0;
}
"""

COMBO = MMA + FFT + r"""
#define SIGNALS 1
#define NTS 256
#define RNW 8
#define RPP 1
#define FPR 1
__device__ __forceinline__ cf rotr(cf a, float c, float s) { return {a.x * c - a.y * s, a.x * s + a.y * c}; }
__device__ __forceinline__ unsigned smaddr(const void *p) {
    unsigned a; asm("{.reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t;}" : "=r"(a) : "l"(p)); return a;
}
""" + ROUND + r"""
static __device__ __forceinline__ void rows_body(const int bxr, const float4 *__restrict__ wt, const uint4 *__restrict__ tab, uint4 *__restrict__ tp)
{
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
    const int TLO = 45 * 16384 * 8;
    for (int it = 0; it < RPP; ++it) {
        const int pair = (bxr * RNW + w) * RPP + it;
        unsigned Bh[4][4], Bl[4][4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int ky = 8 * (g >> 1) + 2 * q + (g & 1);
            const float4 a = wt[(pair * 32 + ky) * 8 + 2 * t], b = wt[(pair * 32 + ky) * 8 + 2 * t + 1];
            const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float h0 = rn11(v[2 * j]), h1 = rn11(v[2 * j + 1]);
                CVT2(Bh[q][j], h1, h0);
                CVT2(Bl[q][j], v[2 * j + 1] - h1, v[2 * j] - h0);
            }
        }
        #pragma unroll
        for (int mtl = 0; mtl < 3; ++mtl) {
            #pragma unroll
            for (int cs = 0; cs < 2; ++cs) {
                const uint4 *ta = tab + ((mtl * 2 + cs) * 4) * 32 + lane;
                const uint4 ah0 = ta[0], ah1 = ta[32], al0 = ta[64], al1 = ta[96];
                float O[2][8];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float acc[4] = {0.f, 0.f, 0.f, 0.f};
                    MMA(acc, ah0.x, ah0.y, ah0.z, ah0.w, Bl[q][0], Bl[q][1]);
                    MMA(acc, ah1.x, ah1.y, ah1.z, ah1.w, Bl[q][2], Bl[q][3]);
                    MMA(acc, al0.x, al0.y, al0.z, al0.w, Bh[q][0], Bh[q][1]);
                    MMA(acc, al1.x, al1.y, al1.z, al1.w, Bh[q][2], Bh[q][3]);
                    MMA(acc, ah0.x, ah0.y, ah0.z, ah0.w, Bh[q][0], Bh[q][1]);
                    MMA(acc, ah1.x, ah1.y, ah1.z, ah1.w, Bh[q][2], Bh[q][3]);
                    O[0][2 * q] = acc[0]; O[0][2 * q + 1] = acc[1]; O[1][2 * q] = acc[2]; O[1][2 * q + 1] = acc[3];
                }
                #pragma unroll
                for (int row = 0; row < 2; ++row) {
                    const int fw = 16 * mtl + g + 8 * row;
                    uint4 hi, lo;
                    unsigned ph[4], pl[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float h0 = rn11(O[row][2 * j]), h1 = rn11(O[row][2 * j + 1]);
                        CVT2(ph[j], h1, h0);
                        CVT2(pl[j], O[row][2 * j + 1] - h1, O[row][2 * j] - h0);
                    }
                    hi.x = ph[0]; hi.y = ph[1]; hi.z = ph[2]; hi.w = ph[3];
                    lo.x = pl[0]; lo.y = pl[1]; lo.z = pl[2]; lo.w = pl[3];
                    if (fw < 45) {
                        const int o = (fw * 16384 + pair) * 8 + cs * 4 + t;
                        tp[o] = hi;
                        tp[TLO + o] = lo;
                    }
                }
            }
        }
    }
}
static __device__ __forceinline__ void fwd_body(const int bxf, const float *__restrict__ x, float2 *__restrict__ z) {
    extern __shared__ float sm[];
    float *twc = sm + SIGNALS * 88 * RS, *tws = twc + 88;
    const int t = bxf % 16, ci0 = bxf / 16, Y0 = 57 * (t >> 2), X0 = 57 * (t & 3);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (tid < 88) { twc[tid] = C88[tid]; tws[tid] = -S88[tid]; }
    for (int r = warp; r < SIGNALS * 88; r += NTS / 32) {
        const int s = r / 88, Y = Y0 + r % 88;
        const float *src = x + ((size_t)(ci0 + s) * 256 + min(Y, 255)) * 256;
        for (int j = lane; j < 88; j += 32) {
            const int X = X0 + j;
            const int ok = (Y < 256 && X < 256) ? 4 : 0;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(smaddr(sm + r * RS + j)), "l"(src + min(X, 255)), "r"(ok));
        }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
    for (int idx = tid; idx < SIGNALS * 44 * 11; idx += NTS) {
        const int p = idx % (SIGNALS * 44), n2 = idx / (SIGNALS * 44), s = p / 44, y = p % 44;
        float *ra = sm + (s * 88 + y) * RS, *rb = ra + 44 * RS;
        cf a[8];
#pragma unroll
        for (int n1 = 0; n1 < 8; ++n1) a[n1] = cf{ra[11 * n1 + n2], rb[11 * n1 + n2]};
        dft8<-1>(a);
#pragma unroll
        for (int k1 = 0; k1 < 8; ++k1) {
            cf v = a[k1];
            if (k1) { const int m = (n2 * k1) % 88; v = rotr(v, twc[m], tws[m]); }
            ra[11 * k1 + n2] = v.x; rb[11 * k1 + n2] = v.y;
        }
    }
    __syncthreads();
    for (int idx = tid; idx < SIGNALS * 44 * 8; idx += NTS) {
        const int p = idx >> 3, k1 = idx & 7, s = p / 44, y = p % 44;
        float *ra = sm + (s * 88 + y) * RS, *rb = ra + 44 * RS;
        cf b[11];
#pragma unroll
        for (int n2 = 0; n2 < 11; ++n2) b[n2] = cf{ra[11 * k1 + n2], rb[11 * k1 + n2]};
        dft11<-1>(b);
        __syncwarp();
#pragma unroll
        for (int k2 = 0; k2 < 11; ++k2) { ra[k1 + 8 * k2] = b[k2].x; rb[k1 + 8 * k2] = b[k2].y; }
    }
    __syncthreads();
    for (int p = warp; p < SIGNALS * 44; p += NTS / 32) {
        const int s = p / 44, y = p % 44;
        float *ra = sm + (s * 88 + y) * RS, *rb = ra + 44 * RS;
        cf A[2], B[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int k = lane + 32 * h;
            if (k < 45) {
                const int m = (88 - k) % 88;
                const cf zk{ra[k], rb[k]}, zm{ra[m], rb[m]};
                A[h] = cf{0.5f * (zk.x + zm.x), 0.5f * (zk.y - zm.y)};
                const cf d{zk.x - zm.x, zk.y + zm.y};
                B[h] = cf{0.5f * d.y, -0.5f * d.x};
            }
        }
        __syncwarp();
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int k = lane + 32 * h;
            if (k < 45) { ra[2 * k] = A[h].x; ra[2 * k + 1] = A[h].y; rb[2 * k] = B[h].x; rb[2 * k + 1] = B[h].y; }
        }
        __syncwarp();
    }
    __syncthreads();
    for (int idx = tid; idx < SIGNALS * 45 * 11; idx += NTS) {
        const int fw = idx % 45, r = idx / 45, s = r % SIGNALS, n2 = r / SIGNALS;
        float *col = sm + s * 88 * RS + 2 * fw;
        cf a[8];
#pragma unroll
        for (int n1 = 0; n1 < 8; ++n1) { const int n = 11 * n1 + n2; a[n1] = cf{col[n * RS], col[n * RS + 1]}; }
        dft8<-1>(a);
#pragma unroll
        for (int k1 = 0; k1 < 8; ++k1) {
            cf v = a[k1];
            if (k1) { const int m = (n2 * k1) % 88; v = rotr(v, twc[m], tws[m]); }
            const int sl = 11 * k1 + n2;
            col[sl * RS] = v.x; col[sl * RS + 1] = v.y;
        }
    }
    __syncthreads();
    for (int idx = tid; idx < SIGNALS * 45 * 8; idx += NTS) {
        const int fw = idx % 45, r = idx / 45, s = r % SIGNALS, k1 = r / SIGNALS;
        const float *col = sm + s * 88 * RS + 2 * fw;
        cf b[11];
#pragma unroll
        for (int n2 = 0; n2 < 11; ++n2) { const int sl = 11 * k1 + n2; b[n2] = cf{col[sl * RS], col[sl * RS + 1]}; }
        dft11<-1>(b);
        float2 *dst = z + (size_t)(t * 128 + ci0 + s) * 3960 + fw;
        unsigned long long policy;
        asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
#pragma unroll
        for (int k2 = 0; k2 < 11; ++k2) {
            float2 *out = dst + (k1 + 8 * k2) * 45;
            if (k2 < 3)
                asm volatile("st.global.L2::cache_hint.v2.f32 [%0], {%1,%2}, %3;" :: "l"(out), "f"(b[k2].x), "f"(b[k2].y), "l"(policy) : "memory");
            else
                *out = make_float2(b[k2].x, b[k2].y);
        }
    }
    __syncthreads();
}

extern "C" __global__ void __launch_bounds__(NTS, 2) combo(const float *__restrict__ x, float2 *__restrict__ z, const float4 *__restrict__ wt,
                                                              const uint4 *__restrict__ tab, uint4 *__restrict__ tp) {
    const int g = blockIdx.x / (FPR + 1), p = blockIdx.x % (FPR + 1);
    if (p < FPR) fwd_body(g * FPR + p, x, z);
    else rows_body(g, wt, tab, tp);
}
"""

FUSED = MMA + ROUND + r"""
#define MMX(...) MMA(__VA_ARGS__)
#define AR(v) (v).x, (v).y, (v).z, (v).w
#define XB(v, mt) ((mt) ? (v).z : (v).x), ((mt) ? (v).w : (v).y)

static __device__ __forceinline__ void wgen(const uint4 *__restrict__ tp, const uint4 *tabp, unsigned *sbw, int pbase, int cw,
                                            int lane, int w)
{
    const int g = lane >> 2, t = lane & 3;
    const int TLO = 45 * 16384 * 8;
    const int wslot = (w & 7) * 4 + t, wreg = w >> 3;
    #pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
        const int p8 = (pbase + cw * 16 + kh * 8 + g) * 8 + t;
        uint4 tv[2][2];
        tv[0][0] = tp[p8]; tv[1][0] = tp[TLO + p8]; tv[0][1] = tp[p8 + 4]; tv[1][1] = tp[TLO + p8 + 4];
        unsigned B[2][2][2][2];
        #pragma unroll
        for (int hl = 0; hl < 2; ++hl)
            #pragma unroll
            for (int pt = 0; pt < 2; ++pt) {
                const uint4 v = tv[hl][pt];
                B[hl][pt][0][0] = (v.x & 0xffffu) | (v.y << 16);
                B[hl][pt][0][1] = (v.z & 0xffffu) | (v.w << 16);
                B[hl][pt][1][0] = (v.x >> 16) | (v.y & 0xffff0000u);
                B[hl][pt][1][1] = (v.z >> 16) | (v.w & 0xffff0000u);
            }
        uint4 TA[2][2];
        #pragma unroll
        for (int e = 0; e < 2; ++e)
            #pragma unroll
            for (int hl = 0; hl < 2; ++hl) TA[e][hl] = tabp[(e * 2 + hl) * 32];
        float P[2][2][4];
        #pragma unroll
        for (int e = 0; e < 2; ++e)
            #pragma unroll
            for (int pt = 0; pt < 2; ++pt)
                #pragma unroll
                for (int i = 0; i < 4; ++i) P[e][pt][i] = 0.f;
#define WS(e, pt, ahl, bhl) MMX(P[e][pt], AR(TA[e][ahl]), B[bhl][pt][e][0], B[bhl][pt][e][1])
        WS(0, 0, 0, 1); WS(1, 0, 0, 1); WS(0, 1, 0, 1); WS(1, 1, 0, 1);
        WS(0, 0, 1, 0); WS(1, 0, 1, 0); WS(0, 1, 1, 0); WS(1, 1, 1, 0);
        WS(0, 0, 0, 0); WS(1, 0, 0, 0); WS(0, 1, 0, 0); WS(1, 1, 0, 0);
#undef WS
        #pragma unroll
        for (int hs = 0; hs < 2; ++hs) {
            float Wv[4][2];
            #pragma unroll
            for (int x = 0; x < 2; ++x) {
                const float cr = hs ? P[0][0][x] - P[1][0][x] : P[0][0][x] + P[1][0][x];
                const float sr = hs ? P[0][0][2 + x] - P[1][0][2 + x] : P[0][0][2 + x] + P[1][0][2 + x];
                const float ci = hs ? P[0][1][x] - P[1][1][x] : P[0][1][x] + P[1][1][x];
                const float si = hs ? P[0][1][2 + x] - P[1][1][2 + x] : P[0][1][2 + x] + P[1][1][2 + x];
                Wv[0][x] = cr + si; Wv[1][x] = ci - sr; Wv[2][x] = cr - si; Wv[3][x] = ci + sr;
            }
            #pragma unroll
            for (int ts = 0; ts < 4; ++ts) {
                const float v0 = Wv[ts][0], v1 = Wv[ts][1];
                const float h0 = rn11(v0), h1 = rn11(v1);
                unsigned ph, pl;
                CVT2(ph, h1, h0);
                CVT2(pl, v1 - h1, v0 - h0);
                const int r = g + 8 * hs;
                const int o = ((r * 8 + ts * 2) * 4 + wreg + 2 * kh) * 32 + ((wslot + 4 * r) & 31);
                sbw[o] = ph;
                sbw[o + 128] = pl;
            }
        }
    }
}

#define ALOAD(q) { A[0] = sr[(q) * 128]; A[1] = sr[(q) * 128 + 32]; A[2] = sr[(q) * 128 + 64]; A[3] = sr[(q) * 128 + 96]; }
#define MS(dst, xv) MMX(dst[0], A[0], A[1], A[2], A[3], XB(xv, 0)); MMX(dst[1], A[0], A[1], A[2], A[3], XB(xv, 1))
static __device__ __forceinline__ void mix(const uint4 xrh, const uint4 xrl, const uint4 xih, const uint4 xil, const uint4 nxh, const uint4 nxl,
                                           const unsigned *sr, float (&yr)[2][4], float (&yi)[2][4])
{
    unsigned A[4];
    float lr[2][4], li[2][4];
    #pragma unroll
    for (int b = 0; b < 2; ++b)
        #pragma unroll
        for (int i = 0; i < 4; ++i) { lr[b][i] = 0.f; li[b][i] = 0.f; }
    ALOAD(0); MS(yr, xrh); MS(yi, xih); MS(lr, xrl); MS(li, xil);
    ALOAD(2); MS(yr, xih); MS(yi, nxh); MS(lr, xil); MS(li, nxl);
    ALOAD(1); MS(lr, xrh); MS(li, xih);
    ALOAD(3); MS(lr, xih); MS(li, nxh);
    #pragma unroll
    for (int b = 0; b < 2; ++b)
        #pragma unroll
        for (int i = 0; i < 4; ++i) { yr[b][i] += lr[b][i]; yi[b][i] += li[b][i]; }
}

static __device__ __forceinline__ void mixrow(const uint4 *__restrict__ xp, const unsigned *sb, float (&yr)[2][2][4], float (&yi)[2][2][4])
{
    const uint4 xrh = xp[0], xrl = xp[32], xih = xp[64], xil = xp[96];
    uint4 nxh, nxl;
    nxh.x = xrh.x ^ 0x80008000u; nxh.y = xrh.y ^ 0x80008000u; nxh.z = xrh.z ^ 0x80008000u; nxh.w = xrh.w ^ 0x80008000u;
    nxl.x = xrl.x ^ 0x80008000u; nxl.y = xrl.y ^ 0x80008000u; nxl.z = xrl.z ^ 0x80008000u; nxl.w = xrl.w ^ 0x80008000u;
    mix(xrh, xrl, xih, xil, nxh, nxl, sb, yr[0], yi[0]);
    mix(xrh, xrl, xih, xil, nxh, nxl, sb + 16384, yr[1], yi[1]);
}

#define DOMIX(c) { const unsigned *sb = sm + ((lane + 4 * w) & 31) + w * 1024; \
                   if (fv) mixrow(xq + ((f0 * 45 + fw) * 1024 + (c) * 128 + lane), sb, yr[0], yi[0]); \
                   if (pv) mixrow(xq + ((f1 * 45 + fw) * 1024 + (c) * 128 + lane), sb + 512, yr[1], yi[1]); }
#define DOW(cw) { wgen(tp, tabp, sm, pbase, cw, lane, w); wgen(tp, tabp, sm + 16384, pbase + 16 * 128, cw, lane, w); }

extern "C" __global__ void __launch_bounds__(512, 1) fused_cu(const uint4 *__restrict__ xq, const uint4 *__restrict__ tp, const uint4 *__restrict__ tab, float2 *__restrict__ yf)
{
    extern __shared__ unsigned sm[];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
    const int id = blockIdx.x, fb = id % 3, cb = (id / 3) & 3, fw = id / 12;
    const int bq = fb * 8 + (w & 7), hs = w >> 3;
    const bool fv = bq <= 22, pv = bq >= 1 && bq <= 21;
    const int f0 = hs ? bq + 44 : bq, f1 = hs ? 44 - bq : 88 - bq;
    const int pbase = fw * 16384 + (cb * 32 + w) * 128;
    uint4 *tsm = (uint4 *)(sm + 32768);
    if (w == 0) {
        #pragma unroll
        for (int a = 0; a < 4; ++a) tsm[a * 32 + lane] = tab[(fb * 4 + a) * 32 + lane];
    }
    __syncthreads();
    const uint4 *tabp = tsm + lane;
    float yr[2][2][2][4], yi[2][2][2][4];
    #pragma unroll
    for (int a = 0; a < 2; ++a)
        #pragma unroll
        for (int b = 0; b < 2; ++b)
            #pragma unroll
            for (int k = 0; k < 2; ++k)
                #pragma unroll
                for (int i = 0; i < 4; ++i) { yr[a][b][k][i] = 0.f; yi[a][b][k][i] = 0.f; }
    for (int c = 0; c < 8; ++c) {
        DOW(c);
        __syncthreads();
        DOMIX(c);
        __syncthreads();
    }
    #pragma unroll
    for (int fp = 0; fp < 2; ++fp) {
        if (fp ? pv : fv) {
            const int f = (fp ? f1 : f0) * 45 + fw;
            #pragma unroll
            for (int k = 0; k < 2; ++k)
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int m = mt * 8 + 2 * t + (i & 1), co = cb * 32 + k * 16 + g + 8 * (i >> 1);
                        float2 v;
                        v.x = yr[fp][k][mt][i]; v.y = yi[fp][k][mt][i];
                        yf[(f * 16 + m) * 128 + co] = v;
                    }
                }
        }
    }
}
"""

INVERSE = FFT + r"""
template <int SG> __device__ __forceinline__ cf rot(cf a, int m) {
    float c = C88[m % 88], s = SG * S88[m % 88];
    return {a.x * c - a.y * s, a.x * s + a.y * c};
}
template <int SG, bool Real = false, class LD, class ST> __device__ __forceinline__ void fft88(LD ld, ST st) {
    cf A[88];
#pragma unroll
    for (int n2 = 0; n2 < (Real ? 6 : 11); ++n2) {
        cf a[8];
#pragma unroll
        for (int n1 = 0; n1 < 8; ++n1) a[n1] = ld(11 * n1 + n2);
        dft8<SG>(a);
#pragma unroll
        for (int k1 = 0; k1 < 8; ++k1) A[n2 * 8 + k1] = (n2 * k1 == 0) ? a[k1] : rot<SG>(a[k1], n2 * k1);
    }
#pragma unroll
    for (int k1 = 0; k1 < 8; ++k1) {
        cf b[11];
#pragma unroll
        for (int n2 = 0; n2 < (Real ? 6 : 11); ++n2) b[n2] = A[n2 * 8 + k1];
        if constexpr (Real) {
#pragma unroll
            for (int n = 1; n <= 5; ++n) b[11 - n] = {b[n].x, -b[n].y};
        }
        dft11<SG>(b);
#pragma unroll
        for (int k2 = 0; k2 < 11; ++k2) st(k1 + 8 * k2, b[k2]);
    }
}
extern "C" __global__ void __launch_bounds__(256, 1) inv88(const float2 *__restrict__ yf, float *__restrict__ out) {
    extern __shared__ float sm[];
    const int t = blockIdx.x >> 5, co0 = (blockIdx.x & 31) * 4, Y0 = 57 * (t >> 2), X0 = 57 * (t & 3);
    if (threadIdx.x < 180) {
        const int s = threadIdx.x & 3, fw = threadIdx.x >> 2;
        const float2 *src = yf + (size_t)fw * 2048 + t * 128 + co0 + s;
        float *col = sm + s * 57 * RS + 2 * fw;
        fft88<1>([&](int n) { float2 v = src[(size_t)n * 45 * 2048]; return cf{v.x, v.y}; },
                 [&](int k, cf v) { if (k < 57) { col[k * RS] = v.x; col[k * RS + 1] = v.y; } });
    }
    __syncthreads();
    if (threadIdx.x < 228) {
        float *row = sm + threadIdx.x * RS;
        fft88<1, true>([&](int n) {
                     const int m = n <= 44 ? n : 88 - n;
                     cf v{row[2 * m], row[2 * m + 1]};
                     if (n == 0 || n == 44) v.y = 0.f; else if (n > 44) v.y = -v.y;
                     return v; },
                 [&](int k, cf v) { if (k < 57) row[k] = v.x * (1.f / 7744.f); });
    }
    __syncthreads();
    const int ch = threadIdx.x >> 6, x = threadIdx.x & 31;
    const int width = X0 == 171 ? 54 : 57;
#pragma unroll 8
    for (int y = (threadIdx.x >> 5) & 1; y < 57 && Y0 + y < 225; y += 2) {
        const float *row = sm + (ch * 57 + y) * RS;
        float *dst = out + ((co0 + ch) * 225 + Y0 + y) * 225 + X0;
        dst[x] = row[x];
        if (x + 32 < width) dst[x + 32] = row[x + 32];
    }
}
"""


@g.constexpr_function
def _xt_layout():
    return gl.DistributedLinearLayout([[0, 0, 0, 1], [0, 0, 0, 2], [0, 0, 0, 4], [0, 0, 4, 0], [0, 0, 8, 0]], [[0, 1, 0, 0], [0, 2, 0, 0], [1, 0, 0, 0], [2, 0, 0, 0], [4, 0, 0, 0]], [[0, 0, 1, 0], [0, 0, 2, 0]], [], [8, 4, 16, 8])


@g.jit
def _split16(v):
    h = v.to(gl.float16)
    return (h, (v - h.to(gl.float32)).to(gl.float16))


@g.jit
def transpose_xf8(X, Y, F: gl.constexpr):
    src: gl.constexpr = gl.BlockedLayout([1, 1, 2, 1], [1, 1, 8, 4], [2, 2, 1, 1], [2, 3, 1, 0])
    dst: gl.constexpr = _xt_layout()
    c = gl.program_id(0)
    f0 = gl.program_id(1) * 16
    sg = gl.arange(0, 8, layout=gl.SliceLayout(1, gl.SliceLayout(2, gl.SliceLayout(3, src))))
    st = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(2, gl.SliceLayout(3, src))))
    sf = f0 + gl.arange(0, 16, layout=gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(3, src))))
    se = gl.arange(0, 8, layout=gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, src))))
    row = (sg * 128)[:, None, None, None] + (st * 2)[None, :, None, None] + (se // 4 * 1024 + se // 2 % 2 * 8 + se % 2)[None, None, None, :] + c * 16
    v = gl.load(X + row * F + sf[None, None, :, None], sf[None, None, :, None] < F, other=0)
    v = gl.convert_layout(v, dst)
    rh, rl = _split16(v.to(gl.uint32).to(gl.float32, bitcast=True) * 0.0625)
    ih, il = _split16((v >> 32).to(gl.uint32).to(gl.float32, bitcast=True) * 0.0625)
    dg = gl.arange(0, 8, layout=gl.SliceLayout(1, gl.SliceLayout(2, gl.SliceLayout(3, dst))))
    dt = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(2, gl.SliceLayout(3, dst))))
    df = f0 + gl.arange(0, 16, layout=gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(3, dst))))
    de = gl.arange(0, 8, layout=gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, dst))))
    o = (dg * 32)[:, None, None, None] + (dt * 8)[None, :, None, None] + (df * 8192)[None, None, :, None] + de[None, None, None, :] + c * 1024
    msk = df[None, None, :, None] < F
    gl.store(Y + o, rh, msk)
    gl.store(Y + o + 256, rl, msk)
    gl.store(Y + o + 512, ih, msk)
    gl.store(Y + o + 768, il, msk)


@lru_cache(None)
def tables(device):
    def pack(v):
        v = v.float()
        h = v.half()
        return torch.stack((h, (v - h.float()).half()), 2).to(device)

    tile = torch.arange(3)[:, None, None, None, None]
    parity = torch.arange(2)[:, None, None, None]
    lane = torch.arange(32)[:, None, None]
    reg = torch.arange(4)[:, None]
    j = 2 * (lane % 4) + 8 * (reg // 2) + torch.arange(2)
    k = 16 * parity + j
    kx = 8 * (k % 8 // 2) + 4 * (k // 16) + 2 * (k // 8 % 2) + k % 2
    fw = 16 * tile + lane // 4 + 8 * (reg % 2)
    angle = 2 * torch.pi * fw.double() * kx.double() / 88
    rows = torch.stack((angle.cos(), -angle.sin()), 1)
    rows = torch.where((fw < 45).unsqueeze(1), rows, 0.)
    ky = 8 * (j % 8 // 2) + 4 * (j // 8) + 2 * (j % 2) + parity
    angle = 2 * torch.pi * (tile * 8 + lane // 4).double() * ky.double() / 88
    return pack(rows), pack(16 * torch.where(reg % 2 == 1, angle.sin(), angle.cos()))


def custom_kernel(data):
    x, w, out = data
    batch, channels, _, size = x.shape
    width = w.shape[-1]
    if x.shape != (1, 128, 256, 256) or width != 32:
        grid = (triton.cdiv(out.shape[-1] ** 2, 64), triton.cdiv(channels, 64), batch)
        exact_conv[grid](x, w, out, channels, size, width)
        return out

    rows, cols = tables(x.device)
    z = torch.empty((2048, 3960), device=x.device, dtype=torch.complex64)
    tp = torch.empty((2, 45, 16384, 64), device=x.device, dtype=torch.float16)
    launch("combo", 4096, 256, (88 * 91 + 176) * 4, x, z, w, rows, tp)
    xq = torch.empty(3960 * 8192, device=x.device, dtype=torch.float16)
    transpose_xf8[(8, 248)](z.view(torch.int64), xq, 3960, num_warps=4)
    yf = torch.empty((3960, 16, 128), device=x.device, dtype=torch.complex64)
    launch("fused_cu", 540, 512, 133120, xq, tp, cols, yf)
    launch("inv88", 512, 256, 4 * 57 * 91 * 4, yf, out)
    return out
