import ctypes
import glob
import os
import sys
from functools import lru_cache

import torch
import triton
import triton.language as tl
from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl

@triton.jit
def split_half(x):
    hi = x.to(tl.float16)
    return hi, (x - hi.to(tl.float32)).to(tl.float16)

WEIGHT_SRC = r"""
using U = unsigned;
struct A { uint4 a, b; };
struct Tw { A hi, lo; };
struct B { uint4 hi, lo; };

__device__ __forceinline__ Tw twiddle(const uint4 *t, int block) {
    t += block * 128 + (threadIdx.x & 31);
    return {{t[0], t[32]}, {t[64], t[96]}};
}

__device__ __forceinline__ uint2 split(float a, float b) {
    U hi, lo;
    float x, y;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(hi) : "f"(a), "f"(b));
    asm("{ .reg .f16 l,h; mov.b32 {l,h}, %2; cvt.f32.f16 %0,l; cvt.f32.f16 %1,h; }"
        : "=f"(x), "=f"(y) : "r"(hi));
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(lo) : "f"(a-x), "f"(b-y));
    return {hi, lo};
}

__device__ __forceinline__ B pack(uint2 a, uint2 b, uint2 c, uint2 d) {
    return {{a.x,b.x,c.x,d.x}, {a.y,b.y,c.y,d.y}};
}

__device__ __forceinline__ float4 mma(uint4 a, U b, U d, float4 c) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b), "r"(d));
    return c;
}

__device__ __forceinline__ float4 dot(A a, uint4 b, float4 c = {}) {
    return mma(a.b, b.z, b.w, mma(a.a, b.x, b.y, c));
}

__device__ __forceinline__ float4 cross_terms(Tw a, B b, float4 c = {}) {
    return dot(a.lo, b.hi, dot(a.hi, b.lo, c));
}

__device__ __forceinline__ uint4 neg(uint4 x) {
    constexpr U s = 0x80008000u;
    return {x.x^s, x.y^s, x.z^s, x.w^s};
}

__device__ __forceinline__ void put(float *out, int i, float4 v, float4 e) {
    *reinterpret_cast<float2 *>(out+i) = {v.x+e.x, v.y+e.y};
    *reinterpret_cast<float2 *>(out+i+8*33*16384) = {v.z+e.z, v.w+e.w};
}

template<bool edges>
__device__ __forceinline__ void columns(const uint2 *s, const uint4 *t, float *r, float *i, int fx, int bid) {
    int lane = threadIdx.x & 31;
    s += fx*256 + ((lane/4 ^ fx) & 7)*4 + lane%4;
    B x[2], y[2];
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
        const uint2 *p = s + c*128;
        x[c] = pack(p[0], p[32], p[64], p[96]);
        p += 8192;
        y[c] = pack(p[0], p[32], p[64], p[96]);
    }
    #pragma unroll 1
    for (int f = 0; f < 4; ++f) {
        Tw a = twiddle(t, f), b = twiddle(t, f+4);
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            int dst = ((f*16 + lane/4)*33 + fx)*16384 + bid*16 + c*8 + lane%4*2;
            B u = x[c], v = y[c];
            if constexpr (edges) {
                put(r, dst, dot(a.hi,u.hi), cross_terms(a,u));
                put(i, dst, dot(b.hi,u.hi), cross_terms(b,u));
                put(r, dst+32*16384, dot(a.hi,v.hi), cross_terms(a,v));
                put(i, dst+32*16384, dot(b.hi,v.hi), cross_terms(b,v));
            } else {
                B n = {neg(v.hi), neg(v.lo)};
                put(r, dst, dot(b.hi,n.hi,dot(a.hi,u.hi)), cross_terms(b,n,cross_terms(a,u)));
                put(i, dst, dot(b.hi,u.hi,dot(a.hi,v.hi)), cross_terms(b,u,cross_terms(a,v)));
            }
        }
    }
}

__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) x += __shfl_down_sync(0xffffffff, x, d);
    return x;
}

extern "C" { extern __shared__ uint2 global_smem[]; }
__device__ __forceinline__ void weight_tile(int bid, const float2 *__restrict__ w, const uint4 *__restrict__ t, float *r, float *i, float *q) {
    uint2 *s = global_smem;
    float *sums = reinterpret_cast<float *>(s + 16384);
    float ss = 0;
    int ci = threadIdx.x / 32, lane = threadIdx.x & 31;
    int row = lane/4, col = lane%4;
    w += (bid*16 + ci)*512 + row*16 + col;
    B tiles[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint2 v[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 p = w[j*128 + k*4];
            ss += p.x*p.x + p.y*p.y;
            v[k] = split(p.x,p.y);
        }
        tiles[j] = pack(v[0],v[1],v[2],v[3]);
    }
    ss = warp_sum(ss);
    if (lane == 0) sums[ci] = ss;
    int base = row*256 + ci/8*128 + ((ci ^ row) & 7)*4 + col;
    #pragma unroll 1
    for (int f = 0; f < 4; ++f) {
        Tw a = twiddle(t, f == 2 ? 8 : (f == 3 ? 5 : f));
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            B b = tiles[j];
            float4 v = dot(a.hi,b.hi);
            float4 e = dot(a.hi,b.lo,dot(a.lo,b.hi));
            int dst = base + f*4096 + j*32;
            s[dst] = split(v.x+e.x,v.y+e.y);
            s[dst+2048] = split(v.z+e.z,v.w+e.w);
        }
    }
    __syncthreads();
    if (ci == 0) {
        float total = warp_sum(lane < 16 ? sums[lane] : 0.f);
        if (lane == 0) atomicAdd(q + bid/8, total);
        columns<true>(s,t,r,i,0,bid);
    }
    else columns<false>(s,t,r,i,ci,bid);
    columns<false>(s,t,r,i,ci+16,bid);
}

extern "C" __global__ __launch_bounds__(512)
void weight_dft(const float2 *w, const uint4 *t, float *r, float *i, float *q) {
    for (int bid = blockIdx.x - 53; bid < 1024; bid += 79) {
        weight_tile(bid,w,t,r,i,q);
        __syncthreads();
    }
}
"""

def fuse(ptx):
    f = torch.float32
    fft = input_fft.warmup(f, torch.uint64, f, f, f, grid=(132,), num_warps=16, num_stages=1)
    head, args = fft.asm["ptx"].split(".entry " + fft.name + "(", 1)
    decl, body = args.split("{", 1)
    params, code = ptx.split(".entry weight_dft(", 1)[1].split(")", 1)
    return f"""{head}.entry prep({params},{decl}{{
    .reg .pred is_fft;
    .reg .u32 bid;
    mov.u32 bid, %ctaid.x;
    setp.lt.u32 is_fft, bid, 53;
    @is_fft bra.uni FFT;
    {code[code.index("{"):]}
FFT:
    {body}""".encode()

@lru_cache(None)
def prep_plan(device):
    k = torch.arange(32, dtype=torch.float64)
    phase = -2 * torch.pi * torch.arange(64, dtype=torch.float64)[:, None] * k / 64
    cr, si = phase.cos().float(), phase.sin().float()
    t = torch.cat((cr, si, cr[32:33], si[1:16]))
    hi = t.half()
    parts = torch.stack((hi, (t - hi.float()).half()), dim=1)
    packed = parts.reshape(9, 2, 8, 2, 2, 2, 4, 2).permute(0, 3, 4, 2, 6, 5, 1, 7)
    return cuda_runtime().build(WEIGHT_SRC, "prep", ()), packed.contiguous().to(device)

@triton.jit
def prefix_eight(X, WR, WI, Y, M: tl.constexpr):
    f = tl.program_id(2)
    m = tl.arange(0, 64)
    n = tl.program_id(1) * 64 + tl.arange(0, 64)
    real = tl.full((64, 64), 0, tl.float32)
    imag = tl.full((64, 64), 0, tl.float32)
    for group in range(8):
        k = group * 16 + tl.arange(0, 16)
        a = ((f * M + m[:, None]) * 128 + k[None, :]) * 2
        b = (f * 128 + n[:, None]) * 128 + k[None, :]
        ah, al = split_half(tl.load(X + a, m[:, None] < M, 0.) * (1 / 16))
        ih, il = split_half(tl.load(X + a + 1, m[:, None] < M, 0.) * (1 / 16))
        bh, bl = split_half(tl.trans(tl.load(WR + b)))
        jh, jl = split_half(tl.trans(tl.load(WI + b)))
        real = tl.dot(al, bh, tl.dot(ah, bl, tl.dot(ah, bh, real)))
        real = tl.dot(il, jh, tl.dot(ih, jl, tl.dot(ih, jh, real)))
        imag = tl.dot(il, bh, tl.dot(ih, bl, tl.dot(ih, bh, imag)))
        imag = tl.dot(-al, jh, tl.dot(-ah, jl, tl.dot(-ah, jh, imag)))
        dst = ((f * 8 + group) * M + m[:, None]) * 256 + tl.program_id(1) * 128 + tl.arange(0, 128)[None, :]
        tl.store(Y + dst, tl.reshape(tl.join(real, imag), (64, 128)) * 16, m[:, None] < M)

def nvrtc_candidates():
    roots = sorted({p for p in sys.path if p.endswith("site-packages")})
    hits = []
    for r in roots:
        hits += sorted(glob.glob(os.path.join(r, "nvidia", "**", "libnvrtc.so*"), recursive=True))
    return hits + sorted(glob.glob("/usr/local/cuda*/lib64/libnvrtc.so*"))

class Cuda:
    def __init__(self):
        self.nvrtc = None
        for h in nvrtc_candidates():
            try:
                self.nvrtc = ctypes.CDLL(h)
                break
            except OSError:
                pass
        V, P = ctypes.c_void_p, ctypes.POINTER
        n = self.nvrtc
        n.nvrtcCreateProgram.argtypes = [P(V), ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, V, V]
        n.nvrtcCompileProgram.argtypes = [V, ctypes.c_int, P(ctypes.c_char_p)]
        n.nvrtcGetProgramLogSize.argtypes = [V, P(ctypes.c_size_t)]
        n.nvrtcGetProgramLog.argtypes = [V, ctypes.c_char_p]
        n.nvrtcGetPTXSize.argtypes = [V, P(ctypes.c_size_t)]
        n.nvrtcGetPTX.argtypes = [V, ctypes.c_char_p]
        d = self.drv = ctypes.CDLL("libcuda.so.1")
        d.cuCtxGetCurrent.argtypes = [P(V)]
        d.cuModuleLoadData.argtypes = [P(V), V]
        d.cuModuleGetFunction.argtypes = [P(V), V, ctypes.c_char_p]
        d.cuFuncSetAttribute.argtypes = [V, ctypes.c_int, ctypes.c_int]
        d.cuLaunchKernel.argtypes = [V] + [ctypes.c_uint] * 7 + [V, V, V]
        torch.zeros(1, device="cuda")
        ctx = V()
        rc = d.cuCtxGetCurrent(ctypes.byref(ctx))
        assert rc == 0 and ctx.value
        cap = torch.cuda.get_device_capability()
        self.arch = f"sm_{cap[0]}{cap[1]}"

    def build(self, source, name, defs):
        opts = [f"--gpu-architecture={self.arch}", "-std=c++17"] + [f"-D{k}={v}" for k, v in defs]
        arr = (ctypes.c_char_p * len(opts))(*[o.encode() for o in opts])
        prog = ctypes.c_void_p()
        rc = self.nvrtc.nvrtcCreateProgram(ctypes.byref(prog), source.encode(), b"k.cu", 0, None, None)
        assert rc == 0, f"create {rc}"
        rc = self.nvrtc.nvrtcCompileProgram(prog, len(opts), arr)
        size = ctypes.c_size_t()
        self.nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
        log = ctypes.create_string_buffer(size.value + 1)
        self.nvrtc.nvrtcGetProgramLog(prog, log)
        assert rc == 0, f"compile {rc}: {log.value.decode(errors='replace')[-3000:]}"
        self.nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(size))
        ptx = ctypes.create_string_buffer(size.value + 1)
        self.nvrtc.nvrtcGetPTX(prog, ptx)
        if name == "prep":
            ptx = ctypes.create_string_buffer(fuse(ptx.value.decode()))
        mod = ctypes.c_void_p()
        rc = self.drv.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(ptx, ctypes.c_void_p))
        assert rc == 0, f"module load {rc}"
        fn = ctypes.c_void_p()
        rc = self.drv.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode())
        assert rc == 0, f"get function {rc}"
        return fn

    def launch(self, fn, grid, block, smem, args):
        rc = self.drv.cuFuncSetAttribute(fn, 8, smem)
        assert rc == 0, f"set smem {rc}"
        arr = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        rc = self.drv.cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, smem, None, ctypes.cast(arr, ctypes.c_void_p), None)
        assert rc == 0, f"launch {rc}"

@lru_cache(None)
def cuda_runtime():
    return Cuda()

REPAIR_SRC = r"""
#define NT (SEG ? 768 : 1024)
#define JMAX 64
#define RMAX 120
#define KK (K*K)
#define WST (KK + 4)
#define XW (SEG ? 144 : ((PW + K - 1 + 31) & ~31))
#define XH (PH + K - 1)
#define XSZ (XH*XW)
#define NPX ((O + PW - 1) / PW)
#define NPY ((O + PH - 1) / PH)
#define NCG (C / GC)
struct alignas(16) f4 { float x, y, z, w; };

struct Block {
    int rows, uniform, best[8], starts[8], pad[14], work[RMAX*32];
};

struct Lists {
    int counts[768], items[768][8480];
    Block blocks[768];
};

#if SEG
__device__ __forceinline__ int at(int n, int delta) {
    return __shfl_sync(~0u, n, (threadIdx.x+delta)&31);
}

struct Pack {
    int a, b, c, load;

    __device__ __forceinline__ void move(int &from, int &to, int delta, int up) {
        int next = at(load, delta);
        int send = min(from, max(-to, (load-next+up)>>1));
        from -= send;
        to += send;
        load = next + send - at(send, delta);
    }

    template<int R>
    __device__ __forceinline__ void balance(int n) {
        a = load = n;
        b = c = 0;
        #pragma unroll
        for (int i = 0; i < R; ++i) {
            move(a, c, 8, 1);
            move(c, b, -7, 1);
            move(b, a, -1, 0);
        }
    }

    template<class T>
    __device__ __forceinline__ int emit(const T* src, int* dst, int cap, int base = 0) {
        int lane = threadIdx.x & 31;
        int off1 = at(a, 1), off8 = at(a, 8) + at(b, 7);
        int na = min(a, cap);
        int nb = min(b, max(0, cap-off1));
        int nc = min(c, max(0, cap-off8));
        for (int j = 0; j < na+nb+nc; ++j) {
            int code = base + src[j*32+lane];
            if (j < na) dst[j*32+lane] = code;
            else if (j < na+nb) dst[(off1+j-na)*32+((lane+1)&31)] = code + (1<<17);
            else dst[(off8+j-na-nb)*32+((lane+8)&31)] = code + (2<<17);
        }
        return na+nb+nc;
    }
};

extern "C" __global__ void pack_lists(Lists* lists) {
    extern __shared__ int buf[];
    int tid = threadIdx.x, warp = tid/32, lane = tid%32;
    int tile = blockIdx.x/8, seg = blockIdx.x%8;
    int b = tile/6*48 + tile%6 + warp*6;
    int size = lists->counts[b];
    auto* table = (unsigned short*)buf;
    int* tail = buf + GC*JMAX*16;
    int* work = tail + GC*JMAX*32;
    int* cnt = work + RMAX*32;
    int* left = cnt + GC*32;
    int* best = left + 32;
    int* rows = best + GC;
    int* starts = rows + 1;
    cnt[tid] = 0;
    if (tid < 32) left[tid] = 0;
    if (!tid) *rows = 0;
    for (int i = tid; i < RMAX*32; i += 256) work[i] = -1;
    __syncthreads();
    #pragma unroll 8
    for (int j = lane; j < size; j += 32) {
        int item = lists->items[b][j];
        if (item & (1 << (16+seg))) {
            int code = item & 65535;
            int bin = (code + (XW-PW)*(code/PW)) & 31;
            int pos = atomicAdd(cnt+warp*32+bin, 1);
            if (pos < JMAX) table[(warp*JMAX+pos)*32 + bin] = code;
            else atomicExch(rows, -1);
        }
    }
    __syncwarp();
    Pack p;
    int n = min(JMAX, cnt[tid]);
    p.balance<5>(n);
    int take = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        take += __popc(__ballot_sync(~0u, p.load > i)) >= (i == 0 || i == 3 ? 24 : 16);
    if (!lane) best[warp] = take;
    __syncthreads();
    int start = 0;
    #pragma unroll
    for (int i = 0; i < GC; ++i)
        if (i < warp) start += best[i];
    if (!lane) starts[warp] = start;
    auto* src = table + warp*JMAX*32;
    int used = p.emit(src, work+start*32, best[warp], warp*PH*PW);
    int pos = atomicAdd(left+lane, n-used);
    for (int i = used; i < n; ++i) tail[(pos+i-used)*32+lane] = warp*PH*PW + src[i*32+lane];
    __syncthreads();
    if (!warp && !*rows) {
        int uniform = 0;
        #pragma unroll
        for (int i = 0; i < GC; ++i) uniform += best[i];
        p.balance<6>(left[lane]);
        int cap = __reduce_max_sync(~0u, p.load);
        if (cap <= RMAX-32) p.emit(tail, work+uniform*32, cap);
        if (!lane) *rows = cap > RMAX-32 ? -1 : uniform + cap;
    }
    __syncthreads();
    Block& block = lists->blocks[blockIdx.x];
    if (!tid) {
        block.rows = *rows;
        block.uniform = starts[GC-1] + best[GC-1];
    }
    if (tid < GC) {
        block.best[tid] = best[tid];
        block.starts[tid] = starts[tid];
    }
    for (int i = tid; i < *rows*32; i += 256) block.work[i] = work[i];
}

__device__ __forceinline__ void stage_w(float* ws, const float* w, int half) {
    int tid = threadIdx.x, g = tid >> 6;
    if (tid < 512) {
        int k = (tid & 63)*4 + (half & 1)*512;
        unsigned addr = (unsigned)__cvta_generic_to_shared(ws + g*WST + k);
        const float* p = w + g*C*KK + (half>>1)*KK + k;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                     "cp.async.cg.shared.global [%0+1024], [%1+1024], 16;\n"
                     "cp.async.commit_group;" :: "r"(addr), "l"(p) : "memory");
    }
}

struct Patch {
    float v[22];
    __device__ __forceinline__ void load(const float* x) {
        int tid = threadIdx.x;
        const float* p = x + (tid/XW)*S + tid%XW;
        if (tid < 5*XW) {
            #pragma unroll
            for (int i = 0; i < 21; ++i)
                asm volatile("ld.global.f32 %0, [%1];" : "=f"(v[i]) : "l"(p + i*5*S));
        }
        if (tid < XW) v[21] = p[105*S];
    }
    __device__ __forceinline__ void store(float* xs) {
        int tid = threadIdx.x;
        #pragma unroll
        for (int i = 0; i < 22; ++i) {
            int j = tid + i*5*XW;
            if (tid < 5*XW && j < XSZ)
                xs[j] = xs[XSZ+1+j] = xs[2*XSZ+8+j] = v[i];
        }
    }
};

struct Chain {
    int x, w, o;
    float acc;
    template<int N>
    __device__ __forceinline__ void run(const float* xs, const float* ws, int start, int end) {
        if (N == 1 && o < 0) return;
        #pragma unroll 1
        for (int r = start; r < end; ++r) {
            #pragma unroll
            for (int v = 0; v < K/4; ++v) {
                f4 bb = ((const f4*)(ws + w + r*K))[v];
                #pragma unroll
                for (int i = 0; i < N; ++i) {
                    Chain& a = this[i];
                    const float* p = xs + a.x + r*XW + 4*v;
                    a.acc = fmaf(p[0], bb.x, a.acc);
                    a.acc = fmaf(p[1], bb.y, a.acc);
                    a.acc = fmaf(p[2], bb.z, a.acc);
                    a.acc = fmaf(p[3], bb.w, a.acc);
                }
            }
        }
    }
};

template<int P>
__device__ __forceinline__ void compute(Chain* a, int count, const float* xs, const float* ws, int start, int end) {
    if constexpr (P == 1) {
        if (count == 3) a->run<3>(xs, ws, start, end);
        else if (count == 2) a->run<2>(xs, ws, start, end);
        else a->run<1>(xs, ws, start, end);
    } else {
        constexpr int U = P <= 4 ? P : 1;
        #pragma unroll U
        for (int i = 0; i < P; ++i)
            a[i].run<1>(xs, ws, start, end);
    }
}

template<int P>
__device__ __forceinline__ void repair_passes(float* ws, const float* x, const float* w,
    float* out, const float* prefix, const Lists* lists, const int* work, int rows,
    int origin, int slot, int seg, int first_row = 0, int count = 0) {
    constexpr int A = P == 1 ? 3 : P;
    constexpr int U = A <= 4 ? A : 1;
    float* xs = ws + GC*WST;
    Chain a[A];
    #pragma unroll U
    for (int p = 0; p < A; ++p) {
        int i = p*NT + threadIdx.x;
        int code = -1;
        if constexpr (P == 1) {
            if (p < count) code = work[(first_row+p)*32 + (threadIdx.x&31)];
            a[p].x = threadIdx.x & 31;
            a[p].acc = 0.f;
        } else if constexpr (P == GC*PH*128/NT) {
            int g = i/(PH*128), j = i%(PH*128), b = slot + 6*g;
            if (j < lists->counts[b]) {
                int item = lists->items[b][j];
                if (item & (1 << (16+seg))) code = g*PH*PW + (item & 65535);
            }
        } else if (i < rows*32) {
            code = work[i];
        }
        a[p].o = -1;
        if (code >= 0) {
            int shift = code >> 17;
            code &= 0x1ffff;
            int g = code/(PH*PW), ly = code/PW%PH, lx = code%PW;
            a[p].x = ly*XW + lx + (shift == 2 ? 2*XSZ+8 : shift*(XSZ+1));
            a[p].w = g*WST;
            a[p].o = origin + (g*O+ly)*O + lx;
            a[p].acc = seg ? prefix[a[p].o-C*O*O] : 0.f;
        }
    }
    if constexpr (P == 1)
        if (count > 1) a[0].w = ((threadIdx.x>>5)%GC)*WST;
    stage_w(ws, w, 0);
    Patch first;
    first.load(x);
    first.store(xs);
    #pragma unroll 1
    for (int half = 0; half < 32; ++half) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (half < 31) stage_w(ws, w, half+1);
        int r = (half&1)*16;
        bool advance = (half&1) && half < 31;
        compute<P>(a, count, xs, ws, r, r+(advance ? 14 : 16));
        if (advance) {
            Patch next;
            next.load(x + (half/2+1)*S*S);
            compute<P>(a, count, xs, ws, 30, 32);
            __syncthreads();
            next.store(xs);
        }
    }
    #pragma unroll U
    for (int p = 0; p < A; ++p)
        if (a[p].o >= 0) atomicAdd(out+a[p].o, a[p].acc-prefix[a[p].o]);
}
#endif

extern "C" __global__ __launch_bounds__(NT,1) void repair(const float* __restrict__ x, const float* __restrict__ w,
                                  float* __restrict__ out, const Lists* __restrict__ lists, const float* __restrict__ prefixes)
{
    extern __shared__ float sm[];
    float* ws = sm;
    float* xs = ws + GC*WST;
    const int tid = threadIdx.x;
    int bid = blockIdx.x;
#if SEG
    const int pair = bid / (NPX*NPY*NCG*2);
    const int seg = (bid & 1) ? 4+pair : 3-pair;
    bid = (bid >> 1) % (NPX*NPY*NCG);
#endif
    const int px = bid % NPX; bid /= NPX;
    const int py = bid % NPY; bid /= NPY;
    const int cg = bid % NCG;
    const int x0 = px*(PW-SEG), y0 = py*PH, co0 = cg*GC;
    const int b = (bid / NCG) % B;
    const float* xb = x + (size_t)b*C*S*S;
    float* ob = out + (size_t)b*C*O*O;
#if SEG
    int tile = (blockIdx.x >> 1) % 96, warp = tid >> 5;
    const Block& block = lists->blocks[tile*8+seg];
    int nrows = block.rows, uniform = block.uniform;
    const int *work = block.work, *best = block.best, *starts = block.starts;
    int slot = tile/6*48 + tile%6;
    int first = uniform + warp - 2*GC;
    int count = first < nrows;
    if (warp < 2*GC) {
        int g = warp % GC, n = best[g];
        int split = n == 4 ? 2 : n;
        first = starts[g] + (warp < GC ? 0 : split);
        count = warp < GC ? split : n-split;
    }
    if (!nrows) return;
    const float* xc = xb + seg*16*S*S + y0*S + x0;
    const float* wc = w + (co0*C + seg*16)*KK;
    prefixes += seg*C*O*O;
    int origin = (co0*O + y0)*O + x0;
    if (nrows > 0 && nrows - uniform <= NT/32-2*GC) repair_passes<1>(ws, xc, wc, ob, prefixes, lists, work, nrows, origin, slot, seg, first, count);
    else if (nrows > 0 && nrows <= NT/16) repair_passes<2>(ws, xc, wc, ob, prefixes, lists, work, nrows, origin, slot, seg);
    else if (nrows > 0) repair_passes<(RMAX*32+NT-1)/NT>(ws, xc, wc, ob, prefixes, lists, work, nrows, origin, slot, seg);
    else repair_passes<GC*PH*128/NT>(ws, xc, wc, ob, prefixes, lists, work, nrows, origin, slot, seg);
#else
    {
        unsigned int code = tid;
        bool valid = y0 + code / PW % PH < O && x0 + code % PW < O;
        int g = code / (PH*PW), ly = code / PW % PH, lx = code % PW;
        int xofs = ly*XW + lx;
        int wofs = g*WST;
        int oofs = ((co0+g)*O + y0 + ly)*O + x0 + lx;
        float acc = 0.f;
        for (int c = 0; c < C; ++c) {
            const float* wc = w + ((size_t)co0*C + c)*KK;
            const float* xc = xb + (size_t)c*S*S + y0*S + x0;
            for (int idx = tid; idx < GC*KK; idx += NT) {
                int gg = idx / KK; int rs = idx - gg*KK;
                ws[gg*WST + rs] = wc[(size_t)gg*C*KK + rs];
            }
            for (int idx = tid; idx < XH*XW; idx += NT) {
                int yy = idx / XW; int xx = idx - yy*XW;
                float v = (y0 + yy < S && x0 + xx < S) ? xc[yy*S + xx] : 0.f;
                xs[idx] = v;
            }
            __syncthreads();
            if (valid) for (int r = 0; r < K; ++r) {
                #pragma unroll
#if K % 4
                for (int v = 0; v < K; ++v)
                    acc = fmaf(xs[xofs+r*XW+v], ws[wofs+r*K+v], acc);
#else
                for (int v = 0; v < K/4; ++v) {
                    f4 bb = ((const f4*)(ws + wofs + r*K))[v];
                    acc = fmaf(xs[xofs+r*XW+4*v+0], bb.x, acc);
                    acc = fmaf(xs[xofs+r*XW+4*v+1], bb.y, acc);
                    acc = fmaf(xs[xofs+r*XW+4*v+2], bb.z, acc);
                    acc = fmaf(xs[xofs+r*XW+4*v+3], bb.w, acc);
                }
#endif
            }
            __syncthreads();
        }
        if (valid) ob[oofs] = acc;
    }
#endif
}
"""

@lru_cache(None)
def repair_plan(b, c, s, k, segmented):
    gc, ph, pw = (8, 75, 113) if segmented else (4, 8, 32)
    o = s - k + 1
    defs = dict(B=b, C=c, S=s, K=k, O=o, GC=gc, PH=ph, PW=pw, SEG=int(segmented))
    fn = cuda_runtime().build(REPAIR_SRC, "repair", defs.items())
    grid = b * (c // gc) * -(-o // ph) * -(-o // pw) * (8 if segmented else 1)
    xs = (ph + k - 1) * (144 if segmented else (pw + k - 1 + 31) & ~31)
    smem = 4 * (gc * (k * k + 4) + xs + (2*xs + 8 if segmented else 0))
    return fn, grid, 768 if segmented else 1024, smem

@lru_cache(None)
def fft_twiddles(device):
    phases = torch.stack([2 * torch.pi * (torch.arange(64, dtype=torch.float64) % (1 << stage)) / (2 << stage) for stage in range(6)])
    return (phases.cos().float().to(device), phases.sin().float().to(device))

@g.jit
def bit_reverse(h):
    return (h & 1) << 5 | (h & 2) << 3 | (h & 4) << 1 | (h & 8) >> 1 | (h & 16) >> 3 | (h & 32) >> 5

@g.jit
def exchange(a, b, lane, bit: gl.constexpr):
    upper = lane & bit != 0
    peer = gl.inline_asm_elementwise(
        "shfl.sync.bfly.b32 $0, $1, $2, 31, 0xffffffff;",
        constraints="=f,f,r", args=[gl.where(upper, a, b), lane * 0 + bit],
        dtype=gl.float32, is_pure=True, pack=1)
    return gl.where(upper, peer, a), gl.where(upper, b, peer)

@g.jit
def inverse_roots(CR, SI, lane, stage: gl.constexpr):
    roots = ()
    for j in gl.static_range(5):
        if stage == 3:
            if j == 0:
                wr, wi = 1.0, 0.0
            else:
                wr, wi = gl.load(CR + (192 + j)), gl.load(SI + (192 + j))
        else:
            idx = stage * 64 + (j << (stage - 3)) + (lane & ((1 << (stage - 3)) - 1))
            wr, wi = gl.load(CR + idx), gl.load(SI + idx)
        roots += ((wr, wi),)
    for j in gl.static_range(1, 4):
        roots += ((-roots[j][1], roots[j][0]),)
    return roots

@g.jit
def inverse_fft(real, imag, lane, roots):
    for stage in gl.static_range(6):
        lr, li, hr, hi = (), (), (), ()
        for j in gl.static_range(8):
            ar, br = real[2*j], real[2*j+1]
            ai, bi = imag[2*j], imag[2*j+1]
            if stage < 4:
                wr, wi = roots[0][(j >> (3 - stage)) << (3 - stage)]
            else:
                ar, br = exchange(ar, br, lane, 1 << (stage - 4))
                ai, bi = exchange(ai, bi, lane, 1 << (stage - 4))
                wr, wi = roots[stage - 3][j]
            tr = br * wr - bi * wi
            ti = br * wi + bi * wr
            lr += (ar + tr,)
            li += (ai + ti,)
            hr += (ar - tr,)
            hi += (ai - ti,)
        real, imag = lr + hr, li + hi
    return real, imag

@g.jit
def inverse_2d(X, P, CR, SI, SIGNALS: gl.constexpr, C: gl.constexpr, O: gl.constexpr, NT: gl.constexpr, N: gl.constexpr):
    tid = gl.arange(0, 128, layout=gl.BlockedLayout([1], [32], [4], [0]))
    lane = tid % 4
    ch = tid // 4 % 4
    sig = gl.program_id(0) * 4
    group = gl.program_id(1)
    buf = gl.inline_asm_elementwise(
        "{ .shared .align 16 .b8 tile_fft[39552]; mov.u32 $0, tile_fft; }",
        constraints="=r", args=[], dtype=gl.int32, is_pure=False, pack=1)
    trips = gl.inline_asm_elementwise(
        "{ .reg .pred p; .reg .u32 t; mov.u32 t, %tid.x; setp.lt.u32 p, t, 32; selp.u32 $0, 5, 4, p; }",
        constraints="=r", args=[], dtype=gl.int32, is_pure=False, pack=1)
    base = buf + ch * (1092 * 8)
    src = X + group * SIGNALS + sig + ch
    stride: gl.constexpr = 8 * SIGNALS
    src = src + (bit_reverse(lane * 16) * 33 + tid // 16) * stride
    pending = ()
    for j in gl.static_range(16):
        pending += (gl.load(src + bit_reverse(j) * 33 * stride),)
    roots = (inverse_roots(CR, SI, lane, 3), inverse_roots(CR, SI, lane, 4), inverse_roots(CR, SI, lane, 5))
    for part in range(trips):
        col = part * 8 + tid // 16
        current = pending
        pending, r, i = (), (), ()
        for j in gl.static_range(16):
            f = (part + 1) * 8 + bit_reverse(j) * 33
            pending += (gl.load(src + f * stride, col + 8 < 33, other=0),)
            v = current[j]
            r += (v.to(gl.uint32).to(gl.float32, bitcast=True),)
            i += ((v >> 32).to(gl.uint32).to(gl.float32, bitcast=True),)
        r, i = inverse_fft(r, i, lane, roots)
        for j in gl.static_range(9):
            h = lane + 4 * j
            addr = base + 8 * (h * 33 + col)
            gl.inline_asm_elementwise(
                "{ .reg .pred p; setp.ne.u32 p, $4, 0; @p st.shared.v2.f32 [$1], {$2, $3}; mov.u32 $0, 0; }",
                constraints="=r,r,f,f,r", args=[addr, r[j], i[j], ((h < 33) & (col < 33)).to(gl.int32)],
                dtype=gl.int32, is_pure=False, pack=1)
    gl.barrier()
    tile = sig // C
    y = tile // NT * 33
    x = tile % NT * 33
    dst = P + group * N + (sig % C) * O * O + y * O + x
    scratch = buf + 34944
    write = scratch + 4 * (tid // 4 * 36 + lane)
    read = scratch + 4 * (tid // 32 * 288 + tid % 32)
    for part in range(trips):
        row = part * 8 + tid // 16
        r, i = (), ()
        for j in gl.static_range(16):
            rev = bit_reverse(lane * 16 + j)
            addr = base + 8 * (gl.minimum(row, 32) * 33 + gl.minimum(rev, 64 - rev))
            a, b = gl.inline_asm_elementwise(
                "ld.shared.v2.f32 {$0, $1}, [$2];",
                constraints="=f,=f,r", args=[addr], dtype=(gl.float32, gl.float32), is_pure=False, pack=1)
            r += (a,)
            i += (gl.where((rev == 0) | (rev == 32), 0.0, gl.where(rev > 32, -b, b)),)
        r, i = inverse_fft(r, i, lane, roots)
        for j in gl.static_range(8):
            gl.inline_asm_elementwise(
                "st.shared.f32 [$1], $2; mov.u32 $0, 0;",
                constraints="=r,r,f", args=[write + 16 * j, r[j] * (1.0 / 4096)],
                dtype=gl.int32, is_pure=False, pack=1)
        gl.inline_asm_elementwise("bar.warp.sync 0xffffffff; mov.u32 $0, 0;",
                                  constraints="=r", args=[], dtype=gl.int32, is_pure=False, pack=1)
        for j in gl.static_range(8):
            v = gl.inline_asm_elementwise(
                "ld.shared.f32 $0, [$1];", constraints="=f,r", args=[read + 144 * j],
                dtype=gl.float32, is_pure=False, pack=1)
            oy = part * 8 + tid // 32 * 2 + j // 4
            gl.store(dst + (j % 4) * O * O + oy * O + tid % 32, v,
                     (oy < 33) & (y + oy < O) & (x + tid % 32 < O), cache_modifier=".cs")
        gl.inline_asm_elementwise("bar.warp.sync 0xffffffff; mov.u32 $0, 0;",
                                  constraints="=r", args=[], dtype=gl.int32, is_pure=False, pack=1)
        gl.store(dst + ch * O * O + row * O + 32, r[8] * (1.0 / 4096),
                 (lane == 0) & (row < 33) & (y + row < O) & (x + 32 < O), cache_modifier=".cs")

@g.jit
def pack_complex(r, i):
    return r.to(gl.uint32, bitcast=True).to(gl.uint64) | i.to(gl.uint32, bitcast=True).to(gl.uint64) << 32

@g.jit
def unpack_complex(z):
    return z.to(gl.uint32).to(gl.float32, bitcast=True), (z >> 32).to(gl.uint32).to(gl.float32, bitcast=True)

@g.jit
def fft_index(row, col, pair):
    return (pair * 64 + row) * 64 + (col ^ ((row & 3) * 4) ^ (pair * 8))

@g.jit
def write_fft(S, real, imag, row, lane, pair):
    v, idx = (), ()
    for j in gl.static_range(16):
        v += (pack_complex(real[j], imag[j]),)
        idx += (fft_index(row, lane + 4 * j, pair),)
    for stage in gl.static_range(4):
        a, b = (), ()
        for j in gl.static_range(8 >> stage):
            a += (gl.join(v[j], v[j + (8 >> stage)]),)
            b += (gl.join(idx[j], idx[j + (8 >> stage)]),)
        v, idx = a, b
    S.scatter(gl.reshape(v[0], (8192,)), gl.reshape(idx[0], (8192,)), 0)

@g.jit
def store_spectrum(S, Y, sig, FIRST: gl.constexpr, N: gl.constexpr):
    p = gl.arange(0, N, layout=gl.BlockedLayout([1], [32], [16], [0]))
    kx = FIRST + p // 256
    ky = p // 4 % 64
    ar, ai = unpack_complex(S.gather(fft_index(kx, ky, p % 2), 0))
    br, bi = unpack_complex(S.gather(fft_index((-kx) & 63, (-ky) & 63, p % 2), 0))
    real = gl.where(p % 4 < 2, ar + br, ai + bi) * 0.5
    imag = gl.where(p % 4 < 2, bi - ai, ar - br) * 0.5
    gl.store(Y + (ky * 33 + kx) * (49 * 128) + sig + p % 4, pack_complex(real, imag))

@g.jit
def input_tile(X, Y, CR, SI, Q, pid):
    tid = gl.arange(0, 512, layout=gl.BlockedLayout([1], [32], [16], [0]))
    lane, row, pair = tid % 4, tid // 4 % 64, tid // 256
    tx, ty = pid // 32 % 7, pid // 224
    y = ty * 33 + row
    src = X + ((pid % 32 * 4 + pair) * 256 + y) * 256
    r, i = (), ()
    ss = gl.full((512,), 0., gl.float32, gl.BlockedLayout([1], [32], [16], [0]))
    for j in gl.static_range(16):
        col = bit_reverse(lane * 16 + j)
        x = tx * 33 + col
        valid = (x < 256) & (y < 256)
        a = gl.load(src + x, valid, other=0.)
        b = gl.load(src + x + 2 * 65536, valid, other=0.)
        r += (a,)
        i += (b,)
        ss += gl.where((col < 33) | (tx == 6), a * a + b * b, 0.)
    ss = gl.where((row < 33) | (ty == 6), ss, 0.)
    gl.atomic_add(Q + 128, gl.sum(ss, 0), sem="relaxed")
    roots = (inverse_roots(CR, SI, lane, 3), inverse_roots(CR, SI, lane, 4), inverse_roots(CR, SI, lane, 5))
    S = gl.allocate_shared_memory(gl.uint64, [8192], gl.SwizzledSharedLayout(1, 1, 1, [0]))
    r, i = inverse_fft(r, i, lane, roots)
    write_fft(S, r, i, row, lane, pair)
    gl.barrier()
    r, i = (), ()
    for j in gl.static_range(16):
        rev = bit_reverse(lane * 16 + j)
        a, b = unpack_complex(S.gather(fft_index(rev, row, pair), 0))
        r += (a,)
        i += (b,)
    r, i = inverse_fft(r, i, lane, roots)
    gl.barrier()
    write_fft(S, r, i, row, lane, pair)
    gl.barrier()
    store_spectrum(S, Y, pid * 4, 0, 8192)
    store_spectrum(S, Y, pid * 4, 32, 256)

@g.jit
def input_fft(X, Y, CR, SI, Q):
    for pid in range(gl.program_id(0), 1568, 53):
        input_tile(X, Y, CR, SI, Q, pid)
        gl.barrier()

@g.jit
def tail_gap(tq, q2l, n, sa, sb, Y: gl.constexpr, G0: gl.constexpr, G1: gl.constexpr, G2: gl.constexpr):
    return tq * Y - q2l * n * G0 - sa * G1 + sb * (2 * G2)

@g.jit
def tail_score(tq, q2l, n, sa, sb):
    h = tail_gap(tq, q2l, n, sa, sb, 1.2566370614359172, 0.13931047194843177, 0.5916938677232297, -0.32130639967764973)
    h = gl.maximum(h, tail_gap(tq, q2l, n, sa, sb, 2.190385230526374, 0.49486415759499397, 2.5623767502006114, -1.6905034041375049))
    h = gl.maximum(h, tail_gap(tq, q2l, n, sa, sb, 2.661583699820717, 0.8757863001449705, 6.1123128691301085, -4.763659485346498))
    h = gl.maximum(h, tail_gap(tq, q2l, n, sa, sb, 2.8993651539804666, 1.246083969184268, 12.734572500515707, -11.087452587951509))
    h = gl.maximum(h, tail_gap(tq, q2l, n, sa, sb, 3.0193570971355412, 1.6046703644320361, 25.577988959406248, -23.762755472053552))
    h = gl.maximum(h, tail_gap(tq, q2l, n, sa, sb, 3.0799087767146287, 1.9556334531017263, 50.86718883989294, -48.96220932731485))
    h = gl.maximum(h, tail_gap(tq, q2l, n, sa, sb, 3.110465044105932, 2.3022969144899386, 100.89396632550476, -98.94238090535806))
    return gl.maximum(h, tail_gap(tq, q2l, n, sa, sb, 3.1258846903218442, 2.6466729742071964, 199.98363263680022, -198.00818378256267))

@g.jit
def select_tail(P, Q, Out, F, N: gl.constexpr, O: gl.constexpr, Z: gl.constexpr, MARGIN: gl.constexpr, BS: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [1], [0])
    i = gl.program_id(0) * BS + gl.arange(0, BS, layout=layout)
    q = (gl.load(Q + 128) / 8388608.0) * (gl.load(Q + i // (O * O), i < N, other=1) / 131072.0)
    p = ()
    for j in gl.static_range(8):
        p += (gl.load(P + j * N + i, i < N, other=0),)
    a, b = (p[0] * p[0],), (p[0] * 0.0,)
    for j in gl.static_range(1, 8):
        a += (p[j - 1] * p[j - 1] + p[j] * p[j],)
        b += (p[j - 1] * p[j],)
    v = ()
    for j in gl.static_range(8):
        v += (a[j] + b[j],)
    sa, sb = a[0], b[0]
    for j in gl.static_range(1, 8):
        sa = sa + a[j]
        sb = sb + b[j]
    n = gl.full((BS,), 8.0, gl.float32, layout)
    tol = gl.maximum(0.001 * (1 + gl.abs(p[7])) - MARGIN, 1e-9)
    tq = tol * gl.sqrt(q) * 79088554.68687628
    q2l = q * 32768.0
    thr = q * (Z * Z * 16384.0)
    bits = gl.full((BS,), 0, gl.int32, layout)
    use = tail_score(tq, q2l, n, sa, sb) < thr
    while gl.max(use.to(gl.int32), 0) != 0:
        largest = v[7]
        for j in gl.static_range(6, -1, -1):
            largest = gl.maximum(v[j], largest)
        which = gl.full((BS,), 7, gl.int32, layout)
        asel, bsel = a[7], b[7]
        for j in gl.static_range(6, -1, -1):
            take = v[j] == largest
            which = gl.where(take, j, which)
            asel = gl.where(take, a[j], asel)
            bsel = gl.where(take, b[j], bsel)
        bits |= gl.where(use, 1 << which, 0)
        sa -= asel
        sb -= bsel
        n -= 1.0
        use = use & (n > 0) & (tail_score(tq, q2l, n, sa, sb) < thr)
        remaining = ()
        for j in gl.static_range(8):
            remaining += (gl.where(which == j, -1.0, v[j]),)
        v = remaining
    gl.store(Out + i, p[7], i < N)
    col = i % O
    right = (col >= 112).to(gl.int32)
    bucket = i // (75*O) * 2 + right
    code = i // O % 75 * 113 + col - right * 112
    pos = gl.atomic_add(F + bucket, gl.full((BS,), 1, gl.int32, layout), mask=bits != 0, sem="relaxed")
    gl.store(F + 768 + bucket*8480 + pos, (bits << 16) | code, bits != 0)

@lru_cache(None)
def pack_plan():
    defs = dict(B=1, C=128, S=256, K=32, O=225, GC=8, PH=75, PW=113, SEG=1)
    return cuda_runtime().build(REPAIR_SRC, "pack_lists", defs.items()), 768, 256, 115200

def prepare_segments(data):
    t = 64
    x, w, out = data
    b, c, s, _ = x.shape
    k = w.shape[-1]
    step = t - k + 1
    nt = (s - k + step) // step
    m = b * nt * nt
    freq = t * (t // 2 + 1)
    xf = torch.empty((freq, m, c), device=x.device, dtype=torch.complex64)
    cr, si = fft_twiddles(x.device)
    q = x.new_zeros(129)
    fn, tw = prep_plan(x.device)
    wr, wi = x.new_empty((2, freq, c, c))
    args = [ctypes.c_void_p(a.data_ptr()) for a in (w, tw, wr, wi, q, x, xf, cr, si, q)]
    cuda_runtime().launch(fn, 132, 512, 131136, args + [ctypes.c_void_p()] * 2)
    yf = torch.empty((freq, 8, m, c), device=x.device, dtype=torch.complex64)
    prefix_eight[1, 2, freq](xf.view(torch.float32), wr, wi, yf.view(torch.float32), m, num_warps=4, num_stages=2)
    prefixes = torch.empty((8, *out.shape), device=x.device, dtype=out.dtype)
    lists = x.new_empty(768*(1+8480+32+120*32), dtype=torch.int32)
    lists[:768].zero_()
    inverse_2d[(m * c // 4, 8)](yf.view(torch.uint64), prefixes, cr, si, m * c, c, out.shape[-1], nt, out.numel(), num_warps=4, num_stages=1, maxnreg=128)
    select_tail[(out.numel() // 32,)](prefixes, q, out, lists, out.numel(), out.shape[-1], 5.85, 0.0, 32, num_warps=1)
    cuda_runtime().launch(*pack_plan(), [ctypes.c_void_p(lists.data_ptr())])
    return prefixes, lists

def custom_kernel(data):
    x, w, out = data
    ranked = x.shape == (1, 128, 256, 256) and w.shape[-1] == 32
    prefixes, lists = prepare_segments(data) if ranked else (None, None)
    plan = repair_plan(*x.shape[:3], w.shape[-1], ranked)
    args = [ctypes.c_void_p(t.data_ptr() if t is not None else 0) for t in (x, w, out, lists, prefixes)]
    cuda_runtime().launch(*plan, args)
    return out
