import re
from ctypes import c_ubyte
from concurrent.futures import ThreadPoolExecutor
from functools import cache, partial
import numpy as np
import torch
from triton import cdiv, jit, language as tl
from triton.backends.nvidia.driver import wrap_handle_tensordesc
from triton.compiler.compiler import make_backend
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import inline_asm_elementwise as asm
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout, allocate_tensor_memory, fence_async_shared, get_tmem_reg_layout, mbarrier, tcgen05_mma, tma)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
from triton.runtime import driver

@jit
def tiled(a, b, c, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, B: tl.constexpr, D: tl.constexpr):
    r, s = tl.program_id(0) * B + tl.arange(0, B), tl.program_id(1) * B + tl.arange(0, B)
    total = tl.full((B, B), 0, tl.float32)
    for step in range(K // D):
        k = step * D + tl.arange(0, D)
        total = tl.dot(tl.load(a + (r % M)[:, None] * K + k[None, :]),
                       tl.load(b + k[:, None] * N + (s % N)[None, :]), total)
    tl.store(c + r[:, None] * N + s[None, :], total, (r[:, None] < M) & (s[None, :] < N))

accumulator = gl.constexpr(TensorMemoryLayout((128, 256), 1, (2, 1), True))
store_layout = gl.constexpr(get_tmem_reg_layout(gl.float32, (256, 32), TensorMemoryLayout((128, 32), 1, (2, 1), True),
                                                4, cga_layout=[(1, 0)]))

@gluon.jit
def load_stage(a, b, left, right, ready, used, m, n, k, step, parts: gl.constexpr = 1):
    slot = step % 6
    if used is not None:
        mbarrier.wait(used.index(slot), (step // 6 & 1) ^ 1)
    bar = ready.index(slot)
    mbarrier.expect(bar, 32768)
    tma.async_copy_global_to_shared(a, [m, k * 64], bar, left.index(slot), multicast=True)
    for side in gl.static_range(parts):
        tma.async_copy_global_to_shared(b, [k * 64, n + side * 128], bar, right.index(parts * slot + side), multicast=True)

@gluon.jit
def coords(tile):
    return (tile // 160 * 8 + tile % 8) * 256, (tile // 8 % 20) * 256

@gluon.jit
def first_tile(cluster, lo, hi):
    word = gl.where(cluster < 37, lo, hi)
    bit = gl.full((), 1, gl.int64) << gl.where(cluster < 37, cluster, cluster - 37)
    prefix = asm("popc.b64 $0, $1;", "=r,l", [word & (bit - 1)], gl.int32, True, 1)
    rank = prefix + ((word >> 37).to(gl.int32) & 63)
    return gl.where((word & bit) != 0, rank, 80 + cluster - rank)

@gluon.jit
def producer(a, b, narrow, left, right, strips, ready, used, released, plan, low_mask, high_mask):
    first = first_tile(gl.program_id(0), low_mask, high_mask)
    row, seq = plan + gl.program_id(0) * 30, 4
    for j in range(5):
        unit = row + j * 6
        m, n = coords(gl.load(unit, j > 0, first))
        lo, hi = gl.load(unit + 1, j > 0, 4), gl.load(unit + 2, j > 0, 64) - gl.where(j == 4, 4, 0)
        if j > 0:
            mbarrier.wait(released.index(j & 1), (j >> 1 & 1) ^ 1)
        for k in range(lo, hi):
            load_stage(a, b, left, right, ready, used, m, n, k, seq)
            seq += 1
    m, n = coords(gl.load(row + 24))
    for i in range(4):
        load_stage(a, narrow, left, strips, ready, used, m, n, 60 + i, seq + i, 2)

@gluon.jit
def compute(left, right, strips, ready, used, sums, complete, plan, gates):
    row, seq = plan + gl.program_id(0) * 30, 0
    for j in range(5):
        unit = row + j * 6
        start, end = gl.load(unit + 1, j > 0, 0), gl.load(unit + 2, j > 0, 64)
        rank = asm("mov.u32 $0, %cluster_ctarank;", "=r", [], gl.int32, True, 1)
        gated = (rank == 0) & (gl.load(unit - 1, j > 0, 1000) < 1000)
        full = end - start == 64
        for k in range(start, end - gl.where(j == 4, 4, 0)):
            s = seq % 6
            mbarrier.wait(ready.index(s), seq // 6 & 1)
            offset = k - start
            gate = gl.where(full, (offset >> 1) - 1, offset)
            mbarrier.arrive(gates.index(gate & 7), pred=gated & (gate >= 0) & (gate < 8) & (~full | (offset % 2 == 0)))
            tcgen05_mma(left.index(s), right.index(s), sums.index(j & 1), multicast=True, use_acc=k != 0,
                        mbarriers=[used.index(s), complete.index(j & 1)], mbarrier_preds=[k >= 0, k == end - 1])
            seq += 1
    for side in gl.static_range(2):
        dst = sums.index(0).slice(128 * side, 128)
        for i in range(4):
            s = (seq + i) % 6
            if side == 0:
                mbarrier.wait(ready.index(s), (seq + i) // 6 & 1)
            tcgen05_mma(left.index(s), strips.index(2 * s + side), dst, multicast=True,
                        mbarriers=[complete.index(2 * side)], mbarrier_preds=[i == 3])

@gluon.jit
def thread0(ptr, code: gl.constexpr):
    asm("{ .reg .pred p; mov.u32 $0, %tid.x; setp.eq.u32 p, $0, 0; " + code + " }", "=r,l", [ptr], gl.int32, False, 1)

@gluon.jit
def store_tile(tile, buffers, target, m, n, delay, gates, complete, last):
    depth: gl.constexpr = buffers.shape[0]
    for i in gl.static_range(8):
        if i == 4 and buffers.dtype == gl.float16:
            mbarrier.wait(complete.index(2), 0, pred=last)
        mbarrier.wait(gates.index(i), 1 if buffers.dtype == gl.float32 else 0, pred=(delay > 0) & (delay < 1000))
        if i > 0:
            asm("{ .reg .pred p; setp.ne.u32 p, $1, 0; @p nanosleep.u32 $1; mov.u32 $0, $1; }",
                "=r,r", [gl.where(delay == 1000, delay, 0)], gl.int32, False, 1)
        chunk = tile.slice(i * 32, 32).load(store_layout).to(buffers.dtype)
        tma.store_wait(depth - 1)
        buffers.index(i % depth).store(chunk)
        fence_async_shared()
        tma.async_copy_shared_to_global(target, [m, n + 32 * i], buffers.index(i % depth))

@gluon.jit
def finish(c, relay, sums, complete, released, plan, arrivals, flags, gates):
    buffers = gl.allocate_shared_memory(gl.float16, [4, 256, 32], c.layout)
    partials = buffers._reinterpret(gl.float32, [2, 256, 32], relay.layout)
    pid, rank = gl.program_id(0), asm("mov.u32 $0, %cluster_ctarank;", "=r", [], gl.int32, True, 1)
    for j in range(5):
        unit = plan + pid * 30 + j * 6
        m, n = coords(gl.load(unit))
        send, restore, delay = gl.load(unit + 3), gl.load(unit + 4), gl.load(unit + 5)
        tile = sums.index(j & 1)
        mbarrier.wait(complete.index(j & 1), j >> 1 & 1)
        if send >= 0:
            store_tile(tile, partials, relay, send * 256, 0, delay, gates, complete, False)
            thread0(flags + rank + 2 * send, "cp.async.bulk.wait_group 0; bar.sync 14, 128; @p st.release.gpu.global.u32 [$1], 1;")
        else:
            store_tile(tile, buffers, c, m, n, delay, gates, complete, j == 4)
        if restore >= 0:
            thread0(flags + rank + 2 * restore, "@!p bra HAVE; NEXT: atom.acquire.gpu.global.exch.b32 $0, [$1], 0; "
                                                "setp.eq.u32 p, $0, 0; @p bra NEXT; HAVE: cp.async.bulk.wait_group.read 0; "
                                                "bar.sync 14, 128; fence.proxy.async.global;")
            for i in gl.static_range(9):
                if i < 8:
                    bar = arrivals.index(i % 2)
                    mbarrier.expect(bar, 16384)
                    tma.async_copy_global_to_shared(relay, [restore * 256, i * 32], bar, partials.index(i % 2))
                if i > 0:
                    mbarrier.wait(arrivals.index((i - 1) % 2), ((i - 1) // 2) & 1)
                    chunk = partials.index((i - 1) % 2).load(store_layout)
                    fence_async_shared()
                    tile.slice((i - 1) * 32, 32).store(chunk)
            asm("tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync; "
                "bar.sync 14, 128; mov.u32 $0, 0;", "=r", [], gl.int32, False, 1)
        mbarrier.arrive(released.index(j & 1))
    tma.store_wait(0)
    thread0(flags + 100 + 2 * (pid * 2 + rank), "{ .reg .b64 t; mov.u64 t, %globaltimer; @p st.global.b64 [$1], t; }")

@gluon.jit
def signals(count: gl.constexpr, cluster: gl.constexpr = False):
    slots = mbarrier.allocate_mbarrier(batch=count, two_ctas=cluster)
    for s in gl.static_range(count):
        mbarrier.init(slots.index(s), count=1)
    return slots

@gluon.jit
def gemm(a, b, narrow, c, relay, plan, flags, lo, hi):
    left = gl.allocate_shared_memory(gl.float16, [6, 256, 64], a.layout)
    right = gl.allocate_shared_memory(gl.float16, [6, 64, 256], b.layout)
    strips = right._reinterpret(gl.float16, [12, 64, 128], narrow.layout)
    ready, used, complete = signals(6, True), signals(6), signals(3)
    released, arrivals, gates = signals(2), signals(2), signals(8)
    mbarrier.sync_cluster_init()
    tile = first_tile(gl.program_id(0), lo, hi)
    for s in gl.static_range(4):
        load_stage(a, b, left, right, ready, None, (tile & 7) * 256, (tile >> 3) * 256, s, s)
    sums = allocate_tensor_memory(gl.float32, [2, 256, 256], accumulator)
    gl.warp_specialize([(finish, (c, relay, sums, complete, released, plan, arrivals, flags, gates)),
                        (producer, (a, b, narrow, left, right, strips, ready, used, released, plan, lo, hi)),
                        (compute, (left, right, strips, ready, used, sums, complete, plan, gates))], [1, 1], [64, 64])

def pipeline(ptx):
    ptx = ptx.replace("cta_group::2.shared::cta.global", "cta_group::1.shared::cta.global")
    pre, rest = re.split(r"@%p\d+ fence\.mbarrier_init\.release\.cluster\s*;", ptx)
    init = r"@%p\d+ mbarrier\.init\.shared::cta\.b64 \[(%r\d+)\], 1;"
    offsets = dict(re.findall(r"add\.s32\s+(%r\d+), %r\d+, (\d+);", pre))
    bars = sorted({int(offsets[key]) for key in re.findall(init, pre)})
    if len(bars) != 27 or bars[-1] >= bars[0] + 256:
        raise RuntimeError("barrier layout")
    bits = sum(1 << ((b - bars[0]) // 8) for b in bars)
    ptx = re.sub(init, "", pre) + f"""{{ .reg .u32 lane, pos, live; .reg .pred init;
       mov.u32 lane, %tid.x; bfe.u32 live, {bits}, lane, 1;
       setp.ne.u32 init, live, 0;
       mov.b32 pos, global_smem; mad.lo.u32 pos, lane, 8, pos;
       @init mbarrier.init.shared::cta.b64 [pos+{bars[0]}], 1;
       @init fence.mbarrier_init.release.cluster; }}""" + rest
    front, workers = ptx.split("setmaxnreg.dec", 1)
    ptx = front + "setmaxnreg.dec" + re.sub(r"@(%p\d+) mbarrier\.arrive\.shared::cta\.b64 _, \[(%r\d+)\];",
        r"{ .reg .u32 peer; mov.u32 peer, 1; mapa.shared::cluster.u32 peer, \2, peer; "
        r"@\1 mbarrier.arrive.shared::cluster.b64 _, [peer]; \g<0> }", workers)
    edge = re.search(r"setp\.lt\.u32\s+(%p\d+), %r\d+, 4;.*?@\1 bra\s+\S+;\n", ptx, re.S).end()
    sync = "barrier.cluster.arrive.relaxed.aligned; barrier.cluster.wait.aligned;\n"
    ptx = ptx[:edge] + sync + ptx[edge:]
    regs = re.search(r"setmaxnreg\.inc[^;]+;", ptx)[0]
    alloc = re.search(r"@%p\d+ tcgen05\.alloc.*?relinquish_alloc_permit[^;]+;", ptx, re.S)[0]
    before, after = ptx.replace(regs, "", 1).replace(alloc, "").split("st.shared.b32", 1)
    body, tail, _ = after.rsplit("barrier.sync", 2)
    free = re.search(r"@%p\d+ tcgen05\.dealloc[^;]+;", tail)[0]
    body = re.sub(r"barrier\.sync\s+1;\s*setmaxnreg\.inc[^;]+;(?=\s*(?:bra\.uni|\$L__BB))", "ret;", body)
    free = "tcgen05.fence::before_thread_sync; " + sync + "tcgen05.fence::after_thread_sync; " + free
    body, stamp = re.split(r"cp\.async\.bulk\.wait_group\.read\s+0;\s*bar\.sync\s+0, 128;", body)
    exit_code = free + "\ncp.async.bulk.wait_group.read 0;" + stamp + ptx[ptx.rindex("\n$L__BB"):]
    return before + regs + alloc.replace("]", "+196608]") + "st.shared.b32" + body + exit_code

def compile_gemm(a, b, c, plan, mailbox, flags, masks):
    def desc(x, shape, split=(1, 0), dtype=gl.float16):
        return TensorDescriptor.from_tensor(x, shape, gl.NVMMASharedLayout.get_default_for(shape, dtype, cga_layout=[split]))
    left, right, narrow, out = desc(a, [256, 64]), desc(b, [64, 256], (0, 1)), desc(b, [64, 128], (0, 1)), desc(c, [256, 32])
    args = (left, right, narrow, out, desc(mailbox, [256, 32], dtype=gl.float32), plan, flags, *masks)
    kernel = gemm.warmup(*args, grid=(74,), num_ctas=2, num_warps=4)
    meta, calibration = kernel.metadata, pipeline(kernel.asm["ptx"])
    plain = re.sub(r"^.*mov.u64 t, %globaltimer;.*$", "", calibration, flags=re.M)
    assemble = partial(make_backend(meta.target).make_cubin, metadata=meta, opt=meta, capability=meta.target.arch)
    with ThreadPoolExecutor(2) as pool:
        fit, binary = (driver.active.utils.load_binary(kernel.name, blob, meta.shared, driver.active.get_current_device())
                       for blob in pool.map(assemble, (calibration, plain)))
    def promote(*params, launch=driver.active.utils.launch):
        for tensor_map in params[-1][:15:5]:
            c_ubyte.from_address(id(tensor_map) + type(tensor_map).__basicsize__ - 128 + 10).value |= 2
        launch(*params)
    kernel.run.launch = wrap_handle_tensordesc(promote, kernel.src.signature, meta.tensordesc_meta)
    def run(a, b, c, binary=binary):
        left.base, right.base, narrow.base, out.base = a, b, b, c
        kernel.run(74, 1, 1, 0, binary[1], kernel.packed_metadata, None, None, None, *args)
        left.base = right.base = narrow.base = out.base = None
    return partial(run, binary=fit), run

@gluon.jit
def locality(data, times, count):
    lane = gl.arange(0, 256, layout=gl.BlockedLayout([1], [32], [4], [0], [(1,)]))
    p, offset = gl.program_id(0) + lane * count, lane * 0
    start = asm("mov.u32 $0, %clock;", "=r", [], gl.int32, False, 1)
    for _ in range(128):
        offset = gl.load(data + p * 4096 + offset, p < 74, 0, cache_modifier=".cg")
    gl.store(times + 74 + p, offset, p < 74)
    gl.store(times + p, asm("mov.u32 $0, %clock;", "=r", [], gl.int32, False, 1) - start, p < 74)

def domains(device, cold):
    links = (torch.arange(128, device=device, dtype=torch.int32) + 37) % 128 * 32
    data = links[:, None].expand(128, 32).repeat(74, 1)
    times = torch.empty((7, 148), device=device, dtype=torch.int32)
    kernel = locality.warmup(data, times[0], 74, grid=(74,), num_ctas=2, num_warps=4)
    kernel.metadata = kernel.metadata._replace(shared=204800)
    packed = make_backend(kernel.metadata.target).pack_metadata(kernel.metadata)
    for row in times:
        cold.fill_(42)
        for count in (1, 74):
            kernel.run(count, 1, 1, 0, kernel.function, packed, None, None, None, data, row, count)
    latency = np.median(times.cpu().numpy()[:, :74], axis=0)
    order = latency.argsort()
    size = 34 + np.diff(latency[order])[33:40].argmax()
    first, second = sorted(map(np.sort, np.split(order, [size])), key=len)
    hi, lo = divmod(sum(1 << int(p) for p in first), 1 << 37)
    tiles, tails = np.empty((74, 4), np.int32), []
    for ids, offset in ((first, 0), (second, 80)):
        full, tail = np.split(np.r_[:80, 160:240] + offset, [4 * len(ids)])
        tiles[ids] = full.reshape(4, -1).T
        tails.extend(tail)
    return (1 << 48 | lo, 1 << 48 | hi | lo.bit_count() << 37), tiles, tails

def schedule(cost, tiles, tails, initial):
    x, y, z = (ids[cost[ids].argsort()] for ids in np.split(np.arange(74), [26, 50]))
    triples, quads = np.stack((x[:22], y[:22], z[:22])), np.stack((x[22:24], x[24:], y[22:], z[22:]))
    lengths = np.empty(74, int)
    for chains in (triples, quads):
        if initial:
            lengths[chains] = [[21], [22], [21]] if len(chains) == 3 else 16
            continue
        for group in (*chains, *chains):
            order = (cost[chains].sum(0) - cost[group]).argsort()
            group[order] = group[(-cost[group]).argsort()]
        spare = 64 - 12 * len(chains)
        finish = (cost[chains.T, None] + np.arange(spare)).reshape(chains.shape[1], -1)
        picks = finish.argsort(1)[:, :spare] // spare
        lengths[chains.T] = 12 + (picks[:, :, None] == np.arange(len(chains))).sum(1)
    rows, slot = [[[tile, 0, 64, -1, -1, 1000] for tile in row] for row in tiles], 0
    for tile, chain in zip(tails, (*triples.T, *quads.T)):
        for j, (p, end) in enumerate(zip(chain, lengths[chain].cumsum()), 5 - len(chain)):
            rows[p].insert(j, [tile, end - lengths[p], end, slot if j < 4 else -1, -1, 1])
            rows[p][j - 1][5], rows[p][4][5] = 1, 0
            if p != chain[0]:
                rows[p][j - 2][4] = slot - 1
            slot += j < 4
    return torch.from_numpy(np.array(rows, np.int32)), lengths

@cache
def prepare(device):
    gen, empty = torch.Generator(device=device).manual_seed(4709), partial(torch.empty, device=device)
    batches = [tuple(empty((4096, n), dtype=torch.float16) for n in (4096, 5120, 5120)) for _ in range(8)]
    plan, relay = empty((74, 5, 6), dtype=torch.int32), empty((50 * 256, 256), dtype=torch.float32)
    flags = torch.zeros(396, device=device, dtype=torch.int32)
    end = flags[100:].view(torch.int64).view(74, 2)
    cold = empty(256 << 20, dtype=torch.uint8)
    masks, tiles, tails = domains(device, cold)
    measure, run = compile_gemm(*batches[0], plan, relay, flags, masks)
    cost, fits = np.zeros(74), []
    for gain in (1, .8, .6, .5, .5, .5, 0):
        table, lengths = schedule(cost, tiles, tails, initial=not fits)
        plan.copy_(table)
        samples = []
        for a, b, c in batches * 4:
            a.uniform_(generator=gen)
            b.uniform_(generator=gen)
            torch.cuda.synchronize()
            cold.fill_(42)
            measure(a, b, c)
            samples.append(end.cpu().numpy().max(1))
        times = (np.array(samples) - samples[0][0]).mean(0)
        fits.append((times.max() - np.median(times), table))
        if gain:
            cost += gain * ((times - times.mean()) / 320 + 1536 / 74 - lengths - cost)
    plan.copy_(min(fits, key=lambda fit: fit[0])[1])
    return run

def custom_kernel(data):
    a, b, c = data
    (m, k), n = a.shape, b.shape[1]
    if m == k == 4096 and n == 5120:
        prepare(a.device)(a, b, c)
    else:
        tile, depth = (128, 64) if min(m, n) >= 512 and k % 64 == 0 else (64, 16)
        tiled[(cdiv(m, tile), cdiv(n, tile))](a, b, c, m, n, k, tile, depth, num_warps=tile // 32)
    return c
