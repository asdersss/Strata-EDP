// q4_qsa_prefill.cu - see q4_qsa_prefill.hpp.
//
// BF16 MMA scoring and partitioned radix top-k for q4-lite prefill, adapted from jesdga95/basalt (MIT):
//   src/models/qwen4exp/kernels/qsa_select_scores.cuh  (qsa_block_scores_bf16, m16n8k16.f32.bf16.bf16.f32)
//   src/models/qwen4exp/kernels/qsa_topk_part.cu       (qsa_block_topk_part)
// Basalt itself adapted those kernels from NInfer (Apache-2.0).  The scan below is a warp shuffle, not CUB,
// so the same source compiles on CUDA 12.9, CUDA 13.0 and HIP.
#include "q4_qsa_prefill.hpp"

#include "strata/kernels/qsa.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>

namespace strata::q4lite::gpu {
namespace {

namespace K = strata::kernels;

constexpr int IDX_DIM = 128, IDX_HEADS = 4, R = 4;
constexpr int BF_QT = 32;
constexpr int BF_NB = 64;
constexpr int BF_KS = IDX_DIM + 8;
constexpr int BF_SMEM = 2 * BF_NB * BF_KS * (int) sizeof(uint16_t);

constexpr int PT = 256;
constexpr int PART = kQsaTopkPartBlocks;
constexpr int PITEMS = PART / PT;
constexpr int KMAX = kQsaTopkKMax;
constexpr int RB = 4;
constexpr int FAN = kQsaTopkFan;

bool env_off(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '0' && v[1] == '\0';
}

}  // namespace

bool q4_qsa_bf16_on() {
    static const bool on = !env_off("STRATA_Q4_QSA_BF16");
    return on;
}
bool q4_qsa_topk_part_on() {
    static const bool on = !env_off("STRATA_Q4_QSA_TOPK_PART");
    return on;
}
bool q4_qsa_l2win_on() {
    static const bool on = !env_off("STRATA_Q4_QSA_L2WIN");
    return on;
}

#if !defined(STRATA_USE_HIP)

namespace {

__device__ __forceinline__ uint32_t order_bits(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
__device__ __forceinline__ uint64_t block_key(float s, int b) {
    return ((uint64_t) order_bits(s) << 32) | (uint32_t) (0xffffffffu - (uint32_t) b);
}
__device__ __forceinline__ int key_id(uint64_t k) { return (int) (0xffffffffu - (uint32_t) k); }

__device__ __forceinline__ unsigned warp_or_u32(unsigned v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v |= __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ unsigned warp_max_u32(unsigned v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = max(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// Exclusive sum of `val` across the CTA.  All 256 threads must call it.  `s_warp` holds 33 ints
// and is 16-byte aligned.  Lane 31 stores the warp total at index `warp`, byte offset `warp * 4`.
// The buffer sits outside the histogram union: `differences[tid / 32]` is the same union base, and
// a compiler that forms that address as `tid >> 3` is only right for lanes below 8.  Reusing that
// address for the lane-31 store writes `base + warp * 4 + 3`, a misaligned shared store.
__device__ int block_exclusive_sum(int val, int* s_warp, int* total_out) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    int x = val;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int w = (lane < nwarps) ? s_warp[lane] : 0;
        int z = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += y;
        }
        if (lane < nwarps) s_warp[lane] = z - w;
        if (lane == nwarps - 1) s_warp[32] = z;
    }
    __syncthreads();
    const int exclusive = s_warp[warp] + x - val;
    if (total_out) *total_out = s_warp[32];
    __syncthreads();
    return exclusive;
}

struct Storage {
    union {
        int histogram[4][256];
        unsigned differences[16];
        uint64_t ties[512];
    } temp;
    uint64_t prefix, anchor, mask;
    int shift, remaining, selected_count;
    alignas(16) int warp_scan[33];
};
static_assert(alignof(Storage) >= 16, "scan buffer stays 16-byte aligned");
static_assert(offsetof(Storage, warp_scan) % 16 == 0, "warp_scan starts 16-byte aligned");
static_assert(sizeof(Storage::warp_scan) == 33 * sizeof(int), "scan holds 8 warp totals and the block total");

template <int Items, class Store>
__device__ void select_topk(uint64_t (&keys)[Items], int count, int K, Storage& s, Store store) {
    constexpr int Bits = 8, Bins = 256, Copies = 4;
    const int tid = threadIdx.x;
    if (count <= K) {
        int kept = 0;
#pragma unroll
        for (int j = 0; j < Items; ++j) kept += keys[j] != 0;
        int rank = block_exclusive_sum(kept, s.warp_scan, nullptr);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < Items; ++j)
            if (keys[j]) store(rank++, keys[j]);
        return;
    }
    if (tid == 0) {
        uint64_t a = 0;
        for (int j = 0; j < Items && !a; ++j) a = keys[j];
        s.anchor = a;
    }
    __syncthreads();
    if (s.anchor == 0) {
        __syncthreads();
        uint64_t mine = 0;
#pragma unroll
        for (int j = 0; j < Items; ++j)
            if (!mine && keys[j]) mine = keys[j];
        if (mine) atomicMax((unsigned long long*) &s.anchor, (unsigned long long) mine);
        __syncthreads();
    }
    const uint64_t anchor = s.anchor;
    uint64_t difference = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j)
        if (keys[j]) difference |= keys[j] ^ anchor;
    const unsigned low = warp_or_u32((unsigned) difference);
    const unsigned high = warp_or_u32((unsigned) (difference >> 32));
    __syncthreads();
    if ((tid & 31) == 0) {
        const int warp = tid >> 5;
        s.temp.differences[warp] = low;
        s.temp.differences[8 + warp] = high;
    }
    __syncthreads();
    if (tid < 32) {
        const unsigned lo = warp_or_u32(tid < 8 ? s.temp.differences[tid] : 0u);
        const unsigned hi = warp_or_u32(tid < 8 ? s.temp.differences[8 + tid] : 0u);
        if (tid == 0) {
            s.shift = ((hi ? 63 - __clz(hi) : 31 - __clz(lo)) / Bits) * Bits;
            s.mask = s.shift >= 64 - Bits ? 0 : (~uint64_t(0) << (s.shift + Bits));
            s.prefix = anchor & s.mask;
            s.remaining = K;
            s.selected_count = -1;
        }
    }
    __syncthreads();
    for (int shift = s.shift; shift >= 0; shift -= Bits) {
        for (int i = tid; i < Copies * Bins; i += PT) (&s.temp.histogram[0][0])[i] = 0;
        __syncthreads();
        const uint64_t mask = s.mask, prefix = s.prefix;
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            const uint64_t key = keys[j];
            if (key && (key & mask) == prefix) atomicAdd(&s.temp.histogram[(tid >> 5) % Copies][(key >> shift) & (Bins - 1)], 1);
        }
        __syncthreads();
        int histogram = 0;
#pragma unroll
        for (int c = 0; c < Copies; ++c) histogram += s.temp.histogram[c][tid];
        __syncthreads();
        int total = 0;
        const int below = block_exclusive_sum(histogram, s.warp_scan, &total);
        const int above = total - below - histogram;
        const int remaining = s.remaining;
        // Every thread must read the old remaining before the cutoff bin writes the new one.
        // Without this barrier a warp that already chose the bin stores s.remaining while another
        // warp is still reading it, and the next digit sees a torn count. Merge always takes this
        // path, which is why text past 16k tokens changed from run to run.
        __syncthreads();
        if (above < remaining && above + histogram >= remaining) {
            s.prefix |= (uint64_t) tid << shift;
            s.mask |= (uint64_t) (Bins - 1) << shift;
            s.remaining = remaining - above;
            s.selected_count = histogram;
        }
        __syncthreads();
        if (s.selected_count == s.remaining) break;
    }
    const uint64_t threshold = s.prefix;
    int kept = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) kept += keys[j] >= threshold && keys[j];
    int rank = block_exclusive_sum(kept, s.warp_scan, nullptr);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Items; ++j)
        if (keys[j] && keys[j] >= threshold) store(rank++, keys[j]);
}

template <int Items, class Store>
__device__ void select_topk_fast(uint64_t (&keys)[Items], int count, int K, Storage& s, Store store) {
    static_assert(Items <= 16, "partition holds at most 16 keys a thread");
    if (count <= K) {
        select_topk(keys, count, K, s, store);
        return;
    }
    const int tid = threadIdx.x, lane = tid % 32;
    unsigned highest = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) highest = max(highest, (unsigned) (keys[j] >> 32));
    highest = warp_max_u32(highest);
    if (lane == 0) s.temp.differences[tid >> 5] = highest;
    __syncthreads();
    if (tid < 32) {
        highest = warp_max_u32(tid < 8 ? s.temp.differences[tid] : 0u);
        if (tid == 0) s.anchor = highest > (4u << 23) ? highest - (4u << 23) : 0u;
    }
    __syncthreads();
    const unsigned base = (unsigned) s.anchor;
    const auto bin_for = [&](uint64_t key) {
        const unsigned score = (unsigned) (key >> 32);
        return min(255u, (max(base, score) - base) >> 17);
    };
    for (int i = tid; i < 4 * 256; i += PT) s.temp.histogram[i / 256][i % 256] = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Items; ++j)
        if (keys[j]) atomicAdd(&s.temp.histogram[(tid >> 5) % 4][bin_for(keys[j])], 1);
    __syncthreads();
    int n = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) n += s.temp.histogram[i][tid];
    __syncthreads();
    const int below = block_exclusive_sum(n, s.warp_scan, nullptr);
    const int above = count - below - n;
    if (above < K && above + n >= K) {
        s.shift = tid;
        s.remaining = K - above;
        s.selected_count = n;
    }
    __syncthreads();
    const unsigned cutoff = (unsigned) s.shift;
    const int boundary = s.selected_count, keep = s.remaining;
    __syncthreads();
    if (boundary > 128 && keep != boundary) {
        select_topk(keys, count, K, s, store);
        return;
    }
    unsigned in = 0, equal = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const unsigned bin = bin_for(keys[j]);
        if (keys[j] && (bin > cutoff || (keep == boundary && bin == cutoff))) in |= 1u << j;
        if (keys[j] && bin == cutoff && keep != boundary) equal |= 1u << j;
    }
    int rank = block_exclusive_sum((__popc(in) << 16) + __popc(equal), s.warp_scan, nullptr);
    __syncthreads();
    uint64_t* ties = s.temp.ties;
    int i = rank >> 16, t = rank & 65535;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (in & (1u << j)) store(i++, keys[j]);
        if (equal & (1u << j)) ties[t++] = keys[j];
    }
    if (keep == boundary) return;
    __syncthreads();
    if (tid < boundary) {
        const uint64_t key = ties[tid];
        int better = 0;
        for (int p = 0; p < boundary; ++p) better += ties[p] > key;
        if (better < keep) store(K - keep + better, key);
    }
}

struct Query {
    int n_kv, n_bid, width, K, tail_cells, last_cells;
};
__device__ __forceinline__ Query query_of(const int32_t* steps, int64_t qi) {
    const int32_t* st = steps + qi * K::kStepCount;
    Query q;
    q.n_kv = st[K::kStepNKv];
    q.n_bid = st[K::kStepNBid];
    q.width = st[K::kStepWidth];
    q.tail_cells = q.n_kv - q.n_bid * RB;
    const int from_complete = q.width - q.tail_cells;
    q.K = (from_complete + RB - 1) / RB;
    q.last_cells = from_complete - (q.K - 1) * RB;
    return q;
}

// Kept blocks as cells in ascending order.  `bits` has `bit_words` words and is indexed by the partition-local
// id `global_id - id_base`.  One partition passes id_base 0 and PART/32 words.  A merge passes id_base 0 and a
// bitmap wide enough for every complete block, up to 262144 blocks at a 1M-token context.  The scan writes
// global cell ids.  The smallest key gives its first last_cells cells; the tail block closes the row.
__device__ void emit_cells(const uint64_t* sel, const Query& q, unsigned* bits, int bit_words, int id_base,
                           unsigned long long& low, Storage& s, int32_t* out) {
    const int tid = threadIdx.x;
    int words = (q.n_bid - id_base + 31) / 32;
    if (words < 1) words = 1;
    if (words > bit_words) words = bit_words;
    for (int i = tid; i < words; i += PT) bits[i] = 0u;
    if (tid == 0) low = ~0ull;
    __syncthreads();
    for (int i = tid; i < q.K; i += PT) {
        const uint64_t key = sel[i];
        if (!key) continue;
        const int b = key_id(key);
        const int local = b - id_base;
        if (b < 0 || b >= q.n_bid || local < 0 || (local >> 5) >= bit_words) continue;
        atomicOr(&bits[local >> 5], 1u << (local & 31));
        atomicMin(&low, (unsigned long long) key);
    }
    __syncthreads();
    const int last = key_id((uint64_t) low);
    const int per = (words + PT - 1) / PT, w0 = tid * per, w1 = min(words, w0 + per);
    int c = 0;
    for (int w = w0; w < w1; ++w) c += __popc(bits[w]);
    const int run0 = block_exclusive_sum(c, s.warp_scan, nullptr);
    int run = run0;
    for (int w = w0; w < w1; ++w) {
        unsigned m = bits[w];
        while (m) {
            const int bit = __ffs(m) - 1;
            m &= m - 1;
            const int b = id_base + w * 32 + bit;
            int at = run * RB;
            if (b > last) at -= RB - q.last_cells;
            const int nc = b == last ? q.last_cells : RB;
            for (int k = 0; k < nc; ++k) out[at + k] = b * RB + k;
            ++run;
        }
    }
    const int head = q.width - q.tail_cells;
    for (int k = tid; k < q.tail_cells; k += PT) out[head + k] = q.n_bid * RB + k;
}

struct Selection {
    Storage s;
    uint64_t sel[KMAX];
    unsigned long long low;
};

__global__ void __launch_bounds__(PT) partition_kernel(const float* __restrict__ scores, const int32_t* __restrict__ steps,
                                                       int64_t max_blocks, int64_t cap, int parts,
                                                       uint64_t* __restrict__ cand, int32_t* __restrict__ ids) {
    __shared__ Selection m;
    __shared__ unsigned bits[PART / 32];   // emit bitmap of one partition: local ids 0..PART-1
    const int64_t qi = blockIdx.x / parts;
    const int part = blockIdx.x % parts;
    const Query q = query_of(steps, qi);
    int32_t* out = ids + qi * cap;
    const int tid = threadIdx.x;
    if (q.n_kv <= q.width) {
        if (part == 0)
            for (int j = tid; j < q.n_kv; j += PT) out[j] = j;
        return;
    }
    const int first = part * PART;
    if (first >= q.n_bid) return;
    const int count = min(PART, q.n_bid - first);
    const float* sc = scores + qi * max_blocks + first;
    uint64_t keys[PITEMS];
#pragma unroll
    for (int j = 0; j < PITEMS; ++j) {
        const int i = j * PT + tid;
        // Keys keep the global block id.  The shared emit below runs only when that id is also the local id.
        keys[j] = i < count ? block_key(__ldg(sc + i), first + i) : 0ull;
    }
    for (int r = tid; r < KMAX; r += PT) m.sel[r] = 0ull;
    __syncthreads();
    // A query longer than one partition is merged later.  Its block ids run past PART, and those ids do not
    // fit in `bits`.
    if (q.n_bid <= PART && part == 0) {
        select_topk_fast(keys, count, q.K, m.s, [&](int r, uint64_t k) {
            if ((unsigned) r < (unsigned) KMAX) m.sel[r] = k;
        });
        __syncthreads();
        emit_cells(m.sel, q, bits, PART / 32, 0, m.low, m.s, out);
    } else if (q.n_bid > PART) {
        uint64_t* dst = cand + ((int64_t) qi * parts + part) * KMAX;
        for (int r = tid; r < KMAX; r += PT) dst[r] = 0ull;
        __threadfence_block();
        __syncthreads();
        select_topk_fast(keys, count, q.K, m.s, [&](int r, uint64_t k) {
            if ((unsigned) r < (unsigned) KMAX) dst[r] = k;
        });
    }
}

template <int Items, bool Last>
__global__ void __launch_bounds__(PT) merge_kernel(const int32_t* __restrict__ steps, int64_t cap, int parts, int stride,
                                                   int groups, uint64_t* __restrict__ cand, unsigned* __restrict__ emit_bits,
                                                   int bit_words, int32_t* __restrict__ ids) {
    __shared__ Selection m;
    const int64_t qi = blockIdx.x / groups;
    const int group = blockIdx.x % groups;
    const Query q = query_of(steps, qi);
    if (q.n_kv <= q.width || q.n_bid <= PART) return;
    const int64_t span = (int64_t) stride * PART;
    const int qlists = (int) ((q.n_bid + span - 1) / span);
    const int lists = min(FAN, qlists - group * FAN);
    if (lists < (Last ? 1 : 2)) return;
    const int last_n = group * FAN + lists == qlists ? (int) min((int64_t) q.K, q.n_bid - (qlists - 1) * span) : q.K;
    const int count = (lists - 1) * q.K + last_n;
    uint64_t* src = cand + ((int64_t) qi * parts + (int64_t) group * FAN * stride) * KMAX;
    const int tid = threadIdx.x;
    uint64_t keys[Items];
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int i = j * PT + tid;
        const int p = i / q.K, r = i % q.K;
        keys[j] = i < count ? src[(int64_t) p * stride * KMAX + r] : 0ull;
    }
    if (Last) {
        for (int r = tid; r < KMAX; r += PT) m.sel[r] = 0ull;
        __syncthreads();
        select_topk(keys, count, q.K, m.s, [&](int r, uint64_t k) {
            if ((unsigned) r < (unsigned) KMAX) m.sel[r] = k;
        });
        __syncthreads();
        // Global ids, including ids >= PART.  The bitmap covers the query's complete blocks, not one partition.
        unsigned* bits = emit_bits + (int64_t) qi * bit_words;
        emit_cells(m.sel, q, bits, bit_words, 0, m.low, m.s, ids + qi * cap);
    } else {
        select_topk(keys, count, q.K, m.s, [&](int r, uint64_t k) {
            if ((unsigned) r < (unsigned) KMAX) src[r] = k;
        });
    }
}
constexpr int kItemsFew = (7 * KMAX + PT - 1) / PT;
constexpr int kItemsFan = (FAN * KMAX + PT - 1) / PT;
static_assert(kItemsFew == qsa_topk_merge_items(7), "last merge of at most 7 lists");
static_assert(kItemsFan == qsa_topk_merge_items(FAN), "merge of FAN lists");
static_assert(kItemsFew * PT >= 7 * KMAX && kItemsFan * PT >= FAN * KMAX, "merge threads cover every candidate key");

// Tail block n_bid: same arithmetic as qsa_block_scores (dead key, +1e9 when the tail has cells).
__global__ void __launch_bounds__(32) scores_tail_kernel(const float* __restrict__ dead, const float* __restrict__ q_idx,
                                                         const int32_t* __restrict__ steps, int64_t max_blocks,
                                                         float* __restrict__ out) {
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * K::kStepCount;
    const int64_t n_kv = st[K::kStepNKv], n_bid = st[K::kStepNBid];
    if (n_bid >= max_blocks) return;
    const int lane = threadIdx.x & 31;
    const float4 k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
    const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        score += d > 0.0f ? d : 0.0f;
    }
    if (lane == 0) {
        if (n_kv % R != 0) score += 1e9f;
        out[qi * max_blocks + n_bid] = score;
    }
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ uint32_t bf2(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}
__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

__global__ void __launch_bounds__(256, 2) block_scores_bf16_kernel(const float* __restrict__ pooled,
                                                                  const float* __restrict__ q_idx,
                                                                  const int32_t* __restrict__ steps, int64_t nq,
                                                                  int64_t max_blocks, int64_t reach,
                                                                  float* __restrict__ out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    extern __shared__ __align__(16) float bsm[];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.y * BF_QT;
    __shared__ int s_hi;
    if (t == 0) s_hi = 0;
    __syncthreads();
    if (t < BF_QT && q0 + t < nq) atomicMax(&s_hi, steps[(q0 + t) * K::kStepCount + K::kStepNBid]);
    __syncthreads();
    const int64_t hi = s_hi < reach ? s_hi : reach;
    const int64_t first = (int64_t) blockIdx.x * BF_NB, stride = (int64_t) gridDim.x * BF_NB;
    if (first >= hi) return;
    uint32_t qa[IDX_DIM / 16][4];
    int nbid[2];
    int64_t qrow[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = warp * 16 + gid + half * 8;
        qrow[half] = q0 + r / 4;
        nbid[half] = qrow[half] < nq ? steps[qrow[half] * K::kStepCount + K::kStepNBid] : 0;
        const float* qp = q_idx + (qrow[half] < nq ? qrow[half] : 0) * IDX_HEADS * IDX_DIM + (r % 4) * IDX_DIM;
#pragma unroll
        for (int k = 0; k < IDX_DIM / 16; ++k)
#pragma unroll
            for (int col = 0; col < 2; ++col) {
                float2 v = make_float2(0.f, 0.f);
                if (qrow[half] < nq) v = *reinterpret_cast<const float2*>(qp + k * 16 + lid * 2 + col * 8);
                qa[k][half + 2 * col] = bf2(v.x, v.y);
            }
    }
    uint16_t* ksm = reinterpret_cast<uint16_t*>(bsm);
    constexpr int PF = BF_NB * IDX_DIM / 4 / 256;
    float4 pf[PF];
    auto load = [&](int64_t b0) {
#pragma unroll
        for (int i = 0; i < PF; ++i) {
            const int e = i * 256 + t, row = e / (IDX_DIM / 4), c = (e % (IDX_DIM / 4)) * 4;
            pf[i] = b0 + row < hi ? __ldg(reinterpret_cast<const float4*>(pooled + (b0 + row) * IDX_DIM + c))
                                  : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    auto store = [&](int buf) {
        uint16_t* dst = ksm + buf * BF_NB * BF_KS;
#pragma unroll
        for (int i = 0; i < PF; ++i) {
            const int e = i * 256 + t, row = e / (IDX_DIM / 4), c = (e % (IDX_DIM / 4)) * 4;
            *reinterpret_cast<uint2*>(dst + row * BF_KS + c) = make_uint2(bf2(pf[i].x, pf[i].y), bf2(pf[i].z, pf[i].w));
        }
    };
    load(first);
    store(0);
    __syncthreads();
    int buf = 0;
    for (int64_t b0 = first; b0 < hi; b0 += stride) {
        const bool more = b0 + stride < hi;
        if (more) load(b0 + stride);
        const uint16_t* keys = ksm + buf * BF_NB * BF_KS;
        float acc[BF_NB / 8][4];
#pragma unroll
        for (int n = 0; n < BF_NB / 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
        for (int k = 0; k < IDX_DIM / 16; ++k) {
#pragma unroll
            for (int n = 0; n < BF_NB / 8; ++n) {
                const uint16_t* kr = keys + (n * 8 + gid) * BF_KS + k * 16 + lid * 2;
                mma_bf16(acc[n], qa[k], *reinterpret_cast<const uint32_t*>(kr), *reinterpret_cast<const uint32_t*>(kr + 8));
            }
        }
#pragma unroll
        for (int n = 0; n < BF_NB / 8; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float v = fmaxf(acc[n][j], 0.f);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                const int half = j / 2;
                const int64_t b = b0 + n * 8 + lid * 2 + (j & 1);
                if ((gid & 3) == 0 && qrow[half] < nq && b < nbid[half] && b < max_blocks)
                    out[qrow[half] * max_blocks + b] = v;
            }
        }
        if (more) store(1 - buf);
        __syncthreads();
        buf = 1 - buf;
    }
#else
    (void) pooled; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) reach; (void) out;
#endif
}

bool tc_device_ok() {
    static std::atomic<int> cc_major[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return false;
    }
    int major = cc_major[dev].load(std::memory_order_acquire);
    if (major == 0) {
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        cc_major[dev].store(major, std::memory_order_release);
    }
    return major >= 8;
}

struct TopkWs {
    uint64_t* cand = nullptr;
    uint64_t bytes = 0;
};
std::mutex g_mu;
std::map<int, TopkWs>& topk_ws() {
    static std::map<int, TopkWs> m;
    return m;
}

// Grow only.  cudaMalloc and cudaFree wait for the device, so a buffer that already fits is reused
// and a failed grow leaves the old buffer in place.
uint64_t* ensure_scratch(int dev, uint64_t need) {
    auto& ws = topk_ws()[dev];
    if (ws.cand && ws.bytes >= need) return ws.cand;
    if (need == 0) return ws.cand;
    uint64_t* fresh = nullptr;
    if (cudaMalloc((void**) &fresh, need) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    if (ws.cand) cudaFree(ws.cand);
    ws.cand = fresh;
    ws.bytes = need;
    return ws.cand;
}

}  // namespace

bool q4_qsa_scores_bf16_ready(const K::QsaShapes& s) {
    if (!q4_qsa_bf16_on()) return false;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R) return false;
    if (!tc_device_ok()) return false;
    static std::atomic<bool> attr[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return false;
    }
    if (!attr[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(block_scores_bf16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, BF_SMEM) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev].store(true, std::memory_order_release);
    }
    return true;
}

bool q4_qsa_scores_bf16(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                        int64_t max_blocks, const K::QsaShapes& s, float* scores, cudaStream_t stream,
                        int64_t active_blocks) {
    if (nq <= 0) return true;
    if (!q4_qsa_scores_bf16_ready(s)) return false;
    if (nq > 65535 * BF_QT) return false;
    int dev = 0;
    cudaGetDevice(&dev);
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    const int64_t tiles = (nq + BF_QT - 1) / BF_QT, stages = (reach + BF_NB - 1) / BF_NB;
    int64_t stripes = (4 * (int64_t) (sms > 0 ? sms : 64) + tiles - 1) / tiles;
    if (stripes > stages / 8) stripes = stages / 8;
    if (stripes < 1) stripes = 1;
    block_scores_bf16_kernel<<<dim3((unsigned) stripes, (unsigned) tiles), 256, BF_SMEM, stream>>>(
        pooled, q_idx, steps, nq, max_blocks, reach, scores);
    scores_tail_kernel<<<(unsigned) nq, 32, 0, stream>>>(dead, q_idx, steps, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "q4_qsa_scores_bf16: %s\n", cudaGetErrorString(e));
        return false;
    }
    return true;
}

bool q4_qsa_topk_part(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                      const K::QsaShapes& s, int32_t* ids, cudaStream_t stream, int64_t active_blocks) {
    if (!q4_qsa_topk_part_on()) return false;
    if (nq <= 0) return true;
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const int64_t parts = (reach + PART - 1) / PART;
    if (s.idx_block != RB || s.idx_top_k != 2048 || cap < K::qsa_selection_width(K::kTopkMaxCells, s) || reach > 0x7fffffff)
        return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    // reach is the last query's n_bid + 1, so this bitmap covers every complete block the launch can select.
    const int bit_words = parts > 1 ? qsa_topk_bit_words(reach) : 0;
    uint64_t* cand = nullptr;
    unsigned* emit_bits = nullptr;
    int64_t sub = nq;
    if (parts > 1) {
        // Hold scratch for the row stride, not the live reach.  The live bitmap grows by a word every
        // 32 blocks, and resizing it called cudaFree + cudaMalloc on nearly every window.  Those two
        // calls wait for the device, which spent the kernel win on the host.  `active_blocks` is already
        // known on the host; this path does not copy steps back.
        const int64_t hold = max_blocks > reach ? max_blocks : reach;
        const uint64_t per_q = qsa_topk_hold_bytes(1, hold);
        if (per_q == 0) return false;
        std::lock_guard<std::mutex> lock(g_mu);
        const uint64_t want = qsa_topk_hold_bytes(nq, hold);
        cand = ensure_scratch(dev, want);
        if (!cand) {
            // slice queries to whatever we can allocate, down to one query
            for (int64_t try_n = nq; try_n >= 1; try_n = try_n > 1 ? try_n / 2 : 0) {
                cand = ensure_scratch(dev, qsa_topk_hold_bytes(try_n, hold));
                if (cand) {
                    sub = try_n;
                    break;
                }
            }
        }
        if (!cand) return false;
        if (sub > 0x7fffffff / parts) sub = 0x7fffffff / parts;
        if (sub < 1) return false;
    }
    for (int64_t q0 = 0; q0 < nq; q0 += sub) {
        const int64_t n = nq - q0 < sub ? nq - q0 : sub;
        const int32_t* st0 = steps + q0 * K::kStepCount;
        const float* sc0 = scores + q0 * max_blocks;
        int32_t* ids0 = ids + q0 * cap;
        if (parts > 1) emit_bits = reinterpret_cast<unsigned*>(cand + (uint64_t) n * (uint64_t) parts * (uint64_t) KMAX);
        partition_kernel<<<(unsigned) (n * parts), PT, 0, stream>>>(sc0, st0, max_blocks, cap, (int) parts, cand, ids0);
        if (parts == 1) continue;
        int64_t stride = 1;
        for (; parts > stride * FAN; stride *= FAN) {
            const int64_t groups = (parts + stride * FAN - 1) / (stride * FAN);
            merge_kernel<kItemsFan, false><<<(unsigned) (n * groups), PT, 0, stream>>>(
                st0, cap, (int) parts, (int) stride, (int) groups, cand, nullptr, 0, nullptr);
        }
        if ((parts + stride - 1) / stride <= 7)
            merge_kernel<kItemsFew, true><<<(unsigned) n, PT, 0, stream>>>(st0, cap, (int) parts, (int) stride, 1, cand,
                                                                          emit_bits, bit_words, ids0);
        else
            merge_kernel<kItemsFan, true><<<(unsigned) n, PT, 0, stream>>>(st0, cap, (int) parts, (int) stride, 1, cand,
                                                                          emit_bits, bit_words, ids0);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "q4_qsa_topk_part: %s\n", cudaGetErrorString(e));
        return false;
    }
    return true;
}

void q4_qsa_prefill_release() {
    std::lock_guard<std::mutex> lock(g_mu);
    for (auto& kv : topk_ws()) {
        if (kv.second.cand) cudaFree(kv.second.cand);
        kv.second.cand = nullptr;
        kv.second.bytes = 0;
    }
    topk_ws().clear();
}

#else  // STRATA_USE_HIP

bool q4_qsa_scores_bf16_ready(const K::QsaShapes&) { return false; }

bool q4_qsa_scores_bf16(const float*, const float*, const float*, const int32_t*, int64_t, int64_t, const K::QsaShapes&,
                        float*, cudaStream_t, int64_t) {
    return false;
}

// Partitioned top-k is plain integer arithmetic and could run on HIP, but the first landing keeps HIP on the
// existing qsa_block_topk path so a HIP compile only has to accept the host stubs.
bool q4_qsa_topk_part(const float*, const int32_t*, int64_t, int64_t, int64_t, const K::QsaShapes&, int32_t*, cudaStream_t,
                      int64_t) {
    return false;
}

void q4_qsa_prefill_release() {}

#endif  // !defined(STRATA_USE_HIP)

}  // namespace strata::q4lite::gpu
