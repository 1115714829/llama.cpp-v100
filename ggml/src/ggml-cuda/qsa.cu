// QSA (Qwen sparse attention) selection and attention over the selected cells.
//
// Portions ported from Strata (https://github.com/Niko1221/strata), MIT License,
// Copyright (c) 2026 Niko1221 and the Strata contributors:
//   - qsa_topk_reg_kernel:    src/kernels/cuda/qsa_select.cu, block_topk_reg_kernel (radix select, 1024 threads)
//   - qsa_topk_wide_kernel:   src/kernels/cuda/qsa_select.cu, block_topk_wide_kernel (radix select, 1024 threads)
//   - qsa_attn_chunk_kernel:  src/kernels/cuda/qsa_decode_attn.cu, attn_chunk_kernel_pre75, reduce12, head_of_lane
//   - qsa_attn_merge_kernel:  src/kernels/cuda/qsa_decode_attn.cu, attn_merge_kernel
//   - qsa_attn_prompt_kernel: src/kernels/cuda/qsa_prompt_attn.cu, prompt_attn_v70_kernel (mma.m8n8k4)
// Adapted to ggml: K/V rows are read from the ggml cache (F16 or Q8_0, row strides per KV head, cell and
// stream) instead of Strata's paged pools, the selection comes from QSA_SELECT, a cell id of -1 is skipped.
// The prompt kernel keeps the v70 numerics: hi/lo mma chains and Q8_0 scales applied in FP32.
// Changed here (same selection): the radix select takes 11/11/10-bit digits with a block-parallel digit search,
// the register kernel is sized to the pool count, and qsa_topk_mb (not from Strata) spreads a decode query over
// blocks of 2048 pools.

#include "qsa.cuh"
#include "lightning-indexer.cuh"

#include <cfloat>

#define QSA_HD 256   

#define QSA_SELECT_TILE 64

#define QSA_TOPK_T 1024
#define QSA_TOPK_WARPS (QSA_TOPK_T/32)

#define QSA_TOPK_REG_MAX (QSA_TOPK_T*24)
#define QSA_MB_MAX_TOKENS 16

#define QSA_ATTN_CHUNK_MAX_TOKENS 16
#define QSA_CHUNK 64           
#define QSA_CHUNK_THREADS 256
#define QSA_PROMPT_CH 32       
#define QSA_PROMPT_THREADS 128

static __device__ __forceinline__ uint32_t sort_key(const float s) {
    const float v = s + 0.0f;
    if (!(v == v)) {
        return 0u;
    }
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

#define QSA_RS_BINS   2048
#define QSA_RS_PASSES 3

static __device__ __forceinline__ int shift_bits(const int p) {
    return p == 0 ? 21 : (p == 1 ? 10 : 0);
}

static __device__ __forceinline__ int bucket_count(const int p) {
    return p == 2 ? 1024 : 2048;
}

static __device__ __forceinline__ uint32_t high_mask(const int p) {
    return p == 0 ? 0u : (p == 1 ? 0xffe00000u : 0xfffffc00u);
}

template <int NW>
static __device__ __forceinline__ int qsa_excl_scan(const int v, int * s_warp, int & total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        const int w = lane < NW ? s_warp[lane] : 0;
        int z = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += y;
        }
        if (lane < NW) s_warp[lane] = z - w;  
        if (lane == 31) s_warp[32] = z;       
    }
    __syncthreads();
    const int r = s_warp[warp] + x - v;
    total = s_warp[32];
    __syncthreads();
    return r;
}

template <int NT>
static __device__ __forceinline__ void qsa_find_digit(const int * hist, const int nbins, const int above, const int n_top,
                                                      int * s_warp, int & digit, int & cum) {
    const int t   = threadIdx.x;
    const int bpt = (nbins + NT - 1)/NT;
    const int top = nbins - 1 - t*bpt;

    int sum = 0;
    for (int i = 0; i < bpt; ++i) {
        if (top - i >= 0) {
            sum += hist[top - i];
        }
    }
    int total;
    const int excl = qsa_excl_scan<NT/32>(sum, s_warp, total);
    if (above + excl < n_top && above + excl + sum >= n_top) {
        int c = above + excl;
        int d = 0;
        for (int i = 0; i < bpt; ++i) {
            const int b = top - i;
            if (b <= 0) {
                break;  
            }
            if (c + hist[b] >= n_top) {
                d = b;
                break;
            }
            c += hist[b];
        }
        s_warp[0] = d;
        s_warp[1] = c;
    } else if (t == 0 && above + total < n_top) {
        s_warp[0] = 0;
        s_warp[1] = above + total - hist[0];
    }
    __syncthreads();
    digit = s_warp[0];
    cum   = s_warp[1];
    __syncthreads();
}

template <bool POOL_ONLY>
static __device__ __forceinline__ void qsa_topk_emit(int32_t * __restrict__ o, const int64_t wpos, const int64_t b,
                                                     const int32_t * __restrict__ pidx, const int cells_per_entry) {
    if constexpr (POOL_ONLY) {
        o[wpos] = (int32_t) b;
    } else {
        for (int c = 0; c < cells_per_entry; ++c) {
            o[wpos*cells_per_entry + c] = pidx[b*cells_per_entry + c];
        }
    }
}

template <bool POOL_ONLY>
static __device__ __forceinline__ void qsa_topk_epilogue(const int32_t * __restrict__ tidx, const int64_t s_tidx,
                                                         const int cells_per_entry, const int sentinel, const int n_kept,
                                                         const int qi, int32_t * __restrict__ o, const int n_sel,
                                                         int * s_digit) {
    const int t = threadIdx.x;
    __syncthreads();
    if (t == 0) {
        int n = n_kept;
        if constexpr (!POOL_ONLY) {
            n *= cells_per_entry;
            for (int c = 0; c < cells_per_entry - 1; ++c) {
                const int32_t cell = tidx[qi*s_tidx + c];
                if (cell != sentinel) {
                    o[n++] = cell;
                }
            }
        }
        *s_digit = n;
    }
    __syncthreads();
    for (int i = *s_digit + t; i < n_sel; i += QSA_TOPK_T) {
        o[i] = -1;
    }
}

template <int PER, bool POOL_ONLY>
static __global__ void __launch_bounds__(QSA_TOPK_T) qsa_topk_reg_kernel(
        const float * __restrict__ scores, const int64_t n_pool,
        const int32_t * __restrict__ rng, const int64_t s_rng,
        const int32_t * __restrict__ pidx, const int cells_per_entry,
        const int32_t * __restrict__ tidx, const int64_t s_tidx,
        const int n_top, const int sentinel,
        int32_t * __restrict__ out, const int n_sel) {
    __shared__ int hist[QSA_RS_BINS];
    __shared__ int s_warp[33];
    __shared__ int s_digit;

    const int qi = blockIdx.x;
    const int t  = threadIdx.x;

    const int64_t lo = rng[qi*s_rng + 0];
    const int64_t hi = rng[qi*s_rng + 1];
    const int64_t nv = hi - lo;

    const float * sc = scores + qi*n_pool;
    int32_t     * o  = out    + (int64_t) qi*n_sel;

    if (nv <= n_top) {                      
        for (int64_t b = lo + t; b < hi; b += QSA_TOPK_T) {
            qsa_topk_emit<POOL_ONLY>(o, b - lo, b, pidx, cells_per_entry);
        }
        qsa_topk_epilogue<POOL_ONLY>(tidx, s_tidx, cells_per_entry, sentinel, (int) nv, qi, o, n_sel, &s_digit);
        return;
    }

    const int64_t per = (nv + QSA_TOPK_T - 1)/QSA_TOPK_T;    
    const int64_t b0  = lo + t*per;
    const int64_t b1  = min(b0 + per, hi);

    uint32_t key[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        key[j] = (b0 + j < b1) ? sort_key(sc[b0 + j]) : 0u;
    }

    uint32_t prefix = 0;
    int above = 0;
    for (int p = 0; p < QSA_RS_PASSES; ++p) {
        const int      shift   = shift_bits(p);
        const int      nbins   = bucket_count(p);
        const uint32_t hi_mask = high_mask(p);
        for (int i = t; i < nbins; i += QSA_TOPK_T) {
            hist[i] = 0;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            if (b0 + j < b1 && (key[j] & hi_mask) == (prefix & hi_mask)) {
                atomicAdd(&hist[(key[j] >> shift) & (nbins - 1)], 1);
            }
        }
        __syncthreads();
        int d, c;
        qsa_find_digit<QSA_TOPK_T>(hist, nbins, above, n_top, s_warp, d, c);
        prefix |= (uint32_t) d << shift;
        above = c;
    }
    const uint32_t thr       = prefix;
    const int64_t  eq_budget = n_top - above;    

    int gt = 0, eq = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int64_t b = b0 + j;
        if (b >= b1) {
            break;
        }
        if (key[j] > thr) {
            gt++;
        } else if (key[j] == thr) {
            eq++;
        }
    }
    int tot;
    const int eq_before = qsa_excl_scan<QSA_TOPK_WARPS>(eq, s_warp, tot);
    int64_t my_eq = eq_budget - eq_before;
    my_eq = my_eq < 0 ? 0 : (my_eq > eq ? eq : my_eq);
    const int sel = gt + (int) my_eq;
    int64_t wpos = qsa_excl_scan<QSA_TOPK_WARPS>(sel, s_warp, tot);
    int64_t eq_left = my_eq;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int64_t b = b0 + j;
        if (b >= b1) {
            break;
        }
        if (key[j] > thr) {
            qsa_topk_emit<POOL_ONLY>(o, wpos, b, pidx, cells_per_entry);
            wpos++;
        } else if (key[j] == thr && eq_left > 0) {
            qsa_topk_emit<POOL_ONLY>(o, wpos, b, pidx, cells_per_entry);
            wpos++;
            eq_left--;
        }
    }
    qsa_topk_epilogue<POOL_ONLY>(tidx, s_tidx, cells_per_entry, sentinel, tot, qi, o, n_sel, &s_digit);
}

#define QSA_TOPK_UNROLL 4
template <bool POOL_ONLY>
static __global__ void __launch_bounds__(QSA_TOPK_T) qsa_topk_wide_kernel(
        const float * __restrict__ scores, const int64_t n_pool,
        const int32_t * __restrict__ rng, const int64_t s_rng,
        const int32_t * __restrict__ pidx, const int cells_per_entry,
        const int32_t * __restrict__ tidx, const int64_t s_tidx,
        const int n_top, const int sentinel,
        int32_t * __restrict__ out, const int n_sel) {
    constexpr int U = QSA_TOPK_UNROLL;

    __shared__ int hist[QSA_RS_BINS];
    __shared__ int s_warp[33];
    __shared__ int s_gt[QSA_TOPK_WARPS], s_eq[QSA_TOPK_WARPS];
    __shared__ int s_digit, s_nkept;

    const int qi = blockIdx.x;
    const int t  = threadIdx.x, lane = t & 31, warp = t >> 5;

    const int64_t lo = rng[qi*s_rng + 0];
    const int64_t hi = rng[qi*s_rng + 1];
    const int64_t nv = hi - lo;

    const float * sc = scores + qi*n_pool;
    int32_t     * o  = out    + (int64_t) qi*n_sel;

    if (nv <= n_top) {                      
        for (int64_t b = lo + t; b < hi; b += QSA_TOPK_T) {
            qsa_topk_emit<POOL_ONLY>(o, b - lo, b, pidx, cells_per_entry);
        }
        qsa_topk_epilogue<POOL_ONLY>(tidx, s_tidx, cells_per_entry, sentinel, (int) nv, qi, o, n_sel, &s_digit);
        return;
    }

    const int64_t per = (nv + QSA_TOPK_T - 1)/QSA_TOPK_T;    

    uint32_t prefix = 0;
    int above = 0;
    for (int p = 0; p < QSA_RS_PASSES; ++p) {
        const int      shift   = shift_bits(p);
        const int      nbins   = bucket_count(p);
        const uint32_t hi_mask = high_mask(p);
        for (int i = t; i < nbins; i += QSA_TOPK_T) {
            hist[i] = 0;
        }
        __syncthreads();
        for (int64_t bu = lo + t; bu < hi; bu += U*QSA_TOPK_T) {
            uint32_t k[U];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int64_t b = bu + u*QSA_TOPK_T;
                k[u] = b < hi ? sort_key(sc[b]) : 0u;
            }
#pragma unroll
            for (int u = 0; u < U; ++u) {
                if (bu + u*QSA_TOPK_T < hi && (k[u] & hi_mask) == (prefix & hi_mask)) {
                    atomicAdd(&hist[(k[u] >> shift) & (nbins - 1)], 1);
                }
            }
        }
        __syncthreads();
        int d, c;
        qsa_find_digit<QSA_TOPK_T>(hist, nbins, above, n_top, s_warp, d, c);
        prefix |= (uint32_t) d << shift;
        above = c;
    }
    const uint32_t thr       = prefix;
    const int      eq_budget = n_top - above;    

    const int64_t w0   = lo + (int64_t) warp*32*per;
    const int64_t wend = min(hi, w0 + 32*per);
    int gt = 0, eq = 0;
    for (int64_t bu = w0 + lane; bu < wend; bu += U*32) {
        uint32_t k[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int64_t b = bu + u*32;
            k[u] = b < wend ? sort_key(sc[b]) : 0u;
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (bu + u*32 < wend) {
                if (k[u] > thr) {
                    gt++;
                } else if (k[u] == thr) {
                    eq++;
                }
            }
        }
    }
#pragma unroll
    for (int o2 = 16; o2 > 0; o2 >>= 1) {
        gt += __shfl_xor_sync(0xffffffffu, gt, o2);
        eq += __shfl_xor_sync(0xffffffffu, eq, o2);
    }
    if (lane == 0) {
        s_gt[warp] = gt;
        s_eq[warp] = eq;
    }
    __syncthreads();
    if (t == 0) {                           
        int eb = 0, sb = 0;
        for (int w2 = 0; w2 < QSA_TOPK_WARPS; ++w2) {
            const int g2 = s_gt[w2], e2 = s_eq[w2];
            const int take = eq_budget - eb < 0 ? 0 : (eq_budget - eb > e2 ? e2 : eq_budget - eb);
            s_gt[w2] = sb;
            s_eq[w2] = eb;
            sb += g2 + take;
            eb += e2;
        }
        s_nkept = sb;
    }
    __syncthreads();
    int run_sel = s_gt[warp], run_eq = s_eq[warp];
    for (int64_t ru = w0; ru < wend; ru += U*32) {

        uint32_t k[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int64_t b = ru + u*32 + lane;
            k[u] = b < wend ? sort_key(sc[b]) : 0u;
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int64_t b = ru + u*32 + lane;
            const bool has = b < wend;
            const int my_gt = (has && k[u] > thr) ? 1 : 0, my_eq = (has && k[u] == thr) ? 1 : 0;
            if (__ballot_sync(0xffffffffu, (my_gt | my_eq) != 0) == 0u) {
                continue;                   
            }
            int pe = my_eq;                 
#pragma unroll
            for (int o2 = 1; o2 < 32; o2 <<= 1) {
                const int y = __shfl_up_sync(0xffffffffu, pe, o2);
                if (lane >= o2) pe += y;
            }
            const int left = eq_budget - (run_eq + pe - my_eq);
            const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
            const int my_sel = my_gt + take;
            int ps = my_sel;
#pragma unroll
            for (int o2 = 1; o2 < 32; o2 <<= 1) {
                const int y = __shfl_up_sync(0xffffffffu, ps, o2);
                if (lane >= o2) ps += y;
            }
            for (int j = 0; j < my_sel; ++j) {
                qsa_topk_emit<POOL_ONLY>(o, (int64_t) (run_sel + ps - my_sel) + j, b, pidx, cells_per_entry);
            }
            run_eq  += __shfl_sync(0xffffffffu, pe, 31);
            run_sel += __shfl_sync(0xffffffffu, ps, 31);
        }
    }
    qsa_topk_epilogue<POOL_ONLY>(tidx, s_tidx, cells_per_entry, sentinel, s_nkept, qi, o, n_sel, &s_digit);
}

#define QSA_MB_THREADS 256
#define QSA_MB_PER     8
#define QSA_MB_CHUNK   (QSA_MB_THREADS*QSA_MB_PER)

struct qsa_mb_args {
    const float   * scores; int64_t n_pool;
    const int32_t * rng;    int64_t s_rng;
    const int32_t * pidx;   int     cells_per_entry;
    const int32_t * tidx;   int64_t s_tidx;
    int       n_top;
    int       sentinel;
    int32_t * out;
    int       n_sel;
    int     * hist;     
    int     * cnt;      
    int     * state;    
    int       n_tok;
    int       n_chunk;
};

template <int NT>
static __device__ __forceinline__ void qsa_mb_digits(const qsa_mb_args & a, const int qi, const int p, int * s_warp,
                                                     uint32_t & prefix, int & above) {
    prefix = 0;
    above  = 0;
    for (int pp = 0; pp < p; ++pp) {
        int d, c;
        qsa_find_digit<NT>(a.hist + ((int64_t) pp*a.n_tok + qi)*QSA_RS_BINS, bucket_count(pp), above, a.n_top, s_warp, d, c);
        prefix |= (uint32_t) d << shift_bits(pp);
        above = c;
    }
}

template <int P>
static __global__ void __launch_bounds__(QSA_MB_THREADS) qsa_mb_hist_kernel(const qsa_mb_args a) {
    __shared__ int hist[QSA_RS_BINS];
    __shared__ int s_warp[33];

    const int c  = blockIdx.x;
    const int qi = blockIdx.y;
    const int t  = threadIdx.x;

    const int64_t lo = a.rng[qi*a.s_rng + 0];
    const int64_t hi = a.rng[qi*a.s_rng + 1];
    const int64_t c0 = (int64_t) c*QSA_MB_CHUNK;
    if (hi - lo <= a.n_top || c0 + QSA_MB_CHUNK <= lo || c0 >= hi) {
        return;  
    }

    uint32_t prefix;
    int above;
    qsa_mb_digits<QSA_MB_THREADS>(a, qi, P, s_warp, prefix, above);

    const int      shift   = shift_bits(P);
    const int      nbins   = bucket_count(P);
    const uint32_t hi_mask = high_mask(P);
    for (int i = t; i < nbins; i += QSA_MB_THREADS) {
        hist[i] = 0;
    }
    __syncthreads();
    const float * sc = a.scores + qi*a.n_pool;
    uint32_t k[QSA_MB_PER];
#pragma unroll
    for (int j = 0; j < QSA_MB_PER; ++j) {
        const int64_t b = c0 + t + j*QSA_MB_THREADS;
        k[j] = b >= lo && b < hi ? sort_key(sc[b]) : 0u;
    }
#pragma unroll
    for (int j = 0; j < QSA_MB_PER; ++j) {
        const int64_t b = c0 + t + j*QSA_MB_THREADS;
        if (b >= lo && b < hi && (k[j] & hi_mask) == (prefix & hi_mask)) {
            atomicAdd(&hist[(k[j] >> shift) & (nbins - 1)], 1);
        }
    }
    __syncthreads();
    int * g = a.hist + ((int64_t) P*a.n_tok + qi)*QSA_RS_BINS;
    for (int i = t; i < nbins; i += QSA_MB_THREADS) {
        if (hist[i] != 0) {
            atomicAdd(&g[i], hist[i]);
        }
    }
}

static __global__ void __launch_bounds__(QSA_MB_THREADS) qsa_mb_count_kernel(const qsa_mb_args a) {
    __shared__ int s_warp[33];

    const int c  = blockIdx.x;
    const int qi = blockIdx.y;
    const int t  = threadIdx.x;

    const int64_t lo  = a.rng[qi*a.s_rng + 0];
    const int64_t hi  = a.rng[qi*a.s_rng + 1];
    const int64_t c0  = (int64_t) c*QSA_MB_CHUNK;
    const bool    all = hi - lo <= a.n_top;
    int * cnt = a.cnt + ((int64_t) qi*a.n_chunk + c)*2;

    const bool in = !(c0 + QSA_MB_CHUNK <= lo || c0 >= hi);
    if (!in && t == 0) {
        cnt[0] = 0;
        cnt[1] = 0;
    }
    if (!in && c != 0) {
        return;  
    }

    uint32_t thr       = 0;
    int      eq_budget = 0;
    if (!all) {
        int above;
        qsa_mb_digits<QSA_MB_THREADS>(a, qi, QSA_RS_PASSES, s_warp, thr, above);
        eq_budget = a.n_top - above;  
    }
    if (c == 0 && t == 0) {
        a.state[qi*4 + 0] = (int) thr;
        a.state[qi*4 + 1] = eq_budget;
        a.state[qi*4 + 2] = all ? 1 : 0;
    }
    if (!in) {
        return;
    }

    const float * sc = a.scores + qi*a.n_pool;
    int gt = 0;
    int eq = 0;
#pragma unroll
    for (int j = 0; j < QSA_MB_PER; ++j) {
        const int64_t b = c0 + t + j*QSA_MB_THREADS;
        if (b >= lo && b < hi) {
            const uint32_t k = all ? 1u : sort_key(sc[b]);
            if (all || k > thr) {
                gt++;
            } else if (k == thr) {
                eq++;
            }
        }
    }
    int tot_gt, tot_eq;
    qsa_excl_scan<QSA_MB_THREADS/32>(gt, s_warp, tot_gt);
    qsa_excl_scan<QSA_MB_THREADS/32>(eq, s_warp, tot_eq);
    if (t == 0) {
        cnt[0] = tot_gt;
        cnt[1] = tot_eq;
    }
}

template <bool POOL_ONLY>
static __global__ void __launch_bounds__(QSA_MB_THREADS) qsa_mb_write_kernel(const qsa_mb_args a) {
    __shared__ int s_warp[33];
    __shared__ int s_base[3];

    const int c  = blockIdx.x;
    const int qi = blockIdx.y;
    const int t  = threadIdx.x;

    const int64_t lo = a.rng[qi*a.s_rng + 0];
    const int64_t hi = a.rng[qi*a.s_rng + 1];
    const int64_t c0 = (int64_t) c*QSA_MB_CHUNK;
    const bool    in = !(c0 + QSA_MB_CHUNK <= lo || c0 >= hi);
    if (!in && c != 0) {
        return;  
    }

    const uint32_t thr       = (uint32_t) a.state[qi*4 + 0];
    const int      eq_budget = a.state[qi*4 + 1];
    const bool     all       = a.state[qi*4 + 2] != 0;

    if (t == 0) {
        const int * cnt = a.cnt + (int64_t) qi*a.n_chunk*2;
        int sb = 0;
        int eb = 0;
        for (int c2 = 0; c2 < a.n_chunk; ++c2) {
            if (c2 == c) {
                s_base[0] = sb;
                s_base[1] = eb;
            }
            const int g2   = cnt[2*c2 + 0];
            const int e2   = cnt[2*c2 + 1];
            const int take = eq_budget - eb < 0 ? 0 : (eq_budget - eb > e2 ? e2 : eq_budget - eb);
            sb += g2 + take;
            eb += e2;
        }
        s_base[2] = sb;
    }
    __syncthreads();
    int32_t * o = a.out + (int64_t) qi*a.n_sel;

    if (in) {

        const float * sc = a.scores + qi*a.n_pool;
        const int64_t b0 = c0 + (int64_t) t*QSA_MB_PER;
        uint32_t k[QSA_MB_PER];
        int gt = 0;
        int eq = 0;
#pragma unroll
        for (int j = 0; j < QSA_MB_PER; ++j) {
            const int64_t b = b0 + j;
            k[j] = b >= lo && b < hi ? (all ? 1u : sort_key(sc[b])) : 0u;
            if (b >= lo && b < hi) {
                if (all || k[j] > thr) {
                    gt++;
                } else if (k[j] == thr) {
                    eq++;
                }
            }
        }
        int tot;
        const int eq_before = qsa_excl_scan<QSA_MB_THREADS/32>(eq, s_warp, tot) + s_base[1];
        int my_eq = eq_budget - eq_before;
        my_eq = my_eq < 0 ? 0 : (my_eq > eq ? eq : my_eq);
        const int sel = gt + my_eq;
        int64_t wpos = qsa_excl_scan<QSA_MB_THREADS/32>(sel, s_warp, tot) + s_base[0];
        int eq_left = my_eq;
#pragma unroll
        for (int j = 0; j < QSA_MB_PER; ++j) {
            const int64_t b = b0 + j;
            if (b < lo || b >= hi) {
                continue;
            }
            bool keep = all || k[j] > thr;
            if (!keep && k[j] == thr && eq_left > 0) {
                keep = true;
                eq_left--;
            }
            if (keep) {
                qsa_topk_emit<POOL_ONLY>(o, wpos, b, a.pidx, a.cells_per_entry);
                wpos++;
            }
        }
    }

    if (c == 0) {  
        __syncthreads();
        if (t == 0) {
            int n = s_base[2];
            if constexpr (!POOL_ONLY) {
                n *= a.cells_per_entry;
                for (int cc = 0; cc < a.cells_per_entry - 1; ++cc) {
                    const int32_t cell = a.tidx[qi*a.s_tidx + cc];
                    if (cell != a.sentinel) {
                        o[n++] = cell;
                    }
                }
            }
            s_base[0] = n;
        }
        __syncthreads();
        for (int i = s_base[0] + t; i < a.n_sel; i += QSA_MB_THREADS) {
            o[i] = -1;
        }
    }
}

static int64_t qsa_topk_mb_scratch(const int64_t n_tok, const int64_t n_pool) {
    const int64_t n_chunk = (n_pool + QSA_MB_CHUNK - 1)/QSA_MB_CHUNK;
    return (int64_t) QSA_RS_PASSES*n_tok*QSA_RS_BINS + n_tok*n_chunk*2 + n_tok*4;
}

template <bool POOL_ONLY>
static void qsa_topk_mb(const float * scores, const int64_t n_pool, const int32_t * rng, const int64_t s_rng,
                        const int32_t * pidx, const int cells_per_entry, const int32_t * tidx, const int64_t s_tidx,
                        const int n_top, const int sentinel, int32_t * out, const int n_sel, const int n_tok,
                        int * scratch, cudaStream_t stream) {
    const int n_chunk = (int) ((n_pool + QSA_MB_CHUNK - 1)/QSA_MB_CHUNK);

    qsa_mb_args a;
    a.scores = scores; a.n_pool = n_pool; a.rng = rng; a.s_rng = s_rng; a.pidx = pidx; a.cells_per_entry = cells_per_entry;
    a.tidx = tidx; a.s_tidx = s_tidx; a.n_top = n_top; a.sentinel = sentinel; a.out = out; a.n_sel = n_sel;
    a.hist  = scratch;
    a.cnt   = a.hist + (int64_t) QSA_RS_PASSES*n_tok*QSA_RS_BINS;
    a.state = a.cnt + (int64_t) n_tok*n_chunk*2;
    a.n_tok = n_tok; a.n_chunk = n_chunk;

    CUDA_CHECK(cudaMemsetAsync(a.hist, 0, sizeof(int)*QSA_RS_PASSES*n_tok*QSA_RS_BINS, stream));
    const dim3 grid(n_chunk, n_tok);
    qsa_mb_hist_kernel<0><<<grid, QSA_MB_THREADS, 0, stream>>>(a);
    qsa_mb_hist_kernel<1><<<grid, QSA_MB_THREADS, 0, stream>>>(a);
    qsa_mb_hist_kernel<2><<<grid, QSA_MB_THREADS, 0, stream>>>(a);
    qsa_mb_count_kernel<<<grid, QSA_MB_THREADS, 0, stream>>>(a);
    qsa_mb_write_kernel<POOL_ONLY><<<grid, QSA_MB_THREADS, 0, stream>>>(a);
}

template <bool POOL_ONLY>
static void qsa_select_topk(const float * scores, const int64_t n_pool, const int32_t * rng, const int64_t s_rng,
                            const int32_t * pidx, const int cells_per_entry, const int32_t * tidx, const int64_t s_tidx,
                            const int n_top, const int sentinel, int32_t * o, const int n_sel, const int64_t nt,
                            const bool use_mb, int * mb_scratch, cudaStream_t stream) {
#define QSA_TOPK_ARGS scores, n_pool, rng, s_rng, pidx, cells_per_entry, tidx, s_tidx, n_top, sentinel, o, n_sel
    if (n_pool <= (int64_t) QSA_TOPK_T*4) {
        qsa_topk_reg_kernel<4, POOL_ONLY><<<nt, QSA_TOPK_T, 0, stream>>>(QSA_TOPK_ARGS);
    } else if (n_pool <= (int64_t) QSA_TOPK_T*8) {
        qsa_topk_reg_kernel<8, POOL_ONLY><<<nt, QSA_TOPK_T, 0, stream>>>(QSA_TOPK_ARGS);
    } else if (n_pool <= (int64_t) QSA_TOPK_T*16) {
        qsa_topk_reg_kernel<16, POOL_ONLY><<<nt, QSA_TOPK_T, 0, stream>>>(QSA_TOPK_ARGS);
    } else if (n_pool <= (int64_t) QSA_TOPK_REG_MAX) {
        qsa_topk_reg_kernel<24, POOL_ONLY><<<nt, QSA_TOPK_T, 0, stream>>>(QSA_TOPK_ARGS);
    } else if (use_mb) {
        qsa_topk_mb<POOL_ONLY>(QSA_TOPK_ARGS, (int) nt, mb_scratch, stream);
    } else {
        qsa_topk_wide_kernel<POOL_ONLY><<<nt, QSA_TOPK_T, 0, stream>>>(QSA_TOPK_ARGS);
    }
#undef QSA_TOPK_ARGS
}

void ggml_cuda_qsa_range_scores(const float *, size_t, size_t, int64_t, const ggml_tensor *, const int32_t *,
        int64_t, float, float *, size_t, cudaStream_t, const int32_t *, int64_t, int);

void ggml_cuda_op_qsa_select(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {

    const bool pool_only = ggml_get_op_params_i32(dst, 3) == 1;

    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];  
    const ggml_tensor * pidx  = pool_only ? nullptr     : dst->src[2];
    const ggml_tensor * tidx  = pool_only ? nullptr     : dst->src[3];
    const ggml_tensor * prng  = pool_only ? dst->src[2] : dst->src[4];
    const ggml_tensor * pcell = pool_only ? dst->src[3] : dst->src[5];

    const float head_scale = ggml_get_op_params_f32(dst, 0);
    const int   n_top      = ggml_get_op_params_i32(dst, 1);
    const int   sentinel   = ggml_get_op_params_i32(dst, 2);

    const int64_t n_tokens = q->ne[2];
    const int64_t n_pool   = pcell->ne[0];
    const int     cells_per_entry    = pool_only ? 0 : (int) pidx->ne[0];
    const int     n_sel    = (int) dst->ne[0];

    const int32_t * pidx_d = pool_only ? nullptr : (const int32_t *) pidx->data;
    const int64_t   s_tidx = pool_only ? 0 : tidx->nb[1]/sizeof(int32_t);
    const int64_t   s_rng  = prng->nb[1]/sizeof(int32_t);

    cudaStream_t stream = ctx.stream();

    const bool grow = (n_tokens % QSA_SELECT_TILE == 0) && n_pool > QSA_TOPK_REG_MAX;
    const int64_t limit = grow && n_pool <= (int64_t) ((32*1024*1024)/(128*sizeof(float))) ? 128 : QSA_SELECT_TILE;
    const int64_t tile = std::min(n_tokens, limit);
    ggml_cuda_pool_alloc<float> scores(ctx.pool(), n_pool*tile);

    const bool use_mb = n_pool > QSA_TOPK_REG_MAX && tile <= QSA_MB_MAX_TOKENS;
    ggml_cuda_pool_alloc<int> mb_scratch(ctx.pool(), use_mb ? qsa_topk_mb_scratch(tile, n_pool) : 1);

    for (int64_t t0 = 0; t0 < n_tokens; t0 += tile) {
        const int64_t nt = std::min<int64_t>(tile, n_tokens - t0);

        const float * q_d = (const float *) ((const char *) q->data + t0*q->nb[2]);
        const int32_t * rng = (const int32_t *) ((const char *) prng->data + t0*prng->nb[1]);
        if ((n_pool > n_top)) {
            ggml_cuda_qsa_range_scores(q_d, q->nb[1], q->nb[2], nt, k, (const int32_t *) pcell->data, n_pool,
                    head_scale, scores.get(), n_pool*sizeof(float), stream, (rng), s_rng, n_top);
        }
        const int32_t * tx  = pool_only ? nullptr : (const int32_t *) ((const char *) tidx->data + t0*tidx->nb[1]);
        int32_t       * o   = (int32_t *) ((char *) dst->data + t0*dst->nb[1]);
        if (pool_only) {
            qsa_select_topk<true>(scores.get(), n_pool, rng, s_rng, pidx_d, cells_per_entry, tx, s_tidx, n_top, sentinel, o, n_sel,
                                  nt, use_mb, mb_scratch.get(), stream);
        } else {
            qsa_select_topk<false>(scores.get(), n_pool, rng, s_rng, pidx_d, cells_per_entry, tx, s_tidx, n_top, sentinel, o, n_sel,
                                   nt, use_mb, mb_scratch.get(), stream);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_qsa_select_supported(int device, const ggml_tensor * dst) {
    GGML_UNUSED(device);
    const bool pool_only = ggml_get_op_params_i32(dst, 3) == 1;

    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * pidx  = pool_only ? nullptr     : dst->src[2];
    const ggml_tensor * tidx  = pool_only ? nullptr     : dst->src[3];
    const ggml_tensor * prng  = pool_only ? dst->src[2] : dst->src[4];
    const ggml_tensor * pcell = pool_only ? dst->src[3] : dst->src[5];

    if (q->ne[0] != 128 || q->ne[1] != 4 || q->nb[0] != sizeof(float) || q->nb[1] % 16 != 0 || q->nb[2] % 16 != 0) {
        return false;
    }

    if (k->nb[0] != ggml_type_size(k->type) || (k->type == GGML_TYPE_F32 && k->nb[2] % 16 != 0)) {
        return false;
    }
    if (!ggml_is_contiguous(pcell)) {
        return false;
    }
    switch (k->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F16:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q4_0:
            break;
        default:
            return false;
    }
    if (!pool_only && !(ggml_is_contiguous(pidx) && tidx->nb[0] == sizeof(int32_t))) {
        return false;
    }
    return prng->nb[0] == sizeof(int32_t) && ggml_is_contiguous(dst);
}

#define QSA_EXPAND_THREADS 256

static __global__ void __launch_bounds__(QSA_EXPAND_THREADS) qsa_expand_kernel(
        const int32_t * __restrict__ ids, const int64_t s_ids, const int n_top,
        const int32_t * __restrict__ pidx, const int cells_per_entry,
        const int32_t * __restrict__ tidx, const int64_t s_tidx, const int sentinel,
        int32_t * __restrict__ out, const int n_sel) {
    __shared__ int s_warp[QSA_EXPAND_THREADS/32];
    __shared__ int s_n;

    const int qi = blockIdx.x;
    const int t  = threadIdx.x, lane = t & 31, warp = t >> 5;

    const int32_t * row = ids + qi*s_ids;
    int32_t       * o   = out + (int64_t) qi*n_sel;

    int cnt = 0;
    for (int i = t; i < n_top; i += QSA_EXPAND_THREADS) {
        cnt += row[i] >= 0 ? 1 : 0;
    }
#pragma unroll
    for (int o2 = 16; o2 > 0; o2 >>= 1) {
        cnt += __shfl_xor_sync(0xffffffffu, cnt, o2);
    }
    if (lane == 0) {
        s_warp[warp] = cnt;
    }
    __syncthreads();
    int n_kept = 0;
#pragma unroll
    for (int w = 0; w < QSA_EXPAND_THREADS/32; ++w) {
        n_kept += s_warp[w];
    }

    for (int i = t; i < n_kept*cells_per_entry; i += QSA_EXPAND_THREADS) {
        const int r = i / cells_per_entry;
        const int c = i - r*cells_per_entry;
        o[i] = pidx[(int64_t) row[r]*cells_per_entry + c];
    }
    if (t == 0) {
        int n = n_kept*cells_per_entry;
        for (int c = 0; c < cells_per_entry - 1; ++c) {
            const int32_t cell = tidx[qi*s_tidx + c];
            if (cell != sentinel) {
                o[n++] = cell;
            }
        }
        s_n = n;
    }
    __syncthreads();
    for (int i = s_n + t; i < n_sel; i += QSA_EXPAND_THREADS) {
        o[i] = -1;
    }
}

void ggml_cuda_op_qsa_expand(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * ids  = dst->src[0];
    const ggml_tensor * pidx = dst->src[1];
    const ggml_tensor * tidx = dst->src[2];

    const int     sentinel = ggml_get_op_params_i32(dst, 0);
    const int     n_top    = (int) ids->ne[0];
    const int64_t n_tokens = ids->ne[1];
    const int     cells_per_entry    = (int) pidx->ne[0];
    const int     n_sel    = (int) dst->ne[0];

    if (n_tokens == 0) {
        return;
    }
    qsa_expand_kernel<<<n_tokens, QSA_EXPAND_THREADS, 0, ctx.stream()>>>(
        (const int32_t *) ids->data, ids->nb[1]/sizeof(int32_t), n_top,
        (const int32_t *) pidx->data, cells_per_entry,
        (const int32_t *) tidx->data, tidx->nb[1]/sizeof(int32_t), sentinel,
        (int32_t *) dst->data, n_sel);
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_qsa_expand_supported(int device, const ggml_tensor * dst) {
    GGML_UNUSED(device);
    const ggml_tensor * ids  = dst->src[0];
    const ggml_tensor * pidx = dst->src[1];
    const ggml_tensor * tidx = dst->src[2];
    return ids->type == GGML_TYPE_I32 && pidx->type == GGML_TYPE_I32 && tidx->type == GGML_TYPE_I32 &&
        ids->nb[0] == sizeof(int32_t) && ggml_is_contiguous(pidx) && tidx->nb[0] == sizeof(int32_t) &&
        ggml_is_contiguous(dst);
}

struct qsa_kv {
    const char * k;
    const char * v;
    int64_t nbk1, nbk2, nbk3;
    int64_t nbv1, nbv2, nbv3;
};

static __device__ __forceinline__ int qsa_q4_code(const block_q4_0 * blk, const int i) {
    return ((blk->qs[i % (QK4_0/2)] >> (4*(i/(QK4_0/2)))) & 15) - 8;
}

template <ggml_type T>
static __device__ __forceinline__ void qsa_load8(const char * row, const int d0, float * out) {
    if constexpr (T == GGML_TYPE_F16) {
        const uint4 raw = *(const uint4 *) (row + d0*sizeof(half));
        const half2 * h2 = (const half2 *) &raw;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(h2[j]);
            out[2*j + 0] = f.x;
            out[2*j + 1] = f.y;
        }
    } else if constexpr (T == GGML_TYPE_Q4_0) {
        const block_q4_0 * blk = (const block_q4_0 *) row + d0/QK4_0;
        const int i = d0 % QK4_0;
        const float scale = __half2float(blk->d);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            out[j] = qsa_q4_code(blk, i + j) * scale;
        }
    } else {
        static_assert(T == GGML_TYPE_Q8_0, "unsupported type");
        const block_q8_0 * blk = (const block_q8_0 *) row + d0/QK8_0;
        const float d = __half2float(blk->d);
        const int8_t * qs = blk->qs + d0 % QK8_0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            out[j] = (float) qs[j] * d;
        }
    }
}

template <ggml_type T>
static __device__ __forceinline__ float qsa_load1(const char * row, const int d) {
    if constexpr (T == GGML_TYPE_F16) {
        return __half2float(((const half *) row)[d]);
    } else if constexpr (T == GGML_TYPE_Q4_0) {
        const block_q4_0 * blk = (const block_q4_0 *) row + d/QK4_0;
        return qsa_q4_code(blk, d % QK4_0) * __half2float(blk->d);
    } else {
        static_assert(T == GGML_TYPE_Q8_0, "unsupported type");
        const block_q8_0 * blk = (const block_q8_0 *) row + d/QK8_0;
        return (float) blk->qs[d % QK8_0] * __half2float(blk->d);
    }
}

template <ggml_type T> struct qsa_row_elem { using type = half; };
template <> struct qsa_row_elem<GGML_TYPE_Q4_0> { using type = int8_t; };
template <> struct qsa_row_elem<GGML_TYPE_Q8_0> { using type = int8_t; };

template <ggml_type T>
static __device__ __forceinline__ void qsa_row_to_smem(
        const char * row, typename qsa_row_elem<T>::type * dst, float * dsc, const int part, const int n_part) {
    if constexpr (T == GGML_TYPE_F16) {
        for (int i = part; i < QSA_HD*(int) sizeof(half)/16; i += n_part) {
            ((uint4 *) dst)[i] = ((const uint4 *) row)[i];
        }
        dsc[part] = 1.0f;
    } else if constexpr (T == GGML_TYPE_Q4_0) {
        const block_q4_0 * blk = (const block_q4_0 *) row + part;
#pragma unroll
        for (int j = 0; j < QK4_0; ++j) {
            dst[part*QK4_0 + j] = qsa_q4_code(blk, j);
        }
        dsc[part] = __half2float(blk->d);
    } else {
        static_assert(T == GGML_TYPE_Q8_0, "unsupported type");
#if defined(__CUDA_ARCH__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        static_assert(QSA_HD == 256 && QK8_0 == 32 && sizeof(block_q8_0) == 34, "Q8 row layout");

#endif
        const block_q8_0 * blk = (const block_q8_0 *) row + part;

#pragma unroll
        for (int j = 0; j < QK8_0/2; ++j) {
            ((uint16_t *) dst)[part*QK8_0/2 + j] = ((const uint16_t *) blk->qs)[j];
        }
        dsc[part] = __half2float(blk->d);
    }
}

static __device__ __forceinline__ uint32_t qsa_i8x2_to_h2(const uint32_t x) {
    uint32_t y = ((x & 0xffu) | ((x & 0xff00u) << 8)) ^ 0x00800080u;
    y |= 0x64006400u;
    half2 h = *reinterpret_cast<half2 *>(&y);
    h = __hsub2(h, __halves2half2(__float2half(1152.f), __float2half(1152.f)));
    return *reinterpret_cast<uint32_t *>(&h);
}

static __device__ __forceinline__ float qsa_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    return v;
}

static __device__ __forceinline__ float qsa_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

static __device__ __forceinline__ float qsa_reduce_heads(const float (&part)[16], const int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        r8[i] = (hi ? part[i + 8] : part[i]) + __shfl_xor_sync(0xffffffffu, hi ? part[i] : part[i + 8], 16);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + __shfl_xor_sync(0xffffffffu, hi ? r8[i] : r8[i + 4], 8);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + __shfl_xor_sync(0xffffffffu, hi ? r4[i] : r4[i + 2], 4);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi2 ? r2[0] : r2[1], 2);
    return r1 + __shfl_xor_sync(0xffffffffu, r1, 1);
}

static __device__ __forceinline__ int qsa_head_of_lane(const int lane) {
    return ((lane >> 4) & 1)*8 + ((lane >> 3) & 1)*4 + ((lane >> 2) & 1)*2 + ((lane >> 1) & 1);
}

template <int G, ggml_type TK, ggml_type TV>
static __global__ void __launch_bounds__(QSA_CHUNK_THREADS) qsa_attn_chunk_kernel(
        const float * __restrict__ q, const int64_t s_qh, const int64_t s_qt,
        const qsa_kv kv, const int32_t * __restrict__ ids, const int n_sel, const int n_tps, const float scale,
        float * __restrict__ part_acc, float * __restrict__ part_m, float * __restrict__ part_l,
        const int n_chunks, const int64_t scratch_stride) {
    constexpr int WARPS = QSA_CHUNK_THREADS/32;

    const int qi    = blockIdx.z;
    const int chunk = blockIdx.x;
    const int kvh   = blockIdx.y;
    const int t     = threadIdx.x;
    const int lane  = t & 31;
    const int warp  = t >> 5;

    q        += qi*s_qt + (int64_t) kvh*G*s_qh;
    ids      += (int64_t) qi*n_sel;
    part_acc += qi*scratch_stride;
    part_m   += qi*scratch_stride;
    part_l   += qi*scratch_stride;

    const int64_t s = qi / n_tps;
    const char * k_base = kv.k + kvh*kv.nbk1 + s*kv.nbk3;
    const char * v_base = kv.v + kvh*kv.nbv1 + s*kv.nbv3;

    __shared__ __align__(16) float sq[G][QSA_HD];  
    __shared__ float sp[G][QSA_CHUNK];             
    __shared__ int   scell[QSA_CHUNK];                 

    float (*const spt)[G] = reinterpret_cast<float (*)[G]>(&sq[0][0]);
    static_assert(QSA_CHUNK*G <= G*QSA_HD, "spt must fit in sq");

    const int c0     = chunk*QSA_CHUNK;
    const int n_here = min(QSA_CHUNK, n_sel - c0);
    const int slot   = kvh*n_chunks + chunk;

    if (t < QSA_CHUNK) {
        scell[t] = t < n_here ? ids[c0 + t] : -1;
    }
    for (int i = t; i < G*QSA_HD; i += QSA_CHUNK_THREADS) {
        sq[i / QSA_HD][i % QSA_HD] = q[(i / QSA_HD)*s_qh + i % QSA_HD];
    }
    __syncthreads();

    if (scell[0] < 0) {
        if (t < G) {
            part_m[slot*G + t] = -FLT_MAX;
            part_l[slot*G + t] = 0.0f;
        }
        return;
    }

    constexpr int NC = 2;
    const int hd = qsa_head_of_lane(lane);
    for (int i = 0; i < QSA_CHUNK/WARPS; i += NC) {
        int cc[NC];
        bool all_ok = true;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            cc[j] = warp + WARPS*(i + j);
            all_ok = all_ok && scell[cc[j]] >= 0;
        }
        if (all_ok) {
            float kk[NC][8];
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                qsa_load8<TK>(k_base + scell[cc[j]]*kv.nbk2, lane*8, kk[j]);
            }
            float pp[NC][16];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4 *>(&sq[h][lane*8]);
                const float4 qb = *reinterpret_cast<const float4 *>(&sq[h][lane*8 + 4]);
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    pp[j][h] = kk[j][0]*qa.x + kk[j][1]*qa.y + kk[j][2]*qa.z + kk[j][3]*qa.w +
                               kk[j][4]*qb.x + kk[j][5]*qb.y + kk[j][6]*qb.z + kk[j][7]*qb.w;
                }
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
#pragma unroll
                for (int h = G; h < 16; ++h) {
                    pp[j][h] = 0.0f;
                }
                const float sj = qsa_reduce_heads(pp[j], lane);
                if ((lane & 1) == 0 && hd < G) {
                    sp[hd][cc[j]] = sj*scale;
                }
            }
        } else {
            for (int j = 0; j < NC; ++j) {
                const int c = cc[j];
                if (scell[c] < 0) {
                    if (lane < G) {
                        sp[lane][c] = -FLT_MAX;
                    }
                    continue;
                }
                float k8[8];
                qsa_load8<TK>(k_base + scell[c]*kv.nbk2, lane*8, k8);
                float part[16];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4 *>(&sq[h][lane*8]);
                    const float4 qb = *reinterpret_cast<const float4 *>(&sq[h][lane*8 + 4]);
                    part[h] = k8[0]*qa.x + k8[1]*qa.y + k8[2]*qa.z + k8[3]*qa.w +
                              k8[4]*qb.x + k8[5]*qb.y + k8[6]*qb.z + k8[7]*qb.w;
                }
#pragma unroll
                for (int h = G; h < 16; ++h) {
                    part[h] = 0.0f;
                }
                const float sj = qsa_reduce_heads(part, lane);
                if ((lane & 1) == 0 && hd < G) {
                    sp[hd][c] = sj*scale;
                }
            }
        }
    }
    __syncthreads();

    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane];
        const float b = sp[h][lane + 32];
        const float m = qsa_warp_max(fmaxf(a, b));
        const float ea = scell[lane]      >= 0 ? __expf(a - m) : 0.0f;
        const float eb = scell[lane + 32] >= 0 ? __expf(b - m) : 0.0f;
        spt[lane][h]      = ea;
        spt[lane + 32][h] = eb;
        const float l = qsa_warp_sum(ea + eb);
        if (lane == 0) {
            part_m[slot*G + h] = m;
            part_l[slot*G + h] = l;
        }
    }
    __syncthreads();

    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        acc[h] = 0.0f;
    }
    const auto fold = [&](const int c, const float v) {
        const float4 * w4 = reinterpret_cast<const float4 *>(spt[c]);
        const float4 w0 = w4[0];
        const float4 w1 = w4[1];
        acc[0]  = fmaf(w0.x, v, acc[0]);  acc[1]  = fmaf(w0.y, v, acc[1]);
        acc[2]  = fmaf(w0.z, v, acc[2]);  acc[3]  = fmaf(w0.w, v, acc[3]);
        acc[4]  = fmaf(w1.x, v, acc[4]);  acc[5]  = fmaf(w1.y, v, acc[5]);
        acc[6]  = fmaf(w1.z, v, acc[6]);  acc[7]  = fmaf(w1.w, v, acc[7]);
        if constexpr (G == 12) {
            const float4 w2 = w4[2];
            acc[8]  = fmaf(w2.x, v, acc[8]);  acc[9]  = fmaf(w2.y, v, acc[9]);
            acc[10] = fmaf(w2.z, v, acc[10]); acc[11] = fmaf(w2.w, v, acc[11]);
        }
    };
    int c = 0;
    for (; c + 4 <= n_here; c += 4) {
        const int r0 = scell[c];
        const int r1 = scell[c + 1];
        const int r2 = scell[c + 2];
        const int r3 = scell[c + 3];
        if ((r0 | r1 | r2 | r3) < 0) {
            break;
        }
        const float v0 = qsa_load1<TV>(v_base + r0*kv.nbv2, t);
        const float v1 = qsa_load1<TV>(v_base + r1*kv.nbv2, t);
        const float v2 = qsa_load1<TV>(v_base + r2*kv.nbv2, t);
        const float v3 = qsa_load1<TV>(v_base + r3*kv.nbv2, t);
        fold(c + 0, v0);
        fold(c + 1, v1);
        fold(c + 2, v2);
        fold(c + 3, v3);
    }
    for (; c < n_here; ++c) {
        if (scell[c] < 0) {
            continue;
        }
        fold(c, qsa_load1<TV>(v_base + scell[c]*kv.nbv2, t));
    }
#pragma unroll
    for (int h = 0; h < G; ++h) {
        part_acc[((int64_t) slot*G + h)*QSA_HD + t] = acc[h];
    }
}

template <int G>
static __global__ void __launch_bounds__(QSA_HD) qsa_attn_merge_kernel(
        const float * __restrict__ part_acc, const float * __restrict__ part_m, const float * __restrict__ part_l,
        const int n_chunks, const int64_t scratch_stride,
        float * __restrict__ dst, const int64_t s_dh, const int64_t s_dt) {
    const int qi = blockIdx.y;
    const int h  = blockIdx.x;  
    const int d  = threadIdx.x;

    part_acc += qi*scratch_stride;
    part_m   += qi*scratch_stride;
    part_l   += qi*scratch_stride;

    const int kvh = h / G;
    const int hl  = h % G;

    float M = -FLT_MAX;
    for (int c = 0; c < n_chunks; ++c) {
        M = fmaxf(M, part_m[(kvh*n_chunks + c)*G + hl]);
    }
    float L   = 0.0f;
    float acc = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        const int slot = kvh*n_chunks + c;
        const float m = part_m[slot*G + hl];
        if (m == -FLT_MAX) {
            continue;
        }
        const float w = __expf(m - M);
        L   = fmaf(part_l[slot*G + hl], w, L);
        acc = fmaf(part_acc[((int64_t) slot*G + hl)*QSA_HD + d], w, acc);
    }
    dst[qi*s_dt + h*s_dh + d] = L > 0.0f ? acc / L : 0.0f;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_TURING
#define QSA_VOLTA_MMA 1
#else
#define QSA_VOLTA_MMA 0
#endif

static __device__ __forceinline__ void qsa_mma884(float * c, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if QSA_VOLTA_MMA
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(c, a0, a1, b0, b1);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ uint32_t qsa_pack_h2(const float lo_k, const float hi_k) {  
    half2 h = __floats2half2_rn(lo_k, hi_k);
    return *reinterpret_cast<uint32_t *>(&h);
}

#define QSA_QS (QSA_HD + 8)  

template <ggml_type T> struct qsa_kv_smem {
    using elem = typename qsa_row_elem<T>::type;
    static constexpr int ROW    = T == GGML_TYPE_F16 ? QSA_HD + 8 : QSA_HD + 16;
    static constexpr int PIECES = QSA_HD*(int) sizeof(elem)/16;  
};

template <ggml_type TK, ggml_type TV>
struct qsa_prompt_smem {
    half  qh[16][QSA_QS];
    half  ql[16][QSA_QS];
    typename qsa_kv_smem<TK>::elem k[QSA_PROMPT_CH][qsa_kv_smem<TK>::ROW];
    typename qsa_kv_smem<TV>::elem v[QSA_PROMPT_CH][qsa_kv_smem<TV>::ROW];
    float ks[QSA_PROMPT_CH][QSA_HD/32];    
    float vs[QSA_PROMPT_CH][QSA_HD/32];    

    float part[4][16][QSA_PROMPT_CH + ((TK == GGML_TYPE_Q8_0 && TV == GGML_TYPE_Q8_0) ? 1 : 4)];  
    float s[16][QSA_PROMPT_CH + 4];        
    float qmax[QSA_PROMPT_THREADS/32];
    float alpha[16];
    float lsum[16];
    float mrow[16];
    int   cell[QSA_PROMPT_CH];
};

template <int G, ggml_type TK, ggml_type TV>
static __global__ void __launch_bounds__(QSA_PROMPT_THREADS) qsa_attn_prompt_kernel(
        const float * __restrict__ q, const int64_t s_qh, const int64_t s_qt,
        const qsa_kv kv, const int32_t * __restrict__ ids, const int n_sel, const int n_tps, const float scale_log2,
        float * __restrict__ dst, const int64_t s_dh, const int64_t s_dt) {
#if QSA_VOLTA_MMA
    constexpr int CH = QSA_PROMPT_CH;

    extern __shared__ __align__(16) unsigned char qsa_smem_raw[];
    qsa_prompt_smem<TK, TV> & S = *reinterpret_cast<qsa_prompt_smem<TK, TV> *>(qsa_smem_raw);

    const int qi  = blockIdx.x;
    const int kvh = blockIdx.y;

    q   += qi*s_qt + (int64_t) kvh*G*s_qh;
    dst += qi*s_dt + (int64_t) kvh*G*s_dh;
    ids += (int64_t) qi*n_sel;

    const int64_t s = qi / n_tps;
    const char * k_base = kv.k + kvh*kv.nbk1 + s*kv.nbk3;
    const char * v_base = kv.v + kvh*kv.nbv1 + s*kv.nbv3;

    const int t    = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int qp   = (lane >> 2) & 3;                  
    const int jj   = (lane & 3) + 4*(lane >> 4);       
    const int crow = (lane & 1) + 4*(lane >> 4);       
    const int ccol = lane & 2;                         

    float qm = 0.0f;
    for (int i = t; i < G*QSA_HD; i += QSA_PROMPT_THREADS) {
        qm = fmaxf(qm, fabsf(q[(i / QSA_HD)*s_qh + i % QSA_HD]));
    }
    qm = qsa_warp_max(qm);
    if (lane == 0) {
        S.qmax[warp] = qm;
    }
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) {
        frexpf(qm, &qe);  
    }
    const float qup   = ldexpf(1.0f, 14 - qe);
    const float qdown = ldexpf(scale_log2, qe - 14);
    for (int i = t; i < 16*QSA_HD; i += QSA_PROMPT_THREADS) {
        const int h = i / QSA_HD;
        const int d = i % QSA_HD;
        const float x = h < G ? q[h*s_qh + d]*qup : 0.0f;
        const half hi = __float2half_rn(x);
        S.qh[h][d] = hi;
        S.ql[h][d] = __float2half_rn(x - __half2float(hi));
    }
    if (t < 16) {
        S.mrow[t] = -INFINITY;
        S.lsum[t] = 0.0f;
    }

    float acc[2][2][8];
#pragma unroll
    for (int rb = 0; rb < 2; ++rb) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[rb][nt][i] = 0.0f;
            }
        }
    }

    for (int c0 = 0; c0 < n_sel; c0 += CH) {

        if (__ldg(ids + c0) < 0) {
            break;
        }
        const int nh = min(CH, n_sel - c0);
        if (t < CH) {
            S.cell[t] = t < nh ? ids[c0 + t] : -1;
        }
        __syncthreads();  

        for (int i = t; i < CH*8; i += QSA_PROMPT_THREADS) {
            const int c    = i / 8;
            const int part = i % 8;
            const int cell = S.cell[c];
            if (cell >= 0) {
                qsa_row_to_smem<TK>(k_base + cell*kv.nbk2, S.k[c], S.ks[c], part, 8);
                qsa_row_to_smem<TV>(v_base + cell*kv.nbv2, S.v[c], S.vs[c], part, 8);
            } else {
                for (int d = part; d < qsa_kv_smem<TK>::PIECES; d += 8) {
                    ((uint4 *) S.k[c])[d] = make_uint4(0, 0, 0, 0);
                }
                for (int d = part; d < qsa_kv_smem<TV>::PIECES; d += 8) {
                    ((uint4 *) S.v[c])[d] = make_uint4(0, 0, 0, 0);
                }
                S.ks[c][part] = 0.0f;
                S.vs[c][part] = 0.0f;
            }
        }
        __syncthreads();

        {
            constexpr int NG = TK == GGML_TYPE_F16 ? 1 : 2;  
            float tg[NG][2][8], tgl[NG][2][8];
#pragma unroll
            for (int g = 0; g < NG; ++g) {
#pragma unroll
                for (int rb = 0; rb < 2; ++rb) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        tg[g][rb][i] = 0.0f;
                        tgl[g][rb][i] = 0.0f;
                    }
                }
            }
            const int cell_b = qp*8 + jj;
#pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const int d0 = warp*64 + ks*4;
                const int g  = NG == 1 ? 0 : ks >> 3;
                uint32_t b0, b1;
                if constexpr (TK == GGML_TYPE_F16) {
                    const uint2 raw = *reinterpret_cast<const uint2 *>(&S.k[cell_b][d0]);
                    b0 = raw.x;
                    b1 = raw.y;
                } else {
                    const uint32_t raw = *reinterpret_cast<const uint32_t *>(&S.k[cell_b][d0]);
                    b0 = qsa_i8x2_to_h2(raw & 0xffffu);
                    b1 = qsa_i8x2_to_h2(raw >> 16);
                }
#pragma unroll
                for (int rb = 0; rb < 2; ++rb) {
                    const uint2 ah = *reinterpret_cast<const uint2 *>(&S.qh[rb*8 + jj][d0]);
                    const uint2 al = *reinterpret_cast<const uint2 *>(&S.ql[rb*8 + jj][d0]);
                    qsa_mma884(tg[g][rb], ah.x, ah.y, b0, b1);
                    qsa_mma884(tgl[g][rb], al.x, al.y, b0, b1);
                }
            }
#pragma unroll
            for (int rb = 0; rb < 2; ++rb) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row  = rb*8 + crow + 2*((i >> 1) & 1);
                    const int cell = qp*8 + ccol + 4*(i >> 2) + (i & 1);
                    if constexpr (NG == 1) {
                        S.part[warp][row][cell] = tg[0][rb][i] + tgl[0][rb][i];
                    } else {
                        S.part[warp][row][cell] = (tg[0][rb][i] + tgl[0][rb][i])*S.ks[cell][2*warp + 0] +
                                                  (tg[1][rb][i] + tgl[1][rb][i])*S.ks[cell][2*warp + 1];
                    }
                }
            }
        }
        __syncthreads();

        {
            constexpr int PER = CH/8;
            const int r   = t >> 3;
            const int sub = t & 7;
            float x[PER];
            float mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const int c = sub*PER + j;
                const float sum4 = ((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c];
                x[j] = c < nh && S.cell[c] >= 0 ? sum4*qdown : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            }
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.s[r][sub*PER + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, o);
            }
            __syncwarp();
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r]  = fmaf(S.lsum[r], a, sum);
                S.mrow[r]  = m_new;
            }
        }
        __syncthreads();

        {
            const int vg = 2*warp + (qp >> 1);  
            float vmax = 1.0f;
            if constexpr (TV != GGML_TYPE_F16) {
                vmax = 0.0f;
                for (int c = 0; c < CH; ++c) {
                    if constexpr (TV == GGML_TYPE_Q4_0) {
                         vmax = fmaxf(vmax, fabsf(S.vs[c][vg]));
                     } else {
                         vmax = fmaxf(vmax, S.vs[c][vg]);
                     }
                }
            }
            const float vup   = vmax > 0.0f ? 16384.0f/vmax : 0.0f;
            const float vdown = vmax*(1.0f/16384.0f);

            float tmp[2][2][8], tmpl[2][2][8];
#pragma unroll
            for (int rb = 0; rb < 2; ++rb) {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        tmp[rb][nt][i]  = 0.0f;
                        tmpl[rb][nt][i] = 0.0f;
                    }
                }
            }
#pragma unroll
            for (int ks = 0; ks < CH/4; ++ks) {
                const int cs = ks*4;
                float w[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    w[e] = S.vs[cs + e][vg]*vup;
                }
                uint2 ah[2];
                uint2 al[2];
#pragma unroll
                for (int rb = 0; rb < 2; ++rb) {
                    const float4 pv = *reinterpret_cast<const float4 *>(&S.s[rb*8 + jj][cs]);
                    const float p0 = pv.x*w[0];
                    const float p1 = pv.y*w[1];
                    const float p2 = pv.z*w[2];
                    const float p3 = pv.w*w[3];
                    ah[rb].x = qsa_pack_h2(p0, p1);
                    ah[rb].y = qsa_pack_h2(p2, p3);
                    const float2 f01 = __half22float2(*reinterpret_cast<const half2 *>(&ah[rb].x));
                    const float2 f23 = __half22float2(*reinterpret_cast<const half2 *>(&ah[rb].y));
                    al[rb].x = qsa_pack_h2(p0 - f01.x, p1 - f01.y);
                    al[rb].y = qsa_pack_h2(p2 - f23.x, p3 - f23.y);
                }
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int d = warp*64 + qp*16 + nt*8 + jj;
                    uint32_t b0, b1;
                    if constexpr (TV == GGML_TYPE_F16) {
                        const half2 h0 = __halves2half2(S.v[cs + 0][d], S.v[cs + 1][d]);
                        const half2 h1 = __halves2half2(S.v[cs + 2][d], S.v[cs + 3][d]);
                        b0 = *reinterpret_cast<const uint32_t *>(&h0);
                        b1 = *reinterpret_cast<const uint32_t *>(&h1);
                    } else {
                        const uint32_t x0 = (uint8_t) S.v[cs + 0][d] | ((uint32_t) (uint8_t) S.v[cs + 1][d] << 8);
                        const uint32_t x1 = (uint8_t) S.v[cs + 2][d] | ((uint32_t) (uint8_t) S.v[cs + 3][d] << 8);
                        b0 = qsa_i8x2_to_h2(x0);
                        b1 = qsa_i8x2_to_h2(x1);
                    }
#pragma unroll
                    for (int rb = 0; rb < 2; ++rb) {
                        qsa_mma884(tmp[rb][nt], ah[rb].x, ah[rb].y, b0, b1);
                        qsa_mma884(tmpl[rb][nt], al[rb].x, al[rb].y, b0, b1);
                    }
                }
            }
#pragma unroll
            for (int rb = 0; rb < 2; ++rb) {
                const float a0 = S.alpha[rb*8 + crow];
                const float a1 = S.alpha[rb*8 + crow + 2];
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[rb][nt][i] = fmaf(acc[rb][nt][i], ((i >> 1) & 1) ? a1 : a0,
                                              (tmp[rb][nt][i] + tmpl[rb][nt][i])*vdown);
                    }
                }
            }
        }
    }
    __syncthreads();

#pragma unroll
    for (int rb = 0; rb < 2; ++rb) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = rb*8 + crow + 2*h;
            if (row >= G) {
                continue;
            }
            const float l   = S.lsum[row];
            const float inv = l > 0.0f ? 1.0f/l : 0.0f;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    const int i = hh*4 + h*2;  
                    const int d = warp*64 + qp*16 + nt*8 + ccol + 4*hh;
                    *reinterpret_cast<float2 *>(dst + row*s_dh + d) =
                        make_float2(acc[rb][nt][i]*inv, acc[rb][nt][i + 1]*inv);
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(q, s_qh, s_qt, kv, ids, n_sel, n_tps, scale_log2, dst, s_dh, s_dt);
    NO_DEVICE_CODE;
#endif  
}

template <ggml_type T> struct qsa_prompt_row {
    static constexpr int BYTES  = T == GGML_TYPE_F16 ? (QSA_HD + 8)*2 : QSA_HD + 16;
    static constexpr int PIECES = (T == GGML_TYPE_F16 ? QSA_HD*2 : QSA_HD + (QSA_HD/32)*2)/16;
};

static __device__ __forceinline__ int byte_offset(const int d) {
    return d + ((d >> 5) << 1) + 2;
}

static __device__ __forceinline__ uint32_t read_word(const int8_t * row, const int d) {
    const int o = byte_offset(d);
    return (uint32_t) *reinterpret_cast<const uint16_t *>(row + o) |
           ((uint32_t) *reinterpret_cast<const uint16_t *>(row + o + 2) << 16);
}

template <ggml_type T>
static __device__ __forceinline__ void qsa_row_load_v2(const char * row, unsigned char * dst, const int piece) {
    uint4 v = make_uint4(0, 0, 0, 0);
    if (row != nullptr) {
        v = __ldg(reinterpret_cast<const uint4 *>(row) + piece);
    }
    reinterpret_cast<uint4 *>(dst)[piece] = v;
}

template <ggml_type T>
static __device__ __forceinline__ void qsa_row_scales_v2(const char * row, float * dsc, const int part) {
    if constexpr (T == GGML_TYPE_F16) {
        GGML_UNUSED_VARS(row);
        dsc[part] = 1.0f;
    } else {
        static_assert(T == GGML_TYPE_Q8_0, "unsupported type");
        dsc[part] = row != nullptr ? __half2float(*reinterpret_cast<const half *>(row + part*(QK8_0 + 2))) : 0.0f;
    }
}

template <ggml_type TK, ggml_type TV>
struct qsa_prompt_smem_v2 {
    static constexpr int ROW_BYTES = qsa_prompt_row<TK>::BYTES > qsa_prompt_row<TV>::BYTES
        ? qsa_prompt_row<TK>::BYTES : qsa_prompt_row<TV>::BYTES;
    static constexpr int KROW = ROW_BYTES/(int) sizeof(typename qsa_kv_smem<TK>::elem);
    static constexpr int VROW = ROW_BYTES/(int) sizeof(typename qsa_kv_smem<TV>::elem);
    half  qh[16][QSA_QS];
    half  ql[16][QSA_QS];
    unsigned char tile[QSA_PROMPT_CH][ROW_BYTES];  
    float ks[QSA_PROMPT_CH][QSA_HD/32];    
    float vs[QSA_PROMPT_CH][QSA_HD/32];    
    float part[4][16][QSA_PROMPT_CH + 4];  
    float s[16][QSA_PROMPT_CH + 4];        
    float qmax[QSA_PROMPT_THREADS/32];
    float alpha[16];
    float lsum[16];
    float mrow[16];
    int   cell[QSA_PROMPT_CH];
};

template <int G, ggml_type TK, ggml_type TV>
static __global__ void __launch_bounds__(QSA_PROMPT_THREADS) qsa_attn_prompt_kernel_v2(
        const float * __restrict__ q, const int64_t s_qh, const int64_t s_qt,
        const qsa_kv kv, const int32_t * __restrict__ ids, const int n_sel, const int n_tps, const float scale_log2,
        float * __restrict__ dst, const int64_t s_dh, const int64_t s_dt) {
#if QSA_VOLTA_MMA
    constexpr int CH = QSA_PROMPT_CH;

    extern __shared__ __align__(16) unsigned char qsa_smem_raw[];
    qsa_prompt_smem_v2<TK, TV> & S = *reinterpret_cast<qsa_prompt_smem_v2<TK, TV> *>(qsa_smem_raw);
    using elem_k = typename qsa_kv_smem<TK>::elem;
    using elem_v = typename qsa_kv_smem<TV>::elem;

    elem_k (* const K)[qsa_prompt_smem_v2<TK, TV>::KROW] =
        reinterpret_cast<elem_k (*)[qsa_prompt_smem_v2<TK, TV>::KROW]>(&S.tile[0][0]);
    elem_v (* const V)[qsa_prompt_smem_v2<TK, TV>::VROW] =
        reinterpret_cast<elem_v (*)[qsa_prompt_smem_v2<TK, TV>::VROW]>(&S.tile[0][0]);

    const int qi  = blockIdx.x;
    const int kvh = blockIdx.y;

    q   += qi*s_qt + (int64_t) kvh*G*s_qh;
    dst += qi*s_dt + (int64_t) kvh*G*s_dh;
    ids += (int64_t) qi*n_sel;

    const int64_t s = qi / n_tps;
    const char * k_base = kv.k + kvh*kv.nbk1 + s*kv.nbk3;
    const char * v_base = kv.v + kvh*kv.nbv1 + s*kv.nbv3;

    const int t    = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int qp   = (lane >> 2) & 3;                  
    const int jj   = (lane & 3) + 4*(lane >> 4);       
    const int crow = (lane & 1) + 4*(lane >> 4);       
    const int ccol = lane & 2;                         

    float qm = 0.0f;
    for (int i = t; i < G*QSA_HD; i += QSA_PROMPT_THREADS) {
        qm = fmaxf(qm, fabsf(q[(i / QSA_HD)*s_qh + i % QSA_HD]));
    }
    qm = qsa_warp_max(qm);
    if (lane == 0) {
        S.qmax[warp] = qm;
    }
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) {
        frexpf(qm, &qe);  
    }
    const float qup   = ldexpf(1.0f, 14 - qe);
    const float qdown = ldexpf(scale_log2, qe - 14);
    for (int i = t; i < 16*QSA_HD; i += QSA_PROMPT_THREADS) {
        const int h = i / QSA_HD;
        const int d = i % QSA_HD;
        const float x = h < G ? q[h*s_qh + d]*qup : 0.0f;
        const half hi = __float2half_rn(x);
        S.qh[h][d] = hi;
        S.ql[h][d] = __float2half_rn(x - __half2float(hi));
    }
    if (t < 16) {
        S.mrow[t] = -INFINITY;
        S.lsum[t] = 0.0f;
    }

    float acc[2][2][8];
#pragma unroll
    for (int rb = 0; rb < 2; ++rb) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[rb][nt][i] = 0.0f;
            }
        }
    }

    for (int c0 = 0; c0 < n_sel; c0 += CH) {

        if (__ldg(ids + c0) < 0) {
            break;
        }
        const int nh = min(CH, n_sel - c0);
        if (t < CH) {
            S.cell[t] = t < nh ? ids[c0 + t] : -1;
        }
        __syncthreads();  

        for (int i = t; i < CH*8; i += QSA_PROMPT_THREADS) {
            const int c    = i / 8;
            const int part = i % 8;
            const int cell = S.cell[c];
            qsa_row_scales_v2<TK>(cell >= 0 ? k_base + cell*kv.nbk2 : nullptr, S.ks[c], part);
        }
        for (int i = t; i < CH*qsa_prompt_row<TK>::PIECES; i += QSA_PROMPT_THREADS) {
            const int c    = i / qsa_prompt_row<TK>::PIECES;
            const int p    = i % qsa_prompt_row<TK>::PIECES;
            const int cell = S.cell[c];
            qsa_row_load_v2<TK>(cell >= 0 ? k_base + cell*kv.nbk2 : nullptr, (unsigned char *) K[c], p);
        }
        __syncthreads();

        {
            constexpr int NG = TK == GGML_TYPE_F16 ? 1 : 2;  
            float tg[NG][2][8], tgl[NG][2][8];
#pragma unroll
            for (int g = 0; g < NG; ++g) {
#pragma unroll
                for (int rb = 0; rb < 2; ++rb) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        tg[g][rb][i] = 0.0f;
                        tgl[g][rb][i] = 0.0f;
                    }
                }
            }
            const int cell_b = qp*8 + jj;
#pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const int d0 = warp*64 + ks*4;
                const int g  = NG == 1 ? 0 : ks >> 3;
                uint32_t b0, b1;
                if constexpr (TK == GGML_TYPE_F16) {
                    const uint2 raw = *reinterpret_cast<const uint2 *>(&K[cell_b][d0]);
                    b0 = raw.x;
                    b1 = raw.y;
                } else {
                    const uint32_t raw = read_word(K[cell_b], d0);
                    b0 = qsa_i8x2_to_h2(raw & 0xffffu);
                    b1 = qsa_i8x2_to_h2(raw >> 16);
                }
#pragma unroll
                for (int rb = 0; rb < 2; ++rb) {
                    const uint2 ah = *reinterpret_cast<const uint2 *>(&S.qh[rb*8 + jj][d0]);
                    const uint2 al = *reinterpret_cast<const uint2 *>(&S.ql[rb*8 + jj][d0]);
                    qsa_mma884(tg[g][rb], ah.x, ah.y, b0, b1);
                    qsa_mma884(tgl[g][rb], al.x, al.y, b0, b1);
                }
            }
#pragma unroll
            for (int rb = 0; rb < 2; ++rb) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row  = rb*8 + crow + 2*((i >> 1) & 1);
                    const int cell = qp*8 + ccol + 4*(i >> 2) + (i & 1);
                    if constexpr (NG == 1) {
                        S.part[warp][row][cell] = tg[0][rb][i] + tgl[0][rb][i];
                    } else {
                        S.part[warp][row][cell] = (tg[0][rb][i] + tgl[0][rb][i])*S.ks[cell][2*warp + 0] +
                                                  (tg[1][rb][i] + tgl[1][rb][i])*S.ks[cell][2*warp + 1];
                    }
                }
            }
        }
        __syncthreads();

        for (int i = t; i < CH*8; i += QSA_PROMPT_THREADS) {
            const int c    = i / 8;
            const int part = i % 8;
            const int cell = S.cell[c];
            qsa_row_scales_v2<TV>(cell >= 0 ? v_base + cell*kv.nbv2 : nullptr, S.vs[c], part);
        }
        for (int i = t; i < CH*qsa_prompt_row<TV>::PIECES; i += QSA_PROMPT_THREADS) {
            const int c    = i / qsa_prompt_row<TV>::PIECES;
            const int p    = i % qsa_prompt_row<TV>::PIECES;
            const int cell = S.cell[c];
            qsa_row_load_v2<TV>(cell >= 0 ? v_base + cell*kv.nbv2 : nullptr, (unsigned char *) V[c], p);
        }

        {
            constexpr int PER = CH/8;
            const int r   = t >> 3;
            const int sub = t & 7;
            float x[PER];
            float mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const int c = sub*PER + j;
                const float sum4 = ((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c];
                x[j] = c < nh && S.cell[c] >= 0 ? sum4*qdown : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            }
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.s[r][sub*PER + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, o);
            }
            __syncwarp();
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r]  = fmaf(S.lsum[r], a, sum);
                S.mrow[r]  = m_new;
            }
        }
        __syncthreads();

        {
            const int vg = 2*warp + (qp >> 1);  
            float vmax = 1.0f;
            if constexpr (TV == GGML_TYPE_Q8_0) {
                vmax = 0.0f;
                for (int c = 0; c < CH; ++c) {
                    vmax = fmaxf(vmax, S.vs[c][vg]);
                }
            }
            const float vup   = vmax > 0.0f ? 16384.0f/vmax : 0.0f;
            const float vdown = vmax*(1.0f/16384.0f);

            float tmp[2][2][8], tmpl[2][2][8];
#pragma unroll
            for (int rb = 0; rb < 2; ++rb) {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        tmp[rb][nt][i]  = 0.0f;
                        tmpl[rb][nt][i] = 0.0f;
                    }
                }
            }
#pragma unroll
            for (int ks = 0; ks < CH/4; ++ks) {
                const int cs = ks*4;
                float w[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    w[e] = S.vs[cs + e][vg]*vup;
                }
                uint2 ah[2];
                uint2 al[2];
#pragma unroll
                for (int rb = 0; rb < 2; ++rb) {
                    const float4 pv = *reinterpret_cast<const float4 *>(&S.s[rb*8 + jj][cs]);
                    const float p0 = pv.x*w[0];
                    const float p1 = pv.y*w[1];
                    const float p2 = pv.z*w[2];
                    const float p3 = pv.w*w[3];
                    ah[rb].x = qsa_pack_h2(p0, p1);
                    ah[rb].y = qsa_pack_h2(p2, p3);
                    const float2 f01 = __half22float2(*reinterpret_cast<const half2 *>(&ah[rb].x));
                    const float2 f23 = __half22float2(*reinterpret_cast<const half2 *>(&ah[rb].y));
                    al[rb].x = qsa_pack_h2(p0 - f01.x, p1 - f01.y);
                    al[rb].y = qsa_pack_h2(p2 - f23.x, p3 - f23.y);
                }
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int d = warp*64 + qp*16 + nt*8 + jj;
                    uint32_t b0, b1;
                    if constexpr (TV == GGML_TYPE_F16) {
                        const half2 h0 = __halves2half2(V[cs + 0][d], V[cs + 1][d]);
                        const half2 h1 = __halves2half2(V[cs + 2][d], V[cs + 3][d]);
                        b0 = *reinterpret_cast<const uint32_t *>(&h0);
                        b1 = *reinterpret_cast<const uint32_t *>(&h1);
                    } else {
                        const uint32_t x0 = (uint8_t) V[cs + 0][byte_offset(d)] | ((uint32_t) (uint8_t) V[cs + 1][byte_offset(d)] << 8);
                        const uint32_t x1 = (uint8_t) V[cs + 2][byte_offset(d)] | ((uint32_t) (uint8_t) V[cs + 3][byte_offset(d)] << 8);
                        b0 = qsa_i8x2_to_h2(x0);
                        b1 = qsa_i8x2_to_h2(x1);
                    }
#pragma unroll
                    for (int rb = 0; rb < 2; ++rb) {
                        qsa_mma884(tmp[rb][nt], ah[rb].x, ah[rb].y, b0, b1);
                        qsa_mma884(tmpl[rb][nt], al[rb].x, al[rb].y, b0, b1);
                    }
                }
            }
#pragma unroll
            for (int rb = 0; rb < 2; ++rb) {
                const float a0 = S.alpha[rb*8 + crow];
                const float a1 = S.alpha[rb*8 + crow + 2];
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[rb][nt][i] = fmaf(acc[rb][nt][i], ((i >> 1) & 1) ? a1 : a0,
                                              (tmp[rb][nt][i] + tmpl[rb][nt][i])*vdown);
                    }
                }
            }
        }
    }
    __syncthreads();

#pragma unroll
    for (int rb = 0; rb < 2; ++rb) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = rb*8 + crow + 2*h;
            if (row >= G) {
                continue;
            }
            const float l   = S.lsum[row];
            const float inv = l > 0.0f ? 1.0f/l : 0.0f;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    const int i = hh*4 + h*2;  
                    const int d = warp*64 + qp*16 + nt*8 + ccol + 4*hh;
                    *reinterpret_cast<float2 *>(dst + row*s_dh + d) =
                        make_float2(acc[rb][nt][i]*inv, acc[rb][nt][i + 1]*inv);
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(q, s_qh, s_qt, kv, ids, n_sel, n_tps, scale_log2, dst, s_dh, s_dt);
    NO_DEVICE_CODE;
#endif  
}

template <ggml_type TK, ggml_type TV>
static bool use_tile() {
    static const bool enabled = [] {

        return (TK == GGML_TYPE_F16 && TV == GGML_TYPE_F16);
    }();
    return enabled;
}

static bool aligned_tile(const qsa_kv & kv) {
    const uintptr_t a = (uintptr_t) kv.k | (uintptr_t) kv.v;
    const int64_t   s = kv.nbk1 | kv.nbk2 | kv.nbk3 | kv.nbv1 | kv.nbv2 | kv.nbv3;
    return (a & 15) == 0 && (s & 15) == 0;
}

template <int G, ggml_type TK, ggml_type TV>
static void qsa_attn_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    static_assert(G == 8 || G == 12, "unsupported QSA group width");
    const ggml_tensor * q   = dst->src[0];
    const ggml_tensor * k   = dst->src[1];
    const ggml_tensor * v   = dst->src[2];
    const ggml_tensor * ids = dst->src[3];

    const float scale = ggml_get_op_params_f32(dst, 0);

    const int64_t n_head    = q->ne[1];
    const int64_t n_tokens  = q->ne[2];
    const int64_t n_head_kv = k->ne[1];
    const int64_t n_stream  = k->ne[3];
    const int     n_sel     = (int) ids->ne[0];
    const int     n_tps     = (int) (n_tokens/n_stream);

    const qsa_kv kv = {
        (const char *) k->data, (const char *) v->data,
        (int64_t) k->nb[1], (int64_t) k->nb[2], (int64_t) k->nb[3],
        (int64_t) v->nb[1], (int64_t) v->nb[2], (int64_t) v->nb[3],
    };

    const float * q_d   = (const float *)   q->data;
    const int32_t * i_d = (const int32_t *) ids->data;
    float * dst_d       = (float *)         dst->data;

    const int64_t s_qh = q->nb[1]/sizeof(float);
    const int64_t s_qt = q->nb[2]/sizeof(float);
    const int64_t s_dh = dst->nb[1]/sizeof(float);
    const int64_t s_dt = dst->nb[2]/sizeof(float);

    cudaStream_t stream = ctx.stream();

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    const bool prompt = n_tokens > QSA_ATTN_CHUNK_MAX_TOKENS && GGML_CUDA_CC_IS_NVIDIA(cc) &&
        ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_VOLTA;

    if (prompt) {
        const int smem    = (int) sizeof(qsa_prompt_smem<TK, TV>);
        static bool attr_set[GGML_CUDA_MAX_DEVICES] = { false };
        const int device = ggml_cuda_get_device();
        if constexpr (TK == GGML_TYPE_Q4_0 || TV == GGML_TYPE_Q4_0) {
            if (!attr_set[device]) {
                CUDA_CHECK(cudaFuncSetAttribute(qsa_attn_prompt_kernel<G, TK, TV>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
                attr_set[device] = true;
            }
            const float scale_log2 = 1.4426950408889634f*scale;
            GGML_ASSERT(n_tokens <= 65535);
            qsa_attn_prompt_kernel<G, TK, TV><<<dim3((unsigned) n_tokens, (unsigned) n_head_kv), QSA_PROMPT_THREADS, smem, stream>>>(
                q_d, s_qh, s_qt, kv, i_d, n_sel, n_tps, scale_log2, dst_d, s_dh, s_dt);
        } else {
            const int smem_v2 = (int) sizeof(qsa_prompt_smem_v2<TK, TV>);
            if (!attr_set[device]) {
                CUDA_CHECK(cudaFuncSetAttribute(qsa_attn_prompt_kernel<G, TK, TV>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
                CUDA_CHECK(cudaFuncSetAttribute(qsa_attn_prompt_kernel_v2<G, TK, TV>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_v2));

                int occ_v1 = 0, occ_v2 = 0;
                CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_v1, qsa_attn_prompt_kernel<G, TK, TV>, QSA_PROMPT_THREADS, smem));
                CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_v2, qsa_attn_prompt_kernel_v2<G, TK, TV>, QSA_PROMPT_THREADS, smem_v2));
                GGML_LOG_INFO("%s: qsa prompt kernel: v1 smem %d B, %d CTA/SM; v2 smem %d B, %d CTA/SM (%d threads)\n",
                        __func__, smem, occ_v1, smem_v2, occ_v2, QSA_PROMPT_THREADS);
                attr_set[device] = true;
            }
            const float scale_log2 = 1.4426950408889634f*scale;
            GGML_ASSERT(n_tokens <= 65535);
            if (use_tile<TK, TV>() && aligned_tile(kv)) {
                qsa_attn_prompt_kernel_v2<G, TK, TV><<<dim3((unsigned) n_tokens, (unsigned) n_head_kv), QSA_PROMPT_THREADS, smem_v2, stream>>>(
                    q_d, s_qh, s_qt, kv, i_d, n_sel, n_tps, scale_log2, dst_d, s_dh, s_dt);
            } else {
                qsa_attn_prompt_kernel<G, TK, TV><<<dim3((unsigned) n_tokens, (unsigned) n_head_kv), QSA_PROMPT_THREADS, smem, stream>>>(
                    q_d, s_qh, s_qt, kv, i_d, n_sel, n_tps, scale_log2, dst_d, s_dh, s_dt);
            }
        }
    } else {
        const int n_chunks = (n_sel + QSA_CHUNK - 1)/QSA_CHUNK;

        const int64_t stride = (int64_t) n_chunks*n_head*(QSA_HD + 2);
        ggml_cuda_pool_alloc<float> scratch(ctx.pool(), stride*n_tokens);
        float * part_acc = scratch.get();
        float * part_m   = part_acc + (int64_t) n_chunks*n_head*QSA_HD;
        float * part_l   = part_m   + (int64_t) n_chunks*n_head;

        GGML_ASSERT(n_tokens <= 65535);
        qsa_attn_chunk_kernel<G, TK, TV><<<dim3((unsigned) n_chunks, (unsigned) n_head_kv, (unsigned) n_tokens), QSA_CHUNK_THREADS, 0, stream>>>(
            q_d, s_qh, s_qt, kv, i_d, n_sel, n_tps, scale, part_acc, part_m, part_l, n_chunks, stride);
        qsa_attn_merge_kernel<G><<<dim3((unsigned) n_head, (unsigned) n_tokens), QSA_HD, 0, stream>>>(
            part_acc, part_m, part_l, n_chunks, stride, dst_d, s_dh, s_dt);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <int G>
static void qsa_attn_launch_kv(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];

    if (k->type == GGML_TYPE_Q8_0 && v->type == GGML_TYPE_Q8_0) {
        qsa_attn_launch<G, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(ctx, dst);
    } else if (k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16) {
        qsa_attn_launch<G, GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
    } else if (k->type == GGML_TYPE_Q8_0 && v->type == GGML_TYPE_F16) {
        qsa_attn_launch<G, GGML_TYPE_Q8_0, GGML_TYPE_F16>(ctx, dst);
    } else if (k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_Q8_0) {
        qsa_attn_launch<G, GGML_TYPE_F16, GGML_TYPE_Q8_0>(ctx, dst);
    } else if (k->type == GGML_TYPE_Q4_0 && v->type == GGML_TYPE_Q4_0) {
        qsa_attn_launch<G, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0>(ctx, dst);
    } else {
        GGML_ABORT("fatal error");
    }
}

static int qsa_attn_gqa(const ggml_tensor * dst) {
    const int64_t nq  = dst->src[0]->ne[1];
    const int64_t nkv = dst->src[1]->ne[1];
    if (nkv > 0 && nq % nkv == 0) {
        const int64_t g = nq / nkv;
        if (g == 8 || g == 12) {
            return (int) g;
        }
    }
    return 0;
}

void ggml_cuda_op_qsa_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (qsa_attn_gqa(dst)) {
        case 8:  qsa_attn_launch_kv<8>(ctx, dst);  break;
        case 12: qsa_attn_launch_kv<12>(ctx, dst); break;
        default: GGML_ABORT("unsupported CUDA QSA query heads per KV head");
    }
}

bool ggml_cuda_qsa_attn_supported(int device, const ggml_tensor * dst) {
    GGML_UNUSED(device);
    const ggml_tensor * q   = dst->src[0];
    const ggml_tensor * k   = dst->src[1];
    const ggml_tensor * v   = dst->src[2];
    const ggml_tensor * ids = dst->src[3];

    if (k->ne[0] != QSA_HD || v->ne[0] != QSA_HD || qsa_attn_gqa(dst) == 0) {
        return false;
    }
    const bool q4_pair = k->type == GGML_TYPE_Q4_0 && v->type == GGML_TYPE_Q4_0;
    for (const ggml_tensor * t : { k, v }) {
        if (!q4_pair && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_Q8_0) {
            return false;
        }
        if (t->nb[0] != ggml_type_size(t->type) || t->nb[1] % 16 != 0 || t->nb[2] % 2 != 0) {
            return false;
        }
    }
    if (q->nb[0] != sizeof(float) || q->nb[1] % 16 != 0 || q->nb[2] % 16 != 0) {
        return false;
    }
    return ids->nb[0] == sizeof(int32_t) && ggml_is_contiguous(ids) && dst->nb[0] == sizeof(float) && q->ne[2] <= 65535;
}
