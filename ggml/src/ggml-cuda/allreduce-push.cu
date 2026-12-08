#include "allreduce-push.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include "ggml-impl.h"

#include <climits>
#include <cstdint>

static constexpr int    GGML_CUDA_AR_PUSH_MAX_RANKS    = 8;
static constexpr int    GGML_CUDA_AR_PUSH_BLOCKS       = 80;
static constexpr int    GGML_CUDA_AR_PUSH_THREADS      = 128;
static constexpr int    GGML_CUDA_AR_PUSH_EPOCHS       = 2;
static constexpr size_t GGML_CUDA_AR_PUSH_MAX_BYTES    = 512 * 1024;
static constexpr size_t GGML_CUDA_AR_PUSH_SIGNAL_BYTES =
    ((GGML_CUDA_AR_PUSH_BLOCKS * sizeof(uint32_t) + 127) / 128) * 128;

static constexpr uint16_t GGML_CUDA_AR_PUSH_SENTINEL_H  = 0xFFFFu;
static constexpr uint16_t GGML_CUDA_AR_PUSH_ESCAPE_H    = 0x7FFFu;
static constexpr uint32_t GGML_CUDA_AR_PUSH_SENTINEL    = 0xFFFFFFFFu;
static constexpr uint32_t GGML_CUDA_AR_PUSH_ESCAPE      = 0x7FFFFFFFu;

struct ggml_cuda_ar_push {
    size_t n;
    int    devices[GGML_CUDA_AR_PUSH_MAX_RANKS];
    char * bufs[GGML_CUDA_AR_PUSH_MAX_RANKS];

    bool   hier;
    int    clique_slot[GGML_CUDA_AR_PUSH_MAX_RANKS];
    int    clique_peer[GGML_CUDA_AR_PUSH_MAX_RANKS];
    int    pair[GGML_CUDA_AR_PUSH_MAX_RANKS];
    int    clique_id[GGML_CUDA_AR_PUSH_MAX_RANKS];
    int    clique_members[GGML_CUDA_AR_PUSH_MAX_RANKS][3];
};

struct ggml_cuda_ar_push_ptrs {
    char * ptrs[GGML_CUDA_AR_PUSH_MAX_RANKS];
};

union ggml_cuda_ar_push_pack {
    uint4  bits;
    float4 vals;
    __half halves[8];
};

static __device__ __forceinline__ uint4 ggml_cuda_ar_push_ld_volatile(const uint4 * p) {
    uint4 v;
    asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

static __device__ __forceinline__ void ggml_cuda_ar_push_st_volatile(uint4 * p, uint4 v) {
    asm volatile("st.volatile.global.v4.b32 [%4], {%0, %1, %2, %3};"
                 :
                 : "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(p)
                 : "memory");
}

static __device__ __forceinline__ uint16_t ggml_cuda_ar_push_to_half(const float x) {
    const uint16_t h = __half_as_ushort(__float2half_rn(x));
    return h == GGML_CUDA_AR_PUSH_SENTINEL_H ? GGML_CUDA_AR_PUSH_ESCAPE_H : h;
}

template <int nranks, bool paired = false>
static __global__ void __launch_bounds__(GGML_CUDA_AR_PUSH_THREADS, 1) ggml_cuda_ar_push_f32(
        const ggml_cuda_ar_push_ptrs bufs, const float * input, float * output, const int rank, const int n_packs, const int elements, float * other = nullptr, const int first_packs = 0) {
    char     * local  = bufs.ptrs[rank];
    uint32_t * epochs = reinterpret_cast<uint32_t *>(local);
    const uint32_t epoch = epochs[blockIdx.x];
    const size_t base = GGML_CUDA_AR_PUSH_SIGNAL_BYTES +
                        (size_t) epoch * nranks * GGML_CUDA_AR_PUSH_MAX_BYTES;
    const int stride = gridDim.x * blockDim.x;

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_packs; i += stride) {
        const bool second = paired && i >= first_packs;
        const int pos = second ? i - first_packs : i;
        const int k = 4*pos;
        uint4 v;
        if (paired || k+4 <= elements) {
            v = reinterpret_cast<const uint4 *>(second ? other : input)[pos];
        } else {
            v = make_uint4(__float_as_uint(input[k]),
                k+1 < elements ? __float_as_uint(input[k+1]) : 0,
                k+2 < elements ? __float_as_uint(input[k+2]) : 0, 0);
        }

        if (v.x == GGML_CUDA_AR_PUSH_SENTINEL) { v.x = GGML_CUDA_AR_PUSH_ESCAPE; }
        if (v.y == GGML_CUDA_AR_PUSH_SENTINEL) { v.y = GGML_CUDA_AR_PUSH_ESCAPE; }
        if (v.z == GGML_CUDA_AR_PUSH_SENTINEL) { v.z = GGML_CUDA_AR_PUSH_ESCAPE; }
        if (v.w == GGML_CUDA_AR_PUSH_SENTINEL) { v.w = GGML_CUDA_AR_PUSH_ESCAPE; }

        #pragma unroll
        for (int dst = 0; dst < nranks; ++dst) {
            uint4 * slot = reinterpret_cast<uint4 *>(
                bufs.ptrs[dst] + base + (size_t) rank * GGML_CUDA_AR_PUSH_MAX_BYTES);
            ggml_cuda_ar_push_st_volatile(slot + i, v);
        }
    }

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_packs; i += stride) {
        ggml_cuda_ar_push_pack packs[nranks];
        bool ready = false;
        while (!ready) {
            ready = true;
            #pragma unroll
            for (int src = 0; src < nranks; ++src) {
                const uint4 * slot = reinterpret_cast<const uint4 *>(
                    local + base + (size_t) src * GGML_CUDA_AR_PUSH_MAX_BYTES);
                packs[src].bits = ggml_cuda_ar_push_ld_volatile(slot + i);
                ready = ready &&
                        packs[src].bits.x != GGML_CUDA_AR_PUSH_SENTINEL &&
                        packs[src].bits.y != GGML_CUDA_AR_PUSH_SENTINEL &&
                        packs[src].bits.z != GGML_CUDA_AR_PUSH_SENTINEL &&
                        packs[src].bits.w != GGML_CUDA_AR_PUSH_SENTINEL;
            }
        }

        float4 sum = packs[0].vals;
        #pragma unroll
        for (int src = 1; src < nranks; ++src) {
            const float4 p = packs[src].vals;
            sum.x += p.x;
            sum.y += p.y;
            sum.z += p.z;
            sum.w += p.w;
        }
        const bool second = paired && i >= first_packs;
        const int pos = second ? i - first_packs : i;
        const int k = 4*pos;
        if (paired || k+4 <= elements) {
            reinterpret_cast<float4 *>(second ? other : output)[pos] = sum;
        } else {
            output[k] = sum.x;
            if (k+1 < elements) output[k+1] = sum.y;
            if (k+2 < elements) output[k+2] = sum.z;
        }

        const uint4 empty = make_uint4(GGML_CUDA_AR_PUSH_SENTINEL, GGML_CUDA_AR_PUSH_SENTINEL,
                                       GGML_CUDA_AR_PUSH_SENTINEL, GGML_CUDA_AR_PUSH_SENTINEL);
        #pragma unroll
        for (int src = 0; src < nranks; ++src) {
            uint4 * slot = reinterpret_cast<uint4 *>(
                local + base + (size_t) src * GGML_CUDA_AR_PUSH_MAX_BYTES);
            ggml_cuda_ar_push_st_volatile(slot + i, empty);
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        epochs[blockIdx.x] = (epoch + 1) % GGML_CUDA_AR_PUSH_EPOCHS;
    }
}

template <int nranks>
static __global__ void __launch_bounds__(GGML_CUDA_AR_PUSH_THREADS, 1) ggml_cuda_ar_push_f32_via_f16(
        const ggml_cuda_ar_push_ptrs bufs, const float * input, float * output, const int rank, const int n_packs) {
    char     * local  = bufs.ptrs[rank];
    uint32_t * epochs = reinterpret_cast<uint32_t *>(local);
    const uint32_t epoch = epochs[blockIdx.x];
    const size_t base = GGML_CUDA_AR_PUSH_SIGNAL_BYTES +
                        (size_t) epoch * nranks * GGML_CUDA_AR_PUSH_MAX_BYTES;
    const int stride = gridDim.x * blockDim.x;

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_packs; i += stride) {
        const float4 lo = reinterpret_cast<const float4 *>(input)[2 * i];
        const float4 hi = reinterpret_cast<const float4 *>(input)[2 * i + 1];
        const uint4 v = make_uint4(
            (uint32_t) ggml_cuda_ar_push_to_half(lo.x) | ((uint32_t) ggml_cuda_ar_push_to_half(lo.y) << 16),
            (uint32_t) ggml_cuda_ar_push_to_half(lo.z) | ((uint32_t) ggml_cuda_ar_push_to_half(lo.w) << 16),
            (uint32_t) ggml_cuda_ar_push_to_half(hi.x) | ((uint32_t) ggml_cuda_ar_push_to_half(hi.y) << 16),
            (uint32_t) ggml_cuda_ar_push_to_half(hi.z) | ((uint32_t) ggml_cuda_ar_push_to_half(hi.w) << 16));

        #pragma unroll
        for (int dst = 0; dst < nranks; ++dst) {
            uint4 * slot = reinterpret_cast<uint4 *>(
                bufs.ptrs[dst] + base + (size_t) rank * GGML_CUDA_AR_PUSH_MAX_BYTES);
            ggml_cuda_ar_push_st_volatile(slot + i, v);
        }
    }

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_packs; i += stride) {
        ggml_cuda_ar_push_pack packs[nranks];
        bool ready = false;
        while (!ready) {
            ready = true;
            #pragma unroll
            for (int src = 0; src < nranks; ++src) {
                const uint4 * slot = reinterpret_cast<const uint4 *>(
                    local + base + (size_t) src * GGML_CUDA_AR_PUSH_MAX_BYTES);
                packs[src].bits = ggml_cuda_ar_push_ld_volatile(slot + i);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    ready = ready && __half_as_ushort(packs[src].halves[k]) != GGML_CUDA_AR_PUSH_SENTINEL_H;
                }
            }
        }

        float sum[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            sum[k] = __half2float(packs[0].halves[k]);
        }
        #pragma unroll
        for (int src = 1; src < nranks; ++src) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                sum[k] += __half2float(packs[src].halves[k]);
            }
        }
        reinterpret_cast<float4 *>(output)[2 * i]     = make_float4(sum[0], sum[1], sum[2], sum[3]);
        reinterpret_cast<float4 *>(output)[2 * i + 1] = make_float4(sum[4], sum[5], sum[6], sum[7]);

        const uint4 empty = make_uint4(GGML_CUDA_AR_PUSH_SENTINEL, GGML_CUDA_AR_PUSH_SENTINEL,
                                       GGML_CUDA_AR_PUSH_SENTINEL, GGML_CUDA_AR_PUSH_SENTINEL);
        #pragma unroll
        for (int src = 0; src < nranks; ++src) {
            uint4 * slot = reinterpret_cast<uint4 *>(
                local + base + (size_t) src * GGML_CUDA_AR_PUSH_MAX_BYTES);
            ggml_cuda_ar_push_st_volatile(slot + i, empty);
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        epochs[blockIdx.x] = (epoch + 1) % GGML_CUDA_AR_PUSH_EPOCHS;
    }
}

static __global__ void __launch_bounds__(GGML_CUDA_AR_PUSH_THREADS, 1) ggml_cuda_ar_push_f32_via_f16_hier(
        const ggml_cuda_ar_push_ptrs bufs, const float * input, float * output, const int rank, const int n_packs,
        const int clique_slot, const int clique_peer, const int pair, const int clique_id) {
    constexpr int nranks = 4;
    char     * local  = bufs.ptrs[rank];
    uint32_t * epochs = reinterpret_cast<uint32_t *>(local);
    const uint32_t epoch = epochs[blockIdx.x];
    const size_t base = GGML_CUDA_AR_PUSH_SIGNAL_BYTES +
                        (size_t) epoch * nranks * GGML_CUDA_AR_PUSH_MAX_BYTES;
    const int stride = gridDim.x * blockDim.x;

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_packs; i += stride) {
        const float4 lo = reinterpret_cast<const float4 *>(input)[2 * i];
        const float4 hi = reinterpret_cast<const float4 *>(input)[2 * i + 1];
        const uint4 v = make_uint4(
            (uint32_t) ggml_cuda_ar_push_to_half(lo.x) | ((uint32_t) ggml_cuda_ar_push_to_half(lo.y) << 16),
            (uint32_t) ggml_cuda_ar_push_to_half(lo.z) | ((uint32_t) ggml_cuda_ar_push_to_half(lo.w) << 16),
            (uint32_t) ggml_cuda_ar_push_to_half(hi.x) | ((uint32_t) ggml_cuda_ar_push_to_half(hi.y) << 16),
            (uint32_t) ggml_cuda_ar_push_to_half(hi.z) | ((uint32_t) ggml_cuda_ar_push_to_half(hi.w) << 16));

        uint4 * own = reinterpret_cast<uint4 *>(
            local + base + (size_t) clique_slot * GGML_CUDA_AR_PUSH_MAX_BYTES);
        uint4 * peer = reinterpret_cast<uint4 *>(
            bufs.ptrs[clique_peer] + base + (size_t) clique_slot * GGML_CUDA_AR_PUSH_MAX_BYTES);
        ggml_cuda_ar_push_st_volatile(own + i, v);
        ggml_cuda_ar_push_st_volatile(peer + i, v);
    }

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_packs; i += stride) {
        ggml_cuda_ar_push_pack packs[2];
        bool ready = false;
        while (!ready) {
            ready = true;
            #pragma unroll
            for (int src = 0; src < 2; ++src) {
                const uint4 * slot = reinterpret_cast<const uint4 *>(
                    local + base + (size_t) src * GGML_CUDA_AR_PUSH_MAX_BYTES);
                packs[src].bits = ggml_cuda_ar_push_ld_volatile(slot + i);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    ready = ready && __half_as_ushort(packs[src].halves[k]) != GGML_CUDA_AR_PUSH_SENTINEL_H;
                }
            }
        }

        float partial[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            partial[k] = __half2float(packs[0].halves[k]) + __half2float(packs[1].halves[k]);
        }
        ggml_cuda_ar_push_pack rounded;
        rounded.bits = make_uint4(
            (uint32_t) ggml_cuda_ar_push_to_half(partial[0]) | ((uint32_t) ggml_cuda_ar_push_to_half(partial[1]) << 16),
            (uint32_t) ggml_cuda_ar_push_to_half(partial[2]) | ((uint32_t) ggml_cuda_ar_push_to_half(partial[3]) << 16),
            (uint32_t) ggml_cuda_ar_push_to_half(partial[4]) | ((uint32_t) ggml_cuda_ar_push_to_half(partial[5]) << 16),
            (uint32_t) ggml_cuda_ar_push_to_half(partial[6]) | ((uint32_t) ggml_cuda_ar_push_to_half(partial[7]) << 16));

        uint4 * cross = reinterpret_cast<uint4 *>(
            bufs.ptrs[pair] + base + 2 * GGML_CUDA_AR_PUSH_MAX_BYTES);
        ggml_cuda_ar_push_st_volatile(cross + i, rounded.bits);

        ggml_cuda_ar_push_pack other;
        bool other_ready = false;
        while (!other_ready) {
            const uint4 * slot = reinterpret_cast<const uint4 *>(
                local + base + 2 * GGML_CUDA_AR_PUSH_MAX_BYTES);
            other.bits = ggml_cuda_ar_push_ld_volatile(slot + i);
            other_ready = true;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                other_ready = other_ready && __half_as_ushort(other.halves[k]) != GGML_CUDA_AR_PUSH_SENTINEL_H;
            }
        }

        float total[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float own = __half2float(rounded.halves[k]);
            const float oth = __half2float(other.halves[k]);
            total[k] = clique_id == 0 ? own + oth : oth + own;
        }
        reinterpret_cast<float4 *>(output)[2 * i]     = make_float4(total[0], total[1], total[2], total[3]);
        reinterpret_cast<float4 *>(output)[2 * i + 1] = make_float4(total[4], total[5], total[6], total[7]);

        const uint4 empty = make_uint4(GGML_CUDA_AR_PUSH_SENTINEL, GGML_CUDA_AR_PUSH_SENTINEL,
                                       GGML_CUDA_AR_PUSH_SENTINEL, GGML_CUDA_AR_PUSH_SENTINEL);
        #pragma unroll
        for (int src = 0; src < 3; ++src) {
            uint4 * slot = reinterpret_cast<uint4 *>(
                local + base + (size_t) src * GGML_CUDA_AR_PUSH_MAX_BYTES);
            ggml_cuda_ar_push_st_volatile(slot + i, empty);
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        epochs[blockIdx.x] = (epoch + 1) % GGML_CUDA_AR_PUSH_EPOCHS;
    }
}

struct ggml_cuda_ar_push_clique3 {
    int rank[3];
};

static __global__ void __launch_bounds__(GGML_CUDA_AR_PUSH_THREADS, 1) ggml_cuda_ar_push_f32_via_f16_hier3(
        const ggml_cuda_ar_push_ptrs bufs, const float * input, float * output, const int rank, const int n_packs,
        const int clique_slot, const int pair, const int clique_id, const ggml_cuda_ar_push_clique3 members) {
    constexpr int nranks = 6;
    char     * local  = bufs.ptrs[rank];
    uint32_t * epochs = reinterpret_cast<uint32_t *>(local);
    const uint32_t epoch = epochs[blockIdx.x];
    const size_t base = GGML_CUDA_AR_PUSH_SIGNAL_BYTES +
                        (size_t) epoch * nranks * GGML_CUDA_AR_PUSH_MAX_BYTES;
    const int stride = gridDim.x * blockDim.x;

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_packs; i += stride) {
        const float4 lo = reinterpret_cast<const float4 *>(input)[2 * i];
        const float4 hi = reinterpret_cast<const float4 *>(input)[2 * i + 1];
        const uint4 v = make_uint4(
            (uint32_t) ggml_cuda_ar_push_to_half(lo.x) | ((uint32_t) ggml_cuda_ar_push_to_half(lo.y) << 16),
            (uint32_t) ggml_cuda_ar_push_to_half(lo.z) | ((uint32_t) ggml_cuda_ar_push_to_half(lo.w) << 16),
            (uint32_t) ggml_cuda_ar_push_to_half(hi.x) | ((uint32_t) ggml_cuda_ar_push_to_half(hi.y) << 16),
            (uint32_t) ggml_cuda_ar_push_to_half(hi.z) | ((uint32_t) ggml_cuda_ar_push_to_half(hi.w) << 16));

        #pragma unroll
        for (int m = 0; m < 3; ++m) {
            uint4 * slot = reinterpret_cast<uint4 *>(
                bufs.ptrs[members.rank[m]] + base + (size_t) clique_slot * GGML_CUDA_AR_PUSH_MAX_BYTES);
            ggml_cuda_ar_push_st_volatile(slot + i, v);
        }
    }

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_packs; i += stride) {
        ggml_cuda_ar_push_pack packs[3];
        bool ready = false;
        while (!ready) {
            ready = true;
            #pragma unroll
            for (int src = 0; src < 3; ++src) {
                const uint4 * slot = reinterpret_cast<const uint4 *>(
                    local + base + (size_t) src * GGML_CUDA_AR_PUSH_MAX_BYTES);
                packs[src].bits = ggml_cuda_ar_push_ld_volatile(slot + i);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    ready = ready && __half_as_ushort(packs[src].halves[k]) != GGML_CUDA_AR_PUSH_SENTINEL_H;
                }
            }
        }

        float partial[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            partial[k] = __half2float(packs[0].halves[k]) + __half2float(packs[1].halves[k]) +
                         __half2float(packs[2].halves[k]);
        }
        ggml_cuda_ar_push_pack rounded;
        rounded.bits = make_uint4(
            (uint32_t) ggml_cuda_ar_push_to_half(partial[0]) | ((uint32_t) ggml_cuda_ar_push_to_half(partial[1]) << 16),
            (uint32_t) ggml_cuda_ar_push_to_half(partial[2]) | ((uint32_t) ggml_cuda_ar_push_to_half(partial[3]) << 16),
            (uint32_t) ggml_cuda_ar_push_to_half(partial[4]) | ((uint32_t) ggml_cuda_ar_push_to_half(partial[5]) << 16),
            (uint32_t) ggml_cuda_ar_push_to_half(partial[6]) | ((uint32_t) ggml_cuda_ar_push_to_half(partial[7]) << 16));

        uint4 * cross = reinterpret_cast<uint4 *>(
            bufs.ptrs[pair] + base + 3 * GGML_CUDA_AR_PUSH_MAX_BYTES);
        ggml_cuda_ar_push_st_volatile(cross + i, rounded.bits);

        ggml_cuda_ar_push_pack other;
        bool other_ready = false;
        while (!other_ready) {
            const uint4 * slot = reinterpret_cast<const uint4 *>(
                local + base + 3 * GGML_CUDA_AR_PUSH_MAX_BYTES);
            other.bits = ggml_cuda_ar_push_ld_volatile(slot + i);
            other_ready = true;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                other_ready = other_ready && __half_as_ushort(other.halves[k]) != GGML_CUDA_AR_PUSH_SENTINEL_H;
            }
        }

        float total[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float own = __half2float(rounded.halves[k]);
            const float oth = __half2float(other.halves[k]);
            total[k] = clique_id == 0 ? own + oth : oth + own;
        }
        reinterpret_cast<float4 *>(output)[2 * i]     = make_float4(total[0], total[1], total[2], total[3]);
        reinterpret_cast<float4 *>(output)[2 * i + 1] = make_float4(total[4], total[5], total[6], total[7]);

        const uint4 empty = make_uint4(GGML_CUDA_AR_PUSH_SENTINEL, GGML_CUDA_AR_PUSH_SENTINEL,
                                       GGML_CUDA_AR_PUSH_SENTINEL, GGML_CUDA_AR_PUSH_SENTINEL);
        #pragma unroll
        for (int src = 0; src < 4; ++src) {
            uint4 * slot = reinterpret_cast<uint4 *>(
                local + base + (size_t) src * GGML_CUDA_AR_PUSH_MAX_BYTES);
            ggml_cuda_ar_push_st_volatile(slot + i, empty);
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        epochs[blockIdx.x] = (epoch + 1) % GGML_CUDA_AR_PUSH_EPOCHS;
    }
}

static __global__ void __launch_bounds__(GGML_CUDA_AR_PUSH_THREADS, 1) ggml_cuda_ar_push_f32_via_f16_hier5(
        const ggml_cuda_ar_push_ptrs bufs, const float * input, float * output, const int rank, const int n_packs,
        const int clique_slot, const int pair, const int clique_id, const ggml_cuda_ar_push_clique3 members) {
    constexpr int nranks = 5;
    char     * local  = bufs.ptrs[rank];
    uint32_t * epochs = reinterpret_cast<uint32_t *>(local);
    const uint32_t epoch = epochs[blockIdx.x];
    const size_t base = GGML_CUDA_AR_PUSH_SIGNAL_BYTES +
                        (size_t) epoch * nranks * GGML_CUDA_AR_PUSH_MAX_BYTES;
    const int stride = gridDim.x * blockDim.x;
    const int clique_size = clique_id == 0 ? 3 : 2;
    const int seg_split = n_packs / 2;

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_packs; i += stride) {
        const float4 lo = reinterpret_cast<const float4 *>(input)[2 * i];
        const float4 hi = reinterpret_cast<const float4 *>(input)[2 * i + 1];
        const uint4 v = make_uint4(
            (uint32_t) ggml_cuda_ar_push_to_half(lo.x) | ((uint32_t) ggml_cuda_ar_push_to_half(lo.y) << 16),
            (uint32_t) ggml_cuda_ar_push_to_half(lo.z) | ((uint32_t) ggml_cuda_ar_push_to_half(lo.w) << 16),
            (uint32_t) ggml_cuda_ar_push_to_half(hi.x) | ((uint32_t) ggml_cuda_ar_push_to_half(hi.y) << 16),
            (uint32_t) ggml_cuda_ar_push_to_half(hi.z) | ((uint32_t) ggml_cuda_ar_push_to_half(hi.w) << 16));

        for (int m = 0; m < clique_size; ++m) {
            uint4 * slot = reinterpret_cast<uint4 *>(
                bufs.ptrs[members.rank[m]] + base + (size_t) clique_slot * GGML_CUDA_AR_PUSH_MAX_BYTES);
            ggml_cuda_ar_push_st_volatile(slot + i, v);
        }
    }

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_packs; i += stride) {

        ggml_cuda_ar_push_pack packs[3];
        bool ready = false;
        while (!ready) {
            ready = true;
            #pragma unroll
            for (int src = 0; src < 3; ++src) {
                if (src >= clique_size) {
                    continue;
                }
                const uint4 * slot = reinterpret_cast<const uint4 *>(
                    local + base + (size_t) src * GGML_CUDA_AR_PUSH_MAX_BYTES);
                packs[src].bits = ggml_cuda_ar_push_ld_volatile(slot + i);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    ready = ready && __half_as_ushort(packs[src].halves[k]) != GGML_CUDA_AR_PUSH_SENTINEL_H;
                }
            }
        }

        float partial[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            partial[k] = __half2float(packs[0].halves[k]);
        }
        for (int src = 1; src < clique_size; ++src) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                partial[k] += __half2float(packs[src].halves[k]);
            }
        }
        ggml_cuda_ar_push_pack rounded;
        rounded.bits = make_uint4(
            (uint32_t) ggml_cuda_ar_push_to_half(partial[0]) | ((uint32_t) ggml_cuda_ar_push_to_half(partial[1]) << 16),
            (uint32_t) ggml_cuda_ar_push_to_half(partial[2]) | ((uint32_t) ggml_cuda_ar_push_to_half(partial[3]) << 16),
            (uint32_t) ggml_cuda_ar_push_to_half(partial[4]) | ((uint32_t) ggml_cuda_ar_push_to_half(partial[5]) << 16),
            (uint32_t) ggml_cuda_ar_push_to_half(partial[6]) | ((uint32_t) ggml_cuda_ar_push_to_half(partial[7]) << 16));

        const int seg = i < seg_split ? 0 : 1;
        const bool cross = clique_slot < 2 && seg == clique_slot;
        ggml_cuda_ar_push_pack other;
        if (cross) {
            uint4 * pair_slot = reinterpret_cast<uint4 *>(
                bufs.ptrs[pair] + base + 3 * GGML_CUDA_AR_PUSH_MAX_BYTES);
            ggml_cuda_ar_push_st_volatile(pair_slot + i, rounded.bits);

            bool other_ready = false;
            while (!other_ready) {
                const uint4 * slot = reinterpret_cast<const uint4 *>(
                    local + base + 3 * GGML_CUDA_AR_PUSH_MAX_BYTES);
                other.bits = ggml_cuda_ar_push_ld_volatile(slot + i);
                other_ready = true;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    other_ready = other_ready && __half_as_ushort(other.halves[k]) != GGML_CUDA_AR_PUSH_SENTINEL_H;
                }
            }
        }

        int recv_slot = -1;
        if (clique_id == 0) {

            if (clique_slot == 0) {
                if (seg == 0) {
                    uint4 * s1 = reinterpret_cast<uint4 *>(
                        bufs.ptrs[members.rank[1]] + base + 4 * GGML_CUDA_AR_PUSH_MAX_BYTES);
                    uint4 * s2 = reinterpret_cast<uint4 *>(
                        bufs.ptrs[members.rank[2]] + base + 3 * GGML_CUDA_AR_PUSH_MAX_BYTES);
                    ggml_cuda_ar_push_st_volatile(s1 + i, other.bits);
                    ggml_cuda_ar_push_st_volatile(s2 + i, other.bits);
                } else {
                    recv_slot = 4;
                }
            } else if (clique_slot == 1) {
                if (seg == 1) {
                    uint4 * s0 = reinterpret_cast<uint4 *>(
                        bufs.ptrs[members.rank[0]] + base + 4 * GGML_CUDA_AR_PUSH_MAX_BYTES);
                    uint4 * s2 = reinterpret_cast<uint4 *>(
                        bufs.ptrs[members.rank[2]] + base + 4 * GGML_CUDA_AR_PUSH_MAX_BYTES);
                    ggml_cuda_ar_push_st_volatile(s0 + i, other.bits);
                    ggml_cuda_ar_push_st_volatile(s2 + i, other.bits);
                } else {
                    recv_slot = 4;
                }
            } else {
                recv_slot = seg == 0 ? 3 : 4;
            }
        } else {

            if (clique_slot == 0) {
                if (seg == 0) {
                    uint4 * peer = reinterpret_cast<uint4 *>(
                        bufs.ptrs[members.rank[1]] + base + 4 * GGML_CUDA_AR_PUSH_MAX_BYTES);
                    ggml_cuda_ar_push_st_volatile(peer + i, other.bits);
                } else {
                    recv_slot = 4;
                }
            } else {
                if (seg == 1) {
                    uint4 * peer = reinterpret_cast<uint4 *>(
                        bufs.ptrs[members.rank[0]] + base + 4 * GGML_CUDA_AR_PUSH_MAX_BYTES);
                    ggml_cuda_ar_push_st_volatile(peer + i, other.bits);
                } else {
                    recv_slot = 4;
                }
            }
        }
        if (recv_slot >= 0) {
            bool recv_ready = false;
            while (!recv_ready) {
                const uint4 * slot = reinterpret_cast<const uint4 *>(
                    local + base + (size_t) recv_slot * GGML_CUDA_AR_PUSH_MAX_BYTES);
                other.bits = ggml_cuda_ar_push_ld_volatile(slot + i);
                recv_ready = true;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    recv_ready = recv_ready && __half_as_ushort(other.halves[k]) != GGML_CUDA_AR_PUSH_SENTINEL_H;
                }
            }
        }

        float total[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            total[k] = __half2float(rounded.halves[k]) + __half2float(other.halves[k]);
        }
        reinterpret_cast<float4 *>(output)[2 * i]     = make_float4(total[0], total[1], total[2], total[3]);
        reinterpret_cast<float4 *>(output)[2 * i + 1] = make_float4(total[4], total[5], total[6], total[7]);

        const uint4 empty = make_uint4(GGML_CUDA_AR_PUSH_SENTINEL, GGML_CUDA_AR_PUSH_SENTINEL,
                                       GGML_CUDA_AR_PUSH_SENTINEL, GGML_CUDA_AR_PUSH_SENTINEL);
        #pragma unroll
        for (int src = 0; src < 3; ++src) {
            if (src >= clique_size) {
                continue;
            }
            uint4 * slot = reinterpret_cast<uint4 *>(
                local + base + (size_t) src * GGML_CUDA_AR_PUSH_MAX_BYTES);
            ggml_cuda_ar_push_st_volatile(slot + i, empty);
        }
        if (cross || recv_slot == 3) {
            uint4 * slot = reinterpret_cast<uint4 *>(
                local + base + 3 * GGML_CUDA_AR_PUSH_MAX_BYTES);
            ggml_cuda_ar_push_st_volatile(slot + i, empty);
        }
        if (recv_slot == 4) {
            uint4 * slot = reinterpret_cast<uint4 *>(
                local + base + 4 * GGML_CUDA_AR_PUSH_MAX_BYTES);
            ggml_cuda_ar_push_st_volatile(slot + i, empty);
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        epochs[blockIdx.x] = (epoch + 1) % GGML_CUDA_AR_PUSH_EPOCHS;
    }
}

template <int nranks>
static void ggml_cuda_ar_push_launch(
        const ggml_cuda_ar_push * ar,
        const ggml_cuda_ar_push_ptrs & bufs, const float * input, float * output,
        const int rank, const int n_packs, const int elements, const bool exact, cudaStream_t stream) {
    if (exact) {
        ggml_cuda_ar_push_f32<nranks><<<GGML_CUDA_AR_PUSH_BLOCKS, GGML_CUDA_AR_PUSH_THREADS, 0, stream>>>(
            bufs, input, output, rank, n_packs, elements);
    } else if (nranks == 4 && ar->hier) {
        ggml_cuda_ar_push_f32_via_f16_hier<<<GGML_CUDA_AR_PUSH_BLOCKS, GGML_CUDA_AR_PUSH_THREADS, 0, stream>>>(
            bufs, input, output, rank, n_packs,
            ar->clique_slot[rank], ar->clique_peer[rank], ar->pair[rank], ar->clique_id[rank]);
    } else if (nranks == 6 && ar->hier) {
        const ggml_cuda_ar_push_clique3 members = {{
            ar->clique_members[rank][0], ar->clique_members[rank][1], ar->clique_members[rank][2] }};
        ggml_cuda_ar_push_f32_via_f16_hier3<<<GGML_CUDA_AR_PUSH_BLOCKS, GGML_CUDA_AR_PUSH_THREADS, 0, stream>>>(
            bufs, input, output, rank, n_packs,
            ar->clique_slot[rank], ar->pair[rank], ar->clique_id[rank], members);
    } else if (nranks == 5 && ar->hier) {
        const ggml_cuda_ar_push_clique3 members = {{
            ar->clique_members[rank][0], ar->clique_members[rank][1], ar->clique_members[rank][2] }};
        ggml_cuda_ar_push_f32_via_f16_hier5<<<GGML_CUDA_AR_PUSH_BLOCKS, GGML_CUDA_AR_PUSH_THREADS, 0, stream>>>(
            bufs, input, output, rank, n_packs,
            ar->clique_slot[rank], ar->pair[rank], ar->clique_id[rank], members);
    } else {
        ggml_cuda_ar_push_f32_via_f16<nranks><<<GGML_CUDA_AR_PUSH_BLOCKS, GGML_CUDA_AR_PUSH_THREADS, 0, stream>>>(
            bufs, input, output, rank, n_packs);
    }
}

ggml_cuda_ar_push * ggml_cuda_ar_push_init(const int * devices, size_t n) {
    if (n < 2 || n > GGML_CUDA_AR_PUSH_MAX_RANKS) {
        return nullptr;
    }

    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (info.device_count != info.physical_device_count) {
        GGML_LOG_DEBUG("%s: virtual devices in use; push AllReduce disabled\n", __func__);
        return nullptr;
    }

    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            if (i == j) {
                continue;
            }
            int can_access = 0;
            if (cudaDeviceCanAccessPeer(&can_access, devices[i], devices[j]) != cudaSuccess || !can_access) {
                (void) cudaGetLastError();
                GGML_LOG_DEBUG("%s: devices %d and %d cannot do P2P; push AllReduce disabled\n",
                               __func__, devices[i], devices[j]);
                return nullptr;
            }
        }
    }

    const size_t buf_bytes = GGML_CUDA_AR_PUSH_SIGNAL_BYTES +
                             (size_t) GGML_CUDA_AR_PUSH_EPOCHS * n * GGML_CUDA_AR_PUSH_MAX_BYTES;

    auto * ar = new ggml_cuda_ar_push{};
    ar->n = n;
    for (size_t i = 0; i < n; ++i) {
        ar->devices[i] = devices[i];
    }

    int cl0[2] = { -1, -1 };
    int cl1[2] = { -1, -1 };
    if (n == 4) {
        int perf[4][4] = {};
        bool perf_ok = true;
        for (int i = 0; i < 4 && perf_ok; ++i) {
            for (int j = 0; j < 4 && perf_ok; ++j) {
                if (i == j) {
                    continue;
                }
                if (cudaDeviceGetP2PAttribute(&perf[i][j], cudaDevP2PAttrPerformanceRank, devices[i], devices[j]) != cudaSuccess) {
                    (void) cudaGetLastError();
                    perf_ok = false;
                }
            }
        }
        if (perf_ok) {
            int best = INT_MAX;
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 4; ++j) {
                    if (i != j && perf[i][j] < best) {
                        best = perf[i][j];
                    }
                }
            }
            for (int p = 1; p < 4 && cl0[0] < 0; ++p) {
                int g1[2] = { -1, -1 };
                int n1 = 0;
                for (int r = 1; r < 4; ++r) {
                    if (r != p) {
                        g1[n1++] = r;
                    }
                }
                bool cheap_inside = true;
                bool expensive_across = true;
                for (int a = 0; a < 4; ++a) {
                    for (int b = 0; b < 4; ++b) {
                        if (a == b) {
                            continue;
                        }
                        const bool inside = (a == 0 || a == p) == (b == 0 || b == p);
                        if (inside) {
                            cheap_inside = cheap_inside && perf[a][b] == best;
                        } else {
                            expensive_across = expensive_across && perf[a][b] > best;
                        }
                    }
                }
                if (!cheap_inside || !expensive_across) {
                    continue;
                }
                cl0[0] = 0;     cl0[1] = p;
                cl1[0] = g1[0]; cl1[1] = g1[1];
                ar->hier = true;
                ar->clique_slot[0]     = 0; ar->clique_peer[0]     = p;      ar->pair[0]     = g1[0]; ar->clique_id[0]     = 0;
                ar->clique_slot[p]     = 1; ar->clique_peer[p]     = 0;      ar->pair[p]     = g1[1]; ar->clique_id[p]     = 0;
                ar->clique_slot[g1[0]] = 0; ar->clique_peer[g1[0]] = g1[1];  ar->pair[g1[0]] = 0;     ar->clique_id[g1[0]] = 1;
                ar->clique_slot[g1[1]] = 1; ar->clique_peer[g1[1]] = g1[0];  ar->pair[g1[1]] = p;     ar->clique_id[g1[1]] = 1;
            }
        }
    } else if (n == 5) {

        int perf[5][5] = {};
        bool perf_ok = true;
        for (int i = 0; i < 5 && perf_ok; ++i) {
            for (int j = 0; j < 5 && perf_ok; ++j) {
                if (i == j) {
                    continue;
                }
                if (cudaDeviceGetP2PAttribute(&perf[i][j], cudaDevP2PAttrPerformanceRank, devices[i], devices[j]) != cudaSuccess) {
                    (void) cudaGetLastError();
                    perf_ok = false;
                }
            }
        }
        if (perf_ok) {
            int best = INT_MAX;
            for (int i = 0; i < 5; ++i) {
                for (int j = 0; j < 5; ++j) {
                    if (i != j && perf[i][j] < best) {
                        best = perf[i][j];
                    }
                }
            }
            for (int p = 1; p < 5 && !ar->hier; ++p) {
                for (int q = p + 1; q < 5 && !ar->hier; ++q) {
                    const int g0[3] = { 0, p, q };
                    int g1[2] = { -1, -1 };
                    int n1 = 0;
                    for (int r = 1; r < 5; ++r) {
                        if (r != p && r != q) {
                            g1[n1++] = r;
                        }
                    }
                    bool cheap_inside = true;
                    bool expensive_across = true;
                    for (int a = 0; a < 5; ++a) {
                        for (int b = 0; b < 5; ++b) {
                            if (a == b) {
                                continue;
                            }
                            const bool inside = (a == 0 || a == p || a == q) == (b == 0 || b == p || b == q);
                            if (inside) {
                                cheap_inside = cheap_inside && perf[a][b] == best;
                            } else {
                                expensive_across = expensive_across && perf[a][b] > best;
                            }
                        }
                    }
                    if (!cheap_inside || !expensive_across) {
                        continue;
                    }
                    ar->hier = true;
                    for (int s = 0; s < 3; ++s) {
                        ar->clique_id[g0[s]]   = 0;
                        ar->clique_slot[g0[s]] = s;
                        for (int m = 0; m < 3; ++m) {
                            ar->clique_members[g0[s]][m] = g0[m];
                        }
                    }
                    for (int s = 0; s < 2; ++s) {
                        ar->clique_id[g1[s]]   = 1;
                        ar->clique_slot[g1[s]] = s;
                        ar->clique_members[g1[s]][0] = g1[0];
                        ar->clique_members[g1[s]][1] = g1[1];
                        ar->clique_members[g1[s]][2] = -1;
                        ar->pair[g1[s]] = g0[s];
                    }
                    ar->pair[g0[0]] = g1[0];
                    ar->pair[g0[1]] = g1[1];
                    ar->pair[g0[2]] = -1;
                    GGML_LOG_DEBUG("%s: hierarchical 3+2 (cliques {%d,%d,%d} {%d,%d})\n",
                                   __func__, g0[0], g0[1], g0[2], g1[0], g1[1]);
                }
            }
        }
    } else if (n == 6) {

        int perf[6][6] = {};
        bool perf_ok = true;
        for (int i = 0; i < 6 && perf_ok; ++i) {
            for (int j = 0; j < 6 && perf_ok; ++j) {
                if (i == j) {
                    continue;
                }
                if (cudaDeviceGetP2PAttribute(&perf[i][j], cudaDevP2PAttrPerformanceRank, devices[i], devices[j]) != cudaSuccess) {
                    (void) cudaGetLastError();
                    perf_ok = false;
                }
            }
        }
        if (perf_ok) {
            int best = INT_MAX;
            for (int i = 0; i < 6; ++i) {
                for (int j = 0; j < 6; ++j) {
                    if (i != j && perf[i][j] < best) {
                        best = perf[i][j];
                    }
                }
            }
            for (int p = 1; p < 6 && !ar->hier; ++p) {
                for (int q = p + 1; q < 6 && !ar->hier; ++q) {
                    const int g0[3] = { 0, p, q };
                    int g1[3] = { -1, -1, -1 };
                    int n1 = 0;
                    for (int r = 1; r < 6; ++r) {
                        if (r != p && r != q) {
                            g1[n1++] = r;
                        }
                    }
                    bool cheap_inside = true;
                    bool expensive_across = true;
                    for (int a = 0; a < 6; ++a) {
                        for (int b = 0; b < 6; ++b) {
                            if (a == b) {
                                continue;
                            }
                            const bool inside = (a == 0 || a == p || a == q) == (b == 0 || b == p || b == q);
                            if (inside) {
                                cheap_inside = cheap_inside && perf[a][b] == best;
                            } else {
                                expensive_across = expensive_across && perf[a][b] > best;
                            }
                        }
                    }
                    if (!cheap_inside || !expensive_across) {
                        continue;
                    }
                    ar->hier = true;
                    for (int s = 0; s < 3; ++s) {
                        ar->clique_id[g0[s]]   = 0; ar->clique_id[g1[s]]   = 1;
                        ar->clique_slot[g0[s]] = s; ar->clique_slot[g1[s]] = s;
                        ar->pair[g0[s]]        = g1[s]; ar->pair[g1[s]]    = g0[s];
                        for (int m = 0; m < 3; ++m) {
                            ar->clique_members[g0[s]][m] = g0[m];
                            ar->clique_members[g1[s]][m] = g1[m];
                        }
                    }
                    GGML_LOG_DEBUG("%s: hierarchical 3+3 (cliques {%d,%d,%d} {%d,%d,%d})\n",
                                   __func__, g0[0], g0[1], g0[2], g1[0], g1[1], g1[2]);
                }
            }
        }
    }

    for (size_t i = 0; i < n; ++i) {
        ggml_cuda_set_device(devices[i]);

        for (size_t j = 0; j < n; ++j) {
            if (i == j) {
                continue;
            }
            const cudaError_t rc = cudaDeviceEnablePeerAccess(devices[j], 0);
            if (rc == cudaErrorPeerAccessAlreadyEnabled) {
                (void) cudaGetLastError();
            } else if (rc != cudaSuccess) {
                (void) cudaGetLastError();
                GGML_LOG_ERROR("%s: cudaDeviceEnablePeerAccess(%d -> %d) failed (%s)\n",
                               __func__, devices[i], devices[j], cudaGetErrorString(rc));
                ggml_cuda_ar_push_free(ar);
                return nullptr;
            }
        }

        if (cudaMalloc(reinterpret_cast<void **>(&ar->bufs[i]), buf_bytes) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaMalloc failed (%zu bytes) on device %d\n", __func__, buf_bytes, devices[i]);
            (void) cudaGetLastError();
            ggml_cuda_ar_push_free(ar);
            return nullptr;
        }
        if (cudaMemset(ar->bufs[i], 0, GGML_CUDA_AR_PUSH_SIGNAL_BYTES) != cudaSuccess ||
            cudaMemset(ar->bufs[i] + GGML_CUDA_AR_PUSH_SIGNAL_BYTES, 0xFF, buf_bytes - GGML_CUDA_AR_PUSH_SIGNAL_BYTES) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaMemset failed on device %d\n", __func__, devices[i]);
            (void) cudaGetLastError();
            ggml_cuda_ar_push_free(ar);
            return nullptr;
        }
    }

    for (size_t i = 0; i < n; ++i) {
        ggml_cuda_set_device(devices[i]);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaDeviceSynchronize failed on device %d\n", __func__, devices[i]);
            (void) cudaGetLastError();
            ggml_cuda_ar_push_free(ar);
            return nullptr;
        }
    }

    char hier_info[64] = "";
    if (ar->hier && n == 4) {
        snprintf(hier_info, sizeof(hier_info), ", hierarchical 2+2 (cliques {%d,%d} {%d,%d})",
                 cl0[0], cl0[1], cl1[0], cl1[1]);
    } else if (ar->hier && n == 5) {
        const int * g1 = ar->clique_members[ar->pair[0]];
        snprintf(hier_info, sizeof(hier_info), ", hierarchical 3+2 (cliques {%d,%d,%d} {%d,%d})",
                 ar->clique_members[0][0], ar->clique_members[0][1], ar->clique_members[0][2],
                 g1[0], g1[1]);
    } else if (ar->hier) {
        const int * g1 = ar->clique_members[ar->pair[0]];
        snprintf(hier_info, sizeof(hier_info), ", hierarchical 3+3 (cliques {%d,%d,%d} {%d,%d,%d})",
                 ar->clique_members[0][0], ar->clique_members[0][1], ar->clique_members[0][2],
                 g1[0], g1[1], g1[2]);
    }
    GGML_LOG_INFO("%s: P2P push AllReduce enabled for %zu GPUs, up to %zu KiB per call%s\n",
                  __func__, n, GGML_CUDA_AR_PUSH_MAX_BYTES >> 10, hier_info);

    return ar;
}

void ggml_cuda_ar_push_free(ggml_cuda_ar_push * ar) {
    if (ar == nullptr) {
        return;
    }
    for (size_t i = 0; i < ar->n; ++i) {
        if (ar->bufs[i] != nullptr) {
            ggml_cuda_set_device(ar->devices[i]);
            CUDA_CHECK(cudaFree(ar->bufs[i]));
        }
    }
    delete ar;
}

static bool ggml_cuda_ar_push_can_impl(const ggml_tensor * t, bool exact, int & n_packs) {
    if (t == nullptr ||
        t->type != GGML_TYPE_F32 ||
        !ggml_is_contiguously_allocated(t) ||
        ((uintptr_t) t->data & 0xF) != 0) {
        return false;
    }

    const int64_t ne = ggml_nelements(t);
    const size_t nbytes = (size_t) ne * sizeof(float);
    if (nbytes > GGML_CUDA_AR_PUSH_MAX_BYTES) {
        return false;
    }

    if (exact || ne % 8 != 0) {
        n_packs = (int) ((ne + 3) / 4);
    } else {
        n_packs = (int) (ne / 8);
    }
    return true;
}

bool ggml_cuda_ar_push_can(const ggml_cuda_ar_push * ar, const ggml_tensor * t, bool exact) {
    if (ar == nullptr) {
        return false;
    }
    int n_packs;
    return ggml_cuda_ar_push_can_impl(t, exact, n_packs);
}

bool ggml_cuda_ar_push_pair_can(const ggml_cuda_ar_push * ar, const ggml_tensor * a, const ggml_tensor * b) {
    if (!ar || ar->hier || ar->n < 2 || ar->n > 4 || !ggml_cuda_ar_push_can(ar, a, true) || !ggml_cuda_ar_push_can(ar, b, true)) {
        return false;
    }
    const size_t na = ggml_nbytes(a), nb = ggml_nbytes(b);
    const auto pa = reinterpret_cast<uintptr_t>(a->data), pb = reinterpret_cast<uintptr_t>(b->data);
    return na && nb && pa && pb && na % 16 == 0 && nb % 16 == 0 &&
        na + nb <= GGML_CUDA_AR_PUSH_MAX_BYTES &&
        (pa <= pb ? pb - pa >= na : pa - pb >= nb) &&
        (a->flags & GGML_TENSOR_FLAG_COMPUTE) && (b->flags & GGML_TENSOR_FLAG_COMPUTE);
}

bool ggml_cuda_ar_push_pair_rank(ggml_cuda_ar_push * ar, ggml_backend_t backend, size_t rank,
        ggml_tensor * a, ggml_tensor * b) {
    GGML_ASSERT(ar && rank < ar->n && ggml_cuda_ar_push_pair_can(ar, a, b));
    auto * ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    GGML_ASSERT(ctx->device == ar->devices[rank]);
    ggml_cuda_set_device(ctx->device);
    ggml_cuda_ar_push_ptrs bufs = {};
    for (size_t j = 0; j < ar->n; ++j) {
        bufs.ptrs[j] = ar->bufs[j];
    }
    const int first = ggml_nbytes(a) / 16;
    const int total = first + ggml_nbytes(b) / 16;
    auto * dst = static_cast<float *>(a->data);
    switch (ar->n) {
        case 2:
            ggml_cuda_ar_push_f32<2, true><<<GGML_CUDA_AR_PUSH_BLOCKS, GGML_CUDA_AR_PUSH_THREADS, 0, ctx->stream()>>>(
                bufs, dst, dst, (int) rank, total, 0, static_cast<float *>(b->data), first);
            break;
        case 3:
            ggml_cuda_ar_push_f32<3, true><<<GGML_CUDA_AR_PUSH_BLOCKS, GGML_CUDA_AR_PUSH_THREADS, 0, ctx->stream()>>>(
                bufs, dst, dst, (int) rank, total, 0, static_cast<float *>(b->data), first);
            break;
        case 4:
            ggml_cuda_ar_push_f32<4, true><<<GGML_CUDA_AR_PUSH_BLOCKS, GGML_CUDA_AR_PUSH_THREADS, 0, ctx->stream()>>>(
                bufs, dst, dst, (int) rank, total, 0, static_cast<float *>(b->data), first);
            break;
        default: GGML_ABORT("unsupported exact push pair rank count");
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static void ggml_cuda_ar_push_launch_rank(
        ggml_cuda_ar_push * ar, ggml_backend_t backend, size_t rank, ggml_tensor * t, bool exact, int n_packs) {
    GGML_ASSERT(rank < ar->n);
    ggml_backend_cuda_context * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    GGML_ASSERT(cuda_ctx->device == ar->devices[rank]);
    ggml_cuda_set_device(cuda_ctx->device);

    if ((t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        CUDA_CHECK(cudaMemsetAsync(t->data, 0, ggml_nbytes(t), cuda_ctx->stream()));
    }

    ggml_cuda_ar_push_ptrs bufs = {};
    for (size_t i = 0; i < ar->n; ++i) {
        bufs.ptrs[i] = ar->bufs[i];
    }

    const float * input  = static_cast<const float *>(t->data);
    float       * output = static_cast<float *>(t->data);

    switch (ar->n) {
        case 2: ggml_cuda_ar_push_launch<2>(ar, bufs, input, output, (int) rank, n_packs, (int) ggml_nelements(t), exact || ggml_nelements(t)%8 != 0, cuda_ctx->stream()); break;
        case 3: ggml_cuda_ar_push_launch<3>(ar, bufs, input, output, (int) rank, n_packs, (int) ggml_nelements(t), exact || ggml_nelements(t)%8 != 0, cuda_ctx->stream()); break;
        case 4: ggml_cuda_ar_push_launch<4>(ar, bufs, input, output, (int) rank, n_packs, (int) ggml_nelements(t), exact || ggml_nelements(t)%8 != 0, cuda_ctx->stream()); break;
        case 5: ggml_cuda_ar_push_launch<5>(ar, bufs, input, output, (int) rank, n_packs, (int) ggml_nelements(t), exact || ggml_nelements(t)%8 != 0, cuda_ctx->stream()); break;
        case 6: ggml_cuda_ar_push_launch<6>(ar, bufs, input, output, (int) rank, n_packs, (int) ggml_nelements(t), exact || ggml_nelements(t)%8 != 0, cuda_ctx->stream()); break;
        case 7: ggml_cuda_ar_push_launch<7>(ar, bufs, input, output, (int) rank, n_packs, (int) ggml_nelements(t), exact || ggml_nelements(t)%8 != 0, cuda_ctx->stream()); break;
        case 8: ggml_cuda_ar_push_launch<8>(ar, bufs, input, output, (int) rank, n_packs, (int) ggml_nelements(t), exact || ggml_nelements(t)%8 != 0, cuda_ctx->stream()); break;
        default: GGML_ABORT("unsupported number of ranks: %zu", ar->n);
    }
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_ar_push_allreduce_rank(
        ggml_cuda_ar_push * ar, ggml_backend_t backend, size_t rank, ggml_tensor * t, bool exact) {
    GGML_ASSERT(ar != nullptr);
    GGML_ASSERT(rank < ar->n);

    if (t != nullptr && ggml_nelements(t) == 0) {
        return true;
    }

    int n_packs = 0;
    if (!ggml_cuda_ar_push_can_impl(t, exact, n_packs)) {
        return false;
    }

    ggml_cuda_ar_push_launch_rank(ar, backend, rank, t, exact, n_packs);
    return true;
}

bool ggml_cuda_ar_push_allreduce(
        ggml_cuda_ar_push * ar,
        ggml_backend_t   * backends,
        ggml_tensor      ** tensors,
        bool               exact) {
    GGML_ASSERT(ar != nullptr);

    const size_t n = ar->n;

    if (tensors[0] == nullptr) {
        return false;
    }
    const int64_t ne = ggml_nelements(tensors[0]);
    if (ne == 0) {
        return true;
    }

    int n_packs = 0;
    for (size_t i = 0; i < n; ++i) {
        if (tensors[i] == nullptr ||
            ggml_nelements(tensors[i]) != ne ||
            !ggml_cuda_ar_push_can_impl(tensors[i], exact, n_packs)) {
            return false;
        }
    }

    for (size_t i = 0; i < n; ++i) {
        ggml_cuda_ar_push_launch_rank(ar, backends[i], i, tensors[i], exact, n_packs);
    }

    return true;
}

#else  

bool ggml_cuda_ar_push_pair_can(const ggml_cuda_ar_push *, const ggml_tensor *, const ggml_tensor *) {
    return false;
}

bool ggml_cuda_ar_push_pair_rank(ggml_cuda_ar_push *, ggml_backend_t, size_t, ggml_tensor *, ggml_tensor *) {
    return false;
}

ggml_cuda_ar_push * ggml_cuda_ar_push_init(const int * devices, size_t n) {
    GGML_UNUSED(devices);
    GGML_UNUSED(n);
    return nullptr;
}

void ggml_cuda_ar_push_free(ggml_cuda_ar_push * ar) {
    GGML_UNUSED(ar);
}

bool ggml_cuda_ar_push_allreduce(
        ggml_cuda_ar_push * ar,
        ggml_backend_t   * backends,
        ggml_tensor      ** tensors,
        bool               exact) {
    GGML_UNUSED(ar);
    GGML_UNUSED(backends);
    GGML_UNUSED(tensors);
    GGML_UNUSED(exact);
    return false;
}

bool ggml_cuda_ar_push_can(
        const ggml_cuda_ar_push * ar,
        const ggml_tensor       * t,
        bool                      exact) {
    GGML_UNUSED(ar);
    GGML_UNUSED(t);
    GGML_UNUSED(exact);
    return false;
}

bool ggml_cuda_ar_push_allreduce_rank(
        ggml_cuda_ar_push * ar,
        ggml_backend_t      backend,
        size_t              rank,
        ggml_tensor       * t,
        bool                exact) {
    GGML_UNUSED(ar);
    GGML_UNUSED(backend);
    GGML_UNUSED(rank);
    GGML_UNUSED(t);
    GGML_UNUSED(exact);
    return false;
}

#endif  
