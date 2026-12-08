#include "ggml-cuda.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ggml-cuda/allreduce.cuh"
#include "ggml-cuda/allreduce-push.cuh"
#include "ggml-cuda/common.cuh"
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <cuda/atomic>
#include <cstdint>
#include <cstddef>

namespace ggml_cuda_ple {
constexpr uint32_t failure_bit = 1u << 31;
enum control_word { wanted, ready, consumed };
using system_word = cuda::atomic_ref<uint32_t, cuda::thread_scope_system>;
constexpr unsigned long long timeout_ns = 5000000000ull;

static __global__ void wait_copy(uint32_t * flag, const uint8_t * source, uint8_t * dest, size_t bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __shared__ bool success;
    __shared__ uint32_t generation;
    if (threadIdx.x == 0) {
        unsigned long long start, now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
        generation = system_word(flag[wanted]).load(cuda::std::memory_order_acquire);
        system_word state(flag[ready]);
        for (;;) {
            const auto value = state.load(cuda::std::memory_order_acquire);
            if (generation != 0 && (value & ~failure_bit) == generation) {
                success = value == generation;
                break;
            }
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
            if (now - start >= timeout_ns) {
                success = false;
                break;
            }
            __nanosleep(256);
        }
    }
    __syncthreads();
    if (!success) {

        asm volatile("trap;");
        return;
    }
    size_t bulk = 0;
    if ((reinterpret_cast<uintptr_t>(source) | reinterpret_cast<uintptr_t>(dest)) % alignof(uint4) == 0) {
        const auto * from = reinterpret_cast<const uint4 *>(source);
        auto * to = reinterpret_cast<uint4 *>(dest);
        const size_t vectors = bytes / sizeof(uint4);
        for (size_t i = threadIdx.x; i < vectors; i += blockDim.x) {
            to[i] = from[i];
        }
        bulk = vectors * sizeof(uint4);
    }
    for (size_t i = bulk + threadIdx.x; i < bytes; i += blockDim.x) {
        dest[i] = source[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        system_word(flag[consumed]).store(generation, cuda::std::memory_order_release);
    }
#else
    (void) flag; (void) source; (void) dest; (void) bytes;
#endif
}
}  

#include <cuda_runtime.h>
#include <chrono>
#include <map>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace ggml_next_group {

struct region {
    unsigned char * base;
    size_t bytes;
};

struct rank {
    int device;
    int group_index;
    region arena;
    region scratch;
};

struct range {
    size_t rank_id;
    size_t offset;
    bool scratch;
};

struct copy {
    range src, dst;
    size_t bytes;
};

struct device_copy { const unsigned char * src; unsigned char * dst; size_t bytes; };

struct device_copy_2d {
    const unsigned char * src;
    unsigned char * dst;
    uint32_t row_bytes;
    uint32_t n_rows;
    int64_t  src_stride;
    int64_t  dst_stride;
};

static __global__ void fixed_page(const device_copy * table) {
    const auto d = table[blockIdx.x];
    if (((reinterpret_cast<size_t>(d.src) | reinterpret_cast<size_t>(d.dst)) & 15) == 0) {
        auto * out = reinterpret_cast<uint4 *>(d.dst);
        const auto * in = reinterpret_cast<const uint4 *>(d.src);
        for (size_t i = threadIdx.x; i < d.bytes/16; i += blockDim.x) out[i] = in[i];
        for (size_t i = d.bytes/16*16+threadIdx.x; i < d.bytes; i += blockDim.x) d.dst[i] = d.src[i];
    } else {
        for (size_t i = threadIdx.x; i < d.bytes; i += blockDim.x) d.dst[i] = d.src[i];
    }
}

static __global__ void spare_page(const device_copy_2d * __restrict__ table) {
    const device_copy_2d d = table[blockIdx.x];
    const size_t n = d.row_bytes;
    if (d.n_rows == 1u) {
        if (((reinterpret_cast<uintptr_t>(d.src) | reinterpret_cast<uintptr_t>(d.dst)) & 15u) == 0u) {
            const uint4 * __restrict__ in = reinterpret_cast<const uint4 *>(d.src);
            uint4 * __restrict__ out = reinterpret_cast<uint4 *>(d.dst);
            const size_t n16 = n >> 4;
            for (size_t i = threadIdx.x; i < n16; i += blockDim.x) out[i] = in[i];
            for (size_t i = (n16 << 4) + threadIdx.x; i < n; i += blockDim.x) d.dst[i] = d.src[i];
        } else if (((reinterpret_cast<uintptr_t>(d.src) | reinterpret_cast<uintptr_t>(d.dst)) & 3u) == 0u) {
            const uint32_t * __restrict__ in = reinterpret_cast<const uint32_t *>(d.src);
            uint32_t * __restrict__ out = reinterpret_cast<uint32_t *>(d.dst);
            const size_t n4 = n >> 2;
            for (size_t i = threadIdx.x; i < n4; i += blockDim.x) out[i] = in[i];
            for (size_t i = (n4 << 2) + threadIdx.x; i < n; i += blockDim.x) d.dst[i] = d.src[i];
        } else {
            for (size_t i = threadIdx.x; i < n; i += blockDim.x) d.dst[i] = d.src[i];
        }
        return;
    }
    const uintptr_t bits = reinterpret_cast<uintptr_t>(d.src) | reinterpret_cast<uintptr_t>(d.dst) |
                           static_cast<uintptr_t>(d.src_stride) | static_cast<uintptr_t>(d.dst_stride);
    const bool align16 = (bits & 15u) == 0u;
    const bool align4  = !align16 && ((bits & 3u) == 0u);
    if (n <= 1024u) {
        const uint32_t warp   = threadIdx.x >> 5;
        const uint32_t lane   = threadIdx.x & 31u;
        const uint32_t nwarps = blockDim.x >> 5;
        for (uint32_t row = warp; row < d.n_rows; row += nwarps) {
            const unsigned char * s = d.src + static_cast<ptrdiff_t>(row) * d.src_stride;
            unsigned char *       o = d.dst + static_cast<ptrdiff_t>(row) * d.dst_stride;
            if (align16) {
                const uint4 * in = reinterpret_cast<const uint4 *>(s);
                uint4 * out = reinterpret_cast<uint4 *>(o);
                const size_t n16 = n >> 4;
                for (size_t i = lane; i < n16; i += 32u) out[i] = in[i];
                for (size_t i = (n16 << 4) + lane; i < n; i += 32u) o[i] = s[i];
            } else if (align4) {
                const uint32_t * in = reinterpret_cast<const uint32_t *>(s);
                uint32_t * out = reinterpret_cast<uint32_t *>(o);
                const size_t n4 = n >> 2;
                for (size_t i = lane; i < n4; i += 32u) out[i] = in[i];
                for (size_t i = (n4 << 2) + lane; i < n; i += 32u) o[i] = s[i];
            } else {
                for (size_t i = lane; i < n; i += 32u) o[i] = s[i];
            }
        }
    } else {
        for (uint32_t row = 0; row < d.n_rows; ++row) {
            const unsigned char * s = d.src + static_cast<ptrdiff_t>(row) * d.src_stride;
            unsigned char *       o = d.dst + static_cast<ptrdiff_t>(row) * d.dst_stride;
            if (align16) {
                const uint4 * in = reinterpret_cast<const uint4 *>(s);
                uint4 * out = reinterpret_cast<uint4 *>(o);
                const size_t n16 = n >> 4;
                for (size_t i = threadIdx.x; i < n16; i += blockDim.x) out[i] = in[i];
                for (size_t i = (n16 << 4) + threadIdx.x; i < n; i += blockDim.x) o[i] = s[i];
            } else if (align4) {
                const uint32_t * in = reinterpret_cast<const uint32_t *>(s);
                uint32_t * out = reinterpret_cast<uint32_t *>(o);
                const size_t n4 = n >> 2;
                for (size_t i = threadIdx.x; i < n4; i += blockDim.x) out[i] = in[i];
                for (size_t i = (n4 << 2) + threadIdx.x; i < n; i += blockDim.x) o[i] = s[i];
            } else {
                for (size_t i = threadIdx.x; i < n; i += blockDim.x) o[i] = s[i];
            }
        }
    }
}

struct short_group {
    double ms = 0;
    double alloc_ms = 0;
    double upload_ms = 0;
    double free_ms = 0;
    size_t launches = 0;
};

struct patch_entry {
    size_t table_index;
    size_t offset;
    size_t rank_id;
    bool   is_src;
};

struct plain_frame {
    struct wave { size_t begin, count; };
    std::vector<int> devices;
    std::vector<int> rank_rows;
    std::vector<region> arenas;
    std::vector<region> ext_scratch;
    std::vector<size_t> scratch_bytes;
    std::vector<std::vector<wave>> waves;
    std::vector<std::vector<device_copy_2d>> table;
    std::vector<std::vector<patch_entry>> patches;
    std::vector<cudaStream_t> streams;
    std::vector<cudaEvent_t> events[2];
    size_t total_steps = 0;
    size_t total_descs = 0;

    plain_frame() = default;
    plain_frame(const plain_frame &) = delete;
    plain_frame & operator=(const plain_frame &) = delete;

    void destroy_cuda() {
        if (streams.empty() && events[0].empty() && events[1].empty()) return;
        int original = 0;
        const bool has_orig = cudaGetDevice(&original) == cudaSuccess;
        for (size_t r = 0; r < devices.size(); ++r) {
            const bool has_s = r < streams.size() && streams[r] != nullptr;
            const bool has_e0 = r < events[0].size() && events[0][r] != nullptr;
            const bool has_e1 = r < events[1].size() && events[1][r] != nullptr;
            if (!has_s && !has_e0 && !has_e1) continue;
            if (cudaSetDevice(devices[r]) == cudaSuccess) {
                if (has_e0) (void) cudaEventDestroy(events[0][r]);
                if (has_e1) (void) cudaEventDestroy(events[1][r]);
                if (has_s)  (void) cudaStreamDestroy(streams[r]);
            }
        }
        streams.clear();
        events[0].clear();
        events[1].clear();
        if (has_orig) (void) cudaSetDevice(original);
    }

    ~plain_frame() { destroy_cuda(); }

    plain_frame(plain_frame && o) noexcept
        : devices(std::move(o.devices)),
          rank_rows(std::move(o.rank_rows)),
          arenas(std::move(o.arenas)),
          ext_scratch(std::move(o.ext_scratch)),
          scratch_bytes(std::move(o.scratch_bytes)),
          waves(std::move(o.waves)),
          table(std::move(o.table)),
          patches(std::move(o.patches)),
          streams(std::move(o.streams)),
          total_steps(std::exchange(o.total_steps, 0)),
          total_descs(std::exchange(o.total_descs, 0)) {
        events[0] = std::move(o.events[0]);
        events[1] = std::move(o.events[1]);
        o.streams.clear();
        o.events[0].clear();
        o.events[1].clear();
    }

    plain_frame & operator=(plain_frame && o) noexcept {
        if (this != &o) {
            destroy_cuda();
            devices = std::move(o.devices);
            rank_rows = std::move(o.rank_rows);
            arenas = std::move(o.arenas);
            ext_scratch = std::move(o.ext_scratch);
            scratch_bytes = std::move(o.scratch_bytes);
            waves = std::move(o.waves);
            table = std::move(o.table);
            patches = std::move(o.patches);
            streams = std::move(o.streams);
            events[0] = std::move(o.events[0]);
            events[1] = std::move(o.events[1]);
            total_steps = std::exchange(o.total_steps, 0);
            total_descs = std::exchange(o.total_descs, 0);
            o.streams.clear();
            o.events[0].clear();
            o.events[1].clear();
        }
        return *this;
    }
};

inline cudaError_t compile(const std::vector<rank> & ranks, const std::vector<copy> & steps, plain_frame & out) {
    constexpr size_t scratch_limit = size_t(640) << 20;
    constexpr size_t data_scratch_limit = size_t(512) << 20;
    const size_t nr = ranks.size();
    if (!nr) return cudaErrorInvalidValue;
    for (size_t i = 0; i < nr; ++i) {
        const auto & r = ranks[i];
        if (r.device < 0 || r.group_index < 0 || r.scratch.bytes > data_scratch_limit) return cudaErrorInvalidValue;
        if (r.arena.bytes) {
            if (!r.arena.base) return cudaErrorInvalidValue;
            cudaPointerAttributes attrs{};
            const auto status = cudaPointerGetAttributes(&attrs, r.arena.base);
            if (status != cudaSuccess) return status;
            if (attrs.type != cudaMemoryTypeDevice || attrs.device != r.device) return cudaErrorInvalidValue;
        }
        for (size_t j = 0; j < i; ++j) {
            if (r.device == ranks[j].device) return cudaErrorInvalidValue;
        }
    }
    int original = 0;
    auto status = cudaGetDevice(&original);
    if (status != cudaSuccess) return status;
    std::vector<unsigned char> peer_ok(nr * nr, 0);
    for (size_t b = 0; b < nr; ++b) {
        for (size_t a = 0; a < nr; ++a) {
            if (a == b) { peer_ok[b * nr + a] = 1; continue; }
            if (ranks[a].group_index != ranks[b].group_index) continue;
            int accessible = 0;
            status = cudaDeviceCanAccessPeer(&accessible, ranks[b].device, ranks[a].device);
            if (status != cudaSuccess) { (void) cudaSetDevice(original); return status; }
            if (accessible) {
                peer_ok[b * nr + a] = 1;
                status = cudaSetDevice(ranks[b].device);
                if (status == cudaSuccess) status = cudaDeviceEnablePeerAccess(ranks[a].device, 0);
                if (status == cudaErrorPeerAccessAlreadyEnabled) { (void) cudaGetLastError(); status = cudaSuccess; }
                if (status != cudaSuccess) { (void) cudaSetDevice(original); return status; }
            }
        }
    }
    status = cudaSetDevice(original);
    if (status != cudaSuccess) return status;

    for (const auto & step : steps) {
        if (step.src.rank_id >= nr || step.dst.rank_id >= nr || !step.bytes) return cudaErrorInvalidValue;
        const auto & a = ranks[step.src.rank_id];
        const auto & b = ranks[step.dst.rank_id];
        if (a.group_index != b.group_index) return cudaErrorInvalidValue;
        const size_t src_bytes = step.src.scratch ? a.scratch.bytes : a.arena.bytes;
        const size_t dst_bytes = step.dst.scratch ? b.scratch.bytes : b.arena.bytes;
        if ((!step.src.scratch && !a.arena.base) || (!step.dst.scratch && !b.arena.base) ||
                step.src.offset > src_bytes || step.dst.offset > dst_bytes ||
                step.bytes > src_bytes - step.src.offset || step.bytes > dst_bytes - step.dst.offset) {
            return cudaErrorInvalidValue;
        }
        if (step.src.rank_id != step.dst.rank_id) {
            if (!peer_ok[step.dst.rank_id * nr + step.src.rank_id]) return cudaErrorPeerAccessUnsupported;
        } else if (step.src.scratch == step.dst.scratch) {
            const size_t x = step.src.offset, y = step.dst.offset;
            if ((x < y ? y - x : x - y) < step.bytes) return cudaErrorInvalidValue;
        }
    }

    using intervals = std::map<size_t, size_t>;
    std::vector<intervals> reads(2 * nr), writes(2 * nr);
    auto intersects = [](const intervals & v, size_t start, size_t end) {
        auto it = v.lower_bound(start);
        return (it != v.end() && it->first < end) || (it != v.begin() && std::prev(it)->second > start);
    };
    auto insert = [](intervals & v, size_t start, size_t end) {
        auto it = v.lower_bound(start);
        if (it != v.begin() && std::prev(it)->second >= start) --it;
        while (it != v.end() && it->first <= end) {
            start = std::min(start, it->first);
            end = std::max(end, it->second);
            it = v.erase(it);
        }
        v.emplace(start, end);
    };

    plain_frame next;
    next.devices.resize(nr);
    next.rank_rows.resize(nr);
    next.arenas.resize(nr);
    next.ext_scratch.assign(nr, {nullptr, 0});
    next.scratch_bytes.resize(nr);
    for (size_t r = 0; r < nr; ++r) {
        next.devices[r] = ranks[r].device;
        next.rank_rows[r] = ranks[r].group_index;
        next.arenas[r] = ranks[r].arena;
        next.scratch_bytes[r] = ranks[r].scratch.bytes;
    }
    next.table.resize(nr);
    next.patches.resize(nr);
    next.total_steps = steps.size();

    std::vector<std::vector<copy>> wave_copies(nr);
    struct run2d {
        size_t  src_rank, src_off, dst_off;
        bool    src_scr, dst_scr;
        size_t  row_bytes, n_rows;
        int64_t src_stride, dst_stride;
    };

    auto flush_wave = [&]() {
        bool any = false;
        for (size_t r = 0; r < nr; ++r) {
            if (!wave_copies[r].empty()) { any = true; break; }
        }
        if (!any) return;
        next.waves.emplace_back(nr);
        auto & wrow = next.waves.back();
        constexpr size_t block_target = 131072;  
        std::vector<copy> coalesced;
        std::vector<run2d> runs;
        for (size_t r = 0; r < nr; ++r) {
            auto & wc = wave_copies[r];
            if (wc.empty()) continue;

            std::sort(wc.begin(), wc.end(), [](const copy & a, const copy & b) {
                if (a.src.scratch != b.src.scratch) return a.src.scratch < b.src.scratch;
                if (a.dst.scratch != b.dst.scratch) return a.dst.scratch < b.dst.scratch;
                if (a.src.rank_id != b.src.rank_id) return a.src.rank_id < b.src.rank_id;
                return a.dst.offset < b.dst.offset;
            });

            coalesced.clear();
            coalesced.reserve(wc.size());
            for (const auto & c : wc) {
                if (!coalesced.empty()) {
                    auto & prev = coalesced.back();
                    if (prev.src.rank_id == c.src.rank_id &&
                            prev.src.scratch == c.src.scratch &&
                            prev.dst.scratch == c.dst.scratch &&
                            prev.src.offset + prev.bytes == c.src.offset &&
                            prev.dst.offset + prev.bytes == c.dst.offset) {
                        prev.bytes += c.bytes;
                        continue;
                    }
                }
                coalesced.push_back(c);
            }

            runs.clear();
            runs.reserve(coalesced.size());
            for (const auto & c : coalesced) {
                if (!runs.empty() && c.bytes <= 65536) {
                    auto & prev = runs.back();
                    if (prev.src_rank == c.src.rank_id &&
                            prev.src_scr == c.src.scratch &&
                            prev.dst_scr == c.dst.scratch &&
                            prev.row_bytes == c.bytes &&
                            prev.n_rows < UINT32_MAX) {
                        const int64_t ds = static_cast<int64_t>(c.src.offset) - static_cast<int64_t>(prev.src_off);
                        const int64_t dd = static_cast<int64_t>(c.dst.offset) - static_cast<int64_t>(prev.dst_off);
                        if (prev.n_rows == 1) {
                            prev.src_stride = ds;
                            prev.dst_stride = dd;
                            prev.n_rows = 2;
                            continue;
                        }
                        if (prev.src_stride * static_cast<int64_t>(prev.n_rows) == ds &&
                                prev.dst_stride * static_cast<int64_t>(prev.n_rows) == dd) {
                            ++prev.n_rows;
                            continue;
                        }
                    }
                }
                runs.push_back({c.src.rank_id, c.src.offset, c.dst.offset,
                        c.src.scratch, c.dst.scratch, c.bytes, 1, 0, 0});
            }

            auto & v = next.table[r];
            auto & p = next.patches[r];
            auto & w = wrow[r];
            w.begin = v.size();
            for (const auto & run : runs) {
                if (run.n_rows == 1) {
                    for (size_t off = 0; off < run.row_bytes;) {
                        const size_t n = std::min(block_target, run.row_bytes - off);
                        const size_t idx = v.size();
                        const unsigned char * sptr = run.src_scr ? nullptr : (ranks[run.src_rank].arena.base + run.src_off + off);
                        unsigned char * dptr = run.dst_scr ? nullptr : (ranks[r].arena.base + run.dst_off + off);
                        v.push_back({sptr, dptr, static_cast<uint32_t>(n), 1u, 0, 0});
                        if (run.src_scr) p.push_back({idx, run.src_off + off, run.src_rank, true});
                        if (run.dst_scr) p.push_back({idx, run.dst_off + off, r, false});
                        ++w.count;
                        off += n;
                    }
                } else {
                    const size_t rows_per_blk = std::max<size_t>(1, block_target / run.row_bytes);
                    for (size_t r0 = 0; r0 < run.n_rows; ) {
                        const size_t cnt = std::min(rows_per_blk, run.n_rows - r0);
                        const size_t s_off = static_cast<size_t>(static_cast<int64_t>(run.src_off) + static_cast<int64_t>(r0) * run.src_stride);
                        const size_t d_off = static_cast<size_t>(static_cast<int64_t>(run.dst_off) + static_cast<int64_t>(r0) * run.dst_stride);
                        const size_t idx = v.size();
                        const unsigned char * sptr = run.src_scr ? nullptr : (ranks[run.src_rank].arena.base + s_off);
                        unsigned char * dptr = run.dst_scr ? nullptr : (ranks[r].arena.base + d_off);
                        v.push_back({sptr, dptr, static_cast<uint32_t>(run.row_bytes), static_cast<uint32_t>(cnt),
                                run.src_stride, run.dst_stride});
                        if (run.src_scr) p.push_back({idx, s_off, run.src_rank, true});
                        if (run.dst_scr) p.push_back({idx, d_off, r, false});
                        ++w.count;
                        r0 += cnt;
                    }
                }
            }
            wc.clear();
        }
    };

    for (const auto & c : steps) {
        const auto a = 2 * c.src.rank_id + c.src.scratch;
        const auto b = 2 * c.dst.rank_id + c.dst.scratch;
        const auto x = c.src.offset, y = c.dst.offset;
        if (intersects(writes[a], x, x + c.bytes) || intersects(reads[b], y, y + c.bytes) || intersects(writes[b], y, y + c.bytes)) {
            flush_wave();
            for (auto & v : reads) v.clear();
            for (auto & v : writes) v.clear();
        }
        insert(reads[a], x, x + c.bytes);
        insert(writes[b], y, y + c.bytes);
        wave_copies[c.dst.rank_id].push_back(c);
    }
    flush_wave();

    for (size_t r = 0; r < nr; ++r) {
        next.total_descs += next.table[r].size();
        if (next.table[r].size() > (scratch_limit - next.scratch_bytes[r]) / sizeof(device_copy_2d)) {
            return cudaErrorInvalidValue;
        }
    }

    next.streams.assign(nr, nullptr);
    next.events[0].assign(nr, nullptr);
    next.events[1].assign(nr, nullptr);
    status = cudaGetDevice(&original);
    if (status != cudaSuccess) return status;
    for (size_t r = 0; r < nr && status == cudaSuccess; ++r) {
        status = cudaSetDevice(next.devices[r]);
        if (status == cudaSuccess) status = cudaStreamCreateWithFlags(&next.streams[r], cudaStreamNonBlocking);
        if (status == cudaSuccess) status = cudaEventCreateWithFlags(&next.events[0][r], cudaEventDisableTiming);
        if (status == cudaSuccess) status = cudaEventCreateWithFlags(&next.events[1][r], cudaEventDisableTiming);
    }
    const auto restore = cudaSetDevice(original);
    if (status != cudaSuccess) {
        next.destroy_cuda();
        return status;
    }
    if (restore != cudaSuccess) {
        next.destroy_cuda();
        return restore;
    }

    out = std::move(next);
    return cudaSuccess;
}

inline cudaError_t execute_compiled(plain_frame & plan, short_group * stats = nullptr) {
    const size_t nr = plan.devices.size();
    if (!nr) return cudaErrorInvalidValue;
    int original = 0;
    auto status = cudaGetDevice(&original);
    if (status != cudaSuccess) return status;

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<unsigned char *> scratch(nr, nullptr);
    std::vector<device_copy_2d *> gpu(nr, nullptr);
    std::vector<unsigned char> owns_scratch(nr, 0);
    std::vector<unsigned char> owns_gpu(nr, 0);
    for (size_t r = 0; r < nr && status == cudaSuccess; ++r) {
        if (plan.table[r].empty() && !plan.scratch_bytes[r]) continue;
        status = cudaSetDevice(plan.devices[r]);
        const size_t sc_aligned = (plan.scratch_bytes[r] + 255) & ~size_t(255);
        const size_t tbl_bytes  = plan.table[r].size() * sizeof(device_copy_2d);
        const bool reuse_ext = r < plan.ext_scratch.size() && plan.ext_scratch[r].base != nullptr &&
                sc_aligned <= plan.ext_scratch[r].bytes && tbl_bytes <= plan.ext_scratch[r].bytes - sc_aligned;
        if (status == cudaSuccess && reuse_ext) {
            if (plan.scratch_bytes[r]) scratch[r] = plan.ext_scratch[r].base;
            if (tbl_bytes) gpu[r] = reinterpret_cast<device_copy_2d *>(plan.ext_scratch[r].base + sc_aligned);
        } else {
            if (status == cudaSuccess && plan.scratch_bytes[r]) {
                status = cudaMalloc(reinterpret_cast<void **>(&scratch[r]), plan.scratch_bytes[r]);
                if (status == cudaSuccess) owns_scratch[r] = 1;
            }
            if (status == cudaSuccess && tbl_bytes) {
                status = cudaMalloc(reinterpret_cast<void **>(&gpu[r]), tbl_bytes);
                if (status == cudaSuccess) owns_gpu[r] = 1;
            }
        }
    }
    if (status == cudaSuccess) {
        for (size_t r = 0; r < nr; ++r) {
            auto & v = plan.table[r];
            for (const auto & p : plan.patches[r]) {
                if (p.is_src) v[p.table_index].src = scratch[p.rank_id] + p.offset;
                else          v[p.table_index].dst = scratch[p.rank_id] + p.offset;
            }
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (size_t r = 0; r < nr && status == cudaSuccess; ++r) {
        if (plan.table[r].empty()) continue;
        status = cudaSetDevice(plan.devices[r]);
        if (status == cudaSuccess) {
            status = cudaMemcpyAsync(gpu[r], plan.table[r].data(),
                    plan.table[r].size() * sizeof(device_copy_2d), cudaMemcpyHostToDevice, plan.streams[r]);
        }
    }
    const auto t2 = std::chrono::steady_clock::now();
    size_t launches = 0;
    std::vector<int> last_slot(nr, -1);
    std::vector<int> next_slot(nr, 0);
    for (const auto & w : plan.waves) {
        if (status != cudaSuccess) break;

        for (size_t r = 0; r < nr && status == cudaSuccess; ++r) {
            if (!w[r].count) continue;
            status = cudaSetDevice(plan.devices[r]);
            if (status != cudaSuccess) break;
            for (size_t peer = 0; peer < nr && status == cudaSuccess; ++peer) {
                if (peer != r && plan.rank_rows[peer] == plan.rank_rows[r] && last_slot[peer] >= 0) {
                    status = cudaStreamWaitEvent(plan.streams[r], plan.events[last_slot[peer]][peer], 0);
                }
            }
            if (status != cudaSuccess) break;
            spare_page<<<unsigned(w[r].count), 256, 0, plan.streams[r]>>>(gpu[r] + w[r].begin);
            status = cudaGetLastError();
            ++launches;
        }

        for (size_t r = 0; r < nr && status == cudaSuccess; ++r) {
            if (!w[r].count) continue;
            const int slot = next_slot[r];
            status = cudaSetDevice(plan.devices[r]);
            if (status == cudaSuccess) status = cudaEventRecord(plan.events[slot][r], plan.streams[r]);
            if (status == cudaSuccess) {
                last_slot[r] = slot;
                next_slot[r] = slot ^ 1;
            }
        }
    }
    for (size_t r = 0; r < nr; ++r) {
        if (plan.table[r].empty()) continue;
        auto err = cudaSetDevice(plan.devices[r]);
        if (err == cudaSuccess) err = cudaStreamSynchronize(plan.streams[r]);
        if (status == cudaSuccess) status = err;
    }
    const auto t3 = std::chrono::steady_clock::now();
    for (size_t r = 0; r < nr; ++r) {
        if (!owns_gpu[r] && !owns_scratch[r]) continue;
        auto err = cudaSetDevice(plan.devices[r]);
        if (err == cudaSuccess && owns_gpu[r] && gpu[r]) { err = cudaFree(gpu[r]); if (status == cudaSuccess) status = err; }
        if (owns_scratch[r] && scratch[r]) { err = cudaFree(scratch[r]); if (status == cudaSuccess) status = err; }
    }
    const auto restore = cudaSetDevice(original);
    const auto t4 = std::chrono::steady_clock::now();
    if (stats && status == cudaSuccess) {
        stats->alloc_ms  = std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats->upload_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        stats->ms        = std::chrono::duration<double, std::milli>(t3 - t2).count();
        stats->free_ms   = std::chrono::duration<double, std::milli>(t4 - t3).count();
        stats->launches  = launches;
    }
    return status == cudaSuccess ? restore : status;
}

inline cudaError_t execute(const std::vector<rank> & ranks, const std::vector<copy> & steps, short_group * stats = nullptr) {
    constexpr size_t scratch_limit = size_t(256) << 20;
    auto get = [&](range r) -> region {
        return r.scratch ? ranks[r.rank_id].scratch : ranks[r.rank_id].arena;
    };
    for (size_t i = 0; i < ranks.size(); ++i) {
        const auto & r = ranks[i];
        if (r.device < 0 || r.group_index < 0 || r.scratch.bytes > scratch_limit) return cudaErrorInvalidValue;
        for (const auto & allocation : {r.arena, r.scratch}) {
            if (!allocation.bytes) continue;
            if (!allocation.base) return cudaErrorInvalidValue;
            cudaPointerAttributes attrs{};
            const auto status = cudaPointerGetAttributes(&attrs, allocation.base);
            if (status != cudaSuccess) return status;
            if (attrs.type != cudaMemoryTypeDevice || attrs.device != r.device) return cudaErrorInvalidValue;
        }
        if (r.arena.bytes && r.scratch.bytes) {
            const auto a = reinterpret_cast<size_t>(r.arena.base);
            const auto s = reinterpret_cast<size_t>(r.scratch.base);
            if ((s >= a && s - a < r.arena.bytes) || (a >= s && a - s < r.scratch.bytes)) return cudaErrorInvalidValue;
        }
        for (size_t j = 0; j < i; ++j) {
            if (r.device == ranks[j].device) return cudaErrorInvalidValue;
        }
    }
    for (const auto & step : steps) {
        if (step.src.rank_id >= ranks.size() || step.dst.rank_id >= ranks.size() || !step.bytes) {
            return cudaErrorInvalidValue;
        }
        const auto & a = ranks[step.src.rank_id];
        const auto & b = ranks[step.dst.rank_id];
        const auto src = get(step.src), dst = get(step.dst);
        if (a.group_index != b.group_index || !src.base || !dst.base || step.src.offset > src.bytes ||
                step.dst.offset > dst.bytes || step.bytes > src.bytes - step.src.offset ||
                step.bytes > dst.bytes - step.dst.offset) return cudaErrorInvalidValue;
        if (a.device != b.device) {
            int accessible = 0;
            const auto status = cudaDeviceCanAccessPeer(&accessible, b.device, a.device);
            if (status != cudaSuccess) return status;
            if (!accessible) return cudaErrorPeerAccessUnsupported;
        } else {
            const auto x = reinterpret_cast<size_t>(src.base + step.src.offset);
            const auto y = reinterpret_cast<size_t>(dst.base + step.dst.offset);
            if ((x < y ? y - x : x - y) < step.bytes) return cudaErrorInvalidValue;
        }
    }
    int original;
    auto status = cudaGetDevice(&original);
    if (status != cudaSuccess) return status;

    for (const auto & a : ranks) for (const auto & b : ranks) {
        if (a.device == b.device || a.group_index != b.group_index) continue;
        status = cudaSetDevice(a.device);
        if (status == cudaSuccess) status = cudaDeviceEnablePeerAccess(b.device,0);
        if (status == cudaErrorPeerAccessAlreadyEnabled) { (void) cudaGetLastError(); status = cudaSuccess; }
        if (status != cudaSuccess) { (void) cudaSetDevice(original); return status; }
    }

    using intervals = std::map<size_t,size_t>;
    std::vector<intervals> reads(2*ranks.size()), writes(2*ranks.size());
    auto intersects = [](const intervals & v, size_t start, size_t end) {
        auto it = v.lower_bound(start);
        return (it != v.end() && it->first < end) || (it != v.begin() && std::prev(it)->second > start);
    };
    auto insert = [](intervals & v, size_t start, size_t end) {
        auto it = v.lower_bound(start);
        if (it != v.begin() && std::prev(it)->second >= start) --it;
        while (it != v.end() && it->first <= end) {
            start = std::min(start,it->first); end = std::max(end,it->second); it = v.erase(it);
        }
        v.emplace(start,end);
    };
    struct wave { size_t begin, count; };
    std::vector<std::vector<wave>> waves(1, std::vector<wave>(ranks.size()));
    std::vector<std::vector<device_copy>> table(ranks.size());
    for (const auto & c : steps) {
        const auto a = 2*c.src.rank_id+c.src.scratch, b = 2*c.dst.rank_id+c.dst.scratch;
        const auto x = c.src.offset, y = c.dst.offset;
        if (intersects(writes[a],x,x+c.bytes) || intersects(reads[b],y,y+c.bytes) || intersects(writes[b],y,y+c.bytes)) {
            for (auto & v : reads) v.clear();
            for (auto & v : writes) v.clear();
            waves.emplace_back(ranks.size());
        }
        insert(reads[a],x,x+c.bytes); insert(writes[b],y,y+c.bytes);
        auto & v = table[c.dst.rank_id];
        auto & w = waves.back()[c.dst.rank_id];

        for (size_t off = 0; off < c.bytes;) {
            const size_t n = std::min(size_t(65536), c.bytes-off);
            if (!w.count) w.begin = v.size();
            v.push_back({get(c.src).base+x+off,get(c.dst).base+y+off,n});
            ++w.count; off += n;
        }
    }
    std::vector<device_copy *> gpu(ranks.size());
    std::vector<cudaStream_t> streams(ranks.size());

    for (size_t r=0; r<ranks.size() && status==cudaSuccess; ++r) {
        if (table[r].empty()) continue;
        if (table[r].size() > (scratch_limit-ranks[r].scratch.bytes)/sizeof(device_copy)) { status=cudaErrorInvalidValue; break; }
        const auto n = table[r].size()*sizeof(device_copy);
        status=cudaSetDevice(ranks[r].device);
        if (status==cudaSuccess) status=cudaStreamCreateWithFlags(&streams[r],cudaStreamNonBlocking);
        if (status==cudaSuccess) status=cudaMalloc(reinterpret_cast<void **>(&gpu[r]),n);
        if (status==cudaSuccess) status=cudaMemcpy(gpu[r],table[r].data(),n,cudaMemcpyHostToDevice);
    }
    const auto start = std::chrono::steady_clock::now();
    size_t launches = 0;
    for (const auto & w : waves) {
        if (status!=cudaSuccess) break;
        for (size_t r=0; r<ranks.size() && status==cudaSuccess; ++r) {
            if (!w[r].count) continue;
            status=cudaSetDevice(ranks[r].device);
            if (status!=cudaSuccess) break;
            fixed_page<<<unsigned(w[r].count),128,0,streams[r]>>>(gpu[r]+w[r].begin);
            status=cudaGetLastError(); ++launches;
        }
        for (size_t r=0; r<ranks.size(); ++r) {
            if (!w[r].count) continue;
            auto err=cudaSetDevice(ranks[r].device);
            if (err==cudaSuccess) err=cudaStreamSynchronize(streams[r]);
            if (status==cudaSuccess) status=err;
        }
    }
    if (stats && status==cudaSuccess) {
        stats->ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        stats->launches=launches;
    }
    for (size_t r=0; r<ranks.size(); ++r) {
        if (!gpu[r] && !streams[r]) continue;
        auto err=cudaSetDevice(ranks[r].device);
        if (err==cudaSuccess && gpu[r]) err=cudaFree(gpu[r]);
        if (status==cudaSuccess) status=err;
        if (streams[r]) { err=cudaStreamDestroy(streams[r]); if (status==cudaSuccess) status=err; }
    }
    const auto restore = cudaSetDevice(original);
    return status == cudaSuccess ? restore : status;
}

}  

#include "../ggml-backend-impl.h"
#endif
#include "ggml-cuda/acc.cuh"
#include "ggml-cuda/add-id.cuh"
#include "ggml-cuda/arange.cuh"
#include "ggml-cuda/argmax.cuh"
#include "ggml-cuda/argsort.cuh"
#include "ggml-cuda/binbcast.cuh"
#include "ggml-cuda/clamp.cuh"
#include "ggml-cuda/col2im-1d.cuh"
#include "ggml-cuda/concat.cuh"
#include "ggml-cuda/conv-transpose-1d.cuh"
#include "ggml-cuda/conv2d.cuh"
#include "ggml-cuda/conv2d-dw.cuh"
#include "ggml-cuda/conv2d-transpose.cuh"
#include "ggml-cuda/conv3d.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/fp8-sm70.cuh"
#include "ggml-cuda/count-equal.cuh"
#include "ggml-cuda/cpy.cuh"
#include "ggml-cuda/cross-entropy-loss.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/diagmask.cuh"
#include "ggml-cuda/diag.cuh"
#include "ggml-cuda/fattn.cuh"
#include "ggml-cuda/fattn-sm70-d256.cuh"
#include "ggml-cuda/fused-expert.cuh"
#include "ggml-cuda/fwht.cuh"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/ggml-cuda-expert.cuh"
#include "ggml-cuda/ggml-cuda-numa-plan.h"
#include "ggml-cuda/ggml-cuda-routing-trace.cuh"
#include "ggml-cuda/im2col.cuh"
#include "ggml-cuda/mmf.cuh"
#include "ggml-cuda/mmq.cuh"
#include "ggml-cuda/mmvf.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/moe-grouped.cuh"
#include "ggml-cuda/moe-weighted-reduction.cuh"
#include "ggml-cuda/norm.cuh"
#include "ggml-cuda/opt-step-adamw.cuh"
#include "ggml-cuda/opt-step-sgd.cuh"
#include "ggml-cuda/out-prod.cuh"
#include "ggml-cuda/pad.cuh"
#include "ggml-cuda/pool2d.cuh"
#include "ggml-cuda/pool1d.cuh"
#include "ggml-cuda/q4k-skinny.cuh"
#include "ggml-cuda/q8-skinny.cuh"
#include "ggml-cuda/quantize.cuh"
#include "ggml-cuda/rope.cuh"
#include "ggml-cuda/roll.cuh"
#include "ggml-cuda/scale.cuh"
#include "ggml-cuda/snake.cuh"
#include "ggml-cuda/softcap.cuh"
#include "ggml-cuda/softmax.cuh"
#include "ggml-cuda/ssm-conv.cuh"
#include "ggml-cuda/ssm-scan.cuh"
#include "ggml-cuda/sum.cuh"
#include "ggml-cuda/sumrows.cuh"
#include "ggml-cuda/top-k.cuh"
#include "ggml-cuda/mean.cuh"
#include "ggml-cuda/tsembd.cuh"
#include "ggml-cuda/topk-moe.cuh"
#include "ggml-cuda/unary.cuh"
#include "ggml-cuda/upscale.cuh"
#include "ggml-cuda/wkv.cuh"
#include "ggml-cuda/gla.cuh"
#include "ggml-cuda/gated_delta_net.cuh"
#include "ggml-cuda/dsv4-hc.cuh"
#include "ggml-cuda/seqpar.cuh"
#include "ggml-cuda/set.cuh"
#include "ggml-cuda/set-rows.cuh"
#include "ggml-cuda/pad_reflect_1d.cuh"
#include "ggml-cuda/solve_tri.cuh"
#include "ggml-cuda/tri.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/fill.cuh"
#include "ggml-cuda/lightning-indexer.cuh"
#include "ggml-cuda/qsa.cuh"
#include "ggml.h"

#include <algorithm>

#include <array>
#include <atomic>
#include <charconv>
#include <cinttypes>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cfloat>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>

void * ggml_cuda_numa_host_alloc(int device, size_t size, int node);
int  ggml_cuda_numa_pinned_host_node(void);

#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#if defined(__linux__)
#include <dirent.h>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#ifndef MPOL_BIND
#define MPOL_BIND 2
#endif
#ifndef MPOL_DEFAULT
#define MPOL_DEFAULT 0
#endif
#ifndef MPOL_INTERLEAVE
#define MPOL_INTERLEAVE 3
#endif
#ifndef MPOL_PREFERRED
#define MPOL_PREFERRED 1
#endif

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__linux__)
#define GGML_CUDA_MAPPED_NUMA
#endif

static_assert(sizeof(half) == sizeof(ggml_fp16_t), "wrong fp16 size");

#define GGML_LOG_WARN_ONCE(str) \
    { static std::once_flag warn_flag; std::call_once(warn_flag, []() { GGML_LOG_WARN(str); }); }

[[noreturn]]
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    int id = -1; // in case cudaGetDevice fails
    (void)cudaGetDevice(&id);

    GGML_LOG_ERROR(GGML_CUDA_NAME " error: %s\n", msg);
    GGML_LOG_ERROR("  current device: %d, in function %s at %s:%d\n", id, func, file, line);
    GGML_LOG_ERROR("  %s\n", stmt);
    // abort with GGML_ABORT to get a stack trace
    GGML_ABORT(GGML_CUDA_NAME " error");
}

// map a (possibly virtual) device id to the physical CUDA device that backs it
static int ggml_cuda_get_physical_device(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_device;
}

// this is faster on Windows
// probably because the Windows CUDA libraries forget to make this check before invoking the drivers
void ggml_cuda_set_device(int device) {
    // translate the (possibly virtual) device id to the physical CUDA device that backs it
    const int physical_device = ggml_cuda_get_physical_device(device);

    int current_device;
    CUDA_CHECK(cudaGetDevice(&current_device));

    if (physical_device == current_device) {
        return;
    }

    CUDA_CHECK(cudaSetDevice(physical_device));
}

int ggml_cuda_get_device() {
    int id;
    CUDA_CHECK(cudaGetDevice(&id));
    return id;
}

static bool ggml_cuda_env_flag(const char * name) {
    const char * env = getenv(name);
    return env != nullptr && std::atoi(env) != 0;
}

static int ggml_cuda_env_int(const char * name, int default_value) {
    const char * env = getenv(name);
    return env != nullptr ? std::atoi(env) : default_value;
}

static bool ggml_cuda_env_set(const char * name) {
    return getenv(name) != nullptr;
}

static bool ggml_cuda_unified_memory_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_ENABLE_UNIFIED_MEMORY");
    return enabled;
}

static bool ggml_cuda_pinned_memory_disabled() {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_NO_PINNED");
    return disabled;
}

static bool ggml_cuda_register_host_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_REGISTER_HOST");
    return enabled;
}

static bool ggml_cuda_fusion_disabled() {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_DISABLE_FUSION");
    return disabled;
}

#if defined(__linux__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <dlfcn.h>
#elif defined(_WIN32) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

static int ggml_cuda_direct_peer_score(int a, int b) {
    using matrix = std::array<std::array<int, GGML_CUDA_MAX_DEVICES>, GGML_CUDA_MAX_DEVICES>;
    static const matrix links = [] {
        matrix result{};
#if (defined(__linux__) || defined(_WIN32)) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

        struct pci_info {
            char legacy[16];
            unsigned domain, bus, device, device_id, subsystem_id;
            char bus_id[32];
        };
        using device = void *;
#if defined(_WIN32)
        const auto lib = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        auto sym = [lib](const char * name) { return GetProcAddress(lib, name); };
#else
        const auto lib = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
        auto sym = [lib](const char * name) { return dlsym(lib, name); };
#endif
        if (!lib) { return result; }
        const auto init = reinterpret_cast<int (*)()>(sym("nvmlInit_v2"));
        const auto shutdown = reinterpret_cast<int (*)()>(sym("nvmlShutdown"));
        const auto handle = reinterpret_cast<int (*)(const char *, device *)>(sym("nvmlDeviceGetHandleByPciBusId_v2"));
        const auto state = reinterpret_cast<int (*)(device, unsigned, unsigned *)>(sym("nvmlDeviceGetNvLinkState"));
        const auto remote = reinterpret_cast<int (*)(device, unsigned, pci_info *)>(sym("nvmlDeviceGetNvLinkRemotePciInfo_v2"));
        if (init && shutdown && handle && state && remote && init() == 0) {
            int count = 0;
            if (cudaGetDeviceCount(&count) == cudaSuccess && count <= GGML_CUDA_MAX_DEVICES) {
                unsigned domain[GGML_CUDA_MAX_DEVICES] = {}, bus[GGML_CUDA_MAX_DEVICES] = {};
                unsigned slot[GGML_CUDA_MAX_DEVICES] = {};
                device handles[GGML_CUDA_MAX_DEVICES] = {};
                for (int i = 0; i < count; ++i) {
                    char id[32] = {};
                    if (cudaDeviceGetPCIBusId(id, sizeof(id), i) == cudaSuccess &&
                            std::sscanf(id, "%x:%x:%x", &domain[i], &bus[i], &slot[i]) == 3) {
                        if (handle(id, &handles[i]) != 0) { handles[i] = nullptr; }
                    }
                }
                for (int i = 0; i < count; ++i) {
                    if (!handles[i]) { continue; }

                    for (unsigned link = 0; link < 6; ++link) {
                        unsigned active = 0;
                        pci_info peer{};
                        if (state(handles[i], link, &active) != 0 || !active || remote(handles[i], link, &peer) != 0) { continue; }
                        for (int j = 0; j < count; ++j) {
                            if (i != j && handles[j] && peer.domain == domain[j] && peer.bus == bus[j] && peer.device == slot[j]) {
                                ++result[i][j];
                            }
                        }
                    }
                }
            }
            for (int i = 0; i < count && i < GGML_CUDA_MAX_DEVICES; ++i) {
                for (int j = 0; j < i; ++j) {
                    int ab = 0, ba = 0;
                    const int mutual = std::min(result[i][j], result[j][i]);
                    const int eligible = mutual &&
                        cudaDeviceCanAccessPeer(&ab, i, j) == cudaSuccess && ab &&
                        cudaDeviceCanAccessPeer(&ba, j, i) == cudaSuccess && ba ? mutual : 0;
                    result[i][j] = result[j][i] = eligible;
                }
            }
            shutdown();
        }
#if defined(_WIN32)
        FreeLibrary(lib);
#else
        dlclose(lib);
#endif
#endif
        return result;
    }();
    if (a < 0 || b < 0 || a >= GGML_CUDA_MAX_DEVICES || b >= GGML_CUDA_MAX_DEVICES || a == b) { return 0; }
    return links[a][b];
}

static bool ggml_cuda_peer_access[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_DEVICES] = {};

static bool ggml_cuda_p2p_enabled() {
    static const bool enabled = !ggml_cuda_env_set("GGML_CUDA_NO_P2P");
    return enabled;
}

static int ggml_cuda_op_offload_min_batch() {
    static const int min_batch = ggml_cuda_env_int("GGML_OP_OFFLOAD_MIN_BATCH", 32);
    return min_batch;
}

static cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device) {
    ggml_cuda_set_device(device);
    cudaError_t err;
    if (ggml_cuda_unified_memory_enabled()) {
        err = cudaMallocManaged(ptr, size);
#if defined(GGML_USE_HIP)
        if (err == hipSuccess) {
            // hipMemAdviseSetCoarseGrain is an optional performance hint;
            // ignore errors (e.g. hipErrorInvalidValue on some APU/iGPU configs).
            (void)cudaMemAdvise(*ptr, size, hipMemAdviseSetCoarseGrain, device);
            (void)hipGetLastError(); // clear any error
        }

        // fall back to cudaMalloc if not supported (e.g. on Windows)
        if (err == hipErrorNotSupported) {
            static bool warned_unsupported = false;
            if (!warned_unsupported) {
                GGML_LOG_WARN("hipMallocManaged unsupported, falling back to hipMalloc.\n");
                warned_unsupported = true;
            }

            err = cudaMalloc(ptr, size);
        }
#endif // defined(GGML_USE_HIP)
    } else {
        err = cudaMalloc(ptr, size);
    }
    return err;
}

struct ggml_cuda_registered_host_range {
    uintptr_t begin;
    uintptr_t end;
};

static std::mutex ggml_cuda_registered_host_ranges_mutex;
static std::vector<ggml_cuda_registered_host_range> ggml_cuda_registered_host_ranges;

static size_t ggml_cuda_host_page_size() {
#if defined(__linux__)
    const long page = sysconf(_SC_PAGESIZE);
    if (page > 0) {
        return (size_t) page;
    }
#endif
    return 4096;
}

static bool ggml_cuda_registered_host_range_add(uintptr_t begin, uintptr_t end) {
    std::lock_guard<std::mutex> lock(ggml_cuda_registered_host_ranges_mutex);

    for (const ggml_cuda_registered_host_range & range : ggml_cuda_registered_host_ranges) {
        if (range.begin <= begin && end <= range.end) {
            GGML_LOG_ERROR("%s: the host range [%p, %p) is already registered\n",
                           __func__, (void *) begin, (void *) end);
            return false;
        }
    }

    bool registered = false;
    for (const unsigned int flags : { (unsigned int) cudaHostRegisterPortable, (unsigned int) cudaHostRegisterDefault }) {
        const cudaError_t err = cudaHostRegister((void *) begin, end - begin, flags);
        if (err == cudaSuccess) {
            registered = true;
            break;
        }
        (void) cudaGetLastError();
        GGML_LOG_ERROR("%s: registering %.2f MiB of host memory failed with flags 0x%x: %s\n",
                       __func__, (end - begin) / 1024.0 / 1024.0, flags, cudaGetErrorString(err));
    }
    if (!registered) {
        return false;
    }

    ggml_cuda_registered_host_ranges.push_back({ begin, end });
    return true;
}

static void ggml_cuda_registered_host_range_remove(uintptr_t begin) {
    std::lock_guard<std::mutex> lock(ggml_cuda_registered_host_ranges_mutex);

    for (auto it = ggml_cuda_registered_host_ranges.begin(); it != ggml_cuda_registered_host_ranges.end(); ++it) {
        if (it->begin != begin) {
            continue;
        }
        cudaError_t err = cudaHostUnregister((void *) it->begin);
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            GGML_LOG_WARN("%s: unregistering host range [%p, %p) failed: %s\n",
                          __func__, (void *) it->begin, (void *) it->end, cudaGetErrorString(err));
        }
        ggml_cuda_registered_host_ranges.erase(it);
        return;
    }
    GGML_LOG_DEBUG("%s: host range at %p is not registered\n", __func__, (void *) begin);
}

static uintptr_t ggml_cuda_registered_host_range_end(const void * ptr) {
    std::lock_guard<std::mutex> lock(ggml_cuda_registered_host_ranges_mutex);
    const uintptr_t addr = (uintptr_t) ptr;
    for (const ggml_cuda_registered_host_range & range : ggml_cuda_registered_host_ranges) {
        if (addr >= range.begin && addr < range.end) {
            return range.end;
        }
    }
    return 0;
}

static bool ggml_cuda_registered_host_range_intersects(const void * ptr, size_t size) {
    std::lock_guard<std::mutex> lock(ggml_cuda_registered_host_ranges_mutex);
    const uintptr_t begin = (uintptr_t) ptr;
    const uintptr_t end   = begin + size;
    for (const ggml_cuda_registered_host_range & range : ggml_cuda_registered_host_ranges) {
        if (begin < range.end && range.begin < end) {
            return true;
        }
    }
    return false;
}

void ggml_cuda_memcpy_h2d_async(void * dst, const void * src, size_t size, cudaStream_t stream) {
    const char * src_bytes = (const char *) src;
    char * dst_bytes = (char *) dst;

    while (size > 0) {
        const uintptr_t range_end = ggml_cuda_registered_host_range_end(src_bytes);
        size_t chunk = size;
        if (range_end != 0 && (uintptr_t) src_bytes + size > range_end) {
            chunk = (size_t) (range_end - (uintptr_t) src_bytes);
        }
        CUDA_CHECK(cudaMemcpyAsync(dst_bytes, src_bytes, chunk, cudaMemcpyHostToDevice, stream));
        src_bytes += chunk;
        dst_bytes += chunk;
        size      -= chunk;
    }
}

static void ggml_cuda_memcpy_2d_h2d_async(char * dst, size_t dpitch, const char * src, size_t spitch, size_t width, size_t height, cudaStream_t stream) {
    if (height == 0 || width == 0) {
        return;
    }
    if (!ggml_cuda_registered_host_range_intersects(src, (height - 1)*spitch + width)) {
        CUDA_CHECK(cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, cudaMemcpyHostToDevice, stream));
        return;
    }
    for (size_t y = 0; y < height; ++y) {
        ggml_cuda_memcpy_h2d_async(dst + y*dpitch, src + y*spitch, width, stream);
    }
}

#if defined(GGML_USE_HIP)
static int ggml_cuda_parse_id(char devName[]) {
    // A list of possible Target IDs can be found under the rocclr/clr repo in device.cpp
    // these values are not stable so this is susceptible to breakage
    // https://github.com/ROCm/clr/blob/amd-staging/rocclr/device/device.cpp
    int archMajor = 0x0;
    int archMinor = 0x0;
    int archNum = GGML_CUDA_CC_OFFSET_AMD;
    int archLen = strlen(devName);
    char archName[archLen + 1];

    // strip leading 'gfx' while copying into our buffer
    if (archLen > 3) {
        strcpy(archName, &devName[3]);
        archLen -= 3;
    }

    // trim trailing :xnack- or :sramecc- statuses
    archLen = strcspn(archName, ":");
    archName[archLen] = '\0';

    // tease out the version information
    if (archLen > 8) {
        // versions labeled generic use '-' as delimiter
        // strip the trailing "-generic" then iterate through what remains
        if ((strstr(archName, "-generic"))) {
            archName[archLen - 8] = '\0';
            char * pch;
            if ((pch = strtok(archName, "-"))) {
                archMajor = (int)strtoul(pch, 0, 16);
                if ((pch = strtok(NULL, "-"))) {
                    archMinor = 0x10 * (int)strtoul(pch, 0, 16);
                }
            }
        }
    } else if (archLen >= 3) {
        // last two digits should be the minor * 0x10 + stepping
        archMinor = (int)strtoul(&archName[archLen - 2], 0, 16);
        archName[archLen - 2] = '\0';

        // only the major version remains
        archMajor = (int)strtoul(archName, 0, 16);
    }
    archNum += archMajor * 0x100;
    archNum += archMinor;

    return archNum;
}
#endif // defined(GGML_USE_HIP)

static ggml_cuda_device_info ggml_cuda_init() {
    ggml_cuda_device_info info = {};

    cudaError_t err = cudaGetDeviceCount(&info.physical_device_count);
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: failed to initialize " GGML_CUDA_NAME ": %s\n", __func__, cudaGetErrorString(err));
        return info;
    }

    GGML_ASSERT(info.physical_device_count <= GGML_CUDA_MAX_DEVICES);

    // by default expose exactly the physical devices; GGML_CUDA_DEVICES can request a different
    // number of (virtual) devices to emulate multi-GPU systems on a machine with fewer GPUs
    info.device_count = info.physical_device_count;

    const char * devices_env = getenv("GGML_CUDA_DEVICES");
    if (devices_env != nullptr && info.physical_device_count > 0) {
        const int requested = atoi(devices_env);
        if (requested > 0) {
            info.device_count = requested;
        } else {
            GGML_LOG_WARN("%s: ignoring invalid GGML_CUDA_DEVICES=\"%s\"\n", __func__, devices_env);
        }
    }

    if (info.device_count > GGML_CUDA_MAX_DEVICES) {
        GGML_LOG_WARN("%s: requested %d devices, clamping to GGML_CUDA_MAX_DEVICES=%d\n",
                      __func__, info.device_count, GGML_CUDA_MAX_DEVICES);
        info.device_count = GGML_CUDA_MAX_DEVICES;
    }

    // map each (virtual) device to a backing physical device (round-robin), assign each its index
    // among the (virtual) devices sharing that physical GPU, and store the per-physical share count
    int physical_share_count[GGML_CUDA_MAX_DEVICES] = {};
    GGML_ASSERT(info.device_count == 0 || info.physical_device_count > 0);
    for (int id = 0; id < info.device_count; ++id) {
        info.devices[id].physical_device = id % info.physical_device_count;
        info.devices[id].virtual_index  = physical_share_count[info.devices[id].physical_device]++;
    }

    int64_t total_vram = 0;
    for (int id = 0; id < info.physical_device_count; ++id) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if (prop.major != 7 || prop.minor != 0) {
            GGML_LOG_ERROR("%s: device %d (%s) has compute capability %d.%d; SM70 is required\n",
                           __func__, id, prop.name, prop.major, prop.minor);
            return {};
        }
#endif
        total_vram += prop.totalGlobalMem;
    }
    GGML_LOG_INFO("%s: found %d " GGML_CUDA_NAME " devices (Total VRAM: %zu MiB):\n",
                  __func__, info.physical_device_count, (size_t)(total_vram / (1024 * 1024)));
    if (info.device_count != info.physical_device_count) {
        GGML_LOG_INFO("%s: emulating %d virtual device(s) on %d physical device(s) (GGML_CUDA_DEVICES)\n",
                      __func__, info.device_count, info.physical_device_count);
    }
    total_vram = 0;

    std::vector<std::pair<int, std::string>> turing_devices_without_mma;
    for (int id = 0; id < info.device_count; ++id) {
        const int physical_id = info.devices[id].physical_device;

        int device_vmm = 0;

#if defined(GGML_USE_VMM)
        CUdevice device;
        CU_CHECK(cuDeviceGet(&device, physical_id));
        CU_CHECK(cuDeviceGetAttribute(&device_vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device));

        if (device_vmm) {
            CUmemAllocationProp alloc_prop = {};
            alloc_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            alloc_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            alloc_prop.location.id = physical_id;
            CU_CHECK(cuMemGetAllocationGranularity(&info.devices[id].vmm_granularity, &alloc_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        }
#endif // defined(GGML_USE_VMM)
        info.devices[id].vmm = !!device_vmm;

        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, physical_id));

        // a virtual device owns only a share of its physical GPU's memory; report that share so the
        // logged per-device VRAM sums to the physical total above.
        GGML_ASSERT(physical_share_count[physical_id] > 0);
        info.devices[id].physical_share_count = physical_share_count[physical_id];
        const size_t device_vram = prop.totalGlobalMem / info.devices[id].physical_share_count;
        info.devices[id].total_vram = device_vram;
        const size_t device_vram_mib = device_vram / (1024 * 1024);

        info.default_tensor_split[id] = total_vram;
        total_vram += device_vram;
        info.devices[id].integrated = false; // Temporarily disabled due to issues with corrupted output (e.g. #15034)
        info.devices[id].nsm        = prop.multiProcessorCount;
        info.devices[id].smpb       = prop.sharedMemPerBlock;
        info.devices[id].warp_size  = prop.warpSize;

        int supports_coop_launch = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&supports_coop_launch, cudaDevAttrCooperativeLaunch, physical_id));
        info.devices[id].supports_cooperative_launch = !!supports_coop_launch;

#if defined(GGML_USE_HIP)
        info.devices[id].smpbo = prop.sharedMemPerBlock;

        info.devices[id].cc = ggml_cuda_parse_id(prop.gcnArchName);
        if ((info.devices[id].cc & 0xff00) == 0x0) {
            GGML_LOG_WARN("invalid architecture ID received for device %d %s: %s  cc %d.%d\n",
                            id, prop.name, prop.gcnArchName, prop.major, prop.minor);

            // Fallback to prop.major and prop.minor
            if (prop.major > 0) {
                info.devices[id].cc = GGML_CUDA_CC_OFFSET_AMD + prop.major * 0x100;
                info.devices[id].cc += prop.minor * 0x10;
            }
        }
        GGML_LOG_INFO("  Device %d: %s, %s (0x%x), VMM: %s, Wave Size: %d, VRAM: %zu MiB\n",
                      id, prop.name, prop.gcnArchName, info.devices[id].cc & 0xffff,
                      device_vmm ? "yes" : "no", prop.warpSize,
                      device_vram_mib);
#elif defined(GGML_USE_MUSA)
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_MTHREADS + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
#else
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = 100*prop.major + 10*prop.minor;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
        std::string device_name(prop.name);
        if (device_name == "NVIDIA GeForce MX450") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name == "NVIDIA GeForce MX550") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name.substr(0, 21) == "NVIDIA GeForce GTX 16") {
            turing_devices_without_mma.push_back({ id, device_name });
        }

        // Temporary performance fix:
        // Setting device scheduling strategy for iGPUs with cc121 to "spinning" to avoid delays in cuda synchronize calls.
        // TODO: Check for future drivers the default scheduling strategy and
        // remove this call again when cudaDeviceScheduleSpin is default.
        if (prop.major == 12 && prop.minor == 1) {
            CUDA_CHECK(cudaSetDevice(physical_id));
            CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
        }

#endif  // defined(GGML_USE_HIP)
    }

    if (ggml_cuda_highest_compiled_arch(GGML_CUDA_CC_TURING) >= GGML_CUDA_CC_TURING && !turing_devices_without_mma.empty()) {
        GGML_LOG_INFO("The following devices will have suboptimal performance due to a lack of tensor cores:\n");
        for (size_t device_pos = 0; device_pos < turing_devices_without_mma.size(); device_pos++) {
            GGML_LOG_INFO(
                "  Device %d: %s\n", turing_devices_without_mma[device_pos].first, turing_devices_without_mma[device_pos].second.c_str());
        }
        GGML_LOG_INFO(
            "Consider compiling with CMAKE_CUDA_ARCHITECTURES=61-virtual;80-virtual and DGGML_CUDA_FORCE_MMQ to force the use of the Pascal code for Turing.\n");
    }

    for (int id = 0; id < info.device_count; ++id) {
        info.default_tensor_split[id] /= total_vram;
    }

    // configure logging to stdout
    // CUBLAS_CHECK(cublasLoggerConfigure(1, 1, 0, nullptr));

    auto & p2p_enabled = ggml_cuda_peer_access;
    if (ggml_cuda_p2p_enabled()) {

    for (int id = 0; id < info.physical_device_count; ++id) {
        CUDA_CHECK(cudaSetDevice(id));
        for (int id_other = 0; id_other < info.physical_device_count; ++id_other) {
            if (id == id_other) {
                continue;
            }

            int can_access_peer = 0;
            CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id, id_other));
            if (!can_access_peer) {
                continue;
            }
            const cudaError_t err = cudaDeviceEnablePeerAccess(id_other, 0);
            if (err == cudaErrorPeerAccessAlreadyEnabled) {

                (void) cudaGetLastError();
            } else if (err != cudaSuccess) {
                (void) cudaGetLastError();
                GGML_LOG_ERROR("%s: cudaDeviceEnablePeerAccess(%d -> %d) failed: %s\n",
                               __func__, id, id_other, cudaGetErrorString(err));
                continue;
            }
            p2p_enabled[id][id_other] = true;
        }
    }
    }

    std::string p2p_summary;
    for (int id = 0; id < info.physical_device_count; ++id) {
        for (int id_other = id + 1; id_other < info.physical_device_count; ++id_other) {
            if (p2p_enabled[id][id_other] && p2p_enabled[id_other][id]) {
                p2p_summary += " " + std::to_string(id) + "<->" + std::to_string(id_other);
            } else if (p2p_enabled[id][id_other]) {
                p2p_summary += " " + std::to_string(id) + "->" + std::to_string(id_other);
            } else if (p2p_enabled[id_other][id]) {
                p2p_summary += " " + std::to_string(id_other) + "->" + std::to_string(id);
            }
        }
    }
    if (!p2p_summary.empty()) {
        GGML_LOG_INFO("%s: P2P enabled:%s\n", __func__, p2p_summary.c_str());
    }

    return info;
}

const ggml_cuda_device_info & ggml_cuda_info() {
    static ggml_cuda_device_info info = ggml_cuda_init();
    return info;
}

// #define DEBUG_CUDA_MALLOC

static thread_local const ggml_tensor * ggml_cuda_cur_node = nullptr;

// buffer pool for cuda (legacy)
struct ggml_cuda_pool_leg : public ggml_cuda_pool {
    static const int MAX_BUFFERS = 256;

    ggml_backend_cuda_context & ctx;
    int device;
    struct ggml_cuda_buffer {
        void * ptr = nullptr;
        size_t size = 0;
    };

    ggml_cuda_buffer buffer_pool[MAX_BUFFERS] = {};
    size_t pool_size = 0;

    ggml_cuda_pool_leg(ggml_backend_cuda_context & ctx, int device) :
        ctx(ctx),
        device(device) {
    }

    ~ggml_cuda_pool_leg() {
        clear_pool();
        GGML_ASSERT(pool_size == 0);
    }

    void clear_pool() {
        ggml_cuda_set_device(device);
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                CUDA_CHECK(cudaFree(b.ptr));
                pool_size -= b.size;
                b.ptr  = nullptr;
                b.size = 0;
            }
        }
    }

    void invalidate_cuda_graphs() {
#ifdef USE_CUDA_GRAPH
        int n_captured = 0;
        for (const auto & [key, graph] : ctx.cuda_graphs) {
            n_captured += graph->instance != nullptr;
        }
        if (n_captured > 0) {
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: memory freed, %d captured CUDA graphs must be captured again\n", device, n_captured);
        }
        ctx.cuda_graphs.clear();
#endif // USE_CUDA_GRAPH
    }

    void * alloc(size_t size, size_t * actual_size) override {
#ifdef DEBUG_CUDA_MALLOC
        int nnz = 0;
        size_t max_size = 0;
#endif
        size_t best_diff = 1ull << 36;
        int ibest = -1;
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr != nullptr) {
#ifdef DEBUG_CUDA_MALLOC
                ++nnz;
                if (b.size > max_size) max_size = b.size;
#endif
                if (b.size >= size) {
                    size_t diff = b.size - size;
                    if (diff < best_diff) {
                        best_diff = diff;
                        ibest = i;
                        if (!best_diff) {
                            void * ptr = b.ptr;
                            *actual_size = b.size;
                            b.ptr = nullptr;
                            b.size = 0;
                            return ptr;
                        }
                    }
                }
            }
        }
        if (ibest >= 0) {
            ggml_cuda_buffer& b = buffer_pool[ibest];
            void * ptr = b.ptr;
            *actual_size = b.size;
            b.ptr = nullptr;
            b.size = 0;
            return ptr;
        }
        void * ptr;
        size_t look_ahead_size = (size_t) (1.05 * size);
        look_ahead_size = 256 * ((look_ahead_size + 255)/256);
        ggml_cuda_set_device(device);
        cudaError_t err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
        if (err == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            const size_t cached_bytes = pool_size;
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: alloc of %.2f MiB failed, flushing %.2f MiB of cached buffers and retrying\n",
                           device, look_ahead_size/1024.0/1024.0, cached_bytes/1024.0/1024.0);
            CUDA_CHECK(cudaDeviceSynchronize());
            clear_pool();
            invalidate_cuda_graphs();
            err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
            if (err == cudaSuccess) {
                GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: retry succeeded\n", device);
            }
        }
        CUDA_CHECK(err);
        *actual_size = look_ahead_size;
        pool_size += look_ahead_size;
#ifdef DEBUG_CUDA_MALLOC
        GGML_LOG_INFO("%s[%d]: %d buffers, max_size = %u MB, pool_size = %u MB, requested %u MB\n", __func__, device, nnz,
                           (uint32_t)(max_size / 1024 / 1024), (uint32_t)(pool_size / 1024 / 1024), (uint32_t)(size / 1024 / 1024));
#endif
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr = ptr;
                b.size = size;
                return;
            }
        }
        GGML_LOG_DEBUG(GGML_CUDA_NAME " buffer pool full, increase MAX_CUDA_BUFFERS\n");
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
        invalidate_cuda_graphs();
    }
};

// pool with virtual memory
#if defined(GGML_USE_VMM)
struct ggml_cuda_pool_vmm : public ggml_cuda_pool {
    static const size_t CUDA_POOL_VMM_MAX_SIZE = 1ull << 35; // 32 GB

    int device;
    int physical_device;
    CUdeviceptr pool_addr = 0;
    size_t pool_used = 0;
    size_t pool_size = 0;
    size_t granularity;
#if defined(GGML_USE_HIP)
    std::vector<std::pair<CUdeviceptr, size_t>> mappings;
#endif

    explicit ggml_cuda_pool_vmm(int device) :
        device(device),
        physical_device(ggml_cuda_get_physical_device(device)),
        granularity(ggml_cuda_info().devices[device].vmm_granularity) {
    }

    ~ggml_cuda_pool_vmm() {
        if (pool_addr != 0) {
#if defined(GGML_USE_HIP)
            // Workaround for https://github.com/ROCm/ROCR-Runtime/issues/285
            for (std::pair<CUdeviceptr, size_t> & mapping : mappings) {
                CU_CHECK(cuMemUnmap(mapping.first, mapping.second));
            }
#else
            CU_CHECK(cuMemUnmap(pool_addr, pool_size));
#endif
            CU_CHECK(cuMemAddressFree(pool_addr, CUDA_POOL_VMM_MAX_SIZE));
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
        // round up the allocation size to the alignment to ensure that all allocations are aligned for all data types
        const size_t alignment = 128;
        size = alignment * ((size + alignment - 1) / alignment);

        size_t avail = pool_size - pool_used;

        if (size > avail) {
            // round up to the next multiple of the granularity
            size_t reserve_size = size - avail;
            reserve_size = granularity * ((reserve_size + granularity - 1) / granularity);

            GGML_ASSERT(pool_size + reserve_size <= CUDA_POOL_VMM_MAX_SIZE);

            // allocate more physical memory
            CUmemAllocationProp prop = {};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = physical_device;
            CUmemGenericAllocationHandle handle;
            CU_CHECK(cuMemCreate(&handle, reserve_size, &prop, 0));

            // reserve virtual address space (if not already reserved)
            if (pool_addr == 0) {
                CU_CHECK(cuMemAddressReserve(&pool_addr, CUDA_POOL_VMM_MAX_SIZE, 0, 0, 0));
            }

            // map at the end of the pool
            CUdeviceptr start_ptr = (CUdeviceptr)((char *)(pool_addr) + pool_size);
            CU_CHECK(cuMemMap(start_ptr, reserve_size, 0, handle, 0));
#if defined(GGML_USE_HIP)
            mappings.push_back({start_ptr, reserve_size});
#endif

            // the memory allocation handle is no longer needed after mapping
            CU_CHECK(cuMemRelease(handle));

            // VMM Bug fix for P2P access if GGML_CUDA_P2P is set, or if NCCL build

            bool use_peer_access = ggml_cuda_p2p_enabled();
#if defined(GGML_USE_NCCL)
            use_peer_access = true;
#endif // defined(GGML_USE_NCCL)
            if (use_peer_access) {
                // NCCL implicitly enables peer access (cudaDeviceEnablePeerAccess), and
                // GGML_CUDA_P2P enables it explicitly. Unlike cudaMalloc buffers, VMM
                // allocations do not become peer-accessible from that alone, so access
                // must be granted explicitly here. With virtual devices, grant access
                // on the backing *physical* devices (deduplicated, since several
                // virtual devices can map to the same physical GPU).
                std::vector<CUmemAccessDesc> access_descs;
                bool physical_seen[GGML_CUDA_MAX_DEVICES] = {};
                const int device_count = ggml_cuda_info().device_count;
                for (int id = 0; id < device_count; ++id) {
                    const int id_physical = ggml_cuda_get_physical_device(id);
                    if (id_physical != physical_device) {

                        int can_access_peer = 0;
                        CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id_physical, physical_device));
                        if (!can_access_peer) {
                            continue;
                        }
                    }
                    if (physical_seen[id_physical]) {
                        continue;
                    }
                    physical_seen[id_physical] = true;
                    CUmemAccessDesc access = {};
                    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                    access.location.id = id_physical;
                    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    access_descs.push_back(access);
                }
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, access_descs.data(), access_descs.size()));
            } else {
                // set access for non P2P
                CUmemAccessDesc access = {};
                access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                access.location.id = physical_device;
                access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, &access, 1));
            }

            // add to the pool
            pool_size += reserve_size;

            const ggml_tensor * node = ggml_cuda_cur_node;
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: grew by %.2f MiB to %.2f MiB for a request of %.2f MiB (%s %s [%lld, %lld, %lld, %lld])\n",
                device, reserve_size/1024.0/1024.0, pool_size/1024.0/1024.0, size/1024.0/1024.0,
                node ? ggml_op_desc(node) : "-", node ? node->name : "-",
                node ? (long long) node->ne[0] : 0LL, node ? (long long) node->ne[1] : 0LL,
                node ? (long long) node->ne[2] : 0LL, node ? (long long) node->ne[3] : 0LL);
        }

        GGML_ASSERT(pool_addr != 0);

        void * ptr = (void *) ((CUdeviceptr)((char *)(pool_addr) + pool_used));
        *actual_size = size;
        pool_used += size;

#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: allocated %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        return ptr;
    }

    void free(void * ptr, size_t size) override {
#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: freed %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        pool_used -= size;

        // all deallocations must be in reverse order of the allocations
        GGML_ASSERT(ptr == (void *) ((char *)(pool_addr) + pool_used));
    }
};
#endif // defined(GGML_USE_VMM)

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(ggml_backend_cuda_context & ctx,
                                                                               int                         device,
                                                                               [[maybe_unused]] int        stream_no) {
#if defined(GGML_USE_VMM)
    if (ggml_cuda_info().devices[device].vmm) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_vmm(device));
    }
#endif // defined(GGML_USE_VMM)
    return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_leg(ctx, device));
}

// destroying a cuBLAS handle while a graph is being captured in a different thread can result in a CUDA error
// this lock is used to ensure that no cuBLAS handle is destroyed while a graph is being captured

static std::mutex ggml_cuda_lock;
static std::condition_variable ggml_cuda_lock_cv;
static std::atomic<int> ggml_cuda_lock_counter;

ggml_backend_cuda_context::~ggml_backend_cuda_context() {
    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });

    if (relay_pages) {
        for (auto & slot : relay) {
            if (slot.drained) {
                CUDA_CHECK(cudaEventSynchronize(slot.drained));
                CUDA_CHECK(cudaEventDestroy(slot.drained));
            }
            if (slot.filled) { CUDA_CHECK(cudaEventDestroy(slot.filled)); }
        }
        CUDA_CHECK(cudaFreeHost(relay_pages));
    }
    if (pipeline_peer_stream != nullptr) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaStreamSynchronize(pipeline_peer_stream));
        for (const auto & slot : pipeline_peer_slots) {
            if (slot.data) {
                CUDA_CHECK(cudaEventDestroy(slot.ready));
                CUDA_CHECK(cudaEventDestroy(slot.done));
                CUDA_CHECK(cudaFree(slot.data));
            }
        }
        CUDA_CHECK(cudaStreamDestroy(pipeline_peer_stream));
    }
    if (copy_event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(copy_event));
    }
    if (tile_counters != nullptr) {
        CUDA_CHECK(cudaFree(tile_counters));
    }
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (streams[i][j] != nullptr) {
                CUDA_CHECK(cudaStreamDestroy(streams[i][j]));
            }
            if (cublas_handles[i][j] != nullptr) {
                CUBLAS_CHECK(cublasDestroy(cublas_handles[i][j]));
            }
            if (cublas_workspaces[i][j] != nullptr) {
                CUDA_CHECK(cudaFree(cublas_workspaces[i][j]));
            }
        }
    }

    for (auto & kv : expert_luts) {
        if (kv.second.dev != nullptr) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaFree(kv.second.dev));
        }
    }
}

// cuda buffer

struct ggml_backend_cuda_buffer_context {
    int device;
    void * dev_ptr = nullptr;
    std::string name;

    bool is_view = false;
    bool single_cell = false;
    bool single_unit = false;

    std::unordered_set<const ggml_tensor *> layout_weights;

    ggml_backend_cuda_buffer_context(int device, void * dev_ptr, bool is_view = false) :
        device(device), dev_ptr(dev_ptr), is_view(is_view),
        name(GGML_CUDA_NAME + std::to_string(device)) {
    }

    ~ggml_backend_cuda_buffer_context() {
        if (!is_view) {
            CUDA_CHECK(cudaFree(dev_ptr));
        }
    }
};

struct ggml_cuda_reserve_region {
    void * base  = nullptr;
    size_t size  = 0;
    bool   armed = false;
};

static ggml_cuda_reserve_region g_cuda_reserve[GGML_CUDA_MAX_DEVICES];

void ggml_spare_slot(int device, void * base, size_t size) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    g_cuda_reserve[device].base  = base;
    g_cuda_reserve[device].size  = size;
    g_cuda_reserve[device].armed = false;
}

static int ggml_base_index(ggml_backend_dev_t dev) {
    if (dev == nullptr) {
        return -1;
    }
    const int n = ggml_backend_cuda_get_device_count();
    for (int i = 0; i < n; i++) {
        if (ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i) == dev) {
            return i;
        }
    }
    return -1;
}

void ggml_cuda_reserve_arm(ggml_backend_dev_t dev) {
    const int device = ggml_base_index(dev);
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }

    g_cuda_reserve[device].armed = g_cuda_reserve[device].base != nullptr && g_cuda_reserve[device].size > 0;
}

void ggml_cuda_reserve_disarm(ggml_backend_dev_t dev) {
    const int device = ggml_base_index(dev);
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    g_cuda_reserve[device].armed = false;
}

static void ggml_backend_cuda_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    delete ctx;
}

static bool ggml_backend_buffer_is_cuda(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_cuda_buffer_free_buffer;
}

static void * ggml_backend_cuda_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

static enum ggml_status ggml_backend_cuda_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        return GGML_STATUS_SUCCESS;
    }

    if (!ctx->single_cell && ggml_is_quantized(tensor->type) && tensor->view_src == nullptr && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // initialize padding to 0 to avoid possible NaN values
        const size_t original_size = ggml_nbytes(tensor);
        const size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size) {
            ggml_cuda_set_device(ctx->device);
            CUDA_CHECK(cudaMemsetAsync((char *)tensor->data + original_size, 0, padded_size - original_size, cudaStreamPerThread));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        }
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync((char *) tensor->data + offset, value, size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_memcpy_h2d_async((char *) tensor->data + offset, data, size, cudaStreamPerThread);
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_memcpy_2d_h2d_async((char *) tensor->data + offset, stride_tensor, (const char *) data, stride_data, size, n_copies, cudaStreamPerThread);
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static bool ggml_backend_cuda_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_backend_buffer_is_cuda(src->buffer)) {
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src->buffer->context;
        ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)dst->buffer->context;
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(src), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else

            if (ggml_backend_meta_pipeline_mode() && ggml_backend_meta_across_relay() && !ggml_cuda_direct_peer_score(src_physical, dst_physical)) { return false; }
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(src), cudaStreamPerThread));
#endif
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static void ggml_backend_cuda_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    if (ctx->single_cell) {
        return;
    }

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync(ctx->dev_ptr, value, buffer->size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static const ggml_backend_buffer_i ggml_backend_cuda_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_cuda_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cuda_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_cuda_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_cuda_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_cuda_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cuda_buffer_clear,
    /* .reset           = */ NULL,
};

// cuda buffer type

static const char * ggml_backend_cuda_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_buffer_type_context * ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool ggml_backend_buft_is_cuda(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_buffer_type_get_name;
}

static ggml_backend_buffer_t ggml_backend_cuda_view_create(
        ggml_backend_buffer_t owner, size_t offset, size_t size) {
    if (!owner || !ggml_backend_buft_is_cuda(owner->buft) || !size ||
            offset % ggml_backend_buft_get_alignment(owner->buft) != 0 ||
            offset > owner->size || size > owner->size - offset) {
        return nullptr;
    }
    auto * ctx = static_cast<ggml_backend_cuda_buffer_context *>(owner->context);
    auto * base = static_cast<char *>(ggml_backend_cuda_buffer_get_base(owner));
    if (!base) {
        return nullptr;
    }
    auto * view = new ggml_backend_cuda_buffer_context(ctx->device, base + offset, true);
    view->single_unit = true;
    return ggml_backend_buffer_init(owner->buft, ggml_backend_cuda_buffer_interface, view, size);
}

bool ggml_backend_cuda_is_storage(ggml_backend_buffer_t buffer) {
    return buffer && ggml_backend_buft_is_cuda(buffer->buft) &&
        static_cast<const ggml_backend_cuda_buffer_context *>(buffer->context)->single_unit;
}

static bool ggml_backend_cuda_register_weights(const ggml_tensor * t) {
    if (!t || !ggml_backend_cuda_is_storage(t->buffer) || !t->data || t->view_src || t->op != GGML_OP_NONE ||
            (t->flags & GGML_TENSOR_FLAG_EXPERT) || ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) return false;
    auto * ctx = static_cast<ggml_backend_cuda_buffer_context *>(t->buffer->context);
    ctx->layout_weights.insert(t);
    return true;
}

bool ggml_backend_cuda_repack_blocks(const ggml_tensor * t) {
    if (!t || !ggml_backend_cuda_is_storage(t->buffer)) return false;
    const auto * ctx = static_cast<const ggml_backend_cuda_buffer_context *>(t->buffer->context);
    return ctx->single_cell || ctx->layout_weights.count(t) == 0;
}

static ggml_backend_buffer_t ggml_backend_cuda_view_create_single(
        ggml_backend_buffer_t owner, size_t offset, size_t size) {
    auto * view = ggml_backend_cuda_view_create(owner, offset, size);
    if (view) {
        auto * ctx = static_cast<ggml_backend_cuda_buffer_context *>(view->context);
        ctx->single_cell = true;
    }
    return view;
}

static bool ggml_backend_cuda_activate_view(ggml_backend_buffer_t view, bool active) {
    if (!view || !ggml_backend_buft_is_cuda(view->buft)) return false;
    auto * ctx = static_cast<ggml_backend_cuda_buffer_context *>(view->context);
    if (!ctx->is_view || !ctx->single_unit) return false;
    ctx->single_cell = !active;
    return true;
}

static bool ggml_full_part(ggml_tensor * tensor, bool sync) {
    if (!tensor || !tensor->buffer || !tensor->data || tensor->view_src ||
            !ggml_backend_buft_is_cuda(tensor->buffer->buft)) return false;
    const auto * ctx = static_cast<const ggml_backend_cuda_buffer_context *>(tensor->buffer->context);
    if (!ctx->is_view) return false;
    if (!ggml_is_quantized(tensor->type)) return true;
    const size_t bytes = ggml_nbytes(tensor);
    const size_t allocated = ggml_backend_buft_get_alloc_size(tensor->buffer->buft, tensor);
    const auto base = reinterpret_cast<uintptr_t>(ctx->dev_ptr);
    const auto data = reinterpret_cast<uintptr_t>(tensor->data);
    if (data < base || data - base > tensor->buffer->size ||
            allocated > tensor->buffer->size - (data - base) || allocated < bytes) return false;
    if (allocated == bytes) return true;
    int original;
    if (cudaGetDevice(&original) != cudaSuccess) return false;
    const int dev = ggml_cuda_get_physical_device(ctx->device);
    bool ok = cudaSetDevice(dev) == cudaSuccess &&
        cudaMemsetAsync(static_cast<char *>(tensor->data) + bytes, 0, allocated - bytes, cudaStreamPerThread) == cudaSuccess;
    if (ok && sync) {
        ok = cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess;
    }
    return cudaSetDevice(original) == cudaSuccess && ok;
}

static bool ggml_backend_cuda_finish_sync(ggml_tensor * tensor) {
    return ggml_full_part(tensor, true);
}

static bool ggml_backend_cuda_finish_async(ggml_tensor * tensor) {
    return ggml_full_part(tensor, false);
}

static bool ggml_backend_cuda_read_entry(ggml_backend_buffer_t owner, size_t offset, void * dst, size_t bytes) {
    if (!owner || !dst || !bytes || !ggml_backend_buft_is_cuda(owner->buft) ||
            offset > owner->size || bytes > owner->size - offset) return false;
    auto * ctx = static_cast<ggml_backend_cuda_buffer_context *>(owner->context);
    if (!ctx->dev_ptr || ctx->is_view) return false;
    int original;
    if (cudaGetDevice(&original) != cudaSuccess) return false;
    const bool ok = cudaSetDevice(ctx->device) == cudaSuccess &&
        cudaMemcpy(dst, static_cast<const char *>(ctx->dev_ptr) + offset, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
    return cudaSetDevice(original) == cudaSuccess && ok;
}

static void * ggml_backend_cuda_prepare_layout(
        ggml_backend_buffer_t const * owners, const size_t * rank_rows, size_t count,
        const ggml_rebind::full_range * transfers, size_t n_transfers) {
    if (!owners || !rank_rows || !count || (!transfers && n_transfers)) return nullptr;
    std::vector<ggml_next_group::rank> ranks;
    ranks.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const auto b = owners[i];
        if (!b || !ggml_backend_buft_is_cuda(b->buft) || rank_rows[i] > INT_MAX) return nullptr;
        auto * ctx = static_cast<ggml_backend_cuda_buffer_context *>(b->context);
        auto * ptr = static_cast<unsigned char *>(ggml_backend_cuda_buffer_get_base(b));
        ranks.push_back({ctx->device, static_cast<int>(rank_rows[i]), {ptr, b->size}, {nullptr, 0}});
    }
    std::vector<ggml_next_group::copy> copies;
    copies.reserve(n_transfers);
    for (size_t i = 0; i < n_transfers; ++i) {
        const auto & s = transfers[i];
        const auto & t = s.copy;
        if (t.src_rank >= count || t.dst_rank >= count || !t.bytes) return nullptr;
        if (s.write_scratch) {
            constexpr size_t limit = size_t(512) << 20;
            if (s.read_scratch || t.dst_offset > limit || t.bytes > limit - t.dst_offset) return nullptr;
            ranks[t.dst_rank].scratch.bytes = std::max(ranks[t.dst_rank].scratch.bytes, t.dst_offset + t.bytes);
        }
        copies.push_back({{t.src_rank, t.src_offset, s.read_scratch}, {t.dst_rank, t.dst_offset, s.write_scratch}, t.bytes});
    }
    auto plan = std::make_unique<ggml_next_group::plain_frame>();
    const auto t0 = std::chrono::steady_clock::now();
    const auto err = ggml_next_group::compile(ranks, copies, *plan);
    if (err != cudaSuccess) {
        return nullptr;
    }
    const double prep_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return plan.release();
}

static bool ggml_backend_cuda_run_layout(void * opaque) {
    if (!opaque) return false;
    auto * plan = static_cast<ggml_next_group::plain_frame *>(opaque);
    ggml_next_group::short_group stats;
    const bool ok = ggml_next_group::execute_compiled(*plan, &stats) == cudaSuccess;
    return ok;
}

static void ggml_backend_cuda_release_layout(void * opaque) {
    delete static_cast<ggml_next_group::plain_frame *>(opaque);
}

static bool ggml_backend_cuda_set_scratch(
        void * opaque, ggml_backend_buffer_t const * bufs, size_t count) {
    if (!opaque) return false;
    auto * plan = static_cast<ggml_next_group::plain_frame *>(opaque);
    if (count != plan->devices.size()) return false;
    plan->ext_scratch.assign(count, {nullptr, 0});
    if (!bufs) return true;
    for (size_t i = 0; i < count; ++i) {
        auto b = bufs[i];
        if (!b || !ggml_backend_buft_is_cuda(b->buft) || !b->size) continue;
        auto * ctx = static_cast<ggml_backend_cuda_buffer_context *>(b->context);
        if (!ctx || ctx->device != plan->devices[i]) continue;
        auto * ptr = static_cast<unsigned char *>(ggml_backend_cuda_buffer_get_base(b));
        if (ptr) {
            const auto a = reinterpret_cast<uintptr_t>(plan->arenas[i].base);
            const auto x = reinterpret_cast<uintptr_t>(ptr);
            if (x >= a ? x - a < plan->arenas[i].bytes : a - x < b->size) return false;
            plan->ext_scratch[i] = {ptr, b->size};
        }
    }
    return true;
}

static bool ggml_backend_cuda_weights_packed(const ggml_tensor * tensor) {
    return tensor && tensor->buffer && ggml_backend_cuda_is_storage(tensor->buffer) &&
           !tensor->view_src && !(tensor->flags & GGML_TENSOR_FLAG_EXPERT) &&
           ggml_backend_buffer_get_usage(tensor->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
           (ggml_cuda_q8_skinny_is_repacked(tensor) || ggml_cuda_q4k_skinny_is_repacked(tensor));
}

static bool ggml_backend_cuda_unpack_weights(ggml_tensor * tensor, ggml_backend_buffer_t ext_buf) {
    if (!tensor) {
        if (!ext_buf || !ggml_backend_buft_is_cuda(ext_buf->buft)) return true;
        const auto * ectx = static_cast<const ggml_backend_cuda_buffer_context *>(ext_buf->context);
        if (!ectx) return true;
        int original = 0;
        if (cudaGetDevice(&original) != cudaSuccess) return false;
        bool ok = cudaSetDevice(ggml_cuda_get_physical_device(ectx->device)) == cudaSuccess &&
                  cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess;
        if (cudaSetDevice(original) != cudaSuccess) ok = false;
        return ok;
    }
    if (!tensor->buffer || !tensor->data || tensor->view_src) return true;
    const bool is_q8  = ggml_cuda_q8_skinny_is_repacked(tensor);
    const bool is_q4k = ggml_cuda_q4k_skinny_is_repacked(tensor);
    if (!is_q8 && !is_q4k) return true;
    if (!ggml_backend_buft_is_cuda(tensor->buffer->buft)) return false;
    const auto * ctx = static_cast<const ggml_backend_cuda_buffer_context *>(tensor->buffer->context);
    void * ext_ptr = nullptr;
    size_t ext_bytes = 0;
    if (ext_buf && ggml_backend_buft_is_cuda(ext_buf->buft)) {
        const auto * ectx = static_cast<const ggml_backend_cuda_buffer_context *>(ext_buf->context);
        if (ectx && ectx->device == ctx->device) {
            ext_ptr = ggml_backend_cuda_buffer_get_base(ext_buf);
            ext_bytes = ext_buf->size;
        }
    }
    int original = 0;
    if (cudaGetDevice(&original) != cudaSuccess) return false;
    bool ok = cudaSetDevice(ggml_cuda_get_physical_device(ctx->device)) == cudaSuccess;
    if (ok) {
        const bool sync = (ext_ptr == nullptr);
        ok = is_q8 ? ggml_cuda_q8_skinny_unpack_inplace(tensor, ext_ptr, ext_bytes, sync)
                   : ggml_cuda_q4k_skinny_unpack_inplace(tensor, ext_ptr, ext_bytes, sync);
    }
    if (cudaSetDevice(original) != cudaSuccess) ok = false;
    return ok;
}

static bool ggml_backend_cuda_pack_weights(ggml_tensor * tensor, ggml_backend_buffer_t ext_buf) {
    if (!tensor) {
        if (!ext_buf || !ggml_backend_buft_is_cuda(ext_buf->buft)) return true;
        const auto * ectx = static_cast<const ggml_backend_cuda_buffer_context *>(ext_buf->context);
        if (!ectx) return true;
        int original = 0;
        if (cudaGetDevice(&original) != cudaSuccess) return false;
        bool ok = cudaSetDevice(ggml_cuda_get_physical_device(ectx->device)) == cudaSuccess &&
                  cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess;
        if (cudaSetDevice(original) != cudaSuccess) ok = false;
        return ok;
    }
    if (!tensor->buffer || !tensor->data || tensor->view_src) return true;
    if (ggml_cuda_q8_skinny_is_repacked(tensor) || ggml_cuda_q4k_skinny_is_repacked(tensor)) return true;
    if (!ggml_backend_buft_is_cuda(tensor->buffer->buft)) return false;
    const auto * ctx = static_cast<const ggml_backend_cuda_buffer_context *>(tensor->buffer->context);
    void * ext_ptr = nullptr;
    size_t ext_bytes = 0;
    if (ext_buf && ggml_backend_buft_is_cuda(ext_buf->buft)) {
        const auto * ectx = static_cast<const ggml_backend_cuda_buffer_context *>(ext_buf->context);
        if (ectx && ectx->device == ctx->device) {
            ext_ptr = ggml_backend_cuda_buffer_get_base(ext_buf);
            ext_bytes = ext_buf->size;
        }
    }
    if (!ext_ptr || !ext_bytes) return false;
    int original = 0;
    if (cudaGetDevice(&original) != cudaSuccess) return false;
    bool ok = cudaSetDevice(ggml_cuda_get_physical_device(ctx->device)) == cudaSuccess;
    if (ok) {
        const bool can_q8  = ggml_cuda_q8_skinny_can_repack(tensor);
        const bool can_q4k = ggml_cuda_q4k_skinny_can_repack(tensor);
        if (can_q8 || can_q4k) {
            ok = can_q8 ? ggml_cuda_q8_skinny_repack_ext(tensor, ext_ptr, ext_bytes, false)
                        : ggml_cuda_q4k_skinny_repack_ext(tensor, ext_ptr, ext_bytes, false);
        }
    }
    if (cudaSetDevice(original) != cudaSuccess) ok = false;
    return ok;
}

static bool ggml_backend_cuda_convert_layout(
        ggml_tensor * const * tensors, size_t n_tensors,
        ggml_backend_buffer_t ext_buf, bool local_view, bool require_repack,
        size_t * changed_out, ggml_tensor ** unpacked_out, size_t * unpacked_n_out) {
    if (changed_out) *changed_out = 0;
    if (unpacked_n_out) *unpacked_n_out = 0;
    if (!n_tensors) return true;
    if (!tensors || !ext_buf || !ggml_backend_buft_is_cuda(ext_buf->buft)) return false;
    const auto * ectx = static_cast<const ggml_backend_cuda_buffer_context *>(ext_buf->context);
    void * ext_ptr = ggml_backend_cuda_buffer_get_base(ext_buf);
    const size_t ext_bytes = ext_buf->size;
    if (!ectx || !ext_ptr || !ext_bytes) return false;

    int original = 0;
    if (cudaGetDevice(&original) != cudaSuccess) return false;
    const int dev = ggml_cuda_get_physical_device(ectx->device);
    bool ok = cudaSetDevice(dev) == cudaSuccess;
    size_t changed = 0;
    size_t unpacked_n = 0;
    for (size_t i = 0; ok && i < n_tensors; ++i) {
        ggml_tensor * tensor = tensors[i];
        if (!tensor || !tensor->buffer || !tensor->data || tensor->view_src) continue;
        if (!ggml_backend_buft_is_cuda(tensor->buffer->buft)) { ok = false; break; }
        const auto * tctx = static_cast<const ggml_backend_cuda_buffer_context *>(tensor->buffer->context);
        if (!tctx || tctx->device != ectx->device) { ok = false; break; }
        if (local_view) {
            const bool is_q8  = ggml_cuda_q8_skinny_is_repacked(tensor);
            const bool is_q4k = ggml_cuda_q4k_skinny_is_repacked(tensor);
            if (!is_q8 && !is_q4k) continue;
            ok = is_q8 ? ggml_cuda_q8_skinny_unpack_inplace(tensor, ext_ptr, ext_bytes, false, cudaStreamPerThread)
                       : ggml_cuda_q4k_skinny_unpack_inplace(tensor, ext_ptr, ext_bytes, false, cudaStreamPerThread);
            if (!ok || ggml_cuda_q8_skinny_is_repacked(tensor) || ggml_cuda_q4k_skinny_is_repacked(tensor)) {
                ok = false;
                break;
            }
            if (unpacked_out) unpacked_out[unpacked_n] = tensor;
            ++unpacked_n;
            ++changed;
        } else {
            if (ggml_cuda_q8_skinny_is_repacked(tensor) || ggml_cuda_q4k_skinny_is_repacked(tensor)) {
                ++changed;
                continue;
            }
            const bool can_q8  = ggml_cuda_q8_skinny_can_repack(tensor);
            const bool can_q4k = ggml_cuda_q4k_skinny_can_repack(tensor);
            if (can_q8 || can_q4k) {
                ok = can_q8 ? ggml_cuda_q8_skinny_repack_ext(tensor, ext_ptr, ext_bytes, false, cudaStreamPerThread)
                            : ggml_cuda_q4k_skinny_repack_ext(tensor, ext_ptr, ext_bytes, false, cudaStreamPerThread);
            }
            const bool now_packed = ggml_cuda_q8_skinny_is_repacked(tensor) || ggml_cuda_q4k_skinny_is_repacked(tensor);
            if (!ok || (require_repack && !now_packed)) {
                ok = false;
                break;
            }
            if (now_packed) ++changed;
        }
    }
    if (cudaSetDevice(original) != cudaSuccess) ok = false;
    if (changed_out) *changed_out = changed;
    if (unpacked_n_out) *unpacked_n_out = unpacked_n;
    return ok;
}

static bool ggml_backend_cuda_apply_layout(
        ggml_backend_buffer_t const * owners, const size_t * rank_rows, size_t count,
        const ggml_rebind::full_range * transfers, size_t n_transfers) {
    if (!owners || !rank_rows || !count || (!transfers && n_transfers)) return false;
    std::vector<ggml_next_group::rank> ranks;
    ranks.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const auto b = owners[i];
        if (!b || !ggml_backend_buft_is_cuda(b->buft) || rank_rows[i] > INT_MAX) return false;
        auto * ctx = static_cast<ggml_backend_cuda_buffer_context *>(b->context);
        auto * ptr = static_cast<unsigned char *>(ggml_backend_cuda_buffer_get_base(b));
        ranks.push_back({ctx->device, static_cast<int>(rank_rows[i]), {ptr, b->size}, {nullptr, 0}});
    }
    std::vector<ggml_next_group::copy> copies;
    copies.reserve(n_transfers);
    std::vector<size_t> scratch_bytes(count, 0);
    for (size_t i = 0; i < n_transfers; ++i) {
        const auto & s = transfers[i];
        const auto & t = s.copy;
        if (t.src_rank >= count || t.dst_rank >= count || !t.bytes) return false;
        if (s.write_scratch) {
            constexpr size_t limit = size_t(128) << 20;
            if (s.read_scratch || t.dst_offset > limit || t.bytes > limit - t.dst_offset) return false;
            scratch_bytes[t.dst_rank] = std::max(scratch_bytes[t.dst_rank], t.dst_offset + t.bytes);
        }
        copies.push_back({{t.src_rank, t.src_offset, s.read_scratch}, {t.dst_rank, t.dst_offset, s.write_scratch}, t.bytes});
    }
    int original;
    if (cudaGetDevice(&original) != cudaSuccess) return false;
    bool ok = true;
    for (size_t i = 0; i < count && ok; ++i) {
        if (!scratch_bytes[i]) continue;
        void * ptr = nullptr;
        ok = cudaSetDevice(ranks[i].device) == cudaSuccess && cudaMalloc(&ptr, scratch_bytes[i]) == cudaSuccess;
        if (ok) ranks[i].scratch = {static_cast<unsigned char *>(ptr), scratch_bytes[i]};
    }
    ggml_next_group::short_group stats;
    if (ok) {
        ok = ggml_next_group::execute(ranks, copies, &stats) == cudaSuccess;
    }
    for (const auto & r : ranks) {
        if (!r.scratch.base) continue;
        if (cudaSetDevice(r.device) != cudaSuccess || cudaFree(r.scratch.base) != cudaSuccess) ok = false;
    }
    if (cudaSetDevice(original) != cudaSuccess) ok = false;
    return ok;
}

static ggml_backend_buffer_t ggml_backend_cuda_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    ggml_cuda_set_device(buft_ctx->device);

    ggml_cuda_reserve_region & shared_workspace = g_cuda_reserve[buft_ctx->device];
    if (shared_workspace.armed && shared_workspace.base != nullptr && size > 0 && size <= shared_workspace.size) {
        ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(buft_ctx->device, shared_workspace.base, true);

        return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
    }
    if (shared_workspace.armed && shared_workspace.base != nullptr && size > shared_workspace.size) {

        GGML_LOG_WARN("%s: device %d: the reserve region (%.2f MiB) does not fit this allocation"
                " (%.2f MiB): it is %.2f MiB short, so the allocation falls back to a real cudaMalloc\n",
            __func__, buft_ctx->device, shared_workspace.size / 1024.0 / 1024.0, size / 1024.0 / 1024.0,
            (size - shared_workspace.size) / 1024.0 / 1024.0);
    }

    size_t free_before = 0;
    size_t total       = 0;
    if (cudaMemGetInfo(&free_before, &total) != cudaSuccess) {
        (void) cudaGetLastError();
        free_before = 0;
        total       = 0;
    }

    void * dev_ptr;
    cudaError_t err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB on device %d: cudaMalloc failed: %s (%.2f MiB free of %.2f MiB)\n",
            __func__, size / 1024.0 / 1024.0, buft_ctx->device, cudaGetErrorString(err),
            free_before / 1024.0 / 1024.0, total / 1024.0 / 1024.0);
        return nullptr;
    }
    GGML_LOG_DEBUG("%s: device %d: cudaMalloc %.2f MiB, free %.2f -> %.2f MiB of %.2f MiB\n",
        __func__, buft_ctx->device, size / 1024.0 / 1024.0,
        free_before / 1024.0 / 1024.0, (free_before - size) / 1024.0 / 1024.0, total / 1024.0 / 1024.0);

    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(buft_ctx->device, dev_ptr);

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

static size_t ggml_backend_cuda_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_cuda_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *) buft->context;

    size_t size = tensor->op == GGML_OP_FLASH_ATTN_EXT
        ? ggml_cuda_flash_attn_ext_get_alloc_size(buft_ctx->device, tensor)
        : ggml_nbytes(tensor);
    int64_t ne0 = tensor->ne[0];

    const bool qsa_pool_rows = tensor->op == GGML_OP_QSA_SELECT && ggml_get_op_params_i32(tensor, 3) == 1;
    if (tensor->op == GGML_OP_SEQ_GATHER || qsa_pool_rows) {

        const int axis = qsa_pool_rows ? 1 : ggml_get_op_params_i32(tensor, 0);
        GGML_ASSERT(axis >= 0 && axis < GGML_MAX_DIMS);
        int64_t token_stride = 1;
        for (int i = 0; i < GGML_MAX_DIMS; i++) {
            if (i != axis) {
                token_stride *= tensor->ne[i];
            }
        }
        size += (size_t) token_stride * (size_t) (GGML_CUDA_MAX_DEVICES - 1) * ggml_type_size(tensor->type);
    }

    // [TAG_ALLOC_SIZE_EXPAND]
    if (ggml_is_quantized(tensor->type)) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            GGML_ASSERT(tensor->nb[0] == ggml_element_size(tensor));
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return size;
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_cuda_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_cuda_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_cuda_buffer_type_get_alignment,
    /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size      = */ ggml_backend_cuda_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_cuda_buffer_types[GGML_CUDA_MAX_DEVICES];

    static bool ggml_backend_cuda_buffer_type_initialized = false;

    if (!ggml_backend_cuda_buffer_type_initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_cuda_buffer_types[i] = {
                /* .iface    = */ ggml_backend_cuda_buffer_type_interface,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ new ggml_backend_cuda_buffer_type_context{i, GGML_CUDA_NAME + std::to_string(i)},
            };
        }
        ggml_backend_cuda_buffer_type_initialized = true;
    }

    return &ggml_backend_cuda_buffer_types[device];
}

// Communication context for multi-GPU AllReduce during tensor parallelism.
//
// Created once per meta backend instance.  Resources for the selected mode
// (NCCL communicators or the internal AllReduce pipeline) are initialised
// eagerly during comm_init so any init failure surfaces at startup rather
// than mid-run.
struct ggml_backend_cuda_comm_context {
    using try_allreduce_fn = bool(*)(ggml_backend_cuda_comm_context *, struct ggml_tensor **, bool exact);

    std::vector<ggml_backend_t> backends;
    std::vector<int>            dev_ids;

    // Set by the init chain (comm_init_{nccl, internal, none}) to one of
    // try_allreduce_{nccl, internal, butterfly}.  nccl needs `comms`,

    // failures return false; the meta backend's generic implementation then
    // handles that call.
    try_allreduce_fn            try_allreduce = nullptr;

    ggml_cuda_ar_pipeline *     ar_pipeline = nullptr;
    ggml_cuda_ar_push *         ar_push     = nullptr;

#ifdef GGML_USE_NCCL
    std::vector<ncclComm_t>     comms;
#endif // GGML_USE_NCCL

    ~ggml_backend_cuda_comm_context() {
#ifdef GGML_USE_NCCL
        for (ncclComm_t comm : comms) {
            NCCL_CHECK(ncclCommDestroy(comm));
        }
#endif // GGML_USE_NCCL
        ggml_cuda_ar_pipeline_free(ar_pipeline);
        ggml_cuda_ar_push_free(ar_push);
    }
};

#ifdef GGML_USE_NCCL

// For small tensors, simply reduce them as FP32.
// The following heuristic for how "small" a tensor should be is based on RTX 4090s connected via 16x PCIe 4.0.

static bool ggml_backend_cuda_comm_allreduce_nccl_use_fp32(
        const ggml_backend_cuda_comm_context * comm_ctx, const struct ggml_tensor * tensor, bool exact) {
    const int64_t ne         = ggml_nelements(tensor);
    const size_t  n_backends = comm_ctx->backends.size();
    return exact || (n_backends <= 2 && ne < 32768) || (n_backends == 3 && ne < 131072) || (n_backends >= 4 && ne < 262144);
}

// AllReduce via NCCL. Reduces as FP32 for small tensors and BF16 for large

static bool ggml_backend_cuda_comm_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors, bool exact) {
    const int64_t ne = ggml_nelements(tensors[0]);
    // FIXME the input of llm_graph_context::build_in_out_ids can produce a tensor with 0 elements if n_outputs == 0
    // This then causes a crash in this function
    if (ne == 0) {
        return true;
    }

    const size_t n_backends = comm_ctx->backends.size();

    for (size_t i = 0; i < n_backends; ++i) {
        GGML_ASSERT(tensors[i] != nullptr);
        GGML_ASSERT(ggml_nelements(tensors[i]) == ne);
        GGML_ASSERT(ggml_is_contiguously_allocated(tensors[i]));
    }

    if (ggml_backend_cuda_comm_allreduce_nccl_use_fp32(comm_ctx, tensors[0], exact)) {
        for (size_t i = 0; i < n_backends; ++i) {
            if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
                ggml_cuda_set_device(cuda_ctx->device);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, ggml_nbytes(tensors[i]), cuda_ctx->stream()));
            }
        }
        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            NCCL_CHECK(ncclAllReduce(tensors[i]->data, tensors[i]->data, ne, ncclFloat, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());
        return true;
    }

    // For large tensors it's faster to compress them to BF16 for the reduction:
    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
    to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);

    ggml_cuda_pool_alloc<nv_bfloat16> tmp[GGML_CUDA_MAX_DEVICES];
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        tmp[i].pool = &cuda_ctx->pool();
        tmp[i].alloc(ne);

        ggml_cuda_set_device(cuda_ctx->device);
        if (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
            to_bf16(tensors[i]->data, tmp[i].get(), ne, cuda_ctx->stream());
        } else {
            CUDA_CHECK(cudaMemsetAsync(tmp[i].get(), 0, ne * sizeof(nv_bfloat16), cuda_ctx->stream()));
        }
        CUDA_CHECK(cudaGetLastError());
    }

    NCCL_CHECK(ncclGroupStart());
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        NCCL_CHECK(ncclAllReduce(tmp[i].get(), tmp[i].get(), ne, ncclBfloat16, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
    }
    NCCL_CHECK(ncclGroupEnd());

    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;

        ggml_cuda_set_device(cuda_ctx->device);
        to_fp32(tmp[i].get(), (float *) tensors[i]->data, ne, cuda_ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    }

    return true;
}

static bool ggml_backend_cuda_comm_allreduce_nccl_rank(
        ggml_backend_cuda_comm_context * comm_ctx, size_t rank, struct ggml_tensor * tensor, bool exact) {
    GGML_ASSERT(rank < comm_ctx->backends.size());
    GGML_ASSERT(tensor != nullptr);
    GGML_ASSERT(tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguously_allocated(tensor));

    const int64_t ne = ggml_nelements(tensor);

    if (ne == 0) {
        return true;
    }

    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[rank]->context;
    ggml_cuda_set_device(cuda_ctx->device);

    if (ggml_backend_cuda_comm_allreduce_nccl_use_fp32(comm_ctx, tensor, exact)) {
        if ((tensor->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            CUDA_CHECK(cudaMemsetAsync(tensor->data, 0, ggml_nbytes(tensor), cuda_ctx->stream()));
        }
        NCCL_CHECK(ncclAllReduce(tensor->data, tensor->data, ne, ncclFloat, ncclSum, comm_ctx->comms[rank], cuda_ctx->stream()));
        return true;
    }

    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
    to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);

    ggml_cuda_pool_alloc<nv_bfloat16> tmp;
    tmp.pool = &cuda_ctx->pool();
    tmp.alloc(ne);

    if (tensor->flags & GGML_TENSOR_FLAG_COMPUTE) {
        to_bf16(tensor->data, tmp.get(), ne, cuda_ctx->stream());
    } else {
        CUDA_CHECK(cudaMemsetAsync(tmp.get(), 0, ne * sizeof(nv_bfloat16), cuda_ctx->stream()));
    }
    CUDA_CHECK(cudaGetLastError());

    NCCL_CHECK(ncclAllReduce(tmp.get(), tmp.get(), ne, ncclBfloat16, ncclSum, comm_ctx->comms[rank], cuda_ctx->stream()));

    to_fp32(tmp.get(), (float *) tensor->data, ne, cuda_ctx->stream());
    CUDA_CHECK(cudaGetLastError());

    return true;
}
#endif // GGML_USE_NCCL

// ---------------------------------------------------------------------------

#ifdef GGML_USE_NCCL
static int64_t ggml_cuda_comm_token_inner(const struct ggml_tensor * t, int axis) {
    int64_t inner = 1;
    for (int i = 0; i < axis; i++) {
        inner *= t->ne[i];
    }
    return inner;
}

static int64_t ggml_cuda_comm_token_outer(const struct ggml_tensor * t, int axis) {
    int64_t outer = 1;
    for (int i = axis + 1; i < GGML_MAX_DIMS; i++) {
        outer *= t->ne[i];
    }
    return outer;
}

static bool ggml_backend_cuda_comm_reduce_scatter_rank(
        void * comm_ctx_v, size_t rank, struct ggml_tensor * src_full, struct ggml_tensor * dst_slice,
        int axis, int64_t col_off) {
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    GGML_ASSERT(comm_ctx != nullptr);
    GGML_ASSERT(rank < comm_ctx->backends.size());
    GGML_ASSERT(src_full != nullptr && dst_slice != nullptr);
    GGML_ASSERT(src_full->type == GGML_TYPE_F32 && dst_slice->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguously_allocated(src_full) && ggml_is_contiguously_allocated(dst_slice));
    GGML_ASSERT(axis >= 0 && axis < GGML_MAX_DIMS);

    const size_t n = comm_ctx->backends.size();
    GGML_ASSERT(!comm_ctx->comms.empty());

    const int64_t T  = src_full->ne[axis];
    const int64_t Tp = (T + (int64_t) n - 1) / (int64_t) n;

    int64_t t0 = 0;
    int64_t T_rank = 0;
    ggml_seq_token_share(T, (int64_t) n, (int64_t) rank, &t0, &T_rank);
    GGML_ASSERT(col_off == t0);
    GGML_ASSERT(dst_slice->ne[axis] == T_rank);

    const int64_t D = ggml_cuda_comm_token_inner(src_full, axis) * ggml_cuda_comm_token_outer(src_full, axis);
    GGML_ASSERT((int64_t) D * T == ggml_nelements(src_full));
    GGML_ASSERT((int64_t) D * T_rank == ggml_nelements(dst_slice));

    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[rank]->context;
    ggml_cuda_set_device(cuda_ctx->device);
    cudaStream_t stream = cuda_ctx->stream();

    const int64_t n_pad_cols = (int64_t) Tp * (int64_t) n - T;
    GGML_ASSERT(n_pad_cols >= 0);

    if (ggml_backend_meta_pipeline_mode()) {
        const size_t send_count = (size_t) D * Tp * n;
        const size_t recv_count = (size_t) D * Tp;
        const size_t valid_in = (size_t) D * T;
        const size_t valid_out = (size_t) D * T_rank;
        ggml_cuda_pool_alloc<float> send(cuda_ctx->pool(), send_count);
        ggml_cuda_pool_alloc<float> recv(cuda_ctx->pool(), recv_count);
        if (src_full->flags & GGML_TENSOR_FLAG_COMPUTE) {
            CUDA_CHECK(cudaMemcpyAsync(send.get(), src_full->data, valid_in * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            if (send_count > valid_in) {
                CUDA_CHECK(cudaMemsetAsync(send.get() + valid_in, 0, (send_count - valid_in) * sizeof(float), stream));
            }
        } else {
            CUDA_CHECK(cudaMemsetAsync(send.get(), 0, send_count * sizeof(float), stream));
        }
        NCCL_CHECK(ncclReduceScatter(send.get(), recv.get(), recv_count, ncclFloat, ncclSum, comm_ctx->comms[rank], stream));
        ggml_cuda_expert_comm_done(cuda_ctx->device, stream);
        CUDA_CHECK(cudaMemcpyAsync(dst_slice->data, recv.get(), valid_out * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        return true;
    }

    ggml_cuda_pool_alloc<nv_bfloat16> tmp_in;
    tmp_in.pool = &cuda_ctx->pool();
    tmp_in.alloc((size_t) D * (size_t) Tp * n);

    ggml_cuda_pool_alloc<nv_bfloat16> tmp_out;
    tmp_out.pool = &cuda_ctx->pool();
    tmp_out.alloc((size_t) D * (size_t) Tp);

    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
    to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);

    if (src_full->flags & GGML_TENSOR_FLAG_COMPUTE) {
        to_bf16(src_full->data, tmp_in.get(), (int64_t) D * T, stream);
    } else {

        CUDA_CHECK(cudaMemsetAsync(tmp_in.get(), 0, (size_t) D * T * sizeof(nv_bfloat16), stream));
    }
    if (n_pad_cols > 0) {
        CUDA_CHECK(cudaMemsetAsync(tmp_in.get() + (size_t) D * T, 0,
            (size_t) D * n_pad_cols * sizeof(nv_bfloat16), stream));
    }
    CUDA_CHECK(cudaGetLastError());

    NCCL_CHECK(ncclReduceScatter(tmp_in.get(), tmp_out.get(), (size_t) D * Tp,
        ncclBfloat16, ncclSum, comm_ctx->comms[rank], stream));

    ggml_cuda_expert_comm_done(cuda_ctx->device, stream);

    to_fp32(tmp_out.get(), (float *) dst_slice->data, (int64_t) D * T_rank, stream);
    CUDA_CHECK(cudaGetLastError());

    return true;
}

static bool ggml_backend_cuda_comm_allgather_rank(
        void * comm_ctx_v, size_t rank, struct ggml_tensor * src_slice, struct ggml_tensor * dst_full,
        int axis, int64_t col_off) {
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    GGML_ASSERT(comm_ctx != nullptr);
    GGML_ASSERT(rank < comm_ctx->backends.size());
    GGML_ASSERT(src_slice != nullptr && dst_full != nullptr);
    GGML_ASSERT(ggml_is_contiguously_allocated(src_slice) && ggml_is_contiguously_allocated(dst_full));
    GGML_ASSERT(axis >= 0 && axis < GGML_MAX_DIMS);

    const size_t n = comm_ctx->backends.size();
    GGML_ASSERT(!comm_ctx->comms.empty());

    const int64_t T  = dst_full->ne[axis];
    const int64_t Tp = (T + (int64_t) n - 1) / (int64_t) n;

    int64_t t0 = 0;
    int64_t T_rank = 0;
    ggml_seq_token_share(T, (int64_t) n, (int64_t) rank, &t0, &T_rank);
    GGML_ASSERT(col_off == t0);
    GGML_ASSERT(src_slice->ne[axis] == T_rank);

    const int64_t D = ggml_cuda_comm_token_inner(dst_full, axis) * ggml_cuda_comm_token_outer(dst_full, axis);
    GGML_ASSERT((int64_t) D * T == ggml_nelements(dst_full));
    GGML_ASSERT((int64_t) D * T_rank == ggml_nelements(src_slice));

    ncclDataType_t dtype = ncclFloat;
    switch (dst_full->type) {
        case GGML_TYPE_F16: dtype = ncclHalf;    break;
        case GGML_TYPE_F32: dtype = ncclFloat;   break;
        case GGML_TYPE_I32: dtype = ncclInt32;   break;
        default: GGML_ABORT("unsupported all-gather wire type");
    }
    const size_t ts = ggml_type_size(dst_full->type);

    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[rank]->context;
    ggml_cuda_set_device(cuda_ctx->device);
    cudaStream_t stream = cuda_ctx->stream();

    GGML_ASSERT(dst_full->view_src == nullptr);
    {
        const size_t buf_off = (size_t) dst_full->data - (size_t) ggml_backend_buffer_get_base(dst_full->buffer);
        const size_t buf_size = ggml_backend_buffer_get_size(dst_full->buffer);
        GGML_ASSERT(buf_size >= buf_off + (size_t) D * (size_t) Tp * n * ts);
    }

    ggml_cuda_pool_alloc<uint8_t> tmp_in;
    uint8_t * sendbuff = (uint8_t *) src_slice->data;
    if (T_rank != Tp || src_slice->type != dst_full->type) {
        tmp_in.pool = &cuda_ctx->pool();
        tmp_in.alloc((size_t) D * (size_t) Tp * ts);
        sendbuff = tmp_in.get();

        if (src_slice->type == dst_full->type) {
            CUDA_CHECK(cudaMemcpyAsync(sendbuff, src_slice->data,
                (size_t) D * (size_t) T_rank * ts, cudaMemcpyDeviceToDevice, stream));
        } else {
            GGML_ASSERT(src_slice->type == GGML_TYPE_F32 && dst_full->type == GGML_TYPE_F16);
            to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(GGML_TYPE_F32);
            to_fp16(src_slice->data, (half *) sendbuff, (int64_t) D * T_rank, stream);
            CUDA_CHECK(cudaGetLastError());
        }
        if (Tp > T_rank) {
            CUDA_CHECK(cudaMemsetAsync(sendbuff + (size_t) D * (size_t) T_rank * ts, 0,
                (size_t) D * (size_t) (Tp - T_rank) * ts, stream));
        }
    }

    GGML_ASSERT((size_t) dst_full->data + (size_t) D * (size_t) Tp * n * ts <= (size_t) sendbuff ||
                (size_t) sendbuff + (size_t) D * (size_t) Tp * ts <= (size_t) dst_full->data);

    NCCL_CHECK(ncclAllGather(sendbuff, dst_full->data, (size_t) D * Tp,
        dtype, comm_ctx->comms[rank], stream));

    ggml_cuda_expert_comm_done(cuda_ctx->device, stream);

    return true;
}
#endif // GGML_USE_NCCL

static bool ggml_backend_cuda_comm_reduce_scatter_rank_can(
        void * comm_ctx_v, struct ggml_tensor ** srcs, struct ggml_tensor ** dsts, int axis) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    const size_t n = comm_ctx->backends.size();
    if (n < 2 || axis < 0 || axis >= GGML_MAX_DIMS) {
        return false;
    }
#ifdef GGML_USE_NCCL
    if (comm_ctx->comms.empty()) {
        return false;
    }
    const int64_t T = srcs[0] != nullptr ? srcs[0]->ne[axis] : -1;
    if (T <= 0) {
        return false;
    }
    int64_t sum = 0;
    for (size_t i = 0; i < n; ++i) {
        if (srcs[i] == nullptr || dsts[i] == nullptr) {
            return false;
        }
        if (srcs[i]->type != GGML_TYPE_F32 || dsts[i]->type != GGML_TYPE_F32 ||
            !ggml_is_contiguously_allocated(srcs[i]) || !ggml_is_contiguously_allocated(dsts[i]) ||
            srcs[i]->ne[axis] != T) {
            return false;
        }
        int64_t t0 = 0;
        int64_t T_i = 0;
        ggml_seq_token_share(T, (int64_t) n, (int64_t) i, &t0, &T_i);
        if (dsts[i]->ne[axis] != T_i) {
            return false;
        }
        sum += T_i;
    }
    return sum == T;
#else
    GGML_UNUSED(srcs);
    GGML_UNUSED(dsts);
    GGML_UNUSED(axis);
    return false;
#endif // GGML_USE_NCCL
}

static bool ggml_backend_cuda_comm_allgather_rank_can(
        void * comm_ctx_v, struct ggml_tensor ** srcs, struct ggml_tensor ** dsts, int axis) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    const size_t n = comm_ctx->backends.size();
    if (n < 2 || axis < 0 || axis >= GGML_MAX_DIMS) {
        return false;
    }
#ifdef GGML_USE_NCCL
    if (comm_ctx->comms.empty()) {
        return false;
    }
    const ggml_type dt = dsts[0] != nullptr ? dsts[0]->type : GGML_TYPE_COUNT;
    if (dt != GGML_TYPE_F16 && dt != GGML_TYPE_F32 && dt != GGML_TYPE_I32) {
        return false;
    }
    const int64_t T = dsts[0] != nullptr ? dsts[0]->ne[axis] : -1;
    if (T <= 0) {
        return false;
    }
    int64_t sum = 0;
    for (size_t i = 0; i < n; ++i) {
        if (srcs[i] == nullptr || dsts[i] == nullptr) {
            return false;
        }
        if (dsts[i]->type != dt || !ggml_is_contiguously_allocated(srcs[i]) ||
            !ggml_is_contiguously_allocated(dsts[i]) || dsts[i]->ne[axis] != T) {
            return false;
        }
        if (srcs[i]->type != dt && !(srcs[i]->type == GGML_TYPE_F32 && dt == GGML_TYPE_F16)) {
            return false;
        }
        int64_t t0 = 0;
        int64_t T_i = 0;
        ggml_seq_token_share(T, (int64_t) n, (int64_t) i, &t0, &T_i);
        if (srcs[i]->ne[axis] != T_i) {
            return false;
        }
        sum += T_i;
    }
    return sum == T;
#else
    GGML_UNUSED(srcs);
    GGML_UNUSED(dsts);
    GGML_UNUSED(axis);
    return false;
#endif // GGML_USE_NCCL
}

#ifndef GGML_USE_NCCL
static bool ggml_backend_cuda_comm_reduce_scatter_rank(
        void *, size_t, struct ggml_tensor *, struct ggml_tensor *, int, int64_t) {
    GGML_ABORT("reduce-scatter needs NCCL");
    return false;
}
static bool ggml_backend_cuda_comm_allgather_rank(
        void *, size_t, struct ggml_tensor *, struct ggml_tensor *, int, int64_t) {
    GGML_ABORT("all-gather needs NCCL");
    return false;
}
#endif  

static bool ggml_backend_cuda_comm_allgather_rank_available(void * comm_ctx_v) {
#ifdef GGML_USE_NCCL
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    return !comm_ctx->comms.empty();
#else
    GGML_UNUSED(comm_ctx_v);
    return false;
#endif  
}

// Run the internal AR pipeline.  Returns false on unsupported / failed input
// -- the caller decides whether to abort (env-forced) or fall back silently.

static bool ggml_backend_cuda_comm_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors, bool exact) {
    GGML_ASSERT(comm_ctx->ar_pipeline != nullptr);

    const size_t n_backends = comm_ctx->backends.size();
    GGML_ASSERT(n_backends == 2);
    GGML_ASSERT(tensors[0] != nullptr);

    const int64_t   ne   = ggml_nelements(tensors[0]);
    const ggml_type type = tensors[0]->type;

    if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) {
        GGML_LOG_DEBUG("%s: internal unsupported: type=%d\n", __func__, (int) type);
        return false;
    }

    if (ne == 0) {
        return true;
    }

    for (size_t i = 0; i < n_backends; ++i) {
        if (tensors[i] == nullptr) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] is null\n", __func__, i);
            return false;
        }
        if (ggml_nelements(tensors[i]) != ne || tensors[i]->type != type) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] ne=%" PRId64 " type=%d expected ne=%" PRId64 " type=%d\n",
                           __func__, i, ggml_nelements(tensors[i]), (int) tensors[i]->type, ne, (int) type);
            return false;
        }
        if (!ggml_is_contiguously_allocated(tensors[i])) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] is not contiguously allocated: ne=%" PRId64 " nbytes=%zu packed=%zu type=%d\n",
                           __func__, i, ne, ggml_nbytes(tensors[i]),
                           (size_t) ne * ggml_type_size(type) / ggml_blck_size(type), (int) type);
            return false;
        }
        if (((uintptr_t) tensors[i]->data & 0xF) != 0) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] data pointer is not 16-byte aligned: %p type=%d ne=%" PRId64 "\n",
                           __func__, i, tensors[i]->data, (int) type, ne);
            return false;
        }
    }

    return ggml_cuda_ar_allreduce(comm_ctx->ar_pipeline, comm_ctx->backends.data(), tensors, exact);
}

// ---------------------------------------------------------------------------
// Per-call dispatch -- three variants, one per backend.  Each is set as
// comm_ctx->try_allreduce by the matching init step.  Per-call failure
// returns false; the meta backend's generic implementation handles that call.
// ---------------------------------------------------------------------------

#ifdef GGML_USE_NCCL
static bool ggml_backend_cuda_comm_try_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors, bool exact) {
    return ggml_backend_cuda_comm_allreduce_nccl(comm_ctx, tensors, exact);
}
#endif  

static bool ggml_backend_cuda_comm_try_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors, bool exact) {
    return ggml_backend_cuda_comm_allreduce_internal(comm_ctx, tensors, exact);
}

static bool ggml_backend_cuda_comm_try_allreduce_butterfly(
        ggml_backend_cuda_comm_context *, struct ggml_tensor **, bool) {
    return false;
}

static void ggml_backend_cuda_comm_free(void * comm_ctx_v) {
    if (comm_ctx_v == nullptr) {
        return;
    }
    delete static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
}

// ---------------------------------------------------------------------------
// Init -- chained nccl -> internal -> none.  Each step tries to bring up its
// resource; on failure it warns and recurses into the next step.

static void ggml_backend_cuda_comm_init_none(ggml_backend_cuda_comm_context * ret) {
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_butterfly;
}

static void ggml_backend_cuda_comm_init_internal(ggml_backend_cuda_comm_context * ret) {
    ret->ar_pipeline = ggml_cuda_ar_pipeline_init(ret->dev_ids.data(), ret->dev_ids.size());
    if (ret->ar_pipeline) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_internal;
        return;
    }

    // Clear sticky CUDA error from the failed init.
    (void) cudaGetLastError();
    GGML_LOG_WARN("internal AllReduce init failed (n_devices != 2?); "
                  "falling back to meta-backend butterfly\n");
    ggml_backend_cuda_comm_init_none(ret);
}

static void ggml_backend_cuda_comm_init_nccl(ggml_backend_cuda_comm_context * ret) {
#ifdef GGML_USE_NCCL
    // Disabling NCCL path when CUDA virtual devices are in use since NCCL requires one distinct physical GPU per rank.
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (info.device_count > info.physical_device_count) {
        GGML_LOG_WARN("NCCL disabled: virtual devices in use; "
                      "falling back to internal AllReduce\n");
        ggml_backend_cuda_comm_init_internal(ret);
        return;
    }

    const size_t n = ret->dev_ids.size();
    ret->comms.resize(n);
#if defined(__powerpc64__)

    setenv("NCCL_P2P_LEVEL", "SYS", 0);
#endif
    ncclResult_t rc = ncclCommInitAll(ret->comms.data(), (int) n, ret->dev_ids.data());
    if (rc == ncclSuccess) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;
        return;
    }

    ret->comms.clear();
    GGML_LOG_WARN("NCCL init failed (%s); falling back to internal AllReduce\n",
                  ncclGetErrorString(rc));
#else  
#ifndef GGML_USE_HIP
    GGML_LOG_WARN("NCCL not compiled in; falling back to internal AllReduce.  "
                  "Recompile with -DGGML_CUDA_NCCL=ON for best multi-GPU performance.\n");
#endif // !GGML_USE_HIP
#endif  

    ggml_backend_cuda_comm_init_internal(ret);
}

static std::atomic<int64_t> ggml_cuda_comm_device_bytes[GGML_CUDA_MAX_DEVICES];

// Top-level init.  Picks one of the three init paths based on
// GGML_CUDA_ALLREDUCE (or the platform default) and lets the chain handle
// any fallback.  Unrecognised env values warn and fall through to the
// platform default.
static void * ggml_backend_cuda_comm_init(ggml_backend_t * backends, size_t n_backends) {
    for (size_t i = 0; i < n_backends; i++) {
        if (!ggml_backend_is_cuda(backends[i])) {
            return nullptr;
        }
    }

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.assign(backends, backends + n_backends);
    ret->dev_ids.reserve(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        ret->dev_ids.push_back(static_cast<ggml_backend_cuda_context *>(backends[i]->context)->device);
    }

    std::vector<size_t> free_before(n_backends, 0);
    for (size_t i = 0; i < n_backends; i++) {
        size_t total = 0;
        ggml_cuda_set_device(ret->dev_ids[i]);
        CUDA_CHECK(cudaMemGetInfo(&free_before[i], &total));
    }

    const char * env = getenv("GGML_CUDA_ALLREDUCE");
    if (!env) {
        // Platform default: Linux uses NCCL, otherwise (generally Windows) internal
#if defined(__linux__)
        ggml_backend_cuda_comm_init_nccl(ret);
#else
        ggml_backend_cuda_comm_init_internal(ret);
#endif // defined(__linux__)
    } else {
        std::string env_str(env);
        if (env_str == "nccl") {
            ggml_backend_cuda_comm_init_nccl(ret);
        } else if (env_str == "internal") {
            ggml_backend_cuda_comm_init_internal(ret);
        } else if (env_str == "none") {
            ggml_backend_cuda_comm_init_none(ret);
        } else {
            GGML_LOG_WARN("unknown GGML_CUDA_ALLREDUCE value: %s\n", env);
            ggml_backend_cuda_comm_init_none(ret);
        }
    }

    if (env == nullptr || std::string(env) != "none") {
        ret->ar_push = ggml_cuda_ar_push_init(ret->dev_ids.data(), ret->dev_ids.size());
    }

    for (size_t i = 0; i < n_backends; i++) {
        size_t free_after = 0;
        size_t total = 0;
        ggml_cuda_set_device(ret->dev_ids[i]);
        CUDA_CHECK(cudaMemGetInfo(&free_after, &total));
        const int64_t taken = (int64_t) free_before[i] - (int64_t) free_after;
        ggml_cuda_comm_device_bytes[ret->dev_ids[i]] += taken;
        GGML_LOG_DEBUG("%s: device %d: communication context takes %.2f MiB of device memory\n",
            __func__, ret->dev_ids[i], taken/1024.0/1024.0);
    }

    return ret;
}

static void ggml_backend_cuda_comm_connect(void * comm_ctx_v, int64_t ne_allreduce, int64_t ne_reduce_scatter) {
    if (comm_ctx_v == nullptr || ne_reduce_scatter <= 0) {

        return;
    }
#ifdef GGML_USE_NCCL
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    if (comm_ctx->comms.empty()) {

        return;
    }
    const size_t n = comm_ctx->backends.size();
    GGML_ASSERT(ne_allreduce > 0);

    const int64_t rs_recv = (ne_reduce_scatter + (int64_t) n - 1) / (int64_t) n;
    const int64_t rs_send = rs_recv * (int64_t) n;
    const bool exact = ggml_backend_meta_pipeline_mode();
    const size_t wire_size = exact ? sizeof(float) : sizeof(nv_bfloat16);
    const ncclDataType_t wire_type = exact ? ncclFloat : ncclBfloat16;
    const size_t bytes = (size_t) std::max(ne_allreduce, rs_send + rs_recv) * wire_size;

    const auto sync_all = [&]() {
        for (size_t i = 0; i < n; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            ggml_cuda_set_device(cuda_ctx->device);
            CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
        }
    };

    std::vector<void *> bufs(n, nullptr);
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        ggml_cuda_set_device(cuda_ctx->device);
        CUDA_CHECK(cudaMalloc(&bufs[i], bytes));
        CUDA_CHECK(cudaMemsetAsync(bufs[i], 0, bytes, cuda_ctx->stream()));
    }

    NCCL_CHECK(ncclGroupStart());
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        NCCL_CHECK(ncclAllReduce(bufs[i], bufs[i], (size_t) ne_allreduce, wire_type, ncclSum,
            comm_ctx->comms[i], cuda_ctx->stream()));
    }
    NCCL_CHECK(ncclGroupEnd());
    sync_all();

    std::vector<size_t> free_before(n, 0);
    for (size_t i = 0; i < n; ++i) {
        ggml_cuda_set_device(comm_ctx->dev_ids[i]);
        size_t total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_before[i], &total));
    }

    NCCL_CHECK(ncclGroupStart());
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        char * send = (char *) bufs[i];
        NCCL_CHECK(ncclReduceScatter(send, send + rs_send * wire_size, (size_t) rs_recv, wire_type, ncclSum,
            comm_ctx->comms[i], cuda_ctx->stream()));
    }
    NCCL_CHECK(ncclGroupEnd());
    sync_all();

    for (size_t i = 0; i < n; ++i) {
        ggml_cuda_set_device(comm_ctx->dev_ids[i]);
        size_t free_after = 0;
        size_t total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_after, &total));
        const int64_t taken = (int64_t) free_before[i] - (int64_t) free_after;
        ggml_cuda_comm_device_bytes[comm_ctx->dev_ids[i]] += taken;
        GGML_LOG_DEBUG("%s: device %d: the reduce-scatter (%lld elements) connects %.2f MiB of device memory beyond the all-reduce (%lld elements)\n",
            __func__, comm_ctx->dev_ids[i], (long long) ne_reduce_scatter, taken/1024.0/1024.0, (long long) ne_allreduce);
        CUDA_CHECK(cudaFree(bufs[i]));
    }
#else
    GGML_UNUSED(ne_allreduce);
#endif  
}

// Top-level dispatch -- calls the function pointer chosen by comm_init.
// Returns false to let the meta-backend's butterfly run.
static bool ggml_backend_cuda_comm_allreduce_tensor_impl(
        void * comm_ctx_v, struct ggml_tensor ** tensors, bool exact) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    if (comm_ctx->ar_push != nullptr &&
        ggml_cuda_ar_push_allreduce(comm_ctx->ar_push, comm_ctx->backends.data(), tensors, exact)) {
        return true;
    }
    return comm_ctx->try_allreduce(comm_ctx, tensors, exact);
}

static bool ggml_backend_cuda_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_tensor_impl(comm_ctx_v, tensors, false);
}

static bool ggml_backend_cuda_comm_allreduce_tensor_exact(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_tensor_impl(comm_ctx_v, tensors, true);
}

static bool ggml_backend_cuda_comm_ar_pair_can(void * opaque, ggml_tensor ** a, ggml_tensor ** b) {
    auto * ctx = static_cast<ggml_backend_cuda_comm_context *>(opaque);
    for (size_t j = 0; j < ctx->backends.size(); ++j) {
        if (!ggml_cuda_ar_push_pair_can(ctx->ar_push, a[j], b[j]) ||
                ggml_nbytes(a[j]) != ggml_nbytes(a[0]) || ggml_nbytes(b[j]) != ggml_nbytes(b[0])) {
            return false;
        }
    }
    return true;
}

static bool ggml_backend_cuda_comm_ar_pair_rank(void * opaque, size_t rank, ggml_tensor * a, ggml_tensor * b) {
    auto * ctx = static_cast<ggml_backend_cuda_comm_context *>(opaque);
    return ggml_cuda_ar_push_pair_rank(ctx->ar_push, ctx->backends[rank], rank, a, b);
}

static bool ggml_backend_cuda_comm_allreduce_rank_can(
        void * comm_ctx_v, struct ggml_tensor ** tensors, bool exact) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    const size_t n = comm_ctx->backends.size();

    size_t n_empty = 0;
    size_t n_push  = 0;
    for (size_t i = 0; i < n; ++i) {
        if (tensors[i] == nullptr) {
            return false;
        }
        if (ggml_nelements(tensors[i]) == 0) {

            n_empty++;
        } else if (comm_ctx->ar_push != nullptr && ggml_cuda_ar_push_can(comm_ctx->ar_push, tensors[i], exact)) {
            n_push++;
        }
    }
    if (n_empty == n || n_push == n) {
        return true;
    }
    if (n_empty != 0 || n_push != 0) {
        return false;
    }
#ifdef GGML_USE_NCCL
    if (comm_ctx->comms.empty()) {
        return false;
    }
    for (size_t i = 0; i < n; ++i) {
        if (tensors[i]->type != GGML_TYPE_F32 || !ggml_is_contiguously_allocated(tensors[i]) ||
            ggml_nelements(tensors[i]) != ggml_nelements(tensors[0])) {
            return false;
        }
    }
    return true;
#else
    GGML_UNUSED(exact);
    return false;
#endif  
}

static bool ggml_backend_cuda_comm_allreduce_rank_capturable(
        void * comm_ctx_v, struct ggml_tensor ** tensors, bool exact) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    for (size_t i = 0; i < comm_ctx->backends.size(); ++i) {
        if (tensors[i] == nullptr) {
            return false;
        }
        if (ggml_nelements(tensors[i]) != 0 &&
            (comm_ctx->ar_push == nullptr || !ggml_cuda_ar_push_can(comm_ctx->ar_push, tensors[i], exact))) {
            return false;
        }
    }
    return true;
}

static bool ggml_backend_cuda_comm_allreduce_rank(
        void * comm_ctx_v, size_t rank, struct ggml_tensor * tensor, bool exact) {
    GGML_ASSERT(comm_ctx_v != nullptr);
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    GGML_ASSERT(rank < comm_ctx->backends.size());

    if (tensor != nullptr && ggml_nelements(tensor) == 0) {

        return true;
    }
    if (comm_ctx->ar_push != nullptr && ggml_cuda_ar_push_can(comm_ctx->ar_push, tensor, exact)) {
        return ggml_cuda_ar_push_allreduce_rank(comm_ctx->ar_push, comm_ctx->backends[rank], rank, tensor, exact);
    }
#ifdef GGML_USE_NCCL
    if (!comm_ctx->comms.empty() && tensor != nullptr && tensor->type == GGML_TYPE_F32 &&
        ggml_is_contiguously_allocated(tensor)) {
        return ggml_backend_cuda_comm_allreduce_nccl_rank(comm_ctx, rank, tensor, exact);
    }
#endif  

    GGML_ABORT("per-rank AllReduce not supported for this tensor");
    return false;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static bool ggml_backend_cuda_set_assist(ggml_backend_t backend, const ggml_backend_meta_assist_rank * desc) {
    if (backend == nullptr || !GGML_CUDA_SM70_D256_COMPILED) {

        return false;
    }
    GGML_ASSERT(ggml_backend_is_cuda(backend));
    if (desc != nullptr) {
        if (desc->role != 0 && desc->role != 1) {
            return false;
        }
        if (desc->q_len < GGML_BACKEND_META_ASSIST_MIN_Q || desc->kv_view < GGML_BACKEND_META_ASSIST_MIN_KV) {
            return false;
        }
    }
    ggml_backend_cuda_context * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    cuda_ctx->assist = desc;
    return true;
}

static bool ggml_backend_cuda_assist_run(ggml_backend_t backend, const ggml_backend_meta_assist_rank * desc) {
    if (backend == nullptr || desc == nullptr) {
        return false;
    }
    GGML_ASSERT(ggml_backend_is_cuda(backend));
    if (desc->role == 0) {
        return true;
    }
    if constexpr (GGML_CUDA_SM70_D256_COMPILED) {
        return ggml_cuda_sm70_d256_assist_run(backend, desc);
    } else {
        return false;
    }
}

static size_t ggml_backend_cuda_assist_workspace_size(int q_pad, int heads_q) {
    if constexpr (GGML_CUDA_SM70_D256_COMPILED) {
        return ggml_cuda_sm70_d256_assist_workspace_size(q_pad, heads_q);
    } else {
        return 0;
    }
}

static bool ggml_backend_cuda_assist_scratch_layout(const ggml_tensor * dst, ggml_backend_meta_assist_scratch * layout) {
    if constexpr (GGML_CUDA_SM70_D256_COMPILED) {
        return ggml_cuda_sm70_d256_assist_scratch_layout(dst, layout);
    } else {
        return false;
    }
}

static int ggml_backend_cuda_get_device_ordinal(ggml_backend_t backend) {
    GGML_ASSERT(backend != nullptr);
    GGML_ASSERT(ggml_backend_is_cuda(backend));
    return static_cast<ggml_backend_cuda_context *>(backend->context)->device;
}
#endif  

// host buffer type

static const char * ggml_backend_cuda_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_CUDA_NAME "_Host";

    GGML_UNUSED(buft);
}

static bool ggml_backend_buft_is_cuda_host(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
}

static std::mutex g_cuda_host_pool_mutex;
static std::map<int, int64_t> g_cuda_host_pool_bytes[GGML_CUDA_HOST_POOL_COUNT];

static const char * const ggml_cuda_host_pool_names[GGML_CUDA_HOST_POOL_COUNT] = {
    "expert store host complement",
    "mapped host buffer",
    "pinned host buffers",
};

void ggml_cuda_host_pool_add(int pool, int node, size_t size) {
    if (pool < 0 || pool >= GGML_CUDA_HOST_POOL_COUNT || size == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_cuda_host_pool_mutex);
    g_cuda_host_pool_bytes[pool][node] += (int64_t) size;
}

void ggml_cuda_host_pool_sub(int pool, int node, size_t size) {
    if (pool < 0 || pool >= GGML_CUDA_HOST_POOL_COUNT || size == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_cuda_host_pool_mutex);
    const auto it = g_cuda_host_pool_bytes[pool].find(node);
    if (it == g_cuda_host_pool_bytes[pool].end()) {
        return;
    }
    it->second -= (int64_t) size;
    if (it->second <= 0) {
        g_cuda_host_pool_bytes[pool].erase(it);
    }
}

std::string ggml_cuda_host_pool_report(void) {
    std::lock_guard<std::mutex> lock(g_cuda_host_pool_mutex);

    std::map<int, int64_t> node_total;
    int64_t unplaced = 0;
    for (int p = 0; p < GGML_CUDA_HOST_POOL_COUNT; p++) {
        for (const auto & kv : g_cuda_host_pool_bytes[p]) {
            if (kv.first < 0) {
                unplaced += kv.second;
                continue;
            }
            node_total[kv.first] += kv.second;
        }
    }

    std::string out = "host resident pools per NUMA node:";
    int64_t total = 0;
    for (const auto & kv : node_total) {
        if (kv.second <= 0) {
            continue;
        }
        total += kv.second;
        out += " node " + std::to_string(kv.first) + ": " + std::to_string(kv.second/1024/1024) + " MiB (";
        bool first = true;
        for (int p = 0; p < GGML_CUDA_HOST_POOL_COUNT; p++) {
            const auto it = g_cuda_host_pool_bytes[p].find(kv.first);
            if (it == g_cuda_host_pool_bytes[p].end() || it->second <= 0) {
                continue;
            }
            out += (first ? "" : ", ") + std::string(ggml_cuda_host_pool_names[p]) + " " +
                std::to_string(it->second/1024/1024) + " MiB";
            first = false;
        }
        out += ")";
    }
    out += ", total " + std::to_string(total/1024/1024) + " MiB";
    if (unplaced > 0) {
        out += ", without a NUMA placement " + std::to_string(unplaced/1024/1024) + " MiB";
    }
    return out;
}

static int ggml_backend_cuda_host_resident_pools(char * buf, size_t buf_size) {
    const std::string report = ggml_cuda_host_pool_report();
    if (buf == nullptr || buf_size == 0) {
        return (int) report.size();
    }
    const size_t n = report.size() < buf_size - 1 ? report.size() : buf_size - 1;
    memcpy(buf, report.c_str(), n);
    buf[n] = '\0';
    return (int) report.size();
}

static void ggml_backend_cuda_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_cuda_host_pool_sub(GGML_CUDA_HOST_POOL_PINNED, ggml_cuda_numa_pinned_host_node(), buffer->size);
    CUDA_CHECK(cudaFreeHost(buffer->context));
}

static void * ggml_cuda_host_malloc(size_t size) {
    if (ggml_cuda_pinned_memory_disabled()) {
        return nullptr;
    }

    void * ptr = nullptr;
    cudaError_t err = cudaMallocHost((void **) &ptr, size);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_DEBUG("%s: failed to allocate %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }

    return ptr;
}

static ggml_backend_buffer_t ggml_backend_cuda_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {

    const int node = ggml_cuda_numa_pinned_host_node();
    void * ptr = node >= 0 ? ggml_cuda_numa_host_alloc(0, size, node) : ggml_cuda_host_malloc(size);

    if (ptr == nullptr) {
        // fallback to cpu buffer
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_cuda_host_buffer_free_buffer;

    ggml_cuda_host_pool_add(GGML_CUDA_HOST_POOL_PINNED, node, size);

    return buffer;
}

ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type() {
    static struct ggml_backend_buffer_type ggml_backend_cuda_buffer_type_host = {
        /* .iface    = */ {
            /* .get_name            = */ ggml_backend_cuda_host_buffer_type_name,
            /* .alloc_buffer        = */ ggml_backend_cuda_host_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
            /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size      = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), 0),
        /* .context  = */ nullptr,
    };

    return &ggml_backend_cuda_buffer_type_host;
}

//static bool ggml_backend_buffer_is_cuda_host(ggml_backend_buffer_t buffer) {
//    return buffer->buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
//}

#if defined(__linux__) && !defined(GGML_USE_MUSA)
static int node_index(int device) {
    char bdf[32] = {};
    const int physical = ggml_cuda_get_physical_device(device);
    if (cudaDeviceGetPCIBusId(bdf, sizeof(bdf), physical) != cudaSuccess) {
        (void) cudaGetLastError();
        return -1;
    }
    for (char * p = bdf; *p != '\0'; p++) {

        if (*p >= 'A' && *p <= 'Z') {
            *p = (char) (*p - 'A' + 'a');
        }
    }

    char path[160];
    snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/numa_node", bdf);

    FILE * file = fopen(path, "r");
    if (!file) return -1;
    int node = -1;
    const bool ok = fscanf(file, "%d", &node) == 1;
    fclose(file);
    return ok ? node : -1;
}

#endif

#if !defined(GGML_USE_MUSA) && defined(GGML_CUDA_MAPPED_NUMA)

static const std::vector<int> & ggml_cuda_online_numa_nodes() {
    static const std::vector<int> nodes = []() {
        std::vector<int> ret;

        FILE * f = fopen("/sys/devices/system/node/online", "r");
        if (f == nullptr) {
            return ret;
        }

        char buf[256] = {};
        if (fgets(buf, sizeof(buf), f) != nullptr) {
            for (char * tok = strtok(buf, ",\n"); tok != nullptr; tok = strtok(nullptr, ",\n")) {
                int first = -1;
                int last  = -1;
                if (sscanf(tok, "%d-%d", &first, &last) == 2) {
                    for (int n = first; n <= last && n - first < 1024; n++) {
                        ret.push_back(n);
                    }
                } else if (sscanf(tok, "%d", &first) == 1) {
                    ret.push_back(first);
                }
            }
        }
        fclose(f);
        return ret;
    }();
    return nodes;
}

static bool ggml_cuda_numa_node_is_host(int node, const char ** reason) {
    char path[128];
    snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/cpulist", node);

    FILE * f = fopen(path, "r");
    if (f == nullptr) {
        *reason = "no cpulist file";
        return false;
    }

    char buf[256] = {};
    const bool has_cpu = fgets(buf, sizeof(buf), f) != nullptr && strspn(buf, " \t\r\n") < strlen(buf);
    fclose(f);
    if (!has_cpu) {
        *reason = "empty cpulist (device memory node)";
        return false;
    }

    snprintf(path, sizeof(path), "/sys/devices/system/node/node%d", node);
    DIR * dir = opendir(path);
    if (dir != nullptr) {
        bool has_cpu_links = false;
        while (const struct dirent * entry = readdir(dir)) {
            if (strncmp(entry->d_name, "cpu", 3) == 0 && entry->d_name[3] >= '0' && entry->d_name[3] <= '9') {
                has_cpu_links = true;
                break;
            }
        }
        closedir(dir);
        if (!has_cpu_links) {
            *reason = "no cpu<n> links (device memory node)";
            return false;
        }
    }

    snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/meminfo", node);
    if (access(path, R_OK) != 0) {
        *reason = "meminfo not readable";
        return false;
    }

    *reason = nullptr;
    return true;
}

static int64_t ggml_cuda_numa_zone_high_bytes(int node) {
    FILE * f = fopen("/proc/zoneinfo", "r");
    if (f == nullptr) {
        return -1;
    }

    const long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) {
        fclose(f);
        return -1;
    }

    std::map<std::string, unsigned long> high;
    int         cur_node = -1;
    std::string cur_zone;

    char line[256] = {};
    while (fgets(line, sizeof(line), f) != nullptr) {
        const char * p = line;
        while (*p == ' ' || *p == '\t') {
            ++p;
        }
        if (strncmp(p, "Node ", 5) == 0) {
            int  n    = -1;
            char zone[64] = {};
            if (sscanf(p, "Node %d, zone %63s", &n, zone) == 2) {
                cur_node = n;
                cur_zone = zone;
            }
            continue;
        }
        if (strncmp(p, "high", 4) != 0 || (p[4] != ' ' && p[4] != '\t')) {
            continue;
        }
        char * end = nullptr;
        const unsigned long pages = strtoul(p + 4, &end, 10);
        if (end == p + 4) {
            continue;
        }
        while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') {
            ++end;
        }
        if (*end != '\0') {
            continue;
        }
        if (cur_node != node) {
            continue;
        }
        auto it = high.find(cur_zone);
        if (it == high.end() || it->second < pages) {
            high[cur_zone] = pages;
        }
    }
    fclose(f);

    unsigned long total = 0;
    for (const auto & kv : high) {
        total += kv.second;
    }

    return (int64_t) total * (int64_t) page_size;
}

struct ggml_cuda_numa_mem {
    int64_t total = -1;
    int64_t avail = -1;
    int64_t file  = -1;
    int64_t high  = -1;
};

static ggml_cuda_numa_mem ggml_cuda_numa_mem_read(int node) {
    ggml_cuda_numa_mem mem;

    char path[128];
    snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/meminfo", node);

    FILE * f = fopen(path, "r");
    if (f == nullptr) {
        return mem;
    }

    int64_t total_kb         = -1;
    int64_t free_kb          = -1;
    int64_t active_file_kb   = 0;
    int64_t inactive_file_kb = 0;
    char line[256] = {};
    while (fgets(line, sizeof(line), f) != nullptr) {
        long long kb = 0;
        if (sscanf(line, "Node %*d MemTotal: %lld kB", &kb) == 1) {
            total_kb = (int64_t) kb;
        } else if (sscanf(line, "Node %*d MemFree: %lld kB", &kb) == 1) {
            free_kb = (int64_t) kb;
        } else if (sscanf(line, "Node %*d Active(file): %lld kB", &kb) == 1) {
            active_file_kb = (int64_t) kb;
        } else if (sscanf(line, "Node %*d Inactive(file): %lld kB", &kb) == 1) {
            inactive_file_kb = (int64_t) kb;
        }
    }
    fclose(f);

    if (total_kb < 0 || free_kb < 0) {
        return mem;
    }

    mem.total = total_kb * 1024;
    mem.file  = (active_file_kb + inactive_file_kb) * 1024;

    const int64_t high = ggml_cuda_numa_zone_high_bytes(node);
    mem.high = high > 0 ? high : 0;

    const int64_t free_and_file = (free_kb + active_file_kb + inactive_file_kb) * 1024;
    mem.avail = free_and_file > mem.high ? free_and_file - mem.high : 0;

    return mem;
}

static int ggml_cuda_numa_max_node() {
    FILE * f = fopen("/sys/devices/system/node/possible", "r");
    if (f == nullptr) {
        return 1023;
    }

    int max_node = -1;
    char buf[256] = {};
    if (fgets(buf, sizeof(buf), f) != nullptr) {
        for (char * tok = strtok(buf, ",\n"); tok != nullptr; tok = strtok(nullptr, ",\n")) {
            int first = -1;
            int last  = -1;
            if (sscanf(tok, "%d-%d", &first, &last) == 2) {
                max_node = std::max(max_node, last);
            } else if (sscanf(tok, "%d", &first) == 1) {
                max_node = std::max(max_node, first);
            }
        }
    }
    fclose(f);

    return max_node >= 0 ? max_node : 1023;
}

static unsigned long ggml_cuda_nodemask_one(int node, std::vector<unsigned long> & nodemask) {
    const int bits = 8 * (int) sizeof(unsigned long);
    const int max_node = ggml_cuda_numa_max_node();

    nodemask.assign(max_node/bits + 2, 0);
    nodemask[node/bits] |= 1ul << (node % bits);
    return (unsigned long) nodemask.size() * bits + 1;
}

struct ggml_cuda_mempolicy_saved {
    int mode = MPOL_DEFAULT;
    std::vector<unsigned long> nodemask;
    bool valid = false;
};

static bool ggml_cuda_mempolicy_save(ggml_cuda_mempolicy_saved & saved) {

    const int bits = 8 * (int) sizeof(unsigned long);
    saved.nodemask.assign(ggml_cuda_numa_max_node()/bits + 2, 0);
    const unsigned long maxnode = (unsigned long) saved.nodemask.size() * bits + 1;

    if (syscall(SYS_get_mempolicy, &saved.mode, saved.nodemask.data(), maxnode, (void *) nullptr, 0) != 0) {
        GGML_LOG_WARN("%s: failed to read the current memory policy: %s\n", __func__, strerror(errno));
        return false;
    }
    saved.valid = true;
    return true;
}

static bool ggml_cuda_numa_node_allowed(int node) {
    const int bits = 8 * (int) sizeof(unsigned long);
    std::vector<unsigned long> nodemask(ggml_cuda_numa_max_node()/bits + 2, 0);
    const unsigned long maxnode = (unsigned long) nodemask.size() * bits + 1;

    int mode = MPOL_DEFAULT;
    if (syscall(SYS_get_mempolicy, &mode, nodemask.data(), maxnode, (void *) nullptr, 0) != 0) {
        return true;
    }
    if (mode != MPOL_BIND && mode != MPOL_INTERLEAVE) {

        return true;
    }
    if (node < 0 || (size_t) (node/bits) >= nodemask.size()) {
        return false;
    }
    return (nodemask[node/bits] >> (node % bits)) & 1ul;
}

static void ggml_cuda_mempolicy_restore(const ggml_cuda_mempolicy_saved & saved) {
    if (!saved.valid) {
        return;
    }

    const bool plain = saved.mode == MPOL_DEFAULT;
    const int bits = 8 * (int) sizeof(unsigned long);
    const unsigned long maxnode = plain ? 0 : (unsigned long) saved.nodemask.size() * bits + 1;
    if (syscall(SYS_set_mempolicy, saved.mode, plain ? (const unsigned long *) nullptr : saved.nodemask.data(), maxnode) != 0) {
        GGML_LOG_WARN("%s: failed to restore the saved memory policy (mode %d): %s\n",
                      __func__, saved.mode, strerror(errno));
    }
}

static bool ggml_cuda_set_mempolicy_node(int node, ggml_cuda_mempolicy_saved & saved) {
    if (!ggml_cuda_mempolicy_save(saved)) {
        return false;
    }

    std::vector<unsigned long> nodemask;
    const unsigned long maxnode = ggml_cuda_nodemask_one(node, nodemask);

    if (syscall(SYS_set_mempolicy, MPOL_BIND, nodemask.data(), maxnode) != 0) {
        GGML_LOG_WARN("%s: failed to bind the memory policy to NUMA node %d (maxnode %lu): %s\n",
                      __func__, node, maxnode, strerror(errno));
        saved.valid = false;
        return false;
    }
    return true;
}

static void ggml_cuda_mapped_buffer_verify_numa(void * ptr, size_t size, int node,
        size_t * sampled, size_t * on_node) {
    *sampled = 0;
    *on_node = 0;
#if defined(SYS_move_pages)
    const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    const size_t n_pages = size / page;
    if (n_pages == 0) {
        return;
    }

    const size_t n_samples = std::min<size_t>(n_pages, 16);
    std::vector<void *> pages(n_samples);
    std::vector<int>    status(n_samples, -1);
    for (size_t i = 0; i < n_samples; i++) {
        pages[i] = (char *) ptr + (n_pages/n_samples)*i*page;
    }

    if (syscall(SYS_move_pages, 0, n_samples, pages.data(), nullptr, status.data(), 0) != 0) {
        GGML_LOG_WARN("%s: failed to query the NUMA node of %.2f MiB of host memory: %s\n",
                      __func__, size / 1024.0 / 1024.0, strerror(errno));
        return;
    }

    size_t hits = 0;
    for (size_t i = 0; i < n_samples; i++) {
        hits += status[i] == node;
    }
    *sampled = n_samples;
    *on_node = hits;
    if (hits == n_samples) {
        GGML_LOG_DEBUG("%s: verified %.2f MiB of host memory on NUMA node %d (%zu/%zu sampled pages)\n",
                      __func__, size / 1024.0 / 1024.0, node, hits, n_samples);
    } else {
        GGML_LOG_WARN("%s: %.2f MiB of host memory is only partly on NUMA node %d (%zu/%zu sampled pages)\n",
                      __func__, size / 1024.0 / 1024.0, node, hits, n_samples);
    }
#else
    GGML_UNUSED(ptr);
    GGML_UNUSED(size);
    GGML_UNUSED(node);
#endif
}

static bool ggml_cuda_numa_node_cpuset(int node, cpu_set_t & set) {
    CPU_ZERO(&set);
    if (node < 0) {
        return false;
    }
    char path[128];
    snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/cpulist", node);
    FILE * f = fopen(path, "r");
    if (f == nullptr) {
        return false;
    }
    char buf[1024] = {};
    if (fgets(buf, sizeof(buf), f) != nullptr) {
        for (char * tok = strtok(buf, ",\n"); tok != nullptr; tok = strtok(nullptr, ",\n")) {
            int first = -1;
            int last  = -1;
            if (sscanf(tok, "%d-%d", &first, &last) == 2) {
                for (int c = std::max(first, 0); c <= last && c < CPU_SETSIZE; c++) {
                    CPU_SET(c, &set);
                }
            } else if (sscanf(tok, "%d", &first) == 1 && first >= 0 && first < CPU_SETSIZE) {
                CPU_SET(first, &set);
            }
        }
    }
    fclose(f);
    return CPU_COUNT(&set) > 0;
}

static thread_local cpu_set_t ggml_cuda_numa_bind_saved;
static thread_local bool      ggml_cuda_numa_bind_active = false;

bool ggml_cuda_numa_bind_cpus(int node) {
    if (ggml_cuda_numa_bind_active) {
        return false;
    }
    cpu_set_t set;
    if (!ggml_cuda_numa_node_cpuset(node, set)) {
        return false;
    }
    int err = pthread_getaffinity_np(pthread_self(), sizeof(cpu_set_t), &ggml_cuda_numa_bind_saved);
    if (err != 0) {
        GGML_LOG_WARN("%s: cannot read the CPU affinity of the thread: %s\n", __func__, strerror(err));
        return false;
    }
    err = pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &set);
    if (err != 0) {
        GGML_LOG_WARN("%s: cannot bind the thread to the CPUs of NUMA node %d: %s\n", __func__, node, strerror(err));
        return false;
    }
    ggml_cuda_numa_bind_active = true;
    return true;
}

void ggml_cuda_numa_unbind_cpus(void) {
    if (!ggml_cuda_numa_bind_active) {
        return;
    }
    ggml_cuda_numa_bind_active = false;
    const int err = pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &ggml_cuda_numa_bind_saved);
    if (err != 0) {
        GGML_LOG_WARN("%s: cannot restore the CPU affinity of the thread: %s\n", __func__, strerror(err));
    }
}

static void * ggml_cuda_numa_host_alloc_on_node(int device, size_t size, int node, bool * bound) {
    *bound = false;
    void *      ptr    = nullptr;
    cudaError_t err    = cudaSuccess;
    bool        policy = false;
    if (node >= 0) {
        std::thread([&]() {
            const bool cpus = ggml_cuda_numa_bind_cpus(node);
            ggml_cuda_set_device(device);
            ggml_cuda_mempolicy_saved saved_policy;
            policy = ggml_cuda_set_mempolicy_node(node, saved_policy);
            err = cudaHostAlloc(&ptr, size, cudaHostAllocMapped | cudaHostAllocPortable);
            ggml_cuda_mempolicy_restore(saved_policy);
            if (cpus) {
                ggml_cuda_numa_unbind_cpus();
            }
        }).join();
    } else {
        err = cudaHostAlloc(&ptr, size, cudaHostAllocMapped | cudaHostAllocPortable);
    }
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB of mapped host memory on NUMA node %d: cudaHostAlloc failed: %s\n",
                       __func__, size / 1024.0 / 1024.0, node, cudaGetErrorString(err));
        return nullptr;
    }
    *bound = policy;
    return ptr;
}

static void ggml_cuda_numa_fill_on_node(void * ptr, size_t size, int node, int value) {
    std::thread([&]() {
        const bool cpus = ggml_cuda_numa_bind_cpus(node);
        memset(ptr, value, size);
        if (cpus) {
            ggml_cuda_numa_unbind_cpus();
        }
    }).join();
}

#define GGML_CUDA_MAPPED_PROBE_SIZE  (128ull << 20)
#define GGML_CUDA_MAPPED_PROBE_REPS  3
#define GGML_CUDA_MAPPED_NUMA_MARGIN (4ull << 30)

#define GGML_CUDA_MAPPED_NUMA_MARGIN_PHYS_MIN  (2ull << 30)
#define GGML_CUDA_MAPPED_NUMA_MARGIN_PHYS_PCT  4

#define GGML_CUDA_MAPPED_NUMA_MARGIN_PROC (4ull << 30)

#define GGML_CUDA_MAPPED_NUMA_TENSOR_TOLERANCE (1ull << 20)

static __global__ void ggml_cuda_mapped_probe_read_kernel(const uint4 * __restrict__ src, size_t n_vec, unsigned int * __restrict__ sink) {
    const size_t tid    = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.x  * blockDim.x;

    unsigned int acc = 0;
    for (size_t i = tid; i < n_vec; i += stride) {
        const uint4 v = src[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }

    __shared__ unsigned int sdata[256];
    sdata[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) {
            sdata[threadIdx.x] ^= sdata[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicXor(sink, sdata[0]);
    }
}

struct ggml_cuda_numa_probe_buf {
    void * host = nullptr;
    void * dev  = nullptr;
};

struct ggml_cuda_numa_probe_dev {
    cudaStream_t  stream   = nullptr;
    cudaEvent_t   ev_start = nullptr;
    cudaEvent_t   ev_stop  = nullptr;
    unsigned int * sink     = nullptr;
};

struct ggml_cuda_numa_fixed {
    bool    valid     = false;
    bool    segmented = false;

    int     node_w    = -1;
    int     node_p    = -1;
    int64_t w = 0;
    int64_t p = 0;
};

struct ggml_cuda_mapped_numa_state {
    bool probed = false;

    std::vector<int>     nodes;
    std::vector<int64_t> cap;
    std::vector<int64_t> cap_phys;

    std::vector<int64_t> free_bytes;

    std::vector<int64_t> file_bytes;

    std::vector<int64_t> high_bytes;

    std::vector<int>     topo;
    std::vector<int>     phys_of;

    std::vector<std::vector<ggml_cuda_numa_probe_buf>> probe;
    std::vector<ggml_cuda_numa_probe_dev> probe_dev;
    std::vector<std::vector<double>> t_ms;

    std::vector<int> t_ms_dev;

    ggml_cuda_numa_plan::committed plan;
    double                       plan_ms        = 0.0;
    double                       plan_ms_fast   = 0.0;
    double                       plan_ms_local  = 0.0;
    bool                         plan_have_local = false;

    std::vector<size_t> placed;

    std::vector<size_t> placed_node;
    std::vector<std::vector<size_t>> placed_dev_node;

    ggml_cuda_numa_fixed fixed;

    bool ple_host_read = false;

    std::vector<std::vector<ggml_cuda_numa_plan::segment_entry>> seg;
    std::vector<size_t>    seg_index;
    std::vector<std::vector<int64_t>> seg_left;

    std::vector<int>    arena_node;
    std::vector<size_t> verify_pages;
    std::vector<size_t> verify_on_node;
};

static ggml_cuda_mapped_numa_state ggml_cuda_mapped_numa;
static std::mutex ggml_cuda_mapped_numa_mutex;

static int ggml_cuda_mapped_numa_index(int node) {
    const std::vector<int> & nodes = ggml_cuda_mapped_numa.nodes;
    const auto it = std::find(nodes.begin(), nodes.end(), node);
    return it == nodes.end() ? -1 : (int) (it - nodes.begin());
}

static int64_t ggml_cuda_numa_node_available(const ggml_cuda_mapped_numa_state & state, size_t n) {
    if (n >= state.free_bytes.size() || state.free_bytes[n] < 0) {
        return n < state.cap.size() ? state.cap[n] : 0;
    }
    return state.free_bytes[n];
}

static void ggml_cuda_numa_probe_dev_free(ggml_cuda_numa_probe_dev & pd) {
    if (pd.stream   != nullptr) {
        CUDA_CHECK(cudaStreamDestroy(pd.stream));
        pd.stream = nullptr;
    }
    if (pd.ev_start != nullptr) {
        CUDA_CHECK(cudaEventDestroy(pd.ev_start));
        pd.ev_start = nullptr;
    }
    if (pd.ev_stop  != nullptr) {
        CUDA_CHECK(cudaEventDestroy(pd.ev_stop));
        pd.ev_stop  = nullptr;
    }
    if (pd.sink     != nullptr) {
        CUDA_CHECK(cudaFree(pd.sink));
        pd.sink = nullptr;
    }
}

static void ggml_cuda_numa_probe_free(ggml_cuda_mapped_numa_state & state) {
    for (std::vector<ggml_cuda_numa_probe_buf> & bufs : state.probe) {
        for (ggml_cuda_numa_probe_buf & buf : bufs) {
            if (buf.host != nullptr) {
                CUDA_CHECK(cudaFreeHost(buf.host));
                buf.host = nullptr;
                buf.dev  = nullptr;
            }
        }
    }
    for (ggml_cuda_numa_probe_dev & pd : state.probe_dev) {
        ggml_cuda_numa_probe_dev_free(pd);
    }
    state.probe.clear();
    state.probe_dev.clear();
}

static void ggml_cuda_numa_probe_alloc(ggml_cuda_mapped_numa_state & state, int phys) {
    ggml_cuda_set_device(phys);

    state.probe[phys].assign(state.nodes.size(), ggml_cuda_numa_probe_buf());
    for (size_t n = 0; n < state.nodes.size(); n++) {
        ggml_cuda_numa_probe_buf & buf = state.probe[phys][n];

        bool bound = false;
        buf.host = ggml_cuda_numa_host_alloc_on_node(phys, GGML_CUDA_MAPPED_PROBE_SIZE, state.nodes[n], &bound);
        if (buf.host == nullptr) {
            GGML_LOG_WARN("%s: physical device %d, node %d: the probe buffer could not be allocated\n",
                __func__, phys, state.nodes[n]);
            continue;
        }
        if (!bound) {

            GGML_LOG_WARN("%s: physical device %d, node %d: the probe buffer could not be allocated under the policy of the node\n",
                __func__, phys, state.nodes[n]);
            CUDA_CHECK(cudaFreeHost(buf.host));
            buf.host = nullptr;
            continue;
        }

        ggml_cuda_numa_fill_on_node(buf.host, GGML_CUDA_MAPPED_PROBE_SIZE, state.nodes[n], 0x5a);
        if (cudaHostGetDevicePointer(&buf.dev, buf.host, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            CUDA_CHECK(cudaFreeHost(buf.host));
            buf.host = nullptr;
        }
    }

    ggml_cuda_numa_probe_dev & pd = state.probe_dev[phys];
    if (cudaStreamCreateWithFlags(&pd.stream, cudaStreamNonBlocking) != cudaSuccess) {
        (void) cudaGetLastError();
        GGML_LOG_WARN("%s: physical device %d: no stream for the probe, the device takes no part in the placement\n",
            __func__, phys);
        return;
    }
    if (cudaEventCreate(&pd.ev_start) != cudaSuccess || cudaEventCreate(&pd.ev_stop) != cudaSuccess ||
        cudaMalloc((void **) &pd.sink, sizeof(unsigned int)) != cudaSuccess) {
        (void) cudaGetLastError();
        GGML_LOG_WARN("%s: physical device %d: the probe setup failed, the device takes no part in the placement\n",
            __func__, phys);
        ggml_cuda_numa_probe_dev_free(pd);
        return;
    }
    CUDA_CHECK(cudaMemset(pd.sink, 0, sizeof(unsigned int)));
}

static void ggml_cuda_numa_probe_prepare(ggml_cuda_mapped_numa_state & state, const std::vector<int> & devices) {
    if (state.probe.size() < state.phys_of.size()) {
        state.probe.assign(state.phys_of.size(), std::vector<ggml_cuda_numa_probe_buf>());
        state.probe_dev.assign(state.phys_of.size(), ggml_cuda_numa_probe_dev());
    }

    std::vector<int> done;
    for (const int phys : devices) {
        if (phys < 0 || (size_t) phys >= state.probe.size()) {
            continue;
        }
        if (std::find(done.begin(), done.end(), phys) != done.end()) {
            continue;
        }
        done.push_back(phys);

        if (!state.probe[phys].empty() && state.probe_dev[phys].sink != nullptr) {
            continue;
        }
        ggml_cuda_numa_probe_alloc(state, phys);
    }
}

static void ggml_cuda_numa_probe_once(const ggml_cuda_mapped_numa_state & state, const std::vector<int> & assign,
        std::vector<double> & ms) {
    const size_t n_dev = assign.size();
    ms.assign(n_dev, -1.0);

    for (size_t d = 0; d < n_dev; d++) {
        const ggml_cuda_numa_probe_dev & pd = state.probe_dev[d];
        if (pd.sink == nullptr || state.probe[d].empty()) {
            continue;
        }
        const ggml_cuda_numa_probe_buf & buf = state.probe[d][assign[d]];
        if (buf.dev == nullptr) {
            continue;
        }

        ggml_cuda_set_device(d);
        const size_t n_vec = GGML_CUDA_MAPPED_PROBE_SIZE / sizeof(uint4);
        const int    nsm  = std::max(1, ggml_cuda_info().devices[d].nsm);

        CUDA_CHECK(cudaEventRecord(pd.ev_start, pd.stream));
        ggml_cuda_mapped_probe_read_kernel<<<nsm*8, 256, 0, pd.stream>>>((const uint4 *) buf.dev, n_vec, pd.sink);
        CUDA_CHECK(cudaEventRecord(pd.ev_stop, pd.stream));
    }

    for (size_t d = 0; d < n_dev; d++) {
        const ggml_cuda_numa_probe_dev  & pd = state.probe_dev[d];
        if (pd.sink == nullptr || state.probe[d].empty() || state.probe[d][assign[d]].dev == nullptr) {
            continue;
        }

        CUDA_CHECK(cudaStreamSynchronize(pd.stream));

        float t = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&t, pd.ev_start, pd.ev_stop));
        ms[d] = (double) t;
    }
}

static std::vector<std::vector<int>> ggml_cuda_numa_probe_candidates(const ggml_cuda_mapped_numa_state & state,
        const std::vector<int> & part) {
    const size_t n_nodes = state.nodes.size();
    const size_t n_dev   = state.phys_of.size();

    uint64_t count      = 1;
    bool     exhaustive = true;
    for (size_t i = 0; i < part.size(); i++) {
        if (count > ggml_cuda_numa_plan::EXHAUSTIVE) {
            exhaustive = false;
            break;
        }
        count *= n_nodes;
    }
    if (exhaustive && count > ggml_cuda_numa_plan::EXHAUSTIVE) {
        exhaustive = false;
    }

    std::vector<std::vector<int>> cands;
    if (exhaustive) {
        for (uint64_t idx = 0; idx < count; idx++) {
            std::vector<int> a(n_dev, 0);
            uint64_t v = idx;
            for (size_t i = 0; i < part.size(); i++) {
                a[part[i]] = (int) (v % n_nodes);
                v /= n_nodes;
            }
            cands.push_back(std::move(a));
        }
        return cands;
    }

    for (int off = 0; off < 3; off++) {
        for (size_t n = 0; n < n_nodes; n++) {
            for (size_t i = 0; i < part.size(); i++) {
                std::vector<int> a(n_dev, 0);
                a[part[(i + (size_t) off) % part.size()]] = (int) n;
                cands.push_back(std::move(a));
            }
        }
    }
    cands.push_back(std::vector<int>(n_dev, 0));

    return cands;
}

static int ggml_cuda_sysfs_read_int(const char * path) {
    FILE * f = fopen(path, "r");
    if (f == nullptr) {
        return -1;
    }
    int value = -1;
    if (fscanf(f, "%d", &value) != 1) {
        value = -1;
    }
    fclose(f);
    return value;
}

static int ggml_cuda_numa_topology_node(int device) {
    const int node = node_index(device);
    if (node < 0) {
        return -1;
    }

    const char * reason = nullptr;
    return ggml_cuda_numa_node_is_host(node, &reason) ? node : -1;
}

static double ggml_cuda_numa_plan_ms(double cost) {
    return cost/(double) GGML_CUDA_MAPPED_PROBE_SIZE;
}

static void ggml_cuda_numa_discover(ggml_cuda_mapped_numa_state & state) {

    for (int node : ggml_cuda_online_numa_nodes()) {
        const char * reason = nullptr;
        if (ggml_cuda_numa_node_is_host(node, &reason)) {
            GGML_LOG_DEBUG("%s: NUMA node %d: candidate (CPUs and host memory)\n", __func__, node);
            state.nodes.push_back(node);
        } else {
            GGML_LOG_DEBUG("%s: NUMA node %d: excluded (%s)\n", __func__, node, reason);
        }
    }

    const int device_count = ggml_backend_cuda_get_device_count();

    state.placed.assign(device_count, 0);
    state.placed_node.assign(state.nodes.size(), 0);
    state.placed_dev_node.assign(device_count, std::vector<size_t>(state.nodes.size(), 0));
    state.arena_node.assign(device_count, -1);
    state.verify_pages.assign(device_count, 0);
    state.verify_on_node.assign(device_count, 0);

    state.cap.assign(state.nodes.size(), 0);
    state.cap_phys.assign(state.nodes.size(), 0);
    state.free_bytes.assign(state.nodes.size(), -1);
    state.file_bytes.assign(state.nodes.size(), -1);
    state.high_bytes.assign(state.nodes.size(), -1);
    for (size_t n = 0; n < state.nodes.size(); n++) {
        const ggml_cuda_numa_mem mem = ggml_cuda_numa_mem_read(state.nodes[n]);
        if (mem.total < 0) {
            GGML_LOG_ERROR("%s: NUMA node %d: MemTotal unknown, the host arenas get no NUMA policy\n",
                __func__, state.nodes[n]);
            state.nodes.clear();
            break;
        }
        const int64_t total = mem.total;
        if (!ggml_cuda_numa_node_allowed(state.nodes[n])) {

            state.cap[n]       = 0;
            state.cap_phys[n]  = 0;
            GGML_LOG_DEBUG("%s: NUMA node %d: %.1f GiB of %.1f GiB for the host arenas (the memory policy of the process does not allow this node)\n",
                __func__, state.nodes[n], 0.0, (double) total / 1024.0/1024.0/1024.0);
            continue;
        }
        state.cap[n] = total - (int64_t) GGML_CUDA_MAPPED_NUMA_MARGIN;
        state.cap_phys[n] = total - std::max((int64_t) GGML_CUDA_MAPPED_NUMA_MARGIN_PHYS_MIN,
            total * GGML_CUDA_MAPPED_NUMA_MARGIN_PHYS_PCT / 100);

        state.free_bytes[n] = mem.avail;
        state.file_bytes[n] = mem.file;
        state.high_bytes[n] = mem.high;
        GGML_LOG_DEBUG("%s: NUMA node %d: %.1f GiB of %.1f GiB for the host arenas (MemTotal minus a %.1f GiB margin)\n",
            __func__, state.nodes[n], (double) state.cap[n] / 1024.0/1024.0/1024.0,
            (double) total / 1024.0/1024.0/1024.0,
            (double) GGML_CUDA_MAPPED_NUMA_MARGIN / 1024.0/1024.0/1024.0);
    }

    if (state.nodes.empty()) {
        GGML_LOG_WARN("%s: no NUMA node holds host memory, mapped host buffers get no NUMA policy\n", __func__);
        state.probed = true;
        return;
    }

    state.phys_of.resize(device_count);
    state.topo.assign(device_count, -1);
    for (int device = 0; device < device_count; device++) {
        state.phys_of[device] = ggml_cuda_get_physical_device(device);
        state.topo[state.phys_of[device]] = ggml_cuda_numa_topology_node(device);
    }

    state.probe.assign(device_count, std::vector<ggml_cuda_numa_probe_buf>());
    state.probe_dev.assign(device_count, ggml_cuda_numa_probe_dev());

    for (int device = 0; device < device_count; device++) {
        const int phys = state.phys_of[device];
        if (state.topo[phys] >= 0) {
            GGML_LOG_DEBUG("%s: device %d is plugged into NUMA node %d (for the log only, the placement is measured)\n",
                __func__, phys, state.topo[phys]);
        } else {
            GGML_LOG_WARN("%s: device %d: the platform reports no NUMA node for the PCI slot\n", __func__, phys);
        }
    }

    GGML_LOG_DEBUG("%s: device-readable host memory is allocated on a thread of its NUMA node and written by the CPUs of that node\n",
        __func__);

    state.probed = true;
}

static std::vector<size_t> ggml_cuda_numa_fold_locked(const std::vector<size_t> & dev_bytes) {
    ggml_cuda_mapped_numa_state & state = ggml_cuda_mapped_numa;
    const size_t n_dev = state.phys_of.size();
    std::vector<size_t> bytes(n_dev, 0);
    for (size_t d = 0; d < dev_bytes.size() && d < n_dev; d++) {
        bytes[state.phys_of[d]] += dev_bytes[d];
    }
    return bytes;
}

static bool ggml_cuda_numa_plan_locked(const std::vector<size_t> & dev_bytes, bool from_fit) {
    ggml_cuda_mapped_numa_state & state = ggml_cuda_mapped_numa;
    const size_t n_nodes = state.nodes.size();
    const size_t n_dev   = state.phys_of.size();
    if (n_nodes == 0 || n_dev == 0) {
        return false;
    }

    const std::vector<size_t> bytes = ggml_cuda_numa_fold_locked(dev_bytes);

    std::vector<int> part;
    for (size_t d = 0; d < n_dev; d++) {
        if (bytes[d] > 0) {
            part.push_back((int) d);
        }
    }

    if (part.empty()) {
        ggml_cuda_numa_plan::commit_plan(&state.plan, std::vector<int>(n_dev, 0), bytes, from_fit);
        state.plan_ms = state.plan_ms_fast = state.plan_ms_local = 0.0;
        return true;
    }

    if (state.t_ms_dev != part) {
        if (n_nodes > 1 && part.size() > 1) {

            ggml_cuda_numa_probe_prepare(state, part);
            const std::vector<std::vector<int>> cands = ggml_cuda_numa_probe_candidates(state, part);
            GGML_LOG_DEBUG("%s: probing the concurrent read time of %zu device(s) from %zu NUMA node(s), %zu assignment(s) x %d reads\n",
                __func__, part.size(), n_nodes, cands.size(), GGML_CUDA_MAPPED_PROBE_REPS);

            std::vector<std::vector<std::vector<double>>> samples(cands.size());
            std::vector<double> ms;
            for (size_t c = 0; c < cands.size(); c++) {
                samples[c].resize(part.size());
                for (int r = 0; r < GGML_CUDA_MAPPED_PROBE_REPS; r++) {
                    ggml_cuda_numa_probe_once(state, cands[c], ms);
                    for (size_t i = 0; i < part.size(); i++) {
                        samples[c][i].push_back(ms[part[i]]);
                    }
                }
            }

            state.t_ms.assign(n_dev, std::vector<double>(n_nodes, 1.0));
            for (size_t i = 0; i < part.size(); i++) {
                const int device = part[i];
                for (size_t n = 0; n < n_nodes; n++) {
                    std::vector<double> times;
                    for (size_t c = 0; c < cands.size(); c++) {
                        if (cands[c][device] != (int) n) {
                            continue;
                        }
                        for (const double t : samples[c][i]) {
                            if (t >= 0.0) {
                                times.push_back(t);
                            }
                        }
                    }
                    std::sort(times.begin(), times.end());
                    state.t_ms[device][n] = times.empty() ? -1.0 : times[times.size()/2];
                }
            }

            GGML_LOG_DEBUG("%s: concurrent read time of the %.0f MiB probe buffer in ms, rows: device, columns: node\n",
                __func__, (double) GGML_CUDA_MAPPED_PROBE_SIZE / 1024.0/1024.0);
            for (int device : part) {
                std::string row = "  CUDA" + std::to_string(device) + ":";
                for (size_t n = 0; n < n_nodes; n++) {
                    char cell[32];
                    if (state.t_ms[device][n] >= 0.0) {
                        snprintf(cell, sizeof(cell), " node %d: %.1f", state.nodes[n], state.t_ms[device][n]);
                    } else {
                        snprintf(cell, sizeof(cell), " node %d: n/a", state.nodes[n]);
                    }
                    row += cell;
                }
                GGML_LOG_INFO("%s:%s\n", __func__, row.c_str());
            }

            ggml_cuda_numa_probe_free(state);
        } else {

            GGML_LOG_DEBUG("%s: %zu host NUMA node(s) and %zu reading device(s), no contention to measure\n",
                __func__, n_nodes, part.size());
            state.t_ms.assign(n_dev, std::vector<double>(n_nodes, 1.0));
        }
        state.t_ms_dev = part;
    }

    std::vector<double> t_ms(n_dev*n_nodes);
    for (size_t d = 0; d < n_dev; d++) {
        for (size_t n = 0; n < n_nodes; n++) {
            t_ms[d*n_nodes + n] = state.t_ms[d][n];
        }
    }

    ggml_cuda_numa_plan::result res;

    std::vector<int> topo_index(n_dev, -1);
    for (size_t d = 0; d < n_dev; d++) {
        topo_index[d] = ggml_cuda_mapped_numa_index(state.topo[d]);
    }
    const int ret = ggml_cuda_numa_plan::plan(n_dev, n_nodes, bytes.data(), state.cap.data(),
        t_ms.data(), topo_index.data(), &res);
    if (ret != 1) {

        int64_t need_total = 0;
        int64_t cap_total  = 0;
        for (size_t d = 0; d < n_dev; d++) {
            need_total += (int64_t) bytes[d];
        }
        for (size_t n = 0; n < n_nodes; n++) {
            cap_total += state.cap[n];
        }
        if (need_total <= cap_total) {
            std::vector<int> slot_node(n_dev, 0);
            for (size_t d = 0; d < n_dev; d++) {
                slot_node[d] = topo_index[d] >= 0 ? topo_index[d] : 0;
            }
            ggml_cuda_numa_plan::commit_plan(&state.plan, slot_node, bytes, from_fit);
            state.plan_ms         = ggml_cuda_numa_plan_ms(ggml_cuda_numa_plan::cost_of(slot_node.data(), n_dev, n_nodes, bytes.data(), t_ms.data()));
            state.plan_ms_fast    = state.plan_ms;
            state.plan_ms_local   = state.plan_ms;
            state.plan_have_local = true;
            GGML_LOG_INFO("%s: the host arenas of %.1f MiB do not fit one node per device, the nodes hold %.1f MiB together: the arenas are placed over the nodes\n",
                __func__, (double) need_total / 1024.0/1024.0, (double) cap_total / 1024.0/1024.0);
            return true;
        }

        GGML_LOG_ERROR("%s: the host arenas need %.1f MiB of NUMA node memory, the nodes hold %.1f MiB (short by %.1f MiB)\n",
            __func__, (double) need_total / 1024.0/1024.0, (double) cap_total / 1024.0/1024.0,
            (double) (need_total - cap_total > 0 ? need_total - cap_total : 0) / 1024.0/1024.0);
        for (size_t n = 0; n < n_nodes; n++) {
            GGML_LOG_ERROR("%s:   NUMA node %d: %.1f GiB available\n", __func__, state.nodes[n],
                (double) state.cap[n] / 1024.0/1024.0/1024.0);
        }
        state.plan.valid = false;
        ggml_cuda_numa_probe_free(state);
        return false;
    }

    ggml_cuda_numa_plan::commit_plan(&state.plan, res.node, bytes, from_fit);
    state.plan_ms          = ggml_cuda_numa_plan_ms(res.cost);
    state.plan_ms_fast     = ggml_cuda_numa_plan_ms(res.cost_fast);
    state.plan_ms_local    = ggml_cuda_numa_plan_ms(res.cost_local);
    state.plan_have_local  = res.have_local;

    size_t total = 0;
    for (size_t d = 0; d < n_dev; d++) {
        total += bytes[d];
    }
    if (from_fit) {
        GGML_LOG_DEBUG("%s: planned the host arenas of %zu device(s), %.1f MiB in total, the placement is committed for the load\n",
            __func__, part.size(), (double) total / 1024.0/1024.0);
    } else {
        GGML_LOG_DEBUG("%s: planned the host arenas of %zu device(s), %.1f MiB in total from the bytes the load registered for every device (no plan was committed by fit)\n",
            __func__, part.size(), (double) total / 1024.0/1024.0);
    }
    for (int device : part) {
        const int node = state.nodes[res.node[device]];
        char note[128];
        if (state.topo[device] < 0) {
            snprintf(note, sizeof(note), "planned, the platform reports no NUMA node for the PCI slot");
        } else if (state.topo[device] == node) {
            snprintf(note, sizeof(note), "numa_node of the GPU %d", device);
        } else {
            snprintf(note, sizeof(note), "planned, numa_node of the GPU %d is %d", device, state.topo[device]);
        }
        GGML_LOG_DEBUG("%s: device %d -> node %d (%.2f GiB, %s)\n", __func__, device, node,
            (double) bytes[device] / 1024.0/1024.0/1024.0, note);
    }
    if (state.plan_have_local) {
        GGML_LOG_DEBUG("%s: estimated step time %.1f ms (every device on its own fastest node %.1f ms, slot local placement %.1f ms)\n",
            __func__, state.plan_ms, state.plan_ms_fast, state.plan_ms_local);
    } else {
        GGML_LOG_DEBUG("%s: estimated step time %.1f ms (every device on its own fastest node %.1f ms)\n",
            __func__, state.plan_ms, state.plan_ms_fast);
    }

    return true;
}

static int ggml_cuda_numa_plan_node_locked(int device, size_t size) {
    ggml_cuda_mapped_numa_state & state = ggml_cuda_mapped_numa;
    if (state.nodes.empty()) {
        return GGML_CUDA_NUMA_NODE_ANY;
    }
    if (!state.plan.valid) {
        GGML_LOG_ERROR("%s: no placement of the machine exists, the %.2f MiB of host memory device %d reads cannot be placed: the placement needs the host bytes of every device, so fit has to commit one or the expert store has to register every device before its first arena\n",
            __func__, (double) size / 1024.0/1024.0, device);
        return GGML_CUDA_NUMA_NODE_FAIL;
    }
    return state.nodes[state.plan.node[state.phys_of[device]]];
}

static int ggml_cuda_mapped_buffer_numa_node(int device, size_t size) {
    std::lock_guard<std::mutex> lock(ggml_cuda_mapped_numa_mutex);

    if (!ggml_cuda_mapped_numa.probed) {
        ggml_cuda_numa_discover(ggml_cuda_mapped_numa);
    }

    return ggml_cuda_numa_plan_node_locked(device, size);
}

static void ggml_cuda_numa_commit_locked(int device, int node, size_t size) {
    ggml_cuda_mapped_numa_state & state = ggml_cuda_mapped_numa;
    if (!state.probed) {
        return;
    }
    state.placed[device] += size;
    if (state.arena_node[device] < 0 && node >= 0) {
        state.arena_node[device] = node;
    }
    const int n = ggml_cuda_mapped_numa_index(node);
    if (n >= 0) {
        state.placed_node[n] += size;
        state.placed_dev_node[device][n] += size;
    }
}

static void ggml_cuda_numa_unplace_locked(int device, int node, size_t size) {
    if (node == GGML_CUDA_NUMA_NODE_FAIL) {
        return;
    }
    ggml_cuda_mapped_numa_state & state = ggml_cuda_mapped_numa;
    if (!state.probed) {
        return;
    }
    if (state.placed[device] >= size) {
        state.placed[device] -= size;
    }
    const int n = ggml_cuda_mapped_numa_index(node);
    if (n >= 0) {
        if (state.placed_node[n] >= size) {
            state.placed_node[n] -= size;
        }
        if (state.placed_dev_node[device][n] >= size) {
            state.placed_dev_node[device][n] -= size;
        }
    }
}

static void ggml_cuda_mapped_numa_commit(int device, int node, size_t size) {
    std::lock_guard<std::mutex> lock(ggml_cuda_mapped_numa_mutex);
    ggml_cuda_numa_commit_locked(device, node, size);
}

static void ggml_cuda_mapped_numa_unplace(int device, int node, size_t size) {
    std::lock_guard<std::mutex> lock(ggml_cuda_mapped_numa_mutex);
    ggml_cuda_numa_unplace_locked(device, node, size);
}

static void ggml_cuda_numa_verify_record(int device, size_t sampled, size_t on_node) {
    std::lock_guard<std::mutex> lock(ggml_cuda_mapped_numa_mutex);
    ggml_cuda_mapped_numa_state & state = ggml_cuda_mapped_numa;
    if (!state.probed || device < 0 || (size_t) device >= state.verify_pages.size()) {
        return;
    }
    state.verify_pages[device]   += sampled;
    state.verify_on_node[device] += on_node;
}

static void * ggml_backend_cuda_mapped_buffer_alloc_numa(int device, size_t size, int node) {
    if (node == GGML_CUDA_NUMA_NODE_FAIL) {
        return nullptr;
    }

    bool bound = false;
    void * ptr = ggml_cuda_numa_host_alloc_on_node(device, size, node, &bound);
    if (ptr == nullptr) {
        return nullptr;
    }

    if (bound) {
        size_t sampled = 0;
        size_t on_node = 0;
        ggml_cuda_mapped_buffer_verify_numa(ptr, size, node, &sampled, &on_node);
        ggml_cuda_numa_verify_record(device, sampled, on_node);
    }

    return ptr;
}

int ggml_cuda_numa_prepare_host_plan(const size_t * dev_bytes, size_t n_dev) {
    std::lock_guard<std::mutex> lock(ggml_cuda_mapped_numa_mutex);

    ggml_cuda_mapped_numa_state & state = ggml_cuda_mapped_numa;
    if (!state.probed) {
        ggml_cuda_numa_discover(state);
    }
    if (state.nodes.empty()) {
        return 1;
    }

    if (!state.plan.valid) {
        return ggml_cuda_numa_plan_locked(std::vector<size_t>(dev_bytes, dev_bytes + n_dev), false) ? 1 : 0;
    }

    const std::vector<size_t> bytes = ggml_cuda_numa_fold_locked(std::vector<size_t>(dev_bytes, dev_bytes + n_dev));
    for (size_t d = 0; d < bytes.size(); d++) {
        bool     match = false;
        const int node  = ggml_cuda_numa_plan::committed_node(state.plan, d, bytes[d], &match);
        if (node < 0 || match) {
            continue;
        }
        const size_t want = d < state.plan.bytes.size() ? state.plan.bytes[d] : 0;
        GGML_LOG_WARN("%s: device %d reads %.2f MiB, the %s placement was made for %.2f MiB; it keeps NUMA node %d\n",
            __func__, (int) d, (double) bytes[d] / 1024.0/1024.0,
            state.plan.from_fit ? "fit" : "load", (double) want / 1024.0/1024.0, state.nodes[node]);
    }

    return 1;
}

int ggml_cuda_numa_reserve(int device, size_t size) {
    std::lock_guard<std::mutex> lock(ggml_cuda_mapped_numa_mutex);

    if (!ggml_cuda_mapped_numa.probed) {
        ggml_cuda_numa_discover(ggml_cuda_mapped_numa);
    }

    ggml_cuda_mapped_numa_state & state = ggml_cuda_mapped_numa;

    if (state.fixed.valid && state.fixed.segmented) {

        const int phys = state.phys_of[device];
        const std::vector<ggml_cuda_numa_plan::segment_entry> & tbl = state.seg[phys];
        if (tbl.empty() || phys >= (int) state.seg_left.size()) {
            GGML_LOG_ERROR("%s: device %d has no segment, the host arenas of the segmented placement have no node\n",
                __func__, device);
            return GGML_CUDA_NUMA_NODE_FAIL;
        }

        std::vector<int64_t> & left = state.seg_left[phys];
        size_t i = std::min(state.seg_index[phys], tbl.size() - 1);
        while (i < tbl.size() && (int64_t) size > left[i]) {
            if (i + 1 < tbl.size()) {
                left[i + 1] += left[i];
            }
            left[i] = 0;
            i++;
        }
        if (i >= tbl.size()) {
            GGML_LOG_ERROR("%s: device %d: %.2f MiB of host arena do not fit its %.zu segments, %.2f MiB are left in the last one\n",
                __func__, device, (double) size / 1024.0/1024.0, tbl.size(),
                (double) left[tbl.size() - 1] / 1024.0/1024.0);
            return GGML_CUDA_NUMA_NODE_FAIL;
        }

        left[i] -= (int64_t) size;
        state.seg_index[phys] = i;

        const int node_num = state.nodes[tbl[i].node];
        ggml_cuda_numa_commit_locked(device, node_num, size);
        return node_num;
    }

    const int node = ggml_cuda_numa_plan_node_locked(device, size);
    if (node != GGML_CUDA_NUMA_NODE_FAIL) {
        ggml_cuda_numa_commit_locked(device, node, size);
    }
    return node;
}

void ggml_cuda_numa_release(int device, int node, size_t size) {
    std::lock_guard<std::mutex> lock(ggml_cuda_mapped_numa_mutex);
    ggml_cuda_numa_unplace_locked(device, node, size);
}

int ggml_cuda_numa_fixed_alloc(size_t size) {
    std::lock_guard<std::mutex> lock(ggml_cuda_mapped_numa_mutex);

    ggml_cuda_mapped_numa_state & state = ggml_cuda_mapped_numa;
    if (!state.probed) {
        ggml_cuda_numa_discover(state);
    }
    if (state.nodes.empty()) {
        return GGML_CUDA_NUMA_NODE_ANY;
    }

    if (state.fixed.valid && state.fixed.segmented) {

        const int node = state.fixed.node_w;
        if (node < 0 || (int64_t) size > state.fixed.w + (int64_t) GGML_CUDA_MAPPED_NUMA_TENSOR_TOLERANCE) {
            GGML_LOG_ERROR("%s: %.2f GiB of mapped host memory do not fit on NUMA node %d, fit left %.2f GiB for it\n",
                __func__, (double) size / 1024.0/1024.0/1024.0, node < 0 ? -1 : state.nodes[node],
                node < 0 ? 0.0 : (double) state.fixed.w / 1024.0/1024.0/1024.0);
            return GGML_CUDA_NUMA_NODE_FAIL;
        }
        state.cap[node] -= (int64_t) size;
        GGML_LOG_DEBUG("%s: mapped weights tables: %.2f GiB on NUMA node %d (placed by fit, the arenas are segmented)\n",
                __func__, (double) size / 1024.0/1024.0/1024.0, state.nodes[node]);
        return state.nodes[node];
    }

    size_t best = 0;
    size_t best_free = 0;
    for (size_t n = 0; n < state.nodes.size(); n++) {
        const size_t cap  = state.cap[n] > 0 ? (size_t) state.cap[n] : 0;
        const size_t used = n < state.placed_node.size() ? state.placed_node[n] : 0;
        const size_t free_bytes = cap > used ? cap - used : 0;
        if (free_bytes > best_free) {
            best_free = free_bytes;
            best = n;
        }
    }

    if (best_free < size) {
        GGML_LOG_ERROR("%s: %.2f GiB of mapped host memory do not fit: node %d has %.2f GiB left of %.2f GiB\n",
                __func__, (double) size / 1024.0/1024.0/1024.0, state.nodes[best],
                (double) best_free / 1024.0/1024.0/1024.0,
                (double) state.cap[best] / 1024.0/1024.0/1024.0);
        return GGML_CUDA_NUMA_NODE_FAIL;
    }

    state.cap[best] -= (int64_t) size;

    std::string capacity;
    for (size_t n = 0; n < state.nodes.size(); n++) {
        const size_t cap  = state.cap[n] > 0 ? (size_t) state.cap[n] : 0;
        const size_t used = n < state.placed_node.size() ? state.placed_node[n] : 0;
        const size_t free_bytes = cap > used ? cap - used : 0;
        capacity += (n == 0 ? "" : ", ") + std::to_string(state.nodes[n]) + ": " +
            std::to_string(free_bytes / (1024*1024)) + " MiB";
    }

    GGML_LOG_DEBUG("%s: mapped weights tables: %.2f GiB on NUMA node %d (left for the expert arenas: %s)\n",
            __func__, (double) size / 1024.0/1024.0/1024.0, state.nodes[best], capacity.c_str());
    return state.nodes[best];
}

void * ggml_cuda_numa_host_alloc(int device, size_t size, int node) {
    return ggml_backend_cuda_mapped_buffer_alloc_numa(device, size, node);
}

int ggml_cuda_numa_pinned_host_node(void) {
    std::lock_guard<std::mutex> lock(ggml_cuda_mapped_numa_mutex);

    const ggml_cuda_mapped_numa_state & state = ggml_cuda_mapped_numa;
    if (!state.fixed.valid || state.fixed.node_p < 0) {
        return GGML_CUDA_NUMA_NODE_ANY;
    }
    if (!state.fixed.segmented && !state.ple_host_read) {
        return GGML_CUDA_NUMA_NODE_ANY;
    }
    return state.nodes[state.fixed.node_p];
}

void ggml_cuda_numa_log_placement(const char * what) {
    std::lock_guard<std::mutex> lock(ggml_cuda_mapped_numa_mutex);

    const ggml_cuda_mapped_numa_state & state = ggml_cuda_mapped_numa;
    if (!state.probed || state.nodes.empty() || !state.plan.valid) {
        return;
    }

    std::string assign;
    size_t total = 0;
    for (size_t d = 0; d < state.plan.node.size(); d++) {
        if (state.plan.bytes[d] == 0) {
            continue;
        }
        total += state.plan.bytes[d];
        assign += (assign.empty() ? "" : ",") + std::to_string(state.nodes[state.plan.node[d]]);
    }
    if (assign.empty()) {
        GGML_LOG_DEBUG("%s: %s: none (every expert is in a VRAM slot)\n", __func__, what);
        return;
    }

    static std::vector<size_t> logged;
    if (logged == state.plan.bytes) {
        return;
    }
    logged = state.plan.bytes;

    for (size_t d = 0; d < state.plan.node.size(); d++) {
        if (state.plan.bytes[d] == 0) {
            continue;
        }
        const int node = state.nodes[state.plan.node[d]];
        char note[128];
        if (state.topo[d] < 0) {
            snprintf(note, sizeof(note), "the platform reports no NUMA node for the PCI slot");
        } else if (state.topo[d] == node) {
            snprintf(note, sizeof(note), "numa_node of the GPU %d", (int) d);
        } else {
            snprintf(note, sizeof(note), "planned, numa_node of the GPU %d is %d", (int) d, state.topo[d]);
        }
        GGML_LOG_DEBUG("%s: device %d -> node %d (%.2f GiB, %s)\n", what, (int) d, node,
            (double) state.plan.bytes[d] / 1024.0/1024.0/1024.0, note);
    }

    if (state.plan_have_local) {
        GGML_LOG_DEBUG("%s: nodes %s, %.1f MiB in total, estimated step time %.1f ms (every device on its own fastest node %.1f ms, slot local placement %.1f ms)\n",
            what, assign.c_str(), (double) total / 1024.0/1024.0, state.plan_ms,
            state.plan_ms_fast, state.plan_ms_local);
    } else {
        GGML_LOG_DEBUG("%s: nodes %s, %.1f MiB in total, estimated step time %.1f ms (every device on its own fastest node %.1f ms)\n",
            what, assign.c_str(), (double) total / 1024.0/1024.0, state.plan_ms, state.plan_ms_fast);
    }
}

void ggml_cuda_numa_log_final_placement(void) {
    std::lock_guard<std::mutex> lock(ggml_cuda_mapped_numa_mutex);

    const ggml_cuda_mapped_numa_state & state = ggml_cuda_mapped_numa;
    if (!state.probed || state.nodes.empty() || !state.plan.valid) {
        return;
    }

    static bool logged = false;
    if (logged) {
        return;
    }
    logged = true;

    std::string assign;
    size_t total = 0;
    for (size_t d = 0; d < state.plan.node.size(); d++) {
        if (state.plan.bytes[d] == 0) {
            continue;
        }
        const int planned = state.nodes[state.plan.node[d]];
        const int node    = state.arena_node[d] >= 0 ? state.arena_node[d] : planned;
        const size_t bytes = d < state.placed.size() ? state.placed[d] : 0;
        const size_t pages = state.verify_pages[d];
        const size_t hits  = state.verify_on_node[d];
        total += bytes;
        assign += (assign.empty() ? "" : ",") + std::to_string(node);

        if (node == planned) {
            GGML_LOG_DEBUG("%s: device %d -> node %d, %.2f GiB placed, %zu/%zu sampled pages on the node (as planned)\n",
                __func__, (int) d, node, (double) bytes / 1024.0/1024.0/1024.0, hits, pages);
        } else {
            GGML_LOG_WARN("%s: device %d -> node %d, %.2f GiB placed, but the plan put it on node %d\n",
                __func__, (int) d, node, (double) bytes / 1024.0/1024.0/1024.0, planned);
        }
    }

    GGML_LOG_DEBUG("%s: final placement: nodes %s, %.1f MiB in total, estimated step time %.1f ms (every device on its own fastest node %.1f ms, placement %s)\n",
        __func__, assign.c_str(), (double) total / 1024.0/1024.0, state.plan_ms, state.plan_ms_fast,
        state.plan.from_fit ? "committed by fit" : "planned by the load");

    if (state.fixed.valid && state.fixed.segmented) {

        for (size_t d = 0; d < state.placed_dev_node.size(); d++) {
            std::string parts;
            for (size_t n = 0; n < state.nodes.size(); n++) {
                const int64_t bytes = (int64_t) state.placed_dev_node[d][n];
                if (bytes == 0) {
                    continue;
                }
                parts += (parts.empty() ? "node " : " + node ") + std::to_string(state.nodes[n]) +
                    " " + std::to_string(bytes/1024/1024) + " MiB";
            }
            if (parts.empty()) {
                continue;
            }
            GGML_LOG_DEBUG("%s: device %d -> %s (segmented placement)\n", __func__, (int) d, parts.c_str());
        }
    }
}

struct ggml_cuda_numa_host_info {
    std::vector<int>     nodes;
    std::vector<int64_t> cap;
    std::vector<int64_t> avail;
    std::vector<int>     topo;
};

static bool ggml_cuda_numa_host_info_query(ggml_cuda_numa_host_info & info) {
    for (int node : ggml_cuda_online_numa_nodes()) {
        const char * reason = nullptr;
        if (!ggml_cuda_numa_node_is_host(node, &reason)) {
            continue;
        }
        const ggml_cuda_numa_mem mem = ggml_cuda_numa_mem_read(node);
        if (mem.total < 0) {
            return false;
        }
        info.nodes.push_back(node);
        if (!ggml_cuda_numa_node_allowed(node)) {

            info.cap.push_back(0);
            info.avail.push_back(0);
            continue;
        }
        info.cap.push_back(mem.total - (int64_t) GGML_CUDA_MAPPED_NUMA_MARGIN);
        info.avail.push_back(mem.avail);
    }
    if (info.nodes.empty()) {
        return false;
    }

    const int device_count = ggml_backend_cuda_get_device_count();
    info.topo.assign(device_count, -1);
    for (int device = 0; device < device_count; device++) {
        info.topo[ggml_cuda_get_physical_device(device)] = ggml_cuda_numa_topology_node(device);
    }
    return true;
}

static void ggml_cuda_numa_split_shared_node(std::vector<int> & local_node,
        const std::vector<size_t> & dev_bytes, const std::vector<int64_t> & node_cap) {
    const size_t n_nodes = node_cap.size();
    if (n_nodes < 2) {
        return;
    }

    std::vector<std::vector<size_t>> on_node(n_nodes);
    size_t cards = 0;
    for (size_t d = 0; d < local_node.size() && d < dev_bytes.size(); d++) {
        if (dev_bytes[d] == 0) {
            continue;
        }
        if (local_node[d] < 0 || (size_t) local_node[d] >= n_nodes) {

            static bool warned = false;
            if (!warned) {
                warned = true;
                GGML_LOG_WARN("%s: the platform reports no NUMA node for the PCI slot of a card that reads host memory, the host arenas keep the node with the most room\n",
                    __func__);
            }
            return;
        }
        on_node[local_node[d]].push_back(d);
        cards++;
    }
    if (cards < 2) {
        return;
    }

    const size_t share = (cards + n_nodes - 1)/n_nodes;
    std::vector<int64_t> room(node_cap);
    for (size_t n = 0; n < n_nodes; n++) {
        for (size_t d : on_node[n]) {
            room[n] -= (int64_t) dev_bytes[d];
        }
        while (on_node[n].size() > share) {
            const size_t d = on_node[n].back();
            int dst = -1;
            for (size_t m = 0; m < n_nodes; m++) {
                if (m == n || on_node[m].size() >= share) {
                    continue;
                }
                if (dst < 0 || room[m] > room[dst]) {
                    dst = (int) m;
                }
            }
            if (dst < 0) {
                break;
            }
            on_node[n].pop_back();
            on_node[dst].push_back(d);
            room[dst] -= (int64_t) dev_bytes[d];
            room[n]   += (int64_t) dev_bytes[d];
            local_node[d] = dst;
        }
    }
}

static int ggml_backend_cuda_host_nodes_fit_query(
        const int * devices, const size_t * sizes, size_t n_alloc,
        int64_t fixed_mapped, int64_t fixed_pinned,
        int64_t * node_need, int64_t * node_avail, int64_t * node_free, int * node_ids, size_t * n_nodes) {
    ggml_cuda_numa_host_info info;
    if (!ggml_cuda_numa_host_info_query(info)) {
        if (n_nodes != nullptr) {
            *n_nodes = 0;
        }
        return -1;
    }

    const size_t n_nodes_all  = info.nodes.size();
    const int    device_count = ggml_backend_cuda_get_device_count();
    if (device_count <= 0) {
        if (n_nodes != nullptr) {
            *n_nodes = 0;
        }
        return -1;
    }

    std::vector<size_t> bytes(device_count, 0);
    for (size_t i = 0; i < n_alloc; i++) {
        const int device = devices[i];
        if (device < 0 || device >= device_count) {
            if (n_nodes != nullptr) {
                *n_nodes = 0;
            }
            return -1;
        }
        bytes[ggml_cuda_get_physical_device(device)] += sizes[i];
    }

    std::vector<int> local_node(device_count, -1);
    for (size_t d = 0; d < (size_t) device_count; d++) {
        if (info.topo[d] < 0) {
            continue;
        }
        const auto it = std::find(info.nodes.begin(), info.nodes.end(), info.topo[d]);
        if (it != info.nodes.end()) {
            local_node[d] = (int) (it - info.nodes.begin());
        }
    }

    ggml_cuda_numa_split_shared_node(local_node, bytes, info.cap);

    std::vector<int64_t> used;
    const bool fits = ggml_cuda_numa_plan::fixed_fits((size_t) device_count, bytes.data(), local_node.data(),
        n_nodes_all, info.cap.data(), fixed_mapped, fixed_pinned, nullptr, nullptr, nullptr, &used);

    if (n_nodes != nullptr) {
        const size_t cap   = *n_nodes;
        const size_t n_out = std::min(cap, n_nodes_all);
        for (size_t n = 0; n < n_out; n++) {
            if (node_need  != nullptr) {
                node_need[n]  = used[n];
            }
            if (node_avail != nullptr) {
                node_avail[n] = info.cap[n];
            }
            if (node_free != nullptr) {
                node_free[n] = info.avail[n];
            }
            if (node_ids  != nullptr) {
                node_ids[n]  = info.nodes[n];
            }
        }
        *n_nodes = n_out;
    }

    return fits ? 1 : 0;
}

static int ggml_backend_cuda_expert_check_host_nodes(
        const int * devices, const size_t * sizes, size_t n_alloc,
        int64_t fixed_mapped, int64_t fixed_pinned,
        int64_t * node_bytes, int64_t * node_avail, int * node_ids, size_t * n_nodes,
        int * fail_node, size_t * fail_bytes, int64_t * fail_avail,
        int ple_host_read) {
    std::lock_guard<std::mutex> lock(ggml_cuda_mapped_numa_mutex);

    if (!ggml_cuda_mapped_numa.probed) {
        ggml_cuda_numa_discover(ggml_cuda_mapped_numa);
    }
    ggml_cuda_mapped_numa_state & state = ggml_cuda_mapped_numa;
    const size_t n_nodes_all = state.nodes.size();
    if (n_nodes_all == 0) {
        if (n_nodes != nullptr) {
            *n_nodes = 0;
        }
        return 0;
    }

    const size_t n_devices = state.placed.size();
    std::vector<size_t> bytes(n_devices, 0);
    for (size_t i = 0; i < n_alloc; i++) {
        const int device = devices[i];
        GGML_ASSERT(device >= 0 && (size_t) device < n_devices);
        bytes[device] += sizes[i];
    }

    const auto fill_nodes = [&](const std::vector<int64_t> & need, const std::vector<int64_t> & avail) {
        if (n_nodes == nullptr) {
            return;
        }
        const size_t cap   = *n_nodes;
        const size_t n_out = std::min(cap, n_nodes_all);
        for (size_t n = 0; n < n_out; n++) {
            if (node_bytes != nullptr) {
                node_bytes[n] = need.size()  > n ? need[n]  : 0;
            }
            if (node_avail != nullptr) {
                node_avail[n] = avail.size() > n ? avail[n] : 0;
            }
            if (node_ids != nullptr) {
                node_ids[n] = state.nodes[n];
            }
        }
        *n_nodes = n_out;
    };

    state.ple_host_read = ple_host_read != 0;

    if (ple_host_read) {

        std::string per_node;
        for (size_t n = 0; n < n_nodes_all; n++) {
            const bool     measured  = n < state.free_bytes.size() && state.free_bytes[n] >= 0;
            const int64_t  available = ggml_cuda_numa_node_available(state, n);
            const int64_t  margin    = (int64_t) GGML_CUDA_MAPPED_NUMA_MARGIN;
            const int64_t  keep      = (int64_t) (1ull << 30);
            const int64_t  file      = state.file_bytes[n] > 0 ? state.file_bytes[n] : 0;
            const int64_t  high      = state.high_bytes[n] > 0 ? state.high_bytes[n] : 0;
            if (measured) {
                state.cap[n]       = std::min(state.cap[n],       available > margin ? available - margin : 0);
                state.cap_phys[n]  = std::min(state.cap_phys[n],  available > keep   ? available - keep   : 0);
            }
            per_node += (per_node.empty() ? "" : ", ") + std::to_string(state.nodes[n]) + ": " +
                std::to_string(state.cap[n] / (1024*1024)) + " MiB of the " +
                std::to_string(available / (1024*1024)) + " MiB the node can give away";
            if (measured) {
                per_node += " (" + std::to_string(file / (1024*1024)) + " MiB of file pages, " +
                    std::to_string(high / (1024*1024)) + " MiB of the kernel zone watermark)";
            }
        }
        GGML_LOG_DEBUG("%s: the n-gram table is read from the model file, the host memory is placed by the free memory of the nodes: %s\n",
            __func__, per_node.c_str());
    }

    std::vector<int> local_node(n_devices, -1);
    for (size_t d = 0; d < n_devices; d++) {
        local_node[d] = d < state.topo.size() ? ggml_cuda_mapped_numa_index(state.topo[d]) : -1;
    }

    ggml_cuda_numa_split_shared_node(local_node, ggml_cuda_numa_fold_locked(bytes), state.cap);

    const auto slot_local_need = [&](const std::vector<size_t> & dev_bytes, const std::vector<int64_t> & cap,
            int & out_node_w, int & out_node_p) {
        std::vector<int64_t> need(n_nodes_all, 0);
        for (size_t d = 0; d < n_devices && d < dev_bytes.size(); d++) {
            int n = local_node[d];
            if (n < 0 || (size_t) n >= n_nodes_all) {

                n = 0;
                for (size_t m = 1; m < n_nodes_all; m++) {
                    if (cap[m] > cap[n]) {
                        n = (int) m;
                    }
                }
            }
            need[n] += (int64_t) dev_bytes[d];
        }

        const int node_w = ggml_cuda_numa_plan::table_node(n_devices, dev_bytes.data(), local_node.data(),
            n_nodes_all, cap.data(), fixed_mapped);
        if (node_w < 0) {
            out_node_w = -1;
            out_node_p = -1;
            return need;
        }
        need[(size_t) node_w] += fixed_mapped;

        int node_p = 0;
        for (size_t n = 1; n < n_nodes_all; n++) {
            if (cap[n] - need[n] > cap[node_p] - need[node_p]) {
                node_p = (int) n;
            }
        }
        need[node_p] += fixed_pinned;

        out_node_w = node_w;
        out_node_p = node_p;

        return need;
    };

    if (!ggml_cuda_numa_plan_locked(bytes, true)) {

        int64_t need_total = 0;
        int64_t cap_total  = 0;
        for (size_t d = 0; d < n_devices; d++) {
            need_total += (int64_t) bytes[d];
        }
        for (size_t n = 0; n < n_nodes_all; n++) {
            cap_total += state.cap[n];
        }

        int node_w = 0;
        int node_p = 0;
        fill_nodes(slot_local_need(ggml_cuda_numa_fold_locked(bytes), state.cap, node_w, node_p), state.cap);
        if (fail_node  != nullptr) {
            *fail_node = -1;
        }
        if (fail_bytes != nullptr) {
            *fail_bytes = (size_t) need_total;
        }
        if (fail_avail != nullptr) {
            *fail_avail = cap_total;
        }
        return -1;
    }

    state.fixed.valid     = true;
    state.fixed.segmented = false;
    state.fixed.w         = fixed_mapped;
    state.fixed.p         = fixed_pinned;

    std::vector<int> slot_node(n_devices, -1);
    std::vector<int64_t> fixed_used;
    bool fits = ggml_cuda_numa_plan::fixed_fits(n_devices, state.plan.bytes.data(),
        local_node.data(), n_nodes_all, state.cap.data(), fixed_mapped, fixed_pinned,
        &state.fixed.node_w, &state.fixed.node_p, slot_node.data(), &fixed_used);

    state.fixed.segmented = !fits;

    const auto occupancy_of = [&](const std::vector<int> & nodes) {
        std::vector<int64_t> occ(n_nodes_all, 0);
        for (size_t d = 0; d < nodes.size() && d < state.plan.bytes.size(); d++) {
            if (nodes[d] >= 0 && (size_t) nodes[d] < n_nodes_all) {
                occ[(size_t) nodes[d]] += (int64_t) state.plan.bytes[d];
            }
        }
        return occ;
    };

    const auto over_full = [&](const std::vector<int64_t> & arenas) {
        std::vector<int64_t> fixed_need = arenas;
        const int w = ggml_cuda_numa_plan::table_node_of(arenas, n_nodes_all, state.cap.data(), fixed_mapped);
        if (w >= 0) {
            fixed_need[(size_t) w] += fixed_mapped;
        }
        const int p = ggml_cuda_numa_plan::pinned_node_of(arenas, n_nodes_all, state.cap.data(), fixed_mapped);
        if (p >= 0) {
            fixed_need[(size_t) p] += fixed_pinned;
        }
        for (size_t n = 0; n < n_nodes_all; n++) {
            const int64_t zone_high = n < state.high_bytes.size() && state.high_bytes[n] > 0
                ? state.high_bytes[n] : 0;
            const int64_t room = ggml_cuda_numa_plan::pinned_room(state.cap[n], zone_high,
                    (int64_t) GGML_CUDA_MAPPED_NUMA_MARGIN_PROC);
            if (fixed_need[n] > room) {
                return true;
            }
        }
        return false;
    };

    if (fits && state.plan_have_local) {
        bool differs = false;
        for (size_t d = 0; d < n_devices; d++) {
            differs = differs || d >= state.plan.node.size() || state.plan.node[d] != slot_node[d];
        }
        if (differs && !over_full(occupancy_of(slot_node))) {
            state.plan.node = slot_node;
            state.plan_ms   = state.plan_ms_local;
        }
    }

    bool balanced_placement = over_full(occupancy_of(state.plan.node));
    if (balanced_placement) {
        fits = false;
    }
    state.fixed.segmented = !fits;

    std::vector<int64_t> used = occupancy_of(state.plan.node);

    if (!fits) {

        int64_t slack = 0;
        for (size_t i = 0; i < n_alloc; i++) {
            slack = std::max(slack, (int64_t) sizes[i]);
        }

        int node_w = 0;
        int node_p = 0;
        std::vector<int64_t> need_arenas(n_nodes_all, 0);
        for (size_t d = 0; d < n_devices && d < state.plan.node.size(); d++) {
            if (state.plan.node[d] >= 0 && (size_t) state.plan.node[d] < n_nodes_all) {
                need_arenas[state.plan.node[d]] += (int64_t) state.plan.bytes[d];
            }
        }
        std::vector<int64_t> need = need_arenas;
        node_w = ggml_cuda_numa_plan::table_node_of(need_arenas, n_nodes_all, state.cap_phys.data(), fixed_mapped);
        if (node_w < 0) {
            node_w = 0;
        }
        need[(size_t) node_w] += fixed_mapped;
        node_p = ggml_cuda_numa_plan::pinned_node_of(need_arenas, n_nodes_all, state.cap_phys.data(), fixed_mapped);
        if (node_p < 0) {
            node_p = 0;
        }
        need[(size_t) node_p] += fixed_pinned;

        std::vector<int>    alloc_dev(n_alloc, 0);
        std::vector<size_t> alloc_size(n_alloc, 0);
        for (size_t i = 0; i < n_alloc; i++) {
            alloc_dev[i]  = devices[i];
            alloc_size[i] = sizes[i];
        }
        std::vector<std::vector<ggml_cuda_numa_plan::segment_entry>> seg;
        int solved = 0;
        if (balanced_placement) {

            solved = ggml_cuda_numa_plan::balanced(n_devices, state.plan.bytes.data(), alloc_dev.data(),
                    alloc_size.data(), n_alloc, local_node.data(), n_nodes_all, state.cap_phys.data(),
                    fixed_mapped, fixed_pinned, slack, node_w, node_p, &seg);
        } else {
            solved = ggml_cuda_numa_plan::segment(n_devices, state.plan.bytes.data(), alloc_dev.data(),
                    alloc_size.data(), n_alloc, local_node.data(), n_nodes_all, state.cap_phys.data(),
                    fixed_mapped, fixed_pinned, slack, &seg);
        }
        if (solved != 1) {
            int64_t need_total   = 0;
            int64_t cap_phys_tot = 0;
            for (size_t n = 0; n < n_nodes_all; n++) {
                need_total   += need[n];
                cap_phys_tot += state.cap_phys[n];
            }
            GGML_LOG_ERROR("%s: the host arenas and the fixed pinned host memory do not fit the nodes, not even segmented: %.1f MiB mapped weights, %.1f MiB pinned host buffers\n",
                __func__, (double) fixed_mapped / 1024.0/1024.0, (double) fixed_pinned / 1024.0/1024.0);
            for (size_t n = 0; n < n_nodes_all; n++) {
                GGML_LOG_ERROR("%s:   NUMA node %d: %.1f MiB needed, %.1f MiB of the physical capacity of %.1f MiB\n",
                    __func__, state.nodes[n], (double) need[n] / 1024.0/1024.0,
                    (double) state.cap_phys[n] / 1024.0/1024.0, (double) state.cap_phys[n] / 1024.0/1024.0);
            }
            fill_nodes(need, state.cap_phys);
            if (fail_node  != nullptr) {
                *fail_node = -1;
            }
            if (fail_bytes != nullptr) {
                *fail_bytes = (size_t) need_total;
            }
            if (fail_avail != nullptr) {
                *fail_avail = cap_phys_tot;
            }
            return -1;
        }

        state.fixed.segmented = true;
        state.fixed.node_w    = node_w;
        state.fixed.node_p    = node_p;
        state.seg             = std::move(seg);
        state.seg_index.assign(n_devices, 0);
        state.seg_left.assign(n_devices, std::vector<int64_t>());
        for (size_t d = 0; d < n_devices; d++) {
            for (const ggml_cuda_numa_plan::segment_entry & e : state.seg[d]) {
                state.seg_left[d].push_back(e.bytes);
            }
        }

        GGML_LOG_DEBUG("%s: the plan of one node per device does not hold the arenas and the fixed pinned host memory, the arenas are placed per tensor over the nodes\n",
            __func__);
        GGML_LOG_DEBUG("%s:   %.1f MiB mapped weights on node %d, %.1f MiB pinned host buffers on node %d, %.1f MiB of per-tensor slack on every node\n",
            __func__, (double) fixed_mapped / 1024.0/1024.0, state.nodes[node_w],
            (double) fixed_pinned / 1024.0/1024.0, state.nodes[node_p], (double) slack / 1024.0/1024.0);
        for (size_t d = 0; d < n_devices; d++) {
            if (state.seg[d].empty()) {
                continue;
            }
            std::string parts;
            for (const ggml_cuda_numa_plan::segment_entry & s : state.seg[d]) {
                parts += (parts.empty() ? "node " : " + node ") + std::to_string(state.nodes[s.node]) +
                    " " + std::to_string(s.bytes/1024/1024) + " MiB";
            }
            GGML_LOG_INFO("%s:   device %d -> %s\n", __func__, (int) d, parts.c_str());
        }
        for (size_t n = 0; n < n_nodes_all; n++) {
            int64_t left_n = state.cap_phys[n];
            left_n -= (n == (size_t) node_w ? fixed_mapped : 0);
            left_n -= (n == (size_t) node_p ? fixed_pinned : 0);
            left_n -= slack;
            for (size_t d = 0; d < n_devices; d++) {
                for (const ggml_cuda_numa_plan::segment_entry & e : state.seg[d]) {
                    if (e.node == (int) n) {
                        left_n -= e.bytes;
                    }
                }
            }
            GGML_LOG_INFO("%s:   NUMA node %d: %.1f MiB of %.1f MiB of the physical capacity still free\n",
                __func__, state.nodes[n], (double) left_n / 1024.0/1024.0,
                (double) state.cap_phys[n] / 1024.0/1024.0);
        }
    }

    if (n_nodes != nullptr) {
        const size_t cap = *n_nodes;
        const size_t n_out = std::min(cap, n_nodes_all);

        std::vector<int64_t> placed = used;
        std::vector<int64_t> avail  = state.cap;
        if (state.fixed.segmented) {
            placed.assign(n_nodes_all, 0);
            avail  = state.cap_phys;
            for (size_t d = 0; d < state.seg.size(); d++) {
                for (const ggml_cuda_numa_plan::segment_entry & e : state.seg[d]) {
                    if (e.node >= 0 && (size_t) e.node < n_nodes_all) {
                        placed[e.node] += e.bytes;
                    }
                }
            }
        }
        for (size_t n = 0; n < n_out; n++) {
            if (node_bytes != nullptr) {
                node_bytes[n] = placed[n];
            }
            if (node_avail != nullptr) {
                node_avail[n] = avail[n];
            }
            if (node_ids != nullptr) {
                node_ids[n] = state.nodes[n];
            }
        }
        *n_nodes = n_out;
    }

    return 1;
}

#endif  

#if !defined(GGML_CUDA_MAPPED_NUMA)
int ggml_cuda_numa_prepare_host_plan(const size_t * dev_bytes, size_t n_dev) {
    GGML_UNUSED(dev_bytes);
    GGML_UNUSED(n_dev);
    return 1;
}

int ggml_cuda_numa_reserve(int device, size_t size) {
    GGML_UNUSED(device);
    GGML_UNUSED(size);
    return GGML_CUDA_NUMA_NODE_ANY;
}

void ggml_cuda_numa_release(int device, int node, size_t size) {
    GGML_UNUSED(device);
    GGML_UNUSED(node);
    GGML_UNUSED(size);
}

int ggml_cuda_numa_fixed_alloc(size_t size) {
    GGML_UNUSED(size);
    return GGML_CUDA_NUMA_NODE_ANY;
}

bool ggml_cuda_numa_bind_cpus(int node) {
    GGML_UNUSED(node);
    return false;
}

void ggml_cuda_numa_unbind_cpus(void) {
}

void * ggml_cuda_numa_host_alloc(int device, size_t size, int node) {
    GGML_UNUSED(device);
    if (node == GGML_CUDA_NUMA_NODE_FAIL) {
        return nullptr;
    }
#if defined(GGML_USE_MUSA)

    GGML_UNUSED(size);
    return nullptr;
#else
    void * host_ptr = nullptr;
    cudaError_t err = cudaHostAlloc(&host_ptr, size, cudaHostAllocMapped | cudaHostAllocPortable);
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        GGML_LOG_ERROR("%s: cudaHostAlloc of %.2f MiB failed: %s\n",
                       __func__, size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }
    return host_ptr;
#endif
}

int ggml_cuda_numa_pinned_host_node(void) {
    return GGML_CUDA_NUMA_NODE_ANY;
}

void ggml_cuda_numa_log_placement(const char * what) {
    GGML_UNUSED(what);
}

void ggml_cuda_numa_log_final_placement(void) {
}

static int ggml_backend_cuda_expert_check_host_nodes(
        const int * devices, const size_t * sizes, size_t n_alloc,
        int64_t fixed_mapped, int64_t fixed_pinned,
        int64_t * node_bytes, int64_t * node_avail, int * node_ids, size_t * n_nodes,
        int * fail_node, size_t * fail_bytes, int64_t * fail_avail,
        int ple_host_read) {
    GGML_UNUSED(devices);
    GGML_UNUSED(sizes);
    GGML_UNUSED(n_alloc);
    GGML_UNUSED(fixed_mapped);
    GGML_UNUSED(fixed_pinned);
    GGML_UNUSED(node_bytes);
    GGML_UNUSED(node_avail);
    GGML_UNUSED(node_ids);
    GGML_UNUSED(fail_node);
    GGML_UNUSED(fail_bytes);
    GGML_UNUSED(fail_avail);
    GGML_UNUSED(ple_host_read);
    if (n_nodes != nullptr) {
        *n_nodes = 0;
    }
    return 0;
}

static int ggml_backend_cuda_host_nodes_fit_query(
        const int * devices, const size_t * sizes, size_t n_alloc,
        int64_t fixed_mapped, int64_t fixed_pinned,
        int64_t * node_need, int64_t * node_avail, int64_t * node_free, int * node_ids, size_t * n_nodes) {
    GGML_UNUSED(devices);
    GGML_UNUSED(sizes);
    GGML_UNUSED(n_alloc);
    GGML_UNUSED(fixed_mapped);
    GGML_UNUSED(fixed_pinned);
    GGML_UNUSED(node_need);
    GGML_UNUSED(node_avail);
    GGML_UNUSED(node_free);
    GGML_UNUSED(node_ids);
    if (n_nodes != nullptr) {
        *n_nodes = 0;
    }
    return -1;
}
#endif

#if !defined(GGML_USE_MUSA)

struct ggml_backend_cuda_mapped_buffer_context {
    int device;
    int numa_node = GGML_CUDA_NUMA_NODE_ANY;

    bool numa_accounted = false;
    void * host_ptr = nullptr;
    void * dev_ptr  = nullptr;
    std::string name;

    ggml_backend_cuda_mapped_buffer_context(int device, int numa_node, void * host_ptr, void * dev_ptr, bool numa_accounted, const char * suffix) :
        device(device), numa_node(numa_node), numa_accounted(numa_accounted), host_ptr(host_ptr), dev_ptr(dev_ptr),
        name(GGML_CUDA_NAME + std::to_string(device) + suffix) {
    }

    ~ggml_backend_cuda_mapped_buffer_context() {
        if (host_ptr != nullptr) {
            CUDA_CHECK(cudaFreeHost(host_ptr));
        }
    }
};

static const char * ggml_backend_cuda_mapped_buffer_type_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_buffer_type_context * ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static void ggml_backend_cuda_mapped_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_mapped_buffer_context * ctx = (ggml_backend_cuda_mapped_buffer_context *)buffer->context;
#if defined(GGML_CUDA_MAPPED_NUMA)
    if (ctx->numa_accounted) {
        ggml_cuda_mapped_numa_unplace(ctx->device, ctx->numa_node, buffer->size);
    }
#endif
    ggml_cuda_host_pool_sub(GGML_CUDA_HOST_POOL_MAPPED, ctx->numa_node, buffer->size);
    delete ctx;
}

static void * ggml_backend_cuda_mapped_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_mapped_buffer_context * ctx = (ggml_backend_cuda_mapped_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

static char * ggml_backend_cuda_mapped_buffer_host_ptr(ggml_backend_cuda_mapped_buffer_context * ctx, const ggml_tensor * tensor) {
    return (char *) ctx->host_ptr + ((const char *) tensor->data - (const char *) ctx->dev_ptr);
}

static enum ggml_status ggml_backend_cuda_mapped_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_cuda_mapped_buffer_context * ctx = (ggml_backend_cuda_mapped_buffer_context *) buffer->context;

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        return GGML_STATUS_SUCCESS;
    }

    if (ggml_is_quantized(tensor->type) && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t original_size = ggml_nbytes(tensor);
        const size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size) {
            memset(ggml_backend_cuda_mapped_buffer_host_ptr(ctx, tensor) + original_size, 0, padded_size - original_size);
        }
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_mapped_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_cuda_mapped_buffer_context * ctx = (ggml_backend_cuda_mapped_buffer_context *) buffer->context;

    const bool bound = ggml_cuda_numa_bind_cpus(ctx->numa_node);
    memset(ggml_backend_cuda_mapped_buffer_host_ptr(ctx, tensor) + offset, value, size);
    if (bound) {
        ggml_cuda_numa_unbind_cpus();
    }
}

static void ggml_backend_cuda_mapped_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_mapped_buffer_context * ctx = (ggml_backend_cuda_mapped_buffer_context *) buffer->context;

    const bool bound = ggml_cuda_numa_bind_cpus(ctx->numa_node);
    memcpy(ggml_backend_cuda_mapped_buffer_host_ptr(ctx, tensor) + offset, data, size);
    if (bound) {
        ggml_cuda_numa_unbind_cpus();
    }
}

static void ggml_backend_cuda_mapped_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_mapped_buffer_context * ctx = (ggml_backend_cuda_mapped_buffer_context *) buffer->context;

    memcpy(data, ggml_backend_cuda_mapped_buffer_host_ptr(ctx, tensor) + offset, size);
}

static bool ggml_backend_cuda_mapped_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_backend_cuda_mapped_buffer_context * ctx = (ggml_backend_cuda_mapped_buffer_context *) buffer->context;

    if (ggml_backend_buffer_is_cuda(src->buffer)) {
        ggml_cuda_set_device(ctx->device);
        CUDA_CHECK(cudaMemcpyAsync(ggml_backend_cuda_mapped_buffer_host_ptr(ctx, dst), src->data, ggml_nbytes(src),
                                   cudaMemcpyDeviceToHost, cudaStreamPerThread));
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return true;
    }
    return false;
}

static void ggml_backend_cuda_mapped_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_cuda_mapped_buffer_context * ctx = (ggml_backend_cuda_mapped_buffer_context *) buffer->context;

    const bool bound = ggml_cuda_numa_bind_cpus(ctx->numa_node);
    memset(ctx->host_ptr, value, buffer->size);
    if (bound) {
        ggml_cuda_numa_unbind_cpus();
    }
}

static const ggml_backend_buffer_i ggml_backend_cuda_mapped_buffer_interface = {
      ggml_backend_cuda_mapped_buffer_free_buffer,
      ggml_backend_cuda_mapped_buffer_get_base,
      ggml_backend_cuda_mapped_buffer_init_tensor,
      ggml_backend_cuda_mapped_buffer_memset_tensor,
      ggml_backend_cuda_mapped_buffer_set_tensor,
      ggml_backend_cuda_mapped_buffer_get_tensor,
      NULL,
      NULL,
      ggml_backend_cuda_mapped_buffer_cpy_tensor,
      ggml_backend_cuda_mapped_buffer_clear,
      NULL,
};

static ggml_backend_buffer_t ggml_backend_cuda_mapped_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    ggml_cuda_set_device(buft_ctx->device);

    void * host_ptr = nullptr;
    cudaError_t err = cudaSuccess;
    int node = GGML_CUDA_NUMA_NODE_ANY;
#if defined(GGML_CUDA_MAPPED_NUMA)

    node = ggml_cuda_mapped_buffer_numa_node(buft_ctx->device, size);
    ggml_cuda_set_device(buft_ctx->device);
    host_ptr = ggml_backend_cuda_mapped_buffer_alloc_numa(buft_ctx->device, size, node);
#else
    err = cudaHostAlloc((void **) &host_ptr, size, cudaHostAllocMapped | cudaHostAllocPortable);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB of mapped host memory for device %d: cudaHostAlloc failed: %s\n",
                       __func__, size / 1024.0 / 1024.0, buft_ctx->device, cudaGetErrorString(err));
        return nullptr;
    }
#endif
    if (host_ptr == nullptr) {
        return nullptr;
    }

    void * dev_ptr = nullptr;
    err = cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        CUDA_CHECK(cudaFreeHost(host_ptr));
        GGML_LOG_ERROR("%s: device pointer for mapped host memory on device %d: cudaHostGetDevicePointer failed: %s\n",
                       __func__, buft_ctx->device, cudaGetErrorString(err));
        return nullptr;
    }

    ggml_backend_cuda_mapped_buffer_context * ctx = new ggml_backend_cuda_mapped_buffer_context(buft_ctx->device, node, host_ptr, dev_ptr, true, "_Mapped");
#if defined(GGML_CUDA_MAPPED_NUMA)
    ggml_cuda_mapped_numa_commit(buft_ctx->device, node, size);
    if (node >= 0) {
        GGML_LOG_INFO("%s: mapped host buffer for device %d: %.2f MiB on NUMA node %d\n",
                      __func__, buft_ctx->device, size / 1024.0 / 1024.0, node);
    } else {
        GGML_LOG_INFO("%s: mapped host buffer for device %d: %.2f MiB without a NUMA policy\n",
                      __func__, buft_ctx->device, size / 1024.0 / 1024.0);
    }
#endif

    ggml_cuda_host_pool_add(GGML_CUDA_HOST_POOL_MAPPED, node, size);

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_mapped_buffer_interface, ctx, size);
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_mapped_buffer_type_interface = {
      ggml_backend_cuda_mapped_buffer_type_name,
      ggml_backend_cuda_mapped_buffer_type_alloc_buffer,
      NULL,
      ggml_backend_cuda_buffer_type_get_alignment,
      NULL,  
      ggml_backend_cuda_buffer_type_get_alloc_size,
      NULL,
      NULL,
};

static ggml_backend_buffer_t ggml_backend_cuda_mapped_weights_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *) buft->context;

    if (size == 0) {
        ggml_backend_cuda_mapped_buffer_context * ctx =
            new ggml_backend_cuda_mapped_buffer_context(buft_ctx->device, GGML_CUDA_NUMA_NODE_ANY, nullptr, nullptr, false, "_Mapped_Weights");
        ggml_backend_buffer_t buffer = ggml_backend_buffer_init(buft, ggml_backend_cuda_mapped_buffer_interface, ctx, 0);

        ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        return buffer;
    }

    ggml_cuda_set_device(buft_ctx->device);

    const int node = ggml_cuda_numa_fixed_alloc(size);

    void * host_ptr = ggml_cuda_numa_host_alloc(buft_ctx->device, size, node);
    if (host_ptr == nullptr) {
        return nullptr;
    }

    void * dev_ptr = nullptr;
    cudaError_t err = cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0);
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        CUDA_CHECK(cudaFreeHost(host_ptr));
        GGML_LOG_ERROR("%s: device pointer for mapped host memory on device %d: cudaHostGetDevicePointer failed: %s\n",
                       __func__, buft_ctx->device, cudaGetErrorString(err));
        return nullptr;
    }

    if (node >= 0) {
        GGML_LOG_INFO("%s: mapped weights host buffer for device %d: %.2f MiB on NUMA node %d\n",
                      __func__, buft_ctx->device, size / 1024.0 / 1024.0, node);
    } else {
        GGML_LOG_INFO("%s: mapped weights host buffer for device %d: %.2f MiB without a NUMA policy\n",
                      __func__, buft_ctx->device, size / 1024.0 / 1024.0);
    }

    ggml_backend_cuda_mapped_buffer_context * ctx =
        new ggml_backend_cuda_mapped_buffer_context(buft_ctx->device, node, host_ptr, dev_ptr, false, "_Mapped_Weights");

    ggml_cuda_host_pool_add(GGML_CUDA_HOST_POOL_MAPPED, node, size);

    ggml_backend_buffer_t buffer = ggml_backend_buffer_init(buft, ggml_backend_cuda_mapped_buffer_interface, ctx, size);

    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    return buffer;
}

static size_t ggml_backend_cuda_mapped_weights_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    GGML_UNUSED(buft);
    return ggml_nbytes(tensor);
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_mapped_weights_buffer_type_interface = {
      ggml_backend_cuda_mapped_buffer_type_name,
      ggml_backend_cuda_mapped_weights_buffer_type_alloc_buffer,
      NULL,
      ggml_backend_cuda_buffer_type_get_alignment,
      NULL,  
      ggml_backend_cuda_mapped_weights_buffer_type_get_alloc_size,
      NULL,
      NULL,
};

ggml_backend_buffer_type_t ggml_backend_cuda_mapped_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_cuda_mapped_buffer_types[GGML_CUDA_MAX_DEVICES];

    static bool ggml_backend_cuda_mapped_buffer_type_initialized = false;

    if (!ggml_backend_cuda_mapped_buffer_type_initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_cuda_mapped_buffer_types[i] = {
                  ggml_backend_cuda_mapped_buffer_type_interface,
                  ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                  new ggml_backend_cuda_buffer_type_context{i, GGML_CUDA_NAME + std::to_string(i) + "_Mapped"},
            };
        }
        ggml_backend_cuda_mapped_buffer_type_initialized = true;
    }

    return &ggml_backend_cuda_mapped_buffer_types[device];
}

ggml_backend_buffer_type_t ggml_backend_cuda_mapped_weights_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_cuda_mapped_weights_buffer_types[GGML_CUDA_MAX_DEVICES];

    static bool initialized = false;

    if (!initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_cuda_buffer_type_context * ctx = new ggml_backend_cuda_buffer_type_context{i, GGML_CUDA_NAME + std::to_string(i) + "_Mapped_Weights"};
            ctx->mapped_weights = true;
            ggml_backend_cuda_mapped_weights_buffer_types[i] = {
                  ggml_backend_cuda_mapped_weights_buffer_type_interface,
                  ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                  ctx,
            };
        }
        initialized = true;
    }

    return &ggml_backend_cuda_mapped_weights_buffer_types[device];
}

static bool ggml_backend_buft_is_cuda_mapped(ggml_backend_buffer_type_t buft);

static bool ggml_backend_buft_is_cuda_mapped_weights(ggml_backend_buffer_type_t buft) {
    return buft != nullptr && buft->iface.get_name == ggml_backend_cuda_mapped_buffer_type_name &&
        ((ggml_backend_cuda_buffer_type_context *) buft->context)->mapped_weights;
}

static ggml_backend_buffer_type_t ggml_backend_cuda_dev_mapped_weights_buft(ggml_backend_dev_t dev) {
    ggml_backend_reg_t reg = dev != nullptr ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg != ggml_backend_cuda_reg()) {
        return nullptr;
    }
    const size_t n_dev = ggml_backend_reg_dev_count(reg);
    for (size_t i = 0; i < n_dev; ++i) {
        if (ggml_backend_reg_dev_get(reg, i) == dev) {
            return ggml_backend_cuda_mapped_weights_buffer_type((int) i);
        }
    }
    return nullptr;
}

#else  

ggml_backend_buffer_type_t ggml_backend_cuda_mapped_buffer_type(int device) {
    GGML_UNUSED(device);
    return nullptr;
}

ggml_backend_buffer_type_t ggml_backend_cuda_mapped_weights_buffer_type(int device) {
    GGML_UNUSED(device);
    return nullptr;
}

static bool ggml_backend_buft_is_cuda_mapped_weights(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return false;
}

static ggml_backend_buffer_type_t ggml_backend_cuda_dev_mapped_weights_buft(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return nullptr;
}

#endif  

static bool ggml_backend_buft_is_cuda_mapped(ggml_backend_buffer_type_t buft) {
#if defined(GGML_USE_MUSA)
    GGML_UNUSED(buft);
    return false;
#else
    return buft->iface.get_name == ggml_backend_cuda_mapped_buffer_type_name;
#endif
}

static bool ggml_cuda_tensor_is_mapped(const ggml_tensor * t) {
    return t != nullptr && t->buffer != nullptr && ggml_backend_buft_is_cuda_mapped(t->buffer->buft);
}

static bool ggml_backend_buft_is_cuda_expert(ggml_backend_buffer_type_t buft) {
    return ggml_cuda_expert_buft_is_expert(buft);
}

static bool ggml_backend_buft_is_cuda_mapped_or_expert(ggml_backend_buffer_type_t buft) {
    return ggml_backend_buft_is_cuda_mapped(buft) || ggml_backend_buft_is_cuda_expert(buft);
}

extern const ggml_backend_buffer_type_i ggml_backend_cuda_expert_buffer_type_interface;

static ggml_backend_buffer_type_t ggml_backend_cuda_expert_buffer_type(int device) {
    if (!ggml_cuda_expert_supported() || device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_cuda_expert_buffer_types[GGML_CUDA_MAX_DEVICES];
    static bool ggml_backend_cuda_expert_buffer_type_initialized = false;

    if (!ggml_backend_cuda_expert_buffer_type_initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_cuda_expert_buffer_types[i] = {
                  ggml_backend_cuda_expert_buffer_type_interface,
                  ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                  new ggml_backend_cuda_buffer_type_context{i, GGML_CUDA_NAME + std::to_string(i) + "_Experts"},
            };
        }
        ggml_backend_cuda_expert_buffer_type_initialized = true;
    }

    return &ggml_backend_cuda_expert_buffer_types[device];
}

/// kernels

typedef void (*ggml_cuda_op_mul_mat_t)(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

static __global__ void k_compute_batched_ptrs(
        const void * src0_as_f16, const void * src1_as_f16, char * dst,
        const void ** ptrs_src, void ** ptrs_dst,
        int64_t ne12, int64_t ne13,
        int64_t ne23,
        size_t  nb02, size_t  nb03,
        size_t  nb12, size_t  nb13,
        size_t  nbd2, size_t  nbd3,
        int64_t r2,   int64_t r3) {
    const int64_t i13 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i12 = blockIdx.y * blockDim.y + threadIdx.y;

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    ptrs_src[0*ne23 + i12 + i13*ne12] = (const char *) src0_as_f16 + i02*nb02 + i03*nb03;
    ptrs_src[1*ne23 + i12 + i13*ne12] = (const char *) src1_as_f16 + i12*nb12 + i13*nb13;
    ptrs_dst[0*ne23 + i12 + i13*ne12] = (      char *)         dst + i12*nbd2 + i13*nbd3;
}

// Type traits for mapping ggml types to CUDA/cuBLAS types
template<ggml_type T>
struct batched_mul_mat_traits;

template<>
struct batched_mul_mat_traits<GGML_TYPE_F32> {
    using cuda_type = float;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_32F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F32;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp32_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp32_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_BF16> {
    using cuda_type = nv_bfloat16;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_16BF;
    static inline const ggml_type ggml_type_val = GGML_TYPE_BF16;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_bf16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_bf16_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_F16> {
    using cuda_type = half;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
    static inline const cudaDataType_t data_type = CUDA_R_16F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F16;
    static inline const half alpha = 1.0;
    static inline const half beta = 0.0;
    static inline const void* get_alpha() { static const half val = alpha; return &val; }
    static inline const void* get_beta() { static const half val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp16_nc_cuda(src_type); }
};

struct hc_half_cache {
    const ggml_tensor * source = nullptr;
    half * storage = nullptr;
    size_t capacity = 0;
    cudaStream_t stream = nullptr;
    unsigned hits = 0;
    bool overlaps(const ggml_tensor * t) const {
        if (!source || !t || !t->data) return false;
        const uintptr_t a = (uintptr_t) source->data, b = (uintptr_t) t->data;
        return a <= b ? b-a < ggml_nbytes(source) : a-b < ggml_nbytes(t);
    }
};
static thread_local hc_half_cache * hc_active_cache = nullptr;
static const half * use_half(const ggml_tensor * src, cudaStream_t stream) {
    auto * c = hc_active_cache;
    if (!c || !c->storage || c->stream != stream || src->type != GGML_TYPE_F32 || !ggml_is_contiguous(src) ||
            (size_t) ggml_nelements(src) > c->capacity || strncmp(src->name,"hc_mixed",8) != 0) return nullptr;
    if (c->source == src) { ++c->hits; return c->storage; }
    ggml_get_to_fp16_cuda(GGML_TYPE_F32)(src->data,c->storage,ggml_nelements(src),stream);
    c->source = src;
    return c->storage;
}
template<ggml_type compute_type>
static void ggml_cuda_mul_mat_cublas_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    using traits = batched_mul_mat_traits<compute_type>;
    using cuda_t = typename traits::cuda_type;

    // F32 chunks can have padding between rows to preserve the original destination stride.
    GGML_ASSERT(ggml_is_contiguous(dst) ||
        (compute_type == GGML_TYPE_F32 && ggml_is_contiguous_1(dst)));

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t ldc = nb1 / sizeof(float);
    const int64_t ne_dst = ggml_nelements(dst);
    cudaStream_t main_stream = ctx.stream();
    cublasHandle_t cublas_h = ctx.cublas_handle();

    const size_t src0_ts = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == src0_ts);
    int64_t s01 = nb01 / src0_ts;
    int64_t s02 = nb02 / src0_ts;
    int64_t s03 = nb03 / src0_ts;

    const size_t src1_ts = ggml_type_size(src1->type);
    GGML_ASSERT(nb10 == src1_ts);
    int64_t s11 = nb11 / src1_ts;
    int64_t s12 = nb12 / src1_ts;
    int64_t s13 = nb13 / src1_ts;

    float * dst_ddf = (float *) dst->data;

    const cuda_t * src0_ptr = nullptr;
    const cuda_t * src1_ptr = nullptr;

    ggml_cuda_pool_alloc<cuda_t> src0_alloc(ctx.pool());
    ggml_cuda_pool_alloc<cuda_t> src1_alloc(ctx.pool());

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    if (src0->type == compute_type) {
        src0_ptr = (const cuda_t *) src0->data;
    } else {
        src0_alloc.alloc(ggml_nelements(src0));

        if (ggml_is_contiguously_allocated(src0)) {
            const auto convert_func = traits::convert(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ggml_nelements(src0), main_stream);
            const size_t src0_bs = ggml_blck_size(src0->type);
            s01 *= src0_bs;
            s02 *= src0_bs;
            s03 *= src0_bs;
        } else {
            const auto convert_func = traits::convert_nc(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ne00, ne01, ne02, ne03, s01, s02, s03, main_stream);
            s01 = ne00;
            s02 = ne01*s01;
            s03 = ne02*s02;
            is_src0_cont_2 = true;
        }
        src0_ptr = src0_alloc.get();
    }

    const half * shared_half = compute_type == GGML_TYPE_F16 ? use_half(src1,main_stream) : nullptr;
    if (shared_half) {
        src1_ptr = (const cuda_t *) shared_half;
    } else if (src1->type == compute_type) {
        src1_ptr = (const cuda_t *) src1->data;
    } else {
        src1_alloc.alloc(ggml_nelements(src1));

        if (ggml_is_contiguously_allocated(src1)) {
            const auto convert_func = traits::convert(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ggml_nelements(src1), main_stream);
            const size_t src1_bs = ggml_blck_size(src1->type);
            s11 *= src1_bs;
            s12 *= src1_bs;
            s13 *= src1_bs;
        } else {
            const auto convert_func = traits::convert_nc(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ne10, ne11, ne12, ne13, s11, s12, s13, main_stream);
            s11 = ne10;
            s12 = ne11*s11;
            s13 = ne12*s12;
            is_src1_cont_2 = true;
        }
        src1_ptr = src1_alloc.get();
    }

    ggml_cuda_pool_alloc<cuda_t> dst_temp(ctx.pool());
    char * dst_ptr;
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    cublasComputeType_t cu_compute_type = traits::compute_type;
    cudaDataType_t cu_data_type = traits::data_type;
    cudaDataType_t cu_data_type_a = traits::data_type;
    cudaDataType_t cu_data_type_b = traits::data_type;
    const void * alpha = traits::get_alpha();
    const void * beta = traits::get_beta();

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    bool prefer_f32_output = false;
    if (compute_type == GGML_TYPE_F16) {
        prefer_f32_output = cc == GGML_CUDA_CC_VOLTA || GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_CDNA(cc);
    } else if (compute_type == GGML_TYPE_BF16) {
        prefer_f32_output = !GGML_CUDA_CC_IS_RDNA3(cc) && !GGML_CUDA_CC_IS_CDNA(cc);
    }

    if (prefer_f32_output) {
        dst_ptr = (char *) dst_ddf;
        cu_compute_type = batched_mul_mat_traits<GGML_TYPE_F32>::compute_type;
        cu_data_type = batched_mul_mat_traits<GGML_TYPE_F32>::data_type;
        alpha = batched_mul_mat_traits<GGML_TYPE_F32>::get_alpha();
        beta = batched_mul_mat_traits<GGML_TYPE_F32>::get_beta();
    } else {
        if constexpr (compute_type == GGML_TYPE_F32) {
            dst_ptr = (char *) dst_ddf;  // Direct F32 output
        } else {
            dst_ptr = (char *) dst_temp.alloc(ne_dst);
            nbd2 /= sizeof(float) / sizeof(cuda_t);
            nbd3 /= sizeof(float) / sizeof(cuda_t);
        }
    }

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    // Theoretically cublasGemmStridedBatchedEx would always work, even for a single matrix.
    // However, for some old NVIDIA and AMD GPUs the strided/Ex GEMM is much slower,
    //     probably because the internal kernel selection logic is suboptimal.
    if (compute_type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    (const float *) alpha, (const float *) src0_ptr, s01,
                                           (const float *) src1_ptr, s11,
                    (const float *) beta,  (float       *)  dst_ptr, ldc));
    } else if (ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr, cu_data_type_a, s01,
                           src1_ptr, cu_data_type_b, s11,
                    beta,   dst_ptr, cu_data_type,   ldc,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
        // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
        const int64_t sma = ne02 == 1 ? s03 : s02;
        const int64_t smb = ne12 == 1 ? s13 : s12;

        // there is no broadcast and src0, src1 are contiguous across dims 2, 3
        // use cublasGemmStridedBatchedEx
        CUBLAS_CHECK(
        cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, src0_ptr, cu_data_type_a, s01, sma,     // strideA
                       src1_ptr, cu_data_type_b, s11, smb,     // strideB
                beta,   dst_ptr, cu_data_type,   ldc, ne1*ldc, // strideC
                ne12*ne13,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        // use cublasGemmBatchedEx
        const int64_t ne23 = ne12*ne13;

        ggml_cuda_pool_alloc<const void *> ptrs_src(ctx.pool(), 2*ne23);
        ggml_cuda_pool_alloc<      void *> ptrs_dst(ctx.pool(), 1*ne23);

        const size_t src_type_size = sizeof(cuda_t);

        const int threads_x = 16;
        const int threads_y = 16;
        const dim3 block_dims(threads_x, threads_y);

        const dim3 grid_dims(
            (ne13 + threads_x - 1) / threads_x,
            (ne12 + threads_y - 1) / threads_y
        );
        k_compute_batched_ptrs<<<grid_dims, block_dims, 0, main_stream>>>(
                src0_ptr, src1_ptr, dst_ptr,
                ptrs_src.get(), ptrs_dst.get(),
                ne12, ne13,
                ne23,
                s02*src_type_size, s03*src_type_size,
                s12*src_type_size, s13*src_type_size,
                nbd2, nbd3,
                r2, r3);

        CUDA_CHECK(cudaGetLastError());

        CUBLAS_CHECK(
        cublasGemmBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, (const void **) (ptrs_src.get() + 0*ne23), cu_data_type_a, s01,
                       (const void **) (ptrs_src.get() + 1*ne23), cu_data_type_b, s11,
                beta,  (      void **) (ptrs_dst.get() + 0*ne23), cu_data_type,   ldc,
                ne23,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // Convert output back to F32 if needed
    if (cu_data_type != CUDA_R_32F) {
        const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(traits::ggml_type_val);
        to_fp32_cuda(dst_temp.get(), dst_ddf, ne_dst, main_stream);
    }
}

static void ggml_cuda_mul_mat_cublas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const ggml_prec prec = (ggml_prec) ggml_get_op_params_i32(dst, 0);
    ggml_type compute_type = src0->type;
    if (ggml_is_quantized(compute_type)) {
        compute_type = fast_fp16_hardware_available(cc) ? GGML_TYPE_F16 : GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc)) {
        compute_type = GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_BF16 && !fast_bf16_hardware_available(cc)) {
        if (GGML_CUDA_CC_IS_AMD(cc) && src1->ne[1] > 32) {
            compute_type = GGML_TYPE_F32;
        }
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && src1->ne[1] > (cc >= GGML_CUDA_CC_VOLTA ? 8 : 128)) {
            compute_type = GGML_TYPE_F32;
        }
    }
    // F16 is the only compute type that can not satisfy a request for BF16
    if (prec == GGML_PREC_BF16 && compute_type == GGML_TYPE_F16) {
        compute_type = fast_bf16_hardware_available(cc) ? GGML_TYPE_BF16 : GGML_TYPE_F32;
    } else if (prec == GGML_PREC_F32) {
        compute_type = GGML_TYPE_F32;
    }

    const char * env_c = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
    if (env_c != nullptr) {
        std::string env_cpp = env_c;
        for (char & c : env_cpp) {
            c = std::tolower(c);
        }
        if (env_cpp == "f32" || env_cpp == "fp32") {
            compute_type = GGML_TYPE_F32;
        } else if (env_cpp == "f16" || env_cpp == "fp16") {
            compute_type = GGML_TYPE_F16;
        } else if (env_cpp == "bf16") {
            compute_type = GGML_TYPE_BF16;
        } else if (env_cpp != "auto") {
            GGML_LOG_WARN("%s: unknown value for GGML_CUDA_CUBLAS_COMPUTE_TYPE: %s", __func__, env_cpp.c_str());
        }
    }

    constexpr size_t max_src0_convert_size = 512ull * 1024 * 1024;
    const size_t src0_f32_size = ggml_nelements(src0) * sizeof(float);

    if (compute_type == GGML_TYPE_F32 &&
            (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
            src0_f32_size > max_src0_convert_size) {
        const size_t f32_row_size = src0_f32_size / src0->ne[1];
        const int64_t rows_per_chunk = std::max<int64_t>(1, (int64_t) (max_src0_convert_size / f32_row_size));

        if (rows_per_chunk < src0->ne[1]) {
            ggml_tensor src0_chunk = *src0;
            ggml_tensor dst_chunk = *dst;

            for (int64_t i01 = 0; i01 < src0->ne[1]; i01 += rows_per_chunk) {
                src0_chunk.ne[1] = std::min(rows_per_chunk, src0->ne[1] - i01);
                src0_chunk.data = (char *) src0->data + i01*src0->nb[1];

                dst_chunk.ne[0] = src0_chunk.ne[1];
                dst_chunk.data = (char *) dst->data + i01*dst->nb[0];

                ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, &src0_chunk, src1, &dst_chunk);
            }
            return;
        }
    }

    switch (compute_type) {
        case GGML_TYPE_F32:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_F16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

static bool ggml_cuda_mul_mat_cublas_compute_f16(const ggml_backend_cuda_context & ctx) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!fast_fp16_hardware_available(cc)) {
        return false;
    }
    return getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE") == nullptr;
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr,
                                          const ggml_tensor * ffn_up_scale = nullptr,
                                          const ggml_tensor * ffn_gate_scale = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;
    const bool has_scale = ffn_up_scale != nullptr || ffn_gate_scale != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }
    if (has_scale && (!ffn_up_scale || !ffn_gate_scale)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (ggml_cuda_q8_skinny_is_repacked(ffn_up->src[0]) || ggml_cuda_q8_skinny_is_repacked(ffn_gate->src[0]) ||
            ggml_cuda_q4k_skinny_is_repacked(ffn_up->src[0]) || ggml_cuda_q4k_skinny_is_repacked(ffn_gate->src[0])) {
        return false;
    }

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_bias_src   = has_scale ? ffn_up_scale   : ffn_up;
    const ggml_tensor * ffn_gate_bias_src = has_scale ? ffn_gate_scale : ffn_gate;
    const ggml_tensor * ffn_up_out        = has_bias ? ffn_up_bias     : ffn_up_bias_src;
    const ggml_tensor * ffn_gate_out      = has_bias ? ffn_gate_bias   : ffn_gate_bias_src;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_scale) {
        if (ffn_up_scale->op != GGML_OP_MUL || ffn_gate_scale->op != GGML_OP_MUL) {
            return false;
        }
        const bool up_has_mm   = ffn_up_scale->src[0] == ffn_up || ffn_up_scale->src[1] == ffn_up;
        const bool gate_has_mm = ffn_gate_scale->src[0] == ffn_gate || ffn_gate_scale->src[1] == ffn_gate;
        if (!up_has_mm || !gate_has_mm) {
            return false;
        }
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up_bias_src || ffn_up_bias->src[1] == ffn_up_bias_src;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate_bias_src || ffn_gate_bias->src[1] == ffn_gate_bias_src;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up_bias_src || ffn_gate_bias->src[0] != ffn_gate_bias_src) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    if (ggml_cuda_q8_skinny_is_repacked(src0) || ggml_cuda_q4k_skinny_is_repacked(src0)) {
        return false;
    }

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    use_mul_mat_vec_f = use_mul_mat_vec_f && ggml_cuda_should_use_mmvf(src0->type, cc, warp_size, src0->ne, src0->nb, is_mul_mat_id ? src1->ne[2] : src1->ne[1]);

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }

    return use_mul_mat_vec_f;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    if (ggml_cuda_q8_skinny_is_repacked(src0) || ggml_cuda_q4k_skinny_is_repacked(src0)) {
        return false;
    }

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    bool use_mul_mat_vec_q = ggml_is_quantized(src0->type) && !bad_padding_clear && src1->type == GGML_TYPE_F32 &&
                             dst->type == GGML_TYPE_F32 && src1->ne[1] <= MMVQ_MAX_BATCH_SIZE;

    // fusion is not universally faster on Pascal
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (cc <= GGML_CUDA_CC_PASCAL) {
        return false;
    }
    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > get_mmvq_mmid_max_batch(src0->type, cc)) {
        return false;
    }

    return use_mul_mat_vec_q;
}

static void ggml_cuda_mul_mat_q8_narrow(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
static void ggml_cuda_mul_mat_q4k_narrow(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

static bool ggml_cuda_match_shared_expert(const ggml_cgraph * graph, int routed_idx, int shared_idx) {
    if (routed_idx + 2 >= graph->n_nodes || shared_idx + 2 >= graph->n_nodes || shared_idx < routed_idx + 3) {
        return false;
    }
    const int nodes[] = { routed_idx, routed_idx + 1, routed_idx + 2, shared_idx, shared_idx + 1, shared_idx + 2 };
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU,
                           GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int outputs[] = { routed_idx + 2, shared_idx + 2 };
    if (!ggml_can_fuse_subgraph_ext(graph, nodes, 6, ops, outputs, 2)) {
        return false;
    }

    const ggml_tensor * routed = graph->nodes[routed_idx + 2];
    const ggml_tensor * shared = graph->nodes[shared_idx + 2];
    const ggml_tensor * gate = routed->src[0];
    const ggml_tensor * up = routed->src[1];
    const ggml_tensor * shared_gate = shared->src[0];
    const ggml_tensor * shared_up = shared->src[1];
    const auto is_pair = [&](const ggml_tensor * a, const ggml_tensor * b, int idx) {
        return (a == graph->nodes[idx] && b == graph->nodes[idx + 1]) ||
               (b == graph->nodes[idx] && a == graph->nodes[idx + 1]);
    };
    // only batch-size independent checks here: graph_optimize must produce the same graph topology for every ubatch
    // size, otherwise ggml-alloc has to re-reserve (and the scheduler to synchronize) at runtime.
    // the MMVQ batch size check is done in ggml_cuda_try_fuse
    if (!is_pair(gate, up, routed_idx) || !is_pair(shared_gate, shared_up, shared_idx) ||
            !ggml_cuda_should_fuse_mul_mat(up, gate, routed) ||
            !ggml_cuda_should_fuse_mul_mat(shared_up, shared_gate, shared) ||
            !up->src[0]->buffer ||
            !ggml_is_quantized(up->src[0]->type)) {
        return false;
    }
    const ggml_tensor * input = up->src[1];
    const ggml_tensor * weight = up->src[0];
    const ggml_tensor * shared_weight = shared_up->src[0];
    if (input->op != GGML_OP_RESHAPE || input->src[0] != shared_up->src[1] ||
            input->ne[1] != 1 || input->ne[3] != 1 || !ggml_is_contiguous(input) ||
            !ggml_is_contiguous(shared_up->src[1]) || !ggml_is_matrix(shared_up->src[1]) ||
            weight->type != shared_weight->type || weight->ne[0] != shared_weight->ne[0] ||
            weight->ne[1] != shared_weight->ne[1] || weight->nb[1] != shared_weight->nb[1] || weight->ne[3] != 1 ||
            !ggml_is_matrix(shared_weight) || !ggml_is_contiguous(shared_weight) ||
            !ggml_is_contiguous(shared_gate->src[0]) || !ggml_is_contiguous(routed) || !ggml_is_contiguous(shared)) {
        return false;
    }
    if (shared_weight->op != GGML_OP_NONE || shared_gate->src[0]->op != GGML_OP_NONE ||
            ggml_get_glu_op(routed) != ggml_get_glu_op(shared) ||
            ggml_get_op_params_f32(routed, 3) != ggml_get_op_params_f32(shared, 3)) {
        return false;
    }
    return true;
}

static void ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS

    if (ggml_cuda_op_mul_mat_use_fwht(dst) && ggml_cuda_op_fwht(ctx, src1, dst)) {
        return;
    }

    if (ggml_cuda_q8_skinny_is_repacked(src0)) {
        ggml_cuda_mul_mat_q8_narrow(ctx, src0, src1, dst);
        return;
    }

    if (ggml_cuda_q4k_skinny_is_repacked(src0)) {
        ggml_cuda_mul_mat_q4k_narrow(ctx, src0, src1, dst);
        return;
    }

    if constexpr (GGML_CUDA_FP8_SM70_COMPILED) {
        if (src0->type == GGML_TYPE_F8_E4M3) {

            ggml_cuda_mul_mat_fp8_sm70(ctx, src0, src1, dst);
            return;
        }
    }

    // If src0 is a temporary compute buffer it may have some padding that needs to be cleared for mul_mat_vec_q or mul_mat_q.
    // But if src0 is also a view of another tensor then this cannot be done safely because it may overwrite valid tensor data.
    // Therefore, in such cases use cuBLAS.
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
    if (bad_padding_clear || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
        return;
    }

    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;

    if (ggml_cuda_should_use_mmvf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11)) {
        // The custom F16 vector kernel can be used over batched cuBLAS GEMM.
        // But this is only faster for GPUs without tensor cores or with a thin src0 matrix (particularly KQV in attention)
        ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
        return;
    }
    // A transposed vector can still use MMVQ (i.e. ne01 == 1)
    if (ne01 == 1 && ne11 > MMVF_MAX_BATCH_SIZE && ne2 == 1 && ne3 == 1
            && src0->type == GGML_TYPE_F32
            && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
            && ggml_cuda_should_use_mmvf(src1->type, cc, warp_size, src1->ne, src1->nb, /*ne11 =*/ 1)) {
        ggml_tensor dst_vec = *dst;
        dst_vec.ne[0] = ne11;
        dst_vec.ne[1] = 1;
        dst_vec.nb[1] = dst_vec.nb[0]*ne11;
        dst_vec.nb[2] = dst_vec.nb[1];
        dst_vec.nb[3] = dst_vec.nb[1];
        ggml_cuda_mul_mat_vec_f(ctx, src1, src0, nullptr, &dst_vec);
        return;
    }
    if (ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false)) {
        ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst);
        return;
    }
    if (ggml_cuda_should_use_mmvq(src0->type, cc, ne11)) {
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst);
        return;
    }
    if (ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0)) {
        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst);
        return;
    }

    if (ggml_cuda_tensor_is_mapped(src0) && ggml_cuda_mmq_supports_type(src0->type)) {
        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst);
        return;
    }
    ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
}

static void ggml_cuda_mul_mat_q8_narrow(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (ggml_cuda_q8_skinny_mul_mat(ctx, src0, src1, dst, ggml_cuda_q8_skinny_is_repacked(src0) && src1->ne[1] <= 64 ? use_half(src1, ctx.stream()) : nullptr)) {
        return;
    }

    const int64_t k = src0->ne[0];
    const int64_t n = src0->ne[1];
    ggml_cuda_pool_alloc<half> src0_f16(ctx.pool(), ggml_nelements(src0));
    ggml_cuda_q8_skinny_to_f16(src0, src0_f16.get(), ctx.stream());

    ggml_tensor src0_tmp = *src0;
    src0_tmp.type = GGML_TYPE_F16;
    src0_tmp.data = src0_f16.get();
    src0_tmp.extra = nullptr;
    src0_tmp.nb[0] = sizeof(half);
    src0_tmp.nb[1] = src0_tmp.nb[0] * k;
    src0_tmp.nb[2] = src0_tmp.nb[1] * n;
    src0_tmp.nb[3] = src0_tmp.nb[2];

    ggml_cuda_mul_mat(ctx, &src0_tmp, src1, dst);
}

static void ggml_cuda_mul_mat_q4k_narrow(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (ggml_cuda_q4k_skinny_mul_mat(ctx, src0, src1, dst)) {
        return;
    }

    const int64_t k = src0->ne[0];
    const int64_t n = src0->ne[1];
    ggml_cuda_pool_alloc<half> src0_f16(ctx.pool(), ggml_nelements(src0));
    ggml_cuda_q4k_skinny_to_f16(src0, src0_f16.get(), ctx.stream());

    ggml_tensor src0_tmp = *src0;
    src0_tmp.type = GGML_TYPE_F16;
    src0_tmp.data = src0_f16.get();
    src0_tmp.extra = nullptr;
    src0_tmp.nb[0] = sizeof(half);
    src0_tmp.nb[1] = src0_tmp.nb[0] * k;
    src0_tmp.nb[2] = src0_tmp.nb[1] * n;
    src0_tmp.nb[3] = src0_tmp.nb[2];

    ggml_cuda_mul_mat(ctx, &src0_tmp, src1, dst);
}

static int64_t ggml_cuda_mul_mat_id_ncols_typ(const ggml_tensor * dst, const ggml_tensor * src1, const int64_t n_expert_used, const int cc) {
    const int64_t n_experts = ggml_cuda_mul_mat_id_n_expert_density(dst);
    if (cc != GGML_CUDA_CC_VOLTA || n_experts == 0) {
        return src1->ne[2];
    }
    return (src1->ne[2]*n_expert_used + n_experts - 1) / n_experts;
}

static bool ggml_cuda_mul_mat_id_use_mmvq(const ggml_tensor * dst, const int cc) {
    return dst->ne[2] <= get_mmvq_mmid_max_batch(dst->src[0]->type, cc);
}

static bool ggml_cuda_mul_mat_id_swiglu_mmvq(const ggml_tensor * dst, const int cc) {
    if (ggml_mul_mat_id_get_epilogue(dst) != GGML_MUL_MAT_ID_EPILOGUE_SWIGLU) {
        return false;
    }
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    return ggml_is_quantized(src0->type) &&
           (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16) &&
           ggml_cuda_mul_mat_id_use_mmvq(dst, cc);
}

// [TAG_MUL_MAT_ID_CUDA_GRAPHS]

static bool ggml_cuda_expert_mmid_stages(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * ids  = dst->src[2];

    ggml_cuda_expert_table ex_table;
    if (!ggml_cuda_expert_table_get(src0, &ex_table) || !ex_table.has_stage) {
        return false;
    }

    ggml_tensor dst_f32  = *dst;
    ggml_tensor src1_f32 = *dst->src[1];
    ggml_tensor * src1   = dst_f32.src[1];

    const bool to_fused = ggml_cuda_fused_expert_mul_mat_id_supported(dst, cc) &&
        !ggml_cuda_mul_mat_id_swiglu_mmvq(dst, cc);
    if (src1->type == GGML_TYPE_F16 && !to_fused) {

        src1_f32.type   = GGML_TYPE_F32;
        src1_f32.nb[0] = sizeof(float);
        src1_f32.nb[1] = src1_f32.nb[0]*src1_f32.ne[0];
        src1_f32.nb[2] = src1_f32.nb[1]*src1_f32.ne[1];
        src1_f32.nb[3] = src1_f32.nb[2]*src1_f32.ne[2];
        src1 = &src1_f32;
    }
    dst_f32.src[1] = src1;

    if (ggml_cuda_mul_mat_id_use_mmvq(&dst_f32, cc)) {

        return false;
    }

    if (ggml_cuda_fused_expert_mul_mat_id_supported(&dst_f32, cc)) {
        return true;
    }
    if (ggml_cuda_moe_grouped_mul_mat_id_supported(&dst_f32, cc)) {
        return true;
    }
    return ggml_cuda_should_use_mmq(src0->type, cc,
        ggml_cuda_mul_mat_id_ncols_typ(&dst_f32, src1, ids->ne[0], cc), src0->ne[2]);
}

// returns true when ggml_cuda_mul_mat_id takes the fallback path that requires stream synchronization
// [TAG_MUL_MAT_ID_CUDA_GRAPHS]
static bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    const bool mmid_swiglu = ggml_mul_mat_id_get_epilogue(dst) == GGML_MUL_MAT_ID_EPILOGUE_SWIGLU;

    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) ||
        (!mmid_swiglu && dst->type != GGML_TYPE_F32)) {
        return true;
    }

    if (ggml_cuda_routing_trace_device_enabled()) {
        return true;
    }

    {
        ggml_cuda_expert_table ex_table;
        if (ggml_cuda_expert_table_get(src0, &ex_table) && ex_table.has_disk) {
            return true;
        }
    }

    if (ggml_cuda_expert_mmid_stages(dst, cc)) {
        return true;
    }

    if (mmid_swiglu) {

        return !ggml_cuda_mul_mat_id_swiglu_mmvq(dst, cc) &&
               !ggml_cuda_fused_expert_mul_mat_id_supported(dst, cc);
    }

    if (ggml_cuda_fused_expert_mul_mat_id_supported(dst, cc)) {
        return false;
    }
    if (ggml_cuda_moe_grouped_mul_mat_id_supported(dst, cc)) {
        return false;
    }

    if (ggml_is_quantized(src0->type)) {
        if (ggml_cuda_mul_mat_id_use_mmvq(dst, cc)) {
            return false;
        }
    } else if (dst->ne[2] <= MMVF_MAX_BATCH_SIZE && GGML_CUDA_CC_IS_AMD(cc)) {
        return false;
    }

    if (ggml_cuda_should_use_mmq(src0->type, cc, ggml_cuda_mul_mat_id_ncols_typ(dst, src1, ids->ne[0], cc), /*n_experts=*/src0->ne[2])) {
        return false;
    }

    if (ggml_cuda_should_use_mmf(src0->type, cc, WARP_SIZE, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
        return false;
    }

    if (ggml_cuda_tensor_is_mapped(src0) && ggml_cuda_mmq_supports_type(src0->type)) {
        return false;
    }

    return true;
}

static void ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16);

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    const bool mmid_swiglu = ggml_mul_mat_id_get_epilogue(dst) == GGML_MUL_MAT_ID_EPILOGUE_SWIGLU;
    if (mmid_swiglu && !ggml_cuda_mul_mat_id_swiglu_mmvq(dst, cc) &&
        !ggml_cuda_fused_expert_mul_mat_id_supported(dst, cc)) {
        GGML_ABORT("%s: MUL_MAT_ID with the SwiGLU epilogue is covered by neither the MMVQ mmid "
                   "kernel nor the fused-expert kernel: src0 %s ne [%lld, %lld, %lld], src1 %s ne "
                   "[%lld, %lld], ids ne [%lld], dst %s ne [%lld, %lld, %lld], cc 0x%x",
                   __func__, ggml_type_name(src0->type),
                   (long long) src0->ne[0], (long long) src0->ne[1], (long long) src0->ne[2],
                   ggml_type_name(src1->type), (long long) src1->ne[1], (long long) src1->ne[2],
                   (long long) ids->ne[0], ggml_type_name(dst->type),
                   (long long) dst->ne[0], (long long) dst->ne[1], (long long) dst->ne[2], cc);
    }

    ggml_cuda_pool_alloc<float> src1_f32_buf(ctx.pool());
    ggml_tensor src1_f32 = *src1;

    struct src1_f32_scope {
        ggml_tensor * dst;
        ggml_tensor * src1_orig;
        src1_f32_scope(ggml_tensor * dst) : dst(dst), src1_orig(dst->src[1]) {}
        void set(ggml_tensor * src1_f32) { dst->src[1] = src1_f32; }
        ~src1_f32_scope() { dst->src[1] = src1_orig; }
    } src1_f32_scope(dst);

    const bool mmid_to_fused = ggml_cuda_fused_expert_mul_mat_id_supported(dst, cc) &&
        !ggml_cuda_mul_mat_id_swiglu_mmvq(dst, cc);
    if (src1->type == GGML_TYPE_F16 && !mmid_to_fused) {
        src1_f32_buf.alloc(ggml_nelements(src1));
        if (ggml_is_contiguous(src1)) {
            ggml_get_to_fp32_cuda(GGML_TYPE_F16)(src1->data, src1_f32_buf.get(), ggml_nelements(src1), ctx.stream());
        } else {

            ggml_get_to_fp32_nc_cuda(GGML_TYPE_F16)(src1->data, src1_f32_buf.get(),
                src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
                src1->nb[1] / (int64_t) sizeof(half), src1->nb[2] / (int64_t) sizeof(half),
                src1->nb[3] / (int64_t) sizeof(half), ctx.stream());
        }
        CUDA_CHECK(cudaGetLastError());

        src1_f32.type   = GGML_TYPE_F32;
        src1_f32.data   = src1_f32_buf.get();
        src1_f32.nb[0] = sizeof(float);
        src1_f32.nb[1] = src1_f32.nb[0]*src1_f32.ne[0];
        src1_f32.nb[2] = src1_f32.nb[1]*src1_f32.ne[1];
        src1_f32.nb[3] = src1_f32.nb[2]*src1_f32.ne[2];
        src1 = &src1_f32;
        src1_f32_scope.set(&src1_f32);
    }

    GGML_TENSOR_BINARY_OP_LOCALS

    const ggml_cuda_expert_lut lut = ggml_cuda_mul_mat_id_lut(ctx, dst);

    ggml_cuda_expert_table ex_table;
    const bool is_expert_store = ggml_cuda_expert_table_get(src0, &ex_table);

    static std::mutex disk_window_mutex[GGML_CUDA_MAX_DEVICES];
    struct disk_window_lease {
        std::unique_lock<std::mutex> lock;
        cudaStream_t stream;
        ~disk_window_lease() { if (lock.owns_lock()) { CUDA_CHECK(cudaStreamSynchronize(stream)); } }
    } lease{std::unique_lock<std::mutex>(disk_window_mutex[ctx.device], std::defer_lock), ctx.stream()};
    if (is_expert_store && ex_table.has_disk) { lease.lock.lock(); }
    if (is_expert_store) {
        ggml_cuda_expert_note_reader(src0, ex_table.tensor_id, ctx.stream());
        ggml_cuda_expert_record_usage(src0, ids, lut, ctx.stream());
        ggml_cuda_expert_stats_tick(src0, ctx.stream());
    }

    ggml_cuda_routing_trace_record(src0, ids, ctx.stream());

    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]

    if ((dst->type == GGML_TYPE_F32 || mmid_swiglu) &&
        (src1->type == GGML_TYPE_F32 || ggml_cuda_fused_expert_mul_mat_id_supported(dst, cc))) {
        if (src1->type == GGML_TYPE_F32 && ggml_is_quantized(src0->type) && ggml_cuda_mul_mat_id_use_mmvq(dst, cc)) {

            const char * const * expert_ptrs = nullptr;
            if (is_expert_store && ids != nullptr && ex_table.has_disk) {

                expert_ptrs = ggml_cuda_expert_stage_prepare(src0, dst->ne[2], ids, lut, ctx.stream());
            } else if (is_expert_store && ids != nullptr && ex_table.has_stage) {
                expert_ptrs = ggml_cuda_expert_stage_prepare_decode(src0, ids, lut, ctx.stream());
            } else if (is_expert_store && ids != nullptr && !ex_table.uniform) {
                expert_ptrs = ex_table.main;
            }
            ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst, nullptr, expert_ptrs);
            return;
        } else if (!mmid_swiglu && src1->type == GGML_TYPE_F32 && ne2 <= MMVF_MAX_BATCH_SIZE && GGML_CUDA_CC_IS_AMD(cc)) {
            ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
            return;
        }

        const char * const * expert_ptrs = is_expert_store ? ex_table.main : nullptr;
        const bool staged = ggml_cuda_expert_mmid_stages(dst, cc);
        if (staged || (is_expert_store && ex_table.has_disk)) {

            expert_ptrs = ggml_cuda_expert_stage_prepare(src0, dst->ne[2], ids, lut, ctx.stream());
        }

        ggml_cuda_expert_stage_scope stage_scope(staged ? src0 : nullptr, ctx.stream());

        if (ggml_cuda_fused_expert_mul_mat_id(ctx, dst, expert_ptrs)) {
            return;
        }

        GGML_ASSERT(!mmid_swiglu);

        if (ggml_cuda_moe_grouped_mul_mat_id(ctx, dst, expert_ptrs)) {
            return;
        }

        if (ggml_cuda_should_use_mmq(src0->type, cc, ggml_cuda_mul_mat_id_ncols_typ(dst, src1, ids->ne[0], cc), /*n_experts=*/ne02)) {

            ggml_cuda_mul_mat_q(ctx, src0, src1, ids, dst,
                    is_expert_store && ex_table.uniform ? nullptr : expert_ptrs);
            return;
        }

        if (ggml_cuda_should_use_mmf(src0->type, cc, WARP_SIZE, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
            ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst);
            return;
        }

        if (ggml_cuda_tensor_is_mapped(src0) && ggml_cuda_mmq_supports_type(src0->type)) {
            ggml_cuda_mul_mat_q(ctx, src0, src1, ids, dst);
            return;
        }
    }

    // note: this path should not be reached when recording CUDA graphs, because it requires stream synchronization
    GGML_ASSERT(ggml_cuda_mul_mat_id_needs_sync(dst, cc));
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const ggml_type type_src1_sorted = (src0->type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc))
        || ggml_is_quantized(src0->type) ? GGML_TYPE_F32 : src0->type;
    const ggml_type type_dst_sorted  = GGML_TYPE_F32;
    const size_t ts_src1_sorted = ggml_type_size(type_src1_sorted);
    const size_t ts_dst_sorted  = ggml_type_size(type_dst_sorted);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;

    std::vector<int32_t> ids_to_sorted_host;
    ids_to_sorted_host.reserve(2*ne_get_rows);
    std::vector<int32_t> ids_from_sorted_host(ne_get_rows);

    ggml_cuda_pool_alloc<int32_t> ids_buf_dev(ctx.pool(), 2*ne_get_rows);

    std::vector<int32_t> tokens_per_expert(ne02);

    ggml_cuda_pool_alloc<char> src1_sorted(ctx.pool(), ne12*n_expert_used*ne10*ts_src1_sorted);

    ggml_cuda_pool_alloc<char>  dst_sorted(ctx.pool(), (ne2*n_expert_used + 1)* ne0*ts_dst_sorted);

    std::vector<char> ids_host(ggml_nbytes(ids));
    CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids->data, ggml_nbytes(ids), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int32_t zero_row = (int32_t) ne_get_rows;
    std::fill(ids_from_sorted_host.begin(), ids_from_sorted_host.end(), zero_row);

    for (int64_t i02 = 0; i02 < ne02; ++i02) { // expert matrices
        for (int64_t i12 = 0; i12 < ne12; ++i12) { // tokens
            for (int64_t iex = 0; iex < n_expert_used; ++iex) {
                const int32_t expert_to_use = *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);
                assert(expert_to_use >= 0);

                assert(ggml_mul_mat_id_is_expert_parallel(dst) || is_expert_store ||
                       expert_to_use < ne02);

                const int expert_local = expert_to_use >= 0 && expert_to_use < lut.n ? (int) lut.host[expert_to_use] : -1;
                if (expert_local == i02) {
                    ids_from_sorted_host[i12*n_expert_used + iex] = ids_to_sorted_host.size();
                    ids_to_sorted_host.push_back(i12*ne11 + iex % ne11);
                    tokens_per_expert[i02]++;
                    break;
                }
            }
        }
    }

    const int64_t n_matched = (int64_t) ids_to_sorted_host.size();
    GGML_ASSERT(n_matched <= ne_get_rows);
    if (!ggml_mul_mat_id_is_expert_parallel(dst)) {
        GGML_ASSERT(n_matched == ne_get_rows);
    }

    ids_to_sorted_host.insert(ids_to_sorted_host.end(), ids_from_sorted_host.begin(), ids_from_sorted_host.end());

    CUDA_CHECK(cudaMemcpyAsync(ids_buf_dev.ptr, ids_to_sorted_host.data(), ids_to_sorted_host.size()*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int32_t * ids_to_sorted   = ids_buf_dev.ptr;
    const int32_t * ids_from_sorted = ids_buf_dev.ptr + n_matched;

    get_rows_cuda(src1->data, src1->type, ids_to_sorted, src1_sorted.ptr, type_src1_sorted,
        ne10, nb11, nb12, nb13,
        n_matched, 1, 1, sizeof(int32_t), n_matched*sizeof(int32_t), n_matched*sizeof(int32_t),
        ne10*ts_src1_sorted, n_matched*ne10*ts_src1_sorted, n_matched*ne10*ts_src1_sorted, stream);
    CUDA_CHECK(cudaGetLastError());

    if (n_matched < ne_get_rows) {
        CUDA_CHECK(cudaMemsetAsync((char *) dst_sorted.ptr + zero_row*ne0*ts_dst_sorted, 0, ne0*ts_dst_sorted, stream));
    }

    char * src1_data_cur = (char *) src1_sorted.ptr;
    char *  dst_data_cur = (char *)  dst_sorted.ptr;
    for (int64_t i02 = 0; i02 < ne02; ++i02) {
        if (tokens_per_expert[i02] == 0) {
            continue;
        }

        ggml_tensor src0_slice = *src0;
        src0_slice.ne[2]    = 1;
        src0_slice.nb[3]    = src0_slice.nb[2];
        src0_slice.op       = GGML_OP_VIEW;
        src0_slice.view_src = dst->src[0]; // non-const pointer to src0

        GGML_ASSERT(!is_expert_store || ex_table.main_host != nullptr);

        src0_slice.data     = is_expert_store ? ex_table.main_host[i02]
                                              : (char *) src0->data + i02*nb02;

        ggml_tensor src1_slice;
        memset(&src1_slice, 0, sizeof(src1_slice));
        src1_slice.buffer = src1->buffer;
        src1_slice.type   = type_src1_sorted;
        src1_slice.ne[0]  = ne10;
        src1_slice.ne[1]  = tokens_per_expert[i02];
        src1_slice.ne[2]  = 1;
        src1_slice.ne[3]  = 1;
        src1_slice.nb[0]  = ts_src1_sorted;
        src1_slice.nb[1]  = src1_slice.ne[0] * src1_slice.nb[0];
        src1_slice.nb[2]  = src1_slice.ne[1] * src1_slice.nb[1];
        src1_slice.nb[3]  = src1_slice.ne[2] * src1_slice.nb[2];
        src1_slice.data   = src1_data_cur;

        ggml_tensor dst_slice;
        memset(&dst_slice, 0, sizeof(dst_slice));
        memcpy(dst_slice.op_params, dst->op_params, sizeof(dst_slice.op_params));
        dst_slice.buffer = dst->buffer;
        dst_slice.type   = type_dst_sorted;
        dst_slice.ne[0]  = ne0;
        dst_slice.ne[1]  = tokens_per_expert[i02];
        dst_slice.ne[2]  = 1;
        dst_slice.ne[3]  = 1;
        dst_slice.nb[0]  = ts_dst_sorted;
        dst_slice.nb[1]  = dst_slice.ne[0] * dst_slice.nb[0];
        dst_slice.nb[2]  = dst_slice.ne[1] * dst_slice.nb[1];
        dst_slice.nb[3]  = dst_slice.ne[2] * dst_slice.nb[2];
        dst_slice.data   = dst_data_cur;

        ggml_cuda_mul_mat(ctx, &src0_slice, &src1_slice, &dst_slice);
        CUDA_CHECK(cudaGetLastError());

        src1_data_cur += src1_slice.nb[2];
        dst_data_cur  +=  dst_slice.nb[2];
    }

    get_rows_cuda(dst_sorted.ptr, type_dst_sorted, ids_from_sorted, dst->data, dst->type,
        ne0, ne0*ts_dst_sorted, n_matched*ne0*ts_dst_sorted, n_matched*ne0*ts_dst_sorted,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        nb1, nb2, nb3, stream);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
struct cuda_ple_transfer {
    ggml_backend_buffer_t buffer;
    uint32_t * host;
    uint32_t * device;
    int device_id;
    uint32_t generation = 0;
};

static void cuda_ple_cpu_invalid(ggml_tensor *, int, int, void *) {
    GGML_ABORT("CUDA PLE wait node scheduled on CPU");
}

static cuda_ple_transfer * cuda_ple_node(const ggml_tensor * node) {
    if (node->op != GGML_OP_CUSTOM) { return nullptr; }
    ggml_custom_op_params params;
    memcpy(&params, node->op_params, sizeof(params));
    return params.fun == cuda_ple_cpu_invalid ? static_cast<cuda_ple_transfer *>(params.userdata) : nullptr;
}

static ggml_tensor * ggml_cuda_ple_create(ggml_backend_t backend, ggml_context * ctx,
        int64_t width, int64_t rows, void ** handle, void ** destination) {
    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_VOLTA) { return nullptr; }
    auto * buft = ggml_backend_cuda_mapped_buffer_type(cuda_ctx->device);
    auto * buffer = ggml_backend_buft_alloc_buffer(buft, 64 + size_t(width)*size_t(rows)*sizeof(float));
    if (!buffer) { return nullptr; }
    auto * mapped = static_cast<ggml_backend_cuda_mapped_buffer_context *>(buffer->context);
    auto * x = new cuda_ple_transfer{buffer, static_cast<uint32_t *>(mapped->host_ptr), static_cast<uint32_t *>(mapped->dev_ptr), cuda_ctx->device};
    std::fill_n(x->host, 16, 0u);
    *handle = x;
    *destination = x->host + 16;
    return ggml_custom_4d(ctx, GGML_TYPE_F32, width, rows, 1, 1, nullptr, 0, cuda_ple_cpu_invalid, 1, x);
}

static void ggml_cuda_ple_release(void * handle) {
    auto * x = static_cast<cuda_ple_transfer *>(handle);
    ggml_backend_buffer_free(x->buffer);
    delete x;
}

static bool ggml_cuda_ple_retired(void * handle) {
    const auto * x = static_cast<cuda_ple_transfer *>(handle);
    return ggml_cuda_ple::system_word(x->host[ggml_cuda_ple::consumed]).load(cuda::std::memory_order_acquire) == x->generation;
}

static void ggml_cuda_ple_begin(void * handle) {
    auto * x = static_cast<cuda_ple_transfer *>(handle);

    if (++x->generation == ggml_cuda_ple::failure_bit) {
        x->generation = 1;
    }
    ggml_cuda_ple::system_word(x->host[ggml_cuda_ple::ready]).store(0, cuda::std::memory_order_relaxed);
    ggml_cuda_ple::system_word(x->host[ggml_cuda_ple::consumed]).store(0, cuda::std::memory_order_relaxed);
    ggml_cuda_ple::system_word(x->host[ggml_cuda_ple::wanted]).store(x->generation, cuda::std::memory_order_release);
}

static void ggml_cuda_ple_publish(void * handle, bool ok) {
    const auto * x = static_cast<cuda_ple_transfer *>(handle);
    const auto status = x->generation | (ok ? 0 : ggml_cuda_ple::failure_bit);
    ggml_cuda_ple::system_word(x->host[ggml_cuda_ple::ready]).store(status, cuda::std::memory_order_release);
}
#endif

static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {

    if (dst->op != GGML_OP_MUL_MAT ||
            (dst->src[1] != nullptr && (ggml_cuda_q8_skinny_is_repacked(dst->src[1]) || ggml_cuda_q4k_skinny_is_repacked(dst->src[1])))) {
        for (int i = 0; i < GGML_MAX_SRC; ++i) {
            const ggml_tensor * src = dst->src[i];
            if (src == nullptr) {
                continue;
            }
            if (ggml_cuda_q8_skinny_is_repacked(src) || ggml_cuda_q4k_skinny_is_repacked(src) ||
                (src->view_src != nullptr && (ggml_cuda_q8_skinny_is_repacked(src->view_src) || ggml_cuda_q4k_skinny_is_repacked(src->view_src)))) {
                GGML_ABORT("%s: op %s reads a repacked tensor %s", __func__, ggml_op_name(dst->op), src->name);
            }
        }
    }

    switch (dst->op) {
        case GGML_OP_ARGMAX:
            ggml_cuda_argmax(ctx, dst);
            break;
        case GGML_OP_COUNT_EQUAL:
            ggml_cuda_count_equal(ctx, dst);
            break;
        case GGML_OP_REPEAT:
            ggml_cuda_op_repeat(ctx, dst);
            break;
        case GGML_OP_REPEAT_BACK:
            ggml_cuda_op_repeat_back(ctx, dst);
            break;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        case GGML_OP_CUSTOM: {
            auto * x = cuda_ple_node(dst);
            if (!x || x->device_id != ctx.device) { return false; }
            ggml_cuda_ple::wait_copy<<<1, 256, 0, ctx.stream()>>>(x->device,
                reinterpret_cast<const uint8_t *>(x->device + 16), static_cast<uint8_t *>(dst->data), ggml_nbytes(dst));
            break;
        }
#endif
        case GGML_OP_GET_ROWS:
            ggml_cuda_op_get_rows(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_BACK:
            ggml_cuda_op_get_rows_back(ctx, dst);
            break;
        case GGML_OP_SET_ROWS:
            ggml_cuda_op_set_rows(ctx, dst);
            break;
        case GGML_OP_SET:
            ggml_cuda_op_set(ctx, dst);
            break;
        case GGML_OP_DUP:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_CPY:
            ggml_cuda_cpy(ctx, dst->src[0], dst->src[1]);
            break;
        case GGML_OP_CONT:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_ADD:
        case GGML_OP_ADD1: // TODO: more efficient implementation
            ggml_cuda_op_add(ctx, dst);
            break;
        case GGML_OP_ADD_ID:
            ggml_cuda_op_add_id(ctx, dst);
            break;
        case GGML_OP_SUB:
            ggml_cuda_op_sub(ctx, dst);
            break;
        case GGML_OP_ACC:
            ggml_cuda_op_acc(ctx, dst);
            break;
        case GGML_OP_MUL:
            ggml_cuda_op_mul(ctx, dst);
            break;
        case GGML_OP_DIV:
            ggml_cuda_op_div(ctx, dst);
            break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_ABS:
                    ggml_cuda_op_abs(ctx, dst);
                    break;
                case GGML_UNARY_OP_SGN:
                    ggml_cuda_op_sgn(ctx, dst);
                    break;
                case GGML_UNARY_OP_NEG:
                    ggml_cuda_op_neg(ctx, dst);
                    break;
                case GGML_UNARY_OP_STEP:
                    ggml_cuda_op_step(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU:
                    ggml_cuda_op_gelu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SILU:
                    ggml_cuda_op_silu(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    ggml_cuda_op_gelu_erf(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    ggml_cuda_op_gelu_quick(ctx, dst);
                    break;
                case GGML_UNARY_OP_TANH:
                    ggml_cuda_op_tanh(ctx, dst);
                    break;
                case GGML_UNARY_OP_RELU:
                    ggml_cuda_op_relu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    ggml_cuda_op_sigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    ggml_cuda_op_hardsigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    ggml_cuda_op_hardswish(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXP:
                    ggml_cuda_op_exp(ctx, dst);
                    break;
                case GGML_UNARY_OP_ELU:
                    ggml_cuda_op_elu(ctx, dst);
                    break;
                case GGML_UNARY_OP_XIELU:
                    ggml_cuda_op_xielu(ctx, dst);
                    break;
                case GGML_UNARY_OP_FLOOR:
                    ggml_cuda_op_floor(ctx, dst);
                    break;
                case GGML_UNARY_OP_CEIL:
                    ggml_cuda_op_ceil(ctx, dst);
                    break;
                case GGML_UNARY_OP_ROUND:
                    ggml_cuda_op_round(ctx, dst);
                    break;
                case GGML_UNARY_OP_TRUNC:
                    ggml_cuda_op_trunc(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXPM1:
                    ggml_cuda_op_expm1(ctx, dst);
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    ggml_cuda_op_softplus(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_REGLU:
                    ggml_cuda_op_reglu(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU:
                    ggml_cuda_op_geglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU:
                    ggml_cuda_op_swiglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    ggml_cuda_op_swiglu_oai(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_ERF:
                    ggml_cuda_op_geglu_erf(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_QUICK:
                    ggml_cuda_op_geglu_quick(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    ggml_cuda_op_swiglu_clamp(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_NORM:
            ggml_cuda_op_norm(ctx, dst);
            break;
        case GGML_OP_GROUP_NORM:
            ggml_cuda_op_group_norm(ctx, dst);
            break;
        case GGML_OP_L2_NORM:
            ggml_cuda_op_l2_norm(ctx, dst);
            break;
        case GGML_OP_CONCAT:
            ggml_cuda_op_concat(ctx, dst);
            break;
        case GGML_OP_UPSCALE:
            ggml_cuda_op_upscale(ctx, dst);
            break;
        case GGML_OP_PAD:
            ggml_cuda_op_pad(ctx, dst);
            break;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_cuda_op_pad_reflect_1d(ctx, dst);
            break;
        case GGML_OP_ARANGE:
            ggml_cuda_op_arange(ctx, dst);
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_cuda_op_timestep_embedding(ctx, dst);
            break;
        case GGML_OP_LEAKY_RELU:
            ggml_cuda_op_leaky_relu(ctx, dst);
            break;
        case GGML_OP_SILU_BACK:
            ggml_cuda_op_silu_back(ctx, dst);
            break;
        case GGML_OP_RMS_NORM:
            ggml_cuda_op_rms_norm(ctx, dst);
            break;
        case GGML_OP_RMS_NORM_BACK:
            ggml_cuda_op_rms_norm_back(ctx, dst);
            break;
        case GGML_OP_MUL_MAT:
            ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);
            break;
        case GGML_OP_MUL_MAT_ID:
            ggml_cuda_mul_mat_id(ctx, dst);
            break;
        case GGML_OP_OUT_PROD:
            ggml_cuda_out_prod(ctx, dst);
            break;
        case GGML_OP_SCALE:
            ggml_cuda_op_scale(ctx, dst);
            break;
        case GGML_OP_SQR:
            ggml_cuda_op_sqr(ctx, dst);
            break;
        case GGML_OP_SQRT:
            ggml_cuda_op_sqrt(ctx, dst);
            break;
        case GGML_OP_SIN:
            ggml_cuda_op_sin(ctx, dst);
            break;
        case GGML_OP_COS:
            ggml_cuda_op_cos(ctx, dst);
            break;
        case GGML_OP_CLAMP:
            ggml_cuda_op_clamp(ctx, dst);
            break;
        case GGML_OP_LOG:
            ggml_cuda_op_log(ctx, dst);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
                break;
        case GGML_OP_DIAG:
            ggml_cuda_op_diag(ctx, dst);
            break;
        case GGML_OP_DIAG_MASK_INF:
            ggml_cuda_op_diag_mask_inf(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX:
            ggml_cuda_op_soft_max(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_cuda_op_soft_max_back(ctx, dst);
            break;
        case GGML_OP_ROPE:
            ggml_cuda_op_rope(ctx, dst);
            break;
        case GGML_OP_ROPE_BACK:
            ggml_cuda_op_rope_back(ctx, dst);
            break;
        case GGML_OP_ROLL:
            ggml_cuda_op_roll(ctx, dst);
            break;
        case GGML_OP_IM2COL:
            ggml_cuda_op_im2col(ctx, dst);
            break;
        case GGML_OP_IM2COL_3D:
            ggml_cuda_op_im2col_3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D:
            ggml_cuda_op_conv2d(ctx, dst);
            break;
        case GGML_OP_CONV_3D:
            ggml_cuda_op_conv3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D_DW:
            ggml_cuda_op_conv2d_dw(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_cuda_conv_2d_transpose_p0(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_cuda_op_conv_transpose_1d(ctx,dst);
            break;
        case GGML_OP_COL2IM_1D:
            ggml_cuda_op_col2im_1d(ctx, dst);
            break;
        case GGML_OP_POOL_2D:
            ggml_cuda_op_pool2d(ctx, dst);
            break;
        case GGML_OP_POOL_1D:
            ggml_cuda_op_pool1d(ctx, dst);
            break;
        case GGML_OP_SUM:
            ggml_cuda_op_sum(ctx, dst);
            break;
        case GGML_OP_CUMSUM:
            ggml_cuda_op_cumsum(ctx, dst);
            break;
        case GGML_OP_SUM_ROWS:
            ggml_cuda_op_sum_rows(ctx, dst);
            break;
        case GGML_OP_MEAN:
            ggml_cuda_op_mean(ctx, dst);
            break;
        case GGML_OP_SSM_CONV:
            ggml_cuda_op_ssm_conv(ctx, dst);
            break;
        case GGML_OP_SSM_SCAN:
            ggml_cuda_op_ssm_scan(ctx, dst);
            break;
        case GGML_OP_TOP_K:
            ggml_cuda_op_top_k(ctx, dst);
            break;
        case GGML_OP_ARGSORT:
            ggml_cuda_op_argsort(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            ggml_cuda_flash_attn_ext(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_cuda_cross_entropy_loss(ctx, dst);
            break;
        case GGML_OP_TRI:
            ggml_cuda_op_tri(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV6:
            ggml_cuda_op_rwkv_wkv6(ctx, dst);
            break;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_cuda_op_gated_linear_attn(ctx, dst);
            break;
        case GGML_OP_GATED_DELTA_NET:
            ggml_cuda_op_gated_delta_net(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_COMB:
            ggml_cuda_op_dsv4_hc_comb(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_PRE: {

            auto * c = hc_active_cache;
            const bool write_half = bool(c) && c->storage && c->stream == ctx.stream() &&
                    dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) && ggml_nrows(dst) > 1 &&
                    (size_t) ggml_nelements(dst) <= c->capacity && strncmp(dst->name,"hc_mixed",8) == 0;
            ggml_cuda_op_dsv4_hc_pre(ctx, dst, write_half ? c->storage : nullptr);
            if (write_half) c->source = dst;
            break;
        }
        case GGML_OP_DSV4_HC_POST:
            ggml_cuda_op_dsv4_hc_post(ctx, dst);
            break;
        case GGML_OP_SEQ_SCATTER:
            ggml_cuda_op_seq_scatter(ctx, dst);
            break;
        case GGML_OP_SEQ_GATHER:
            ggml_cuda_op_seq_gather(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV7:
            ggml_cuda_op_rwkv_wkv7(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_cuda_cross_entropy_loss_back(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_cuda_opt_step_adamw(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_SGD:
            ggml_cuda_opt_step_sgd(ctx, dst);
            break;
        case GGML_OP_SOLVE_TRI:
            ggml_cuda_op_solve_tri(ctx, dst);
            break;
        case GGML_OP_FILL:
            ggml_cuda_op_fill(ctx, dst);
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            ggml_cuda_lightning_indexer(ctx, dst);
            break;
        case GGML_OP_QSA_SELECT:
            ggml_cuda_op_qsa_select(ctx, dst);
            break;
        case GGML_OP_QSA_ATTN:
            ggml_cuda_op_qsa_attn(ctx, dst);
            break;
        case GGML_OP_QSA_EXPAND:
            ggml_cuda_op_qsa_expand(ctx, dst);
            break;
        default:
            return false;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: %s failed\n", __func__, ggml_op_desc(dst));
        CUDA_CHECK(err);
    }

    return true;
}

////////////////////////////////////////////////////////////////////////////////

// backend

static const char * ggml_backend_cuda_get_name(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    return cuda_ctx->name.c_str();
}

static void ggml_backend_cuda_free(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    ggml_cuda_routing_trace_shutdown_device(cuda_ctx->device);

    delete cuda_ctx;
    delete backend;
}

static void ggml_backend_cuda_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    ggml_cuda_memcpy_h2d_async((char *) tensor->data + offset, data, size, cuda_ctx->stream());
}

static void ggml_backend_cuda_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static void ggml_backend_cuda_set_tensor_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    ggml_cuda_memcpy_2d_h2d_async((char *) tensor->data + offset, stride_tensor, (const char *) data, stride_data, size, n_copies, cuda_ctx->stream());
}

static void ggml_backend_cuda_get_tensor_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static bool ggml_backend_cuda_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;

    if (!ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }

    if (!ggml_backend_buffer_is_cuda(buf_src) || !ggml_backend_buffer_is_cuda(buf_dst)) {
        return false;
    }

    // device -> device copy
    ggml_backend_cuda_context * cuda_ctx_src = (ggml_backend_cuda_context *) backend_src->context;
    ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;

    ggml_cuda_set_device(cuda_ctx_src->device);

    ggml_backend_cuda_buffer_context * buf_ctx_src = (ggml_backend_cuda_buffer_context *) buf_src->context;
    ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *) buf_dst->context;

    if (cuda_ctx_src->device != buf_ctx_src->device || cuda_ctx_dst->device != buf_ctx_dst->device) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: backend and buffer devices do not match\n", __func__);
#endif // NDEBUG
        return false;
    }

    if (backend_src != backend_dst) {
        // copy on src stream
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(cuda_ctx_src->device);
        const int dst_physical = ggml_cuda_get_physical_device(cuda_ctx_dst->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else

            if (ggml_backend_meta_pipeline_mode() && ggml_backend_meta_across_relay() && !ggml_cuda_direct_peer_score(src_physical, dst_physical)) {
                constexpr size_t chunk = 2u << 20;
                auto & s = *cuda_ctx_src;
                auto & d = *cuda_ctx_dst;
                std::lock_guard<std::mutex> guard(s.relay_submit);
                if (!s.relay_pages) {
                    CUDA_CHECK(cudaHostAlloc(&s.relay_pages, 2 * chunk, cudaHostAllocPortable));
                }
                const size_t total = ggml_nbytes(dst);
                for (size_t off = 0; off < total;) {
                    const unsigned i = s.relay_next++ % 2;
                    auto & slot = s.relay[i];
                    auto page = static_cast<char *>(s.relay_pages) + i * chunk;
                    const size_t n = std::min(chunk, total - off);
                    ggml_cuda_set_device(s.device);
                    if (slot.drained) { CUDA_CHECK(cudaStreamWaitEvent(s.stream(), slot.drained, 0)); }
                    if (!slot.filled) { CUDA_CHECK(cudaEventCreateWithFlags(&slot.filled, cudaEventDisableTiming)); }
                    CUDA_CHECK(cudaMemcpyAsync(page, static_cast<const char *>(src->data) + off, n, cudaMemcpyDeviceToHost, s.stream()));
                    CUDA_CHECK(cudaEventRecord(slot.filled, s.stream()));
                    ggml_cuda_set_device(d.device);
                    CUDA_CHECK(cudaStreamWaitEvent(d.stream(), slot.filled, 0));
                    CUDA_CHECK(cudaMemcpyAsync(static_cast<char *>(dst->data) + off, page, n, cudaMemcpyHostToDevice, d.stream()));
                    if (slot.drain_device != d.device) {
                        if (slot.drained) { CUDA_CHECK(cudaEventDestroy(slot.drained)); }
                        CUDA_CHECK(cudaEventCreateWithFlags(&slot.drained, cudaEventDisableTiming));
                        slot.drain_device = d.device;
                    }
                    CUDA_CHECK(cudaEventRecord(slot.drained, d.stream()));
                    off += n;
                }
                ggml_cuda_set_device(s.device);
                return true;
            }
            static std::atomic<bool> reported[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_DEVICES] = {};
            reported[src_physical][dst_physical].exchange(true, std::memory_order_relaxed);
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(dst), cuda_ctx_src->stream()));
#endif // GGML_CUDA_NO_PEER_COPY
        }

        // record event on src stream after the copy
        if (!cuda_ctx_src->copy_event) {
            ggml_cuda_set_device(cuda_ctx_src->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_src->copy_event, cudaEventDisableTiming));
        }

        CUDA_CHECK(cudaEventRecord(cuda_ctx_src->copy_event, cuda_ctx_src->stream()));

        // wait on dst stream for the copy to complete
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_dst->stream(), cuda_ctx_src->copy_event, 0));
    } else {
        // src and dst are on the same backend
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
    }
    return true;
}

static bool ggml_backend_cuda_pipeline_peer_transfer(ggml_backend_t backend_src,
        const ggml_backend_pipeline_peer_item * items, size_t count, size_t copy_id, size_t n_copies,
        ggml_backend_event_t ready_edge) {
#if defined(GGML_CUDA_NO_PEER_COPY) || defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(backend_src);
    GGML_UNUSED(items);
    GGML_UNUSED(count);
    GGML_UNUSED(copy_id);
    GGML_UNUSED(n_copies);
    GGML_UNUSED(ready_edge);
    return false;
#else
    if (count == 0 || copy_id >= n_copies || !ggml_backend_is_cuda(backend_src) ||
            ready_edge->device != backend_src->device) {
        return false;
    }
    auto * s = (ggml_backend_cuda_context *) backend_src->context;
    const int sp = ggml_cuda_get_physical_device(s->device);

    constexpr size_t max_slot = 700ull << 20;
    constexpr size_t max_context = 1400ull << 20;
    const auto & devices = ggml_cuda_info().devices;
    if (n_copies > max_context / max_slot || devices[s->device].physical_share_count != 1) {
        return false;
    }
    size_t bytes = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto & x = items[i];
        if (!ggml_backend_is_cuda(x.backend_dst) || !x.dst_slot || x.dst_slot->device != x.backend_dst->device ||
                !ggml_are_same_layout(x.src, x.dst)) {
            return false;
        }
        auto * d = (ggml_backend_cuda_context *) x.backend_dst->context;
        const int dp = ggml_cuda_get_physical_device(d->device);
        auto * sb = x.src->view_src ? x.src->view_src->buffer : x.src->buffer;
        auto * db = x.dst->view_src ? x.dst->view_src->buffer : x.dst->buffer;
        const size_t n = ggml_nbytes(x.dst);
        if (!sb || !db || !ggml_backend_buffer_is_cuda(sb) || !ggml_backend_buffer_is_cuda(db) ||
                ((ggml_backend_cuda_buffer_context *) sb->context)->device != s->device ||
                ((ggml_backend_cuda_buffer_context *) db->context)->device != d->device ||
                sp == dp || !ggml_cuda_peer_access[sp][dp] ||
                devices[d->device].physical_share_count != 1 ||
                n == 0 || n > max_slot - bytes) {
            return false;
        }
        if (devices[s->device].total_vram < (30ull << 30) || devices[d->device].total_vram < (30ull << 30)) {
#if defined(__linux__)

            static thread_local std::map<int, int> pci_nodes;
            const auto node = [&](int device) {
                auto it = pci_nodes.find(device);
                return it != pci_nodes.end() ? it->second : pci_nodes.emplace(device, node_index(device)).first->second;
            };
            const int src_node = node(s->device), dst_node = node(d->device);
            if ((src_node < 0 || dst_node < 0 || src_node == dst_node)) {
                return false;
            }
#else
            return false;
#endif
        }
        bytes += n;
    }
    ggml_cuda_set_device(s->device);
    const auto compute = s->stream();
    cudaStreamCaptureStatus capture;
    CUDA_CHECK(cudaStreamIsCapturing(compute, &capture));
    if (capture != cudaStreamCaptureStatusNone) {
        return false;
    }
    if (s->pipeline_peer_slots.empty()) {
        s->pipeline_peer_slots.resize(n_copies);
    }
    if (s->pipeline_peer_slots.size() != n_copies) {
        return false;
    }
    auto & slot = s->pipeline_peer_slots[copy_id];
    if (slot.capacity < bytes) {
        if (slot.data) {
            CUDA_CHECK(cudaEventSynchronize(slot.done));
            CUDA_CHECK(cudaEventDestroy(slot.ready));
            CUDA_CHECK(cudaEventDestroy(slot.done));
            CUDA_CHECK(cudaFree(slot.data));
            slot = {};
        }
        size_t free_bytes, total_bytes;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        const size_t reserve = devices[s->device].total_vram < (30ull << 30) ? (512ull << 20) : (2ull << 30);
        if (free_bytes < bytes + reserve) {
            return false;
        }
        const auto err = cudaMalloc(&slot.data, bytes);
        if (err == cudaErrorMemoryAllocation) {
            (void) cudaGetLastError();
            slot = {};
            return false;
        }
        CUDA_CHECK(err);
        slot.capacity = bytes;
        CUDA_CHECK(cudaEventCreateWithFlags(&slot.ready, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&slot.done, cudaEventDisableTiming));
        if (!s->pipeline_peer_stream) {
            CUDA_CHECK(cudaStreamCreateWithFlags(&s->pipeline_peer_stream, cudaStreamNonBlocking));
        }
        GGML_LOG_INFO("pipeline peer copy staged source=%d slot=%zu bytes=%zu\n", sp, copy_id, bytes);
    } else {
        CUDA_CHECK(cudaStreamWaitEvent(compute, slot.done, 0));
    }
    auto * staging = static_cast<char *>(slot.data);
    size_t offset = 0;
    for (size_t i = 0; i < count; ++i) {
        const size_t n = ggml_nbytes(items[i].dst);
        CUDA_CHECK(cudaMemcpyAsync(staging + offset, items[i].src->data, n, cudaMemcpyDeviceToDevice, compute));
        offset += n;
    }
    CUDA_CHECK(cudaEventRecord(slot.ready, compute));
    const auto copy = s->pipeline_peer_stream;
    CUDA_CHECK(cudaStreamWaitEvent(copy, slot.ready, 0));
    offset = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto & x = items[i];
        const size_t n = ggml_nbytes(x.dst);
        const int dp = ggml_cuda_get_physical_device(((ggml_backend_cuda_context *) x.backend_dst->context)->device);
        CUDA_CHECK(cudaStreamWaitEvent(copy, (cudaEvent_t) x.dst_slot->context, 0));
        CUDA_CHECK(cudaMemcpyPeerAsync(x.dst->data, dp, staging + offset, sp, n, copy));
        offset += n;
    }
    CUDA_CHECK(cudaEventRecord(slot.done, copy));
    CUDA_CHECK(cudaEventRecord((cudaEvent_t) ready_edge->context, copy));
    return true;
#endif
}

static void ggml_backend_cuda_synchronize(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));

    if (cuda_ctx->pipeline_peer_stream != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->pipeline_peer_stream));
    }

    GGML_UNUSED(backend);
}

static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

static int ggml_cuda_next_real_node(const ggml_cgraph * cgraph, int idx) {
    for (int i = idx + 1; i < cgraph->n_nodes; ++i) {
        if (!ggml_cuda_is_view_or_noop(cgraph->nodes[i])) {
            return i;
        }
    }

    return -1;
}

static bool ggml_cuda_tensor_ready_before(const ggml_cgraph * cgraph, const ggml_tensor * t, int node_idx) {
    while (t->view_src != nullptr) {
        t = t->view_src;
    }
    if (t->op == GGML_OP_NONE) {
        return true;
    }
    for (int i = node_idx; i < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i] == t) {
            return false;
        }
    }

    return true;
}

static cudaError_t ggml_cuda_graph_instantiate(cudaGraphExec_t * exec, cudaGraph_t graph, int device) {
    size_t free_before = 0;
    size_t free_after  = 0;
    size_t total       = 0;
    ggml_cuda_set_device(device);
    static const bool trace_memory = ggml_cuda_env_flag("GGML_CUDA_GRAPH_DEBUG");
    if (!trace_memory) {
        return cudaGraphInstantiate(exec, graph, NULL, NULL, 0);
    }
    CUDA_CHECK(cudaMemGetInfo(&free_before, &total));
    const cudaError_t err = cudaGraphInstantiate(exec, graph, NULL, NULL, 0);
    if (err == cudaSuccess) {
        size_t n_nodes = 0;
        CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &n_nodes));
        CUDA_CHECK(cudaMemGetInfo(&free_after, &total));
        GGML_LOG_DEBUG("%s: device %d: CUDA graph of %zu nodes instantiated, %.2f MiB of device memory\n",
            __func__, device, n_nodes, ((double) free_before - (double) free_after)/1024.0/1024.0);
    }
    return err;
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_debug_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_GRAPH_DEBUG");
    return enabled;
}

static bool ggml_cuda_graph_check_compability(ggml_cgraph * cgraph, bool * has_staging) {

    bool use_cuda_graph = true;
    *has_staging = false;
    // Loop over nodes in GGML graph to obtain info needed for CUDA graph

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }

        if (node->op == GGML_OP_MUL_MAT_ID) {
            const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

            ggml_cuda_expert_table ex_table;
            if (ggml_cuda_expert_table_get(node->src[0], &ex_table) && ex_table.has_disk) {
                *has_staging = true;
            }

            if (ggml_cuda_expert_mmid_stages(node, cc)) {
                *has_staging = true;
            }
            if (ggml_cuda_mul_mat_id_needs_sync(node, cc)) {
                // the mul_mat_id fallback path synchronizes the stream, so we cannot use CUDA graphs
                // ref: https://github.com/ggml-org/llama.cpp/pull/18958
                use_cuda_graph = false;
                if (ggml_cuda_graph_debug_enabled()) {
                    GGML_LOG_DEBUG("%s: disabling CUDA graphs due to unsupported node type\n", __func__);
                }
            }
        }

        if (!use_cuda_graph) {
            break;
        }
    }

    return use_cuda_graph;
}

static constexpr int64_t GGML_CUDA_GRAPH_MAX_TOKENS = 64;

static bool ggml_cuda_graph_prefill_sized(const ggml_cgraph * cgraph) {
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * node = cgraph->nodes[i];

        if (node->op == GGML_OP_MUL_MAT) {
            const ggml_tensor * src1 = node->src[1];
            if (ggml_get_op_params_i32(node, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
                continue;
            }
            if (src1->ne[2] == 1 && src1->ne[3] == 1 && src1->ne[1] > GGML_CUDA_GRAPH_MAX_TOKENS) {
                return true;
            }
        } else if (node->op == GGML_OP_MUL_MAT_ID) {
            if (node->ne[2] > GGML_CUDA_GRAPH_MAX_TOKENS) {
                return true;
            }
        }
    }

    return false;
}

static const void * ggml_cuda_graph_get_key(ggml_cgraph * cgraph) {
    return cgraph->nodes[0];
}

static size_t ggml_cuda_graph_identity(const ggml_cgraph * cgraph, bool has_staging) {
    return ((size_t) cgraph->n_nodes << 1) | (has_staging ? 1 : 0);
}

static bool ggml_cuda_graph_update_required(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, size_t identity) {
    bool res = false;

    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (graph->num_nodes != identity) {
        graph->num_nodes = identity;
        res = true;
    }

    const ggml_backend_meta_assist_rank * assist = cuda_ctx->assist;
    if ((assist != nullptr) != graph->has_assist ||
            (assist != nullptr && memcmp(assist, &graph->assist, sizeof(*assist)) != 0)) {
        graph->has_assist = assist != nullptr;
        graph->assist = assist != nullptr ? *assist : ggml_backend_meta_assist_rank{};
        res = true;
    }

    if (!res && cgraph->uid != 0 && cgraph->uid == graph->uid) {
        res = (int) graph->node_props.size() != cgraph->n_nodes;
        for (int i : graph->recurrent_binding_nodes) {
            if (res) {
                break;
            }
            const auto * node = cgraph->nodes[i];
            const auto & cached = graph->node_props[i];
            res |= node->data != cached.node.data;
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                res |= (node->src[j] ? node->src[j]->data : nullptr) != cached.node_src_data_ptrs[j];
            }
        }
    }
    if (!res && cgraph->uid != 0 && cgraph->uid == graph->uid) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("CUDA Graph id %zu reused\n", cgraph->uid);
        }
        GGML_ASSERT((int)graph->node_props.size() == cgraph->n_nodes);
        return false;
    }

    graph->uid = cgraph->uid;

    graph->recurrent_binding_nodes.clear();

    // Check if the graph size has changed
    if ((int)graph->node_props.size() != cgraph->n_nodes) {
        res = true;
        graph->node_props.resize(cgraph->n_nodes);
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        const auto * node = cgraph->nodes[i];
        if (node->op == GGML_OP_GATED_DELTA_NET && std::max(node->op_params[0], node->op_params[2]) >= 16) {
            graph->recurrent_binding_nodes.push_back(i);
        }
        ggml_cuda_graph::node_properties prop = {};
        memcpy(&prop.node, cgraph->nodes[i], sizeof(ggml_tensor));

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (cgraph->nodes[i]->src[j]) {
                prop.node_src_data_ptrs[j] = cgraph->nodes[i]->src[j]->data;
                memcpy(prop.node_src_ne[j], cgraph->nodes[i]->src[j]->ne, sizeof(prop.node_src_ne[j]));
                memcpy(prop.node_src_nb[j], cgraph->nodes[i]->src[j]->nb, sizeof(prop.node_src_nb[j]));
            }
        }

        if (res || memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0) {
            graph->node_props[i] = prop;
            res = true;
        }
    }

    return res;
}

static void ggml_cuda_graph_update_executable(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

#if CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo result_info;
    cudaError_t stat = cudaGraphExecUpdate(graph->instance, graph->graph, &result_info);
#else
    cudaGraphNode_t errorNode;
    cudaGraphExecUpdateResult result_info;
    cudaError_t stat = cudaGraphExecUpdate(graph->instance, graph->graph, &errorNode, &result_info);
#endif // CUDART_VERSION >= 12000

    if (stat == cudaErrorGraphExecUpdateFailure) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("%s: CUDA graph update failed\n", __func__);
        }

        // The pre-existing graph exec cannot be updated due to violated constraints
        // so instead clear error and re-instantiate
        (void)cudaGetLastError();
        CUDA_CHECK(cudaGraphExecDestroy(graph->instance));
        graph->instance = nullptr;
        CUDA_CHECK(ggml_cuda_graph_instantiate(&graph->instance, graph->graph, cuda_ctx->device));
    } else {
        GGML_ASSERT(stat == cudaSuccess);
    }
}
#endif // USE_CUDA_GRAPH

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_add_rms_norm(const ggml_tensor * add,
                                               const ggml_tensor * rms_norm,
                                               const ggml_tensor * mul) {
    if (add->op != GGML_OP_ADD || rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL) {
        return false;
    }

    if (add->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32) {
        return false;
    }

    const ggml_tensor * a = add->src[0];
    const ggml_tensor * b = add->src[1];

    if (a == nullptr || b == nullptr || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(a, b) || !ggml_is_contiguous_rows(a) || !ggml_is_contiguous_rows(b)) {
        return false;
    }

    if (rms_norm->src[0] != add) {
        return false;
    }

    if (!ggml_are_same_shape(add, mul) || !ggml_is_contiguous_rows(add) || !ggml_is_contiguous(mul)) {
        return false;
    }

    const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
    if ((mul->src[0] == rms_norm) == (mul->src[1] == rms_norm)) {
        return false;
    }

    return mul_src->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(mul_src);
}

static bool ggml_cuda_add_rms_norm_ranges_ok(const ggml_tensor * add, const ggml_tensor * mul, const ggml_tensor * weight) {
    auto overlap = [](const ggml_tensor * x, const ggml_tensor * y) {
        const uintptr_t x0 = (uintptr_t) x->data;
        const uintptr_t y0 = (uintptr_t) y->data;
        return x0 < y0 + ggml_nbytes(y) && y0 < x0 + ggml_nbytes(x);
    };
    auto same = [](const ggml_tensor * x, const ggml_tensor * y) {
        return x->data == y->data && ggml_are_same_shape(x, y) && ggml_are_same_stride(x, y);
    };
    const ggml_tensor * a = add->src[0];
    const ggml_tensor * b = add->src[1];
    for (const ggml_tensor * out : { add, mul }) {
        for (const ggml_tensor * in : { a, b }) {
            if (overlap(out, in) && !same(out, in)) {
                return false;
            }
        }
    }
    return !overlap(mul, add) && !overlap(weight, add) && !overlap(weight, mul);
}

static bool ggml_cuda_fused_output_ranges_ok(const ggml_tensor * out, std::initializer_list<const ggml_tensor *> inputs) {
    for (const ggml_tensor * in : inputs) {
        const uintptr_t out0 = (uintptr_t) out->data;
        const uintptr_t in0  = (uintptr_t) in->data;
        if (out0 >= in0 + ggml_nbytes(in) || in0 >= out0 + ggml_nbytes(out)) {
            continue;
        }
        const bool same = out->data == in->data && ggml_are_same_shape(out, in) && ggml_are_same_stride(out, in);
        if (!same) {
            return false;
        }
    }

    return true;
}

static bool ggml_cuda_hc_mix_norm_ranges_ok(const ggml_tensor * hc_post, const ggml_tensor * post,
                                            const ggml_tensor * rms_norm, const ggml_tensor * mul) {
    auto disjoint = [](const ggml_tensor * a, const ggml_tensor * b) {
        const uintptr_t a0 = (uintptr_t) a->data;
        const uintptr_t b0 = (uintptr_t) b->data;
        return a0 >= b0 + ggml_nbytes(b) || b0 >= a0 + ggml_nbytes(a);
    };
    const ggml_tensor * gamma  = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
    const ggml_tensor * rms_in = rms_norm->src[0];
    if (hc_post != nullptr && !disjoint(hc_post, mul)) {
        return false;
    }
    for (const ggml_tensor * out : { mul, hc_post }) {
        if (out == nullptr) {
            continue;
        }
        if (!disjoint(out, gamma) || (post != nullptr && !disjoint(out, post))) {
            return false;
        }
        if (hc_post != nullptr) {
            if (!disjoint(out, hc_post->src[0]) || !ggml_cuda_fused_output_ranges_ok(out, { hc_post->src[1] })) {
                return false;
            }
        } else if (!ggml_cuda_fused_output_ranges_ok(out, { rms_in })) {
            return false;
        }
    }
    return true;
}

struct ggml_cuda_rms_norm_gated_match {
    ggml_tensor * rms_norm = nullptr;
    ggml_tensor * mul      = nullptr;
    ggml_tensor * silu     = nullptr;
    ggml_tensor * mul2     = nullptr;
    int           last     = 0;
};

static bool ggml_cuda_match_rms_norm_mul_silu_mul(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_rms_norm_gated_match & match) {
    const int i0 = node_idx;
    const int i1 = ggml_cuda_next_real_node(cgraph, i0);
    const int i2 = i1 < 0 ? -1 : ggml_cuda_next_real_node(cgraph, i1);
    const int i3 = i2 < 0 ? -1 : ggml_cuda_next_real_node(cgraph, i2);
    if (i3 < 0) {
        return false;
    }

    const ggml_tensor * rms_norm = cgraph->nodes[i0];
    const ggml_tensor * mul      = cgraph->nodes[i1];
    const ggml_tensor * silu     = cgraph->nodes[i2];
    const ggml_tensor * mul2     = cgraph->nodes[i3];

    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || silu->op != GGML_OP_UNARY ||
        (ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU && ggml_get_unary_op(silu) != GGML_UNARY_OP_SIGMOID) ||
        mul2->op != GGML_OP_MUL) {
        return false;
    }

    const ggml_tensor * x    = rms_norm->src[0];
    const ggml_tensor * gate = silu->src[0];
    if (x == nullptr || gate == nullptr) {
        return false;
    }

    if ((mul->src[0] == rms_norm) == (mul->src[1] == rms_norm)) {
        return false;
    }
    const ggml_tensor * weight = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];

    for (const ggml_tensor * t : { x, rms_norm, mul, weight, gate, silu, mul2 }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != ggml_type_size(GGML_TYPE_F32)) {
            return false;
        }
    }

    auto resolve_identity_view = [](const ggml_tensor * t) -> const ggml_tensor * {
        while (t->view_src != nullptr) {
            const ggml_tensor * parent = t->view_src;
            if (t->data != parent->data || !ggml_are_same_shape(t, parent) || !ggml_are_same_stride(t, parent)) {
                return nullptr;
            }
            t = parent;
        }
        return t;
    };
    const ggml_tensor * mul2_src0 = resolve_identity_view(mul2->src[0]);
    const ggml_tensor * mul2_src1 = resolve_identity_view(mul2->src[1]);
    if (!((mul2_src0 == silu && mul2_src1 == mul) || (mul2_src0 == mul && mul2_src1 == silu))) {
        return false;
    }

    if (!ggml_are_same_shape(rms_norm, mul) || !ggml_are_same_shape(rms_norm, x) ||
        !ggml_are_same_shape(rms_norm, gate) || !ggml_are_same_shape(rms_norm, mul2) ||
        !ggml_is_contiguous(mul2) || !ggml_can_repeat(weight, mul2)) {
        return false;
    }

    if (rms_norm->ne[2] > 65535 || rms_norm->ne[3] > 65535) {
        return false;
    }

    if (!ggml_cuda_tensor_ready_before(cgraph, gate, i0) || !ggml_cuda_tensor_ready_before(cgraph, weight, i0)) {
        return false;
    }

    const int idxs[] = { i0, i1, i2, i3 };
    const enum ggml_op ops[] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL };
    const int out = i3;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 4, ops, &out, 1)) {
        return false;
    }

    if (!ggml_cuda_fused_output_ranges_ok(mul2, { x, gate, weight })) {
        return false;
    }

    match.rms_norm = cgraph->nodes[i0];
    match.mul      = cgraph->nodes[i1];
    match.silu     = cgraph->nodes[i2];
    match.mul2     = cgraph->nodes[i3];
    match.last     = i3;
    return true;
}

struct ggml_cuda_cont_sigmoid_mul_match {
    ggml_tensor * cont    = nullptr;
    ggml_tensor * sigmoid = nullptr;
    ggml_tensor * mul     = nullptr;
    int           last    = 0;
};

static bool ggml_cuda_match_cont_sigmoid_mul(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_cont_sigmoid_mul_match & match) {
    const int i0 = node_idx;
    const int i1 = ggml_cuda_next_real_node(cgraph, i0);
    const int i2 = i1 < 0 ? -1 : ggml_cuda_next_real_node(cgraph, i1);
    if (i2 < 0) {
        return false;
    }

    const ggml_tensor * cont    = cgraph->nodes[i0];
    const ggml_tensor * sigmoid = cgraph->nodes[i1];
    const ggml_tensor * mul     = cgraph->nodes[i2];

    if (cont->op != GGML_OP_CONT || sigmoid->op != GGML_OP_UNARY ||
        ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID || mul->op != GGML_OP_MUL ||
        sigmoid->src[0] != cont) {
        return false;
    }

    const ggml_tensor * gate = cont->src[0];
    if (gate == nullptr || gate->view_src == nullptr ||
        gate->type != GGML_TYPE_F32 || gate->nb[0] != ggml_type_size(GGML_TYPE_F32)) {
        return false;
    }

    if ((mul->src[0] == sigmoid) == (mul->src[1] == sigmoid)) {
        return false;
    }
    const ggml_tensor * attn = mul->src[0] == sigmoid ? mul->src[1] : mul->src[0];

    if (attn->type != GGML_TYPE_F32 || !ggml_is_contiguous(attn) || !ggml_are_same_shape(attn, mul) ||
        cont->type != GGML_TYPE_F32 || !ggml_is_contiguous(cont) || !ggml_are_same_shape(cont, mul) ||
        mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul)) {
        return false;
    }

    if (ggml_nelements(gate) != ggml_nelements(cont) ||
        cont->ne[0] != gate->ne[0]*gate->ne[1] ||
        cont->ne[1]*cont->ne[2]*cont->ne[3] != gate->ne[2]*gate->ne[3]) {
        return false;
    }

    if (!ggml_cuda_tensor_ready_before(cgraph, gate, i0) || !ggml_cuda_tensor_ready_before(cgraph, attn, i0)) {
        return false;
    }

    const int idxs[] = { i0, i1, i2 };
    const enum ggml_op ops[] = { GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL };
    const int out = i2;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 3, ops, &out, 1)) {
        return false;
    }

    if (!ggml_cuda_fused_output_ranges_ok(mul, { gate, attn })) {
        return false;
    }

    match.cont    = cgraph->nodes[i0];
    match.sigmoid = cgraph->nodes[i1];
    match.mul     = cgraph->nodes[i2];
    match.last    = i2;
    return true;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }

    if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
        mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32) {
        return false;
    }

    if (rope->src[0] != mul) {
        return false;
    }

    //if rms norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }

    if (!ggml_are_same_shape(rms_norm, mul)) {
        return false;
    }

    //rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0]) ||
        !ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
        return false;
    }

    // the fused kernel handles the norm/neox rope modes only
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) {
        return false;
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    // ggml_rope_set_offset is not yet supported in the fused kernel
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs != 0) {
        return false;
    }

    return true;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

// match ssm_scan + the strided cpy that scatters its state snapshots into the cache, so the kernel writes them and skips the cpy
static int ggml_cuda_try_ssm_scan_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_ssm_scan_fused_cache & fused_state_cpy) {
    const ggml_tensor * ssm = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the scan output must not be a graph output
    if (ssm->op != GGML_OP_SSM_SCAN || ssm->type != GGML_TYPE_F32 || (ssm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const int64_t K = ggml_get_op_params_i32(ssm, 0); // snapshot slot count

    const ggml_tensor * s = ssm->src[0];
    const ggml_tensor * x = ssm->src[1];
    const ggml_tensor * A = ssm->src[3];

    const int64_t d_state = s->ne[0];
    const int64_t D       = d_state * s->ne[1] * x->ne[1]; // d_state * head_dim * n_head
    const int64_t n_tok   = x->ne[2];
    const int64_t n_seqs  = x->ne[3];

    // only the mamba-2 kernels (group scan and SSD) write to the cache; mamba-1 still uses the cpy
    if (A->nb[1] != sizeof(float) || (d_state != 96 && d_state != 128 && d_state != 256)) {
        return 0;
    }

    // the scan reads its input rows from the cache (picked by ids), so with more than one seq a seq can read a row that another seq writes in the same launch
    if (n_seqs != 1) {
        return 0;
    }

    const int64_t n_written = std::min<int64_t>(n_tok, K);
    const size_t  tail_off  = ggml_row_size(GGML_TYPE_F32, ggml_nelements(x));

    // snapshot cpy is the first real node after the scan (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the scan snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this scan's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != ssm || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D, the per-seq stride the kernel takes from src0->nb[3]
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback slot 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

static bool ggml_cuda_gdn_prologue_input_ready(const ggml_cgraph * cgraph, int node_idx, const ggml_tensor * t) {
    while (t != nullptr && (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
                            t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE)) {
        t = t->view_src;
    }
    if (t == nullptr || t->op == GGML_OP_NONE) {
        return true;
    }
    for (int j = 0; j < node_idx; ++j) {
        if (cgraph->nodes[j] == t) {
            return true;
        }
    }
    return false;
}

static bool ggml_cuda_match_gdn_prologue(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gdn_prologue & pro, int & gdn_idx) {
    static const ggml_op ops[5] = {
        GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_GATED_DELTA_NET,
    };

    const ggml_tensor * match[5];
    int                 match_idx[5];
    int                 count = 0;
    for (int j = node_idx; j < cgraph->n_nodes && count < 5; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != ops[count] || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }
        match[count]     = n;
        match_idx[count] = j;
        count++;
    }
    if (count < 5) {
        return false;
    }

    const ggml_tensor * rms_q   = match[0];
    const ggml_tensor * scale_q = match[1];
    const ggml_tensor * rms_k   = match[2];
    const ggml_tensor * scale_k = match[3];
    const ggml_tensor * gdn     = match[4];

    for (int k = 0; k < 4; ++k) {
        if (match[k]->type != GGML_TYPE_F32 || (match[k]->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_node_get_use_count(cgraph, match_idx[k]) != 1) {
            return false;
        }
    }

    if (scale_q->src[0] != rms_q || scale_k->src[0] != rms_k ||
        rms_q->src[1] != nullptr || rms_k->src[1] != nullptr ||
        ggml_get_op_params_f32(scale_q, 1) != 0.0f || ggml_get_op_params_f32(scale_k, 1) != 0.0f) {
        return false;
    }

    if (gdn->type != GGML_TYPE_F32 || gdn->src[3]->ne[0] != 1) {
        return false;
    }

    const int64_t S_v = gdn->src[2]->ne[0];

    const ggml_tensor * q_raw = rms_q->src[0];
    const ggml_tensor * k_raw = rms_k->src[0];
    if (q_raw == nullptr || k_raw == nullptr ||
        q_raw->type != GGML_TYPE_F32 || k_raw->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous_rows(q_raw) || !ggml_is_contiguous_rows(k_raw) ||
        q_raw->ne[0] != S_v || k_raw->ne[0] != S_v ||
        !ggml_are_same_shape(q_raw, gdn->src[0]) || !ggml_are_same_shape(k_raw, gdn->src[1])) {
        return false;
    }

    auto trace_view = [&](const ggml_tensor * t) -> const ggml_tensor * {
        while (t != nullptr && (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
                                t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE)) {
            int t_idx = -1;
            for (int j = node_idx; j < match_idx[4]; ++j) {
                if (cgraph->nodes[j] == t) {
                    t_idx = j;
                    break;
                }
            }
            if (t_idx < 0 || (t->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                ggml_node_get_use_count(cgraph, t_idx) != 1) {
                return nullptr;
            }
            t = t->view_src;
        }
        return t;
    };
    if (trace_view(gdn->src[0]) != scale_q || trace_view(gdn->src[1]) != scale_k) {
        return false;
    }

    for (const ggml_tensor * t : { q_raw, k_raw }) {
        if (!ggml_cuda_gdn_prologue_input_ready(cgraph, node_idx, t)) {
            return false;
        }
    }

    pro.standalone_rms_order = gdn->op_params[1] != 0;
    pro.q_raw   = (const float *) q_raw->data;
    pro.k_raw   = (const float *) k_raw->data;
    pro.sq1     = q_raw->nb[1] / sizeof(float);
    pro.sq2     = q_raw->nb[2] / sizeof(float);
    pro.sq3     = q_raw->nb[3] / sizeof(float);
    pro.sk1     = k_raw->nb[1] / sizeof(float);
    pro.sk2     = k_raw->nb[2] / sizeof(float);
    pro.sk3     = k_raw->nb[3] / sizeof(float);
    pro.eps_q   = ggml_get_op_params_f32(rms_q, 0);
    pro.scale_q = ggml_get_op_params_f32(scale_q, 0);
    pro.eps_k   = ggml_get_op_params_f32(rms_k, 0);
    pro.scale_k = ggml_get_op_params_f32(scale_k, 0);

    gdn_idx = match_idx[4];
    return true;
}

struct ggml_cuda_gdn_gating_match {
    const ggml_tensor * beta_in  = nullptr;
    ggml_tensor *       beta_out = nullptr;
    const ggml_tensor * alpha_in = nullptr;
    const ggml_tensor * dt       = nullptr;
    const ggml_tensor * a        = nullptr;
    ggml_tensor *       gate_out = nullptr;
    int                 last     = 0;
};

static bool ggml_cuda_gdn_gating_vector(const ggml_tensor * t, int64_t n_heads) {
    return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
           t->ne[0] == n_heads && ggml_nelements(t) == n_heads;
}

static bool ggml_cuda_match_gdn_gating(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gdn_gating_match & match) {
    int idxs[4];
    int count = 0;
    for (int j = node_idx; j < cgraph->n_nodes && count < 4; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        idxs[count++] = j;
    }
    if (count < 4) {
        return false;
    }

    const ggml_tensor * n0 = cgraph->nodes[idxs[0]];
    const ggml_tensor * n1 = cgraph->nodes[idxs[1]];
    const ggml_tensor * n2 = cgraph->nodes[idxs[2]];
    const ggml_tensor * n3 = cgraph->nodes[idxs[3]];

    const auto is_sigmoid  = [](const ggml_tensor * t) {
        return t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_SIGMOID;
    };
    const auto is_softplus = [](const ggml_tensor * t) {
        return t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_SOFTPLUS;
    };

    const ggml_tensor * sigmoid  = nullptr;
    const ggml_tensor * add      = nullptr;
    const ggml_tensor * softplus = nullptr;
    const ggml_tensor * mul      = nullptr;

    if (is_sigmoid(n0) && n1->op == GGML_OP_ADD && is_softplus(n2) && n3->op == GGML_OP_MUL) {
        sigmoid  = n0;
        add      = n1;
        softplus = n2;
        mul      = n3;
    } else if (n0->op == GGML_OP_ADD && is_softplus(n1) && n2->op == GGML_OP_MUL && is_sigmoid(n3)) {
        add      = n0;
        softplus = n1;
        mul      = n2;
        sigmoid  = n3;
    } else {
        return false;
    }

    if (softplus->src[0] != add) {
        return false;
    }

    if ((mul->src[0] == softplus) == (mul->src[1] == softplus)) {
        return false;
    }
    const ggml_tensor * a = mul->src[0] == softplus ? mul->src[1] : mul->src[0];

    const int64_t n_heads = add->ne[0];
    const ggml_tensor * dt    = nullptr;
    const ggml_tensor * alpha = nullptr;
    if (add->src[0] == nullptr || add->src[1] == nullptr) {
        return false;
    }
    if (ggml_cuda_gdn_gating_vector(add->src[1], n_heads)) {
        dt    = add->src[1];
        alpha = add->src[0];
    } else if (ggml_cuda_gdn_gating_vector(add->src[0], n_heads)) {
        dt    = add->src[0];
        alpha = add->src[1];
    } else {
        return false;
    }

    const ggml_tensor * beta_in = sigmoid->src[0];
    if (beta_in == nullptr || alpha == nullptr || a == nullptr) {
        return false;
    }

    for (const ggml_tensor * t : { beta_in, sigmoid, alpha, add, softplus, mul, dt, a }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
            return false;
        }
    }

    if (!ggml_cuda_gdn_gating_vector(a, n_heads) || !ggml_are_same_shape(add, softplus) ||
        !ggml_are_same_shape(softplus, mul)) {
        return false;
    }

    if (!ggml_cuda_tensor_ready_before(cgraph, beta_in, node_idx) ||
        !ggml_cuda_tensor_ready_before(cgraph, alpha,   node_idx) ||
        !ggml_cuda_tensor_ready_before(cgraph, dt,      node_idx) ||
        !ggml_cuda_tensor_ready_before(cgraph, a,       node_idx)) {
        return false;
    }

    const enum ggml_op ops[] = { n0->op, n1->op, n2->op, n3->op };
    const int out_nodes[] = { sigmoid == n0 ? idxs[0] : idxs[3], mul == n2 ? idxs[2] : idxs[3] };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 4, ops, out_nodes, 2)) {
        return false;
    }

    auto overlap = [](const ggml_tensor * x, const ggml_tensor * y) {
        const uintptr_t x0 = (uintptr_t) x->data;
        const uintptr_t y0 = (uintptr_t) y->data;
        return x0 < y0 + ggml_nbytes(y) && y0 < x0 + ggml_nbytes(x);
    };
    const auto same_range = [](const ggml_tensor * x, const ggml_tensor * y) {

        return x->data == y->data && ggml_nbytes(x) == ggml_nbytes(y);
    };
    bool ranges_ok;
    if (ggml_nelements(beta_in) == ggml_nelements(alpha)) {
        ranges_ok = (!overlap(sigmoid, beta_in) || same_range(sigmoid, beta_in)) &&
                    (!overlap(sigmoid, alpha)   || same_range(sigmoid, alpha))   &&
                    (!overlap(mul, beta_in)     || same_range(mul, beta_in))     &&
                    (!overlap(mul, alpha)       || same_range(mul, alpha));
    } else {
        ranges_ok = ggml_cuda_fused_output_ranges_ok(sigmoid, { beta_in }) &&
                    ggml_cuda_fused_output_ranges_ok(mul,     { alpha });
    }
    if (!ranges_ok ||
        overlap(sigmoid, mul) || overlap(sigmoid, dt) || overlap(sigmoid, a) ||
        overlap(mul, dt) || overlap(mul, a)) {
        return false;
    }

    match.beta_in  = beta_in;
    match.beta_out = const_cast<ggml_tensor *>(sigmoid);
    match.alpha_in = alpha;
    match.dt       = dt;
    match.a        = a;
    match.gate_out = const_cast<ggml_tensor *>(mul);
    match.last     = idxs[3];
    return true;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == nodes[node_idx - 2]) {
            args.prob_bias = true;
            node_idx++;
        }
        // RESHAPE/ADD -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT) {
            return false;
        }

        if (args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        } else if (!args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 2]) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // DIV <- CLAMP, RESHAPE
        if (nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
static bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                                 const int           node_idx,
                                                 const int           node_count,
                                                 const int *         out_nodes,
                                                 const int           out_count,
                                                 const bool          is_topk_moe = false) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;
    // one block reads all logits before it writes, so logits may alias the out nodes
    const ggml_tensor * logits_may_alias = nullptr;
    if (is_topk_moe && ggml_nrows(cgraph->nodes[node_idx]) <= TOPK_MOE_ROWS_PER_BLOCK) {
        logits_may_alias = cgraph->nodes[node_idx]->src[0];
    }

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                if (!src || src->op == GGML_OP_NONE || src == logits_may_alias) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}

// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most
// 31 nodes, so k <= 15; larger values use the per-operation path.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

static bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || first->type != GGML_TYPE_F32 || !ggml_is_contiguous(first)) {
        return false;
    }

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == GGML_TYPE_F32 && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted ||
                    candidate->view_src != (weighted->view_src ? weighted->view_src : weighted) ||
                    candidate->type != GGML_TYPE_F32 || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != GGML_TYPE_F32) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    if (weighted->view_src == experts) {

        if (experts->view_src || (experts->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                cgraph->nodes[output_idx]->view_src) {
            return false;
        }
        for (int j = node_idx; j <= output_idx; ++j) {
            const auto * node = cgraph->nodes[j];
            if (!(node->flags & GGML_TENSOR_FLAG_COMPUTE) || node->op != ops[j - node_idx]) {
                return false;
            }
            if (j == output_idx) break;
            if ((node->flags & GGML_TENSOR_FLAG_OUTPUT) || (node->view_src && node->view_src != experts)) {
                return false;
            }
            int uses = 0;
            for (int k = j + 1; k <= output_idx; ++k) {
                for (const auto * src : cgraph->nodes[k]->src) uses += src == node;
            }
            if (uses != ggml_node_get_use_count(cgraph, j)) return false;
        }

        for (int j = 0; j < cgraph->n_nodes; ++j) {
            if (j >= node_idx && j <= output_idx) continue;
            const auto * node = cgraph->nodes[j];
            for (auto * root = node->view_src; root; root = root->view_src) {
                if (root == experts) return false;
            }
            for (const auto * src : node->src) {
                if (src == experts) return false;
            }
        }
    } else if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}

static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }

        if (ops.begin()[0] == GGML_OP_MUL_MAT &&
                ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU && !ggml_get_op_params_i32(glu, 1) &&
                ((ggml_cuda_q4k_skinny_is_repacked(ffn_gate->src[0]) && ggml_cuda_q4k_skinny_is_repacked(ffn_up->src[0])) ||
                 (ggml_cuda_q8_skinny_is_repacked(ffn_gate->src[0]) && ggml_cuda_q8_skinny_is_repacked(ffn_up->src[0])))) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        GGML_ASSERT(rms_norm->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(rms_norm->type == GGML_TYPE_F32);

        //rms norm only supports F32
        if (mul->src[0]->type != GGML_TYPE_F32 ||
            mul->src[1]->type != GGML_TYPE_F32 ||
            mul->type != GGML_TYPE_F32) {
            return false;
        }

        if (add && (add->src[0]->type != GGML_TYPE_F32 ||
            add->src[1]->type != GGML_TYPE_F32 ||
            add->type != GGML_TYPE_F32) ) {
            return false;
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx+1];

        GGML_ASSERT(rms_norm->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(rms_norm->type == GGML_TYPE_F32);

        float bias;
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));

        return bias == 0.0f && scale->type == GGML_TYPE_F32;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16 && unary->type != GGML_TYPE_BF16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        // the fused softcap kernel is F32 only
        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
            return false;
        }

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    return false;
}

static bool ggml_cuda_cpy_ranges_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const uintptr_t a0 = (uintptr_t) a->data;
    const uintptr_t b0 = (uintptr_t) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

static int ggml_cuda_try_cpy_batch(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * first = cgraph->nodes[i];
    if (first->op != GGML_OP_CPY || (first->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        first->src[0]->data == nullptr || first->src[1]->data == nullptr) {
        return 0;
    }

    const ggml_tensor * srcs[CUDA_CPY_BATCH_MAX];
    ggml_tensor *       dsts[CUDA_CPY_BATCH_MAX];

    srcs[0] = first->src[0];
    dsts[0] = first->src[1];
    int n    = 1;
    int last = i;

    for (int j = i + 1; j < cgraph->n_nodes && n < CUDA_CPY_BATCH_MAX; ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }
        if (node->op != GGML_OP_CPY || (node->flags & (GGML_TENSOR_FLAG_OUTPUT | GGML_TENSOR_FLAG_COMPUTE)) != GGML_TENSOR_FLAG_COMPUTE) {
            break;
        }

        const ggml_tensor * src = node->src[0];
        ggml_tensor *       dst = node->src[1];

        if (src->type != srcs[0]->type || dst->type != dsts[0]->type ||
            ggml_nelements(src) != ggml_nelements(srcs[0]) || ggml_nelements(dst) != ggml_nelements(dsts[0]) ||
            src->data == nullptr || dst->data == nullptr) {
            break;
        }
        bool same_layout = true;
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            if (src->ne[d] != srcs[0]->ne[d] || src->nb[d] != srcs[0]->nb[d] ||
                dst->ne[d] != dsts[0]->ne[d] || dst->nb[d] != dsts[0]->nb[d]) {
                same_layout = false;
                break;
            }
        }
        if (!same_layout) {
            break;
        }

        bool conflict = false;
        for (int k = 0; k < n && !conflict; ++k) {
            conflict = ggml_cuda_cpy_ranges_overlap(dst, dsts[k]) ||
                       ggml_cuda_cpy_ranges_overlap(dst, srcs[k]) ||
                       ggml_cuda_cpy_ranges_overlap(src, dsts[k]);
        }
        if (conflict) {
            break;
        }

        srcs[n] = src;
        dsts[n] = dst;
        ++n;
        last = j;
    }

    if (n < 2 || !ggml_cuda_cpy_batch(*cuda_ctx, srcs, dsts, n)) {
        return 0;
    }

    return last - i;
}

static const ggml_tensor * ggml_cuda_view_base(const ggml_tensor * t) {
    while (t->view_src != nullptr) {
        t = t->view_src;
    }
    return t;
}

static int ggml_cuda_use_count(const ggml_cgraph * cgraph, const ggml_tensor * t, int from) {
    int uses = 0;
    for (int j = from; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            if (node->src[k] != nullptr && ggml_cuda_view_base(node->src[k]) == t) {
                ++uses;
            }
        }
    }
    return uses;
}

static int ggml_cuda_try_ssm_conv_rollback_fusion(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * get_rows = cgraph->nodes[i];
    if (get_rows->op != GGML_OP_GET_ROWS) {
        return 0;
    }

    const ggml_tensor * state_rows = get_rows->src[0];
    const ggml_tensor * row_idx    = get_rows->src[1];

    if (get_rows->type != GGML_TYPE_F32 || (get_rows->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        state_rows == nullptr || state_rows->type != GGML_TYPE_F32 || state_rows->data == nullptr ||
        state_rows->nb[0] != sizeof(float) || state_rows->nb[1] % sizeof(float) != 0 ||
        row_idx == nullptr || row_idx->type != GGML_TYPE_I32 || row_idx->data == nullptr ||
        ggml_nelements(row_idx) != 1) {
        return 0;
    }

    int pos = i + 1;

    auto next_node = [&]() -> const ggml_tensor * {
        while (pos < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[pos])) {
            ++pos;
        }
        return pos < cgraph->n_nodes ? cgraph->nodes[pos] : nullptr;
    };

    const ggml_tensor * concat = next_node();
    if (concat == nullptr || concat->op != GGML_OP_CONCAT || concat->type != GGML_TYPE_F32 ||
        (concat->flags & GGML_TENSOR_FLAG_OUTPUT) || concat->data == nullptr ||
        concat->src[0] == nullptr || ggml_get_op_params_i32(concat, 0) != 0 ||
        ggml_cuda_view_base(concat->src[0]) != get_rows) {
        return 0;
    }
    ++pos;

    const int64_t C     = concat->ne[1];
    const int64_t n_tok = concat->ne[0] - 3;

    const ggml_tensor * state_window = concat->src[0];
    if (state_window->ne[0] != 3 || state_window->ne[1] != C || state_window->ne[2] != 1 ||
        state_window->ne[3] != 1 || !ggml_is_contiguous(state_window) ||
        state_window->data != get_rows->data) {
        return 0;
    }

    const ggml_tensor * qkv = concat->src[1];
    if (qkv == nullptr || qkv->op != GGML_OP_TRANSPOSE || qkv->type != GGML_TYPE_F32 ||
        qkv->data == nullptr || qkv->ne[0] != n_tok || qkv->ne[1] != C || qkv->ne[2] != 1 ||
        qkv->ne[3] != 1 || n_tok < 1 || n_tok > 32 ||
        qkv->nb[0] != C * sizeof(float) || qkv->nb[1] != sizeof(float)) {
        return 0;
    }

    const ggml_tensor * state_base = ggml_cuda_view_base(state_rows);
    if (state_rows->ne[0] != 3 * C || state_rows->nb[1] < 3 * sizeof(float) ||
        state_rows->nb[1] % (3 * sizeof(float)) != 0 || ggml_cuda_view_base(qkv) == state_base ||
        ((const char *) state_rows->data - (const char *) state_base->data) % state_rows->nb[1] != 0) {
        return 0;
    }

    const float * concat_d = (const float *) concat->data;

    ggml_cuda_ssm_conv_rollback_params params = {};
    params.state        = (const float *) state_rows->data;
    params.state_stride = state_rows->nb[1] / sizeof(float);
    params.row          = (const int32_t *) row_idx->data;
    params.qkv          = (const float *) qkv->data;
    params.qkv_nb0      = qkv->nb[0] / sizeof(float);
    params.qkv_nb1      = qkv->nb[1] / sizeof(float);
    params.n_tok        = n_tok;

    const ggml_tensor * snap_dsts[16];
    while (params.n_snap < (int) (sizeof(params.snap_off) / sizeof(params.snap_off[0]))) {
        const ggml_tensor * cpy = next_node();
        if (cpy == nullptr || cpy->op != GGML_OP_CPY) {
            break;
        }

        const ggml_tensor * src = cpy->src[0];
        const ggml_tensor * dst = cpy->src[1];

        if (cpy->type != GGML_TYPE_F32 || (cpy->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            src == nullptr || dst == nullptr || src->view_src == nullptr || dst->view_src == nullptr ||
            ggml_cuda_view_base(src) != concat || src->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            src->ne[0] != 3 || src->ne[1] != C || src->ne[2] != 1 || src->ne[3] != 1 ||
            src->nb[0] != sizeof(float) || src->nb[1] != concat->nb[1] ||
            ggml_nelements(dst) != 3 * C || !ggml_is_contiguous(dst) ||
            src->data == nullptr || dst->data == nullptr ||
            ggml_cuda_view_base(dst) != state_base ||
            ((const char *) dst->data - (const char *) state_base->data) % state_rows->nb[1] != 0) {
            return 0;
        }

        const int64_t off = (const float *) src->data - concat_d;
        if (off < 0 || off > n_tok) {
            return 0;
        }

        params.snap_off[params.n_snap] = off;
        params.snap_dst[params.n_snap] = (float *) dst->data;
        snap_dsts[params.n_snap]       = dst;
        params.n_snap++;
        ++pos;
    }

    if (params.n_snap == 0) {
        return 0;
    }

    for (int k = 0; k < params.n_snap; ++k) {
        for (int l = k + 1; l < params.n_snap; ++l) {
            if (ggml_cuda_cpy_ranges_overlap(snap_dsts[k], snap_dsts[l])) {
                return 0;
            }
        }
    }

    const ggml_tensor * conv = next_node();
    if (conv == nullptr || conv->op != GGML_OP_SSM_CONV || (conv->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        conv->src[0] == nullptr || ggml_cuda_view_base(conv->src[0]) != concat || conv->src[1] == nullptr ||
        conv->src[1]->type != GGML_TYPE_F32 || conv->src[1]->data == nullptr ||
        conv->src[1]->ne[0] != 4 || conv->src[1]->ne[1] != C || conv->src[1]->nb[0] != sizeof(float) ||
        conv->src[1]->nb[1] % sizeof(float) != 0) {
        return 0;
    }
    ++pos;

    const ggml_tensor * silu = next_node();
    if (silu == nullptr || silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU ||
        silu->type != GGML_TYPE_F32 || silu->src[0] != conv || silu->data == nullptr ||
        silu->ne[0] != C || silu->ne[1] != n_tok || silu->ne[2] != 1 ||
        silu->nb[0] != sizeof(float) || silu->nb[1] % sizeof(float) != 0 || !ggml_is_contiguous(silu)) {
        return 0;
    }

    if (ggml_cuda_use_count(cgraph, get_rows, i + 1) != 1 ||
        ggml_cuda_use_count(cgraph, concat,   i + 1) != params.n_snap + 1 ||
        ggml_cuda_use_count(cgraph, conv,     i + 1) != 1) {
        return 0;
    }

    if (silu->data != qkv->data && ggml_cuda_cpy_ranges_overlap(silu, qkv)) {
        return 0;
    }

    params.w          = (const float *) conv->src[1]->data;
    params.w_nb1      = conv->src[1]->nb[1] / sizeof(float);
    params.dst        = (float *) silu->data;
    params.dst_nb1    = silu->nb[1] / sizeof(float);
    params.n_channels = C;

    ggml_cuda_op_ssm_conv_rollback_fused(*cuda_ctx, params);
    static const bool trace = false;
    if (trace) {
        GGML_LOG_INFO("short-conv-fusion hit=1 device=%d tokens=%" PRId64 " channels=%" PRId64 " snapshots=%d\n",
                      cuda_ctx->device, n_tok, C, params.n_snap);
    }

    return pos - i;
}

static int try_conv(ggml_backend_cuda_context * ctx, const ggml_cgraph * graph, int i) {
    const ggml_tensor * cat = graph->nodes[i];
    if (cat->op != GGML_OP_CONCAT || cat->type != GGML_TYPE_F32 || cat->data == nullptr ||
        (cat->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_get_op_params_i32(cat, 0) != 0 ||
        !ggml_is_contiguous(cat) || cat->ne[2] != 1 || cat->ne[3] != 1) {
        return 0;
    }
    const int64_t C = cat->ne[1], T = cat->ne[0] - 9;
    if (C <= 0 || C % 128 || T < 1024 || T > 65535 || ggml_cuda_info().devices[ctx->device].cc != GGML_CUDA_CC_VOLTA) {
        return 0;
    }

    const ggml_tensor * h = cat->src[0], * q = cat->src[1];
    if (!h || !q || !h->data || !q->data || h->type != GGML_TYPE_F32 || q->type != GGML_TYPE_F32 ||
        h->ne[0] != 9 || h->ne[1] != C || h->ne[2] != 1 || h->ne[3] != 1 || !ggml_is_contiguous(h) ||
        q->op != GGML_OP_TRANSPOSE || q->ne[0] != T || q->ne[1] != C || q->ne[2] != 1 || q->ne[3] != 1 ||
        q->nb[0] != C * sizeof(float) || q->nb[1] != sizeof(float) ||
        !ggml_cuda_tensor_ready_before(graph, h, i) || !ggml_cuda_tensor_ready_before(graph, q, i)) return 0;

    ggml_cuda_ssm_conv_rollback_params p = {};
    p.qkv = (const float *) q->data;
    p.qkv_nb0 = C;
    p.n_tok = T;
    p.n_channels = C;
    const ggml_tensor * snaps[16];
    const ggml_tensor * skipped[32];
    int n_skip = 0, pos = i + 1;
    auto next = [&]() -> const ggml_tensor * {
        while (pos < graph->n_nodes && ggml_cuda_is_view_or_noop(graph->nodes[pos])) ++pos;
        return pos < graph->n_nodes ? graph->nodes[pos] : nullptr;
    };
    auto consume = [&](const ggml_tensor * node) {
        if (!node || (node->flags & GGML_TENSOR_FLAG_OUTPUT) || n_skip == 32) return false;
        skipped[n_skip++] = node;
        ++pos;
        return true;
    };
    const ggml_tensor * node;
    while ((node = next()) && node->op == GGML_OP_CPY) {
        const auto * src = node->src[0], * dst = node->src[1];
        if (p.n_snap == 16 || !src || !dst || !src->data || !dst->data || src->type != GGML_TYPE_F32 ||
            dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || node->data != dst->data ||
            ggml_cuda_view_base(src) != cat || src->ne[0] != 9 || src->ne[1] != C || src->ne[2] != 1 || src->ne[3] != 1 ||
            src->nb[0] != sizeof(float) || src->nb[1] != cat->nb[1] || ggml_nelements(dst) != 9 * C ||
            !ggml_cuda_tensor_ready_before(graph, dst, i)) return 0;
        const uintptr_t addr = (uintptr_t) src->data, base = (uintptr_t) cat->data;
        if (addr < base || (addr - base) % sizeof(float) || (addr - base) / sizeof(float) > (uint64_t) T || !consume(node)) return 0;
        p.snap_off[p.n_snap] = (addr - base) / sizeof(float);
        p.snap_dst[p.n_snap] = (float *) dst->data;
        snaps[p.n_snap++] = dst;
    }
    const ggml_tensor * weight = nullptr, * sum = nullptr;
    for (int k = 0; k < 4; ++k) {
        const auto * wc = next();
        const ggml_tensor * shifted_cont = nullptr;
        if (wc && wc->op == GGML_OP_CONT && wc->src[0] && ggml_cuda_view_base(wc->src[0]) == cat) {
            if (!consume(wc)) return 0;
            shifted_cont = wc;
            wc = next();
        }
        if (!wc || wc->op != GGML_OP_CONT || !wc->src[0] || !consume(wc)) return 0;
        const auto * wv = wc->src[0];
        const auto * w = ggml_cuda_view_base(wv);
        if (!w->data || (k && weight != w) ||
            (w->type != GGML_TYPE_F32 && w->type != GGML_TYPE_F16 && w->type != GGML_TYPE_BF16) ||
            w->ne[0] != 4 || w->ne[1] != C || w->ne[2] != 1 || w->ne[3] != 1 ||
            w->nb[0] != ggml_type_size(w->type) || w->nb[1] % w->nb[0] ||
            wv->ne[0] != 1 || wv->ne[1] != C || wv->ne[2] != 1 || wv->ne[3] != 1 || wv->type != w->type ||
            wv->nb[1] != w->nb[1] || wv->data != (const char *) w->data + k * w->nb[0] ||
            !ggml_cuda_tensor_ready_before(graph, w, i)) return 0;
        weight = w;
        const ggml_tensor * wt = wc;
        if (w->type != GGML_TYPE_F32) {
            const auto * cast = next();
            if (!cast || cast->op != GGML_OP_CPY || cast->type != GGML_TYPE_F32 ||
                !cast->src[0] || cast->src[1] != cast ||
                ggml_cuda_view_base(cast->src[0]) != wc || !consume(cast)) return 0;
            wt = cast;
        }
        const auto * mul = next();
        if (!mul || mul->op != GGML_OP_MUL || !mul->src[0] || !mul->src[1] ||
            (mul->src[1] != wt && ggml_cuda_view_base(mul->src[1]) != wt) || !consume(mul)) return 0;
        const auto * tap = shifted_cont ? shifted_cont->src[0] : mul->src[0];
        if ((shifted_cont && mul->src[0] != shifted_cont) ||
            ggml_cuda_view_base(tap) != cat || tap->type != GGML_TYPE_F32 || tap->ne[0] != C || tap->ne[1] != T ||
            tap->ne[2] != 1 || tap->ne[3] != 1 || tap->nb[0] != cat->nb[1] || tap->nb[1] != sizeof(float) ||
            tap->data != (const char *) cat->data + k * 3 * sizeof(float) || !ggml_are_same_shape(mul, tap)) return 0;
        if (k == 0) { sum = mul; continue; }
        const auto * add = next();
        if (!add || add->op != GGML_OP_ADD || add->src[0] != sum || add->src[1] != mul ||
            !ggml_are_same_shape(add, mul) || !consume(add)) return 0;
        sum = add;
    }
    const auto * out = next();
    if (!out || out->op != GGML_OP_UNARY || ggml_get_unary_op(out) != GGML_UNARY_OP_SILU || out->src[0] != sum ||
        out->type != GGML_TYPE_F32 || !out->data || !ggml_is_contiguous(out) || !ggml_are_same_shape(out, sum)) return 0;
    if (ggml_cuda_use_count(graph, cat, i + 1) != p.n_snap + 4) return 0;

    for (int k = p.n_snap; k < n_skip; ++k) {
        if (ggml_cuda_use_count(graph, skipped[k], i + 1) != (skipped[k]->op == GGML_OP_CPY ? 2 : 1)) return 0;
    }
    const auto overlaps_input = [&](const ggml_tensor * t) {
        return ggml_cuda_cpy_ranges_overlap(t, q) || ggml_cuda_cpy_ranges_overlap(t, h) || ggml_cuda_cpy_ranges_overlap(t, weight);
    };
    const ggml_tensor * hidden = nullptr, * gated = nullptr;

    if ((!(out->flags & GGML_TENSOR_FLAG_OUTPUT)) && ggml_cuda_use_count(graph, out, pos + 1) == 1) {
        const int silu_pos = pos++;
        const auto * inner = next();
        if (inner && inner->op == GGML_OP_ADD && !(inner->flags & GGML_TENSOR_FLAG_OUTPUT) &&
            inner->src[1] && ggml_cuda_view_base(inner->src[1]) == out && inner->src[1]->data == out->data &&
            ggml_is_contiguous(inner->src[1]) && ggml_are_same_shape(inner, inner->src[1]) &&
            ggml_cuda_use_count(graph, inner, pos + 1) == 1) {
            ++pos;
            const auto * outer = next();
            const auto * g = inner->src[0];
            const auto * x = outer ? outer->src[0] : nullptr;
            if (outer && outer->op == GGML_OP_ADD && outer->src[1] == inner && g && x &&
                outer->type == GGML_TYPE_F32 && inner->type == GGML_TYPE_F32 && outer->data &&
                ggml_is_contiguous(outer) && !overlaps_input(outer) && ggml_are_same_shape(outer, inner) &&
                ggml_are_same_shape(g, inner) && ggml_are_same_shape(x, outer) &&
                g->data && x->data && g->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(g) && ggml_is_contiguous(x) &&
                ggml_cuda_tensor_ready_before(graph, g, i) && ggml_cuda_tensor_ready_before(graph, x, i) &&
                (outer->data == g->data || !ggml_cuda_cpy_ranges_overlap(outer, g)) &&
                (outer->data == x->data || !ggml_cuda_cpy_ranges_overlap(outer, x))) {
                hidden = x;
                gated = g;
                out = outer;
            }
        }
        if (!hidden) pos = silu_pos;
    }
    const bool scratch = overlaps_input(out);
    if (scratch && (overlaps_input(cat) || ggml_cuda_cpy_ranges_overlap(cat, out) || ggml_nbytes(cat) < ggml_nbytes(out))) return 0;
    for (int k = 0; k < p.n_snap; ++k) {
        if (overlaps_input(snaps[k]) || ggml_cuda_cpy_ranges_overlap(snaps[k], out) ||
            (hidden && (ggml_cuda_cpy_ranges_overlap(snaps[k], hidden) || ggml_cuda_cpy_ranges_overlap(snaps[k], gated))) ||
            ggml_cuda_cpy_ranges_overlap(snaps[k], cat)) return 0;
        for (int j = 0; j < k; ++j) if (ggml_cuda_cpy_ranges_overlap(snaps[k], snaps[j])) return 0;
    }
    p.dst = (float *) (scratch ? cat->data : out->data);
    p.dst_nb1 = C;
    p.w_nb1 = weight->nb[1] / weight->nb[0];
    ggml_cuda_op_ple_conv4(*ctx, p, (const float *) h->data, weight, hidden ? (const float *) hidden->data : nullptr,
                           gated ? (const float *) gated->data : nullptr);
    if (scratch) CUDA_CHECK(cudaMemcpyAsync(out->data, p.dst, ggml_nbytes(out), cudaMemcpyDeviceToDevice, ctx->stream()));
    static const bool trace = false;
    if (trace) GGML_LOG_INFO("ple-conv4 hit=1 device=%d tokens=%" PRId64 " snapshots=%d scratch=%d residual=%d\n", ctx->device, T, p.n_snap, scratch, hidden != nullptr);
    return pos - i;
}

static int try_filter(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * concat = cgraph->nodes[i];
    if (concat->op != GGML_OP_CONCAT || concat->type != GGML_TYPE_F32 || concat->data == nullptr ||
        concat->flags & GGML_TENSOR_FLAG_OUTPUT || ggml_get_op_params_i32(concat, 0) != 0 ||
        !ggml_is_contiguous(concat) || concat->ne[2] != 1 || concat->ne[3] != 1) {
        return 0;
    }
    const int64_t C = concat->ne[1];
    const int64_t n_tok = concat->ne[0] - 3;

    const auto reject = [&](const char *) {

        return 0;
    };
    if (C <= 0 || C % 128 != 0 || n_tok < 1024 || n_tok > 65535 * 32 ||
        ggml_cuda_info().devices[cuda_ctx->device].cc != GGML_CUDA_CC_VOLTA) {
        return reject("geometry");
    }

    const ggml_tensor * state_window = concat->src[0];
    const ggml_tensor * qkv = concat->src[1];
    if (state_window == nullptr || state_window->type != GGML_TYPE_F32 || state_window->data == nullptr ||
        state_window->ne[0] != 3 || state_window->ne[1] != C || state_window->ne[2] != 1 || state_window->ne[3] != 1 ||
        !ggml_is_contiguous(state_window) ||
        !ggml_cuda_tensor_ready_before(cgraph, ggml_cuda_view_base(state_window), i) ||
        qkv == nullptr || qkv->op != GGML_OP_TRANSPOSE || qkv->type != GGML_TYPE_F32 || qkv->data == nullptr ||
        qkv->ne[0] != n_tok || qkv->ne[1] != C || qkv->ne[2] != 1 || qkv->ne[3] != 1 ||
        qkv->nb[0] < C * sizeof(float) || qkv->nb[0] % sizeof(float) != 0 || qkv->nb[1] != sizeof(float) ||
        !ggml_cuda_tensor_ready_before(cgraph, ggml_cuda_view_base(qkv), i)) {
        return reject("inputs");
    }

    int pos = i + 1;

    auto next_node = [&]() -> const ggml_tensor * {
        while (pos < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[pos])) {
            ++pos;
        }
        return pos < cgraph->n_nodes ? cgraph->nodes[pos] : nullptr;
    };

    const uintptr_t concat_d = (uintptr_t) concat->data;

    ggml_cuda_ssm_conv_rollback_params params = {};
    params.qkv          = (const float *) qkv->data;
    params.qkv_nb0      = qkv->nb[0] / sizeof(float);
    params.qkv_nb1      = qkv->nb[1] / sizeof(float);
    params.n_tok        = n_tok;

    const ggml_tensor * snap_dsts[16];
    while (params.n_snap < (int) (sizeof(params.snap_off) / sizeof(params.snap_off[0]))) {
        const ggml_tensor * cpy = next_node();
        if (cpy == nullptr || cpy->op != GGML_OP_CPY) {
            break;
        }

        const ggml_tensor * src = cpy->src[0];
        const ggml_tensor * dst = cpy->src[1];

        if (cpy->type != GGML_TYPE_F32 || (cpy->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            src == nullptr || dst == nullptr || src->view_src == nullptr || dst->view_src == nullptr ||
            ggml_cuda_view_base(src) != concat || src->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            src->ne[0] != 3 || src->ne[1] != C || src->ne[2] != 1 || src->ne[3] != 1 ||
            src->nb[0] != sizeof(float) || src->nb[1] != concat->nb[1] ||
            ggml_nelements(dst) != 3 * C || !ggml_is_contiguous(dst) ||
            src->data == nullptr || dst->data == nullptr || cpy->data != dst->data ||
            !ggml_cuda_tensor_ready_before(cgraph, ggml_cuda_view_base(dst), i)) {
            return reject("snapshot-layout");
        }

        const uintptr_t addr = (uintptr_t) src->data;
        if (addr < concat_d || (addr - concat_d) % sizeof(float) != 0 ||
            (addr - concat_d) / sizeof(float) > (uint64_t) n_tok) {
            return reject("snapshot-offset");
        }

        params.snap_off[params.n_snap] = (addr - concat_d) / sizeof(float);
        params.snap_dst[params.n_snap] = (float *) dst->data;
        snap_dsts[params.n_snap]       = dst;
        params.n_snap++;
        ++pos;
    }

    for (int k = 0; k < params.n_snap; ++k) {
        for (int l = k + 1; l < params.n_snap; ++l) {
            if (ggml_cuda_cpy_ranges_overlap(snap_dsts[k], snap_dsts[l])) {
                return reject("snapshot-overlap");
            }
        }
    }

    const ggml_tensor * conv = next_node();
    if (conv == nullptr || conv->op != GGML_OP_SSM_CONV || (conv->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        conv->src[0] == nullptr || ggml_cuda_view_base(conv->src[0]) != concat || conv->src[1] == nullptr ||
        conv->src[1]->type != GGML_TYPE_F32 || conv->src[1]->data == nullptr ||
        conv->src[1]->ne[0] != 4 || conv->src[1]->ne[1] != C || conv->src[1]->nb[0] != sizeof(float) ||
        conv->src[1]->nb[1] % sizeof(float) != 0) {
        return reject("conv");
    }
    ++pos;

    const ggml_tensor * silu = next_node();
    if (silu == nullptr || silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU ||
        silu->type != GGML_TYPE_F32 || silu->src[0] != conv || silu->data == nullptr ||
        silu->ne[0] != C || silu->ne[1] != n_tok || silu->ne[2] != 1 ||
        silu->nb[0] != sizeof(float) || silu->nb[1] % sizeof(float) != 0 || !ggml_is_contiguous(silu)) {
        return reject("silu");
    }

    if (ggml_cuda_use_count(cgraph, concat,   i + 1) != params.n_snap + 1 ||
        ggml_cuda_use_count(cgraph, conv,     i + 1) != 1) {
        return reject("use-count");
    }

    const bool output_alias = ggml_cuda_cpy_ranges_overlap(silu, qkv);

    params.w          = (const float *) conv->src[1]->data;
    params.w_nb1      = conv->src[1]->nb[1] / sizeof(float);
    params.dst        = (float *) silu->data;
    params.dst_nb1    = silu->nb[1] / sizeof(float);
    params.n_channels = C;

    const ggml_tensor * w = conv->src[1];
    if (conv->src[0] != concat || !ggml_are_same_shape(conv, silu) ||
        w->ne[2] != 1 || w->ne[3] != 1 || !ggml_cuda_tensor_ready_before(cgraph, ggml_cuda_view_base(w), i) ||
        ggml_cuda_cpy_ranges_overlap(silu, state_window) || ggml_cuda_cpy_ranges_overlap(silu, w)) {
        return reject("conv-input-or-alias");
    }
    for (int k = 0; k < params.n_snap; ++k) {
        const ggml_tensor * dst = snap_dsts[k];
        if (ggml_cuda_cpy_ranges_overlap(dst, state_window) || ggml_cuda_cpy_ranges_overlap(dst, qkv) ||
            ggml_cuda_cpy_ranges_overlap(dst, w) || ggml_cuda_cpy_ranges_overlap(dst, silu) ||
            ggml_cuda_cpy_ranges_overlap(dst, concat)) {
            return reject("snapshot-alias");
        }
    }
    float * halo = nullptr;
    if (output_alias) {
        if (ggml_cuda_cpy_ranges_overlap(concat, qkv) || ggml_cuda_cpy_ranges_overlap(concat, silu) ||
            ggml_cuda_cpy_ranges_overlap(concat, state_window) || ggml_cuda_cpy_ranges_overlap(concat, w) ||
            ggml_nbytes(concat) < ggml_nbytes(silu)) {
            return reject("qkv-output-alias-no-scratch");
        }

        if ((silu->data == qkv->data) && silu->nb[1] == qkv->nb[0]) {
            halo = (float *) concat->data;
        } else {
            params.dst = (float *) concat->data;
        }
    }
    ggml_cuda_op_ssm_conv_rollback_long(*cuda_ctx, params, (const float *) state_window->data, halo);
    if (output_alias && halo == nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(silu->data, params.dst, ggml_nbytes(silu), cudaMemcpyDeviceToDevice, cuda_ctx->stream()));
    }
    static const bool trace = false;
    if (trace) {
        GGML_LOG_INFO("long-conv-fusion hit=1 device=%d tokens=%" PRId64 " channels=%" PRId64 " snapshots=%d halo=%d\n",
                      cuda_ctx->device, n_tok, C, params.n_snap, halo != nullptr);
    }
    return pos - i;
}

static int ggml_cuda_match_mul_mat_multi(const ggml_cgraph * cgraph, int node_idx,
                                         const ggml_tensor * src0s[4], ggml_tensor * dsts[4],
                                         bool q4k) {
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL_MAT) {
        return 0;
    }
    const ggml_tensor * src1 = first->src[1];
    if (src1 == nullptr || src1->type != GGML_TYPE_F32 || !ggml_is_contiguous(src1) ||
            src1->ne[2] != 1 || src1->ne[3] != 1 || src1->ne[1] < 1 || src1->ne[1] > 64) {
        return 0;
    }
    const int64_t k = first->src[0]->ne[0];
    if (k % 32 != 0) {
        return 0;
    }
    int n = 0;
    while (n < 4 && node_idx + n < cgraph->n_nodes) {
        ggml_tensor * node = cgraph->nodes[node_idx + n];
        if (node->op != GGML_OP_MUL_MAT || node->src[1] != src1 ||
                (node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            break;
        }
        const ggml_tensor * w = node->src[0];
        if (w->ne[0] != k) {
            break;
        }
        if (q4k) {

            if (!ggml_cuda_q4k_skinny_is_repacked(w) || w->type != first->src[0]->type) {
                break;
            }
        } else {

            if (ggml_cuda_q4k_skinny_is_repacked(w)) {
                break;
            }
            const bool repacked = ggml_cuda_q8_skinny_is_repacked(w);
            const bool narrow = w->type == GGML_TYPE_Q8_0 && w->view_src == nullptr && w->op == GGML_OP_NONE &&
                                w->ne[1] % 32 != 0;
            if (!repacked && (!narrow || src1->ne[1] > 16)) {
                break;
            }
        }
        if (node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node)) {
            break;
        }
        src0s[n] = w;
        dsts[n]  = node;
        ++n;
    }
    return n >= 2 ? n : 0;
}

static int ggml_cuda_match_mul_mat_multi_large(const ggml_cgraph * cgraph, int node_idx,
                                               const ggml_tensor * src0s[4], ggml_tensor * dsts[4]) {
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL_MAT) {
        return 0;
    }
    const ggml_tensor * src1 = first->src[1];
    if (src1 == nullptr || src1->type != GGML_TYPE_F32 || !ggml_is_contiguous(src1) ||
            src1->ne[2] != 1 || src1->ne[3] != 1 || src1->ne[1] <= 16) {
        return 0;
    }
    const int64_t k = first->src[0]->ne[0];
    int n = 0;
    while (n < 4 && node_idx + n < cgraph->n_nodes) {
        ggml_tensor * node = cgraph->nodes[node_idx + n];
        if (node->op != GGML_OP_MUL_MAT || node->src[1] != src1 ||
                (node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            break;
        }
        const ggml_tensor * w = node->src[0];
        const bool repacked_q4k = ggml_cuda_q4k_skinny_is_repacked(w);
        const bool repacked = ggml_cuda_q8_skinny_is_repacked(w);
        const bool q8_0 = w->type == GGML_TYPE_Q8_0 && w->view_src == nullptr && w->op == GGML_OP_NONE &&
                          ggml_is_contiguous(w);
        const bool f16 = w->type == GGML_TYPE_F16 && ggml_is_contiguous(w);
        if (w->ne[0] != k || (!repacked && !repacked_q4k && !q8_0 && !f16)) {
            break;
        }
        if (node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node) || node->op_params[0] == GGML_PREC_F32) {
            break;
        }
        src0s[n] = w;
        dsts[n]  = node;
        ++n;
    }
    return n >= 2 ? n : 0;
}

static int ggml_cuda_match_mul_mat_vec_f_multi(const ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph,
                                               int node_idx, const ggml_tensor * src0s[4], ggml_tensor * dsts[4]) {
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL_MAT || (first->src[0]->type != GGML_TYPE_F32 && first->src[0]->type != GGML_TYPE_BF16)) {
        return 0;
    }
    const ggml_tensor * src1 = first->src[1];
    int n = 0;
    int64_t rows = 0;
    while (n < 4 && node_idx + n < cgraph->n_nodes) {
        ggml_tensor * node = cgraph->nodes[node_idx + n];
        if (node->op != GGML_OP_MUL_MAT || node->src[1] != src1 || (node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            break;
        }
        const ggml_tensor * w = node->src[0];
        if (w->type != first->src[0]->type || w->ne[0] != first->src[0]->ne[0] ||
                rows + w->ne[1] > GGML_CUDA_MAX_SPLIT_TILES || !ggml_cuda_mul_mat_vec_f_split_covers(ctx, w, src1, node)) {
            break;
        }
        rows += w->ne[1];
        src0s[n] = w;
        dsts[n]  = node;
        ++n;
    }
    return n >= 2 ? n : 0;
}

static bool ggml_cuda_mul_mat_multi_shared_src1(ggml_backend_cuda_context & ctx,
                                                 const ggml_tensor * const src0s[4], ggml_tensor * const dsts[4],
                                                 const int n_nodes, const ggml_tensor * src1) {
    if (!ggml_cuda_mul_mat_cublas_compute_f16(ctx)) {
        return false;
    }

    const int64_t k = src1->ne[0];
    const int64_t m = src1->ne[1];

    ggml_cuda_pool_alloc<half> src1_f16(ctx.pool(), ggml_nelements(src1));
    const to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(GGML_TYPE_F32);
    GGML_ASSERT(to_fp16 != nullptr);
    to_fp16(src1->data, src1_f16.get(), ggml_nelements(src1), ctx.stream());

    ggml_tensor src1_tmp = *src1;
    src1_tmp.type = GGML_TYPE_F16;
    src1_tmp.data = src1_f16.get();
    src1_tmp.extra = nullptr;
    src1_tmp.nb[0] = sizeof(half);
    src1_tmp.nb[1] = src1_tmp.nb[0] * k;
    src1_tmp.nb[2] = src1_tmp.nb[1] * m;
    src1_tmp.nb[3] = src1_tmp.nb[2];

    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor * w = src0s[i];
        if (w->type == GGML_TYPE_F16) {
            ggml_cuda_mul_mat_cublas(ctx, w, &src1_tmp, dsts[i]);
            continue;
        }

        ggml_cuda_pool_alloc<half> src0_f16(ctx.pool(), ggml_nelements(w));
        if (ggml_cuda_q8_skinny_is_repacked(w)) {
            ggml_cuda_q8_skinny_to_f16(w, src0_f16.get(), ctx.stream());
        } else if (ggml_cuda_q4k_skinny_is_repacked(w)) {
            ggml_cuda_q4k_skinny_to_f16(w, src0_f16.get(), ctx.stream());
        } else {
            const to_fp16_cuda_t to_fp16_w = ggml_get_to_fp16_cuda(w->type);
            GGML_ASSERT(to_fp16_w != nullptr);
            to_fp16_w(w->data, src0_f16.get(), ggml_nelements(w), ctx.stream());
        }

        ggml_tensor src0_tmp = *w;
        src0_tmp.type = GGML_TYPE_F16;
        src0_tmp.data = src0_f16.get();
        src0_tmp.extra = nullptr;
        src0_tmp.nb[0] = sizeof(half);
        src0_tmp.nb[1] = src0_tmp.nb[0] * w->ne[0];
        src0_tmp.nb[2] = src0_tmp.nb[1] * w->ne[1];
        src0_tmp.nb[3] = src0_tmp.nb[2] * w->ne[2];

        ggml_cuda_mul_mat_cublas(ctx, &src0_tmp, &src1_tmp, dsts[i]);
    }

    return true;
}

static int ggml_cuda_match_hc_pre_mm(ggml_cgraph * cgraph, int i, const ggml_tensor * src0s[4], ggml_tensor * dsts[4], int & j);

static bool ggml_cuda_hc_pre_reads_mixer(const ggml_tensor * hc_pre, const ggml_tensor * mul, const ggml_tensor * mm_up,
                                         int64_t m) {
    if (hc_pre->op != GGML_OP_DSV4_HC_PRE || hc_pre->type != GGML_TYPE_F32 || !ggml_is_contiguous(hc_pre) ||
            ggml_get_op_params_i32(hc_pre, 1) == 0) {
        return false;
    }
    const ggml_tensor * x = hc_pre->src[0];
    const ggml_tensor * w = hc_pre->src[1];
    auto base = [](const ggml_tensor * t) {
        while (t->view_src != nullptr) {
            t = t->view_src;
        }
        return t;
    };
    if (x == nullptr || w == nullptr || base(x) != mul || base(w) != mm_up || x->data != mul->data || w->data != mm_up->data ||
            x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || !ggml_is_contiguous(w) ||
            !ggml_are_same_shape(x, w) || x->ne[2] != m || x->ne[3] != 1) {
        return false;
    }
    return hc_pre->ne[0] == x->ne[0] && hc_pre->ne[1] == m && hc_pre->ne[2] == 1 && hc_pre->ne[3] == 1 &&
           ggml_nelements(x) == ggml_nelements(mul) && mm_up->ne[0] == x->ne[0] * x->ne[1];
}

// try and fuse nodes and return the number of nodes to skip

static int ggml_cuda_try_fuse_hc_mix(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i0) {

    ggml_tensor * mm_inject = nullptr;
    int i = i0;
    if (cgraph->nodes[i0]->op == GGML_OP_MUL_MAT) {
        if (i0 + 1 >= cgraph->n_nodes || cgraph->nodes[i0 + 1]->op != GGML_OP_SCALE ||
                cgraph->nodes[i0 + 1]->src[0] != cgraph->nodes[i0]) {
            return 0;
        }
        mm_inject = cgraph->nodes[i0];
        i = i0 + 1;
    }
    ggml_tensor * node = cgraph->nodes[i];
    ggml_tensor * scale_inv_hc = nullptr;
    ggml_tensor * scale_gate   = nullptr;
    ggml_tensor * hc_post      = nullptr;
    int j = i;
    if (node->op == GGML_OP_SCALE) {
        if (i + 5 >= cgraph->n_nodes ||
                cgraph->nodes[i + 1]->op != GGML_OP_UNARY || ggml_get_unary_op(cgraph->nodes[i + 1]) != GGML_UNARY_OP_SIGMOID ||
                cgraph->nodes[i + 2]->op != GGML_OP_SCALE || cgraph->nodes[i + 3]->op != GGML_OP_DSV4_HC_POST ||
                !ggml_check_edges(cgraph, i, {{1, 0, 0}, {2, 0, 1}, {3, 2, 2}, {4, 0, 3}}) ||
                node->src[0]->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32) {
            return 0;
        }
        scale_inv_hc = node;
        scale_gate   = cgraph->nodes[i + 2];
        hc_post      = cgraph->nodes[i + 3];
        j = i + 4;
    } else if (mm_inject != nullptr) {
        return 0;
    }
    if (j + 1 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * rms_norm = cgraph->nodes[j];
    ggml_tensor * mul      = cgraph->nodes[j + 1];
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL ||
            (mul->src[0] != rms_norm && mul->src[1] != rms_norm)) {
        return 0;
    }

    const int k = ggml_cuda_next_real_node(cgraph, j + 1);
    if (k < 0 || k + 3 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * mm_down = cgraph->nodes[k];
    ggml_tensor * scale   = cgraph->nodes[k + 1];
    ggml_tensor * silu    = cgraph->nodes[k + 2];
    ggml_tensor * mm_up   = cgraph->nodes[k + 3];
    if (mm_down->op != GGML_OP_MUL_MAT || scale->op != GGML_OP_SCALE || silu->op != GGML_OP_UNARY ||
            ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || mm_up->op != GGML_OP_MUL_MAT ||
            scale->src[0] != mm_down || silu->src[0] != scale || mm_up->src[1] != silu ||
            ggml_get_op_params_f32(scale, 1) != 0.0f) {
        return 0;
    }
    const ggml_tensor * x = mm_down->src[1];
    const ggml_tensor * x_base = x;
    while (x_base->view_src != nullptr) {
        x_base = x_base->view_src;
    }
    const int64_t m = x->ne[1];
    if (x_base != mul || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->data != mul->data ||
            x->ne[2] != 1 || x->ne[3] != 1 || ggml_nelements(x) != ggml_nelements(mul) ||
            mm_down->type != GGML_TYPE_F32 || mm_up->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm_up) ||
            mm_up->ne[1] != m || silu->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32 ||
            !ggml_cuda_q8_skinny_hc_down_up_supported(mm_down->src[0], mm_up->src[0], m) ||
            !ggml_cuda_hc_mix_norm_supported(hc_post, scale_inv_hc, rms_norm, mul) ||
            !ggml_cuda_hc_mix_norm_ranges_ok(hc_post, scale_inv_hc ? scale_inv_hc->src[0] : nullptr, rms_norm, mul)) {
        return 0;
    }

    if (mm_inject != nullptr && (mm_inject->type != GGML_TYPE_F32 || mm_inject->src[0]->type != GGML_TYPE_F32 ||
            mm_inject->ne[1] != m || mm_inject->ne[0] != hc_post->src[1]->ne[1] ||
            !ggml_cuda_mul_mat_vec_f_split_covers(*cuda_ctx, mm_inject->src[0], mm_inject->src[1], mm_inject))) {
        return 0;
    }

    ggml_tensor * hc_pre = nullptr;
    int i_pre = -1;
    int j_mm  = -1;
    int n_mm  = 0;
    const ggml_tensor * pre_src0s[4];
    ggml_tensor * pre_dsts[4];
    {
        const int ip = ggml_cuda_next_real_node(cgraph, k + 3);
        ggml_tensor * cand = ip >= 0 ? cgraph->nodes[ip] : nullptr;
        if (cand != nullptr && ggml_cuda_hc_pre_reads_mixer(cand, mul, mm_up, m) &&
                ggml_cuda_q8_skinny_hc_up_pre_supported(mm_up->src[0], m, cand->src[0]->ne[1])) {
            hc_pre = cand;
            i_pre  = ip;
            n_mm   = ggml_cuda_match_hc_pre_mm(cgraph, i_pre, pre_src0s, pre_dsts, j_mm);
        }
    }

    int idxs[16];
    ggml_op ops[16];
    int n = 0;
    if (mm_inject != nullptr) {
        idxs[n] = i0; ops[n] = GGML_OP_MUL_MAT; ++n;
    }
    if (hc_post != nullptr) {
        for (int t = 0; t < 4; ++t) {
            idxs[n] = i + t;
            ops[n]  = cgraph->nodes[i + t]->op;
            ++n;
        }
    }
    idxs[n] = j;     ops[n] = cgraph->nodes[j]->op;     ++n;
    idxs[n] = j + 1; ops[n] = cgraph->nodes[j + 1]->op; ++n;
    for (int t = 0; t < 4; ++t) {
        idxs[n] = k + t;
        ops[n]  = cgraph->nodes[k + t]->op;
        ++n;
    }
    if (hc_pre != nullptr) {
        idxs[n] = i_pre; ops[n] = GGML_OP_DSV4_HC_PRE; ++n;
        for (int t = 0; t < n_mm; ++t) {
            idxs[n] = j_mm + t; ops[n] = GGML_OP_MUL_MAT; ++n;
        }
    }
    int outputs[9];
    int n_out = 0;
    if (hc_post != nullptr) {
        outputs[n_out++] = i + 3;
    }
    outputs[n_out++] = j + 1;
    outputs[n_out++] = k + 3;
    if (hc_pre != nullptr) {
        outputs[n_out++] = i_pre;
        for (int t = 0; t < n_mm; ++t) {
            outputs[n_out++] = j_mm + t;
        }
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n, ops, outputs, n_out)) {
        return 0;
    }

    ggml_cuda_pool_alloc<half> x_f16(cuda_ctx->pool(), ggml_nelements(mul));
    ggml_cuda_op_hc_mix_norm(*cuda_ctx, hc_post, scale_inv_hc, scale_gate, rms_norm, mul, x_f16.get(), mm_inject);
    ggml_cuda_pool_alloc<half> mixed_f16(cuda_ctx->pool());
    if (n_mm > 0) {
        mixed_f16.alloc(ggml_nelements(hc_pre));
    }
    ggml_cuda_q8_skinny_hc_down_up(*cuda_ctx, mm_down->src[0], mm_up->src[0], x_f16.get(), m,
                                   ggml_get_op_params_f32(scale, 0), (float *) mm_up->data,
                                   hc_pre != nullptr ? (const float *) mul->data : nullptr,
                                   hc_pre != nullptr ? (float *) hc_pre->data : nullptr,
                                   n_mm > 0 ? mixed_f16.get() : nullptr,
                                   hc_pre != nullptr ? ggml_get_op_params_f32(hc_pre, 0) : 0.0f);
    if (n_mm > 0) {
        const bool ok = n_mm == 1 ? ggml_cuda_q8_skinny_mul_mat(*cuda_ctx, pre_src0s[0], hc_pre, pre_dsts[0], mixed_f16.get())
                                  : ggml_cuda_q8_skinny_mul_mat_multi(*cuda_ctx, pre_src0s, pre_dsts, n_mm, hc_pre, mixed_f16.get());
        GGML_ASSERT(ok);
        return j_mm + n_mm - 1 - i0;
    }
    return (hc_pre != nullptr ? i_pre : k + 3) - i0;
}

static int ggml_cuda_narrow_f16_consumer(const ggml_cgraph * cgraph, int last, const ggml_tensor * out) {
    const int j = ggml_cuda_next_real_node(cgraph, last);
    if (j < 0 || !ggml_is_contiguous(out) || out->type != GGML_TYPE_F32) {
        return -1;
    }
    const ggml_tensor * mm = cgraph->nodes[j];
    if (mm->op != GGML_OP_MUL_MAT) {
        return -1;
    }
    const ggml_tensor * src1 = mm->src[1];
    if (src1 != out && !(src1->view_src == out && src1->data == out->data && ggml_is_contiguous(src1) &&
                         ggml_nelements(src1) == ggml_nelements(out))) {
        return -1;
    }
    if (src1->ne[1] > 16 || !ggml_cuda_q8_skinny_mul_mat_supported(mm->src[0], src1, mm)) {
        return -1;
    }
    const int next = ggml_cuda_next_real_node(cgraph, j);
    if (next >= 0 && cgraph->nodes[next]->op == GGML_OP_MUL_MAT && cgraph->nodes[next]->src[1] == src1) {
        return -1;
    }
    return j;
}

static int ggml_cuda_match_hc_pre_mm(ggml_cgraph * cgraph, int i, const ggml_tensor * src0s[4], ggml_tensor * dsts[4], int & j) {
    ggml_tensor * hc_pre = cgraph->nodes[i];
    j = ggml_cuda_next_real_node(cgraph, i);
    if (j < 0 || cgraph->nodes[j]->op != GGML_OP_MUL_MAT || cgraph->nodes[j]->src[1] != hc_pre) {
        return 0;
    }

    int n_mm = ggml_cuda_match_mul_mat_multi(cgraph, j, src0s, dsts, false);
    if (n_mm > 0) {
        int out_nodes[4] = { j, j + 1, j + 2, j + 3 };
        if (!ggml_cuda_q8_skinny_mul_mat_multi_supported(src0s, dsts, n_mm, hc_pre) ||
                !ggml_cuda_check_fusion_memory_ranges(cgraph, j, n_mm, out_nodes, n_mm)) {
            return 0;
        }
    } else {
        ggml_tensor * mm = cgraph->nodes[j];
        if (!ggml_cuda_q8_skinny_mul_mat_supported(mm->src[0], hc_pre, mm)) {
            return 0;
        }
        n_mm     = 1;
        src0s[0] = mm->src[0];
        dsts[0]  = mm;
    }

    const int after = ggml_cuda_next_real_node(cgraph, j + n_mm - 1);
    if (after >= 0 && cgraph->nodes[after]->op == GGML_OP_GLU) {
        return 0;
    }
    return n_mm;
}

static int ggml_cuda_try_fuse_hc_pre_mm(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    ggml_tensor * hc_pre = cgraph->nodes[i];
    if (hc_pre->op != GGML_OP_DSV4_HC_PRE || hc_pre->type != GGML_TYPE_F32 || !ggml_is_contiguous(hc_pre) ||
            hc_pre->ne[2] != 1 || hc_pre->ne[3] != 1 || hc_pre->ne[1] < 1 || hc_pre->ne[1] > 16) {
        return 0;
    }
    const ggml_tensor * src0s[4];
    ggml_tensor * dsts[4];
    int j = -1;
    const int n_mm = ggml_cuda_match_hc_pre_mm(cgraph, i, src0s, dsts, j);
    if (n_mm == 0) {
        return 0;
    }

    int idxs[5] = { i, j, j + 1, j + 2, j + 3 };
    enum ggml_op ops[5] = { GGML_OP_DSV4_HC_PRE, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_mm + 1, ops, idxs, n_mm + 1)) {
        return 0;
    }

    ggml_cuda_pool_alloc<half> x_f16(cuda_ctx->pool(), ggml_nelements(hc_pre));
    ggml_cuda_op_dsv4_hc_pre(*cuda_ctx, hc_pre, x_f16.get());
    const bool ok = n_mm == 1 ? ggml_cuda_q8_skinny_mul_mat(*cuda_ctx, src0s[0], hc_pre, dsts[0], x_f16.get())
                              : ggml_cuda_q8_skinny_mul_mat_multi(*cuda_ctx, src0s, dsts, n_mm, hc_pre, x_f16.get());
    GGML_ASSERT(ok);
    return j + n_mm - 1 - i;
}

static int ggml_cuda_try_fuse_sigmoid_mul_add_rows(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    ggml_tensor * sig = cgraph->nodes[i];
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID) {
        return 0;
    }
    const int i1 = ggml_cuda_next_real_node(cgraph, i);
    const int i2 = i1 < 0 ? -1 : ggml_cuda_next_real_node(cgraph, i1);
    if (i2 < 0) {
        return 0;
    }
    ggml_tensor * mul = cgraph->nodes[i1];
    ggml_tensor * add = cgraph->nodes[i2];
    if (mul->op != GGML_OP_MUL || add->op != GGML_OP_ADD ||
            (mul->src[0] == sig) == (mul->src[1] == sig) || (add->src[0] == mul) == (add->src[1] == mul)) {
        return 0;
    }
    const ggml_tensor * g = sig->src[0];
    const ggml_tensor * x = mul->src[0] == sig ? mul->src[1] : mul->src[0];
    const ggml_tensor * a = add->src[0] == mul ? add->src[1] : add->src[0];
    for (const ggml_tensor * t : { g, (const ggml_tensor *) sig, x, (const ggml_tensor *) mul, a, (const ggml_tensor *) add }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
            return 0;
        }
    }
    if (g->ne[0] != 1 || ggml_nrows(g) != ggml_nrows(x) || g->ne[1] != x->ne[1] || g->ne[2] != x->ne[2] ||
            g->ne[3] != x->ne[3] || !ggml_are_same_shape(x, mul) || !ggml_are_same_shape(x, a) ||
            !ggml_are_same_shape(x, add)) {
        return 0;
    }

    if (!ggml_cuda_tensor_ready_before(cgraph, x, i) || !ggml_cuda_tensor_ready_before(cgraph, a, i)) {
        return 0;
    }
    const int idxs[] = { i, i1, i2 };
    const enum ggml_op ops[] = { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 3, ops, &i2, 1)) {
        return 0;
    }

    const uintptr_t d0 = (uintptr_t) add->data;
    const uintptr_t g0 = (uintptr_t) g->data;
    if (!(d0 >= g0 + ggml_nbytes(g) || g0 >= d0 + ggml_nbytes(add)) ||
            !ggml_cuda_fused_output_ranges_ok(add, { x, a })) {
        return 0;
    }
    ggml_cuda_op_sigmoid_mul_add_rows(*cuda_ctx, sig, mul, add);
    return i2 - i;
}

static bool ggml_cuda_mul_mat_id_takes_mmvq(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    if (!ggml_is_quantized(src0->type) || (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16)) {
        return false;
    }
    const bool mmid_swiglu = ggml_mul_mat_id_get_epilogue(dst) == GGML_MUL_MAT_ID_EPILOGUE_SWIGLU;
    if (!mmid_swiglu && dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src1->type == GGML_TYPE_F16 && ggml_cuda_fused_expert_mul_mat_id_supported(dst, cc) &&
            !ggml_cuda_mul_mat_id_swiglu_mmvq(dst, cc)) {
        return false;
    }
    return ggml_cuda_mul_mat_id_use_mmvq(dst, cc);
}

static const char * const * ggml_cuda_mul_mat_id_mmvq_prologue(ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
    const ggml_tensor * src0 = node->src[0];
    const ggml_tensor * ids  = node->src[2];

    const ggml_cuda_expert_lut lut = ggml_cuda_mul_mat_id_lut(ctx, node);

    ggml_cuda_expert_table ex_table;
    const bool is_expert_store = ggml_cuda_expert_table_get(src0, &ex_table);
    if (is_expert_store) {
        ggml_cuda_expert_note_reader(src0, ex_table.tensor_id, ctx.stream());
        ggml_cuda_expert_record_usage(src0, ids, lut, ctx.stream());
        ggml_cuda_expert_stats_tick(src0, ctx.stream());
    }
    ggml_cuda_routing_trace_record(src0, ids, ctx.stream());
    if (is_expert_store && ids != nullptr && ex_table.has_stage) {
        return ggml_cuda_expert_stage_prepare_decode(src0, ids, lut, ctx.stream());
    }
    return nullptr;
}

static bool ggml_cuda_moe_reduce_dst_ok(const ggml_tensor * dst, const ggml_tensor * act, const ggml_tensor * ids,
        const ggml_tensor * weights, const ggml_tensor * expert_scale) {
    auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a0 = (int64_t) a->data;
        const int64_t a1 = a0 + (int64_t) ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
        const int64_t b0 = (int64_t) b->data;
        const int64_t b1 = b0 + (int64_t) ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
        return a0 < b1 && b0 < a1;
    };
    for (const ggml_tensor * t : { act, ids, weights, expert_scale }) {
        if (t != nullptr && overlap(dst, t)) {
            return false;
        }
    }
    return true;
}

static int ggml_cuda_try_fuse_moe_down_reduce(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    ggml_tensor * down = cgraph->nodes[i];
    if (i + 1 >= cgraph->n_nodes || cgraph->nodes[i + 1]->op != GGML_OP_MUL) {
        return 0;
    }
    ggml_cuda_moe_weighted_reduction_match match;
    if (!ggml_cuda_match_moe_weighted_reduction(cgraph, i + 1, match) || match.experts != down) {
        return 0;
    }
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (!ggml_cuda_mul_mat_id_takes_mmvq(down, cc) ||
            !ggml_cuda_mmvq_moe_reduce_supported(down, match.weights, match.expert_scale, match.dst)) {
        return 0;
    }
    const int count = 1 + match.node_count;
    if (count >= 32) {
        return 0;
    }
    ggml_op ops[32];
    for (int k = 0; k < count; ++k) {
        ops[k] = cgraph->nodes[i + k]->op;
    }
    const int out_idx = i + count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, count, ops, &out_idx, 1) ||
            !ggml_cuda_moe_reduce_dst_ok(match.dst, down->src[1], down->src[2], match.weights, match.expert_scale)) {
        return 0;
    }
    const char * const * expert_ptrs = ggml_cuda_mul_mat_id_mmvq_prologue(*cuda_ctx, down);
    ggml_cuda_mmvq_moe_down_reduce(*cuda_ctx, down, match.weights, match.expert_scale, match.dst, expert_ptrs);
    return count - 1;
}

struct ggml_cuda_moe_ffn_match {
    ggml_tensor * gate_up = nullptr;
    ggml_tensor * down    = nullptr;
    ggml_cuda_moe_weighted_reduction_match reduction;
    int count = 0;
};

static bool ggml_cuda_mul_mat_id_same_expert_map(const ggml_tensor * a, const ggml_tensor * b) {
    if (ggml_mul_mat_id_is_expert_parallel(a) != ggml_mul_mat_id_is_expert_parallel(b) || a->src[0]->ne[2] != b->src[0]->ne[2]) {
        return false;
    }
    if (!ggml_mul_mat_id_is_expert_parallel(a)) {
        return true;
    }
    return ggml_mul_mat_id_get_expert_offset(a)   == ggml_mul_mat_id_get_expert_offset(b) &&
           ggml_mul_mat_id_get_n_expert_total(a) == ggml_mul_mat_id_get_n_expert_total(b) &&
           ggml_mul_mat_id_get_assignment(a)     == ggml_mul_mat_id_get_assignment(b) &&
           ggml_mul_mat_id_get_device(a)         == ggml_mul_mat_id_get_device(b) &&
           ggml_mul_mat_id_get_layer(a)          == ggml_mul_mat_id_get_layer(b);
}

static bool ggml_cuda_match_moe_ffn(const ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const int i,
        ggml_cuda_moe_ffn_match & m) {
    ggml_tensor * gate_up = cgraph->nodes[i];
    if (gate_up->op != GGML_OP_MUL_MAT_ID || ggml_mul_mat_id_get_epilogue(gate_up) != GGML_MUL_MAT_ID_EPILOGUE_SWIGLU ||
            i + 2 >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor * down = cgraph->nodes[i + 1];
    if (down->op != GGML_OP_MUL_MAT_ID || down->src[1] != gate_up || down->src[2] != gate_up->src[2] ||
            !ggml_cuda_mul_mat_id_same_expert_map(down, gate_up)) {
        return false;
    }
    if (cgraph->nodes[i + 2]->op != GGML_OP_MUL) {
        return false;
    }
    ggml_cuda_moe_weighted_reduction_match match;
    if (!ggml_cuda_match_moe_weighted_reduction(cgraph, i + 2, match) || match.experts != down) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (!ggml_cuda_mul_mat_id_takes_mmvq(gate_up, cc) || !ggml_cuda_mul_mat_id_takes_mmvq(down, cc) ||
            !ggml_cuda_mmvq_moe_gate_up_h_supported(gate_up) ||
            !ggml_cuda_mmvq_moe_reduce_supported(down, match.weights, match.expert_scale, match.dst)) {
        return false;
    }
    const int count = 2 + match.node_count;
    if (count >= 32) {
        return false;
    }
    ggml_op ops[32];
    for (int k = 0; k < count; ++k) {
        ops[k] = cgraph->nodes[i + k]->op;
    }
    const int out_idx = i + count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, count, ops, &out_idx, 1) ||
            !ggml_cuda_moe_reduce_dst_ok(match.dst, nullptr, down->src[2], match.weights, match.expert_scale)) {
        return false;
    }
    m.gate_up   = gate_up;
    m.down      = down;
    m.reduction = match;
    m.count     = count;
    return true;
}

static void ggml_cuda_run_moe_ffn(ggml_backend_cuda_context * cuda_ctx, const ggml_cuda_moe_ffn_match & m, const void * x_q8) {
    ggml_cuda_pool_alloc<half> h(cuda_ctx->pool(), m.gate_up->ne[0]*m.gate_up->ne[1]*m.gate_up->ne[2]);

    const char * const * ptrs_gate_up = ggml_cuda_mul_mat_id_mmvq_prologue(*cuda_ctx, m.gate_up);
    ggml_cuda_mmvq_moe_gate_up_h(*cuda_ctx, m.gate_up, h.get(), ptrs_gate_up, x_q8);
    const char * const * ptrs_down = ggml_cuda_mul_mat_id_mmvq_prologue(*cuda_ctx, m.down);
    ggml_cuda_mmvq_moe_down_reduce(*cuda_ctx, m.down, m.reduction.weights, m.reduction.expert_scale, m.reduction.dst,
        ptrs_down, h.get());
}

static int ggml_cuda_try_fuse_moe_ffn(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    ggml_cuda_moe_ffn_match m;
    if (!ggml_cuda_match_moe_ffn(cuda_ctx, cgraph, i, m)) {
        return 0;
    }
    ggml_cuda_run_moe_ffn(cuda_ctx, m, nullptr);
    return m.count - 1;
}

static int ggml_cuda_moe_ffn_after_topk(const ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph,
        const int j0, const ggml_tensor * ids, ggml_cuda_moe_ffn_match & m) {
    int j = j0;
    while (j < cgraph->n_nodes && (cgraph->nodes[j]->op == GGML_OP_RESHAPE || cgraph->nodes[j]->op == GGML_OP_VIEW)) {
        ++j;
    }
    if (j >= cgraph->n_nodes || !ggml_cuda_match_moe_ffn(cuda_ctx, cgraph, j, m) || m.gate_up->src[2] != ids) {
        return -1;
    }

    for (int k = j0; k < j; ++k) {
        int uses = 0;
        for (int l = j; l < j + m.count; ++l) {
            for (int src = 0; src < GGML_MAX_SRC; ++src) {
                uses += cgraph->nodes[l]->src[src] == cgraph->nodes[k];
            }
        }
        if (ggml_node_get_use_count(cgraph, k) != uses || (cgraph->nodes[k]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return -1;
        }
    }

    const ggml_tensor * x = m.gate_up->src[1];
    if (x->type != GGML_TYPE_F32 || x->ne[1] != 1 || x->ne[3] != 1 || x->nb[0] != sizeof(float)) {
        return -1;
    }
    return j;
}

static int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {

    cuda_ctx->moe_reduce_local_slots = nullptr;

    if (ggml_cuda_fusion_disabled()) {
        return 0;
    }

    if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT_ID && ggml_mul_mat_id_is_expert_parallel(cgraph->nodes[i]) &&
            i + 1 < cgraph->n_nodes && ggml_node_get_use_count(cgraph, i) == 1 &&
            !(cgraph->nodes[i]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i + 1, match) && match.experts == cgraph->nodes[i]) {
            const int output_idx = i + match.node_count;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i + 1, match.node_count, &output_idx, 1)) {
                cuda_ctx->moe_reduce_local_slots = cgraph->nodes[i];
            }
        }
    }

    if (i + 8 < cgraph->n_nodes && cgraph->nodes[i]->op == GGML_OP_MUL) {
        auto ** n = cgraph->nodes + i;
        const auto * k = n[0]->src[0], * q = n[0]->src[1];
        const auto unary = [](const ggml_tensor * t, ggml_unary_op op) {
            return t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == op;
        };

        if (bool(k) && q && k->ne[2] >= 1024 && k->ne[3] == 1 && ggml_are_same_shape(k, q) &&
            k->type == GGML_TYPE_F32 && q->type == GGML_TYPE_F32 && ggml_is_contiguous(k) && ggml_is_contiguous(q) &&
            n[1]->op == GGML_OP_SUM_ROWS && n[2]->op == GGML_OP_SCALE && unary(n[4], GGML_UNARY_OP_ABS) &&
            n[5]->op == GGML_OP_CLAMP && n[6]->op == GGML_OP_SQRT && unary(n[3], GGML_UNARY_OP_SGN) &&
            n[7]->op == GGML_OP_MUL && unary(n[8], GGML_UNARY_OP_SIGMOID) &&
            n[3]->src[0] == n[2] && n[4]->src[0] == n[2] && n[7]->src[0] == n[3] && n[7]->src[1] == n[6] && n[8]->src[0] == n[7]) {
            bool valid = true;
            for (int j = 0; j < 9; ++j) {
                valid &= n[j]->type == GGML_TYPE_F32 && ggml_is_contiguous(n[j]);
                if (j < 8) valid &= !(n[j]->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    ggml_cuda_use_count(cgraph, n[j], i + j + 1) == (j == 2 ? 2 : 1);
                if (j == 1 || j == 2 || j == 5 || j == 6) valid &= n[j]->src[0] == n[j-1];
                if (j >= 2) valid &= ggml_are_same_shape(n[j], n[1]);
            }
            float scale, bias, lower, upper;
            memcpy(&scale, n[2]->op_params, sizeof(float));
            memcpy(&bias, n[2]->op_params + 1, sizeof(float));
            memcpy(&lower, n[5]->op_params, sizeof(float));
            memcpy(&upper, n[5]->op_params + 1, sizeof(float));
            const bool alias_out = ggml_cuda_cpy_ranges_overlap(n[8], k) || ggml_cuda_cpy_ranges_overlap(n[8], q);

            if (valid && k->data && q->data && n[8]->data && ggml_are_same_shape(n[0], k) &&
                n[1]->ne[0] == 1 && ggml_nrows(n[1]) == ggml_nrows(k) && bias == 0.0f && !std::signbit(bias) && lower == 1e-6f && std::isinf(upper) && upper > 0) {
                ggml_cuda_pool_alloc<float> scratch;
                float * dst_ptr = (float *) n[8]->data;
                if (alias_out) {
                    scratch.alloc(cuda_ctx->pool(), ggml_nelements(n[8]));
                    dst_ptr = scratch.get();
                }
                ggml_cuda_op_ple_gate(*cuda_ctx, k, q, dst_ptr, scale);
                if (alias_out) {
                    CUDA_CHECK(cudaMemcpyAsync(n[8]->data, dst_ptr, ggml_nbytes(n[8]), cudaMemcpyDeviceToDevice, cuda_ctx->stream()));
                }

                return 8;
            }
        }
    }

    if (cgraph->nodes[i]->op == GGML_OP_REPEAT && i + 1 < cgraph->n_nodes) {
        const auto * rep = cgraph->nodes[i];
        auto * mul = cgraph->nodes[i + 1];
        const auto * v = rep->src[0];
        const auto * g = mul->src[1];

        if ((mul->op == GGML_OP_MUL) && mul->src[0] == rep && v && g &&
            v->data && g->data && mul->data && !(rep->flags & GGML_TENSOR_FLAG_OUTPUT) &&
            v->type == GGML_TYPE_F32 && g->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(v) && ggml_is_contiguous(g) && ggml_is_contiguous(mul) &&
            v->ne[0] == mul->ne[0] && v->ne[1] == 1 && v->ne[2] == mul->ne[2] &&
            g->ne[0] == 1 && g->ne[1] == mul->ne[1] && g->ne[2] == mul->ne[2] &&
            v->ne[3] == 1 && g->ne[3] == 1 && mul->ne[3] == 1 && mul->ne[2] >= 1024 &&
            ggml_are_same_shape(rep, mul) && ggml_cuda_use_count(cgraph, rep, i + 1) == 1 &&
            ggml_cuda_tensor_ready_before(cgraph, g, i) &&
            !ggml_cuda_cpy_ranges_overlap(mul, v) && !ggml_cuda_cpy_ranges_overlap(mul, g)) {
            ggml_cuda_op_ple_broadcast(*cuda_ctx, v, g, mul);

            return 1;
        }
    }

    const int n_ple_conv = try_conv(cuda_ctx, cgraph, i);
    if (n_ple_conv > 0) return n_ple_conv;

    const int n_long_conv = try_filter(cuda_ctx, cgraph, i);
    if (n_long_conv > 0) {
        return n_long_conv;
    }

    const int n_conv_rollback = ggml_cuda_try_ssm_conv_rollback_fusion(cuda_ctx, cgraph, i);
    if (n_conv_rollback > 0) {
        return n_conv_rollback;
    }

    const int n_cpy_batch = ggml_cuda_try_cpy_batch(cuda_ctx, cgraph, i);
    if (n_cpy_batch > 0) {
        return n_cpy_batch;
    }

    ggml_tensor * node = cgraph->nodes[i];

    if (ggml_cuda_routing_trace_enabled() && node->op == GGML_OP_MUL_MAT_ID) {
        return 0;
    }

    if (node->op == GGML_OP_SCALE || node->op == GGML_OP_RMS_NORM ||
            (node->op == GGML_OP_MUL_MAT && node->src[0]->type == GGML_TYPE_F32)) {
        const int n_hc_mix = ggml_cuda_try_fuse_hc_mix(cuda_ctx, cgraph, i);
        if (n_hc_mix > 0) {
            return n_hc_mix;
        }
    }

    if (node->op == GGML_OP_DSV4_HC_PRE) {
        const int n_hc_pre = ggml_cuda_try_fuse_hc_pre_mm(cuda_ctx, cgraph, i);
        if (n_hc_pre > 0) {
            return n_hc_pre;
        }
    }

    if (node->op == GGML_OP_UNARY) {
        const int n_tail = ggml_cuda_try_fuse_sigmoid_mul_add_rows(cuda_ctx, cgraph, i);
        if (n_tail > 0) {
            return n_tail;
        }
    }

    auto fusion_args_ep = [](const ggml_tensor * mm_id) {
        ggml_cuda_mm_fusion_args_host fusion{};
        if (mm_id->op == GGML_OP_MUL_MAT_ID) {
            fusion.mm_id = mm_id;
        }
        return fusion;
    };

    if (node->op == GGML_OP_RMS_NORM) {
        ggml_cuda_gdn_prologue pro{};
        int                     gdn_idx = 0;
        if (ggml_cuda_match_gdn_prologue(cgraph, i, pro, gdn_idx) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, gdn_idx - i + 1, &gdn_idx, 1)) {
            ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
            const int cache_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, gdn_idx, fused_state_cpy);
            ggml_cuda_op_gated_delta_net_fused(*cuda_ctx, cgraph->nodes[gdn_idx], pro,
                cache_skip > 0 ? &fused_state_cpy : nullptr);

            return gdn_idx - i + (cache_skip > 0 ? cache_skip : 0);
        }
    }

    if (node->op == GGML_OP_MUL_MAT_ID && cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_match_shared_expert(cgraph, i, i + 3) &&
            ggml_cuda_should_fuse_mul_mat_vec_q(cgraph->nodes[i + 2]->src[1])) {
        const int outputs[] = { i + 2, i + 5 };
        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, outputs, 2)) {
            ggml_tensor * routed = cgraph->nodes[i + 2];
            ggml_tensor * shared = cgraph->nodes[i + 5];
            const ggml_tensor * up = routed->src[1];
            ggml_cuda_mm_fusion_args_host fusion = fusion_args_ep(up);
            fusion.gate = routed->src[0]->src[0];
            fusion.glu_op = ggml_get_glu_op(routed);
            fusion.glu_limit = ggml_get_op_params_f32(routed, 3);
            fusion.shared_up = shared->src[1]->src[0];
            fusion.shared_gate = shared->src[0]->src[0];
            fusion.shared_dst = shared;
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, up->src[0], up->src[1], up->src[2], routed, &fusion);
            return 5;
        }
    }

    if (node->op == GGML_OP_MUL_MAT_ID) {
        int n_skip = ggml_cuda_try_fuse_moe_ffn(cuda_ctx, cgraph, i);
        if (n_skip == 0) {
            n_skip = ggml_cuda_try_fuse_moe_down_reduce(cuda_ctx, cgraph, i);
        }
        if (n_skip > 0) {
            return n_skip;
        }
    }

    if (node->op == GGML_OP_MUL) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            const int output_idx = i + match.node_count - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &output_idx, 1)) {
                if (node->view_src == match.experts) {
                    GGML_LOG_DEBUG("moe-weighted-inplace-fused: device %d tokens %lld\n", cuda_ctx->device, (long long) match.dst->ne[1]);
                }

                if ((output_idx + 3 < cgraph->n_nodes) && ggml_node_get_use_count(cgraph, output_idx) == 1 && !(match.dst->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                    auto * sig = cgraph->nodes[output_idx + 1];
                    auto * mul = cgraph->nodes[output_idx + 2];
                    auto * add = cgraph->nodes[output_idx + 3];
                    auto * gate = sig->src[0];
                    auto * shared = mul->src[0];
                    const int last = output_idx + 3;
                    const int idxs[] = {output_idx + 1, output_idx + 2, last};
                    const ggml_op ops[] = {GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD};
                    if (sig->op == GGML_OP_UNARY && ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID &&
                        mul->op == GGML_OP_MUL && mul->src[1] == sig && add->op == GGML_OP_ADD && add->src[0] == match.dst && add->src[1] == mul &&
                        gate && shared && gate->ne[0] == 1 && ggml_nrows(gate) == ggml_nrows(add) &&
                        shared->type == GGML_TYPE_F32 && gate->type == GGML_TYPE_F32 && add->type == GGML_TYPE_F32 && ggml_are_same_shape(shared,add) && ggml_are_same_shape(match.dst,add) &&
                        ggml_is_contiguous(shared) && ggml_is_contiguous(gate) && ggml_is_contiguous(add) &&
                        ggml_cuda_tensor_ready_before(cgraph,shared,i) && ggml_cuda_tensor_ready_before(cgraph,gate,i) &&
                        ggml_can_fuse_subgraph_ext(cgraph,idxs,3,ops,&last,1) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph,i,last-i+1,&last,1) &&
                        !match.expert_scale && !ggml_mul_mat_id_is_expert_parallel(match.experts) &&
                        ggml_cuda_fused_output_ranges_ok(add,{shared,gate,match.weights,match.experts})) {

                        ggml_cuda_op_moe_weighted_reduction(*cuda_ctx,match.experts,nullptr,match.weights,add,nullptr,shared,gate);
                        return last-i;
                    }
                }
                ggml_cuda_op_moe_weighted_reduction(
                    *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst,
                    match.experts->op == GGML_OP_MUL_MAT_ID ? match.experts : nullptr);
                return match.node_count - 1;
            }
        }
    }

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    if (node->op == GGML_OP_ADD ||
            (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID)) {
        ggml_cuda_gdn_gating_match match;
        if (ggml_cuda_match_gdn_gating(cgraph, i, match)) {
            ggml_cuda_op_gdn_gating(*cuda_ctx, match.beta_in, match.beta_out,
                match.alpha_in, match.dt, match.a, match.gate_out);
            return match.last - i;
        }
    }

    // ssm_scan -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_SSM_SCAN) {
        ggml_cuda_ssm_scan_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_ssm_scan_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused ssm_scan snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_ssm_scan_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_args args;
        const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
        std::vector<ggml_op>    ops;
        ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

        if (can_fuse) {
            const ggml_tensor * logits  = node->src[0];
            ggml_tensor *       weights = nullptr;
            ggml_tensor *       ids     = nullptr;
            const ggml_tensor * bias    = nullptr;
            const ggml_tensor * clamp   = nullptr;
            const ggml_tensor * scale   = nullptr;

            if (!args.delayed_softmax) {
                int out_nodes[2];  // nodes which can't be elided

                if (args.sigmoid) {
                    ops.insert(ops.end(), { GGML_OP_UNARY });
                } else if (args.sqrt_softplus) {
                    ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                } else {
                    ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                }
                const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                if (args.prob_bias) {
                    bias = cgraph->nodes[i_probs + 2]->src[1];
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                            GGML_OP_GET_ROWS });
                    out_nodes[0] = i_probs + 4;
                } else {
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                    out_nodes[0] = i_probs + 3;
                }
                ids = cgraph->nodes[out_nodes[0]];

                if (args.norm) {
                    ops.insert(ops.end(),
                               { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE });
                    clamp = cgraph->nodes[i + ops.size() - 3];
                }
                if (args.scale) {
                    ops.insert(ops.end(), { GGML_OP_SCALE });
                    scale = cgraph->nodes[i + ops.size() - 1];
                }

                weights      = cgraph->nodes[i + ops.size() - 1];
                out_nodes[1] = i + ops.size() - 1;

                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(node, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
                    ggml_cuda_moe_ffn_match m;
                    const int j = ggml_cuda_moe_ffn_after_topk(cuda_ctx, cgraph, i + (int) ops.size(), ids, m);
                    if (j >= 0) {

                        const ggml_tensor * x = m.gate_up->src[1];
                        const int64_t ne0 = GGML_PAD(x->ne[0], MATRIX_ROW_PADDING);
                        ggml_cuda_pool_alloc<block_q8_1> x_q8(cuda_ctx->pool(), x->ne[2]*ne0/QK8_1);
                        ggml_cuda_topk_moe_quant quant;
                        quant.x        = (const float *) x->data;
                        quant.x_q8     = x_q8.get();
                        quant.ne00     = x->ne[0];
                        quant.s_row    = x->nb[2] / sizeof(float);
                        quant.ne0      = ne0;
                        quant.n_blocks = (int) (x->ne[2] * (ne0 / (TOPK_MOE_ROWS_PER_BLOCK*WARP_SIZE)));
                        ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, clamp, scale, bias, args, &quant);
                        ggml_cuda_run_moe_ffn(cuda_ctx, m, x_q8.get());
                        return j + m.count - 1 - i;
                    }
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, clamp, scale, bias, args);
                    return ops.size() - 1;
                }
            } else if (!args.norm && !args.prob_bias) {
                //special case gpt-oss, no norm, no bias.
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                weights                     = cgraph->nodes[i + 5];
                ids                         = cgraph->nodes[i + 1];
                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                int out_nodes[2] = { i + 1, i + 5 };
                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, clamp, scale, bias, args);
                    return ops.size() - 1;
                }
            }
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    auto get_mul_mat_scale = [](const ggml_tensor * scale_node, const ggml_tensor * mm_node) -> const ggml_tensor * {
        const bool scale_lhs_mm = scale_node->src[0] == mm_node;
        const bool scale_rhs_mm = scale_node->src[1] == mm_node;
        if (!scale_lhs_mm && !scale_rhs_mm) {
            return nullptr;
        }

        const ggml_tensor * scale = scale_lhs_mm ? scale_node->src[1] : scale_node->src[0];
        if (mm_node->src[0]->type != GGML_TYPE_NVFP4 || scale_node->type != GGML_TYPE_F32 ||
                scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != 1 ||
                !ggml_are_same_shape(scale_node, mm_node)) {
            return nullptr;
        }

        return scale;
    };

    auto get_mul_mat_id_scale = [](const ggml_tensor * reshape, const ggml_tensor * repeat, const ggml_tensor * getrows,
            const ggml_tensor * scale_node, const ggml_tensor * mm_node) -> const ggml_tensor * {
        if (repeat->src[0] != reshape || getrows->src[0] != repeat || getrows->src[1] != mm_node->src[2]) {
            return nullptr;
        }
        if (!((scale_node->src[0] == mm_node && scale_node->src[1] == getrows) ||
                (scale_node->src[0] == getrows && scale_node->src[1] == mm_node))) {
            return nullptr;
        }

        const ggml_tensor * scale = reshape->src[0];
        if (mm_node->src[0]->type != GGML_TYPE_NVFP4 || scale_node->type != GGML_TYPE_F32 ||
                scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != mm_node->src[0]->ne[2] ||
                !ggml_are_same_shape(scale_node, mm_node)) {
            return nullptr;
        }

        return scale;
    };

    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                return bias_node->src[1];
            }
            if (bias_node->src[1] == mul_node) {
                return bias_node->src[0];
            }
            return nullptr;
        }
        GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
        GGML_ASSERT(bias_node->src[0] == mul_node);
        return bias_node->src[1];
    };

    // gate + glu + up, with optional scale/bias on both lanes.
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (op == GGML_OP_MUL_MAT) {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 1;
                const int gate_bias_idx  = with_bias ? i + 2 : -1;
                const int up_idx         = with_bias ? i + 3 : i + 2;
                const int up_scale_idx   = up_idx + 1;
                const int up_bias_idx    = with_bias ? up_idx + 2 : -1;
                const int glu_idx        = with_bias ? up_idx + 3 : up_idx + 2;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[7];
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                    ops[3] = op;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                    ops[6] = GGML_OP_GLU;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = op;
                    ops[3] = GGML_OP_MUL;
                    ops[4] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 7 : 5;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = get_mul_mat_scale(gate_scale_n, gate_n);
                const ggml_tensor * up_scale   = get_mul_mat_scale(up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;
                if (with_bias && (!ggml_are_same_shape(gate_out_n->src[0], gate_out_n->src[1]) ||
                        !ggml_are_same_shape(up_out_n->src[0], up_out_n->src[1]))) {
                    continue;
                }

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data = fusion_args_ep(up_n);
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        } else {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 4;
                const int gate_bias_idx  = with_bias ? i + 5 : -1;
                const int up_idx         = with_bias ? i + 6 : i + 5;
                const int up_scale_idx   = up_idx + 4;
                const int up_bias_idx    = with_bias ? up_idx + 5 : -1;
                const int glu_idx        = with_bias ? up_idx + 6 : up_idx + 5;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[13];
                if (with_bias) {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = bias_op;
                    ops[6]  = op;
                    ops[7]  = GGML_OP_RESHAPE;
                    ops[8]  = GGML_OP_REPEAT;
                    ops[9]  = GGML_OP_GET_ROWS;
                    ops[10] = GGML_OP_MUL;
                    ops[11] = bias_op;
                    ops[12] = GGML_OP_GLU;
                } else {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = op;
                    ops[6]  = GGML_OP_RESHAPE;
                    ops[7]  = GGML_OP_REPEAT;
                    ops[8]  = GGML_OP_GET_ROWS;
                    ops[9]  = GGML_OP_MUL;
                    ops[10] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 13 : 11;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = get_mul_mat_id_scale(cgraph->nodes[gate_idx + 1], cgraph->nodes[gate_idx + 2],
                        cgraph->nodes[gate_idx + 3], gate_scale_n, gate_n);
                const ggml_tensor * up_scale = get_mul_mat_id_scale(cgraph->nodes[up_idx + 1], cgraph->nodes[up_idx + 2],
                        cgraph->nodes[up_idx + 3], up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data = fusion_args_ep(up_n);
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        }

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = up_n->src[2];

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data = fusion_args_ep(up_n);
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data = fusion_args_ep(up_n);
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = up->src[2];

            if (op == GGML_OP_MUL_MAT && ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU &&
                    gate->src[1] == up->src[1] && i + 3 < cgraph->n_nodes &&
                    cgraph->nodes[i + 3]->op == GGML_OP_MUL_MAT && cgraph->nodes[i + 3]->src[1] == glu) {

                const int i_sg = ggml_cuda_next_real_node(cgraph, i + 3);
                ggml_tensor * shexp_gate = i_sg >= 0 ? cgraph->nodes[i_sg] : nullptr;
                if (shexp_gate != nullptr && shexp_gate->op == GGML_OP_MUL_MAT && shexp_gate->src[1] == src1 &&
                        shexp_gate->src[0]->type == GGML_TYPE_F32 && src1->ne[1] <= 4 &&
                        gate->src[0]->ne[1] / 32 + shexp_gate->src[0]->ne[1] <= GGML_CUDA_MAX_SPLIT_TILES &&
                        ggml_cuda_mul_mat_vec_f_split_covers(*cuda_ctx, shexp_gate->src[0], src1, shexp_gate)) {
                    const int     gds_nodes[]   = { i, i + 1, i + 2, i + 3, i_sg };
                    const ggml_op gds_ops[]     = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT };
                    const int     gds_outputs[] = { i + 3, i_sg };
                    ggml_tensor * down = cgraph->nodes[i + 3];
                    if (ggml_can_fuse_subgraph_ext(cgraph, gds_nodes, 5, gds_ops, gds_outputs, 2) &&
                            ggml_cuda_check_fusion_memory_ranges(cgraph, i, i_sg - i + 1, gds_outputs, 2) &&
                            ggml_cuda_q8_skinny_gated_down(*cuda_ctx, gate->src[0], up->src[0], src1, down->src[0], down,
                                                           shexp_gate->src[0], shexp_gate)) {
                        fused_mul_mat_vec = true;
                        fused_node_count  = i_sg - i + 1;
                        break;
                    }
                }

                const int     gd_nodes[]   = { i, i + 1, i + 2, i + 3 };
                const ggml_op gd_ops[]     = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU, GGML_OP_MUL_MAT };
                const int     gd_outputs[] = { i + 3 };
                ggml_tensor * down = cgraph->nodes[i + 3];
                if (ggml_can_fuse_subgraph_ext(cgraph, gd_nodes, 4, gd_ops, gd_outputs, 1) &&
                        ggml_cuda_q8_skinny_gated_down(*cuda_ctx, gate->src[0], up->src[0], src1, down->src[0], down)) {
                    fused_mul_mat_vec = true;
                    fused_node_count  = 4;
                    break;
                }
            }

            if (op == GGML_OP_MUL_MAT && ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU &&
                    gate->src[1] == up->src[1] &&
                    ggml_cuda_q8_skinny_mul_mat_gated(*cuda_ctx, gate->src[0], up->src[0], src1, glu)) {
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (op == GGML_OP_MUL_MAT && ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU &&
                    gate->src[1] == up->src[1] &&
                    ggml_cuda_q4k_skinny_mul_mat_gated(*cuda_ctx, gate->src[0], up->src[0], src1, glu)) {
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_q8_skinny_is_repacked(gate->src[0]) || ggml_cuda_q8_skinny_is_repacked(up->src[0]) ||
                    ggml_cuda_q4k_skinny_is_repacked(gate->src[0]) || ggml_cuda_q4k_skinny_is_repacked(up->src[0])) {
                continue;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up)) {
                ggml_cuda_mm_fusion_args_host fusion_data = fusion_args_ep(up);
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up)) {
                ggml_cuda_mm_fusion_args_host fusion_data = fusion_args_ep(up);
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (node->op == GGML_OP_MUL_MAT) {
        const ggml_tensor * multi_src0[4];
        ggml_tensor * multi_dst[4];
        const bool q4k = ggml_cuda_q4k_skinny_is_repacked(node->src[0]);
        const int n_multi = ggml_cuda_match_mul_mat_multi(cgraph, i, multi_src0, multi_dst, q4k);
        if (n_multi > 0) {

            ggml_op ops[4] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT };
            int out_nodes[4] = { i, i + 1, i + 2, i + 3 };
            if (ggml_can_fuse_subgraph(cgraph, i, n_multi, ops, out_nodes, n_multi) &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_multi, out_nodes, n_multi) &&
                    (q4k ? ggml_cuda_q4k_skinny_mul_mat_multi(*cuda_ctx, multi_src0, multi_dst, n_multi, node->src[1])
                         : ggml_cuda_q8_skinny_mul_mat_multi(*cuda_ctx, multi_src0, multi_dst, n_multi, node->src[1]))) {
                return n_multi - 1;
            }
        }
    }

    if (node->op == GGML_OP_MUL_MAT) {
        const ggml_tensor * multi_src0[4];
        ggml_tensor * multi_dst[4];
        const int n_multi = ggml_cuda_match_mul_mat_vec_f_multi(*cuda_ctx, cgraph, i, multi_src0, multi_dst);
        if (n_multi > 0) {
            ggml_op ops[4] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT };
            int out_nodes[4] = { i, i + 1, i + 2, i + 3 };
            if (ggml_can_fuse_subgraph(cgraph, i, n_multi, ops, out_nodes, n_multi) &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_multi, out_nodes, n_multi) &&
                    ggml_cuda_mul_mat_vec_f_narrow_multi(*cuda_ctx, multi_src0, multi_dst, n_multi, node->src[1])) {
                return n_multi - 1;
            }
        }
    }

    if (node->op == GGML_OP_MUL_MAT) {
        const ggml_tensor * multi_src0[4];
        ggml_tensor * multi_dst[4];
        const int n_multi = ggml_cuda_match_mul_mat_multi_large(cgraph, i, multi_src0, multi_dst);
        if (n_multi > 0) {
            ggml_op ops[4] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT };
            int out_nodes[4] = { i, i + 1, i + 2, i + 3 };
            if (ggml_can_fuse_subgraph(cgraph, i, n_multi, ops, out_nodes, n_multi) &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_multi, out_nodes, n_multi) &&
                    ggml_cuda_mul_mat_multi_shared_src1(*cuda_ctx, multi_src0, multi_dst, n_multi, node->src[1])) {
                return n_multi - 1;
            }
        }
    }

    fused_mul_mat_vec = false;
    fused_node_count  = 0;

    // mul_mat + scale + optional bias
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        for (const bool with_bias : { false, true }) {
            const int n_ops = op == GGML_OP_MUL_MAT ? (with_bias ? 3 : 2) : (with_bias ? 6 : 5);
            const int out_nodes[] = { i + n_ops - 1 };
            ggml_op ops[6];
            if (op == GGML_OP_MUL_MAT) {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                }
            } else {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                }
            }

            if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                    !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                continue;
            }

            ggml_tensor * mm_node    = cgraph->nodes[i];
            ggml_tensor * scale_node = op == GGML_OP_MUL_MAT ? cgraph->nodes[i + 1] : cgraph->nodes[i + 4];
            ggml_tensor * out_node   = with_bias ? cgraph->nodes[i + n_ops - 1] : scale_node;

            const ggml_tensor * scale = nullptr;
            if (op == GGML_OP_MUL_MAT) {
                scale = get_mul_mat_scale(scale_node, mm_node);
            } else {
                scale = get_mul_mat_id_scale(cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3], scale_node, mm_node);
            }
            if (!scale) {
                continue;
            }

            const ggml_tensor * bias = with_bias ? get_bias_tensor(out_node, scale_node, bias_op) : nullptr;
            if (with_bias && !bias) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD && !ggml_are_same_shape(out_node->src[0], out_node->src[1])) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD_ID && out_node->src[2] != mm_node->src[2]) {
                continue;
            }

            const ggml_tensor * src0 = mm_node->src[0];
            const ggml_tensor * src1 = mm_node->src[1];
            const ggml_tensor * ids  = mm_node->src[2];

            ggml_cuda_mm_fusion_args_host fusion_data = fusion_args_ep(mm_node);
            fusion_data.x_bias  = bias;
            fusion_data.x_scale = scale;

            if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, out_node, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = n_ops;
                break;
            }
        }
        if (fused_mul_mat_vec) {
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && !ggml_are_same_shape(bias_node->src[0], bias_node->src[1])) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data = fusion_args_ep(mm_node);
        fusion_data.x_bias = bias_tensor;

        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (node->op == GGML_OP_RMS_NORM) {
        ggml_cuda_rms_norm_gated_match match;
        if (ggml_cuda_match_rms_norm_mul_silu_mul(cgraph, i, match)) {
            const int j = ggml_cuda_narrow_f16_consumer(cgraph, match.last, match.mul2);
            if (j >= 0) {
                const int i1 = ggml_cuda_next_real_node(cgraph, i);
                const int i2 = ggml_cuda_next_real_node(cgraph, i1);
                const int idxs[] = { i, i1, i2, match.last, j };
                const enum ggml_op ops[] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_MUL_MAT };
                const int outs[] = { match.last, j };
                if (ggml_can_fuse_subgraph_ext(cgraph, idxs, 5, ops, outs, 2)) {
                    ggml_tensor * mm = cgraph->nodes[j];
                    ggml_cuda_pool_alloc<half> x_f16(cuda_ctx->pool(), ggml_nelements(match.mul2));
                    ggml_cuda_op_rms_norm_mul_silu_mul_fused(*cuda_ctx, match.rms_norm, match.mul, match.silu, match.mul2, x_f16.get());
                    const bool ok = ggml_cuda_q8_skinny_mul_mat(*cuda_ctx, mm->src[0], mm->src[1], mm, x_f16.get());
                    GGML_ASSERT(ok);
                    return j - i;
                }
            }
            ggml_cuda_op_rms_norm_mul_silu_mul_fused(*cuda_ctx, match.rms_norm, match.mul, match.silu, match.mul2);
            return match.last - i;
        }
    }

    if (ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL }, { i, i + 2 }) &&
            ggml_cuda_should_fuse_add_rms_norm(node, cgraph->nodes[i + 1], cgraph->nodes[i + 2])) {
        const ggml_tensor * mul    = cgraph->nodes[i + 2];
        const ggml_tensor * weight = mul->src[0] == cgraph->nodes[i + 1] ? mul->src[1] : mul->src[0];
        if (ggml_cuda_add_rms_norm_ranges_ok(node, mul, weight)) {
            ggml_cuda_op_add_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
            return 2;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
        ggml_cuda_op_rms_norm_scale_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    if (node->op == GGML_OP_CONT) {
        ggml_cuda_cont_sigmoid_mul_match match;
        if (ggml_cuda_match_cont_sigmoid_mul(cgraph, i, match)) {
            const int j = ggml_cuda_narrow_f16_consumer(cgraph, match.last, match.mul);
            if (j >= 0) {
                const int idxs[] = { i, ggml_cuda_next_real_node(cgraph, i), match.last, j };
                const enum ggml_op ops[] = { GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_MUL_MAT };
                const int outs[] = { match.last, j };
                if (ggml_can_fuse_subgraph_ext(cgraph, idxs, 4, ops, outs, 2)) {
                    ggml_tensor * mm = cgraph->nodes[j];
                    ggml_cuda_pool_alloc<half> x_f16(cuda_ctx->pool(), ggml_nelements(match.mul));
                    ggml_cuda_op_cont_sigmoid_mul(*cuda_ctx, match.cont, match.sigmoid, match.mul, x_f16.get());
                    const bool ok = ggml_cuda_q8_skinny_mul_mat(*cuda_ctx, mm->src[0], mm->src[1], mm, x_f16.get());
                    GGML_ASSERT(ok);
                    return j - i;
                }
            }
            ggml_cuda_op_cont_sigmoid_mul(*cuda_ctx, match.cont, match.sigmoid, match.mul);
            return match.last - i;
        }
    }

    if (node->op == GGML_OP_SCALE &&
            ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU }) &&
            ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SILU &&
            cgraph->nodes[i + 1]->src[0] == node &&
            ggml_is_contiguous(node->src[0]) &&
            node->src[0]->type == GGML_TYPE_F32 &&
            node->type == GGML_TYPE_F32) {
        ggml_cuda_op_scale_silu(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        ggml_cuda_op_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    if (node->op == GGML_OP_SCALE && i + 5 < cgraph->n_nodes &&
            ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST,
                                                GGML_OP_RMS_NORM, GGML_OP_MUL }, { i + 3, i + 5 }) &&
            ggml_check_edges(cgraph, i, {{1, 0, 0}, {2, 0, 1}, {3, 2, 2}, {4, 0, 3}}) &&
            ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SIGMOID &&
            (cgraph->nodes[i + 5]->src[0] == cgraph->nodes[i + 4] || cgraph->nodes[i + 5]->src[1] == cgraph->nodes[i + 4]) &&
            node->src[0]->type == GGML_TYPE_F32 &&
            node->type == GGML_TYPE_F32 &&
            ggml_cuda_hc_mix_norm_ranges_ok(cgraph->nodes[i + 3], node->src[0], cgraph->nodes[i + 4], cgraph->nodes[i + 5]) &&
            ggml_cuda_op_dsv4_hc_post_rms_norm_mul_fused(*cuda_ctx, cgraph->nodes[i + 3], node, cgraph->nodes[i + 2],
                                                         cgraph->nodes[i + 4], cgraph->nodes[i + 5])) {

        return 5;
    }

    if (node->op == GGML_OP_SCALE &&
            ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { i + 3 }) &&
            ggml_check_edges(cgraph, i, {{1, 0, 0}, {2, 0, 1}, {3, 2, 2}}) &&
            ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SIGMOID &&
            cgraph->nodes[i + 3]->src[3] == nullptr &&
            node->src[0]->type == GGML_TYPE_F32 &&
            node->type == GGML_TYPE_F32 &&
            cgraph->nodes[i + 3]->src[0]->type == GGML_TYPE_F32 &&
            cgraph->nodes[i + 3]->src[1]->type == GGML_TYPE_F32) {
        ggml_cuda_op_dsv4_hc_post_gated(*cuda_ctx, cgraph->nodes[i + 3], node, cgraph->nodes[i + 2]);
        return 3;
    }

    return 0;
}

static thread_local uint64_t expert_graph_generation = 0;
static void ggml_cuda_graph_evaluate_and_capture(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const bool use_cuda_graph, const bool cuda_graph_update_required, const void * graph_key) {
    bool graph_evaluated_or_captured = false;

    // flag used to determine whether it is an integrated_gpu
    const bool integrated            = ggml_cuda_info().devices[cuda_ctx->device].integrated;

    ggml_cuda_stream_context & stream_ctx = cuda_ctx->stream_context();
    bool                         is_concurrent_event_active = false;
    ggml_cuda_concurrent_event * concurrent_event           = nullptr;
    bool                         should_launch_concurrent_events = false;

    const auto try_launch_concurrent_event = [&](const ggml_tensor * node) {
        if (stream_ctx.concurrent_events.find(node) != stream_ctx.concurrent_events.end()) {
            concurrent_event = &stream_ctx.concurrent_events[node];

            is_concurrent_event_active = true;

            GGML_LOG_DEBUG("Launching %d streams at %s\n", concurrent_event->n_streams, node->name);

            cudaStream_t main_stream = cuda_ctx->stream();  // this should be stream 0
            GGML_ASSERT(cuda_ctx->curr_stream_no == 0);
            CUDA_CHECK(cudaEventRecord(concurrent_event->fork_event, main_stream));

            for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                cudaStream_t stream = cuda_ctx->stream(cuda_ctx->device, i);
                CUDA_CHECK(cudaStreamWaitEvent(stream, concurrent_event->fork_event));
            }
        }
    };

    while (!graph_evaluated_or_captured) {
        // Only perform the graph execution if CUDA graphs are not enabled, or we are capturing the graph.
        // With the use of CUDA graphs, the execution will be performed by the graph launch.
        if (!use_cuda_graph || cuda_graph_update_required) {
            [[maybe_unused]] int prev_i = 0;

            if (stream_ctx.concurrent_events.size() > 0) {
                should_launch_concurrent_events = true;
                for (const auto & [tensor, event] : stream_ctx.concurrent_events) {
                    should_launch_concurrent_events = should_launch_concurrent_events && event.is_valid();
                }
            }

            if (should_launch_concurrent_events) {
                // Restore original node order within each concurrent region to enable fusion within streams

                std::unordered_map<const ggml_tensor *, int> node_to_idx;
                node_to_idx.reserve(cgraph->n_nodes);
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    node_to_idx[cgraph->nodes[i]] = i;
                }

                for (auto & [fork_node, event] : stream_ctx.concurrent_events) {
                    // Find positions of all nodes from this event in the current graph
                    std::vector<int> positions;
                    positions.reserve(event.original_order.size());

                    bool all_found = true;
                    for (const ggml_tensor * orig_node : event.original_order) {
                        auto it = node_to_idx.find(orig_node);
                        if (it != node_to_idx.end()) {
                            positions.push_back(it->second);
                        } else {
                            all_found = false;
                            break;
                        }
                    }

                    if (!all_found || positions.size() != event.original_order.size()) {
                        continue;
                    }

                    // Sort positions to get contiguous range
                    std::vector<int> sorted_positions = positions;
                    std::sort(sorted_positions.begin(), sorted_positions.end());

                    bool is_contiguous = true;
                    for (size_t i = 1; i < sorted_positions.size(); ++i) {
                        if (sorted_positions[i] != sorted_positions[i-1] + 1) {
                            is_contiguous = false;
                            break;
                        }
                    }

                    if (!is_contiguous) {
                        continue;
                    }

                    // Restore original order at the sorted positions
                    int start_pos = sorted_positions[0];
                    for (size_t i = 0; i < event.original_order.size(); ++i) {
                        cgraph->nodes[start_pos + i] = const_cast<ggml_tensor *>(event.original_order[i]);
                    }
                }
            } else {
                stream_ctx.concurrent_events.clear();
            }

            const ggml_tensor * kicked_weight = nullptr;
            if ((!use_cuda_graph) && stream_ctx.concurrent_events.empty()) {
                for (int k=0; k<cgraph->n_nodes; ++k) {
                    auto * n=cgraph->nodes[k];
                    if (n->op == GGML_OP_MUL_MAT_ID && n->ne[2] >= 1024 && n->src[0] &&
                            ggml_cuda_expert_mmid_stages(n,ggml_cuda_info().devices[cuda_ctx->device].cc)) {
                        kicked_weight = n->src[0];
                        ggml_cuda_expert_prefill_kick(kicked_weight,n->ne[2],cuda_ctx->stream(),expert_graph_generation);
                        break;
                    }
                }
            }
            hc_half_cache cache;
            ggml_cuda_pool_alloc<half> cache_storage(cuda_ctx->pool());
            if (!use_cuda_graph && stream_ctx.concurrent_events.empty() && ggml_cuda_env_set("LLAMA_HC_SHARED_HALF")) {
                for (int j=0; j<cgraph->n_nodes; ++j) {
                    auto * t=cgraph->nodes[j];
                    if (strncmp(t->name,"hc_mixed",8)==0 && t->type==GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nrows(t)>1)
                        cache.capacity=std::max(cache.capacity,(size_t)ggml_nelements(t));
                }
                if (cache.capacity) { cache.storage=cache_storage.alloc(cache.capacity); cache.stream=cuda_ctx->stream(); }
            }
            struct scope_cache { hc_half_cache * prev; ~scope_cache(){ hc_active_cache=prev; } } cache_scope{hc_active_cache};
            hc_active_cache = cache.storage ? &cache : nullptr;
            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                if (!ggml_cuda_is_view_or_noop(node) && cache.overlaps(node)) cache.source=nullptr;
                if (is_concurrent_event_active) {
                    GGML_ASSERT(concurrent_event);

                    if (node == concurrent_event->join_node) {
                        cuda_ctx->curr_stream_no = 0;
                        for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                            // Wait on join events of forked streams in the main stream
                            CUDA_CHECK(cudaEventRecord(concurrent_event->join_events[i - 1],
                                                       cuda_ctx->stream(cuda_ctx->device, i)));
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), concurrent_event->join_events[i - 1]));
                        }

                        is_concurrent_event_active = false;
                        concurrent_event           = nullptr;
                    } else {
                        GGML_ASSERT (concurrent_event->stream_mapping.find(node) != concurrent_event->stream_mapping.end());
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                } else if (i - prev_i > 1) {
                    //the previous node was fused
                    const ggml_tensor * prev_node = cgraph->nodes[i - 1];
                    try_launch_concurrent_event(prev_node);

                    if (is_concurrent_event_active) {
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                }

                prev_i = i;

                if (ggml_cuda_is_view_or_noop(node)) {
                    continue;
                }

                if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }

                struct scoped_node {
                    const ggml_tensor * previous;
                    explicit scoped_node(const ggml_tensor * current) : previous(ggml_cuda_cur_node) {
                        ggml_cuda_cur_node = current;
                    }
                    ~scoped_node() { ggml_cuda_cur_node = previous; }
                } node_scope(node);
                int nodes_to_skip = ggml_cuda_try_fuse(cuda_ctx, cgraph, i);

                if (nodes_to_skip != 0) {
#ifdef GGML_CUDA_DEBUG
                    const int last_fused = i + nodes_to_skip;
                    GGML_LOG_INFO("nodes_fused: %d, first: %s (%s), last: %s (%s)\n",
                            nodes_to_skip + 1, ggml_op_name(node->op), node->name,
                            ggml_op_name(cgraph->nodes[last_fused]->op), cgraph->nodes[last_fused]->name);
#endif
                    for (int j=i;j<=i+nodes_to_skip && cache.source;++j) {
                        if (!ggml_cuda_is_view_or_noop(cgraph->nodes[j]) && cache.overlaps(cgraph->nodes[j])) cache.source=nullptr;
                    }
                    i += nodes_to_skip;
                    continue;
                }
#ifndef NDEBUG
                // On integrated GPUs (APUs, e.g. RDNA3.5) the scheduler may place a
                // node's output on the host-visible buffer, which the compute path
                // handles. Allow that here, mirroring the src-tensor check below.
                assert(node->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                       (integrated && ggml_backend_buft_is_cuda_host(node->buffer->buft)));
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    if (node->src[j] != nullptr) {
                        assert(node->src[j]->buffer);

                        assert(node->src[j]->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                               ggml_backend_buft_is_cuda_mapped(node->src[j]->buffer->buft) ||
                               ggml_backend_buft_is_cuda_expert(node->src[j]->buffer->buft) ||
                               (integrated && ggml_backend_buft_is_cuda_host(node->src[j]->buffer->buft)));
                    }
                }
#else
                GGML_UNUSED(integrated);
#endif  // NDEBUG

                bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);

                if (!ok) {
                    GGML_LOG_ERROR("%s: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
                }
                GGML_ASSERT(ok);

                if (!is_concurrent_event_active) {
                    try_launch_concurrent_event(node);
               }
            }

        }

#ifdef USE_CUDA_GRAPH
        if (use_cuda_graph && cuda_graph_update_required) { // End CUDA graph capture
            ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
            if (graph->graph != nullptr) {
                CUDA_CHECK(cudaGraphDestroy(graph->graph));
                graph->graph = nullptr;
            }

            CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &graph->graph));
#if defined(__NVCC__)
            ggml_peer_capture_end();
#endif
            graph_evaluated_or_captured = true; // CUDA graph has been captured

            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                ggml_cuda_lock_cv.notify_all();
            }
        } else {
            graph_evaluated_or_captured = true; // ggml graph has been directly evaluated
        }
    }

    if (use_cuda_graph) {
        ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
        if (graph->instance == nullptr) { // Create executable graph from captured graph.
            CUDA_CHECK(ggml_cuda_graph_instantiate(&graph->instance, graph->graph, cuda_ctx->device));
        }
        if (cuda_graph_update_required) { // Update graph executable
            ggml_cuda_graph_update_executable(cuda_ctx, graph_key);
        }
        // Launch graph
#if defined(__NVCC__)
        ggml_peer_launch(graph,cuda_ctx->device);
#endif
        CUDA_CHECK(cudaGraphLaunch(graph->instance, cuda_ctx->stream()));
#else
        GGML_UNUSED(graph_key);
        graph_evaluated_or_captured = true;
#endif  // USE_CUDA_GRAPH
    }
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_set_enabled(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (graph->graph == nullptr) {
        if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_VOLTA) {
            if (!graph->disable_due_to_gpu_arch && ggml_cuda_graph_debug_enabled()) {
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to GPU architecture\n", __func__);
            }
            graph->disable_due_to_gpu_arch = true;
        }
    }

    return graph->is_enabled();
}
#endif // USE_CUDA_GRAPH

static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    ggml_cuda_set_device(cuda_ctx->device);

    ++expert_graph_generation;
    ggml_cuda_q8_skinny_prepass(*cuda_ctx, cgraph);
    ggml_cuda_q4k_skinny_prepass(*cuda_ctx, cgraph);

    if (!cuda_ctx->capture_external) {
        {
            std::unique_lock<std::mutex> lock(ggml_cuda_lock);
            ggml_cuda_lock_cv.wait(lock, [] {
                return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0;
            });
        }
        ggml_right_section(*cuda_ctx);
        ggml_cuda_expert_exchange_settle_pending(*cuda_ctx);
    }

    if (cuda_ctx->capture_external) {

        ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, false, false, nullptr);
        return GGML_STATUS_SUCCESS;
    }

    bool use_cuda_graph             = false;
    bool cuda_graph_update_required = false;
    const void * graph_key = nullptr;

#ifdef USE_CUDA_GRAPH

    ggml_cuda_graph * graph = nullptr;
    if (!cuda_ctx->graph_uncached && !ggml_cuda_graph_prefill_sized(cgraph)) {
        graph_key = ggml_cuda_graph_get_key(cgraph);

        ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);

        graph = cuda_ctx->cuda_graph(graph_key);
    }
    if (graph != nullptr && graph->is_enabled()) {
        bool has_staging = false;
        const bool graph_compatible = ggml_cuda_graph_check_compability(cgraph, &has_staging);
        if (graph_compatible) {
            const bool properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraph,
                ggml_cuda_graph_identity(cgraph, has_staging));

            if (!graph->warmup_complete) {
                // Warmup: need at least 2 calls with no property change on the 2nd call
                if (!properties_changed) {
                    graph->warmup_complete = true;
                    if (ggml_cuda_graph_debug_enabled()) {
                        GGML_LOG_DEBUG("%s: CUDA graph warmup complete\n", __func__);
                    }
                    use_cuda_graph = true;
                    cuda_graph_update_required = true;
                }
                // else: properties changed or first call - execute directly (use_cuda_graph stays false)
            } else {
                // Post-warmup: normal CUDA graph operation
                if (properties_changed) {
                    // Properties changed - reset warmup, execute directly until stable again
                    graph->warmup_complete = false;
                    if (ggml_cuda_graph_debug_enabled()) {
                        GGML_LOG_DEBUG("%s: CUDA graph warmup reset\n", __func__);
                    }
                } else {
                    use_cuda_graph = true;
                    cuda_graph_update_required = graph->instance == nullptr;
                }
            }
        }
    }
#endif  

    if (use_cuda_graph && cuda_graph_update_required) {
        // Start CUDA graph capture
        {
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
        }

#if defined(__NVCC__) && defined(USE_CUDA_GRAPH)
        ggml_peer_capture(cuda_ctx->cuda_graph(graph_key),cuda_ctx->device);
#endif
        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
    }

    ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key);

    if (!cuda_ctx->expert_maintain_external) {
        ggml_cuda_expert_maintain(*cuda_ctx, cgraph);
    }

    return GGML_STATUS_SUCCESS;
}

static bool ggml_cuda_graph_uses_disk(const ggml_cgraph *g) {
    if (!g) return false;
    for (int i=0; i<g->n_nodes; ++i) {
        const auto *node=g->nodes[i];
        ggml_cuda_expert_table table;
        if (node->op==GGML_OP_MUL_MAT_ID && ggml_cuda_expert_table_get(node->src[0], &table) && table.has_disk) return true;
    }
    return false;
}

static bool ggml_backend_cuda_capture_begin(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    GGML_ASSERT(!cuda_ctx->capture_external);

    ggml_cuda_set_device(cuda_ctx->device);
    ggml_right_section(*cuda_ctx);
    ggml_cuda_expert_exchange_settle_pending(*cuda_ctx);
    {
        std::lock_guard<std::mutex> lock(ggml_cuda_lock);
        ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
    }
    if (cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed) != cudaSuccess) {
        (void) cudaGetLastError();
        std::lock_guard<std::mutex> lock(ggml_cuda_lock);
        if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
            ggml_cuda_lock_cv.notify_all();
        }
        return false;
    }
    cuda_ctx->capture_external = true;
    return true;
}

static void * ggml_backend_cuda_capture_end(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    GGML_ASSERT(cuda_ctx->capture_external);

    ggml_cuda_set_device(cuda_ctx->device);
    cuda_ctx->capture_external = false;

    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamEndCapture(cuda_ctx->stream(), &graph);
    {
        std::lock_guard<std::mutex> lock(ggml_cuda_lock);
        if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
            ggml_cuda_lock_cv.notify_all();
        }
    }

    cudaGraphExec_t exec = nullptr;
    if (err == cudaSuccess && graph != nullptr) {
        err = ggml_cuda_graph_instantiate(&exec, graph, cuda_ctx->device);
    }
    if (graph != nullptr) {
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
    if (err != cudaSuccess) {
        GGML_LOG_WARN("%s: capture failed on device %d: %s\n", __func__, cuda_ctx->device, cudaGetErrorString(err));
        (void) cudaGetLastError();
        return nullptr;
    }
    return exec;
}

static void * ggml_backend_cuda_capture_update(ggml_backend_t backend, void * exec_prev) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    GGML_ASSERT(cuda_ctx->capture_external);
    GGML_ASSERT(exec_prev != nullptr);

    ggml_cuda_set_device(cuda_ctx->device);
    cuda_ctx->capture_external = false;

    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamEndCapture(cuda_ctx->stream(), &graph);
    {
        std::lock_guard<std::mutex> lock(ggml_cuda_lock);
        if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
            ggml_cuda_lock_cv.notify_all();
        }
    }

    cudaGraphExec_t exec = (cudaGraphExec_t) exec_prev;
    if (err == cudaSuccess && graph != nullptr) {
#if CUDART_VERSION >= 12000
        cudaGraphExecUpdateResultInfo result_info;
        const cudaError_t stat = cudaGraphExecUpdate(exec, graph, &result_info);
        const int update_result = (int) result_info.result;
#else
        cudaGraphNode_t errorNode;
        cudaGraphExecUpdateResult result_info;
        const cudaError_t stat = cudaGraphExecUpdate(exec, graph, &errorNode, &result_info);
        const int update_result = (int) result_info;
#endif  
        if (stat == cudaErrorGraphExecUpdateFailure) {

            (void) cudaGetLastError();
            GGML_LOG_DEBUG("%s: device %d: the executable cannot take the new recording (result %d), instantiating\n",
                __func__, cuda_ctx->device, update_result);
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            exec = nullptr;
            err = ggml_cuda_graph_instantiate(&exec, graph, cuda_ctx->device);
        } else {
            CUDA_CHECK(stat);
        }
    } else {
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        exec = nullptr;
    }
    if (graph != nullptr) {
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
    if (err != cudaSuccess) {
        GGML_LOG_WARN("%s: capture failed on device %d: %s\n", __func__, cuda_ctx->device, cudaGetErrorString(err));
        (void) cudaGetLastError();
        if (exec != nullptr) {
            CUDA_CHECK(cudaGraphExecDestroy(exec));
        }
        return nullptr;
    }
    return exec;
}

static bool ggml_backend_cuda_capture_launch(ggml_backend_t backend, void * exec) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    ggml_cuda_set_device(cuda_ctx->device);
    ggml_right_section(*cuda_ctx);
    ggml_cuda_expert_exchange_settle_pending(*cuda_ctx);
    CUDA_CHECK(cudaGraphLaunch((cudaGraphExec_t) exec, cuda_ctx->stream()));
    return true;
}

static bool ggml_backend_cuda_graph_prefill_sized(const ggml_cgraph * cgraph) {
    return ggml_cuda_graph_prefill_sized(cgraph);
}

static void ggml_backend_cuda_set_graph_uncached(ggml_backend_t backend, bool uncached) {
    ((ggml_backend_cuda_context *) backend->context)->graph_uncached = uncached;
}

static void ggml_backend_cuda_capture_free(void * exec) {
    if (exec != nullptr) {
        CUDA_CHECK(cudaGraphExecDestroy((cudaGraphExec_t) exec));
    }
}

static void ggml_backend_cuda_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    ggml_cuda_set_device(cuda_ctx->device);
    CUDA_CHECK(cudaEventRecord((cudaEvent_t)event->context, cuda_ctx->stream()));
}

static void ggml_backend_cuda_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    ggml_cuda_set_device(cuda_ctx->device);
    if (ggml_backend_is_cuda(backend)) {
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), (cudaEvent_t)event->context, 0));
    } else {
#if 0
        // untested
        auto wait_fn = [](void * user_data) {
            ggml_backend_event_t event = (ggml_backend_event_t)user_data;
            ggml_backend_event_synchronize(event);
        };

        CUDA_CHECK(cudaLaunchHostFunc(cuda_ctx->stream(), wait_fn, event));
#endif
        GGML_ABORT("fatal error");
    }
}

static void ggml_cuda_graph_optimize_fusion_deps(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    if (ggml_cuda_fusion_disabled()) {
        return;
    }

    auto add_alloc_deps = [&](size_t start, size_t last_node) {
        for (size_t i = start; i < last_node; ++i) {
            params->add_alloc_dep(params->user_data, cgraph->nodes[i], cgraph->nodes[last_node]);

            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (cgraph->nodes[i]->src[j]) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[j], cgraph->nodes[last_node]);
                }
            }
        }
    };

    // add alloc deps for performance positive fusions. This may increase the overall compute buffer size.
    // TODO: consolidate fusion paths in graph_optimize and graph_compute
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), match.dst);
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), match.dst);
            if (match.expert_scale != nullptr) {
                params->add_alloc_dep(
                    params->user_data, const_cast<ggml_tensor *>(match.expert_scale), match.dst);
            }

            if (i > 0 && cgraph->nodes[i - 1] == match.experts && match.experts->op == GGML_OP_MUL_MAT_ID) {
                params->add_alloc_dep(params->user_data, match.experts->src[1], match.dst);
                params->add_alloc_dep(params->user_data, match.experts->src[2], match.dst);
            }
            i += match.node_count - 1;
        }

        if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
                cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
            ggml_cuda_topk_moe_args args;
            const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
            std::vector<ggml_op>    ops;
            ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

            const ggml_tensor * node = cgraph->nodes[i];

            if (can_fuse) {
                const ggml_tensor * logits  = node->src[0];
                ggml_tensor *       weights = nullptr;
                ggml_tensor *       ids     = nullptr;

                if (!args.delayed_softmax) {
                    int out_nodes[2];  // nodes which can't be elided

                    if (args.sigmoid) {
                        ops.insert(ops.end(), { GGML_OP_UNARY });
                    } else if (args.sqrt_softplus) {
                        ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                    } else {
                        ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                    }
                    const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                    if (args.prob_bias) {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                                GGML_OP_GET_ROWS });
                        out_nodes[0] = i_probs + 4;
                    } else {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                        out_nodes[0] = i_probs + 3;
                    }
                    ids = cgraph->nodes[out_nodes[0]];

                    if (args.norm) {
                        ops.insert(ops.end(),
                                   { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE });
                    }
                    if (args.scale) {
                        ops.insert(ops.end(), { GGML_OP_SCALE });
                    }

                    weights      = cgraph->nodes[i + ops.size() - 1];
                    out_nodes[1] = i + ops.size() - 1;

                    if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                            ggml_cuda_should_use_topk_moe(node, logits, weights, ids)) {

                        add_alloc_deps(i, i + ops.size());
                        i += ops.size() - 1;
                    }
                }
            }
        }
    }
}

static void ggml_backend_cuda_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    if (!ggml_cuda_fusion_disabled()) {

        ggml_cuda_set_device(cuda_ctx->device);
        for (int i = 0; i + 5 < cgraph->n_nodes; ++i) {
            if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID) {
                continue;
            }
            for (int j = i + 3; j + 2 < cgraph->n_nodes; ++j) {
                if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT_ID && cgraph->nodes[j + 1]->op == GGML_OP_MUL_MAT_ID) {
                    break;
                }
                if (cgraph->nodes[j]->op != GGML_OP_MUL_MAT || !ggml_cuda_match_shared_expert(cgraph, i, j)) {
                    continue;
                }
                // Group both outputs before allocation so the shared result cannot alias intervening nodes.
                std::rotate(cgraph->nodes + i + 3, cgraph->nodes + j, cgraph->nodes + j + 3);
                ggml_tensor * up = cgraph->nodes[i + 2]->src[1];
                params->add_alloc_dep(params->user_data, up->src[1], cgraph->nodes[i + 5]);
                params->add_alloc_dep(params->user_data, up->src[2], cgraph->nodes[i + 5]);
                i += 5;
                break;
            }
        }
    }

    ggml_cuda_graph_optimize_fusion_deps(cgraph, params);

#ifdef USE_CUDA_GRAPH

    const bool use_cuda_graph = !ggml_cuda_graph_prefill_sized(cgraph) &&
        ggml_cuda_graph_set_enabled(cuda_ctx, ggml_cuda_graph_get_key(cgraph));
#else
    const bool use_cuda_graph = false;
    GGML_UNUSED(cuda_ctx);
    GGML_UNUSED(cgraph);
#endif

    static bool enable_graph_optimization = [] {
        const char * env     = getenv("GGML_CUDA_GRAPH_OPT");
        return env != nullptr && atoi(env) == 1;
    }();

    if (!enable_graph_optimization) {
        return;
    }

    ggml_cuda_stream_context & stream_context = cuda_ctx->stream_context();
    stream_context.reset();

    if (!use_cuda_graph) {
        return;
    }

    ggml_cuda_set_device(cuda_ctx->device);

    // number of out-degrees for a particular node
    std::unordered_map<const ggml_tensor *, int> fan_out;
    // reverse mapping of node to index in the cgraph
    std::unordered_map<const ggml_tensor *, int> node_indices;

    const auto & is_noop = [](const ggml_tensor * node) -> bool {
        return ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
               node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE;
    };

    const auto & depends_on = [](const ggml_tensor * dst, const ggml_tensor * src) -> bool {
        for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
            if (dst->src[s] == src) {
                return true;
            }
        }
        // implicit dependency if they view the same tensor
        const ggml_tensor * dst2 = dst->view_src ? dst->view_src : dst;
        const ggml_tensor * src2 = src->view_src ? src->view_src : src;
        if (dst2 == src2) {
            return true;
        }
        return false;
    };

    for (int node_idx = 0; node_idx < cgraph->n_nodes; node_idx++) {
        const ggml_tensor * node = cgraph->nodes[node_idx];
        node_indices[node]       = node_idx;

        if (is_noop(node)) {
            continue;
        }
        for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
            const ggml_tensor * src = cgraph->nodes[node_idx]->src[src_idx];
            //TODO: check why nrows > 1 fails
            if (node && !is_noop(node) && ggml_nrows(node) <= 1) {
                fan_out[src] += 1;
            }
        }
    }

    // Target Q, K, V for concurrency
    // this is a more general way to find nodes which can be candidates for concurrency (although it has not been tested for anything else):
    // 1. find fan-out (fork) nodes where the same input is used at least N times (in QKV, it would be "attn-norm")
    // 2. find the join node, where 2 or more of the outputs are required (in QKV, this would "KQ" or "flash-attn")
    // 3. account for all branches from the fork to the join
    // 4. To extend lifetimes of the tensors, we interleave the branches (see below for more details)
    // 5. save the original cgraph and restore it in graph_compute, to enable fusion within streams
    // See discussion: https://github.com/ggml-org/llama.cpp/pull/16991#issuecomment-3522620030

    const int min_fan_out = 3;
    const int max_fan_out = 3;

    // store {fork_idx, join_idx}
    std::vector<std::pair<int, int>> concurrent_node_ranges;

    for (const auto & [root_node, count] : fan_out) {
        if (count >= min_fan_out && count <= max_fan_out) {
            const int root_node_idx = node_indices[root_node];

            // only optimize for attn_norm
            // TODO: make this more generic
            if (!strstr(root_node->name, "attn_norm")) {
                continue;
            }

            bool is_part_of_event = false;
            for (const auto & [start, end] : concurrent_node_ranges) {
                if (root_node_idx >= start && root_node_idx <= end) {
                    is_part_of_event = true;
                }
            }

            if (is_part_of_event) {
                continue;
            }

            std::vector<std::vector<const ggml_tensor *>> nodes_per_branch;
            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * node = cgraph->nodes[i];
                if (!is_noop(node) && depends_on(node, root_node)) {
                    nodes_per_branch.push_back({ node });
                }
            }

            GGML_ASSERT(nodes_per_branch.size() == (size_t) count);

            //find the join point
            const ggml_tensor * join_node = nullptr;

            const auto & belongs_to_branch = [&](const ggml_tensor *                      node,
                                                 const std::vector<const ggml_tensor *> & branch) -> bool {
                for (const ggml_tensor * n : branch) {
                    if (depends_on(node, n)) {
                        return true;
                    }
                }
                return false;
            };

            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * curr_node = cgraph->nodes[i];

                int num_joins = 0;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    if (belongs_to_branch(curr_node, nodes_per_branch[branch_idx])) {
                        num_joins++;
                    }
                }

                if (num_joins >= 2) {
                    join_node = curr_node;
                    break;
                }

                bool found_branch = false;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    std::vector<const ggml_tensor *> & branch_vec = nodes_per_branch[branch_idx];
                    if (belongs_to_branch(curr_node, branch_vec)) {
                        //continue accumulating
                        if (std::find(branch_vec.begin(), branch_vec.end(), curr_node) == branch_vec.end()) {
                            branch_vec.push_back(curr_node);
                        }
                        found_branch = true;
                    }
                }

                if (!found_branch && is_noop(curr_node)) {
                    // we can put it in any branch because it will be ignored
                    nodes_per_branch[0].push_back({ curr_node });
                }
            }

            if (join_node) {
                //Create ggml_cuda_concurrent_event
                ggml_cuda_concurrent_event concurrent_event(nodes_per_branch.size());
                concurrent_event.join_node = join_node;

                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    for (const ggml_tensor * n : nodes_per_branch[branch_idx]) {
                        concurrent_event.stream_mapping[n] = branch_idx + 1;
                    }
                }

                int fork_node_idx = node_indices[root_node];
                int join_node_idx = node_indices[join_node];

                int       current_branch_idx = 0;
                int       current_node_idx   = fork_node_idx + 1;
                const int n_branches         = nodes_per_branch.size();

                int total_branch_nodes = 0;
                for (std::vector<const ggml_tensor *> branch_nodes : nodes_per_branch) {
                    total_branch_nodes += branch_nodes.size();
                }

                // there are other nodes in the middle which are unaccounted for
                // usually (cpy) nodes, then ignore this fork
                if (join_node_idx - fork_node_idx - 1 != total_branch_nodes) {
                    GGML_LOG_DEBUG(
                        "Skipping %s because the number of nodes in the middle is not equal to the total number of "
                        "branch nodes %d != %d\n",
                        root_node->name, join_node_idx - fork_node_idx - 1, total_branch_nodes);
                    continue;
                }

                // Save the original order of nodes in this region before interleaving
                // This is used later to restore grouping for fusion within streams
                concurrent_event.original_order.reserve(total_branch_nodes);
                for (int i = fork_node_idx + 1; i < join_node_idx; ++i) {
                    concurrent_event.original_order.push_back(cgraph->nodes[i]);
                }

                std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> & concurrent_events = cuda_ctx->stream_context().concurrent_events;
                GGML_ASSERT(concurrent_events.find(root_node) == concurrent_events.end());
                concurrent_events.emplace(root_node, std::move(concurrent_event));
                GGML_LOG_DEBUG("Adding stream at node %s %p\n", root_node->name, root_node);
                concurrent_node_ranges.emplace_back(fork_node_idx, join_node_idx);

                // interleave tensors to extend lifetimes so that ggml graph doesn't recycle them
                // example transformation:
                // [attn-norm, QMul, QNorm, QRope, KMul, KNorm, KRope, VMul, attn] ->
                // [attn-norm, QMul, KMul, VMul, QNorm, VNorm, QRope, KRope, attn]
                while (current_node_idx < join_node_idx) {
                    std::vector<const ggml_tensor *> & branch_nodes = nodes_per_branch[current_branch_idx];

                    bool has_node = false;
                    for (std::vector<const ggml_tensor *> branch_node : nodes_per_branch) {
                        has_node |= branch_node.size() > 0;
                    }

                    GGML_ASSERT(has_node);

                    if (branch_nodes.empty()) {
                        current_branch_idx = (current_branch_idx + 1) % n_branches;
                        continue;
                    }

                    cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                    current_node_idx++;
                    branch_nodes.erase(branch_nodes.begin());

                    // append all empty nodes
                    while (!branch_nodes.empty() && is_noop(branch_nodes.front())) {
                        cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                        current_node_idx++;
                        branch_nodes.erase(branch_nodes.begin());
                    }

                    current_branch_idx = (current_branch_idx + 1) % n_branches;
                }
            }
        }
    }
}

static const ggml_backend_i ggml_backend_cuda_interface = {
    /* .get_name                = */ ggml_backend_cuda_get_name,
    /* .free                    = */ ggml_backend_cuda_free,
    /* .set_tensor_async        = */ ggml_backend_cuda_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_cuda_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_cuda_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_cuda_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ ggml_backend_cuda_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_cuda_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_cuda_graph_compute,
    /* .event_record            = */ ggml_backend_cuda_event_record,
    /* .event_wait              = */ ggml_backend_cuda_event_wait,
    /* .graph_optimize          = */ ggml_backend_cuda_graph_optimize,
};

static ggml_guid_t ggml_backend_cuda_guid() {
    static ggml_guid guid = { 0x2c, 0xdd, 0xe8, 0x1c, 0x65, 0xb3, 0x65, 0x73, 0x6a, 0x12, 0x88, 0x61, 0x1c, 0xc9, 0xdc, 0x25 };
    return &guid;
}

bool ggml_backend_is_cuda(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_cuda_guid());
}

int ggml_backend_cuda_get_device_count() {
    return ggml_cuda_info().device_count;
}

static std::string ggml_cuda_device_description(int device) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(device)));

    const ggml_cuda_device_info & info = ggml_cuda_info();
    std::string description = prop.name;
    if (info.device_count > info.physical_device_count) {
        description += " (dev p" + std::to_string(info.devices[device].physical_device) +
                       "/v" + std::to_string(info.devices[device].virtual_index) + ")";
    }
    return description;
}

void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size) {
    snprintf(description, description_size, "%s", ggml_cuda_device_description(device).c_str());
}

static int ggml_cuda_physical_device_share_count(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_share_count;
}

void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total) {
    ggml_cuda_set_device(device);

    CUDA_CHECK(cudaMemGetInfo(free, total));

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(device);
    *free  /= share_count;
    *total /= share_count;
}

bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size) {
    if (!ggml_cuda_register_host_enabled()) {
        return false;
    }

#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP)

    const size_t page = ggml_cuda_host_page_size();
    const uintptr_t begin = (uintptr_t) buffer & ~(uintptr_t) (page - 1);
    const size_t offset = (size_t) ((char *) buffer - (char *) begin);
    const uintptr_t end = begin + ((offset + size + page - 1) & ~(page - 1));

    return ggml_cuda_registered_host_range_add(begin, end);
#else
    GGML_UNUSED(buffer);
    GGML_UNUSED(size);
    return false;
#endif // CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA)
}

void ggml_backend_cuda_unregister_host_buffer(void * buffer) {
    if (!ggml_cuda_register_host_enabled()) {
        return;
    }

    const size_t page = ggml_cuda_host_page_size();
    const uintptr_t begin = (uintptr_t) buffer & ~(uintptr_t) (page - 1);
    ggml_cuda_registered_host_range_remove(begin);
}

// backend device

struct ggml_backend_cuda_device_context {
    int device;
    std::string name;
    std::string description;
    std::string pci_bus_id;
    int op_offload_min_batch_size;
};

static bool ggml_backend_cuda_dev_direct_link(ggml_backend_dev_t a, ggml_backend_dev_t b) {
    const auto * ca = static_cast<const ggml_backend_cuda_device_context *>(a->context);
    const auto * cb = static_cast<const ggml_backend_cuda_device_context *>(b->context);
    return ggml_cuda_direct_peer_score(ca->device, cb->device) > 0;
}

static bool ggml_backend_cuda_sync_device(ggml_backend_dev_t dev) {
    if (!dev || !dev->context) return false;
    const auto * dctx = static_cast<const ggml_backend_cuda_device_context *>(dev->context);
    int original = 0;
    if (cudaGetDevice(&original) != cudaSuccess) return false;
    bool ok = cudaSetDevice(ggml_cuda_get_physical_device(dctx->device)) == cudaSuccess &&
              cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess;
    if (cudaSetDevice(original) != cudaSuccess) ok = false;
    return ok;
}

static void ggml_backend_cuda_comm_memory_reset(void) {
    for (std::atomic<int64_t> & bytes : ggml_cuda_comm_device_bytes) {
        bytes.store(0);
    }
}

static size_t ggml_backend_cuda_comm_memory(ggml_backend_dev_t dev) {
    const ggml_backend_cuda_device_context * ctx = (const ggml_backend_cuda_device_context *) dev->context;
    const int64_t bytes = ggml_cuda_comm_device_bytes[ctx->device].load();
    return bytes > 0 ? (size_t) bytes : 0;
}

static const char * ggml_backend_cuda_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_cuda_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->description.c_str();
}

#if defined(__linux__)
// Helper function to get available memory from /proc/meminfo for UMA systems
static bool ggml_backend_cuda_get_available_uma_memory(long * available_memory_kb, long * free_swap_kb) {
    FILE * meminfo_file = nullptr;
    // 2KB buffer for reading /proc/meminfo since it does not report size info, should be enough
    const size_t BUFFER_SIZE = 2048;
    auto file_buffer = std::make_unique<char[]>(BUFFER_SIZE);
    size_t bytes_read = 0;
    long huge_tlb_total_pages = -1;
    long huge_tlb_free_pages = -1;
    long huge_tlb_page_size = -1;

    if (available_memory_kb == nullptr || free_swap_kb == nullptr) {
        return false;
    }

    meminfo_file = fopen("/proc/meminfo", "r");
    if (meminfo_file == nullptr) {
        GGML_LOG_ERROR("%s: failed to open /proc/meminfo\n", __func__);
        return false;
    }

    // Read file into buffer
    bytes_read = fread(file_buffer.get(), 1, BUFFER_SIZE - 1, meminfo_file);
    fclose(meminfo_file);

    if (bytes_read == 0) {
        GGML_LOG_ERROR("%s: failed to read from /proc/meminfo\n", __func__);
        return false;
    }
    file_buffer[bytes_read] = '\0';

    *available_memory_kb = -1;
    *free_swap_kb = -1;

    // Parse the file buffer line by line
    char * line = file_buffer.get();
    char * line_next;
    while (line < file_buffer.get() + bytes_read) {
        // Find the end of the current line
        line_next = strchr(line, '\n');
        if (line_next != nullptr) {
            *line_next = '\0';
            line_next++;
        } else {
            line_next = file_buffer.get() + bytes_read;
        }

        long value;
        if (sscanf(line, "MemAvailable: %ld kB", &value) == 1) {
            *available_memory_kb = value;
        } else if (sscanf(line, "SwapFree: %ld kB", &value) == 1) {
            *free_swap_kb = value;
        } else if (sscanf(line, "HugePages_Total: %ld", &value) == 1) {
            huge_tlb_total_pages = value;
        } else if (sscanf(line, "HugePages_Free: %ld", &value) == 1) {
            huge_tlb_free_pages = value;
        } else if (sscanf(line, "Hugepagesize: %ld kB", &value) == 1) {
            huge_tlb_page_size = value;
        }

        line = line_next;
    }

    if (huge_tlb_total_pages != 0 && huge_tlb_total_pages != -1) {
        *available_memory_kb = huge_tlb_free_pages * huge_tlb_page_size;

        // Hugetlbfs pages are not swappable.
        *free_swap_kb = 0;
    }

    GGML_LOG_DEBUG("%s: final available_memory_kb: %ld\n", __func__, *available_memory_kb);
    return true;
}
#endif // defined(__linux__)

static void ggml_backend_cuda_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    ggml_cuda_set_device(ctx->device);
    cudaError_t err = cudaMemGetInfo(free, total);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_WARN("%s: cudaMemGetInfo failed (%s), returning 0/0\n", __func__, cudaGetErrorString(err));
        *free = 0;
        *total = 0;
        return;
    }

// ref: https://github.com/ggml-org/llama.cpp/pull/17368
#if defined(__linux__) && !defined(GGML_USE_HIP)
    // Check if this is a UMA (Unified Memory Architecture) system
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(ctx->device)));

    // Check if UMA is explicitly enabled via environment variable
    bool is_uma = prop.integrated > 0 || ggml_cuda_unified_memory_enabled();

    if (is_uma) {
        // For UMA systems (like DGX Spark), use system memory info
        long available_memory_kb = 0;
        long free_swap_kb = 0;

        if (ggml_backend_cuda_get_available_uma_memory(&available_memory_kb, &free_swap_kb) && available_memory_kb > 0) {
            *free = (size_t)available_memory_kb * 1024;
        } else {
            GGML_LOG_ERROR("%s: /proc/meminfo reading failed, using cudaMemGetInfo\n", __func__);
        }
    }
#endif // defined(__linux__) && !defined(GGML_USE_HIP)

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(ctx->device);
    *free  /= share_count;
    *total /= share_count;
}

static enum ggml_backend_dev_type ggml_backend_cuda_device_get_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(ctx->device)));

    return prop.integrated
        ? GGML_BACKEND_DEVICE_TYPE_IGPU
        : GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void ggml_backend_cuda_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;

    props->name        = ggml_backend_cuda_device_get_name(dev);
    props->description = ggml_backend_cuda_device_get_description(dev);
    props->type        = ggml_backend_cuda_device_get_type(dev);
    props->device_id   = ctx->pci_bus_id.empty() ? nullptr : ctx->pci_bus_id.c_str();
    ggml_backend_cuda_device_get_memory(dev, &props->memory_free, &props->memory_total);

    const bool host_buffer = !ggml_cuda_pinned_memory_disabled();
#ifdef GGML_CUDA_NO_PEER_COPY
    bool events = false;
#else
    bool events = true;
#endif

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ host_buffer,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ events,
        /* .mmap_support          = */ props->type != GGML_BACKEND_DEVICE_TYPE_IGPU,
    };
}

static bool ggml_backend_cuda_device_supports_bf16(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;

    return fast_bf16_hardware_available(ggml_cuda_info().devices[ctx->device].cc);
}

static ggml_backend_t ggml_backend_cuda_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_init(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_buffer_type(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return ggml_backend_cuda_host_buffer_type();
}

// TODO: move these functions here
static bool ggml_backend_cuda_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    // check if all the sources are allocated on this device
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && op->src[i]->buffer &&
                (ggml_backend_buft_is_cuda(op->src[i]->buffer->buft) || ggml_backend_buft_is_cuda_mapped(op->src[i]->buffer->buft) ||
                 ggml_backend_buft_is_cuda_expert(op->src[i]->buffer->buft))) {

            if (ggml_backend_buft_is_cuda_mapped_weights(op->src[i]->buffer->buft)) {
                continue;
            }
            ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)op->src[i]->buffer->buft->context;
            if (buft_ctx->device != dev_ctx->device) {
                return false;
            }
        }
    }

    switch (op->op) {
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_XIELU:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    if (op->src[0]->type == GGML_TYPE_BF16 && ggml_get_unary_op(op) == GGML_UNARY_OP_XIELU) {
                        return false;
                    }
                    return op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16;
                default:
                    return false;
            }
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    if (op->src[0]->type == GGML_TYPE_BF16 &&
                            (ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI || ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_CLAMP)) {
                        return false;
                    }
                    if (op->src[0]->type == GGML_TYPE_F16 && ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI) {
                        return false;
                    }
                    return ggml_is_contiguous_1(op->src[0]);
                default:
                    return false;
            }
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            {
                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];
                if (a->nb[0] != ggml_element_size(a) || b->nb[0] != ggml_element_size(b)) {
                    return false; // TODO this could in principle be implemented though currently there is no use case.
                }
                if (op->op == GGML_OP_MUL_MAT_ID && ggml_mul_mat_id_get_epilogue(op) == GGML_MUL_MAT_ID_EPILOGUE_SWIGLU) {

                    const int cc_epilogue = ggml_cuda_info().devices[dev_ctx->device].cc;
                    return ggml_cuda_mul_mat_id_swiglu_mmvq(op, cc_epilogue) ||
                           ggml_cuda_fused_expert_mul_mat_id_supported(op, cc_epilogue);
                }

                if (op->op == GGML_OP_MUL_MAT_ID && ggml_get_op_params_i32(op, 3) == GGML_PREC_F32) {
                    return false;
                }
#ifdef GGML_USE_MUSA
                const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                if (b->ne[2]*b->ne[3] > 1 && !ggml_is_transposed(a) && !ggml_is_transposed(b)) {
                    if (GGML_CUDA_CC_IS_QY1(cc) && op->op == GGML_OP_MUL_MAT &&
                            a->type == GGML_TYPE_F16 && b->type == GGML_TYPE_F16) {
                        return false;
                    }
                    if (GGML_CUDA_CC_IS_QY2(cc) && op->op == GGML_OP_MUL_MAT_ID &&
                            a->type == GGML_TYPE_Q2_K && b->type == GGML_TYPE_F32) {
                        return false;
                    }
                }
#endif // GGML_USE_MUSA
                switch (a->type) {
                    case GGML_TYPE_F8_E4M3:

                        if constexpr (!GGML_CUDA_FP8_SM70_COMPILED) {
                            return false;  
                        }
                        if (ggml_cuda_info().devices[dev_ctx->device].cc != GGML_CUDA_CC_VOLTA) {
                            return false;  
                        }
                        return op->op == GGML_OP_MUL_MAT && ggml_cuda_fp8_sm70_mul_mat_ok(a, b, op);
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_NVFP4:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_K:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_BF16:
                        return true;
                    default:
                        return false;
                }
            }
        case GGML_OP_OUT_PROD:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        case GGML_OP_CUSTOM:
            if (const auto * x = cuda_ple_node(op)) {
                return x->device_id == static_cast<ggml_backend_cuda_device_context *>(dev->context)->device;
            }
            return false;
#endif
        case GGML_OP_GET_ROWS:
            {
                switch (op->src[0]->type) {
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F32:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_I32:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ4_XS:
                        return true;
                    case GGML_TYPE_IQ4_NL:

                        return op->src[0]->ne[0] % QK4_NL == 0;
                    case GGML_TYPE_MXFP4:
                        // 32-value sub-blocks, the row size does not guarantee
                        // the QK_K super-blocks the get_rows kernel iterates on
                        return op->src[0]->ne[0] % QK_K == 0;
                    default:
                        return false;
                }
            }
        case GGML_OP_GET_ROWS_BACK:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->ne[2] == 1 && op->ne[3] == 1;
        case GGML_OP_SET_ROWS:
            {
                return (
                           (
                               (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16 ||
                               op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 ||
                               op->type == GGML_TYPE_Q5_1 || op->type == GGML_TYPE_Q8_0 || op->type == GGML_TYPE_IQ4_NL) &&
                               op->src[0]->type == GGML_TYPE_F32
                           ) || (
                               op->type == GGML_TYPE_F16 && op->src[0]->type == GGML_TYPE_F16
                           )
                       ) &&
                       (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
            }
        case GGML_OP_SET:
            {
                const ggml_type t = op->type;
                return (t == GGML_TYPE_F32 || t == GGML_TYPE_I32) &&
                    t == op->src[0]->type &&
                    t == op->src[1]->type;
            }
        case GGML_OP_CPY:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_BF16 || src0_type == GGML_TYPE_F16) &&
                    (src1_type == GGML_TYPE_F32 || src1_type == GGML_TYPE_BF16 || src1_type == GGML_TYPE_F16)
                ) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q8_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q8_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_IQ4_NL) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == src1_type && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1])) {
                    return true;
                }
                return false;
            }
        case GGML_OP_DUP:
                return true;
        case GGML_OP_ARGMAX:
        case GGML_OP_COUNT_EQUAL:
            return true;
        case GGML_OP_REPEAT:
            {
                // the CUDA REPEAT path only implements F32/F16; other types assert at runtime
                ggml_type src0_type = op->src[0]->type;
                return src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16;
            }
        case GGML_OP_REPEAT_BACK:
                return op->type == GGML_TYPE_F32 && (op->src[0]->ne[2]*op->src[0]->ne[3]) <= (1 << 15);
        case GGML_OP_CONCAT:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                const int32_t dim = op->op_params[0];
                return src0_type == src1_type &&
                       src0_type == op->type &&
                       (
                           (
                               ggml_is_quantized(src0_type) &&
                               (
                                   (
                                       dim == 3 &&
                                       ggml_is_contiguous(op->src[0]) &&
                                       ggml_is_contiguous(op->src[1])
                                   ) || (
                                       dim != 3 &&
                                       ggml_is_contiguous_to_3(op->src[0]) &&
                                       ggml_is_contiguous_to_3(op->src[1])
                                   )
                               ) &&
                               op->src[0]->ne[0] % ggml_blck_size(src0_type) == 0 &&
                               op->src[1]->ne[0] % ggml_blck_size(src0_type) == 0
                           ) || (
                               !ggml_is_quantized(src0_type) &&
                               ggml_blck_size(src0_type) == 1 &&
                               (
                                   ggml_type_size(src0_type) == 1 ||
                                   ggml_type_size(src0_type) == 2 ||
                                   ggml_type_size(src0_type) == 4 ||
                                   ggml_type_size(src0_type) == 8
                               )
                           )
                       );
            }
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                return false;
            }
        case GGML_OP_COL2IM_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                return (src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    op->type == src0_type &&
                    ggml_is_contiguous(op->src[0]) &&
                    ggml_is_contiguous(op);
            }
        case GGML_OP_SILU_BACK:
            return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
        case GGML_OP_L2_NORM:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM_BACK:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_ADD_ID:
        case GGML_OP_ADD1:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
            return true;
        case GGML_OP_SCALE:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type;
        case GGML_OP_CLAMP:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            if (op->src[0]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_BF16) {
                return op->src[0]->type == GGML_TYPE_BF16 && op->type == GGML_TYPE_BF16 &&
                    (op->src[1]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_F32);
            }
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16) &&
                   (op->type         == GGML_TYPE_F32 || op->type         == GGML_TYPE_F16);
        case GGML_OP_SSM_SCAN: {
            const int32_t K = ggml_get_op_params_i32(op, 0);

            if (op->src[3]->ne[0] == 1) {
                // Mamba2

                const int64_t d_state = op->src[0]->ne[0];
                return (d_state == 64 || d_state == 96 || d_state == 128 || d_state == 256) && op->src[0]->ne[1] % 16 == 0;
            } else {
                if (K > 1) {
                    return false;
                }

                // Mamba
                // (kernel only supports d_state == 16, d_head == 1, n_head % 128 == 0, n_group == 1)
                return op->src[0]->ne[0] == 16 && op->src[0]->ne[1] == 1 && op->src[0]->ne[2] % 128 == 0 && op->src[4]->ne[1] == 1;
            }
        }
        case GGML_OP_SSM_CONV: {
            // assumes d_inner % threads == 0
            return op->src[0]->ne[1] % 128 == 0;
        }
        case GGML_OP_CONT:
            return true;
        case GGML_OP_DIAG_MASK_INF:
            return true;
        case GGML_OP_SOFT_MAX:
            return true;
        case GGML_OP_SOFT_MAX_BACK: {
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            return max_bias == 0.0f;
        }
        case GGML_OP_ROLL:
            if(op->src[0]->type == GGML_TYPE_F32) {
                return true;
            }
            return false;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            return op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && ggml_is_contiguous_2(op->src[0]);
        }
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_3D:
        case GGML_OP_CONV_2D:
            return (ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]));
        case GGML_OP_CONV_3D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op);
        case GGML_OP_CONV_2D_DW:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_CONV_TRANSPOSE_2D:
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
            return true;
        case GGML_OP_ACC:
            // TODO: extend support like so:
            //return ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[1]);
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_SUM:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_TOP_K:
            return op->src[0]->ne[0] <= INT_MAX;
        case GGML_OP_ARGSORT:
#ifndef GGML_CUDA_USE_CUB
            {
                // bitonic path: the padded row must fit in shared memory
                int64_t ncols_pad = 1;
                while (ncols_pad < op->src[0]->ne[0]) {
                    ncols_pad *= 2;
                }
                return ncols_pad * sizeof(int) <= ggml_cuda_info().devices[dev_ctx->device].smpb;
            }
#else
            return op->src[0]->ne[0] <= INT_MAX;
#endif
        case GGML_OP_SUM_ROWS:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_MEAN:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_GROUP_NORM:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_PAD:
            return true;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ARANGE:
        case GGML_OP_TIMESTEP_EMBEDDING:
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
            return true;
        case GGML_OP_GATED_DELTA_NET:
            return true;
        case GGML_OP_DSV4_HC_COMB:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_PRE:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_POST:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && (op->src[3] == nullptr || op->src[3]->type == GGML_TYPE_F32) &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_SEQ_SCATTER:
        case GGML_OP_SEQ_GATHER:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_I32) &&
                (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_I32) &&
                ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op);
        case GGML_OP_FLASH_ATTN_EXT:
            return ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op);
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
        case GGML_OP_FILL:
        case GGML_OP_CUMSUM:
        case GGML_OP_TRI:
        case GGML_OP_DIAG:
        case GGML_OP_SOLVE_TRI:
            return true;
        case GGML_OP_LIGHTNING_INDEXER:
            return ggml_cuda_lightning_indexer_supported(dev_ctx->device, op);
        case GGML_OP_QSA_SELECT:
            return ggml_cuda_qsa_select_supported(dev_ctx->device, op);
        case GGML_OP_QSA_ATTN:
            return ggml_cuda_qsa_attn_supported(dev_ctx->device, op);
        case GGML_OP_QSA_EXPAND:
            return ggml_cuda_qsa_expand_supported(dev_ctx->device, op);

        default:
            return false;
    }
}

static bool ggml_backend_cuda_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    const bool integrated = ggml_cuda_info().devices[dev_ctx->device].integrated;

    const bool mapped_weights = ggml_backend_buft_is_cuda_mapped(buft) &&
        ggml_backend_buft_is_cuda_mapped_weights(buft);
    return (ggml_backend_buft_is_cuda(buft) && buft->device == dev) ||
           (ggml_backend_buft_is_cuda_mapped(buft) && (buft->device == dev || mapped_weights)) ||
           (ggml_backend_buft_is_cuda_expert(buft) && buft->device == dev) ||
           (integrated && ggml_backend_buft_is_cuda_host(buft));
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_GET_ROWS:
            return 0;
        case GGML_OP_MUL_MAT:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

static bool ggml_backend_cuda_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    return get_op_batch_size(op) >= dev_ctx->op_offload_min_batch_size;
}

static ggml_backend_event_t ggml_backend_cuda_device_event_new(ggml_backend_dev_t dev) {
#ifdef GGML_CUDA_NO_PEER_COPY
    GGML_UNUSED(dev);
    return nullptr;
#else
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *)dev->context;

    ggml_cuda_set_device(dev_ctx->device);

    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));

    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ event,
    };
#endif
}

static void ggml_backend_cuda_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);

    CUDA_CHECK(cudaEventDestroy((cudaEvent_t)event->context));
    delete event;
}

static void ggml_backend_cuda_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)event->context));
}

static const ggml_backend_device_i ggml_backend_cuda_device_interface = {
    /* .get_name                = */ ggml_backend_cuda_device_get_name,
    /* .get_description         = */ ggml_backend_cuda_device_get_description,
    /* .get_memory              = */ ggml_backend_cuda_device_get_memory,
    /* .get_type                = */ ggml_backend_cuda_device_get_type,
    /* .get_props               = */ ggml_backend_cuda_device_get_props,
    /* .init_backend            = */ ggml_backend_cuda_device_init_backend,
    /* .get_buffer_type         = */ ggml_backend_cuda_device_get_buffer_type,
    /* .get_host_buffer_type    = */ ggml_backend_cuda_device_get_host_buffer_type,
    /* .buffer_from_host_ptr    = */ NULL,
    /* .supports_op             = */ ggml_backend_cuda_device_supports_op,
    /* .supports_buft           = */ ggml_backend_cuda_device_supports_buft,
    /* .offload_op              = */ ggml_backend_cuda_device_offload_op,
    /* .event_new               = */ ggml_backend_cuda_device_event_new,
    /* .event_free              = */ ggml_backend_cuda_device_event_free,
    /* .event_synchronize       = */ ggml_backend_cuda_device_event_synchronize,
};

// backend reg

struct ggml_backend_cuda_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static ggml_backend_buffer_type_t * ggml_backend_cuda_device_get_extra_bufts(ggml_backend_dev_t dev) {    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    static std::vector<ggml_backend_buffer_type_t> extra_bufts[GGML_CUDA_MAX_DEVICES];
    static bool initialized[GGML_CUDA_MAX_DEVICES] = {};

    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;
    const int device = ctx->device;

    if (!initialized[device]) {

        ggml_backend_buffer_type_t expert_buft = ggml_backend_cuda_expert_buffer_type(device);
        if (expert_buft != nullptr) {
            extra_bufts[device].push_back(expert_buft);
        }
        ggml_backend_buffer_type_t mapped_buft = ggml_backend_cuda_mapped_buffer_type(device);
        if (mapped_buft != nullptr) {
            extra_bufts[device].push_back(mapped_buft);
        }
        extra_bufts[device].push_back(nullptr);
        initialized[device] = true;
    }

    return extra_bufts[device].data();
}

static const char * ggml_backend_cuda_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_CUDA_NAME;
}

static size_t ggml_backend_cuda_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_cuda_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

static ggml_backend_feature * ggml_backend_cuda_get_features(ggml_backend_reg_t reg) {
    static std::vector<ggml_backend_feature> features = []() {
        std::vector<ggml_backend_feature> features;
    #define _STRINGIFY(...) #__VA_ARGS__
    #define STRINGIFY(...) _STRINGIFY(__VA_ARGS__)

    #ifdef __CUDA_ARCH_LIST__
        features.push_back({ "ARCHS", STRINGIFY(__CUDA_ARCH_LIST__) });
    #endif

    #ifdef GGML_CUDA_FORCE_MMQ
        features.push_back({ "FORCE_MMQ", "1" });
    #endif

    #ifdef GGML_CUDA_FORCE_CUBLAS
        features.push_back({ "FORCE_CUBLAS", "1" });
    #endif

    #ifndef GGML_USE_VMM
        features.push_back({ "NO_VMM", "1" });
    #endif

    #ifdef GGML_CUDA_NO_PEER_COPY
        features.push_back({ "NO_PEER_COPY", "1" });
    #endif

    #ifdef GGML_CUDA_USE_GRAPHS
        features.push_back({ "USE_GRAPHS", "1" });
    #endif

    #ifdef GGML_CUDA_FA_QUANTS
        features.push_back({ "FA_QUANTS", GGML_CUDA_FA_QUANTS });
    #endif

    {
        const auto & info = ggml_cuda_info();
        for (int id = 0; id < info.device_count; ++id) {
            if (blackwell_mma_available(info.devices[id].cc)) {
                features.push_back({ "BLACKWELL_NATIVE_FP4", "1"});
                break;
            }
        }
    }

    #undef _STRINGIFY
    #undef STRINGIFY

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    GGML_UNUSED(reg);
}

static int ggml_cuda_expert_counts_read_proc(ggml_backend_t backend, const ggml_tensor * weight, uint32_t * out, bool reset) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    return ggml_cuda_expert_counts_read(weight, out, reset, cuda_ctx->stream());
}

static void ggml_cuda_expert_maintain_proc(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_expert_maintain(*cuda_ctx, cgraph);
}

static void ggml_cuda_expert_maintain_external_proc(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    cuda_ctx->expert_maintain_external = true;
}

static void ggml_cuda_set_expert_maintain_external_proc(ggml_backend_t backend, bool enabled) {
    if (!backend || !ggml_backend_is_cuda(backend)) return;
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    cuda_ctx->expert_maintain_external = enabled;
}

static void ggml_cuda_reset_narrow_scans_proc(ggml_backend_t backend) {
    if (!backend || !ggml_backend_is_cuda(backend)) return;
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    cuda_ctx->q8_skinny_idle_scans = 0;
    cuda_ctx->cuda_graphs.clear();
}

static int ggml_cuda_expert_residency_proc(ggml_tensor * weight, int32_t * out) {
    return ggml_cuda_expert_residency(weight, out);
}

static int ggml_backend_cuda_direct_peer_score(ggml_backend_t a, ggml_backend_t b) {
    if (!ggml_backend_is_cuda(a) || !ggml_backend_is_cuda(b)) { return 0; }
    const auto * ac = static_cast<const ggml_backend_cuda_context *>(a->context);
    const auto * bc = static_cast<const ggml_backend_cuda_context *>(b->context);
    return ggml_cuda_direct_peer_score(ggml_cuda_get_physical_device(ac->device), ggml_cuda_get_physical_device(bc->device));
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
bool ggml_backend_cuda_assign_slot(const ggml_tensor *, int64_t, ggml_backend_buffer_t *, size_t *, size_t *);
bool ggml_backend_cuda_host_block(const ggml_tensor *, int64_t, void **, size_t *, size_t *);
bool ggml_backend_cuda_bind_host(const ggml_tensor *, int64_t, const ggml_tensor *, int64_t);
void ggml_backend_cuda_set_aux_buffer(int, void *, size_t, const void *);
bool ggml_backend_cuda_reserve_buffers(ggml_backend_dev_t const *, size_t, bool, ggml_backend_buffer_t const *, const void *, uint64_t);
bool ggml_backend_cuda_mark_tensors(const ggml_tensor *);
#endif

static void ggml_cuda_gdn_replay_row(ggml_backend_t backend, const ggml_tensor * state, const ggml_tensor * log,
        uint32_t cell, uint32_t size, int width, int heads, int keep) {
    GGML_ASSERT(ggml_backend_is_cuda(backend));
    auto & ctx = *static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_cuda_set_device(ctx.device);
    const auto stream = ctx.stream();
    auto * dst = static_cast<char *>(state->data) + cell * state->nb[1];

    {
        const int64_t nbytes = ggml_nbytes(state);
        const int64_t row_bytes = (int64_t) state->nb[1];
        const int64_t dst_off = (int64_t) cell * row_bytes;
        const int64_t src_off = dst_off + (log ? 1 : (int64_t) keep) * (int64_t) size * row_bytes;
        GGML_LOG_INFO("%s: replay state=%s ne0=%lld ne1=%lld nb1=%zu bytes=%lld cell=%u size=%u keep=%d width=%d heads=%d log=%s\n",
            __func__, state->name, (long long) state->ne[0], (long long) state->ne[1],
            (size_t) state->nb[1], (long long) nbytes, cell, size, keep, width, heads,
            log ? log->name : "-");
        GGML_ASSERT(dst_off + row_bytes <= nbytes);
        GGML_ASSERT(src_off + row_bytes <= nbytes);
    }
    if (log) {
        const auto * base = reinterpret_cast<const float *>(dst + size * state->nb[1]);

        const int64_t log_elems = (int64_t) ggml_nelements(log);

        const int64_t need = ((int64_t) (heads - 1) * 16 + keep) * ((int64_t) 2 * width + 1);
        GGML_ASSERT(width > 0 && heads > 0 && keep >= 1 && keep <= 16);
        GGML_ASSERT(need <= log_elems);
        ggml_cuda_gdn_replay_scalar(base, static_cast<const float *>(log->data),
                reinterpret_cast<float *>(dst), width, heads, keep, stream);
    } else {
        CUDA_CHECK(cudaMemcpyAsync(dst, dst + keep * size * state->nb[1], state->nb[1], cudaMemcpyDeviceToDevice, stream));
    }
}

static void * ggml_backend_cuda_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (strcmp(name, "ggml_backend_cuda_mark_tensors") == 0) {
        return (void *) ggml_backend_cuda_mark_tensors;
    }
    if (strcmp(name, "ggml_backend_cuda_assign_slot") == 0) {
        return (void *) ggml_backend_cuda_assign_slot;
    }
    if (strcmp(name, "ggml_backend_cuda_host_block") == 0) {
        return (void *) ggml_backend_cuda_host_block;
    }
    if (strcmp(name, "ggml_backend_cuda_bind_host") == 0) {
        return (void *) ggml_backend_cuda_bind_host;
    }
    if (strcmp(name, "ggml_backend_cuda_set_aux_buffer") == 0) {
        return (void *) ggml_backend_cuda_set_aux_buffer;
    }
    if (strcmp(name, "ggml_backend_cuda_reserve_buffers") == 0) {
        return (void *) ggml_backend_cuda_reserve_buffers;
    }
    if (strcmp(name, "ggml_backend_cuda_set_expert_maintain_external") == 0) {
        return (void *) ggml_cuda_set_expert_maintain_external_proc;
    }
    if (strcmp(name, "ggml_backend_cuda_reset_narrow_scans") == 0) {
        return (void *) ggml_cuda_reset_narrow_scans_proc;
    }
#endif
    if (strcmp(name, "ggml_backend_cuda_view_create") == 0) {
        return (void *) ggml_backend_cuda_view_create;
    }
    if (strcmp(name, "ggml_backend_cuda_finish_sync") == 0) {
        return (void *) ggml_backend_cuda_finish_sync;
    }
    if (strcmp(name, "ggml_backend_cuda_finish_async") == 0) {
        return (void *) ggml_backend_cuda_finish_async;
    }
    if (strcmp(name, "ggml_backend_cuda_sync_device") == 0) {
        return (void *) ggml_backend_cuda_sync_device;
    }
    if (strcmp(name, "ggml_backend_cuda_convert_layout") == 0) {
        return (void *) ggml_backend_cuda_convert_layout;
    }
    if (strcmp(name, "ggml_backend_cuda_activate_view") == 0) {
        return (void *) ggml_backend_cuda_activate_view;
    }
    if (strcmp(name, "ggml_backend_cuda_register_weights") == 0) {
        return (void *) ggml_backend_cuda_register_weights;
    }
    if (strcmp(name, "ggml_backend_cuda_is_storage") == 0) {
        return (void *) ggml_backend_cuda_is_storage;
    }
    if (strcmp(name, "ggml_backend_cuda_weights_packed") == 0) {
        return (void *) ggml_backend_cuda_weights_packed;
    }
    if (strcmp(name, "ggml_backend_cuda_view_create_single") == 0) {
        return (void *) ggml_backend_cuda_view_create_single;
    }
    if (strcmp(name, "ggml_backend_cuda_read_entry") == 0) {
        return (void *) ggml_backend_cuda_read_entry;
    }
    if (strcmp(name, "ggml_backend_cuda_apply_layout") == 0) {
        return (void *) ggml_backend_cuda_apply_layout;
    }
    if (strcmp(name, "ggml_backend_cuda_prepare_layout") == 0) {
        return (void *) ggml_backend_cuda_prepare_layout;
    }
    if (strcmp(name, "ggml_backend_cuda_run_layout") == 0) {
        return (void *) ggml_backend_cuda_run_layout;
    }
    if (strcmp(name, "ggml_backend_cuda_release_layout") == 0) {
        return (void *) ggml_backend_cuda_release_layout;
    }
    if (strcmp(name, "ggml_backend_cuda_set_scratch") == 0) {
        return (void *) ggml_backend_cuda_set_scratch;
    }
    if (strcmp(name, "ggml_backend_cuda_unpack_weights") == 0) {
        return (void *) ggml_backend_cuda_unpack_weights;
    }
    if (strcmp(name, "ggml_backend_cuda_pack_weights") == 0) {
        return (void *) ggml_backend_cuda_pack_weights;
    }
    if (strcmp(name, "ggml_backend_cuda_direct_peer_score") == 0) {
        return reinterpret_cast<void *>(ggml_backend_cuda_direct_peer_score);
    }

    GGML_UNUSED(reg);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (strcmp(name, "ggml_cuda_ple_create") == 0) { return reinterpret_cast<void *>(ggml_cuda_ple_create); }
    if (strcmp(name, "ggml_cuda_ple_retired") == 0) { return reinterpret_cast<void *>(ggml_cuda_ple_retired); }
    if (strcmp(name, "ggml_cuda_ple_begin") == 0) { return reinterpret_cast<void *>(ggml_cuda_ple_begin); }
    if (strcmp(name, "ggml_cuda_ple_publish") == 0) { return reinterpret_cast<void *>(ggml_cuda_ple_publish); }
    if (strcmp(name, "ggml_cuda_ple_release") == 0) { return reinterpret_cast<void *>(ggml_cuda_ple_release); }
#endif

    if (strcmp(name, "ggml_cuda_gdn_replay_row") == 0) {
        return (void *) ggml_cuda_gdn_replay_row;
    }

    if (ggml_cuda_routing_trace_enabled()) {
        if (strcmp(name, "ggml_backend_capture_begin")  == 0 ||
            strcmp(name, "ggml_backend_capture_end")    == 0 ||
            strcmp(name, "ggml_backend_capture_update") == 0 ||
            strcmp(name, "ggml_backend_capture_launch") == 0 ||
            strcmp(name, "ggml_backend_capture_free")   == 0 ||
            strcmp(name, "ggml_backend_comm_allreduce_rank_capturable") == 0) {
            return nullptr;
        }
    }

    if (strcmp(name, "ggml_q8_extract_rows") == 0) { return (void *) ggml_cuda_q8_skinny_extract_rows; }
    if (strcmp(name, "ggml_q8_is_repacked") == 0) { return (void *) ggml_cuda_q8_skinny_is_repacked; }
    if (strcmp(name, "ggml_backend_cuda_pipeline_peer_transfer") == 0) {
        return (void *) ggml_backend_cuda_pipeline_peer_transfer;
    }
    if (strcmp(name, "ggml_backend_cuda_graph_optimize_fusion_deps") == 0) {
        return (void *)ggml_cuda_graph_optimize_fusion_deps;
    }
    if (strcmp(name, "ggml_backend_dev_get_extra_bufts") == 0) {
        return (void *)ggml_backend_cuda_device_get_extra_bufts;
    }
    if (strcmp(name, "ggml_backend_buft_is_device_mapped") == 0) {
        return (void *)ggml_backend_buft_is_cuda_mapped_or_expert;
    }
    if (strcmp(name, "ggml_backend_buft_is_device_expert") == 0) {
        return (void *)ggml_backend_buft_is_cuda_expert;
    }
    if (strcmp(name, "ggml_backend_buft_is_device_mapped_weights") == 0) {
        return (void *)ggml_backend_buft_is_cuda_mapped_weights;
    }
    if (strcmp(name, "ggml_backend_cuda_dev_mapped_weights_buft") == 0) {
        return (void *)ggml_backend_cuda_dev_mapped_weights_buft;
    }

    if (strcmp(name, "ggml_backend_dev_mapped_weights_buft") == 0) {
        return (void *)ggml_backend_cuda_dev_mapped_weights_buft;
    }
    if (strcmp(name, "ggml_backend_cuda_expert_set_slot_limit") == 0) {
        return (void *)ggml_cuda_expert_set_slot_limit;
    }
    if (strcmp(name, "ggml_backend_cuda_expert_reset_streams") == 0) {
        return (void *)ggml_cuda_expert_reset_streams;
    }
    if (strcmp(name, "ggml_backend_cuda_expert_last_stage_hits") == 0) {
        return (void *)ggml_cuda_expert_last_stage_hits;
    }
    if (strcmp(name, "ggml_backend_cuda_expert_stage_counters") == 0) {
        return (void *)ggml_cuda_expert_stage_counters;
    }
    if (strcmp(name, "ggml_backend_cuda_expert_set_budget") == 0) {
        return (void *)ggml_cuda_expert_set_budget;
    }
    if (strcmp(name, "ggml_first_entry") == 0) {
        return (void *)ggml_first_entry;
    }
    if (strcmp(name, "ggml_cuda_reserve_arm") == 0) {
        return (void *)ggml_cuda_reserve_arm;
    }
    if (strcmp(name, "ggml_cuda_reserve_disarm") == 0) {
        return (void *)ggml_cuda_reserve_disarm;
    }
    if (strcmp(name, "ggml_backend_cuda_expert_set_tensor_base") == 0) {
        return (void *)ggml_cuda_expert_set_tensor_base;
    }
    if (strcmp(name, "ggml_backend_cuda_expert_record_plan") == 0) {
        return (void *)ggml_cuda_expert_record_plan;
    }
    if (strcmp(name, "ggml_backend_cuda_expert_get_allocation") == 0) {
        return (void *)ggml_backend_cuda_expert_get_allocation;
    }
    if (strcmp(name, "ggml_backend_cuda_expert_get_host_peak") == 0) {
        return (void *)ggml_backend_cuda_expert_get_host_peak;
    }
    if (strcmp(name, "ggml_backend_cuda_expert_reset_allocation") == 0) {
        return (void *)ggml_cuda_expert_reset_allocation;
    }
    if (strcmp(name, "ggml_backend_cuda_expert_device_ready") == 0) {
        return (void *)ggml_backend_cuda_expert_device_ready;
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (strcmp(name, "ggml_backend_cuda_expert_prepare_ctx") == 0) {
        return (void *)ggml_cuda_expert_prepare_ctx;
    }
    if (strcmp(name, "ggml_backend_cuda_expert_activate_ctx") == 0) {
        return (void *)ggml_cuda_expert_activate_ctx;
    }
    if (strcmp(name, "ggml_backend_cuda_expert_discard_prepared") == 0) {
        return (void *)ggml_cuda_expert_discard_prepared;
    }
#endif
    if (strcmp(name, "ggml_backend_cuda_expert_plan") == 0) {
        return (void *)ggml_cuda_expert_plan;
    }
    if (strcmp(name, "ggml_backend_cuda_expert_check_host_nodes") == 0) {
        return (void *)ggml_backend_cuda_expert_check_host_nodes;
    }
    if (strcmp(name, "ggml_backend_cuda_host_nodes_fit_query") == 0) {
        return (void *)ggml_backend_cuda_host_nodes_fit_query;
    }
    if (strcmp(name, "ggml_backend_cuda_host_resident_pools") == 0) {
        return (void *)ggml_backend_cuda_host_resident_pools;
    }
    if (strcmp(name, "ggml_backend_expert_store_model_loaded") == 0) {
        return (void *)ggml_backend_cuda_expert_verify_all;
    }
    if (strcmp(name, "ggml_backend_expert_store_mark_tensor") == 0) {
        return (void *) ggml_cuda_expert_mark_tensor;
    }
    if (strcmp(name, "ggml_backend_cuda_expert_swap_test") == 0) {
        return (void *) ggml_cuda_expert_swap_test;
    }
    if (strcmp(name, "ggml_backend_cuda_expert_spare_slots") == 0) {
        return (void *) ggml_cuda_expert_spare_slots;
    }
    if (strcmp(name, "ggml_backend_cuda_expert_counts_read") == 0) {
        return (void *) ggml_cuda_expert_counts_read_proc;
    }
    if (strcmp(name, "ggml_backend_cuda_expert_maintain") == 0) {
        return (void *) ggml_cuda_expert_maintain_proc;
    }
    if (strcmp(name, "ggml_backend_cuda_expert_maintain_external") == 0) {
        return (void *) ggml_cuda_expert_maintain_external_proc;
    }
    if (strcmp(name, "ggml_backend_cuda_expert_residency") == 0) {
        return (void *) ggml_cuda_expert_residency_proc;
    }
    if (strcmp(name, "ggml_backend_dev_supports_bf16") == 0) {
        return (void *)ggml_backend_cuda_device_supports_bf16;
    }
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_cuda_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_cuda_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_memory_reset") == 0) {
        return (void *)ggml_backend_cuda_comm_memory_reset;
    }
    if (strcmp(name, "ggml_backend_comm_memory") == 0) {
        return (void *)ggml_backend_cuda_comm_memory;
    }
    if (strcmp(name, "ggml_backend_comm_connect") == 0) {
        return (void *)ggml_backend_cuda_comm_connect;
    }
    if (strcmp(name, "ggml_backend_comm_ar_pair_can") == 0) {
        return (void *)ggml_backend_cuda_comm_ar_pair_can;
    }
    if (strcmp(name, "ggml_backend_comm_ar_pair_rank") == 0) {
        return (void *)ggml_backend_cuda_comm_ar_pair_rank;
    }
    if (strcmp(name, "ggml_backend_dev_direct_link") == 0) {
        return (void *)ggml_backend_cuda_dev_direct_link;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_tensor;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor_exact") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_tensor_exact;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_rank_can") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_rank_can;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_rank") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_rank;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_rank_capturable") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_rank_capturable;
    }
    if (strcmp(name, "ggml_backend_comm_reduce_scatter_rank_can") == 0) {
        return (void *)ggml_backend_cuda_comm_reduce_scatter_rank_can;
    }
    if (strcmp(name, "ggml_backend_comm_reduce_scatter_rank") == 0) {
        return (void *)ggml_backend_cuda_comm_reduce_scatter_rank;
    }
    if (strcmp(name, "ggml_backend_comm_allgather_rank_can") == 0) {
        return (void *)ggml_backend_cuda_comm_allgather_rank_can;
    }
    if (strcmp(name, "ggml_backend_comm_allgather_rank") == 0) {
        return (void *)ggml_backend_cuda_comm_allgather_rank;
    }
    if (strcmp(name, "ggml_backend_comm_allgather_rank_available") == 0) {
        return (void *)ggml_backend_cuda_comm_allgather_rank_available;
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (strcmp(name, "ggml_backend_cuda_set_assist") == 0) {
        return (void *)ggml_backend_cuda_set_assist;
    }
    if (strcmp(name, "ggml_backend_cuda_assist_run") == 0) {
        return (void *)ggml_backend_cuda_assist_run;
    }
    if (strcmp(name, "ggml_backend_cuda_assist_workspace_size") == 0) {
        return (void *)ggml_backend_cuda_assist_workspace_size;
    }
    if (strcmp(name, "ggml_backend_cuda_assist_scratch_layout") == 0) {
        return (void *)ggml_backend_cuda_assist_scratch_layout;
    }
    if (strcmp(name, "ggml_backend_cuda_get_device_ordinal") == 0) {
        return (void *)ggml_backend_cuda_get_device_ordinal;
    }
#endif  
    if (strcmp(name, "ggml_cuda_graph_uses_disk") == 0) return (void *)ggml_cuda_graph_uses_disk;
    if (strcmp(name, "ggml_backend_capture_begin") == 0) {
        return (void *)ggml_backend_cuda_capture_begin;
    }
    if (strcmp(name, "ggml_backend_capture_end") == 0) {
        return (void *)ggml_backend_cuda_capture_end;
    }
    if (strcmp(name, "ggml_backend_capture_update") == 0) {
        return (void *)ggml_backend_cuda_capture_update;
    }
    if (strcmp(name, "ggml_backend_capture_launch") == 0) {
        return (void *)ggml_backend_cuda_capture_launch;
    }
    if (strcmp(name, "ggml_backend_capture_free") == 0) {
        return (void *)ggml_backend_cuda_capture_free;
    }
    if (strcmp(name, "ggml_backend_graph_prefill_sized") == 0) {
        return (void *)ggml_backend_cuda_graph_prefill_sized;
    }
    if (strcmp(name, "ggml_backend_set_graph_uncached") == 0) {
        return (void *)ggml_backend_cuda_set_graph_uncached;
    }
    if (strcmp(name, "ggml_backend_register_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_register_host_buffer;
    }
    if (strcmp(name, "ggml_backend_unregister_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_unregister_host_buffer;
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cuda_get_features;
    }
    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_cuda_reg_interface = {
    /* .get_name          = */ ggml_backend_cuda_reg_get_name,
    /* .get_device_count  = */ ggml_backend_cuda_reg_get_device_count,
    /* .get_device        = */ ggml_backend_cuda_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_cuda_reg_get_proc_address,
};

// backend registry
ggml_backend_reg_t ggml_backend_cuda_reg() {
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            ggml_backend_cuda_reg_context * ctx = new ggml_backend_cuda_reg_context;
            const int min_batch_size = ggml_cuda_op_offload_min_batch();

            const ggml_cuda_device_info & info = ggml_cuda_info();
            const bool virtual_devices = info.device_count > info.physical_device_count;

            for (int i = 0; i < info.device_count; i++) {
                const int physical_id = info.devices[i].physical_device;

                ggml_backend_cuda_device_context * dev_ctx = new ggml_backend_cuda_device_context;
                dev_ctx->device = i;
                dev_ctx->name = GGML_CUDA_NAME + std::to_string(i);
                dev_ctx->description = ggml_cuda_device_description(i);

                char pci_bus_id[32] = {};
                CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), physical_id));
                dev_ctx->pci_bus_id = pci_bus_id;
                if (virtual_devices) {
                    // make the pci bus id unique for virtual devices
                    dev_ctx->pci_bus_id += "-v" + std::to_string(i);
                }
                for (char & c : dev_ctx->pci_bus_id) {
                    c = std::tolower(c);
                }
                dev_ctx->op_offload_min_batch_size = min_batch_size;

                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface   = */ ggml_backend_cuda_device_interface,
                    /* .reg     = */ &reg,
                    /* .context = */ dev_ctx
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_cuda_reg_interface,
                /* .context     = */ ctx
            };
        }

        initialized = true;
    }

    return &reg;
}

ggml_backend_t ggml_backend_cuda_init(int device) {
    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        GGML_LOG_ERROR("%s: invalid device %d\n", __func__, device);
        return nullptr;
    }

    ggml_backend_cuda_context * ctx = new ggml_backend_cuda_context(device);
    if (ctx == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate context\n", __func__);
        return nullptr;
    }

    if (ggml_cuda_info().devices[device].cc == GGML_CUDA_CC_VOLTA) {
        const size_t bytes = sizeof(unsigned int) * GGML_CUDA_MAX_STREAMS * GGML_CUDA_MAX_SPLIT_TILES;
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaMalloc((void **) &ctx->tile_counters, bytes));
        CUDA_CHECK(cudaMemset(ctx->tile_counters, 0, bytes));
    }

    ggml_backend_t cuda_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_cuda_guid(),
        /* .iface   = */ ggml_backend_cuda_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        /* .context = */ ctx,
    };

    return cuda_backend;
}

GGML_BACKEND_DL_IMPL(ggml_backend_cuda_reg)
