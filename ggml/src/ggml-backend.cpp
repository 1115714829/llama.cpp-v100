// Note: porting this file to C++ is a work in progress

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-backend-sched.h"
#include "ggml-alloc.h"
#include "ggml-impl.h"

#include <assert.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef __APPLE__
#include <sys/types.h>
#include <sys/sysctl.h>
#endif

// backend buffer type

const char * ggml_backend_buft_name(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->iface.get_name(buft);
}

ggml_backend_buffer_t ggml_backend_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    GGML_ASSERT(buft);
    if (size == 0) {
        // return a dummy buffer for zero-sized allocations
        return ggml_backend_buffer_init(buft, {}, NULL, 0);
    }
    return buft->iface.alloc_buffer(buft, size);
}

// shared planning logic for allocating a list of tensors into one or more buffers of the given type
struct ggml_backend_buft_alloc_buffer_n_plan_item {
    size_t size;  // total bytes for this buffer
    int    first; // first tensor index (inclusive)
    int    last;  // last tensor index (exclusive)
};

using ggml_backend_buft_alloc_buffer_n_plan_t = std::vector<ggml_backend_buft_alloc_buffer_n_plan_item>;

static ggml_backend_buft_alloc_buffer_n_plan_t ggml_backend_buft_alloc_buffer_n_plan(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    ggml_backend_buft_alloc_buffer_n_plan_t plan;

    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    const size_t max_size  = ggml_backend_buft_get_max_size(buft);

    size_t cur_buf_size = 0;
    int    first        = 0;

    for (int i = 0; i < n_tensors; i++) {
        size_t this_size = 0;
        struct ggml_tensor * t = tensors[i];
        if (t->data == NULL && t->view_src == NULL) {
            this_size = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), alignment);
        }

        // flush the current buffer if adding this tensor would exceed max_size
        if (cur_buf_size > 0 && (cur_buf_size + this_size) > max_size) {
            plan.push_back({ cur_buf_size, first, i });
            cur_buf_size = this_size;
            first        = i;
        } else {
            cur_buf_size += this_size;
        }
    }

    if (cur_buf_size > 0) {
        plan.push_back({ cur_buf_size, first, n_tensors });
    }

    return plan;
}

static thread_local ggml_common_block rebind_allocator = nullptr;
static thread_local void * allocator_user = nullptr;
static thread_local bool rebind_descriptor_only = false;

bool ggml_normal_item(void) { return rebind_allocator != nullptr; }
bool ggml_outer_cell(void) { return rebind_descriptor_only; }
void ggml_current_group(bool enabled) { rebind_descriptor_only = enabled; }

void ggml_backend_set_allocator(ggml_common_block fn, void * user) {
    GGML_ASSERT(!fn || !rebind_allocator);
    rebind_allocator = fn;
    allocator_user = fn ? user : nullptr;
}

bool ggml_core_column(ggml_backend_buffer_type_t type, size_t size, ggml_backend_buffer_t * out) {
    return rebind_allocator && rebind_allocator(allocator_user, type, size, out, false);
}

bool ggml_open_field(ggml_backend_buffer_type_t type, size_t size, ggml_backend_buffer_t * out) {
    return rebind_allocator && rebind_allocator(allocator_user, type, size, out, true);
}

// default implementation of alloc_buffer_n
// allocates tensors from a list into one or more buffers of the given type
static ggml_backend_buffer_t ggml_backend_buft_alloc_buffer_n_default(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    const ggml_backend_buft_alloc_buffer_n_plan_t plan = ggml_backend_buft_alloc_buffer_n_plan(buft, tensors, n_tensors);

    std::vector<ggml_backend_buffer_t> buffers;
    buffers.reserve(plan.size());

    for (const ggml_backend_buft_alloc_buffer_n_plan_item & item : plan) {
        ggml_backend_buffer_t buffer = nullptr;
        if (!ggml_core_column(buft, item.size, &buffer)) {
            buffer = ggml_backend_buft_alloc_buffer(buft, item.size);
        }
        if (buffer == NULL) {
            GGML_LOG_ERROR("%s: failed to allocate %s buffer of size %zu\n", __func__, ggml_backend_buft_name(buft), item.size);
            for (ggml_backend_buffer_t b : buffers) {
                ggml_backend_buffer_free(b);
            }
            return NULL;
        }

        struct ggml_tallocr tallocr = ggml_tallocr_new(buffer);

        // allocate tensors in the current buffer
        struct ggml_tensor * t_failed = NULL;
        for (int j = item.first; j < item.last; j++) {
            struct ggml_tensor * t = tensors[j];
            if (t->data == NULL) {
                if (t->view_src == NULL) {
                    if (ggml_tallocr_alloc(&tallocr, t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                } else if (t->buffer == NULL) {
                    if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                }
            } else {
                if (t->view_src != NULL && t->buffer == NULL) {
                    // view of a pre-allocated tensor
                    if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                }
            }
        }
        if (t_failed != NULL) {
            GGML_LOG_ERROR("%s: failed to initialize tensor %s\n", __func__, t_failed->name);
            for (ggml_backend_buffer_t b : buffers) {
                ggml_backend_buffer_free(b);
            }
            ggml_backend_buffer_free(buffer);
            return NULL;
        }

#ifdef GGML_T204_LAYOUT_DIAGNOSTIC
        for (int j = item.first; j < item.last; ++j) {
            const ggml_tensor * t = tensors[j];
            if (t->buffer != buffer || t->view_src || !t->data) {
                continue;
            }
            GGML_LOG_INFO("T204_ALLOC\t%s\t%s\t%p\t%zu\t%zu\t%zu\t%d\n", ggml_backend_buft_name(buft),
                    t->name, (void *) buffer, size_t((uintptr_t) t->data - (uintptr_t) ggml_backend_buffer_get_base(buffer)),
                    ggml_nbytes(t), item.size, int(t->type));
            GGML_LOG_INFO("T204_SHAPE\t%s\t%s\t%p\t%zu\t%lld\t%lld\t%lld\t%lld\t%zu\t%zu\t%zu\t%zu\n",
                    ggml_backend_buft_name(buft), t->name, (void *) buffer,
                    size_t((uintptr_t) t->data - (uintptr_t) ggml_backend_buffer_get_base(buffer)),
                    (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3],
                    t->nb[0], t->nb[1], t->nb[2], t->nb[3]);
        }
#endif
        buffers.push_back(buffer);
    }

    if (buffers.empty()) {
        return NULL;
    }

    if (buffers.size() == 1) {
        return buffers[0];
    }

    return ggml_backend_multi_buffer_alloc_buffer(buffers.data(), buffers.size());
}

// default implementation of get_alloc_size_n
// returns the total size that alloc_buffer_n_default would allocate for the given tensors
static size_t ggml_backend_buft_get_alloc_size_n_default(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    const ggml_backend_buft_alloc_buffer_n_plan_t plan = ggml_backend_buft_alloc_buffer_n_plan(buft, tensors, n_tensors);

    size_t total = 0;
    for (const ggml_backend_buft_alloc_buffer_n_plan_item & item : plan) {
        total += item.size;
    }
    return total;
}

namespace ggml_rebind {

bool append_dense_slice(std::vector<span> & out, size_t tensor, size_t rank,
        size_t physical, size_t block_bytes, const size_t (&shape)[4],
        const size_t (&origin)[4], const size_t (&extent)[4]) {
    constexpr size_t max = size_t(-1);
    if (!block_bytes) return false;
    size_t full = block_bytes, count = block_bytes;
    for (size_t i = 0; i < 4; ++i) {
        if (!extent[i] || origin[i] > shape[i] || extent[i] > shape[i] - origin[i] ||
                full > max / shape[i] || count > max / extent[i]) return false;
        full *= shape[i];
        count *= extent[i];
    }
    if (physical > max - count) return false;
    const auto row = block_bytes * extent[0];
    std::vector<span> packed;
    for (size_t z = 0; z < extent[3]; ++z) {
        for (size_t y = 0; y < extent[2]; ++y) {
            for (size_t x = 0; x < extent[1]; ++x) {
                const auto logical = block_bytes * (origin[0] + shape[0] * (origin[1] + x +
                        shape[1] * (origin[2] + y + shape[2] * (origin[3] + z))));
                if (!packed.empty() && packed.back().logical + packed.back().bytes == logical) {
                    packed.back().bytes += row;
                } else {
                    packed.push_back({tensor, logical, row, rank, physical});
                }
                physical += row;
            }
        }
    }
    out.insert(out.end(), packed.begin(), packed.end());
    return true;
}

}

ggml_backend_buffer_t ggml_backend_buft_alloc_buffer_n(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    GGML_ASSERT(buft);
    if (buft->iface.alloc_buffer_n) {
        return buft->iface.alloc_buffer_n(buft, tensors, n_tensors);
    }
    return ggml_backend_buft_alloc_buffer_n_default(buft, tensors, n_tensors);
}

namespace ggml_rebind {

bool ggml_dec_ref(std::vector<std::map<size_t, std::pair<size_t, size_t>>> & open_slot, size_t orank, size_t lo, size_t hi, size_t dec, std::vector<std::pair<size_t, size_t>> & freed) {
        auto & m = open_slot[orank];
        auto it = m.lower_bound(lo);
        if (it != m.begin() && std::prev(it)->second.first > lo) --it;
        size_t covered = 0;
        while (it != m.end() && it->first < hi) {
            const size_t a = it->first;
            const size_t b = it->second.first;
            const size_t c = it->second.second;
            it = m.erase(it);
            if (a < lo) m.emplace(a, std::make_pair(lo, c));
            const size_t ml = std::max(a, lo);
            const size_t mh = std::min(b, hi);
            if (c < dec) return false;
            covered += (mh - ml);
            if (c > dec) m.emplace(ml, std::make_pair(mh, c - dec));
            else freed.emplace_back(ml, mh);
            if (b > hi) m.emplace(hi, std::make_pair(b, c));
        }
        return covered == (hi - lo);
    }

void ggml_spare_section(std::vector<std::map<size_t, inner_view>> & open_column, size_t orank, size_t olo, size_t ohi, std::vector<last_page> & out_ext) {
        auto & m = open_column[orank];
        auto it = m.lower_bound(olo);
        if (it != m.begin() && std::prev(it)->second.end > olo) --it;
        while (it != m.end() && it->first < ohi) {
            const size_t a = it->first;
            const inner_view v = it->second;
            it = m.erase(it);
            if (a < olo) m.emplace(a, inner_view{olo, v.prank, v.poff, v.pscr});
            const size_t ml = std::max(a, olo);
            const size_t mh = std::min(v.end, ohi);
            out_ext.push_back({ml, mh, v.prank, v.poff + (ml - a), v.pscr});
            if (v.end > ohi) m.emplace(ohi, inner_view{v.end, v.prank, v.poff + (ohi - a), v.pscr});
        }
    }

void ggml_first_unit(std::vector<std::map<size_t, outer_range>> & mixed_section, size_t space, size_t plo, size_t phi, std::vector<saved_item> & out_ext) {
        auto & m = mixed_section[space];
        auto it = m.lower_bound(plo);
        if (it != m.begin() && std::prev(it)->second.end > plo) --it;
        while (it != m.end() && it->first < phi) {
            const size_t a = it->first;
            const outer_range v = it->second;
            it = m.erase(it);
            if (a < plo) m.emplace(a, outer_range{plo, v.orank, v.ooff});
            const size_t ml = std::max(a, plo);
            const size_t mh = std::min(v.end, phi);
            out_ext.push_back({ml, mh, v.orank, v.ooff + (ml - a)});
            if (v.end > phi) m.emplace(phi, outer_range{v.end, v.orank, v.ooff + (phi - a)});
        }
    }

void ggml_spare_node(std::vector<std::map<size_t, inner_view>> & open_column, std::vector<std::map<size_t, outer_range>> & mixed_section, size_t orank, size_t olo, size_t ohi, size_t pr, size_t po, bool ps) {
        const size_t len = ohi - olo;

        auto & om = open_column[orank];
        size_t o_start = olo, o_end = ohi, p_start = po;
        auto oit = om.lower_bound(o_start);
        if (oit != om.begin()) {
            auto prev = std::prev(oit);
            if (prev->second.end == o_start && prev->second.prank == pr && prev->second.pscr == ps &&
                    prev->second.poff + (prev->second.end - prev->first) == p_start) {
                o_start = prev->first;
                p_start = prev->second.poff;
                om.erase(prev);
            }
        }
        if (oit != om.end() && oit->first == o_end && oit->second.prank == pr && oit->second.pscr == ps &&
                p_start + (o_end - o_start) == oit->second.poff) {
            o_end = oit->second.end;
            om.erase(oit);
        }
        om.emplace(o_start, inner_view{o_end, pr, p_start, ps});

        auto & pm = mixed_section[2 * pr + (ps ? 1 : 0)];
        size_t p_lo = po, p_hi = po + len, o_lo = olo;
        auto pit = pm.lower_bound(p_lo);
        if (pit != pm.begin()) {
            auto prev = std::prev(pit);
            if (prev->second.end == p_lo && prev->second.orank == orank &&
                    prev->second.ooff + (prev->second.end - prev->first) == o_lo) {
                p_lo = prev->first;
                o_lo = prev->second.ooff;
                pm.erase(prev);
            }
        }
        if (pit != pm.end() && pit->first == p_hi && pit->second.orank == orank &&
                o_lo + (p_hi - p_lo) == pit->second.ooff) {
            p_hi = pit->second.end;
            pm.erase(pit);
        }
        pm.emplace(p_lo, outer_range{p_hi, orank, o_lo});
    }
}

size_t ggml_backend_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->iface.get_alignment(buft);
}

size_t ggml_backend_buft_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    // get_max_size is optional, defaults to SIZE_MAX
    if (buft->iface.get_max_size) {
        return buft->iface.get_max_size(buft);
    }
    return SIZE_MAX;
}

size_t ggml_backend_buft_get_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor) {
    GGML_ASSERT(buft);
    // get_alloc_size is optional, defaults to ggml_nbytes
    if (buft->iface.get_alloc_size) {
        size_t size = buft->iface.get_alloc_size(buft, tensor);
        assert(size >= ggml_nbytes(tensor));

        // [TAG_ALLOC_SIZE_EXPAND]
        // if you hit this assert, update ggml_backend_op_alloc_size_may_expand() accordingly
        GGML_ASSERT(size <= ggml_nbytes(tensor) ||
                    ggml_op_is_empty(tensor->op) ||
                    ggml_is_quantized(tensor->type) || // [TAG_ALLOC_SIZE_EXPAND]
                    ggml_op_alloc_size_may_expand(tensor->op));

        return size;
    }
    return ggml_nbytes(tensor);
}

size_t ggml_backend_buft_get_alloc_size_n(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    GGML_ASSERT(buft);
    if (buft->iface.get_alloc_size_n) {
        return buft->iface.get_alloc_size_n(buft, tensors, n_tensors);
    }
    return ggml_backend_buft_get_alloc_size_n_default(buft, tensors, n_tensors);
}

bool ggml_backend_buft_is_host(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    if (buft->iface.is_host) {
        return buft->iface.is_host(buft);
    }
    return false;
}

ggml_backend_dev_t ggml_backend_buft_get_device(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->device;
}

// backend buffer

ggml_backend_buffer_t ggml_backend_buffer_init(
               ggml_backend_buffer_type_t buft,
        struct ggml_backend_buffer_i      iface,
               void *                     context,
               size_t                     size) {
    ggml_backend_buffer_t buffer = new ggml_backend_buffer {
        /* .interface = */ iface,
        /* .buft      = */ buft,
        /* .context   = */ context,
        /* .size      = */ size,
        /* .usage     = */ GGML_BACKEND_BUFFER_USAGE_ANY
    };

    return buffer;
}

const char * ggml_backend_buffer_name(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_name(ggml_backend_buffer_get_type(buffer));
}

void ggml_backend_buffer_free(ggml_backend_buffer_t buffer) {
    if (buffer == NULL) {
        return;
    }

    if (buffer->iface.free_buffer != NULL) {
        buffer->iface.free_buffer(buffer);
    }
    delete buffer;
}

size_t ggml_backend_buffer_get_size(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->size;
}

void * ggml_backend_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    // get_base is optional if the buffer is zero-sized
    if (!ggml_backend_buffer_is_meta(buffer) && buffer->size == 0) {
        return NULL;
    }

    // FIXME JG: a multi_buffer has a non-zero size, according to the above comment get_base is not optional,
    //     I don't know whether the above comment is correct
    if (!buffer->iface.get_base) {
        return NULL;
    }

    void * base = buffer->iface.get_base(buffer);

    GGML_ASSERT(base != NULL && "backend buffer base cannot be NULL");

    return base;
}

enum ggml_status ggml_backend_buffer_init_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor) {
    GGML_ASSERT(buffer);
    // init_tensor is optional
    if (buffer->iface.init_tensor) {
        return buffer->iface.init_tensor(buffer, tensor);
    }
    return GGML_STATUS_SUCCESS;
}

void ggml_backend_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    // clear is optional if the buffer is zero-sized
    if (buffer->size == 0) {
        return;
    }

    buffer->iface.clear(buffer, value);
}

size_t ggml_backend_buffer_get_alignment(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_get_alignment(ggml_backend_buffer_get_type(buffer));
}

size_t ggml_backend_buffer_get_max_size(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_get_max_size(ggml_backend_buffer_get_type(buffer));
}

size_t ggml_backend_buffer_get_alloc_size(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor) {
    return ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(buffer), tensor);
}

bool ggml_backend_buffer_is_host(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_is_host(ggml_backend_buffer_get_type(buffer));
}

void ggml_backend_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(buffer);
    buffer->usage = usage;

    // FIXME: add a generic callback to the buffer interface
    if (ggml_backend_buffer_is_multi_buffer(buffer)) {
        ggml_backend_multi_buffer_set_usage(buffer, usage);
    } else if (ggml_backend_buffer_is_meta(buffer)) {
        ggml_backend_meta_buffer_set_usage(buffer, usage);
    }
}

enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->usage;
}

ggml_backend_buffer_type_t ggml_backend_buffer_get_type(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->buft;
}

void ggml_backend_buffer_reset(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    if (buffer->iface.reset) {
        buffer->iface.reset(buffer);
    }
}

bool ggml_backend_buffer_copy_tensor(const struct ggml_tensor * src, struct ggml_tensor * dst) {
    ggml_backend_buffer_t dst_buf = dst->view_src ? dst->view_src->buffer : dst->buffer;
    if (dst_buf->iface.cpy_tensor) {
        return dst_buf->iface.cpy_tensor(dst_buf, src, dst);
    }
    return false;
}

// backend

ggml_guid_t ggml_backend_guid(ggml_backend_t backend) {
    if (backend == NULL) {
        return NULL;
    }
    return backend->guid;
}

const char * ggml_backend_name(ggml_backend_t backend) {
    if (backend == NULL) {
        return "NULL";
    }
    return backend->iface.get_name(backend);
}

void ggml_backend_free(ggml_backend_t backend) {
    if (backend == NULL) {
        return;
    }

    backend->iface.free(backend);
}

ggml_backend_buffer_type_t ggml_backend_get_default_buffer_type(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_buffer_type(backend->device);
}

ggml_backend_buffer_t ggml_backend_alloc_buffer(ggml_backend_t backend, size_t size) {
    return ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend), size);
}

size_t ggml_backend_get_alignment(ggml_backend_t backend) {
    return ggml_backend_buft_get_alignment(ggml_backend_get_default_buffer_type(backend));
}

size_t ggml_backend_get_max_size(ggml_backend_t backend) {
    return ggml_backend_buft_get_max_size(ggml_backend_get_default_buffer_type(backend));
}

void ggml_backend_tensor_set_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    const size_t capacity = ggml_nbytes(tensor);
    if (offset > capacity || size > capacity - offset) {
        GGML_ABORT("async tensor write exceeds capacity: backend=%s tensor=%s op=%s offset=%zu bytes=%zu capacity=%zu shape=[%lld,%lld,%lld,%lld]", ggml_backend_name(backend), tensor->name, ggml_op_name(tensor->op), offset, size, capacity, (long long)tensor->ne[0], (long long)tensor->ne[1], (long long)tensor->ne[2], (long long)tensor->ne[3]);
    }

    if (backend->iface.set_tensor_async == NULL) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_set(tensor, data, offset, size);
    } else {
        backend->iface.set_tensor_async(backend, tensor, data, offset, size);
    }
}

void ggml_backend_tensor_get_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    if (backend->iface.get_tensor_async == NULL) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(tensor, data, offset, size);
    } else {
        backend->iface.get_tensor_async(backend, tensor, data, offset, size);
    }
}

void ggml_backend_tensor_set_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");

    if (n_copies <= 1 || backend->iface.set_tensor_2d_async == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_set_async(backend, tensor, (const char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor write out of bounds");
    backend->iface.set_tensor_2d_async(backend, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_get_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");

    if (n_copies <= 1 || backend->iface.get_tensor_2d_async == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_get_async(backend, tensor, (char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor read out of bounds");
    backend->iface.get_tensor_2d_async(backend, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_set(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    buf->iface.set_tensor(buf, tensor, data, offset, size);
}

void ggml_backend_tensor_get(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    buf->iface.get_tensor(buf, tensor, data, offset, size);
}

void ggml_backend_tensor_set_2d(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (n_copies <= 1 || buf->iface.set_tensor_2d == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_set(tensor, (const char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    buf->iface.set_tensor_2d(buf, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_get_2d(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (n_copies <= 1 || buf->iface.get_tensor_2d == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_get(tensor, (char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    buf->iface.get_tensor_2d(buf, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_memset(struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    if (size == 0) {
        return;
    }

    GGML_ASSERT(buf != NULL && "tensor buffer not set");
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");
    GGML_ASSERT(buf->iface.memset_tensor != NULL && "memset not implemented by backend buffer");

    buf->iface.memset_tensor(buf, tensor, value, offset, size);
}

void ggml_backend_synchronize(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    if (backend->iface.synchronize == NULL) {
        return;
    }

    backend->iface.synchronize(backend);
}

ggml_backend_graph_plan_t ggml_backend_graph_plan_create(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_create != NULL);

    return backend->iface.graph_plan_create(backend, cgraph);
}

void ggml_backend_graph_plan_free(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_free != NULL);

    backend->iface.graph_plan_free(backend, plan);
}

enum ggml_status ggml_backend_graph_plan_compute(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_compute != NULL);

    return backend->iface.graph_plan_compute(backend, plan);
}

enum ggml_status ggml_backend_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    enum ggml_status err = ggml_backend_graph_compute_async(backend, cgraph);
    ggml_backend_synchronize(backend);
    return err;
}

enum ggml_status ggml_backend_graph_compute_async(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(backend);
    return backend->iface.graph_compute(backend, cgraph);
}

bool ggml_backend_supports_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_supports_op(backend->device, op);
}

bool ggml_backend_supports_buft(ggml_backend_t backend, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_supports_buft(backend->device, buft);
}

bool ggml_backend_offload_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_offload_op(backend->device, op);
}

ggml_backend_dev_t ggml_backend_get_device(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    return backend->device;
}

// backend copy

void ggml_backend_tensor_copy(const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_layout(src, dst) && "cannot copy tensors with different layouts");

    if (src == dst) {
        return;
    }

    if (ggml_backend_buffer_is_host(src->buffer)) {
        ggml_backend_tensor_set(dst, src->data, 0, ggml_nbytes(src));
    } else if (ggml_backend_buffer_is_host(dst->buffer)) {
        ggml_backend_tensor_get(src, dst->data, 0, ggml_nbytes(src));
    } else if (!ggml_backend_buffer_copy_tensor(src, dst)) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: warning: slow copy from %s to %s\n", __func__, ggml_backend_buffer_name(src->buffer), ggml_backend_buffer_name(dst->buffer));
#endif // NDEBUG
        size_t nbytes = ggml_nbytes(src);
        void * data = malloc(nbytes);
        ggml_backend_tensor_get(src, data, 0, nbytes);
        ggml_backend_tensor_set(dst, data, 0, nbytes);
        free(data);
    }
}

void ggml_backend_tensor_copy_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_layout(src, dst) && "cannot copy tensors with different layouts");

    if (src == dst) {
        return;
    }

    GGML_ASSERT(backend_dst);
    if (backend_dst->iface.cpy_tensor_async != NULL) {
        if (backend_dst->iface.cpy_tensor_async(backend_src, backend_dst, src, dst)) {
            return;
        }
    }

    if (backend_src && backend_src != backend_dst && ggml_backend_is_meta(backend_src) && ggml_backend_is_meta(backend_dst)) {
        if (ggml_backend_meta_pipeline_mode()) {
            GGML_ABORT("cross-group copy requires a pipeline device layout channel");
        }
    }

    // an async copy would normally happen after all the queued operations on both backends are completed
    // to simulate the same behavior, we need to synchronize both backends first, and do a blocking copy
    ggml_backend_synchronize(backend_src);
    ggml_backend_synchronize(backend_dst);
    ggml_backend_tensor_copy(src, dst);
}

// events

ggml_backend_event_t ggml_backend_event_new(ggml_backend_dev_t device) {
    // null device is allowed for the transition period to the device interface
    if (device == NULL || device->iface.event_new == NULL) {
        return NULL;
    }
    return device->iface.event_new(device);
}

void ggml_backend_event_free(ggml_backend_event_t event) {
    if (event == NULL) {
        return;
    }
    event->device->iface.event_free(event->device, event);
}

void ggml_backend_event_record(ggml_backend_event_t event, ggml_backend_t backend) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.event_record != NULL);

    backend->iface.event_record(backend, event);
}

void ggml_backend_event_synchronize(ggml_backend_event_t event) {
    GGML_ASSERT(event);
    GGML_ASSERT(event->device->iface.event_synchronize);

    event->device->iface.event_synchronize(event->device, event);
}

void ggml_backend_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.event_wait != NULL);

    backend->iface.event_wait(backend, event);
}

static void ggml_backend_graph_optimize(ggml_backend_t backend, struct ggml_cgraph * cgraph, struct ggml_backend_graph_optimize_params * params) {
    GGML_ASSERT(backend);
    if (backend->iface.graph_optimize != NULL) {
        backend->iface.graph_optimize(backend, cgraph, params);
    }
}

// Backend device

const char * ggml_backend_dev_name(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_name(device);
}

const char * ggml_backend_dev_description(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_description(device);
}

void ggml_backend_dev_memory(ggml_backend_dev_t device, size_t * free, size_t * total) {
    GGML_ASSERT(device);
    device->iface.get_memory(device, free, total);
}

enum ggml_backend_dev_type ggml_backend_dev_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_type(device);
}

void ggml_backend_dev_get_props(ggml_backend_dev_t device, struct ggml_backend_dev_props * props) {
    GGML_ASSERT(device);
    memset(props, 0, sizeof(*props));
    device->iface.get_props(device, props);
}

ggml_backend_reg_t ggml_backend_dev_backend_reg(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->reg;
}

bool ggml_backend_dev_direct_link(ggml_backend_dev_t a, ggml_backend_dev_t b) {
    if (a == nullptr || b == nullptr || a == b) {
        return false;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(a);
    if (reg == nullptr || ggml_backend_dev_backend_reg(b) != reg) {
        return false;
    }
    const auto linked = reinterpret_cast<bool (*)(ggml_backend_dev_t, ggml_backend_dev_t)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_direct_link"));
    if (linked == nullptr) {
        return false;
    }
    return linked(a, b);
}

ggml_backend_t ggml_backend_dev_init(ggml_backend_dev_t device, const char * params) {
    GGML_ASSERT(device);
    return device->iface.init_backend(device, params);
}

ggml_backend_buffer_type_t ggml_backend_dev_buffer_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_buffer_type(device);
}

ggml_backend_buffer_type_t ggml_backend_dev_host_buffer_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    if (device->iface.get_host_buffer_type == NULL) {
        return NULL;
    }

    return device->iface.get_host_buffer_type(device);
}

ggml_backend_buffer_t ggml_backend_dev_buffer_from_host_ptr(ggml_backend_dev_t device, void * ptr, size_t size, size_t max_tensor_size) {
    GGML_ASSERT(device);
    return device->iface.buffer_from_host_ptr(device, ptr, size, max_tensor_size);
}

bool ggml_backend_dev_supports_op(ggml_backend_dev_t device, const struct ggml_tensor * op) {
    GGML_ASSERT(device);
    return device->iface.supports_op(device, op);
}

bool ggml_backend_dev_supports_buft(ggml_backend_dev_t device, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(device);
    return device->iface.supports_buft(device, buft);
}

bool ggml_backend_dev_offload_op(ggml_backend_dev_t device, const struct ggml_tensor * op) {
    GGML_ASSERT(device);
    if (device->iface.offload_op != NULL) {
        return device->iface.offload_op(device, op);
    }

    return false;
}

bool ggml_backend_dev_supports_bf16(ggml_backend_dev_t device) {
    GGML_ASSERT(device);

    if (ggml_backend_dev_is_meta(device)) {

        const size_t n_devs = ggml_backend_meta_dev_n_devs(device);
        for (size_t i = 0; i < n_devs; i++) {
            if (!ggml_backend_dev_supports_bf16(ggml_backend_meta_dev_simple_dev(device, i))) {
                return false;
            }
        }

        return true;
    }

    ggml_backend_reg_t reg = device->reg;
    if (reg == NULL || reg->iface.get_proc_address == NULL) {
        return true;
    }

    typedef bool (*ggml_backend_dev_supports_bf16_t)(ggml_backend_dev_t);
    ggml_backend_dev_supports_bf16_t supports_bf16 =
        (ggml_backend_dev_supports_bf16_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_supports_bf16");
    if (supports_bf16 == NULL) {

        return true;
    }

    return supports_bf16(device);
}

// Backend (reg)

const char * ggml_backend_reg_name(ggml_backend_reg_t reg) {
    GGML_ASSERT(reg);
    return reg->iface.get_name(reg);
}

size_t ggml_backend_reg_dev_count(ggml_backend_reg_t reg) {
    GGML_ASSERT(reg);
    return reg->iface.get_device_count(reg);
}

ggml_backend_dev_t ggml_backend_reg_dev_get(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(reg);
    return reg->iface.get_device(reg, index);
}

void * ggml_backend_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_ASSERT(reg);
    if (!reg->iface.get_proc_address) {
        return NULL;
    }
    return reg->iface.get_proc_address(reg, name);
}

// multi-buffer buffer

struct ggml_backend_multi_buffer_context {
    ggml_backend_buffer_t * buffers;
    size_t n_buffers;
};

static void ggml_backend_multi_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_free(ctx->buffers[i]);
    }

    free(ctx->buffers);
    free(ctx);
}

static void ggml_backend_multi_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_clear(ctx->buffers[i], value);
    }
}

static const struct ggml_backend_buffer_i ggml_backend_multi_buffer_i = {
    /* .free_buffer     = */ ggml_backend_multi_buffer_free_buffer,
    /* .get_base        = */ NULL,
    /* .init_tensor     = */ NULL,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ NULL,
    /* .get_tensor      = */ NULL,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ NULL,
    /* .clear           = */ ggml_backend_multi_buffer_clear,
    /* .reset           = */ NULL,
};

ggml_backend_buffer_t ggml_backend_multi_buffer_alloc_buffer(ggml_backend_buffer_t * buffers, size_t n_buffers) {
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) malloc(sizeof(struct ggml_backend_multi_buffer_context));
    ctx->n_buffers = n_buffers;
    ctx->buffers = (ggml_backend_buffer_t *) malloc(n_buffers * sizeof(ggml_backend_buffer_t));

    GGML_ASSERT(ctx->buffers != NULL);

    size_t total_size = 0;
    for (size_t i = 0; i < n_buffers; i++) {
        ctx->buffers[i] = buffers[i];
        total_size += ggml_backend_buffer_get_size(buffers[i]);
    }

    return ggml_backend_buffer_init(buffers[0]->buft, ggml_backend_multi_buffer_i, ctx, total_size);
}

bool ggml_backend_buffer_is_multi_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->iface.free_buffer == ggml_backend_multi_buffer_free_buffer;
}

void ggml_backend_multi_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(buffer);
    GGML_ASSERT(ggml_backend_buffer_is_multi_buffer(buffer));
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_set_usage(ctx->buffers[i], usage);
    }
}

// creates a copy of the tensor with the same memory layout
static struct ggml_tensor * ggml_dup_tensor_layout(struct ggml_context * ctx, const struct ggml_tensor * tensor) {
    struct ggml_tensor * dup = ggml_dup_tensor(ctx, tensor);
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        dup->nb[i] = tensor->nb[i];
    }
    return dup;
}

static bool ggml_is_view_op(enum ggml_op op) {
    return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

// scheduler

static void ggml_backend_sched_split_inputs_grow(struct ggml_backend_sched_split * split) {
    int new_cap = GGML_SCHED_MAX_SPLIT_INPUTS;
    if (split->inputs_capacity > 0) {
        new_cap = 2*split->inputs_capacity;
        GGML_LOG_DEBUG("%s: increasing split inputs capacity from %d to %d\n", __func__, split->inputs_capacity, new_cap);
    }
    auto * pnew = (struct ggml_tensor **) realloc((void *) split->inputs, new_cap * sizeof(struct ggml_tensor *));
    if (pnew == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, new_cap * sizeof(struct ggml_tensor *));
        GGML_ABORT("failed to grow split inputs container");
    }
    split->inputs = pnew;
    auto * cpy_node_new = (int *) realloc((void *) split->inputs_cpy_node, new_cap * sizeof(int));
    auto * stage_new    = (size_t *) realloc((void *) split->inputs_stage_offs, new_cap * sizeof(size_t));
    auto * runs_new     = (struct ggml_backend_sched_upload_run *) realloc((void *) split->runs, new_cap * sizeof(struct ggml_backend_sched_upload_run));
    if (cpy_node_new != NULL) {
        split->inputs_cpy_node = cpy_node_new;
    }
    if (stage_new != NULL) {
        split->inputs_stage_offs = stage_new;
    }
    if (runs_new != NULL) {
        split->runs = runs_new;
    }
    if (cpy_node_new == NULL || stage_new == NULL || runs_new == NULL) {
        GGML_ABORT("failed to grow split inputs container");
    }
    split->inputs_capacity = new_cap;
}

static void ggml_backend_sched_graph_inputs_grow(ggml_backend_sched_t sched) {
    int new_cap = GGML_SCHED_MAX_SPLIT_INPUTS;
    if (sched->graph_inputs_capacity > 0) {
        new_cap = 2*sched->graph_inputs_capacity;
        GGML_LOG_DEBUG("%s: increasing graph inputs capacity from %d to %d\n", __func__, sched->graph_inputs_capacity, new_cap);
    }
    auto * pnew = (struct ggml_tensor **) realloc((void *) sched->graph_inputs, new_cap * sizeof(struct ggml_tensor *));
    if (pnew == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, new_cap * sizeof(struct ggml_tensor *));
        GGML_ABORT("failed to grow graph inputs container");
    }
    sched->graph_inputs = pnew;
    sched->graph_inputs_capacity = new_cap;
}

// returns the priority of the backend, lower id is higher priority
static int ggml_backend_sched_backend_id(ggml_backend_sched_t sched, ggml_backend_t backend) {
    for (int i = 0; i < sched->n_backends; i++) {
        if (sched->backends[i] == backend) {
            return i;
        }
    }
    return -1;
}

static int ggml_backend_sched_backend_from_buffer(ggml_backend_sched_t sched, const struct ggml_tensor * tensor, const struct ggml_tensor * op) {
    ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    if (buffer == NULL) {
        return -1;
    }

    // find highest prio backend that supports the buffer type and the op
    for (int i = 0; i < sched->n_backends; i++) {
        if (ggml_backend_supports_buft(sched->backends[i], buffer->buft) &&
            ggml_backend_supports_op(sched->backends[i], op)) {
            return i;
        }
    }

#ifndef NDEBUG
    GGML_LOG_DEBUG("%s: warning: no backend supports op %s with a weight with buffer type %s used in tensor %s, the weight will need to be copied\n",
        __func__, ggml_op_desc(tensor), ggml_backend_buffer_name(buffer), tensor->name);
#endif

    return -1;
}

#if 0
#define GGML_SCHED_MAX_SPLITS_DEBUG 4096
static char causes[GGML_DEFAULT_GRAPH_SIZE*16 + GGML_SCHED_MAX_SPLITS_DEBUG*GGML_SCHED_MAX_SPLIT_INPUTS][128]; // debug only
#define SET_CAUSE(node, ...) sprintf(causes[hash_id(node)], __VA_ARGS__)
#define GET_CAUSE(node) causes[hash_id(node)]
#else
#define SET_CAUSE(node, ...)
#define GET_CAUSE(node) ""
#endif

// returns the backend that should be used for the node based on the current locations
static int ggml_backend_sched_backend_id_from_cur(ggml_backend_sched_t sched, struct ggml_tensor * tensor) {
    // assign pre-allocated nodes to their backend
    int cur_backend_id = ggml_backend_sched_backend_from_buffer(sched, tensor, tensor);
    if (cur_backend_id != -1) {
        SET_CAUSE(tensor, "1.dst");
        return cur_backend_id;
    }

    // view_src
    if (tensor->view_src != NULL) {
        cur_backend_id = ggml_backend_sched_backend_from_buffer(sched, tensor->view_src, tensor);
        if (cur_backend_id != -1) {
            SET_CAUSE(tensor, "1.vsrc");
            return cur_backend_id;
        }
    }

    if (tensor->buffer || (tensor->view_src && tensor->view_src->buffer)) {
        // since the tensor is pre-allocated, it cannot be moved to another backend
        ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        GGML_ABORT("pre-allocated tensor (%s) in a buffer (%s) that cannot run the operation (%s)", tensor->name, ggml_backend_buffer_name(buffer), ggml_op_name(tensor->op));
    }

    // graph input
    if (tensor->flags & GGML_TENSOR_FLAG_INPUT) {
        cur_backend_id = sched->n_backends - 1; // last backend (assumed CPU)
        SET_CAUSE(tensor, "1.inp");
        return cur_backend_id;
    }

    // operations with weights are preferably run on the same backend as the weights
    // TODO: there are exceptions (see below) - not an ideal solution
    bool allow = true;

    // skip ROPE since the rope freqs tensor is too small to choose a backend based on it
    allow = allow && tensor->op != GGML_OP_ROPE;

    // skip FLASH_ATTN_EXT since the sinks tensor is too small to choose a based based on it
    allow = allow && tensor->op != GGML_OP_FLASH_ATTN_EXT;

    if (allow) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            const struct ggml_tensor * src = tensor->src[i];
            if (src == NULL) {
                continue;
            }
            if (src->buffer != NULL && src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {

                int src_backend_id = ggml_backend_sched_backend_from_buffer(sched, src, tensor);
                // check if a backend with higher prio wants to offload the op
                if (sched->op_offload && src_backend_id == sched->n_backends - 1 && ggml_backend_buffer_is_host(src->buffer)) {
                    for (int b = 0; b < src_backend_id; b++) {
                        if (ggml_backend_supports_op(sched->backends[b], tensor) && ggml_backend_offload_op(sched->backends[b], tensor)) {
                            SET_CAUSE(tensor, "1.off");
                            return b;
                        }
                    }
                }
                SET_CAUSE(tensor, "1.wgt%d", i);
                return src_backend_id;
            }
        }
    }

    return -1;
}

static char * fmt_size(size_t size) {
    static char buffer[128];
    if (size >= 1024*1024) {
        snprintf(buffer, sizeof(buffer), "%zuM", size/1024/1024);
    } else {
        snprintf(buffer, sizeof(buffer), "%zuK", size/1024);
    }
    return buffer;
}

static void ggml_backend_sched_print_assignments(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    int cur_split = 0;
    for (int i = 0; i < graph->n_nodes; i++) {
        if (cur_split < sched->n_splits && i == sched->splits[cur_split].i_start) {
            ggml_backend_t split_backend = sched->backends[sched->splits[cur_split].backend_id];
            GGML_LOG_DEBUG("\n## SPLIT #%d: %s # %d inputs", cur_split, ggml_backend_name(split_backend),
                sched->splits[cur_split].n_inputs);
            for (int j = 0; j < sched->splits[cur_split].n_inputs; j++) {
                if (j == 0) {
                    GGML_LOG_DEBUG(": ");
                }
                GGML_LOG_DEBUG("[%s (%5.5s)] ", sched->splits[cur_split].inputs[j]->name,
                    fmt_size(ggml_nbytes(sched->splits[cur_split].inputs[j])));
            }
            GGML_LOG_DEBUG("\n");
            cur_split++;
        }
        struct ggml_tensor * node = graph->nodes[i];
        if (ggml_is_view_op(node->op)) {
            continue;
        }
        if (sched->debug > 1) {
            ggml_backend_t tensor_backend = ggml_backend_sched_get_tensor_backend(sched, node);
            GGML_LOG_DEBUG("node #%3d (%10.10s): %20.20s (%5.5s) [%5.5s %8.8s] use=%d,c=%d:", i, ggml_op_desc(node), node->name,
                fmt_size(ggml_nbytes(node)), tensor_backend ? ggml_backend_name(tensor_backend) : "NULL", GET_CAUSE(node),
                graph->use_counts[ggml_hash_find(&graph->visited_hash_set, node)], node->flags & GGML_TENSOR_FLAG_COMPUTE ? 1 : 0);
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }
                ggml_backend_t src_backend = ggml_backend_sched_get_tensor_backend(sched, src);
                GGML_LOG_DEBUG(" %20.20s (%5.5s) [%5.5s %8.8s]", src->name,
                    fmt_size(ggml_nbytes(src)), src_backend ? ggml_backend_name(src_backend) : "NULL", GET_CAUSE(src));
            }
            GGML_LOG_DEBUG("\n");
        }
    }
}

static bool ggml_backend_sched_buffer_supported(ggml_backend_sched_t sched, struct ggml_tensor * t, int backend_id) {
    ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    ggml_backend_buffer_type_t buft = NULL;

    if (buf) {
        // the tensor is already allocated
        buft = buf->buft;
    } else {
        // see if the tensor already has a backend assigned, and use the buffer type of that backend
        int tensor_backend_id = tensor_backend_id(t);
        if (tensor_backend_id == -1 && t->view_src) {
            tensor_backend_id = tensor_backend_id(t->view_src);
        }
        if (tensor_backend_id != -1) {
            buft = sched->bufts[tensor_backend_id];
        }
    }

    return buft != NULL && ggml_backend_supports_buft(sched->backends[backend_id], buft);
}

static void ggml_backend_sched_set_if_supported(ggml_backend_sched_t sched, struct ggml_tensor * node, int cur_backend_id, int * node_backend_id) {
    if (ggml_backend_supports_op(sched->backends[cur_backend_id], node)) {
        *node_backend_id = cur_backend_id;
        SET_CAUSE(node, "2.sup");
    }
}

// assigns backends to ops and splits the graph into subgraphs that can be computed on the same backend
void ggml_backend_sched_split_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {

    std::vector<std::pair<int, uint64_t>> uids_prev;
    if (sched->n_stages == 1) {
        uids_prev.reserve(sched->n_splits);
        for (int i = 0; i < sched->n_splits; i++) {
            uids_prev.emplace_back(sched->splits[i].backend_id, sched->splits[i].graph.uid);
        }
    }

    // reset splits
    sched->n_splits = 0;
    sched->n_graph_inputs = 0;
    sched->is_reset = false;

    struct ggml_init_params params = {
        /* .mem_size =   */ sched->context_buffer_size,
        /* .mem_buffer = */ sched->context_buffer,
        /* .no_alloc =   */ true
    };

    ggml_free(sched->ctx);

    sched->ctx = ggml_init(params);
    if (sched->ctx == NULL) {
        GGML_ABORT("%s: failed to initialize context\n", __func__);
    }

    if (sched->n_stages > 1) {
        for (int s = 0; s < sched->n_stages; s++) {
            if (sched->stages[s].context_buffer == sched->context_buffer) {
                sched->stages[s].ctx = sched->ctx;
            }
        }
    }

    graph->uid = ggml_graph_next_uid();

    // pass 1: assign backends to ops with pre-allocated inputs
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        int * leaf_backend_id = &tensor_backend_id(leaf);
        // do not overwrite user assignments
        if (*leaf_backend_id == -1) {
            *leaf_backend_id = ggml_backend_sched_backend_id_from_cur(sched, leaf);
        }
    }

    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int * node_backend_id = &tensor_backend_id(node);
        // do not overwrite user assignments
        if (*node_backend_id == -1) {
            *node_backend_id = ggml_backend_sched_backend_id_from_cur(sched, node);

#if 0
            // src
            if (node->op == GGML_OP_NONE) {
                continue;
            }

            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }
                int * src_backend_id = &tensor_backend_id(src);
                if (*src_backend_id == -1) {
                    *src_backend_id = ggml_backend_sched_backend_id_from_cur(sched, src);
                }
            }
#endif
        }
    }

    // pass 2: expand current backend assignments
    // assign the same backend to adjacent nodes
    // expand gpu backends (i.e. non last prio) up and down, ignoring cpu (the lowest priority backend)
    // thus, cpu will never be used unless weights are on cpu, or there are no gpu ops between cpu ops
    // ops unsupported by the backend being expanded will be left unassigned so that they can be assigned later when the locations of its inputs are known
    // expand gpu down
    {
        int cur_backend_id = -1;
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                if (*node_backend_id == sched->n_backends - 1) {
                    // skip cpu (lowest prio backend)
                    cur_backend_id = -1;
                } else {
                    cur_backend_id = *node_backend_id;
                }
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand gpu up
    {
        int cur_backend_id = -1;
        for (int i = graph->n_nodes - 1; i >= 0; i--) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                if (*node_backend_id == sched->n_backends - 1) {
                    // skip cpu (lowest prio backend)
                    cur_backend_id = -1;
                } else {
                    cur_backend_id = *node_backend_id;
                }
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand rest down
    {
        int cur_backend_id = -1;
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                cur_backend_id = *node_backend_id;
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand rest up
    {
        int cur_backend_id = -1;
        for (int i = graph->n_nodes - 1; i >= 0; i--) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                cur_backend_id = *node_backend_id;
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }

    // pass 3: upgrade nodes to higher prio backends with compatible buffer types
    // if the tensor is already in the same buffer type (*) as another higher priority backend, we should move it there
    // however, we also need to verify that the sources are in compatible buffer types
    // (*) the actual requirement is more relaxed, the buffer type of the backend should be supported by all the users of this tensor further down the graph
    // however, this is slow to verify, so we have a more strict requirement that the buffer type is the same
    // this is not uncommon since multiple backends can use host memory, with the same buffer type (eg. BLAS and CPU)
    // additionally, set remaining unassigned nodes to the backend with the most supported inputs
    // only nodes that could not be assigned during expansion due to the backend not supporting the op should be unassigned at this point
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        if (ggml_is_view_op(node->op)) {
            continue;
        }
        int * node_backend_id = &tensor_backend_id(node);
        if (*node_backend_id == -1) {
            // unassigned node: find the backend with the most supported inputs
            int n_supported_best = -1;
            for (int b = 0; b < sched->n_backends; b++) {
                if (ggml_backend_supports_op(sched->backends[b], node)) {
                    int n_supported = 0;
                    for (int j = 0; j < GGML_MAX_SRC; j++) {
                        struct ggml_tensor * src = node->src[j];
                        if (src == NULL) {
                            continue;
                        }
                        if ((tensor_backend_id(src) != -1 || tensor_backend_id(src->view_src) != -1) && ggml_backend_sched_buffer_supported(sched, src, b)) {
                            n_supported++;
                        }
                    }
                    if (n_supported > n_supported_best) {
                        n_supported_best = n_supported;
                        *node_backend_id = b;
                        SET_CAUSE(node, "3.best");
                    }
                }
            }
        } else {
            // assigned node: upgrade to higher prio backend if possible
            for (int b = 0; b < *node_backend_id; b++) {
                if (sched->bufts[b] == sched->bufts[*node_backend_id] && ggml_backend_supports_op(sched->backends[b], node)) {
                    bool supported = true;
                    for (int j = 0; j < GGML_MAX_SRC; j++) {
                        struct ggml_tensor * src = node->src[j];
                        if (src == NULL) {
                            continue;
                        }
                        if (!ggml_backend_sched_buffer_supported(sched, src, b)) {
                            supported = false;
                            break;
                        }
                    }
                    if (supported) {
                        *node_backend_id = b;
                        SET_CAUSE(node, "3.upg");
                        break;
                    }
                }
            }
        }
    }

    // pass 4: assign backends to remaining src from dst and view_src
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int * cur_backend_id = &tensor_backend_id(node);
        if (node->view_src != NULL && *cur_backend_id == -1) {
            *cur_backend_id = tensor_backend_id(node->view_src);
            SET_CAUSE(node, "4.vsrc");
        }
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }
            int * src_backend_id = &tensor_backend_id(src);
            if (*src_backend_id == -1) {
                if (src->view_src != NULL) {
                    // views are always on the same backend as the source
                    *src_backend_id = tensor_backend_id(src->view_src);
                    SET_CAUSE(src, "4.vsrc");
                } else {
                    *src_backend_id = *cur_backend_id;
                    SET_CAUSE(src, "4.cur");
                }
            }
        }
        // if the node is still unassigned, assign it to the first backend that supports it
        for (int b = 0; b < sched->n_backends && *cur_backend_id == -1; b++) {
            ggml_backend_sched_set_if_supported(sched, node, b, cur_backend_id);
        }
        GGML_ASSERT(*cur_backend_id != -1);
    }

    // pass 5: split graph, find tensors that need to be copied
    {
        int i_split = 0;
        struct ggml_backend_sched_split * split = &sched->splits[0];
        // find the backend of the first split, skipping view ops
        int i = 0;
        for (; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (!ggml_is_view_op(node->op)) {
                split->backend_id = tensor_backend_id(node);
                break;
            }
        }
        split->i_start = 0;
        split->n_inputs = 0;
        int cur_backend_id = split->backend_id;
        for (; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];

            if (ggml_is_view_op(node->op)) {
                continue;
            }

            const int node_backend_id = tensor_backend_id(node);

            GGML_ASSERT(node_backend_id != -1); // all nodes should be assigned by now, this can happen if there is no CPU fallback

            // check if we should start a new split based on the sources of the current node
            bool need_new_split = false;
            if (node_backend_id == cur_backend_id && split->n_inputs > 0) {
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    struct ggml_tensor * src = node->src[j];
                    if (src == NULL) {
                        continue;
                    }
                    // check if a weight is on a different and incompatible backend
                    // by starting a new split, the memory of the previously offloaded weights can be reused
                    if (src->buffer != NULL && src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                        int src_backend_id = tensor_backend_id(src);
                        if (src_backend_id != cur_backend_id && !ggml_backend_sched_buffer_supported(sched, src, cur_backend_id)) {
                            need_new_split = true;
                            break;
                        }
                    }
                }
            }

            if (node_backend_id != cur_backend_id || need_new_split) {
                split->i_end = i;
                i_split++;
                if (i_split >= sched->splits_capacity) {
                    int old_cap = sched->splits_capacity;
                    sched->splits_capacity *= 2;
                    sched->splits = (ggml_backend_sched_split *)
                        realloc(sched->splits, sched->splits_capacity * sizeof(struct ggml_backend_sched_split));
                    GGML_ASSERT(sched->splits != NULL);
                    for (int k = old_cap; k < sched->splits_capacity; k++) {
                        memset(&sched->splits[k], 0, sizeof(struct ggml_backend_sched_split));
                    }
                }
                split = &sched->splits[i_split];
                split->backend_id = node_backend_id;
                split->i_start = i;
                split->n_inputs = 0;
                split->n_runs = 0;
                cur_backend_id = node_backend_id;
            }

            // find inputs that are not on the same backend
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }

                size_t src_id = hash_id(src);
                const int src_backend_id = sched->hv_tensor_backend_ids[src_id];
                GGML_ASSERT(src_backend_id != -1); // all inputs should be assigned by now

                if (src_backend_id != cur_backend_id && !ggml_backend_sched_buffer_supported(sched, src, cur_backend_id)) {
                    // create a copy of the input in the split's backend
                    if (tensor_id_copy(src_id, cur_backend_id, 0) == NULL) {
                        ggml_backend_t backend = sched->backends[cur_backend_id];
                        for (int c = 0; c < sched->n_copies; c++) {
                            struct ggml_tensor * tensor_copy = ggml_dup_tensor_layout(sched->ctx, src);
                            ggml_format_name(tensor_copy, "%s#%s#%d", ggml_backend_name(backend), src->name, c);
                            if (sched->n_copies > 1) {
                                ggml_set_input(tensor_copy);
                                ggml_set_output(tensor_copy); // prevent ggml-alloc from overwriting the tensor
                            }
                            tensor_id_copy(src_id, cur_backend_id, c) = tensor_copy;
                            SET_CAUSE(tensor_copy, "4.cpy");
                        }
                        int n_inputs = split->n_inputs++;
                        if (n_inputs >= split->inputs_capacity) {
                            ggml_backend_sched_split_inputs_grow(split);
                        }
                        split->inputs[n_inputs] = src;
                    }
                    node->src[j] = tensor_id_copy(src_id, cur_backend_id, sched->cur_copy);
                }
            }
        }
        split->i_end = graph->n_nodes;
        sched->n_splits = i_split + 1;
    }

    if (sched->debug) {
        ggml_backend_sched_print_assignments(sched, graph);
    }

    // pass 6: collect all input tensors into graph_inputs
    //         this includes inputs not consumed by any node (e.g. the embeddings input of a text-only batch) so that
    //         the graph composition does not depend on which inputs are used, which would otherwise cause graph
    //         reallocations when switching between different types of batches [GGML_SCHED_DEBUG_REALLOC]
    if (sched->n_copies > 1) {
        for (int i = 0; i < graph->n_leafs; i++) {
            struct ggml_tensor * leaf = graph->leafs[i];
            if ((leaf->flags & GGML_TENSOR_FLAG_INPUT) == 0) {
                continue;
            }

            const size_t leaf_id = hash_id(leaf);
            const int leaf_backend_id = tensor_backend_id(leaf);
            GGML_ASSERT(leaf_backend_id != -1); // all leafs should be assigned by now

            if (tensor_id_copy(leaf_id, leaf_backend_id, 0) == NULL) {
                ggml_backend_t backend = sched->backends[leaf_backend_id];
                for (int c = 0; c < sched->n_copies; c++) {
                    struct ggml_tensor * tensor_copy;
                    if (c == sched->cur_copy) {
                        tensor_copy = leaf; // use the original tensor as the current copy
                    } else {
                        tensor_copy = ggml_dup_tensor_layout(sched->ctx, leaf);
                        ggml_format_name(tensor_copy, "%s#%s#%d", ggml_backend_name(backend), leaf->name, c);
                    }
                    ggml_set_input(tensor_copy);
                    ggml_set_output(tensor_copy); // prevent ggml-alloc from overwriting the tensor
                    tensor_id_copy(leaf_id, leaf_backend_id, c) = tensor_copy;
                    SET_CAUSE(tensor_copy, "6.cpy");
                }
            }

            int n_graph_inputs = sched->n_graph_inputs++;
            if (n_graph_inputs >= sched->graph_inputs_capacity) {
                ggml_backend_sched_graph_inputs_grow(sched);
            }
            sched->graph_inputs[n_graph_inputs] = leaf;
        }
    }

    // swap node_backend_ids and leaf _backend_ids with prevs
    {
        int * tmp = sched->node_backend_ids;
        sched->node_backend_ids = sched->prev_node_backend_ids;
        sched->prev_node_backend_ids = tmp;

        tmp = sched->leaf_backend_ids;
        sched->leaf_backend_ids = sched->prev_leaf_backend_ids;
        sched->prev_leaf_backend_ids = tmp;
    }

    // optimize the split graphs and collect the allocation dependencies added by the backends
    // this needs to happen before we make graph_copy, so they are in sync
    // TODO: this may create many small allocations in the scheduler, restructure to use a flat array
    std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> alloc_deps;

    struct ggml_backend_graph_optimize_params opt_params = {
        /* .add_alloc_dep = */ [](void * user_data, ggml_tensor * tensor, ggml_tensor * until) {
            auto & deps = *(std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> *) user_data;
            std::vector<ggml_tensor *> & keep = deps[until];
            if (std::find(keep.begin(), keep.end(), tensor) == keep.end()) {
                keep.push_back(tensor);
            }
        },
        /* .user_data     = */ &alloc_deps,
    };

    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];
        split->graph = ggml_graph_view(graph, split->i_start, split->i_end);

        ggml_backend_graph_optimize(sched->backends[split->backend_id], &split->graph, &opt_params);
    }

    // each dep is added to graph_copy as a GGML_OP_NONE node with the kept tensors as srcs
    int n_dep_nodes = 0;
    for (const auto & it : alloc_deps) {
        n_dep_nodes += (it.second.size() + GGML_MAX_SRC - 1) / GGML_MAX_SRC;
    }

    int total_inputs = sched->n_graph_inputs;
    for (int i = 0; i < sched->n_splits; i++) {
        total_inputs += sched->splits[i].n_inputs;
    }
    int graph_size = std::max(graph->n_nodes, graph->n_leafs) + total_inputs * 2 * sched->n_copies + n_dep_nodes;

    // remember the actual graph_size for performing reallocation checks later
    sched->prev_graph_size = sched->graph_size;
    sched->graph_size = graph_size;

    if (sched->graph.size < graph_size) {
        sched->graph.size = graph_size;
        sched->graph.nodes = (ggml_tensor **) realloc(sched->graph.nodes, graph_size * sizeof(struct ggml_tensor *));
        sched->graph.leafs = (ggml_tensor **) realloc(sched->graph.leafs, graph_size * sizeof(struct ggml_tensor *));
        GGML_ASSERT(sched->graph.nodes != NULL);
        GGML_ASSERT(sched->graph.leafs != NULL);
    }
    sched->graph.n_nodes = 0;
    sched->graph.n_leafs = 0;

    struct ggml_cgraph * graph_copy = &sched->graph;

    int n_dep_nodes_added = 0;

    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];

        // add inputs to the graph copy so that they are allocated by ggml-alloc at the start of the split
        for (int j = 0; j < split->n_inputs; j++) {
            assert(graph_copy->size > (graph_copy->n_nodes + 1));

            struct ggml_tensor * input = split->inputs[j];
            const size_t input_id = hash_id(input);
            struct ggml_tensor * input_cpy = tensor_id_copy(input_id, split->backend_id, sched->cur_copy);

            // add a dependency to the input source so that it is not freed before the copy is done
            struct ggml_tensor * input_dep = ggml_view_tensor(sched->ctx, input);
            input_dep->src[0] = input;
            sched->node_backend_ids[graph_copy->n_nodes] = sched->hv_tensor_backend_ids[input_id];
            graph_copy->nodes[graph_copy->n_nodes++] = input_dep;

            // add a dependency to the input copy so that it is allocated at the start of the split
            sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
            split->inputs_cpy_node[j] = graph_copy->n_nodes;
            graph_copy->nodes[graph_copy->n_nodes++] = input_cpy;
        }

        for (int j = split->i_start; j < split->i_end; j++) {
            assert(graph_copy->size > graph_copy->n_nodes);
            sched->node_backend_ids[graph_copy->n_nodes] = tensor_backend_id(graph->nodes[j]);
            graph_copy->nodes[graph_copy->n_nodes++] = graph->nodes[j];

            if (alloc_deps.empty()) {
                continue;
            }

            // add a dependency node so that the kept tensors are not freed before this node is computed
            auto it = alloc_deps.find(graph->nodes[j]);
            if (it != alloc_deps.end()) {
                const std::vector<ggml_tensor *> & keep = it->second;
                for (size_t k = 0; k < keep.size(); k += GGML_MAX_SRC) {
                    struct ggml_tensor * dep = ggml_view_tensor(sched->ctx, keep[k]);
                    for (size_t s = 0; s < GGML_MAX_SRC && k + s < keep.size(); s++) {
                        dep->src[s] = keep[k + s];
                    }
                    assert(graph_copy->size > graph_copy->n_nodes);
                    sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
                    graph_copy->nodes[graph_copy->n_nodes++] = dep;
                    n_dep_nodes_added++;
                }
            }
        }
    }

    // a mismatch means a backend added a dep with an `until` tensor that is not a node of the optimized graph
    GGML_ASSERT(n_dep_nodes_added == n_dep_nodes);

    if (sched->n_copies > 1) {
        // add input copies as leafs so that they are allocated first
        for (int i = 0; i < sched->n_graph_inputs; i++) {
            struct ggml_tensor * input = sched->graph_inputs[i];
            size_t id = hash_id(input);
            int backend_id = tensor_backend_id(input);
            for (int c = 0; c < sched->n_copies; c++) {
                struct ggml_tensor * input_cpy = tensor_id_copy(id, backend_id, c);
                sched->leaf_backend_ids[graph_copy->n_leafs] = backend_id;
                assert(graph_copy->size > graph_copy->n_leafs);
                graph_copy->leafs[graph_copy->n_leafs++] = input_cpy;
            }
        }

        for (int i = 0; i < sched->n_splits; i++) {
            struct ggml_backend_sched_split * split = &sched->splits[i];
            int backend_id = split->backend_id;
            for (int j = 0; j < split->n_inputs; j++) {
                struct ggml_tensor * input = split->inputs[j];
                size_t id = hash_id(input);
                for (int c = 0; c < sched->n_copies; c++) {
                    struct ggml_tensor * input_cpy = tensor_id_copy(id, backend_id, c);
                    sched->leaf_backend_ids[graph_copy->n_leafs] = backend_id;
                    assert(graph_copy->size > graph_copy->n_leafs);
                    graph_copy->leafs[graph_copy->n_leafs++] = input_cpy;
                }
            }
        }
    }

    // add leafs from the original graph
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        sched->leaf_backend_ids[graph_copy->n_leafs] = tensor_backend_id(leaf);
        assert(graph_copy->size > graph_copy->n_leafs);
        graph_copy->leafs[graph_copy->n_leafs++] = leaf;
    }

    // set ids for all splits
    for (int i = 0; i < sched->n_splits; ++i) {
        sched->splits[i].graph.uid      = ggml_graph_next_uid();
        sched->splits[i].graph.uid_prev = 0;
    }

    for (int b = 0; b < sched->n_backends && !uids_prev.empty(); b++) {
        size_t k = 0;
        for (int i = 0; i < sched->n_splits; ++i) {
            if (sched->splits[i].backend_id != b) {
                continue;
            }
            while (k < uids_prev.size() && uids_prev[k].first != b) {
                k++;
            }
            if (k == uids_prev.size()) {
                break;
            }
            sched->splits[i].graph.uid_prev = uids_prev[k++].second;
        }
    }
}

static void ggml_backend_sched_upload_runs(ggml_backend_sched_t sched);

static bool ggml_backend_sched_alloc_splits(ggml_backend_sched_t sched) {
    ggml_backend_meta_submission_scope submission(ggml_backend_meta_pipeline_mode(),
        size_t(sched->graph.n_nodes + sched->graph.n_leafs) * (1 + GGML_MAX_SRC));
    bool backend_ids_changed = false;
    for (int i = 0; i < sched->graph.n_nodes; i++) {
        if (sched->node_backend_ids[i] != sched->prev_node_backend_ids[i] &&
            sched->bufts[sched->node_backend_ids[i]] != sched->bufts[sched->prev_node_backend_ids[i]]) {
            backend_ids_changed = true;
            break;
        }
    }
    if (!backend_ids_changed) {
        for (int i = 0; i < sched->graph.n_leafs; i++) {
            if (sched->leaf_backend_ids[i] != sched->prev_leaf_backend_ids[i] &&
                sched->bufts[sched->leaf_backend_ids[i]] != sched->bufts[sched->prev_leaf_backend_ids[i]]) {
                backend_ids_changed = true;
                break;
            }
        }
    }

    // allocate graph
    if (backend_ids_changed || !ggml_gallocr_alloc_graph(sched->galloc, &sched->graph)) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: failed to allocate graph, reserving (backend_ids_changed = %d)\n", __func__, backend_ids_changed);
#endif

        // a reallocation with an unchanged graph size means that the previous reservation was not sufficient
        const bool graph_size_changed = sched->prev_graph_size != sched->graph_size;

        if (sched->callback_realloc != NULL) {
            sched->callback_realloc(sched, &sched->graph, backend_ids_changed, graph_size_changed, sched->callback_realloc_user_data);
        }

        if (sched->debug_realloc > 0) {
            // we are interested only in situations where the graph was reallocated even though its size remained the same [GGML_SCHED_DEBUG_REALLOC]
            // example: https://github.com/ggml-org/llama.cpp/pull/17143
            const bool unexpected = !backend_ids_changed && !graph_size_changed;

            if (unexpected || sched->debug_realloc > 1) {
                GGML_ABORT("%s: unexpected graph reallocation (graph size = %d, nodes = %d, leafs = %d), debug_realloc = %d\n", __func__,
                        sched->graph_size, sched->graph.n_nodes, sched->graph.n_leafs, sched->debug_realloc);
            }
        }

        if (sched->workers != NULL) {
            ggml_backend_sched_workers_drain(sched);
        }

        // the re-allocation may cause the split inputs to be moved to a different address
        // synchronize without ggml_backend_sched_synchronize to avoid changing cur_copy
        for (int i = 0; i < sched->n_backends; i++) {
            ggml_backend_synchronize(sched->backends[i]);
        }

        if (!ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids)) {
            GGML_LOG_ERROR("%s: failed to reserve graph buffers\n", __func__);
            return false;
        }
        if (!ggml_gallocr_alloc_graph(sched->galloc, &sched->graph)) {
            GGML_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            return false;
        }
    }

    ggml_backend_sched_upload_runs(sched);

    return true;
}

static bool ggml_backend_sched_is_user_input(const struct ggml_tensor * t) {
    return (t->flags & GGML_TENSOR_FLAG_INPUT) ||
           (t->view_src != NULL && (t->view_src->flags & GGML_TENSOR_FLAG_INPUT));
}

static bool ggml_backend_sched_is_host_weight(const struct ggml_tensor * t) {
    return t->buffer != NULL &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

static void ggml_backend_sched_copy_input(ggml_backend_sched_t sched, struct ggml_backend_sched_split * split, struct ggml_tensor * input) {
    const int split_backend_id = split->backend_id;
    ggml_backend_t split_backend = sched->backends[split_backend_id];
    ggml_backend_t input_backend = ggml_backend_sched_get_tensor_backend(sched, input);
    struct ggml_tensor * input_cpy = tensor_copy(input, split_backend_id, sched->cur_copy);

    if (input->flags & GGML_TENSOR_FLAG_INPUT) {
        // inputs from the user must be copied immediately to prevent the user overwriting the data before the copy is done
        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
            ggml_backend_event_synchronize(sched->events[split_backend_id][sched->cur_copy]);
        } else {
            ggml_backend_synchronize(split_backend);
        }
        ggml_backend_tensor_copy(input, input_cpy);
        return;
    }

    // wait for the split backend to finish using the input before overwriting it
    if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
        ggml_backend_event_wait(split_backend, sched->events[split_backend_id][sched->cur_copy]);
    } else {
        ggml_backend_synchronize(split_backend);
    }

    if (sched->callback_copy != NULL && ggml_backend_sched_is_host_weight(input) &&
        sched->callback_copy(split_backend, input, input_cpy, &split->graph, sched->callback_copy_user_data)) {
        return;
    }

    // try async copy, but if not possible, we can still use a sync copy without synchronizing the dst backend, since we handle the synchronization here with multiple copies and events
    // TODO: add public function to facilitate this, since applications do not have direct access to the backend interface
    if (!split_backend->iface.cpy_tensor_async || !split_backend->iface.cpy_tensor_async(input_backend, split_backend, input, input_cpy)) {
        ggml_backend_synchronize(input_backend);
        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
            ggml_backend_event_synchronize(sched->events[split_backend_id][sched->cur_copy]);
        } else {
            ggml_backend_synchronize(split_backend);
        }
        ggml_backend_tensor_copy(input, input_cpy);
    }
}

static struct ggml_tensor * ggml_backend_sched_input_root(struct ggml_tensor * t) {
    return ggml_is_view_op(t->op) && t->view_src != NULL ? t->view_src : t;
}

static bool ggml_backend_sched_input_staged(ggml_backend_sched_t sched, struct ggml_tensor * input) {
    if (!ggml_backend_sched_is_user_input(input) || ggml_nbytes(input) == 0) {
        return false;
    }

    struct ggml_tensor * root = input->view_src != NULL ? input->view_src : input;
    if (root->buffer != NULL) {
        return ggml_backend_buffer_is_host(root->buffer);
    }

    if (!ggml_hash_contains(&sched->hash_set, root)) {
        return false;
    }
    const int backend_id = tensor_backend_id(root);
    return backend_id >= 0 && ggml_backend_buft_is_host(sched->bufts[backend_id]);
}

#define GGML_SCHED_STAGE_ALIGN 64

#define GGML_SCHED_UPLOAD_MAX_SLACK (64*1024)

struct ggml_backend_sched_staged_slot {
    int    input;
    int    buffer_id;
    int    chunk;
    size_t offset;
    size_t size;
};

static void ggml_backend_sched_staged_slots(ggml_backend_sched_t sched, const struct ggml_backend_sched_split * split,
        bool allocated, std::vector<ggml_backend_sched_staged_slot> & slots) {
    slots.clear();
    for (int i = 0; i < split->n_inputs; i++) {
        if (!ggml_backend_sched_input_staged(sched, split->inputs[i])) {
            continue;
        }
        ggml_backend_sched_staged_slot sl = { i, -1, -1, 0, 0 };
        if (!ggml_gallocr_get_node_slot(sched->galloc, split->inputs_cpy_node[i], &sl.buffer_id, &sl.chunk, &sl.offset, &sl.size)) {
            sl.buffer_id = -1;
        } else if (allocated) {
            const struct ggml_tensor * cpy = tensor_copy(split->inputs[i], split->backend_id, sched->cur_copy);
            GGML_ASSERT(cpy->data != NULL && cpy->buffer != NULL);
            if ((size_t) ((const char *) cpy->data - (const char *) ggml_backend_buffer_get_base(cpy->buffer)) != sl.offset) {
                sl.buffer_id = -1;
            }
        }
        slots.push_back(sl);
    }
    std::stable_sort(slots.begin(), slots.end(), [](const ggml_backend_sched_staged_slot & a, const ggml_backend_sched_staged_slot & b) {
        if ((a.buffer_id < 0) != (b.buffer_id < 0)) {
            return a.buffer_id >= 0;
        }
        if (a.buffer_id != b.buffer_id) {
            return a.buffer_id < b.buffer_id;
        }
        if (a.chunk != b.chunk) {
            return a.chunk < b.chunk;
        }
        return a.offset < b.offset;
    });
}

static void ggml_backend_sched_upload_runs(ggml_backend_sched_t sched) {
    std::vector<size_t> cursor(sched->n_backends, 0);
    std::vector<ggml_backend_sched_staged_slot> slots;

    for (int s = 0; s < sched->n_splits; s++) {
        struct ggml_backend_sched_split * split = &sched->splits[s];
        const int b = split->backend_id;

        split->n_runs = 0;
        for (int i = 0; i < split->n_inputs; i++) {
            split->inputs_stage_offs[i] = SIZE_MAX;
        }

        ggml_backend_sched_staged_slots(sched, split, true, slots);

        size_t pos = cursor[b];
        for (size_t k = 0; k < slots.size(); ) {
            struct ggml_tensor * first = tensor_copy(split->inputs[slots[k].input], b, sched->cur_copy);
            GGML_ASSERT(first->data != NULL && first->buffer != NULL);

            size_t m = k + 1;
            while (m < slots.size() && slots[m].buffer_id >= 0 && slots[m - 1].buffer_id == slots[m].buffer_id &&
                    slots[m - 1].chunk == slots[m].chunk && slots[m - 1].offset + slots[m - 1].size == slots[m].offset &&
                    tensor_copy(split->inputs[slots[m].input], b, sched->cur_copy)->buffer == first->buffer) {
                const struct ggml_tensor * prev = tensor_copy(split->inputs[slots[m - 1].input], b, sched->cur_copy);
                GGML_ASSERT(slots[m - 1].size >= ggml_nbytes(prev));
                if (slots[m - 1].size - ggml_nbytes(prev) > GGML_SCHED_UPLOAD_MAX_SLACK) {
                    break;
                }
                m++;
            }

            const struct ggml_tensor * last = tensor_copy(split->inputs[slots[m - 1].input], b, sched->cur_copy);
            const size_t size = (size_t) ((const char *) last->data - (const char *) first->data) + ggml_nbytes(last);

            struct ggml_tensor * window = first;
            if (m - k > 1) {

                window = ggml_new_tensor_1d(sched->ctx, GGML_TYPE_I8, (int64_t) size);
                ggml_format_name(window, "%s#upload#%d.%d", ggml_backend_name(sched->backends[b]), s, split->n_runs);
                GGML_ASSERT(ggml_backend_tensor_alloc(first->buffer, window, first->data) == GGML_STATUS_SUCCESS);
            }

            for (size_t j = k; j < m; j++) {
                const struct ggml_tensor * cpy = tensor_copy(split->inputs[slots[j].input], b, sched->cur_copy);
                split->inputs_stage_offs[slots[j].input] = pos + (size_t) ((const char *) cpy->data - (const char *) first->data);
            }
            split->runs[split->n_runs++] = { window, pos, size };
            pos += GGML_PAD(size, GGML_SCHED_STAGE_ALIGN);
            k = m;
        }
        cursor[b] = pos;
    }

    for (int b = 0; b < sched->n_backends; b++) {
        sched->inputs_stage_need[b] = cursor[b];
    }
}

static void ggml_backend_sched_upload_reserve(ggml_backend_sched_t sched, std::vector<size_t> & need) {
    need.assign(sched->n_backends, 0);
    std::vector<ggml_backend_sched_staged_slot> slots;
    for (int s = 0; s < sched->n_splits; s++) {
        const struct ggml_backend_sched_split * split = &sched->splits[s];
        ggml_backend_sched_staged_slots(sched, split, false, slots);
        for (const auto & sl : slots) {
            const size_t size = sl.buffer_id >= 0 ? sl.size : ggml_nbytes(split->inputs[sl.input]);
            need[split->backend_id] += GGML_PAD(size, GGML_SCHED_STAGE_ALIGN);
        }
    }
}

static bool ggml_backend_sched_inputs_staging_grow(ggml_backend_sched_t sched, int b, size_t need) {
    size_t target = std::max(need, sched->inputs_stage_reserve[b]);
    if (target <= sched->inputs_staging_size[b]) {
        return true;
    }
    target = std::max(target, 2 * sched->inputs_staging_size[b]);

    if (sched->inputs_staging[b] != NULL) {

        ggml_backend_synchronize(sched->backends[b]);
    }
    ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(sched->backends[b]));
    if (buft == NULL) {

        buft = ggml_backend_cpu_buffer_type();
    }
    const size_t slots = sched->upload_slots ? sched->upload_slots : sched->n_copies;
    if (target > SIZE_MAX / slots) {
        return false;
    }
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, target * slots);
    if (buf == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes of input scratch for backend %d\n",
                __func__, target * (size_t) sched->n_copies, b);
        return false;
    }
    ggml_backend_buffer_free(sched->inputs_staging[b]);
    sched->inputs_staging[b] = buf;
    sched->inputs_staging_size[b] = target;
    return true;
}

static bool ggml_backend_sched_upload_staged(ggml_backend_sched_t sched, const struct ggml_backend_sched_split * split) {
    const int b = split->backend_id;
    ggml_backend_t backend = sched->backends[b];

    int upload_slot = sched->cur_copy;
    ggml_backend_event_t upload_event = nullptr;
    if (sched->upload_slots) {

        upload_slot = sched->upload_next[b];
        auto & done = sched->upload_done[b][upload_slot];
        if (done) {
            ggml_backend_event_synchronize(done);
        } else {
            done = ggml_backend_event_new(ggml_backend_get_device(backend));
            if (!done) {
                return false;
            }
        }
        upload_event = done;
    } else if (!(sched->async_inputs && sched->n_stages == 1 && sched->n_copies == 1)) {
        if (sched->events[b][sched->cur_copy] != NULL) {
            ggml_backend_event_synchronize(sched->events[b][sched->cur_copy]);
        } else {
            ggml_backend_synchronize(backend);
        }
    }

    if (!ggml_backend_sched_inputs_staging_grow(sched, b, sched->inputs_stage_need[b])) {
        return false;
    }
    uint8_t * entry = (uint8_t *) ggml_backend_buffer_get_base(sched->inputs_staging[b]) +
        (size_t) upload_slot * sched->inputs_staging_size[b];

    for (int i = 0; i < split->n_inputs; i++) {
        const size_t offs = split->inputs_stage_offs[i];
        if (offs == SIZE_MAX) {
            continue;
        }
        const struct ggml_tensor * input = split->inputs[i];
        GGML_ASSERT(input->buffer != NULL && ggml_backend_buffer_is_host(input->buffer));
        memcpy(entry + offs, input->data, ggml_nbytes(input));
    }
    for (int r = 0; r < split->n_runs; r++) {
        const struct ggml_backend_sched_upload_run & run = split->runs[r];
        ggml_backend_tensor_set_async(backend, run.window, entry + run.stage_offs, 0, run.size);
    }
    if (upload_event) {
        ggml_backend_event_record(upload_event, backend);
        sched->upload_next[b] = (upload_slot + 1) % sched->upload_slots;
    }
    return true;
}

static void load_inputs(ggml_backend_sched_t sched, int split_id) {
    sched->n_prefetched = 0;
    if (split_id + 1 >= sched->n_splits) {
        return;
    }
    if (sched->n_stages > 1) {
        return;
    }
    struct ggml_backend_sched_split * split = &sched->splits[split_id];
    struct ggml_backend_sched_split * next  = &sched->splits[split_id + 1];
    const int backend_id = split->backend_id;
    ggml_backend_t backend = sched->backends[backend_id];
    if (backend->iface.get_tensor_async == NULL) {
        return;
    }

    for (int i = 0; i < next->n_inputs && sched->n_prefetched < GGML_SCHED_MAX_SPLIT_INPUTS; i++) {
        struct ggml_tensor * input = next->inputs[i];
        if (ggml_backend_sched_is_user_input(input) || tensor_backend_id(input) != backend_id) {
            continue;
        }

        if (sched->callback_copy != NULL && ggml_backend_sched_is_host_weight(input)) {
            continue;
        }
        struct ggml_tensor * input_cpy = tensor_copy(input, next->backend_id, sched->cur_copy);
        if (input_cpy->buffer == NULL || !ggml_backend_buffer_is_host(input_cpy->buffer)) {
            continue;
        }

        const struct ggml_tensor * base = input->view_src ? input->view_src : input;
        bool written = false;
        for (int j = 0; j < split->graph.n_nodes && !written; j++) {
            const struct ggml_tensor * node = split->graph.nodes[j];
            written = !ggml_is_view_op(node->op) && (node == base || node->view_src == base);
        }
        if (written) {
            continue;
        }

        if (!sched->prefetch_tried[backend_id]) {
            sched->prefetch_tried[backend_id]  = true;
            sched->prefetch_events[backend_id] = ggml_backend_event_new(backend->device);
        }
        if (sched->prefetch_events[backend_id] == NULL) {
            return;
        }

        ggml_backend_t next_backend = sched->backends[next->backend_id];
        if (sched->events[next->backend_id][sched->cur_copy] != NULL) {
#ifdef GGML_SCHED_PREFETCH_TEST_OLD_WAIT

            ggml_backend_event_wait(next_backend, sched->events[next->backend_id][sched->cur_copy]);
#else
            ggml_backend_event_synchronize(sched->events[next->backend_id][sched->cur_copy]);
#endif
        } else {
            ggml_backend_synchronize(next_backend);
        }

        ggml_backend_tensor_get_async(backend, input, input_cpy->data, 0, ggml_nbytes(input));
        sched->prefetched[sched->n_prefetched++] = input;
    }

    if (sched->n_prefetched > 0) {
        sched->prefetch_split      = split_id + 1;
        sched->prefetch_backend_id = backend_id;
        ggml_backend_event_record(sched->prefetch_events[backend_id], backend);
    }
}

static enum ggml_status ggml_backend_sched_compute_split_sync(
        ggml_backend_sched_t sched, int split_id, int & prev_backend_id) {
    struct ggml_backend_sched_split * splits = sched->splits;
    struct ggml_backend_sched_split * split = &splits[split_id];
    int split_backend_id = split->backend_id;
    ggml_backend_t split_backend = sched->backends[split_backend_id];

    // ensure the previous split's async work has completed before we start
    // this split, the allocator may have reused buffer regions across splits
    if (split->n_inputs == 0 && prev_backend_id >= 0 && prev_backend_id != split_backend_id) {
        if (sched->events[prev_backend_id][sched->cur_copy] != NULL) {
            ggml_backend_event_synchronize(sched->events[prev_backend_id][sched->cur_copy]);
        } else {
            ggml_backend_synchronize(sched->backends[prev_backend_id]);
        }
    }

    // copy the input tensors to the split backend
    int n_async_inputs = 0;

    if (split->n_runs > 0) {
        if (!ggml_backend_sched_upload_staged(sched, split)) {
            return GGML_STATUS_ALLOC_FAILED;
        }
        n_async_inputs++;
    }

    for (int pass = 0; pass < 2; pass++) {
    for (int input_id = 0; input_id < split->n_inputs; input_id++) {
        if (split->inputs_stage_offs[input_id] != SIZE_MAX) {
            continue;
        }

        if (ggml_backend_sched_is_host_weight(split->inputs[input_id]) != (pass == 1)) {
            continue;
        }

        ggml_backend_t input_backend = ggml_backend_sched_get_tensor_backend(sched, split->inputs[input_id]);
        struct ggml_tensor * input = split->inputs[input_id];
        struct ggml_tensor * input_cpy = tensor_copy(input, split_backend_id, sched->cur_copy);

        bool input_prefetched = false;
        if (sched->prefetch_split >= 0 && split == &sched->splits[sched->prefetch_split]) {
            for (int i = 0; i < sched->n_prefetched; i++) {
                if (sched->prefetched[i] == input) {
                    input_prefetched = true;
                    break;
                }
            }
        }
        if (input_prefetched) {
            ggml_backend_event_synchronize(sched->prefetch_events[sched->prefetch_backend_id]);
            continue;
        }

        if (ggml_backend_sched_is_user_input(input)) {

            if (sched->async_inputs && sched->n_stages == 1 && sched->n_copies == 1 && input->buffer != NULL && ggml_backend_buffer_is_host(input->buffer)) {

                ggml_backend_tensor_set_async(split_backend, input_cpy, input->data, 0, ggml_nbytes(input));
                n_async_inputs++;
            } else {

                if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                    ggml_backend_event_synchronize(sched->events[split_backend_id][sched->cur_copy]);
                } else {
                    ggml_backend_synchronize(split_backend);
                }
                ggml_backend_tensor_copy(input, input_cpy);
            }
        } else {

            if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                ggml_backend_event_wait(split_backend, sched->events[split_backend_id][sched->cur_copy]);
            } else {
                ggml_backend_synchronize(split_backend);
            }

            if (sched->callback_copy != NULL && ggml_backend_sched_is_host_weight(input) &&
                sched->callback_copy(split_backend, input, input_cpy, &split->graph, sched->callback_copy_user_data)) {
                continue;
            }

            {

                if (!split_backend->iface.cpy_tensor_async || !split_backend->iface.cpy_tensor_async(input_backend, split_backend, input, input_cpy)) {
                    ggml_backend_synchronize(input_backend);
                    if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                        ggml_backend_event_synchronize(sched->events[split_backend_id][sched->cur_copy]);
                    } else {
                        ggml_backend_synchronize(split_backend);
                    }
                    ggml_backend_tensor_copy(input, input_cpy);
                }
            }
        }
    }
    }

    if (n_async_inputs > 0 && sched->ev_inputs[split_backend_id] != NULL) {
        ggml_backend_event_record(sched->ev_inputs[split_backend_id], split_backend);
    }

    load_inputs(sched, split_id);

    if (!sched->callback_eval) {
        enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &split->graph);
        if (ec != GGML_STATUS_SUCCESS) {
            return ec;
        }
    } else {
        // similar to ggml_backend_compare_graph_backend
        for (int j0 = 0; j0 < split->graph.n_nodes; j0++) {
            struct ggml_tensor * t = split->graph.nodes[j0];

            // check if the user needs data from this node
            bool need = sched->callback_eval(t, true, sched->callback_eval_user_data);

            int j1 = j0;

            // determine the range [j0, j1] of nodes that can be computed together
            while (!need && j1 < split->graph.n_nodes - 1) {
                t = split->graph.nodes[++j1];
                need = sched->callback_eval(t, true, sched->callback_eval_user_data);
            }

            struct ggml_cgraph gv = ggml_graph_view(&split->graph, j0, j1 + 1);

            enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &gv);
            if (ec != GGML_STATUS_SUCCESS) {
                return ec;
            }

            // TODO: pass backend to the callback, then the user can decide if they want to synchronize
            ggml_backend_synchronize(split_backend);

            if (need && !sched->callback_eval(t, false, sched->callback_eval_user_data)) {
                break;
            }

            j0 = j1;
        }
    }

    // record the event of this split
    if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
        ggml_backend_event_record(sched->events[split_backend_id][sched->cur_copy], split_backend);
    }

    prev_backend_id = split_backend_id;
    return GGML_STATUS_SUCCESS;
}

static uint64_t ggml_backend_sched_worker_posted(ggml_backend_sched_t sched, int backend_id);

struct ggml_backend_sched_push_copy {
    struct ggml_tensor * src;
    struct ggml_tensor * dst;
    int                  dst_backend_id;
    ggml_backend_event_t ready_edge;
};

struct ggml_backend_sched_consumer_dep {
    int                  producer_split_id;
    int                  producer_backend_id;
    uint64_t             producer_seq;
    ggml_backend_event_t ready_edge;
};

struct ggml_backend_sched_const_input {
    ggml_backend_t       backend;
    struct ggml_tensor * src;
    struct ggml_tensor * dst;
};

struct ggml_backend_sched_staging_copy {
    struct ggml_tensor * dst;     
    size_t               offset;
    size_t               size;
};

static void ggml_backend_sched_push_split_outputs(
        ggml_backend_sched_t sched, ggml_backend_t split_backend, int copy_id,
        const std::vector<struct ggml_backend_sched_push_copy> & pushes,
        const std::vector<uint64_t> & watermark) {
    if (pushes.empty()) {
        return;
    }

    for (const auto & push : pushes) {
        if (watermark[push.dst_backend_id] > 0) {
            ggml_backend_sched_worker_wait_done(sched, push.dst_backend_id, watermark[push.dst_backend_id]);
        }
        ggml_backend_event_t slot_event = sched->events[push.dst_backend_id][copy_id];
        auto consumer = sched->backends[push.dst_backend_id];
        if (ggml_backend_is_meta(split_backend) && ggml_backend_is_meta(consumer) && consumer != split_backend) {
            size_t bytes = 0;
            if (sched->n_copies != 2 || !ggml_meta_sched_transfer(split_backend,consumer,push.src,push.dst,
                    push.ready_edge,slot_event,&bytes)) {
                GGML_ABORT("unsupported Meta pipeline edge %s -> %s",push.src->name,push.dst->name);
            }
            GGML_LOG_DEBUG("Meta pipeline transfer %zu bytes, slot %d\n",bytes,copy_id);
            continue;
        }
        if (slot_event != NULL && split_backend->iface.event_wait != NULL) {

            ggml_backend_event_wait(split_backend, slot_event);
        } else {

            ggml_backend_synchronize(sched->backends[push.dst_backend_id]);
        }
        ggml_backend_tensor_copy_async(split_backend, sched->backends[push.dst_backend_id], push.src, push.dst);
    }

    if (pushes[0].ready_edge != NULL) {
        ggml_backend_event_record(pushes[0].ready_edge, split_backend);
    }
}

static bool ggml_backend_sched_split_on_main(
        ggml_backend_sched_t sched, const struct ggml_backend_sched_split * split) {
    if (ggml_backend_dev_type(ggml_backend_get_device(sched->backends[split->backend_id])) == GGML_BACKEND_DEVICE_TYPE_CPU) {
        return true;
    }
    for (int i = 0; i < split->n_inputs; i++) {
        struct ggml_tensor * input = split->inputs[i];
        if (!ggml_backend_sched_is_user_input(input) && input->buffer != NULL &&
                ggml_backend_buffer_is_host(input->buffer)) {

            const auto backend = sched->backends[split->backend_id];

            const bool embedding_gather = split->graph.n_nodes > 0 &&
                    split->graph.nodes[0]->op == GGML_OP_GET_ROWS;
            if (bool((sched->callback_copy != NULL && !embedding_gather)) ||
                    ggml_backend_dev_type(backend->device) != GGML_BACKEND_DEVICE_TYPE_GPU ||
                    !ggml_backend_sched_is_host_weight(input) || ggml_backend_sched_input_root(input)->op != GGML_OP_NONE) {

                return true;
            }
        }
    }
    return false;
}

static void ggml_backend_sched_staging_need(ggml_backend_sched_t sched, std::vector<size_t> & need) {
    need.assign(sched->n_backends, 0);
    for (int s = 0; s < sched->n_splits; s++) {
        const struct ggml_backend_sched_split * split = &sched->splits[s];
        if (ggml_backend_sched_split_on_main(sched, split)) {
            continue;
        }
        for (int i = 0; i < split->n_inputs; i++) {
            struct ggml_tensor * input = split->inputs[i];
            if (ggml_backend_sched_is_user_input(input)) {
                need[split->backend_id] += ggml_nbytes(input);
            }
        }
    }
}

static bool ggml_backend_sched_staging_grow(ggml_backend_sched_t sched, int b, size_t need) {
    if (need == 0) {
        return true;
    }
    size_t target = std::max(need, sched->staging_reserve[b]);
    if (target <= sched->staging[b].size) {
        return true;
    }
    target = std::max(target, 2 * sched->staging[b].size);

    ggml_backend_sched_workers_drain(sched);
    for (int e = 0; e < sched->n_stages; e++) {
        if (sched->staging[b].done[e] != NULL) {
            ggml_backend_event_synchronize(sched->staging[b].done[e]);
        }
    }
    ggml_backend_buffer_t buf_new = NULL;
    ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(sched->backends[b]->device);
    if (buft != NULL) {

        buf_new = ggml_backend_buft_alloc_buffer(buft, target * sched->n_stages);
    }
    if (buf_new == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes of pinned scratch for backend %d\n",
                __func__, target * (size_t) sched->n_stages, b);
        return false;
    }
    ggml_backend_buffer_free(sched->staging[b].buf);
    sched->staging[b].buf = buf_new;
    sched->staging[b].size = target;
    return true;
}

static enum ggml_status ggml_backend_sched_compute_splits_pipeline(ggml_backend_sched_t sched) {
    struct ggml_backend_sched_split * splits = sched->splits;
    const int n_splits = sched->n_splits;
    const int copy_id  = sched->cur_copy;

    const bool async_reclaim = sched->pipeline_stage >= 0 && ggml_backend_sched_pipeline_async_reclaim();
    const int entry    = sched->pipeline_stage >= 0 ? sched->pipeline_stage : sched->cur_copy;

    std::unordered_map<struct ggml_tensor *, int> producer_split;
    for (int s = 0; s < n_splits; s++) {
        for (int i = 0; i < splits[s].n_inputs; i++) {
            struct ggml_tensor * input = splits[s].inputs[i];
            if (ggml_backend_sched_is_user_input(input)) {
                continue;
            }
            producer_split[ggml_backend_sched_input_root(input)] = -1;
        }
    }
    for (int s = 0; s < n_splits; s++) {
        for (int j = 0; j < splits[s].graph.n_nodes; j++) {
            struct ggml_tensor * node = splits[s].graph.nodes[j];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            auto it = producer_split.find(node);
            if (it != producer_split.end()) {
                it->second = s;
            }
        }
    }

    std::vector<char> on_main(n_splits, 0);
    for (int s = 0; s < n_splits; s++) {
        on_main[s] = ggml_backend_sched_split_on_main(sched, &splits[s]) ? 1 : 0;
    }

    std::vector<std::vector<struct ggml_backend_sched_push_copy>>    pushes(n_splits);
    std::vector<std::vector<struct ggml_backend_sched_consumer_dep>> deps(n_splits);
    std::vector<std::vector<struct ggml_backend_sched_const_input>>  consts(n_splits);

    for (int s = 0; s < n_splits; s++) {
        if (on_main[s]) {
            continue;
        }
        for (int i = 0; i < splits[s].n_inputs; i++) {
            struct ggml_tensor * input = splits[s].inputs[i];
            if (ggml_backend_sched_is_user_input(input)) {
                continue;
            }
            struct ggml_tensor * input_cpy = tensor_copy(input, splits[s].backend_id, copy_id);
            auto it = producer_split.find(ggml_backend_sched_input_root(input));
            if (it == producer_split.end() || it->second < 0) {

                consts[s].push_back({ ggml_backend_sched_get_tensor_backend(sched, input), input, input_cpy });
            } else {
                const int p = it->second;
                pushes[p].push_back({ input, input_cpy, splits[s].backend_id, NULL });
                deps[s].push_back({ p, splits[p].backend_id, 0, NULL });
            }
        }
    }

    std::vector<ggml_backend_event_t> * ready_edge = NULL;
    if (sched->pipeline_stage >= 0) {
        struct ggml_backend_sched_stage * hstage = &sched->stages[sched->pipeline_stage];
        if (hstage->exchange_events == NULL) {
            hstage->exchange_events = new std::vector<ggml_backend_event_t>();
        }
        ready_edge = hstage->exchange_events;
    } else if (sched->n_stages > 1) {
        if (sched->exchange_events == NULL) {
            sched->exchange_events = new std::vector<ggml_backend_event_t>();
        }
        ready_edge = sched->exchange_events;
    }
    while (ready_edge != NULL && (int) ready_edge->size() < n_splits) {
        ready_edge->push_back(NULL);
    }
    for (int s = 0; ready_edge != NULL && s < n_splits; s++) {
        ggml_backend_event_t & ev = ready_edge->at(s);
        ggml_backend_dev_t dev = sched->backends[splits[s].backend_id]->device;
        if (ev != NULL && ev->device == dev) {
            continue;
        }
        if (ev == NULL && dev->iface.event_new == NULL) {
            continue;
        }
        if (ev != NULL) {

            ggml_backend_event_synchronize(ev);
            ggml_backend_event_free(ev);
        }
        ev = ggml_backend_event_new(dev);
    }
    for (int p = 0; p < n_splits; p++) {
        for (auto & push : pushes[p]) {
            push.ready_edge = ready_edge != NULL ? ready_edge->at(p) : NULL;
        }
        for (auto & dep : deps[p]) {
            dep.ready_edge = ready_edge != NULL ? ready_edge->at(dep.producer_split_id) : NULL;
        }
    }

    std::vector<size_t> staging_need;
    ggml_backend_sched_staging_need(sched, staging_need);

    for (int b = 0; b < sched->n_backends; b++) {
        if (!ggml_backend_sched_staging_grow(sched, b, staging_need[b])) {
            return GGML_STATUS_ALLOC_FAILED;
        }
    }

    std::vector<uint8_t *> staging_entry(sched->n_backends, nullptr);
    std::vector<size_t>    staging_used(sched->n_backends, 0);
    for (int b = 0; b < sched->n_backends; b++) {
        if (sched->staging[b].buf != NULL) {
            staging_entry[b] = (uint8_t *) ggml_backend_buffer_get_base(sched->staging[b].buf) +
                    (size_t) entry * sched->staging[b].size;
        }
    }

    for (int b = 0; b < sched->n_backends; b++) {
        if (staging_need[b] == 0 || sched->staging[b].done[entry] == NULL) {
            continue;
        }
        ggml_backend_event_synchronize(sched->staging[b].done[entry]);
    }

    std::vector<uint64_t> watermark(sched->n_backends, 0);
    for (int b = 0; b < sched->n_backends; b++) {
        watermark[b] = ggml_backend_sched_worker_posted(sched, b);
    }

    auto error = std::make_shared<std::atomic<int>>((int) GGML_STATUS_SUCCESS);

    if (sched->pipeline_stage >= 0) {
        sched->stages[sched->pipeline_stage].error = error;
    }

    std::vector<uint64_t> last_seq(sched->n_backends, 0);
    std::vector<uint64_t> producer_seq(n_splits, 0);

    int prev_backend_id = -1;

    std::unique_ptr<std::function<void()>> before(sched->pipeline_before_fn);
    sched->pipeline_before_fn = nullptr;
    for (int split_id = 0; split_id < n_splits; split_id++) {
        struct ggml_backend_sched_split * split = &splits[split_id];
        const int backend_id = split->backend_id;
        ggml_backend_t backend = sched->backends[backend_id];

        if (before && backend_id == sched->pipeline_before_backend) {
            if (on_main[split_id]) {
                ggml_backend_sched_wait_submitted(sched, backend);
                (*before)();
            } else {
                ggml_backend_sched_worker_post(sched, backend_id, std::move(*before));
            }
            before.reset();
        }
        if (on_main[split_id]) {
            if (async_reclaim) {
                ggml_backend_event_t done = sched->stages[entry].done[backend_id];
                if (done != NULL) {
                    ggml_backend_event_synchronize(done);
                }
            }

            for (int b = 0; b < sched->n_backends; b++) {
                if (last_seq[b] > 0) {
                    ggml_backend_sched_worker_wait_done(sched, b, last_seq[b]);
                }
            }
            enum ggml_status ec = ggml_backend_sched_compute_split_sync(sched, split_id, prev_backend_id);
            if (ec != GGML_STATUS_SUCCESS) {

                ggml_backend_sched_workers_drain(sched);
                return ec;
            }

            ggml_backend_sched_push_split_outputs(sched, backend, copy_id, pushes[split_id], watermark);
            continue;
        }

        std::vector<struct ggml_backend_sched_staging_copy> split_staging;
        for (int i = 0; i < split->n_inputs; i++) {
            struct ggml_tensor * input = split->inputs[i];
            if (!ggml_backend_sched_is_user_input(input)) {
                continue;
            }
            struct ggml_tensor * input_cpy = tensor_copy(input, backend_id, copy_id);

            const size_t size = ggml_nbytes(input);
            uint8_t * dst = staging_entry[backend_id] + staging_used[backend_id];
            if (input->buffer != NULL && ggml_backend_buffer_is_host(input->buffer)) {
                memcpy(dst, input->data, size);
            } else {

                ggml_backend_tensor_get(input, dst, 0, size);
            }
            split_staging.push_back({ input_cpy, staging_used[backend_id], size });
            staging_used[backend_id] += size;
        }

        std::vector<struct ggml_backend_sched_consumer_dep> split_deps = deps[split_id];
        for (auto & dep : split_deps) {
            dep.producer_seq = producer_seq[dep.producer_split_id];
        }

        const bool wait_prev = split->n_inputs == 0 && prev_backend_id >= 0 && prev_backend_id != backend_id;
        const int prev_backend = prev_backend_id;
        const uint64_t prev_seq = wait_prev ? last_seq[prev_backend] : 0;

        struct ggml_cgraph graph = split->graph;
        std::vector<struct ggml_backend_sched_push_copy>    split_pushes = std::move(pushes[split_id]);
        std::vector<struct ggml_backend_sched_const_input>  split_consts = std::move(consts[split_id]);
        uint8_t * split_staging_entry = staging_entry[backend_id];
        ggml_backend_event_t staging_done = sched->staging[backend_id].done[entry];

        ggml_backend_event_t stage_done = sched->pipeline_stage >= 0 ? sched->stages[sched->pipeline_stage].done[backend_id] : NULL;

        int descriptor_lane = 0;
        if (ggml_backend_is_meta(backend)) {
            const int group_index = ggml_backend_meta_dev_domain(ggml_backend_get_device(backend));
            if (group_index >= 0) {
                GGML_ASSERT(group_index < 2 && copy_id < 2);
                descriptor_lane = 1 + 2*group_index + copy_id;
            }
        }
        const uint64_t seq = ggml_backend_sched_worker_post(sched, backend_id, [=]() mutable {
            struct restore_lane { int previous; ~restore_lane(){ ggml_backend_meta_set_descriptor_lane(previous); } };
            restore_lane restore{ggml_backend_meta_set_descriptor_lane(descriptor_lane)};
            if (async_reclaim && stage_done != NULL) {
                ggml_backend_event_synchronize(stage_done);
            }

            for (const auto & c : split_staging) {
                ggml_backend_tensor_set_async(backend, c.dst, split_staging_entry + c.offset, 0, c.size);
            }
            if (!split_staging.empty() && staging_done != NULL) {
                ggml_backend_event_record(staging_done, backend);
            }

            if (wait_prev) {
                if (prev_seq > 0) {
                    ggml_backend_sched_worker_wait_done(sched, prev_backend, prev_seq);
                }
                if (sched->events[prev_backend][copy_id] != NULL) {
                    ggml_backend_event_synchronize(sched->events[prev_backend][copy_id]);
                } else {
                    ggml_backend_synchronize(sched->backends[prev_backend]);
                }
            }

            for (const auto & dep : split_deps) {
                if (dep.producer_seq > 0) {
                    ggml_backend_sched_worker_wait_done(sched, dep.producer_backend_id, dep.producer_seq);
                }
                if (dep.ready_edge != NULL) {
                    ggml_backend_event_wait(backend, dep.ready_edge);
                } else {

                    ggml_backend_synchronize(sched->backends[dep.producer_backend_id]);
                }
            }

            for (const auto & c : split_consts) {
                if (ggml_backend_sched_is_host_weight(c.src) &&
                        ggml_backend_sched_input_root(c.src)->op == GGML_OP_NONE && backend->iface.set_tensor_async != NULL) {
                    GGML_ASSERT(ggml_are_same_layout(c.src, c.dst));
                    ggml_backend_tensor_set_async(backend, c.dst, c.src->data, 0, ggml_nbytes(c.src));
                } else {
                    ggml_backend_tensor_copy_async(c.backend, backend, c.src, c.dst);
                }
            }

            const enum ggml_status ec = ggml_backend_graph_compute_async(backend, &graph);

            if (ec != GGML_STATUS_SUCCESS) {
                error->store((int) ec);
                return;
            }

            ggml_backend_sched_push_split_outputs(sched, backend, copy_id, split_pushes, watermark);

            if (sched->events[backend_id][copy_id] != NULL) {
                ggml_backend_event_record(sched->events[backend_id][copy_id], backend);
            }

            if (stage_done != NULL) {
                ggml_backend_event_record(stage_done, backend);
            }
        });

        last_seq[backend_id] = seq;
        producer_seq[split_id] = seq;
        prev_backend_id = backend_id;
    }

    if (sched->pipeline_stage < 0) {
        ggml_backend_sched_workers_drain(sched);

        sched->pipeline_post_stage = -1;

        const int ec = error->load();
        if (ec != (int) GGML_STATUS_SUCCESS) {
            return (enum ggml_status) ec;
        }
    }

    if (sched->pipeline_stage >= 0) {
        struct ggml_backend_sched_stage * stage = &sched->stages[sched->pipeline_stage];
        for (int b = 0; b < sched->n_backends; b++) {
            stage->backend_seq[b] = last_seq[b];
        }
    }

    return GGML_STATUS_SUCCESS;
}

enum ggml_status ggml_backend_sched_compute_splits(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);

    if (sched->n_stages > 1 && !sched->callback_eval && ggml_backend_sched_has_workers(sched)) {
        return ggml_backend_sched_compute_splits_pipeline(sched);
    }

    sched->n_prefetched = 0;
    sched->prefetch_split = -1;

    int prev_backend_id = -1;

    for (int split_id = 0; split_id < sched->n_splits; split_id++) {
        enum ggml_status ec = ggml_backend_sched_compute_split_sync(sched, split_id, prev_backend_id);
        if (ec != GGML_STATUS_SUCCESS) {
            return ec;
        }
    }

    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_sched_worker_loop(struct ggml_backend_sched_worker * w) {
    while (true) {
        std::function<void()> fn;
        {
            std::unique_lock<std::mutex> lock(w->mtx);
            w->cv.wait(lock, [w]() { return w->stop || !w->tasks.empty(); });
            if (w->stop && w->tasks.empty()) {
                return;
            }
            fn = std::move(w->tasks.front());
            w->tasks.pop_front();
        }
        fn();
        {
            std::lock_guard<std::mutex> lock(w->mtx);
            w->n_done++;
        }
        w->cv_done.notify_all();
    }
}

ggml_backend_sched_t ggml_backend_sched_new(
        ggml_backend_t * backends,
        ggml_backend_buffer_type_t * bufts,
        int n_backends,
        size_t graph_size,
        bool parallel,
        bool op_offload) {
    GGML_ASSERT(n_backends > 0);
    GGML_ASSERT(n_backends <= GGML_SCHED_MAX_BACKENDS);
    GGML_ASSERT(ggml_backend_dev_type(ggml_backend_get_device(backends[n_backends - 1])) == GGML_BACKEND_DEVICE_TYPE_CPU);

    struct ggml_backend_sched * sched = (ggml_backend_sched *) calloc(1, sizeof(struct ggml_backend_sched));

    const char * GGML_SCHED_DEBUG = getenv("GGML_SCHED_DEBUG");
    sched->debug = GGML_SCHED_DEBUG ? atoi(GGML_SCHED_DEBUG) : 0;

    sched->debug_realloc = 0;
#ifdef GGML_SCHED_NO_REALLOC
    sched->debug_realloc = 1;
#endif
    const char * GGML_SCHED_DEBUG_REALLOC = getenv("GGML_SCHED_DEBUG_REALLOC");
    sched->debug_realloc = GGML_SCHED_DEBUG_REALLOC ? atoi(GGML_SCHED_DEBUG_REALLOC) : sched->debug_realloc;

    sched->n_backends = n_backends;

    sched->n_copies = parallel ? 2 : 1;

    sched->n_stages = 1;
    sched->next_stage = 0;
    sched->oldest_stage = 0;
    sched->pipeline_stage = -1;
    sched->pipeline_post_stage = -1;
    sched->pipeline_last_ubatch_id = -1;

    sched->prefetch_split = -1;

    // initialize hash table
    // FIXME: needs to be size*2 to account for leafs (do it in graph_split instead)
    sched->hash_set    = ggml_hash_set_new(graph_size);
    sched->hv_tensor_backend_ids = (int *) malloc(sched->hash_set.size * sizeof(sched->hv_tensor_backend_ids[0]));
    sched->hv_tensor_copies      = (ggml_tensor **) malloc(sched->hash_set.size * sched->n_backends * sched->n_copies * sizeof(struct ggml_tensor *));

    const size_t ggml_sched_max_splits = graph_size; // at most there is one split for each node in the graph
    const size_t nodes_size = graph_size + ggml_sched_max_splits*GGML_SCHED_MAX_SPLIT_INPUTS*2;
    sched->node_backend_ids = (int *) calloc(nodes_size, sizeof(sched->node_backend_ids[0]));
    sched->leaf_backend_ids = (int *) calloc(nodes_size, sizeof(sched->leaf_backend_ids[0]));
    sched->prev_node_backend_ids = (int *) calloc(nodes_size, sizeof(sched->prev_node_backend_ids[0]));
    sched->prev_leaf_backend_ids = (int *) calloc(nodes_size, sizeof(sched->prev_leaf_backend_ids[0]));

    sched->graph_size      = 0;
    sched->prev_graph_size = 0;

    sched->context_buffer_size = ggml_sched_max_splits*GGML_SCHED_MAX_SPLIT_INPUTS*2*sizeof(struct ggml_tensor) + ggml_graph_overhead_custom(graph_size, false);
    sched->context_buffer = (char *) malloc(sched->context_buffer_size);

    const int initial_splits_capacity = 16;
    sched->splits = (ggml_backend_sched_split *) calloc(initial_splits_capacity, sizeof(sched->splits[0]));
    sched->splits_capacity = initial_splits_capacity;

    sched->graph_inputs_capacity = GGML_SCHED_MAX_SPLIT_INPUTS;
    sched->graph_inputs = (struct ggml_tensor **) calloc(sched->graph_inputs_capacity, sizeof(struct ggml_tensor *));

    for (int b = 0; b < n_backends; b++) {
        sched->backends[b] = backends[b];
        sched->bufts[b] = bufts ? bufts[b] : ggml_backend_get_default_buffer_type(backends[b]);
        GGML_ASSERT(ggml_backend_supports_buft(backends[b], sched->bufts[b]));

        if (sched->n_copies > 1) {
            for (int c = 0; c < sched->n_copies; c++) {
                sched->events[b][c] = ggml_backend_event_new(backends[b]->device);
            }
        }
    }

    sched->galloc = ggml_gallocr_new_n(sched->bufts, n_backends);
    sched->op_offload = op_offload;

    ggml_backend_sched_reset(sched);

    return sched;
}

void ggml_backend_sched_free(ggml_backend_sched_t sched) {
    if (sched == NULL) {
        return;
    }
    if (sched->workers != NULL) {

        for (auto & w : *sched->workers) {
            if (!w) {
                continue;
            }
            {
                std::lock_guard<std::mutex> lock(w->mtx);
                w->stop = true;
            }
            w->cv.notify_all();
            w->thread.join();
        }
        delete sched->workers;
        sched->workers = NULL;
    }

    if (sched->n_stages > 1) {
        sched->ctx                 = sched->stages[0].ctx;
        sched->context_buffer      = sched->stages[0].context_buffer;
        sched->context_buffer_size = sched->stages[0].context_buffer_size;
    }
    for (int b = 0; b < sched->n_backends; b++) {
        for (int c = 0; c < sched->n_copies; c++) {
            ggml_backend_event_free(sched->events[b][c]);
        }
        for (int i = 0; i < sched->upload_slots; ++i) {
            if (sched->upload_done[b][i]) {
                ggml_backend_event_synchronize(sched->upload_done[b][i]);
                ggml_backend_event_free(sched->upload_done[b][i]);
            }
        }
        ggml_backend_buffer_free(sched->inputs_staging[b]);
        ggml_backend_buffer_free(sched->staging[b].buf);
        for (int s = 0; s < GGML_SCHED_MAX_STAGES; s++) {
            ggml_backend_event_free(sched->staging[b].done[s]);
        }

        ggml_backend_event_free(sched->prefetch_events[b]);
    }
    for (int s = 0; s < GGML_SCHED_MAX_STAGES; s++) {
        for (int b = 0; b < sched->n_backends; b++) {
            ggml_backend_event_free(sched->stages[s].done[b]);
        }

        sched->stages[s].error.reset();

        if (s > 0) {
            ggml_free(sched->stages[s].ctx);
            free(sched->stages[s].context_buffer);
        }
        if (sched->stages[s].exchange_events != NULL) {
            for (ggml_backend_event_t ev : *sched->stages[s].exchange_events) {
                ggml_backend_event_free(ev);
            }
            delete sched->stages[s].exchange_events;
            sched->stages[s].exchange_events = NULL;
        }
    }
    if (sched->exchange_events != NULL) {
        for (ggml_backend_event_t ev : *sched->exchange_events) {
            ggml_backend_event_free(ev);
        }
        delete sched->exchange_events;
        sched->exchange_events = NULL;
    }
    ggml_gallocr_free(sched->galloc);
    ggml_free(sched->ctx);
    ggml_hash_set_free(&sched->hash_set);
    for (int i = 0; i < sched->splits_capacity; i++) {
        free(sched->splits[i].inputs);
        free(sched->splits[i].inputs_cpy_node);
        free(sched->splits[i].inputs_stage_offs);
        free(sched->splits[i].runs);
    }
    free(sched->splits);
    free(sched->graph_inputs);
    free(sched->hv_tensor_backend_ids);
    free(sched->hv_tensor_copies);
    free(sched->node_backend_ids);
    free(sched->leaf_backend_ids);
    free(sched->prev_node_backend_ids);
    free(sched->prev_leaf_backend_ids);
    free(sched->context_buffer);
    free(sched->graph.nodes);
    free(sched->graph.leafs);
    free(sched);
}

void ggml_backend_sched_workers_start(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    GGML_ASSERT(sched->n_copies > 1);

    if (sched->workers != NULL) {
        return;
    }

    sched->workers = new std::vector<std::unique_ptr<struct ggml_backend_sched_worker>>(sched->n_backends);
    for (int b = 0; b < sched->n_backends; b++) {

        if (ggml_backend_dev_type(ggml_backend_get_device(sched->backends[b])) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            continue;
        }
        auto worker = std::make_unique<struct ggml_backend_sched_worker>();
        struct ggml_backend_sched_worker * w = worker.get();
        sched->workers->at(b) = std::move(worker);
        w->thread = std::thread(ggml_backend_sched_worker_loop, w);
    }
}

uint64_t ggml_backend_sched_worker_post(ggml_backend_sched_t sched, int backend_id, std::function<void()> fn) {
    GGML_ASSERT(sched->workers != NULL);
    GGML_ASSERT(backend_id >= 0 && backend_id < (int) sched->workers->size());
    struct ggml_backend_sched_worker * w = sched->workers->at(backend_id).get();
    GGML_ASSERT(w != NULL && "backend has no submission worker");

    std::lock_guard<std::mutex> lock(w->mtx);
    w->tasks.push_back(std::move(fn));
    const uint64_t seq = ++w->n_posted;
    w->cv.notify_one();
    return seq;
}

void ggml_backend_sched_pipeline_before(ggml_backend_sched_t sched, int backend_id, std::function<void()> fn) {
    GGML_ASSERT(sched->pipeline_stage >= 0 && !sched->pipeline_before_fn);
    sched->pipeline_before_backend = backend_id;
    sched->pipeline_before_fn = new std::function<void()>(std::move(fn));
}

void ggml_backend_sched_tensor_get_async(ggml_backend_sched_t sched, ggml_backend_t backend,
        ggml_tensor * tensor, void * dst, size_t offset, size_t size) {
    GGML_ASSERT(sched && backend && tensor);
    if (!size) {
        return;
    }
    const int id = ggml_backend_sched_get_tensor_backend_id(sched, tensor);
    GGML_ASSERT(id >= 0 && id < sched->n_backends && sched->backends[id] == backend);
    const int stage = sched->pipeline_post_stage;
    if (stage >= 0 && sched->stages[stage].allocation_lane && ggml_backend_is_meta(backend)) {
        ggml_backend_sched_post_task(sched, id, ggml_backend_meta_bind_output_read(backend, tensor,
                sched->stages[stage].allocation_lane, dst, offset, size));
    } else {
        ggml_backend_sched_post_task(sched, id, [=] { ggml_backend_tensor_get_async(backend, tensor, dst, offset, size); });
    }
}

void ggml_backend_sched_post_task(ggml_backend_sched_t sched, int backend_id, std::function<void()> fn) {
    GGML_ASSERT(sched);
    GGML_ASSERT(backend_id >= 0 && backend_id < sched->n_backends);

    if (sched->workers == NULL || sched->pipeline_post_stage < 0) {

        fn();
        return;
    }
    struct ggml_backend_sched_worker * w = sched->workers->at(backend_id).get();
    if (w == NULL) {

        fn();
        return;
    }

    const int post_stage = sched->pipeline_post_stage;
    ggml_backend_event_t done = sched->stages[post_stage].done[backend_id];
    ggml_backend_t backend = sched->backends[backend_id];
    const uint64_t seq = ggml_backend_sched_worker_post(sched, backend_id, [fn = std::move(fn), done, backend]() {
        fn();
        if (done != NULL) {
            ggml_backend_event_record(done, backend);
        }
    });

    sched->stages[post_stage].backend_seq[backend_id] = seq;
}

static uint64_t ggml_backend_sched_worker_posted(ggml_backend_sched_t sched, int backend_id) {
    if (sched->workers == NULL) {
        return 0;
    }
    struct ggml_backend_sched_worker * w = sched->workers->at(backend_id).get();
    if (w == NULL) {
        return 0;
    }

    std::lock_guard<std::mutex> lock(w->mtx);
    return w->n_posted;
}

void ggml_backend_sched_worker_wait_done(ggml_backend_sched_t sched, int backend_id, uint64_t seq) {
    GGML_ASSERT(sched->workers != NULL);
    struct ggml_backend_sched_worker * w = sched->workers->at(backend_id).get();
    GGML_ASSERT(w != NULL);

    std::unique_lock<std::mutex> lock(w->mtx);
    w->cv_done.wait(lock, [w, seq]() { return w->n_done >= seq; });
}

void ggml_backend_sched_workers_drain(ggml_backend_sched_t sched) {
    if (sched->workers == NULL) {
        return;
    }
    for (size_t b = 0; b < sched->workers->size(); b++) {
        struct ggml_backend_sched_worker * w = sched->workers->at(b).get();
        if (w == NULL) {
            continue;
        }
        std::unique_lock<std::mutex> lock(w->mtx);
        w->cv_done.wait(lock, [w]() { return w->n_done >= w->n_posted; });
    }
}

bool ggml_backend_sched_has_workers(ggml_backend_sched_t sched) {
    if (sched->workers == NULL) {
        return false;
    }
    for (const auto & w : *sched->workers) {
        if (w) {
            return true;
        }
    }
    return false;
}

void ggml_backend_sched_wait_submitted(ggml_backend_sched_t sched, ggml_backend_t backend) {
    if (sched == NULL || sched->workers == NULL) {
        return;
    }

    for (int b = 0; b < sched->n_backends; b++) {
        if (sched->backends[b] != backend) {
            continue;
        }
        struct ggml_backend_sched_worker * w = sched->workers->at(b).get();
        if (w == NULL) {
            return;
        }

        std::unique_lock<std::mutex> lock(w->mtx);
        w->cv_done.wait(lock, [w]() { return w->n_done >= w->n_posted; });
        return;
    }
}

void ggml_backend_sched_reset(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    // reset state for the next run
    if (!sched->is_reset) {
        ggml_hash_set_reset(&sched->hash_set);
        memset(sched->hv_tensor_backend_ids, -1, sched->hash_set.size * sizeof(sched->hv_tensor_backend_ids[0]));
        memset(sched->hv_tensor_copies,       0, sched->hash_set.size * sched->n_backends * sched->n_copies * sizeof(struct ggml_tensor *));
        sched->is_reset = true;
    }
    sched->is_alloc = false;
}

void ggml_backend_sched_reserve_size(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph, size_t * sizes) {
    GGML_ASSERT(sched);
    GGML_ASSERT((int)sched->hash_set.size >= measure_graph->n_nodes + measure_graph->n_leafs);
    GGML_ASSERT(sizes);

    ggml_backend_sched_reset(sched);

    ggml_backend_sched_synchronize(sched);

    ggml_backend_sched_split_graph(sched, measure_graph);

    ggml_gallocr_reserve_n_size(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids, sizes);
}

bool ggml_backend_sched_reserve(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph) {
    GGML_ASSERT(sched);
    GGML_ASSERT((int)sched->hash_set.size >= measure_graph->n_nodes + measure_graph->n_leafs);

    ggml_backend_sched_synchronize(sched);

    ggml_backend_sched_split_graph(sched, measure_graph);

    if (!ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids)) {
        return false;
    }

    std::vector<size_t> staging_need;
    ggml_backend_sched_staging_need(sched, staging_need);
    for (int b = 0; b < sched->n_backends; b++) {
        sched->staging_reserve[b] = std::max(sched->staging_reserve[b], staging_need[b]);
        if (sched->n_stages > 1 && ggml_backend_sched_has_workers(sched) &&
                sched->staging_reserve[b] > sched->staging[b].size) {
            if (!ggml_backend_sched_staging_grow(sched, b, sched->staging_reserve[b])) {
                return false;
            }
        }
    }

    std::vector<size_t> stage_need;
    ggml_backend_sched_upload_reserve(sched, stage_need);
    for (int b = 0; b < sched->n_backends; b++) {
        sched->inputs_stage_reserve[b] = std::max(sched->inputs_stage_reserve[b], stage_need[b]);
        if (!ggml_backend_sched_inputs_staging_grow(sched, b, sched->inputs_stage_reserve[b])) {
            return false;
        }
    }

    ggml_backend_sched_reset(sched);

    return true;
}

bool ggml_backend_sched_alloc_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    GGML_ASSERT(sched);
    GGML_ASSERT((int)sched->hash_set.size >= graph->n_nodes + graph->n_leafs);
    GGML_ASSERT(!sched->is_alloc);

    sched->cur_copy = sched->next_copy;
    sched->next_copy = (sched->next_copy + 1) % sched->n_copies;

    ggml_backend_sched_split_graph(sched, graph);

    if (!ggml_backend_sched_alloc_splits(sched)) {
        return false;
    }

    sched->is_alloc = true;

    return true;
}

enum ggml_status ggml_backend_sched_graph_compute(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    enum ggml_status err = ggml_backend_sched_graph_compute_async(sched, graph);
    ggml_backend_sched_synchronize(sched);
    return err;
}

enum ggml_status ggml_backend_sched_graph_compute_async(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    GGML_ASSERT(sched);
    if (!sched->is_reset && !sched->is_alloc) {
        ggml_backend_sched_reset(sched);
    }

    if (!sched->is_alloc) {
        if (!ggml_backend_sched_alloc_graph(sched, graph)) {
            return GGML_STATUS_ALLOC_FAILED;
        }
    }

    return ggml_backend_sched_compute_splits(sched);
}

void ggml_backend_sched_synchronize(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    for (int i = 0; i < sched->n_backends; i++) {
        ggml_backend_synchronize(sched->backends[i]);
    }
    if (!sched->is_alloc) {
        // if the graph is not already allocated, always use copy 0 after a synchronization
        // this ensures that during generation the same copy is used every time,
        // which avoids changes in the graph that could cause CUDA or other graphs to be disabled
        sched->next_copy = 0;
    }
}

void ggml_backend_sched_set_eval_callback(ggml_backend_sched_t sched, ggml_backend_sched_eval_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_eval = callback;
    sched->callback_eval_user_data = user_data;
}

void ggml_backend_sched_set_upload_slots(ggml_backend_sched_t sched, int slots) {
    GGML_ASSERT(sched->n_stages == 1 && slots > 0 && slots <= 64 && !sched->upload_slots);
    sched->upload_slots = slots;
}

void ggml_backend_sched_set_async_inputs(ggml_backend_sched_t sched, bool async_inputs) {
    GGML_ASSERT(sched);
    sched->async_inputs = async_inputs;
}

void ggml_backend_sched_set_inputs_event(ggml_backend_sched_t sched, ggml_backend_t backend, ggml_backend_event_t event) {
    GGML_ASSERT(sched);
    for (int b = 0; b < sched->n_backends; b++) {
        if (sched->backends[b] == backend) {
            sched->ev_inputs[b] = event;
            return;
        }
    }
    GGML_ABORT("%s: backend is not part of the scheduler", __func__);
}

void ggml_backend_sched_set_copy_callback(ggml_backend_sched_t sched, ggml_backend_sched_copy_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_copy = callback;
    sched->callback_copy_user_data = user_data;
}

void ggml_backend_sched_set_realloc_callback(ggml_backend_sched_t sched, ggml_backend_sched_realloc_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_realloc = callback;
    sched->callback_realloc_user_data = user_data;
}

int ggml_backend_sched_get_n_splits(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_splits;
}

int ggml_backend_sched_get_n_copies(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_copies;
}

int ggml_backend_sched_get_n_stages(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_stages;
}

int ggml_backend_sched_get_n_backends(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_backends;
}

ggml_backend_t ggml_backend_sched_get_backend(ggml_backend_sched_t sched, int i) {
    GGML_ASSERT(sched);
    GGML_ASSERT(i >= 0 && i < sched->n_backends);
    return sched->backends[i];
}

ggml_backend_buffer_type_t ggml_backend_sched_get_buffer_type(ggml_backend_sched_t sched, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);

    return sched->bufts[backend_index];
}

size_t ggml_backend_sched_get_buffer_size(ggml_backend_sched_t sched, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);

    return ggml_gallocr_get_buffer_size(sched->galloc, backend_index);
}

ggml_backend_buffer_t ggml_backend_sched_get_buffer(ggml_backend_sched_t sched, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    if (backend_index < 0 || backend_index >= sched->n_backends) {
        return NULL;
    }

    return ggml_gallocr_get_buffer(sched->galloc, backend_index);
}

void ggml_backend_sched_set_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);
    tensor_backend_id(node) = backend_index;
    SET_CAUSE(node, "usr");
    sched->is_reset = false;
}

ggml_backend_t ggml_backend_sched_get_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node) {
    GGML_ASSERT(sched);
    int backend_index = tensor_backend_id(node);
    if (backend_index == -1) {
        return NULL;
    }
    return sched->backends[backend_index];
}

int ggml_backend_sched_get_tensor_backend_id(ggml_backend_sched_t sched, struct ggml_tensor * node) {
    GGML_ASSERT(sched);
    return tensor_backend_id(node);
}

// utils

bool ggml_op_alloc_size_may_expand(enum ggml_op op) {
    switch (op) {
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_CUMSUM:
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
        case GGML_OP_SEQ_GATHER:
        case GGML_OP_QSA_SELECT:
            return true;
        default:
            return false;
    }
}

enum ggml_status ggml_backend_view_init(struct ggml_tensor * tensor) {
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->buffer == NULL);
    GGML_ASSERT(tensor->view_src != NULL);
    GGML_ASSERT(tensor->view_src->buffer != NULL);
    GGML_ASSERT(tensor->view_src->data != NULL);

    tensor->buffer = tensor->view_src->buffer;
    tensor->data = (char *)tensor->view_src->data + tensor->view_offs;
    return ggml_backend_buffer_init_tensor(tensor->buffer, tensor);
}

enum ggml_status ggml_backend_tensor_alloc(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, void * addr) {
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->buffer == NULL);
    GGML_ASSERT(tensor->data == NULL);
    GGML_ASSERT(tensor->view_src == NULL);
    GGML_ASSERT(addr >= ggml_backend_buffer_get_base(buffer));
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer) ||
        (char *) addr + ggml_backend_buffer_get_alloc_size(buffer, tensor) <=
        (char *) ggml_backend_buffer_get_base(buffer) + ggml_backend_buffer_get_size(buffer));

    tensor->buffer = buffer;
    tensor->data = addr;
    return ggml_backend_buffer_init_tensor(buffer, tensor);
}

static struct ggml_tensor * graph_copy_dup_tensor(struct ggml_hash_set hash_set, struct ggml_tensor ** node_copies,
    struct ggml_context * ctx_allocated, struct ggml_context * ctx_unallocated, struct ggml_tensor * src) {

    GGML_ASSERT(src != NULL);
    GGML_ASSERT(src->data && "graph must be allocated");

    size_t id = ggml_hash_insert(&hash_set, src);
    if (id == GGML_HASHSET_ALREADY_EXISTS) {
        return node_copies[ggml_hash_find(&hash_set, src)];
    }

    struct ggml_tensor * dst = ggml_dup_tensor_layout(src->data && !src->view_src ? ctx_allocated : ctx_unallocated, src);
    if (src->view_src != NULL) {
        dst->view_src = graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, src->view_src);
        dst->view_offs = src->view_offs;
    }
    dst->op = src->op;
    dst->flags = src->flags;
    memcpy(dst->op_params, src->op_params, sizeof(dst->op_params));
    ggml_set_name(dst, src->name);

    // copy src
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        struct ggml_tensor * s = src->src[i];
        if (s == NULL) {
            continue;
        }
        dst->src[i] = graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, s);
    }

    node_copies[id] = dst;
    return dst;
}

static void graph_copy_init_tensor(struct ggml_hash_set * hash_set, struct ggml_tensor ** node_copies, bool * node_init, struct ggml_tensor * src) {
    size_t id = ggml_hash_find(hash_set, src);
    if (node_init[id]) {
        return;
    }
    node_init[id] = true;

    struct ggml_tensor * dst = node_copies[id];
    if (dst->view_src != NULL) {
        graph_copy_init_tensor(hash_set, node_copies, node_init, src->view_src);
        enum ggml_status status = ggml_backend_view_init(dst);
        GGML_ASSERT(status == GGML_STATUS_SUCCESS);
    }
    else {
        ggml_backend_tensor_copy(src, dst);
    }

    // init src
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        struct ggml_tensor * s = src->src[i];
        if (s == NULL) {
            continue;
        }
        graph_copy_init_tensor(hash_set, node_copies, node_init, s);
    }
}

struct ggml_backend_graph_copy ggml_backend_graph_copy(ggml_backend_t backend, struct ggml_cgraph * graph) {
    GGML_ASSERT(graph);
    struct ggml_hash_set hash_set = ggml_hash_set_new(graph->visited_hash_set.size);
    struct ggml_tensor ** node_copies = (ggml_tensor **) calloc(hash_set.size, sizeof(node_copies[0])); // NOLINT
    bool * node_init = (bool *) calloc(hash_set.size, sizeof(node_init[0]));

    struct ggml_init_params params = {
        /* .mem_size   = */ ggml_tensor_overhead()*hash_set.size + ggml_graph_overhead_custom(graph->size, false),
        /* .mem_buffer = */ NULL,
        /* .no_alloc   = */ true
    };

    struct ggml_context * ctx_allocated = ggml_init(params);
    struct ggml_context * ctx_unallocated = ggml_init(params);

    if (ctx_allocated == NULL || ctx_unallocated == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate context for graph copy\n", __func__);
        ggml_hash_set_free(&hash_set);
        free(node_copies);
        free(node_init);
        ggml_free(ctx_allocated);
        ggml_free(ctx_unallocated);
        return {
            /* .buffer           = */ NULL,
            /* .ctx_allocated    = */ NULL,
            /* .ctx_unallocated  = */ NULL,
            /* .graph            = */ NULL,
        };
    }

    // dup nodes
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, node);
    }

    // allocate nodes
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx_allocated, backend);
    if (buffer == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate buffer for graph copy\n", __func__);
        ggml_hash_set_free(&hash_set);
        free(node_copies);
        free(node_init);
        ggml_free(ctx_allocated);
        ggml_free(ctx_unallocated);
        return {
            /* .buffer           = */ NULL,
            /* .ctx_allocated    = */ NULL,
            /* .ctx_unallocated  = */ NULL,
            /* .graph            = */ NULL,
        };
    }

    //printf("copy buffer size: %zu MB\n", ggml_backend_buffer_get_size(buffer) / 1024 / 1024);

    // copy data and init views
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        graph_copy_init_tensor(&hash_set, node_copies, node_init, node);
    }

    // build graph copy
    struct ggml_cgraph * graph_copy = ggml_new_graph_custom(ctx_allocated, graph->size, false);
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct ggml_tensor * node_copy = node_copies[ggml_hash_find(&hash_set, node)];
        graph_copy->nodes[i] = node_copy;
    }
    graph_copy->n_nodes = graph->n_nodes;

    ggml_hash_set_free(&hash_set);
    free(node_copies);
    free(node_init);

    return {
        /* .buffer           = */ buffer,
        /* .ctx_allocated    = */ ctx_allocated,
        /* .ctx_unallocated  = */ ctx_unallocated,
        /* .graph            = */ graph_copy,
    };
}

void ggml_backend_graph_copy_free(struct ggml_backend_graph_copy copy) {
    ggml_backend_buffer_free(copy.buffer);
    ggml_free(copy.ctx_allocated);
    ggml_free(copy.ctx_unallocated);
}

bool ggml_backend_compare_graph_backend(ggml_backend_t backend1, ggml_backend_t backend2, struct ggml_cgraph * graph, ggml_backend_eval_callback callback, void * user_data, struct ggml_tensor const * const * test_nodes, size_t num_test_nodes) {
    struct ggml_backend_graph_copy copy = ggml_backend_graph_copy(backend2, graph);
    if (copy.buffer == NULL) {
        return false;
    }

    struct ggml_cgraph * g1 = graph;
    struct ggml_cgraph * g2 = copy.graph;

    assert(g1->n_nodes == g2->n_nodes);

    if (num_test_nodes != 0) {
        GGML_ASSERT(test_nodes);
        // Compute the whole graph and only test the output for specific tensors
        ggml_backend_graph_compute(backend1, g1);
        ggml_backend_graph_compute(backend2, g2);

        bool verified = false;
        for (int i = 0; i < g1->n_nodes; i++) {
            for (size_t j = 0; j < num_test_nodes; ++j) {
                if (g1->nodes[i] == test_nodes[j]) {
                    callback(i, g1->nodes[i], g2->nodes[i], user_data);
                    verified = true;
                }
            }
        }
        GGML_ASSERT(verified);
    } else {
        for (int i = 0; i < g1->n_nodes; i++) {
            struct ggml_tensor * t1 = g1->nodes[i];
            struct ggml_tensor * t2 = g2->nodes[i];

            assert(t1->op == t2->op && ggml_are_same_layout(t1, t2));

            struct ggml_cgraph g1v = ggml_graph_view(g1, i, i + 1);
            struct ggml_cgraph g2v = ggml_graph_view(g2, i, i + 1);

            ggml_backend_graph_compute(backend1, &g1v);
            ggml_backend_graph_compute(backend2, &g2v);

            if (ggml_is_view_op(t1->op)) {
                continue;
            }

            // compare results, calculate rms etc
            if (!callback(i, t1, t2, user_data)) {
                break;
            }
        }
    }
    ggml_backend_graph_copy_free(copy);

    return true;
}

// CPU backend - buffer

static void * ggml_backend_cpu_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    uintptr_t data = (uintptr_t)buffer->context;

    // align the buffer
    if (data % TENSOR_ALIGNMENT != 0) {
        data = GGML_PAD(data, TENSOR_ALIGNMENT);
    }

    return (void *)data;
}

static void ggml_backend_cpu_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    ggml_aligned_free(buffer->context, buffer->size);
}

static void ggml_backend_cpu_buffer_memset_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memset((char *)tensor->data + offset, value, size);

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memcpy((char *)tensor->data + offset, data, size);

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_get_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memcpy(data, (const char *)tensor->data + offset, size);

    GGML_UNUSED(buffer);
}

static bool ggml_backend_cpu_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(src);
    if (ggml_backend_buffer_is_host(src->buffer)) {
        memcpy(dst->data, src->data, ggml_nbytes(src));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    memset(buffer->context, value, buffer->size);
}

static const struct ggml_backend_buffer_i ggml_backend_cpu_buffer_i = {
    /* .free_buffer     = */ ggml_backend_cpu_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cpu_buffer_get_base,
    /* .init_tensor     = */ NULL, // no initialization required
    /* .memset_tensor   = */ ggml_backend_cpu_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cpu_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cpu_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_cpu_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cpu_buffer_clear,
    /* .reset           = */ NULL,
};

static const struct ggml_backend_buffer_i ggml_backend_cpu_buffer_from_ptr_i = {
    /* .free_buffer     = */ NULL, // ptr is not owned by the buffer, so it does not need to be freed
    /* .get_base        = */ ggml_backend_cpu_buffer_get_base,
    /* .init_tensor     = */ NULL, // no initialization required
    /* .memset_tensor   = */ ggml_backend_cpu_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cpu_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cpu_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_cpu_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cpu_buffer_clear,
    /* .reset           = */ NULL,
};

// CPU backend buffer type

// this buffer type is defined here to make it available to all backends

static const char * ggml_backend_cpu_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_t ggml_backend_cpu_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * data = ggml_aligned_malloc(size);

    if (data == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate buffer of size %zu\n", __func__, size);
        return NULL;
    }

    return ggml_backend_buffer_init(buft, ggml_backend_cpu_buffer_i, data, size);
}

static size_t ggml_backend_cpu_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return TENSOR_ALIGNMENT;

    GGML_UNUSED(buft);
}

static bool ggml_backend_cpu_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return true;

    GGML_UNUSED(buft);
}

ggml_backend_buffer_type_t ggml_backend_cpu_buffer_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type = {
        /* .iface   = */ {
            /* .get_name            = */ ggml_backend_cpu_buffer_type_get_name,
            /* .alloc_buffer        = */ ggml_backend_cpu_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type_get_alignment,
            /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size      = */ NULL, // defaults to ggml_nbytes
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type_is_host,
        },
        /* .device  = */ NULL, // FIXME ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ NULL,
    };

    return &ggml_backend_cpu_buffer_type;
}

static const char * ggml_backend_cpu_buffer_from_ptr_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU_Mapped";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_type_t ggml_backend_cpu_buffer_from_ptr_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type = {
        /* .iface   = */ {
            /* .get_name            = */ ggml_backend_cpu_buffer_from_ptr_type_get_name,
            /* .alloc_buffer        = */ ggml_backend_cpu_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type_get_alignment,
            /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size      = */ NULL, // defaults to ggml_nbytes
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type_is_host,
        },
        /* .device  = */ NULL, // FIXME ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ NULL,
    };

    return &ggml_backend_cpu_buffer_type;
}

ggml_backend_buffer_t ggml_backend_cpu_buffer_from_ptr(void * ptr, size_t size) {
    GGML_ASSERT((uintptr_t)ptr % TENSOR_ALIGNMENT == 0 && "buffer pointer must be aligned");
    return ggml_backend_buffer_init(ggml_backend_cpu_buffer_from_ptr_type(), ggml_backend_cpu_buffer_from_ptr_i, ptr, size);
}

namespace ggml_rebind {

bool pack(ggml_backend_buffer_type_t type, const std::vector<ggml_tensor *> & tensors,
        std::vector<allocation> & result, size_t & bytes) {
    if (!type) return false;
    const size_t alignment = ggml_backend_buft_get_alignment(type);
    if (!alignment) return false;
    constexpr size_t max = std::numeric_limits<size_t>::max();
    std::vector<allocation> out;
    out.reserve(tensors.size());
    size_t end = 0;
    for (auto * t : tensors) {
        if (!t || t->view_src || t->data || t->buffer) return false;
        const size_t pad = (alignment - end % alignment) % alignment;
        const size_t size = ggml_backend_buft_get_alloc_size(type, t);
        if (!size || pad > max - end || size > max - end - pad) return false;
        end += pad;
        out.push_back({t, end, size});
        end += size;
    }
    result = std::move(out);
    bytes = end;
    return true;
}

view_ptr bind(ggml_backend_buffer_t owner, make_view create, size_t bytes,
        const std::vector<allocation> & layout) {
    if (!owner || !create || !bytes) return {};
    size_t end = 0;
    const auto type = ggml_backend_buffer_get_type(owner);
    const auto align = ggml_backend_buft_get_alignment(type);
    if (!align) return {};
    for (const auto & a : layout) {
        if (!a.tensor || a.tensor->view_src || a.tensor->buffer || a.tensor->data ||
                a.offset < end || a.offset > bytes || a.offset % align != 0 ||
                a.bytes != ggml_backend_buft_get_alloc_size(type, a.tensor) ||
                !a.bytes || a.bytes > bytes - a.offset) return {};
        end = a.offset + a.bytes;
    }
    view_ptr view(create(owner, 0, bytes));
    if (!view) return {};
    auto * base = static_cast<char *>(ggml_backend_buffer_get_base(view.get()));
    if (!base) return {};
    for (size_t i = 0; i < layout.size(); ++i) {
        const auto & a = layout[i];
        if (ggml_backend_tensor_alloc(view.get(), a.tensor, base + a.offset) != GGML_STATUS_SUCCESS) {
            for (size_t j = 0; j <= i; ++j) {
                layout[j].tensor->buffer = nullptr;
                layout[j].tensor->data = nullptr;
            }
            return {};
        }
    }
    return view;
}

bool make_rank_arena(ggml_backend_buffer_type_t type, make_view create,
        const interval_layout & first, const interval_layout & second, rank_arena & out) {
    if (!type || !create || out.owner || out.stage_sets[0] || out.stage_sets[1] || !first.bytes || !second.bytes) return false;
    rank_arena result;
    result.owner.reset(ggml_backend_buft_alloc_buffer(type, first.bytes > second.bytes ? first.bytes : second.bytes));
    if (!result.owner) return false;
    result.stage_sets[0] = bind(result.owner.get(), create, first.bytes, first.tensors);
    if (!result.stage_sets[0]) return false;
    result.stage_sets[1] = bind(result.owner.get(), create, second.bytes, second.tensors);
    if (!result.stage_sets[1]) {
        for (const auto & a : first.tensors) {
            a.tensor->buffer = nullptr;
            a.tensor->data = nullptr;
        }
        return false;
    }
    out = std::move(result);
    return true;
}

bool owner_offset(ggml_backend_buffer_t owner, ggml_backend_buffer_t view,
        const void * ptr, size_t bytes, size_t & offset) {
    if (!owner || !view || !ptr || !bytes || ggml_backend_buffer_get_type(owner) != ggml_backend_buffer_get_type(view)) return false;
    const auto base = reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(owner));
    const auto start = reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(view));
    const auto position = reinterpret_cast<uintptr_t>(ptr);
    const auto capacity = ggml_backend_buffer_get_size(owner);
    const auto view_bytes = ggml_backend_buffer_get_size(view);
    if (!base || start < base || start-base > capacity || view_bytes > capacity-(start-base) ||
            position < start || position-start > view_bytes || bytes > view_bytes-(position-start)) return false;
    offset = size_t(position-base);
    return true;
}

bool append_tensor_slice(std::vector<span> & out, size_t id, size_t rank,
        ggml_backend_buffer_t owner, const ggml_tensor & logical, const ggml_tensor & physical,
        const size_t (&element_origin)[4]) {
    if (logical.type != physical.type || !ggml_is_contiguous(&physical)) return false;
    const auto block = size_t(ggml_blck_size(logical.type));
    if (!block || element_origin[0] % block) return false;
    size_t shape[4], extent[4], origin[4];
    for (size_t i = 0; i < 4; ++i) {
        if (logical.ne[i] <= 0 || physical.ne[i] <= 0) return false;
        const auto unit = i == 0 ? block : size_t(1);
        if (size_t(logical.ne[i]) % unit || size_t(physical.ne[i]) % unit) return false;
        shape[i] = size_t(logical.ne[i]) / unit;
        extent[i] = size_t(physical.ne[i]) / unit;
        origin[i] = element_origin[i] / unit;
    }
    size_t offset;
    if (!owner_offset(owner, physical.buffer, physical.data, ggml_nbytes(&physical), offset)) return false;
    return append_dense_slice(out, id, rank, offset, ggml_type_size(logical.type), shape, origin, extent);
}

bool append_meta_tensor(std::vector<span> & out, size_t id, size_t rank,
        size_t lane, ggml_backend_buffer_t owner, const ggml_tensor & tensor) {
    const auto * part = ggml_next_column(&tensor, lane);
    if (!part || tensor.type != part->type || !ggml_is_contiguous(part)) return false;
    if (ggml_nelements(part) == 0) return true;
    struct state {
        std::vector<span> spans;
        size_t id, rank, offset, block, bytes;
        const ggml_tensor & logical;
        const ggml_tensor & part;
    } s{{}, id, rank, 0, size_t(ggml_blck_size(tensor.type)), ggml_type_size(tensor.type), tensor, *part};
    if (!s.block || !s.bytes || !owner_offset(owner, part->buffer, part->data, ggml_nbytes(part), s.offset)) return false;
    const auto emit = [](void * user, int axis, size_t logical, size_t physical, size_t count) -> bool {
        auto & m = *static_cast<state *>(user);
        size_t sh[4], ph[4];
        for (size_t k = 0; k < 4; ++k) {
            const auto unit = k == 0 ? m.block : size_t(1);
            if (m.logical.ne[k] <= 0 || m.part.ne[k] <= 0 ||
                size_t(m.logical.ne[k]) % unit || size_t(m.part.ne[k]) % unit) return false;
            sh[k] = size_t(m.logical.ne[k])/unit;
            ph[k] = size_t(m.part.ne[k])/unit;
            if (int(k) != axis && sh[k] != ph[k]) return false;
        }
        const auto unit = axis == 0 ? m.block : size_t(1);
        if (logical % unit || physical % unit || count % unit) return false;
        const auto width = axis == 0 ? count/unit : ph[0];
        for (size_t z = 0; z < ph[3]; ++z) {
            for (size_t y = 0; y < ph[2]; ++y) {
                for (size_t x = 0; x < ph[1]; ++x) {
                    const size_t q[4]{0,x,y,z};
                    if (axis > 0 && q[axis] >= count) continue;
                    size_t l[4]{0,x,y,z}, p[4]{0,x,y,z};
                    if (axis >= 0) { l[axis] += logical/unit; p[axis] += physical/unit; }
                    const size_t a = m.bytes*(l[0]+sh[0]*(l[1]+sh[1]*(l[2]+sh[2]*l[3])));
                    const size_t b = m.offset+m.bytes*(p[0]+ph[0]*(p[1]+ph[1]*(p[2]+ph[2]*p[3])));
                    const size_t n = width*m.bytes;
                    auto & v = m.spans;
                    if (!v.empty() && v.back().logical+v.back().bytes == a && v.back().offset+v.back().bytes == b) v.back().bytes += n;
                    else v.push_back({m.id,a,n,m.rank,b});
                }
            }
        }
        return true;
    };
    if (!ggml_single_pool(&tensor, lane, emit, &s)) return false;
    out.insert(out.end(), s.spans.begin(), s.spans.end());
    return true;
}

bool append_expert_slot(std::vector<span> & out, size_t tensor, size_t rank,
        ggml_backend_buffer_t owner, ggml_backend_buffer_t slab, size_t slot_offset,
        size_t expert_id, size_t payload) {
    if (!slab || !payload || expert_id >= size_t(-1) / payload ||
            slot_offset > ggml_backend_buffer_get_size(slab) ||
            payload > ggml_backend_buffer_get_size(slab) - slot_offset) return false;
    const auto * base = static_cast<const unsigned char *>(ggml_backend_buffer_get_base(slab));
    size_t physical;
    if (!base || !owner_offset(owner, slab, base + slot_offset, payload, physical)) return false;
    out.push_back({tensor, expert_id * payload, payload, rank, physical});
    return true;
}

}
