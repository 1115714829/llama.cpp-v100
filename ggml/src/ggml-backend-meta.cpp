#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-alloc.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

struct ggml_backend_meta_device;
struct ggml_backend_meta_buffer_type;
struct ggml_backend_meta_buffer;
struct ggml_backend_meta;

const char * ggml_backend_meta_split_axis_name(enum ggml_backend_meta_split_axis split_axis) {
    switch (split_axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
            return "0";
        case GGML_BACKEND_SPLIT_AXIS_1:
            return "1";
        case GGML_BACKEND_SPLIT_AXIS_2:
            return "2";
        case GGML_BACKEND_SPLIT_AXIS_3:
            return "3";
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            return "MIRRORED";
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL:
            return "PARTIAL";
        case GGML_BACKEND_SPLIT_AXIS_LOCAL_PARTIAL:
            return "LOCAL_PARTIAL";
        case GGML_BACKEND_SPLIT_AXIS_NONE:
            return "NONE";
        case GGML_BACKEND_SPLIT_AXIS_UNKNOWN:
            return "UNKNOWN";
        default:
            GGML_ABORT("fatal error");
    }
}

static void ggml_backend_meta_check_tensor(const char * fn, const ggml_tensor * tensor,
        const ggml_backend_meta_split_state & split_state) {
    if (ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
        return;
    }
    GGML_ABORT("%s: %s [%s] type %s, ne [%lld %lld %lld %lld], nb [%zu %zu %zu %zu]: not contiguous and "
               "split along axis %s.\n"
               "A split tensor must stay on the meta device: some node of that split segment was placed on "
               "a host backend because the simple devices do not support it (check the scheduler split count "
               "in the sched_reserve log line).\n",
            fn, tensor->name, ggml_op_name(tensor->op), ggml_type_name(tensor->type),
            (long long) tensor->ne[0], (long long) tensor->ne[1], (long long) tensor->ne[2], (long long) tensor->ne[3],
            (size_t) tensor->nb[0], (size_t) tensor->nb[1], (size_t) tensor->nb[2], (size_t) tensor->nb[3],
            ggml_backend_meta_split_axis_name(split_state.axis));
}

static bool ggml_backend_meta_topk_collective(enum ggml_backend_meta_split_axis src0_axis, enum ggml_type src0_type) {
    return src0_axis == GGML_BACKEND_SPLIT_AXIS_0 && src0_type == GGML_TYPE_F32;
}

static bool ggml_backend_meta_getrows_collective(enum ggml_backend_meta_split_axis src0_axis, enum ggml_backend_meta_split_axis src1_axis, enum ggml_type type) {
    return src0_axis == GGML_BACKEND_SPLIT_AXIS_1 && src1_axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && type == GGML_TYPE_F32;
}

//
// meta backend device
//

struct ggml_backend_meta_device_context {
    std::vector<ggml_backend_dev_t>     simple_devs;
    ggml_backend_meta_get_split_state_t get_split_state;
    void *                              get_split_state_ud;
    int                                 group_index;

    std::string name;
    std::string description;

    ggml_backend_meta_device_context(
            std::vector<ggml_backend_dev_t> simple_devs, ggml_backend_meta_get_split_state_t get_split_state,
            void * get_split_state_ud, int group_index = -1) :
            simple_devs(std::move(simple_devs)), get_split_state(get_split_state), get_split_state_ud(get_split_state_ud),
            group_index(group_index) {
        name        = std::string("Meta(");
        description = std::string("Meta(");

        for (size_t i = 0; i < this->simple_devs.size(); i++) {
            if (i > 0) {
                name        += ",";
                description += ",";
            }
            name        += ggml_backend_dev_name       (this->simple_devs[i]);
            description += ggml_backend_dev_description(this->simple_devs[i]);
        }
        name        += ")";
        description += ")";
        if (group_index >= 0) {
            name        += "[device set " + std::to_string(group_index) + "]";
        }
    }

    bool operator<(const ggml_backend_meta_device_context & other) const {
        return std::tie(simple_devs, get_split_state, get_split_state_ud, group_index)
            < std::tie(other.simple_devs, other.get_split_state, other.get_split_state_ud, other.group_index);
    }
};

static std::atomic<bool> ggml_backend_meta_pipeline = false;
static std::atomic<bool> ggml_backend_meta_relay = true;

void ggml_backend_meta_set_pipeline(bool active) {
    ggml_backend_meta_pipeline.store(active, std::memory_order_relaxed);
    if (active) {
        ggml_backend_meta_relay.store(true, std::memory_order_relaxed);
    }
}

bool ggml_backend_meta_pipeline_mode(void) {
    return ggml_backend_meta_pipeline.load(std::memory_order_relaxed);
}

void ggml_backend_meta_set_across_relay(bool active) {
    ggml_backend_meta_relay.store(active, std::memory_order_relaxed);
}

bool ggml_backend_meta_across_relay(void) {
    return ggml_backend_meta_relay.load(std::memory_order_relaxed);
}

struct ggml_backend_meta_event_context {
    std::vector<ggml_backend_event_t> simple_events;
};

static const char * ggml_backend_meta_device_get_name(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    return meta_dev_ctx->name.c_str();
}

static const char * ggml_backend_meta_device_get_description(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    return meta_dev_ctx->description.c_str();
}

static void ggml_backend_meta_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    *free  = 0;
    *total = 0;
    for (ggml_backend_dev_t dev : meta_dev_ctx->simple_devs) {
        size_t tmp_free, tmp_total;
        ggml_backend_dev_memory(dev, &tmp_free, &tmp_total);
        *free  += tmp_free;
        *total += tmp_total;
    }
}

static enum ggml_backend_dev_type ggml_backend_meta_device_get_type(ggml_backend_dev_t dev) {
    return GGML_BACKEND_DEVICE_TYPE_META;

    GGML_UNUSED(dev);
}

static void ggml_backend_meta_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;

    // TODO replace placeholders
    props->name        = ggml_backend_meta_device_get_name(dev);
    props->description = ggml_backend_meta_device_get_description(dev);
    props->type        = ggml_backend_meta_device_get_type(dev);
    props->device_id   = 0;

    ggml_backend_meta_device_get_memory(dev, &props->memory_free, &props->memory_total);

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ false, // Not implemented.
        /* .buffer_from_host_ptr  = */ false, // Not implemented.

        /* .events                = */ !meta_dev_ctx->simple_devs.empty(),
        /* .mmap_support          = */ true,
    };
    for (ggml_backend_dev_t simple_dev : meta_dev_ctx->simple_devs) {
        ggml_backend_dev_props tmp_props;
        ggml_backend_dev_get_props(simple_dev, &tmp_props);
        props->caps.async                = props->caps.async                && tmp_props.caps.async;
        props->caps.host_buffer          = props->caps.host_buffer          && tmp_props.caps.host_buffer;
        props->caps.buffer_from_host_ptr = props->caps.buffer_from_host_ptr && tmp_props.caps.buffer_from_host_ptr;
        props->caps.events               = props->caps.events               && tmp_props.caps.events;
        props->caps.mmap_support         = props->caps.mmap_support         && tmp_props.caps.mmap_support;
    }
}

static ggml_backend_t ggml_backend_meta_device_init_backend(ggml_backend_dev_t dev, const char * params);

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_buffer_type(ggml_backend_dev_t dev);

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_host_buffer_type(ggml_backend_dev_t dev);

static bool ggml_backend_meta_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    return std::all_of(meta_dev_ctx->simple_devs.begin(), meta_dev_ctx->simple_devs.end(),
        [op](ggml_backend_dev_t simple_dev) { return ggml_backend_dev_supports_op(simple_dev, op); });
}

static bool ggml_backend_meta_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    ggml_backend_dev_t dev_buft = ggml_backend_buft_get_device(buft);
    if (!ggml_backend_dev_is_meta(dev_buft)) {
        return false;
    }
    const ggml_backend_meta_device_context * meta_dev_ctx      = (const ggml_backend_meta_device_context *) dev->context;
    const ggml_backend_meta_device_context * meta_buft_dev_ctx = (const ggml_backend_meta_device_context *) dev_buft->context;
    if (meta_dev_ctx->simple_devs.size() != meta_buft_dev_ctx->simple_devs.size()) {
        return false;
    }
    for (size_t i = 0; i < meta_dev_ctx->simple_devs.size(); i++) {
        if (meta_dev_ctx->simple_devs[i] != meta_buft_dev_ctx->simple_devs[i]) {
            return false;
        }
    }
    return true;
}

static ggml_backend_event_t ggml_backend_meta_device_event_new(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;

    ggml_backend_meta_event_context * ev_ctx = new ggml_backend_meta_event_context;
    ev_ctx->simple_events.reserve(meta_dev_ctx->simple_devs.size());
    for (ggml_backend_dev_t simple_dev : meta_dev_ctx->simple_devs) {
        ggml_backend_event_t simple_event = ggml_backend_event_new(simple_dev);
        if (simple_event == nullptr) {
            for (ggml_backend_event_t prev : ev_ctx->simple_events) {
                ggml_backend_event_free(prev);
            }
            delete ev_ctx;
            return nullptr;
        }
        ev_ctx->simple_events.push_back(simple_event);
    }

    return new ggml_backend_event {
          dev,
          ev_ctx,
    };
}

static void ggml_backend_meta_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    ggml_backend_meta_event_context * ev_ctx = (ggml_backend_meta_event_context *) event->context;
    for (ggml_backend_event_t simple_event : ev_ctx->simple_events) {
        ggml_backend_event_free(simple_event);
    }
    delete ev_ctx;
    delete event;
}

static void ggml_backend_meta_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    const ggml_backend_meta_event_context * ev_ctx = (const ggml_backend_meta_event_context *) event->context;
    for (ggml_backend_event_t simple_event : ev_ctx->simple_events) {
        ggml_backend_event_synchronize(simple_event);
    }
}

static const ggml_backend_device_i ggml_backend_meta_device_iface = {
    /* .get_name             = */ ggml_backend_meta_device_get_name,
    /* .get_description      = */ ggml_backend_meta_device_get_description,
    /* .get_memory           = */ ggml_backend_meta_device_get_memory,
    /* .get_type             = */ ggml_backend_meta_device_get_type,
    /* .get_props            = */ ggml_backend_meta_device_get_props,
    /* .init_backend         = */ ggml_backend_meta_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_meta_device_get_buffer_type,
    /* .get_host_buffer_type = */ ggml_backend_meta_device_get_host_buffer_type,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ ggml_backend_meta_device_supports_op,
    /* .supports_buft        = */ ggml_backend_meta_device_supports_buft,
    /* .offload_op           = */ nullptr,
    /* .event_new            = */ ggml_backend_meta_device_event_new,
    /* .event_free           = */ ggml_backend_meta_device_event_free,
    /* .event_synchronize    = */ ggml_backend_meta_device_event_synchronize,
};

bool ggml_backend_dev_is_meta(ggml_backend_dev_t dev) {
    return dev != nullptr && dev->iface.get_name == ggml_backend_meta_device_iface.get_name;
}

size_t ggml_backend_meta_dev_n_devs(ggml_backend_dev_t meta_dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(meta_dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) meta_dev->context;
    return meta_dev_ctx->simple_devs.size();
}

namespace ggml_rebind {

bool current_pool(const std::vector<transfer> & copies, std::vector<transfer> & result) {
    auto overlaps = [](size_t a, size_t n, size_t b, size_t m) {
        return a <= b ? b - a < n : a - b < m;
    };
    const size_t n = copies.size();
    std::vector<std::vector<size_t>> edges(n);
    std::vector<size_t> incoming(n, 0), ready;
    for (size_t i = 0; i < n; ++i) {
        const auto & a = copies[i];
        if (!a.bytes || (a.src_rank == a.dst_rank && a.src_offset != a.dst_offset &&
                overlaps(a.src_offset, a.bytes, a.dst_offset, a.bytes))) return false;
        for (size_t j = 0; j < n; ++j) {
            if (i == j) continue;
            const auto & b = copies[j];
            if (a.dst_rank == b.dst_rank && overlaps(a.dst_offset, a.bytes, b.dst_offset, b.bytes)) return false;
            if (a.src_rank == b.dst_rank && overlaps(a.src_offset, a.bytes, b.dst_offset, b.bytes)) {
                edges[i].push_back(j);
                ++incoming[j];
            }
        }
    }
    for (size_t i = 0; i < n; ++i) if (!incoming[i]) ready.push_back(i);
    std::vector<transfer> ordered;
    ordered.reserve(n);
    for (size_t i = 0; i < ready.size(); ++i) {
        const auto idx = ready[i];
        ordered.push_back(copies[idx]);
        for (auto next : edges[idx]) if (--incoming[next] == 0) ready.push_back(next);
    }
    if (ordered.size() != n) return false;
    result.swap(ordered);
    return true;
}

}

ggml_backend_dev_t ggml_backend_meta_dev_simple_dev(ggml_backend_dev_t meta_dev, size_t index) {
    GGML_ASSERT(ggml_backend_dev_is_meta(meta_dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) meta_dev->context;
    GGML_ASSERT(index < meta_dev_ctx->simple_devs.size());
    return meta_dev_ctx->simple_devs[index];
}

ggml_backend_dev_t ggml_backend_meta_device(
        ggml_backend_dev_t * devs, size_t n_devs, ggml_backend_meta_get_split_state_t get_split_state, void * get_split_state_ud) {
    return ggml_backend_meta_device_domain(devs, n_devs, get_split_state, get_split_state_ud, -1);
}

ggml_backend_dev_t ggml_backend_meta_device_domain(
        ggml_backend_dev_t * devs, size_t n_devs, ggml_backend_meta_get_split_state_t get_split_state, void * get_split_state_ud,
        int group_index) {
    GGML_ASSERT(n_devs <= GGML_BACKEND_META_MAX_DEVICES);
    GGML_ASSERT(group_index < 64);
    // TODO: this is not thread-safe - needs to be fixed
    static std::vector<std::unique_ptr<ggml_backend_meta_device_context>>         ctxs;
    static std::map<ggml_backend_meta_device_context, struct ggml_backend_device> meta_devs;

    std::vector<ggml_backend_dev_t> simple_devs;
    simple_devs.reserve(n_devs);
    for (size_t i = 0; i < n_devs; i++) {
        simple_devs.push_back(devs[i]);
    }
    ggml_backend_meta_device_context ctx(simple_devs, get_split_state, get_split_state_ud, group_index);

    {
        auto it = meta_devs.find(ctx);
        if (it != meta_devs.end()) {
            return &it->second;
        }
    }
    ctxs.push_back(std::make_unique<ggml_backend_meta_device_context>(ctx));

    struct ggml_backend_device meta_dev = {
        /*iface  =*/ ggml_backend_meta_device_iface,
        /*reg    =*/ nullptr,
        /*ctx    =*/ ctxs.back().get(),
    };

    auto result = meta_devs.emplace(*ctxs.back(), meta_dev);
    return &result.first->second;
}

int ggml_backend_meta_dev_domain(ggml_backend_dev_t meta_dev) {
    if (!ggml_backend_dev_is_meta(meta_dev)) {
        return -1;
    }
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) meta_dev->context;
    return meta_dev_ctx->group_index;
}

//
// meta backend buffer type
//

struct ggml_backend_meta_buffer_type_context {
    std::vector<ggml_backend_buffer_type_t> simple_bufts;

    std::vector<ggml_backend_buffer_type_t> simple_expert_bufts;

    bool shared_bufts;

    std::string name;

    ggml_backend_meta_buffer_type_context(std::vector<ggml_backend_buffer_type_t> simple_bufts,
            std::vector<ggml_backend_buffer_type_t> simple_expert_bufts, bool shared = false) :
            simple_bufts(std::move(simple_bufts)), simple_expert_bufts(std::move(simple_expert_bufts)),
            shared_bufts(shared) {
        name = "Meta(";

        for (size_t i = 0; i < this->simple_bufts.size(); i++) {
            if (i > 0) {
                name += ",";
            }
            name += ggml_backend_buft_name(this->simple_bufts[i]);
        }
        name += ")";
    }

    bool operator<(const ggml_backend_meta_buffer_type_context & other) const {
        return simple_bufts < other.simple_bufts;
    }
};

static size_t ggml_backend_meta_buft_n_bufts(ggml_backend_buffer_type_t meta_buft) {
    GGML_ASSERT(ggml_backend_buft_is_meta(meta_buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) meta_buft->context;
    return meta_buft_ctx->simple_bufts.size();
}

static const char * ggml_backend_meta_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_backend_buft_is_meta(buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) buft->context;
    return meta_buft_ctx->name.c_str();
}

static ggml_backend_buffer_type_t ggml_backend_meta_buft_simple_buft(ggml_backend_buffer_type_t meta_buft, size_t index) {
    GGML_ASSERT(ggml_backend_buft_is_meta(meta_buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) meta_buft->context;
    GGML_ASSERT(index < meta_buft_ctx->simple_bufts.size());
    return meta_buft_ctx->simple_bufts[index];
}

static ggml_backend_buffer_type_t ggml_backend_meta_buft_simple_expert_buft(ggml_backend_buffer_type_t meta_buft, size_t index) {
    GGML_ASSERT(ggml_backend_buft_is_meta(meta_buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) meta_buft->context;
    GGML_ASSERT(index < meta_buft_ctx->simple_expert_bufts.size());
    return meta_buft_ctx->simple_expert_bufts[index];
}

static int ggml_backend_meta_buft_simple_device(ggml_backend_buffer_type_t meta_buft, size_t index) {
    ggml_backend_buffer_type_t simple_buft = ggml_backend_meta_buft_simple_buft(meta_buft, index);
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(simple_buft);
    ggml_backend_reg_t reg = dev != nullptr ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg == nullptr) {
        return -1;
    }
    for (size_t i = 0; i < ggml_backend_reg_dev_count(reg); i++) {
        if (ggml_backend_reg_dev_get(reg, i) == dev) {
            return (int) i;
        }
    }
    return -1;
}

static bool ggml_backend_meta_buft_is_shared(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_backend_buft_is_meta(buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) buft->context;
    return meta_buft_ctx->shared_bufts;
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size);

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer_n(ggml_backend_buffer_type_t buft, ggml_tensor ** tensors, int n_tensors);

static size_t ggml_backend_meta_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    size_t max_alignment = 1;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        const size_t alignment = ggml_backend_buft_get_alignment(ggml_backend_meta_buft_simple_buft(buft, i));
        max_alignment = std::max(max_alignment, alignment);
        GGML_ASSERT(max_alignment % alignment == 0);
    }
    return max_alignment;
}

static size_t ggml_backend_meta_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    size_t max_size = SIZE_MAX;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        max_size = std::min(max_size, ggml_backend_buft_get_max_size(ggml_backend_meta_buft_simple_buft(buft, i)));
    }
    return max_size;
}

static size_t ggml_backend_meta_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) buft->context;
    const size_t n_simple_bufts = meta_buft_ctx->simple_bufts.size();

    const bool is_expert = (tensor->flags & GGML_TENSOR_FLAG_EXPERT) != 0;
    size_t max_alloc_size = 0;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        ggml_backend_buffer_type_t simple_buft = is_expert && meta_buft_ctx->simple_expert_bufts[i] != nullptr ?
            meta_buft_ctx->simple_expert_bufts[i] : meta_buft_ctx->simple_bufts[i];
        const size_t alloc_size = ggml_backend_buft_get_alloc_size(simple_buft, tensor);
        max_alloc_size = std::max(max_alloc_size, alloc_size);
    }
    return max_alloc_size;
}

static bool ggml_backend_meta_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    for (size_t i = 0; i < n_simple_bufts; i++) {
        if (!ggml_backend_buft_is_host(ggml_backend_meta_buft_simple_buft(buft, i))) {
            return false;
        }
    }
    return true;
}

static const struct ggml_backend_buffer_type_i ggml_backend_meta_buffer_type_iface = {
    /* .get_name            = */ ggml_backend_meta_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_meta_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ ggml_backend_meta_buffer_type_alloc_buffer_n,
    /* .get_alignment       = */ ggml_backend_meta_buffer_type_get_alignment,
    /* .get_max_size        = */ ggml_backend_meta_buffer_type_get_max_size,
    /* .get_alloc_size      = */ ggml_backend_meta_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ ggml_backend_meta_buffer_type_is_host,
};

static bool ggml_backend_meta_buft_is_device_mapped_via_reg(ggml_backend_buffer_type_t buft) {
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (dev == nullptr) {
        return false;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg == nullptr) {
        return false;
    }
    typedef bool (*ggml_backend_buft_is_mapped_t)(ggml_backend_buffer_type_t);
    auto is_mapped = (ggml_backend_buft_is_mapped_t)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_buft_is_device_mapped");
    return is_mapped != nullptr && is_mapped(buft);
}

bool ggml_backend_buft_is_meta(ggml_backend_buffer_type_t buft) {
    return buft != nullptr && buft->iface.get_name == ggml_backend_meta_buffer_type_iface.get_name;
}

bool ggml_backend_meta_buft_is_device_mapped(ggml_backend_buffer_type_t buft) {
    if (!ggml_backend_buft_is_meta(buft)) {
        return false;
    }

    if (ggml_backend_meta_buft_is_shared(buft)) {
        return true;
    }

    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    for (size_t i = 0; i < n_simple_bufts; i++) {
        if (!ggml_backend_meta_buft_is_device_mapped_via_reg(ggml_backend_meta_buft_simple_buft(buft, i))) {
            return false;
        }
    }
    return true;
}

bool ggml_backend_buft_is_device_mapped(ggml_backend_buffer_type_t buft) {
    if (buft == nullptr) {
        return false;
    }
    return ggml_backend_buft_is_meta(buft) ?
        ggml_backend_meta_buft_is_device_mapped(buft) :
        ggml_backend_meta_buft_is_device_mapped_via_reg(buft);
}

static ggml_backend_buffer_type_t ggml_backend_meta_device_expert_buft(ggml_backend_dev_t dev) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg == nullptr) {
        return nullptr;
    }
    typedef ggml_backend_buffer_type_t * (*ggml_backend_dev_get_extra_bufts_t)(ggml_backend_dev_t);
    auto get_extra = (ggml_backend_dev_get_extra_bufts_t)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
    if (get_extra == nullptr) {
        return nullptr;
    }
    typedef bool (*ggml_backend_buft_is_expert_t)(ggml_backend_buffer_type_t);
    auto is_expert = (ggml_backend_buft_is_expert_t)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_buft_is_device_expert");
    if (is_expert == nullptr) {
        return nullptr;
    }
    ggml_backend_buffer_type_t * extra = get_extra(dev);
    while (extra != nullptr && *extra != nullptr) {
        if (is_expert(*extra)) {
            return *extra;
        }
        ++extra;
    }
    return nullptr;
}

static ggml_backend_buffer_type_t ggml_backend_meta_device_mapped_weights_buft(ggml_backend_dev_t dev) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg == nullptr) {
        return nullptr;
    }
    typedef ggml_backend_buffer_type_t (*get_buft_t)(ggml_backend_dev_t);
    auto get_buft = (get_buft_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_mapped_weights_buft");
    if (get_buft == nullptr) {
        return nullptr;
    }
    ggml_backend_buffer_type_t buft = get_buft(dev);
    return ggml_backend_buft_is_host(buft) ? nullptr : buft;
}

ggml_backend_buffer_type_t ggml_backend_meta_mapped_weights_buffer_type(ggml_backend_dev_t meta_dev) {
    static std::map<ggml_backend_dev_t, struct ggml_backend_buffer_type> meta_bufts;
    GGML_ASSERT(ggml_backend_dev_is_meta(meta_dev));
    {
        auto it = meta_bufts.find(meta_dev);
        if (it != meta_bufts.end()) {
            return it->second.context != nullptr ? &it->second : nullptr;
        }
    }

    const size_t n_devs = ggml_backend_meta_dev_n_devs(meta_dev);
    std::vector<ggml_backend_buffer_type_t> simple_bufts;
    simple_bufts.reserve(n_devs);
    for (size_t i = 0; i < n_devs; i++) {
        ggml_backend_buffer_type_t simple_buft =
            ggml_backend_meta_device_mapped_weights_buft(ggml_backend_meta_dev_simple_dev(meta_dev, i));
        if (simple_buft == nullptr) {

            meta_bufts[meta_dev] = {ggml_backend_meta_buffer_type_iface, meta_dev, nullptr};
            return nullptr;
        }
        simple_bufts.push_back(simple_buft);
    }

    ggml_backend_meta_buffer_type_context * buft_ctx =
        new ggml_backend_meta_buffer_type_context(simple_bufts, std::vector<ggml_backend_buffer_type_t>(n_devs, nullptr),
            true);

    struct ggml_backend_buffer_type meta_buft = {
        /*iface  =*/ ggml_backend_meta_buffer_type_iface,
        /*device =*/ meta_dev,
        /*ctx    =*/ buft_ctx,
    };
    auto result = meta_bufts.emplace(meta_dev, meta_buft);
    return &result.first->second;
}

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_buffer_type(ggml_backend_dev_t dev) {
    static std::map<ggml_backend_dev_t, struct ggml_backend_buffer_type> meta_bufts;
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    {
        auto it = meta_bufts.find(dev);
        if (it != meta_bufts.end()) {
            return &it->second;
        }
    }

    const size_t n_devs = ggml_backend_meta_dev_n_devs(dev);
    std::vector<ggml_backend_buffer_type_t> simple_bufts;
    std::vector<ggml_backend_buffer_type_t> simple_expert_bufts;
    simple_bufts.reserve(n_devs);
    simple_expert_bufts.reserve(n_devs);
    for (size_t i = 0; i < n_devs; i++) {
        ggml_backend_dev_t simple_dev = ggml_backend_meta_dev_simple_dev(dev, i);
        simple_bufts.push_back(ggml_backend_dev_buffer_type(simple_dev));
        simple_expert_bufts.push_back(ggml_backend_meta_device_expert_buft(simple_dev));
    }
    ggml_backend_meta_buffer_type_context * buft_ctx = new ggml_backend_meta_buffer_type_context(simple_bufts, simple_expert_bufts);

    struct ggml_backend_buffer_type meta_buft = {
          ggml_backend_meta_buffer_type_iface,
          dev,
          buft_ctx,
    };
    auto result = meta_bufts.emplace(dev, meta_buft);
    return &result.first->second;
}

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;

    ggml_backend_buffer_type_t host_buft = nullptr;
    for (ggml_backend_dev_t simple_dev : meta_dev_ctx->simple_devs) {
        ggml_backend_buffer_type_t simple_host_buft = ggml_backend_dev_host_buffer_type(simple_dev);
        if (simple_host_buft == nullptr) {
            return nullptr;
        }
        if (host_buft == nullptr) {
            host_buft = simple_host_buft;
        } else if (host_buft != simple_host_buft) {
            // if different simple devices have different host buffer types,
            // we cannot provide a single host buffer type for the meta device
            return nullptr;
        }
    }
    return host_buft;
}

//
// meta backend buffer
//

// Container to hold the tensor slices per simple ggml backend buffer.

struct meta_arena_lease {
    std::atomic<const void *> * owner;
    bool acquired = false;
    meta_arena_lease(std::atomic<const void *> * owner, const char * operation, const void * arena) : owner(owner) {
        static thread_local char token;
        const void * previous = nullptr;
        acquired = owner->compare_exchange_strong(previous, &token);
        if (!acquired && previous != &token) {
            GGML_ABORT("concurrent Meta descriptor mutation: arena=%p operation=%s writer=%p contender=%p", arena, operation, previous, (void *)&token);
        }
    }
    ~meta_arena_lease() { if (acquired) { owner->store(nullptr); } }
};

struct ggml_backend_meta_simple_tensor_container {
    std::shared_ptr<std::atomic<const void *>> writer = std::make_shared<std::atomic<const void *>>(nullptr);

    std::vector<std::vector<ggml_context_ptr>> descriptor_pages;
    uint64_t descriptor_epoch = 0;
    std::vector<size_t> descriptor_allocated;
    std::vector<ggml_context_ptr> ctxs;

    std::vector<ggml_context_ptr> expert_ctxs;
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> simple_tensors;

    ggml_backend_meta_simple_tensor_container(const ggml_init_params & params, const int n_simple, const bool with_expert = false) {
        init(params, n_simple, with_expert);
    }

    void init(const ggml_init_params & params, const int n_simple, const bool with_expert = false) {
        ctxs.resize(n_simple);
        for (int i = 0; i < n_simple; i++) {
            ctxs[i].reset(ggml_init(params));
        }
        expert_ctxs.clear();
        if (with_expert) {
            expert_ctxs.resize(n_simple);
            for (int i = 0; i < n_simple; i++) {
                expert_ctxs[i].reset(ggml_init(params));
            }
        }
        descriptor_pages.clear();
        descriptor_allocated.assign(n_simple, 0);
        descriptor_epoch = 0;
        simple_tensors.clear();
    }
    ggml_backend_meta_simple_tensor_container() {}
};

static constexpr int GGML_META_N_PLANS = 16;

static constexpr int GGML_META_N_STC = GGML_META_N_PLANS + 11;

static int meta_descriptor_slot_lane(int slot) {
    if (slot < 10) { return slot % 5; }
    if (slot < 12) { return slot - 5; }
    return 0;
}

static constexpr size_t GGML_META_N_COLLECT_POOL = GGML_META_N_PLANS;

static constexpr uint64_t GGML_META_RECENT_TICKS = 3;

static std::atomic<uint64_t> ggml_backend_meta_tick{0};

static std::mutex                   ggml_backend_meta_hot_mutex;
static std::unordered_set<uint64_t> ggml_backend_meta_hot_uids;

static void ggml_backend_meta_hot_add(uint64_t uid) {
    std::lock_guard<std::mutex> lock(ggml_backend_meta_hot_mutex);
    ggml_backend_meta_hot_uids.insert(uid);
}

static void ggml_backend_meta_hot_remove(uint64_t uid) {
    std::lock_guard<std::mutex> lock(ggml_backend_meta_hot_mutex);
    ggml_backend_meta_hot_uids.erase(uid);
}

static bool ggml_backend_meta_hot_has(uint64_t uid) {
    std::lock_guard<std::mutex> lock(ggml_backend_meta_hot_mutex);
    return uid != 0 && ggml_backend_meta_hot_uids.count(uid) != 0;
}

struct ggml_backend_meta_split_state_cache_hash {
    size_t operator()(const std::pair<const ggml_tensor *, bool> & key) const {

        const size_t h = std::hash<const ggml_tensor *>()(key.first) >> 4;
        return h ^ (key.second ? size_t(0x9e3779b97f4a7c15ULL) : 0);
    }
};

static thread_local int meta_descriptor_lane = 0;
static thread_local size_t meta_submission_bound = 0;
static thread_local uint64_t meta_submission_epoch = 0;
void ggml_backend_meta_begin_submission(size_t bound, size_t * previous_bound, uint64_t * previous_epoch) {
    *previous_bound = meta_submission_bound;
    *previous_epoch = meta_submission_epoch;
    static std::atomic<uint64_t> sequence{0};
    meta_submission_epoch = ++sequence;
    meta_submission_bound = bound;
}
void ggml_backend_meta_end_submission(size_t previous_bound, uint64_t previous_epoch) {
    meta_submission_bound = previous_bound;
    meta_submission_epoch = previous_epoch;
}
int ggml_backend_meta_set_descriptor_lane(int lane) {
    GGML_ASSERT(lane >= 0 && lane < 7);
    int previous = meta_descriptor_lane;
    meta_descriptor_lane = lane;
    return previous;
}

static thread_local bool meta_allocating     = false;
static thread_local bool meta_building_plan  = false;
struct ggml_backend_meta_buffer_context {
    // FIXME
    // Most tensors can simply be stored statically in their own buffer.
    // Externally created views however also need a mapping to simple tensors but they use the buffer of the view source.
    // If external views are simply using that buffer they will slowly deplete its memory.

    // Long-term: tie the lifetime of external views to the meta backend executing the graph instead,
    //     currently not possible due to graph-external operations in the backend scheduler.
    ggml_backend_meta_simple_tensor_container stc_static;
    ggml_backend_meta_simple_tensor_container stc_compute[GGML_META_N_STC];

    ggml_backend_meta_simple_tensor_container stc_external;

    ggml_backend_meta_simple_tensor_container stc_reserve;
    uint64_t stc_owner_uid[GGML_META_N_STC] = {};
    uint64_t stc_last_use[GGML_META_N_STC] = {};
    int stc_compute_index[7] = {0,1,2,3,4,10,11};
    int stc_compute_index_next[7] = {0,1,2,3,4,10,11};

    std::vector<ggml_backend_buffer_t> bufs;
    std::vector<ggml_backend_buffer_ptr> owned_bufs;

    std::vector<ggml_backend_buffer_ptr> expert_bufs;
    bool shared_bufs = false;

    // FIXME
    // The size of the split state cache is unbounded and can theoretically grow infinitely large.
    // However, it is also expensive to build and clearing it on every rebuild in ggml_backend_meta_graph_compute is too expensive.
    static constexpr size_t nbtc = GGML_TENSOR_SIZE - sizeof(ggml_tensor::padding);
    struct split_state_cache_entry {
        ggml_backend_meta_split_state split_state;

        std::vector<size_t> local_offs;
        char tensor_copy[nbtc];
    };
    std::unordered_map<std::pair<const ggml_tensor *, bool>,
                       split_state_cache_entry,
                       ggml_backend_meta_split_state_cache_hash> split_state_cache[7];

    int debug;

    ggml_backend_meta_buffer_context(
            ggml_backend_meta_simple_tensor_container & stc_static,
            ggml_backend_meta_simple_tensor_container * stc_compute_in,
            const std::vector<ggml_backend_buffer_t> & bufs,
            const std::vector<ggml_backend_buffer_t> & expert_bufs,
            bool shared_bufs = false)
            : stc_static(std::move(stc_static)), shared_bufs(shared_bufs) {
        for (int i = 0; i < GGML_META_N_STC; i++) {
            stc_compute[i] = std::move(stc_compute_in[i]);
        }
        this->bufs.reserve(bufs.size());
        this->owned_bufs.reserve(bufs.size());
        for (size_t i = 0; i < bufs.size(); i++) {
            if (shared_bufs && i > 0) {
                this->bufs.push_back(bufs[0]);
                continue;
            }
            this->owned_bufs.emplace_back(bufs[i]);
            this->bufs.push_back(this->owned_bufs.back().get());
        }
        this->expert_bufs.reserve(expert_bufs.size());
        for (ggml_backend_buffer_t buf : expert_bufs) {
            this->expert_bufs.emplace_back(buf);
        }
        const char * GGML_META_DEBUG = getenv("GGML_META_DEBUG");
        debug = GGML_META_DEBUG ? atoi(GGML_META_DEBUG) : 0;
    }

    ggml_backend_meta_simple_tensor_container & get_simple_tensor_container(const ggml_tensor * tensor) {
        if (stc_static.simple_tensors.find(tensor) != stc_static.simple_tensors.end()) {
            return stc_static;
        }
        return stc_compute[stc_compute_index[meta_descriptor_lane]];
    }

    bool meta_is_external_batch(void) const {
        return meta_descriptor_lane == 0 && meta_submission_bound == 0 &&
               !meta_allocating && !meta_building_plan;
    }

    ggml_backend_meta_simple_tensor_container & get_external_container(void) { return stc_external; }

    ggml_backend_meta_simple_tensor_container & get_reserve_container(void) { return stc_reserve; }
};

static void ggml_backend_meta_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    delete buf_ctx;
}

static size_t ggml_backend_meta_buffer_n_bufs(ggml_backend_buffer_t meta_buf) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(meta_buf));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) meta_buf->context;
    return buf_ctx->bufs.size();
}

static bool ggml_backend_meta_buffer_is_shared(ggml_backend_buffer_t meta_buf) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(meta_buf));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) meta_buf->context;
    return buf_ctx->shared_bufs;
}

static enum ggml_status ggml_backend_meta_buffer_init_tensor_impl(ggml_backend_meta_simple_tensor_container & stc, ggml_tensor * tensor);

static void meta_external_recycle(ggml_backend_meta_simple_tensor_container & stc, ggml_backend_meta_buffer_context * buf_ctx) {
    if (&stc != &buf_ctx->stc_external) { return; }
    for (auto & c : stc.ctxs) { ggml_reset(c.get()); }
    stc.descriptor_pages.clear();
    stc.simple_tensors.clear();
    stc.descriptor_allocated.assign(stc.ctxs.size(), 0);
}

static ggml_backend_meta_split_state ggml_backend_meta_get_split_state(ggml_backend_meta_simple_tensor_container & stc, const ggml_tensor * tensor, bool assume_sync);

static void meta_submission_refresh(ggml_backend_meta_simple_tensor_container & stc, ggml_backend_meta_buffer_context * buf_ctx) {
    if (meta_submission_epoch == 0 || &stc == &buf_ctx->stc_static ||
            stc.descriptor_epoch == meta_submission_epoch) {
        return;
    }
    if (meta_descriptor_lane >= 5) {
        stc.simple_tensors.clear();
        stc.descriptor_pages.clear();
        for (auto & c : stc.ctxs) { ggml_reset(c.get()); }
        buf_ctx->split_state_cache[meta_descriptor_lane].clear();
    }
    stc.descriptor_allocated.assign(stc.ctxs.size(), 0);
    stc.descriptor_epoch = meta_submission_epoch;
}

static struct ggml_tensor * ggml_backend_meta_buffer_simple_tensor_impl(
        ggml_backend_meta_simple_tensor_container & stc, ggml_backend_meta_buffer_context * buf_ctx,
        const struct ggml_tensor * tensor, size_t index) {
    meta_submission_refresh(stc, buf_ctx);
    auto it = stc.simple_tensors.find(tensor);

    if (it != stc.simple_tensors.end() && &stc != &buf_ctx->stc_static &&
            tensor->op == GGML_OP_NONE && !tensor->view_src && it->second[index] &&
            (!ggml_are_same_layout(tensor, it->second[index]) ||
             it->second[index]->buffer != buf_ctx->bufs[index] ||
             uintptr_t(it->second[index]->data) != uintptr_t(ggml_backend_buffer_get_base(buf_ctx->bufs[index])) +
                 (uintptr_t(tensor->data) - uintptr_t(ggml_backend_buffer_get_base(tensor->buffer)))) &&
            ggml_backend_meta_get_split_state(stc, tensor, true).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
        stc.simple_tensors.erase(it);
        it = stc.simple_tensors.end();
    }

    if (it != stc.simple_tensors.end() && &stc != &buf_ctx->stc_static && tensor->op == GGML_OP_MUL_MAT && !tensor->view_src && it->second[index]) {
        const auto ss = ggml_backend_meta_get_split_state(stc,tensor,true);
        if (!ss.has_off && ss.n_segments==1 && ss.nr[0]==1 && ss.axis>=0 && ss.axis<GGML_MAX_DIMS) {
            const auto * child=it->second[index];
            bool stale=child->op != tensor->op || child->type != tensor->type;
            for (int d=0;d<GGML_MAX_DIMS;++d) { stale |= child->ne[d] != (d==ss.axis ? ss.ne[index] : tensor->ne[d]); }
            if (stale) { stc.simple_tensors.erase(it); it=stc.simple_tensors.end(); }
        }
    }
    if (it == stc.simple_tensors.end()) {
        if (tensor->data == nullptr) {
            return nullptr;
        }

        ggml_backend_meta_buffer_init_tensor_impl(stc, const_cast<ggml_tensor *>(tensor));
        it = stc.simple_tensors.find(tensor);
        if (it == stc.simple_tensors.end()) {
            return nullptr;
        }
    }
    return it->second[index];
}

static struct ggml_tensor * ggml_backend_meta_buffer_simple_tensor(const struct ggml_tensor * tensor, size_t index) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(tensor->buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    GGML_ASSERT(index < buf_ctx->bufs.size());

    ggml_backend_meta_simple_tensor_container * p_stc = &buf_ctx->get_simple_tensor_container(tensor);
    if (buf_ctx->meta_is_external_batch() && p_stc != &buf_ctx->stc_static &&
            p_stc->simple_tensors.find(tensor) == p_stc->simple_tensors.end()) {
        p_stc = &buf_ctx->get_external_container();
    }
    return ggml_backend_meta_buffer_simple_tensor_impl(*p_stc, buf_ctx, tensor, index);
}

struct ggml_tensor * ggml_next_column(const struct ggml_tensor * tensor, size_t rank) {
    if (!tensor || !tensor->buffer || !ggml_backend_buffer_is_meta(tensor->buffer)) {
        return nullptr;
    }
    auto * ctx = static_cast<ggml_backend_meta_buffer_context *>(tensor->buffer->context);
    const auto & parts = ctx->stc_static.simple_tensors;
    const auto it = parts.find(tensor);
    if (it == parts.end() || rank >= it->second.size()) {
        return nullptr;
    }
    return it->second[rank];
}

static struct ggml_backend_meta_split_state ggml_backend_meta_get_split_state(const struct ggml_tensor * tensor, bool assume_sync);

static bool ggml_backend_meta_pad_uneven(const struct ggml_tensor * node, const struct ggml_backend_meta_split_state & src_ss) {
    if (node->op != GGML_OP_PAD || node->type != GGML_TYPE_F32 || node->src[0] == nullptr ||
            node->src[0]->type != GGML_TYPE_F32) {
        return false;
    }
    if (src_ss.axis != GGML_BACKEND_SPLIT_AXIS_0 || src_ss.has_off || src_ss.n_segments != 1 || src_ss.nr[0] != 1) {
        return false;
    }

    const int32_t * pad_params = (const int32_t *) node->op_params;
    if (pad_params[0] != 0) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_DIMS; i++) {
        if (pad_params[2*i + 0] != 0 || pad_params[2*i + 1] != 0) {
            return false;
        }
    }
    if (node->buffer == nullptr || !ggml_backend_buffer_is_meta(node->buffer)) {
        return false;
    }
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(node->buffer);
    if (n_bufs < 2 || node->ne[0] % (int64_t) n_bufs != 0) {
        return false;
    }
    const int64_t ne_shard = node->ne[0] / (int64_t) n_bufs;
    bool uneven = false;
    for (size_t j = 0; j < n_bufs; j++) {
        if (src_ss.ne[j] <= 0 || src_ss.ne[j] > ne_shard) {
            return false;
        }
        uneven = uneven || src_ss.ne[j] != src_ss.ne[0];
    }
    return uneven;
}

static size_t ggml_backend_meta_get_split_state_local_offs(const struct ggml_tensor * tensor, size_t j);

static ggml_backend_meta_split_state ggml_backend_meta_map_has_off_state(
        const ggml_tensor * tensor, const ggml_tensor * src, const ggml_backend_meta_split_state & src_ss,
        int split_axis, std::vector<size_t> & local_offs, size_t n_bufs) {
    GGML_ASSERT(src_ss.has_off);
    GGML_ASSERT(src_ss.nr[0] == 1);
    GGML_ASSERT(split_axis >= 0 && split_axis < GGML_MAX_DIMS);
    GGML_ASSERT(src_ss.axis >= 0 && src_ss.axis < GGML_MAX_DIMS);

    const int B = (int) src_ss.axis;
    const int A = split_axis;

    const int64_t scale_num = tensor->ne[A];
    const int64_t scale_den = src->ne[B];
    GGML_ASSERT(scale_num > 0 && scale_den > 0);

    auto to_tensor_units = [&](int64_t x) -> int64_t {
        if ((x * scale_num) % scale_den != 0) {
            GGML_LOG_ERROR("%s: %s [%s] from %s [%s]: axis %d from source axis %d, %lld * %lld / %lld is not whole\n",
                __func__, tensor->name, ggml_op_name(tensor->op), src->name, ggml_op_name(src->op), A, B,
                (long long) x, (long long) scale_num, (long long) scale_den);
            GGML_ABORT("split state of a tensor derived from explicit offsets does not map to whole units");
        }
        return x * scale_num / scale_den;
    };

    ggml_backend_meta_split_state ret = {ggml_backend_meta_split_axis(A), {0}, {1}, 1, {0}, true};
    local_offs.assign(n_bufs, 0);

    const bool is_view = tensor->op == GGML_OP_VIEW && tensor->view_src != nullptr &&
                         (tensor->view_src == src || src->view_src == tensor->view_src);

    const bool chained = tensor->view_src != nullptr && tensor->view_src != src && src->view_src == tensor->view_src;
    const size_t view_offs_rel = chained ? tensor->view_offs - src->view_offs : tensor->view_offs;
    auto src_local = [&](size_t j) -> size_t {
        return chained ? ggml_backend_meta_get_split_state_local_offs(src, j) : 0;
    };
    if (is_view && A != B) {

        GGML_ASSERT(src_ss.n_segments == 1);
        for (size_t j = 0; j < n_bufs; j++) {
            ret.ne[j]  = to_tensor_units(src_ss.ne[j]);
            ret.off[j] = to_tensor_units(src_ss.off[j]);
            local_offs[j] = src_local(j) + view_offs_rel;
        }
        return ret;
    }

    const int64_t split_units  = B == 0 ? src->ne[0] / ggml_blck_size(src->type) : src->ne[B];
    const size_t  split_extent = (size_t) src->nb[B] * (size_t) split_units;

    int64_t w0 = 0;
    int64_t w1 = src->ne[B];
    if (is_view) {
        GGML_ASSERT(A == B);
        if (split_extent > 0 && view_offs_rel >= split_extent) {

            GGML_ASSERT(tensor->ne[A] == src->ne[A]);
            GGML_ASSERT(src_ss.n_segments <= GGML_BACKEND_META_MAX_SEGMENTS);
            ret.n_segments = src_ss.n_segments;
            for (size_t s = 0; s < src_ss.n_segments; s++) {
                ret.nr[s] = src_ss.nr[s];
                for (size_t j = 0; j < n_bufs; j++) {
                    ret.ne [s*n_bufs + j] = src_ss.ne [s*n_bufs + j];
                    ret.off[s*n_bufs + j] = src_ss.off[s*n_bufs + j];
                }
            }
            for (size_t j = 0; j < n_bufs; j++) {
                int64_t ne_j = 0;
                for (size_t s = 0; s < src_ss.n_segments; s++) {
                    ne_j += src_ss.ne[s*n_bufs + j] * src_ss.nr[s];
                }
                local_offs[j] = src_local(j) + (size_t) ((int64_t) view_offs_rel * ne_j / tensor->ne[A]);
            }
            return ret;
        }
        GGML_ASSERT(view_offs_rel % src->nb[B] == 0);
        w0 = view_offs_rel / src->nb[B];
        w1 = w0 + tensor->ne[A];
    }
    GGML_ASSERT(w0 >= 0 && w1 <= src->ne[B]);

    for (size_t j = 0; j < n_bufs; j++) {
        int64_t ne_before = 0;
        bool found = false;
        for (size_t s = 0; s < src_ss.n_segments; s++) {
            const int64_t off_s = src_ss.off[s*n_bufs + j];
            const int64_t ne_s  = src_ss.ne[s*n_bufs + j];
            const int64_t is = std::max(w0, off_s);
            const int64_t ie = std::min(w1, off_s + ne_s);
            if (ie > is) {
                GGML_ASSERT(!found);
                found = true;
                if (is_view) {

                    ret.off[j] = is - w0;
                    ret.ne[j]  = ie - is;
                } else {
                    ret.off[j] = to_tensor_units(is - w0);
                    ret.ne[j]  = to_tensor_units(ie - is);
                }
                local_offs[j] = src_local(j) + ((is - off_s) + ne_before) * src->nb[B];
            }
            ne_before += ne_s;
        }
    }
    return ret;
}

static struct ggml_backend_meta_split_state ggml_backend_meta_get_split_state(
        ggml_backend_meta_simple_tensor_container & stc, const struct ggml_tensor * tensor, bool assume_sync) {
    // FIXME Currently this function preserves/erases the information in n_segments and nr in an inconsistent way.
    // Since the operations in question are developed specifically for llama.cpp this currently does not manifest as a bug there.
    // However, in a broader ggml context with arbitrary ggml graphs this can lead to unexpected results.
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;

    std::vector<size_t> local_offs;

    auto split_states_equal = [&](const ggml_backend_meta_split_state & a, const ggml_backend_meta_split_state & b) -> bool {
        if (a.has_off != b.has_off) {
            return false;
        }
        if (a.has_off) {
            if (a.n_segments != b.n_segments || a.axis != b.axis) {
                return false;
            }
            for (size_t s = 0; s < a.n_segments; s++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    if (a.ne[s*n_bufs + j] != b.ne[s*n_bufs + j] || a.off[s*n_bufs + j] != b.off[s*n_bufs + j]) {
                        return false;
                    }
                }
            }
            return true;
        }
        if (a.axis != b.axis) {
            return false;
        }
        for (size_t j = 0; j < n_bufs; j++) {
            int64_t sum_a = 0;
            for (size_t s = 0; s < a.n_segments; s++) {
                sum_a += a.ne[s*n_bufs + j] * a.nr[s];
            }
            int64_t sum_b = 0;
            for (size_t s = 0; s < b.n_segments; s++) {
                sum_b += b.ne[s*n_bufs + j] * b.nr[s];
            }
            if (sum_a != sum_b) {
                return false;
            }
        }
        return true;
    };

    auto handle_generic = [&](const std::vector<ggml_backend_meta_split_state> & src_ss, bool scalar_only) -> ggml_backend_meta_split_state {
        ggml_backend_meta_split_state ret = {GGML_BACKEND_SPLIT_AXIS_NONE, {0}, {1}, 1, {0}, false};
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                continue;
            }
            if (ret.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
                ret = src_ss[i];
            } else if (!split_states_equal(src_ss[i], ret)) {
                ret = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1, {0}, false};
                break;
            }
        }
        if (ret.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
            ret = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1, {0}, false};
        }
        if (scalar_only && ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
            ret = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1, {0}, false};
        }
        if (ret.axis == GGML_BACKEND_SPLIT_AXIS_UNKNOWN) {
            for (size_t i = 0; i < GGML_MAX_SRC; i++) {
                if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                    continue;
                }
                GGML_LOG_ERROR("%s: %s [%s] src%zu %s [%s]: axis %s%s\n", __func__, tensor->name, ggml_op_name(tensor->op), i,
                    tensor->src[i]->name, ggml_op_name(tensor->src[i]->op),
                    ggml_backend_meta_split_axis_name(src_ss[i].axis), src_ss[i].has_off ? " (explicit offsets)" : "");
            }
            GGML_ABORT("no common split state for %s [%s]", tensor->name, ggml_op_name(tensor->op));
        }
        return ret;
    };

    // Some ops process data on a per-row bases:
    auto handle_per_row = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_0);
        return src_ss[0];
    };

    // Some ops broadcast the src1 data across src0:
    auto handle_bin_bcast = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS &&
                tensor->src[1]->ne[src_ss[0].axis] == 1 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }

        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_LOCAL_PARTIAL && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        if (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_LOCAL_PARTIAL && src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[1];
        }
        if (src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && (src_ss[0].axis == src_ss[1].axis ||
           (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL)))) {
            return src_ss[0]; // GGML_OP_ADD_ID
        }
        GGML_ASSERT(tensor->src[2] == nullptr || src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_concat = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        const ggml_backend_meta_split_axis concat_axis = ggml_backend_meta_split_axis(ggml_get_op_params_i32(tensor, 0));
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis >= 0 && src_ss[1].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(concat_axis != src_ss[1].axis);
            return src_ss[1];
        }
        if (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(concat_axis != src_ss[0].axis);
            return src_ss[0];
        }
        if (src_ss[0].axis == src_ss[1].axis && src_ss[0].axis != concat_axis) {
            return src_ss[0];
        }
        if (src_ss[0].axis == concat_axis && src_ss[1].axis == concat_axis &&
                src_ss[0].has_off && src_ss[1].has_off) {

            GGML_ASSERT(src_ss[0].n_segments == 1);
            GGML_ASSERT(src_ss[1].n_segments == 1);
            const int64_t global_a = tensor->src[0]->ne[concat_axis];
            ggml_backend_meta_split_state ret = {concat_axis, {0}, {1}, 1, {0}, true};
            for (size_t j = 0; j < n_bufs; j++) {
                const int64_t ne_a = src_ss[0].ne[j];
                const int64_t ne_b = src_ss[1].ne[j];
                ret.ne[j] = ne_a + ne_b;
                if (ne_a > 0) {
                    if (ne_b > 0) {
                        GGML_ASSERT(src_ss[0].off[j] + ne_a == global_a);
                    }
                    ret.off[j] = src_ss[0].off[j];
                } else if (ne_b > 0) {
                    ret.off[j] = global_a + src_ss[1].off[j];
                }
            }
            return ret;
        }
        return handle_generic(src_ss, /*scalar_only =*/ true);
    };

    auto handle_mul_mat = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1, {0}, false};
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            ggml_backend_meta_split_state ret = src_ss[0];
            ret.axis = GGML_BACKEND_SPLIT_AXIS_0;
            if (ret.has_off) {

                for (size_t s = 0; s < ret.n_segments; s++) {
                    ret.nr[s] = 1;
                }
            } else {
                ret.nr[0] = 1;
                ret.n_segments = 1;
            }
            return ret;
        }
        if (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[1];
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(split_states_equal(src_ss[0], src_ss[1]));
            return {assume_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_PARTIAL, {0}, {1}, 1, {0}, false};
        }
        if (src_ss[0].axis == src_ss[1].axis && src_ss[0].axis >= GGML_BACKEND_SPLIT_AXIS_2 &&
                src_ss[0].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(split_states_equal(src_ss[0], src_ss[1]));
            return src_ss[0];
        }
        // batched matmul with the batches split across devices and a replicated activation
        if (src_ss[0].axis >= GGML_BACKEND_SPLIT_AXIS_2 && src_ss[0].axis < GGML_MAX_DIMS &&
                src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        GGML_ABORT("unsupported mul_mat split states: node=%s src0=%s axis=%d src1=%s axis=%d",
            tensor->name, tensor->src[0]->name, (int) src_ss[0].axis, tensor->src[1]->name, (int) src_ss[1].axis);

    };

    auto handle_mul_mat_id = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_2 &&
                (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED ||
                 src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_LOCAL_PARTIAL)) {
            return {GGML_BACKEND_SPLIT_AXIS_LOCAL_PARTIAL, {0}, {1}, 1, {0}, false};
        }
        auto ret = handle_mul_mat(src_ss);
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1 &&
                ggml_mul_mat_id_get_epilogue(tensor) == GGML_MUL_MAT_ID_EPILOGUE_SWIGLU) {
            GGML_ASSERT(ret.n_segments == 1 && !ret.has_off);
            for (size_t rank = 0; rank < n_bufs; ++rank) {
                GGML_ASSERT(ret.ne[rank] % 2 == 0);
                ret.ne[rank] /= 2;
            }
        }
        return ret;
    };

    auto handle_reshape = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        switch (src_ss[0].axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1:
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3: {
                int64_t base_ne_in = 1;
                for (int dim = 0; dim <= src_ss[0].axis; dim++) {
                    base_ne_in *= tensor->src[0]->ne[dim];
                }
                if (src_ss[0].n_segments == 1) {
                    base_ne_in /= src_ss[0].nr[0];
                    if (src_ss[0].axis == ggml_n_dims(tensor->src[0]) - 1 && src_ss[0].nr[0] == 1) {
                        return {ggml_backend_meta_split_axis(ggml_n_dims(tensor) - 1), {0}, {1}, 1, {0}, false};
                    }
                    if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && tensor->ne[0] == tensor->src[0]->ne[0] &&
                            tensor->ne[1] == 1 && src_ss[0].nr[0] == 1) {
                        bool complete_rows = true;
                        for (size_t j = 0; j < n_bufs; j++) {
                            const int64_t ne = src_ss[0].ne[j];
                            complete_rows = complete_rows && (ne == 0 || ne == tensor->src[0]->ne[0]);
                        }
                        if (complete_rows) {
                            // Move a complete dim-0 split to the following singleton dimension.
                            return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1, {0}, false};
                        }
                    }
                    if (tensor->src[0]->ne[src_ss[0].axis] == 1 && src_ss[0].nr[0] == 1) {

                        int64_t ne_before = 1;
                        for (int dim = 0; dim < GGML_MAX_DIMS && ne_before <= base_ne_in; dim++) {
                            if (ne_before == base_ne_in && tensor->ne[dim] == 1) {
                                return {ggml_backend_meta_split_axis(dim), {0}, {1}, 1, {0}, false};
                            }
                            ne_before *= tensor->ne[dim];
                        }
                    }
                }
                // Reshape outputs use one segment; split-state propagation merges source segments.
                int64_t base_ne_out = 1;
                for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                    base_ne_out *= tensor->ne[dim];
                    if (base_ne_out % base_ne_in == 0) {
                        return {ggml_backend_meta_split_axis(dim), {0}, {uint32_t(base_ne_out/base_ne_in)}, 1, {0}, false};
                    }
                    if (base_ne_out > base_ne_in) {
                        GGML_ASSERT(src_ss[0].n_segments == 1);
                        GGML_ASSERT(src_ss[0].nr[0]      == 1);
                        return {ggml_backend_meta_split_axis(dim), {0}, {1}, 1, {0}, false};
                    }
                }
                GGML_ABORT("shape mismatch for %s", ggml_op_name(tensor->op));
            }
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL:
            case GGML_BACKEND_SPLIT_AXIS_LOCAL_PARTIAL: {
                return src_ss[0];
            }
            default: {
                GGML_ABORT("fatal error");

            }
        }
    };

    auto handle_cpy = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
            return handle_reshape(src_ss);
        }
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_view = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (ggml_is_contiguous(tensor) && ggml_is_contiguous(tensor->src[0])) {
            return handle_reshape(src_ss);
        }
        const int axis = src_ss[0].axis;
        {
            bool all_strides_the_same = true;
            for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                if (tensor->ne[dim] == 1 && tensor->src[0]->ne[dim] == 1) {
                    continue;
                }
                if (tensor->nb[dim] != tensor->src[0]->nb[dim]) {
                    all_strides_the_same = false;
                    break;
                }
            }
            if (all_strides_the_same) {
                return src_ss[0];
            }
        }
        if (!ggml_is_permuted(tensor) && !ggml_is_permuted(tensor->src[0]) && axis >= 0 && axis < GGML_MAX_DIMS-1) {
            for (int dim = 0; dim < GGML_MAX_DIMS-1; dim++) {
                if (tensor->nb[dim+1] == tensor->src[0]->nb[axis+1]) {
                    return {ggml_backend_meta_split_axis(dim), {0}, {1}, 1, {0}, false};
                }
            }
            GGML_ABORT("fatal error");
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED || src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL ||
                src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_LOCAL_PARTIAL) {
            return src_ss[0];
        }
        GGML_ABORT("view of permuted tensor not implemented");

    };

    auto handle_permute = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        switch (src_ss[0].axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1:
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3: {
                GGML_ASSERT(src_ss[0].n_segments == 1 || src_ss[0].nr[0] == 1);
                return {ggml_backend_meta_split_axis(tensor->op_params[src_ss[0].axis]), {0}, {src_ss[0].nr[0]}, 1, {0}, false};
            }
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL:
            case GGML_BACKEND_SPLIT_AXIS_LOCAL_PARTIAL: {
                return src_ss[0];
            }
            default: {
                GGML_ABORT("fatal error");

            }
        }
    };

    auto handle_transpose = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        switch (src_ss[0].axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1: {
                GGML_ASSERT(src_ss[0].n_segments == 1 || src_ss[0].nr[0] == 1);
                return {ggml_backend_meta_split_axis(int(src_ss[0].axis) ^ 1), {0}, {src_ss[0].nr[0]}, 1, {0}, false};
            }
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3:
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
                return src_ss[0];
            }
            default: {
                GGML_ABORT("fatal error");

            }
        }
    };

    auto handle_get_rows = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        if (ggml_backend_meta_getrows_collective(src_ss[0].axis, src_ss[1].axis, tensor->type)) {

            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1, {0}, false};
        }

        if (src_ss[0].axis >= GGML_BACKEND_SPLIT_AXIS_2 && src_ss[0].axis < GGML_MAX_DIMS &&
                src_ss[1].axis == src_ss[0].axis - 1 && src_ss[0].n_segments == 1 && src_ss[1].n_segments == 1) {
            bool same_split = true;
            for (size_t j = 0; j < n_bufs; j++) {
                same_split = same_split && src_ss[0].ne[j]*src_ss[0].nr[0] == src_ss[1].ne[j]*src_ss[1].nr[0];
            }
            if (same_split) {
                return src_ss[0];
            }
        }
        return handle_generic(src_ss, /*scalar_only =*/ true);
    };

    auto handle_set_rows = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        if (!split_states_equal(src_ss[0], src_ss[2])) {
            auto ss_str = [&](const ggml_backend_meta_split_state & ss) {
                std::string str = std::string(ggml_backend_meta_split_axis_name(ss.axis)) + (ss.has_off ? " off" : "") +
                    " segs=" + std::to_string(ss.n_segments) + " {";
                for (size_t s = 0; s < ss.n_segments; s++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        str += (s + j > 0 ? ", " : "") + std::to_string(ss.ne[s*n_bufs + j]) +
                            (ss.has_off ? "@" + std::to_string(ss.off[s*n_bufs + j]) : "x" + std::to_string(ss.nr[s]));
                    }
                }
                return str + "}";
            };
            GGML_LOG_ERROR("%s: SET_ROWS %s: split state of %s [%s] differs from %s [%s]\n", __func__, tensor->name,
                tensor->src[0]->name, ss_str(src_ss[0]).c_str(), tensor->src[2]->name, ss_str(src_ss[2]).c_str());
            GGML_ABORT("SET_ROWS source and destination split differently");
        }
        return src_ss[0];
    };

    auto handle_rope = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        return src_ss[0];
    };

    bool split_state_fixed = false;

    auto handle_pad = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (ggml_backend_meta_pad_uneven(tensor, src_ss[0])) {

            const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);
            ggml_backend_meta_split_state ret = {GGML_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1, {0}, false};
            for (size_t j = 0; j < n_bufs; j++) {
                ret.ne[j] = tensor->ne[0] / (int64_t) n_bufs;
            }
            split_state_fixed = true;
            return ret;
        }
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(tensor->op_params[2*src_ss[0].axis + 0] == 0);
            GGML_ASSERT(tensor->op_params[2*src_ss[0].axis + 1] == 0);
        }
        return src_ss[0];
    };

    auto handle_flash_attn_ext = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(tensor->src[3] == nullptr || src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

        if (src_ss[0].has_off) {

            GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_2);
            ggml_backend_meta_split_state ret = src_ss[0];
            ret.axis = GGML_BACKEND_SPLIT_AXIS_1;
            return ret;
        }

        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(tensor->src[4] == nullptr || src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1, {0}, false};
        }

        GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_2);
        const bool kv_split = src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_2 &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_2;
        const bool kv_mirrored = src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED;
        GGML_ASSERT(kv_split || kv_mirrored);
        GGML_ASSERT(tensor->src[4] == nullptr || src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_0);
        return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1, {0}, false};
    };

    auto handle_lightning_indexer = [&](
            const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        for (size_t i = 0; i < 4; i++) {
            GGML_ASSERT(src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1, {0}, false};
    };

    auto handle_qsa_select = [&](
            const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        const size_t n_src = ggml_get_op_params_i32(tensor, 3) == 1 ? 4 : 6;
        for (size_t i = 0; i < n_src; i++) {
            GGML_ASSERT(src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1, {0}, false};
    };

    auto handle_qsa_expand = [&](
            const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        for (size_t i = 0; i < 3; i++) {
            GGML_ASSERT(src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1, {0}, false};
    };

    auto handle_qsa_attn = [&](
            const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1, {0}, false};
        }
        GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1 && !src_ss[0].has_off);
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_1);
        return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1, {0}, false};
    };

    auto handle_ssm_conv = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis == src_ss[1].axis) {
            if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0) {
                return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1, {0}, false};
            }
            if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1) {
                return {GGML_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1, {0}, false};
            }
        }
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_gated_delta_net = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_1);
        // state shape is [S_v, S_v, H_v, n_seqs] (s0 only); the heads dim is its own axis 2,
        // so a head-aligned split on the input cache lands on axis 2 here.
        GGML_ASSERT(src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_2 || src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_1 || src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_0);
        return {GGML_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1, {0}, false};
    };

    auto handle_seq_scatter = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        const int axis = ggml_get_op_params_i32(tensor, 0);
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {

            GGML_ABORT("%s: %s: source is split along axis %d",
                __func__, tensor->name, (int) src_ss[0].axis);
        }
        if (n_bufs == 1) {
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1, {0}, false};
        }
        ggml_backend_meta_split_state ret = {ggml_backend_meta_split_axis(axis), {0}, {1}, 1, {0}, false};
        for (size_t j = 0; j < n_bufs; j++) {
            int64_t t0 = 0, nj = 0;
            ggml_seq_token_share(tensor->ne[axis], (int64_t) n_bufs, (int64_t) j, &t0, &nj);
            ret.ne[j] = nj;
        }
        split_state_fixed = true;
        return ret;
    };

    auto handle_seq_gather = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        const int axis = ggml_get_op_params_i32(tensor, 0);
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED || n_bufs == 1) {
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1, {0}, false};
        }
        GGML_ASSERT(src_ss[0].axis == ggml_backend_meta_split_axis(axis));
        GGML_ASSERT(src_ss[0].n_segments == 1 && src_ss[0].nr[0] == 1);
        int64_t ne_sum = 0;
        for (size_t j = 0; j < n_bufs; j++) {
            ne_sum += src_ss[0].ne[j];
        }
        GGML_ASSERT(ne_sum == tensor->ne[axis]);
        return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1, {0}, false};
    };

    auto handle_dsv4_hc = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        bool all_mirrored = true;
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr) {
                continue;
            }
            all_mirrored = all_mirrored && src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED;
        }
        if (all_mirrored) {
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1, {0}, false};
        }
        auto token_split = [&](size_t i) -> ggml_backend_meta_split_state {
            const ggml_backend_meta_split_state & ss = src_ss[i];
            GGML_ASSERT(!ss.has_off && ss.n_segments == 1 && ss.nr[0] == 1);
            if (ss.axis != ggml_n_dims(tensor->src[i]) - 1) {
                for (size_t k = 0; k < GGML_MAX_SRC; ++k) {
                    const ggml_tensor * in = tensor->src[k];
                    if (!in) { continue; }
                    const auto & state = src_ss[k];
                    GGML_LOG_ERROR("HC layout node=%s op=%s failed_input=%zu input=%zu src=%s producer=%s ne=[%lld,%lld,%lld,%lld] axis=%d segments=%u offset=%d\n",
                            tensor->name, ggml_op_name(tensor->op), i, k, in->name, ggml_op_name(in->op),
                            (long long)in->ne[0], (long long)in->ne[1], (long long)in->ne[2], (long long)in->ne[3],
                            (int)state.axis, state.n_segments, (int)state.has_off);
                    for (size_t s=0; s<state.n_segments; ++s) for (size_t r=0; r<n_bufs; ++r) {
                        GGML_LOG_ERROR("HC range input=%zu segment=%zu rank=%zu extent=%lld offset=%lld repeats=%u\n", k,s,r,
                                (long long)state.ne[s*n_bufs+r], (long long)state.off[s*n_bufs+r], state.nr[s]);
                    }
                }
            }
            GGML_ASSERT(ss.axis == ggml_n_dims(tensor->src[i]) - 1);
            return ss;
        };
        auto same_token_split = [&](const ggml_backend_meta_split_state & a, const ggml_backend_meta_split_state & b) {
            for (size_t j = 0; j < n_bufs; j++) {
                GGML_ASSERT(a.ne[j] == b.ne[j]);
            }
        };
        if (tensor->op == GGML_OP_DSV4_HC_PRE) {

            const ggml_backend_meta_split_state x_ss = token_split(0);
            same_token_split(x_ss, token_split(1));
            ggml_backend_meta_split_state ret = x_ss;
            ret.axis = GGML_BACKEND_SPLIT_AXIS_1;
            split_state_fixed = true;
            return ret;
        }
        if (tensor->op == GGML_OP_DSV4_HC_POST) {

            const ggml_backend_meta_split_state res_ss = token_split(1);
            same_token_split(res_ss, token_split(0));
            same_token_split(res_ss, token_split(2));
            GGML_ASSERT(tensor->src[3] == nullptr || src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            split_state_fixed = true;
            return res_ss;
        }

        return handle_generic(src_ss, /*scalar_only =*/ true);
    };

    auto calculate_split_state = [&]() -> ggml_backend_meta_split_state {
        if (ggml_nelements(tensor) == 0) {
            return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1, {0}, false};
        }
        if (ggml_backend_buffer_get_usage(tensor->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE && tensor->view_src == nullptr) {
            if (ggml_backend_meta_buffer_is_shared(tensor->buffer)) {

                return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1, {0}, false};
            }
            ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(tensor->buffer));
            const ggml_backend_meta_device_context * dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
            ggml_backend_meta_split_state ret = dev_ctx->get_split_state(tensor, dev_ctx->get_split_state_ud);
            GGML_ASSERT(ret.n_segments <= GGML_BACKEND_META_MAX_SEGMENTS);
            if (ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
                const int64_t granularity = ret.axis == GGML_BACKEND_SPLIT_AXIS_0 ? ggml_blck_size(tensor->type) : 1;
                if (ret.has_off) {

                    for (size_t s = 0; s < ret.n_segments; s++) {
                        GGML_ASSERT(ret.nr[s] == 1);
                        for (size_t j = 0; j < n_bufs; j++) {
                            GGML_ASSERT(ret.off[s*n_bufs + j] >= 0);
                            GGML_ASSERT(ret.off[s*n_bufs + j] % granularity == 0);
                            GGML_ASSERT(ret.ne[s*n_bufs + j]  % granularity == 0);
                            GGML_ASSERT(ret.off[s*n_bufs + j] + ret.ne[s*n_bufs + j] <= tensor->ne[ret.axis]);
                        }
                    }
                } else {
                    int64_t ne_sum = 0;
                    for (size_t s = 0; s < ret.n_segments; s++) {
                        for (size_t j = 0; j < n_bufs; j++) {
                            GGML_ASSERT(ret.ne[s*n_bufs + j] % granularity == 0);
                            ne_sum += ret.ne[s*n_bufs + j] * ret.nr[s];
                        }
                    }
                    GGML_ASSERT(ne_sum == tensor->ne[ret.axis]);
                }
            } else if (ret.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
                GGML_ASSERT(ret.n_segments == 1);
                GGML_ASSERT(ret.nr[0] == 1);
            }
            return ret;
        }

        std::vector<ggml_backend_meta_split_state> src_ss(GGML_MAX_SRC, {GGML_BACKEND_SPLIT_AXIS_NONE, {0}, {1}, 1, {0}, false});
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                src_ss[i] = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1, {0}, false};
                continue;
            }
            if (tensor->src[i]->buffer == nullptr || !ggml_backend_buffer_is_meta(tensor->src[i]->buffer)) {
                src_ss[i] = {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1, {0}, false};
                continue;
            }
            src_ss[i] = ggml_backend_meta_get_split_state(stc, tensor->src[i], /*assume_sync =*/ true);
            GGML_ASSERT(src_ss[i].axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
        }

        ggml_backend_meta_split_state split_state;
        switch (tensor->op) {
            case GGML_OP_NONE: {
                if (tensor->view_src != nullptr) {
                    if (tensor->view_src->buffer == nullptr || !ggml_backend_buffer_is_meta(tensor->view_src->buffer)) {
                        split_state = {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1, {0}, false};
                    } else {
                        // full-tensor view created with ggml_view_tensor, transparent for the split state
                        split_state = ggml_backend_meta_get_split_state(stc, tensor->view_src, assume_sync);
                    }
                } else {
                    split_state = {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1, {0}, false};
                }
            } break;
            case GGML_OP_DUP: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_ADD:
            case GGML_OP_ADD_ID: {
                split_state = handle_bin_bcast(src_ss);
            } break;
            case GGML_OP_ADD1:
            case GGML_OP_ACC: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SUB:
            case GGML_OP_MUL:
            case GGML_OP_DIV: {
                split_state = handle_bin_bcast(src_ss);
            } break;
            case GGML_OP_SQR:
            case GGML_OP_SQRT:
            case GGML_OP_LOG:
            case GGML_OP_SIN:
            case GGML_OP_COS: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_SUM: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SUM_ROWS:
            case GGML_OP_CUMSUM:
            case GGML_OP_MEAN:
            case GGML_OP_ARGMAX:
            case GGML_OP_COUNT_EQUAL: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_REPEAT:
            case GGML_OP_REPEAT_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_CONCAT: {
                split_state = handle_concat(src_ss);
            } break;
            case GGML_OP_SILU_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_NORM:
            case GGML_OP_RMS_NORM:
            case GGML_OP_RMS_NORM_BACK:
            case GGML_OP_GROUP_NORM:
            case GGML_OP_L2_NORM: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_MUL_MAT:
                split_state = handle_mul_mat(src_ss);
                break;
            case GGML_OP_MUL_MAT_ID: {
                split_state = handle_mul_mat_id(src_ss);
            } break;
            case GGML_OP_OUT_PROD: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SCALE: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_SET: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_CPY: {
                split_state = handle_cpy(src_ss);
            } break;
            case GGML_OP_CONT:
            case GGML_OP_RESHAPE: {
                split_state = handle_reshape(src_ss);
            } break;
            case GGML_OP_VIEW: {
                split_state = handle_view(src_ss);
            } break;
            case GGML_OP_PERMUTE: {
                split_state = handle_permute(src_ss);
            } break;
            case GGML_OP_TRANSPOSE: {
                split_state = handle_transpose(src_ss);
            } break;
            case GGML_OP_GET_ROWS: {
                split_state = handle_get_rows(src_ss);
            } break;
            case GGML_OP_GET_ROWS_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SET_ROWS: {
                split_state = handle_set_rows(src_ss);
            } break;
            case GGML_OP_DIAG:
            case GGML_OP_DIAG_MASK_INF:
            case GGML_OP_DIAG_MASK_ZERO: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SOFT_MAX:
            case GGML_OP_SOFT_MAX_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_ROPE: {
                split_state = handle_rope(src_ss);
            } break;
            case GGML_OP_ROPE_BACK: {
                split_state = handle_rope(src_ss);
            } break;
            case GGML_OP_CLAMP: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_CONV_TRANSPOSE_1D:
            case GGML_OP_IM2COL:
            case GGML_OP_IM2COL_BACK:
            case GGML_OP_IM2COL_3D:
            case GGML_OP_CONV_2D:
            case GGML_OP_CONV_3D:
            case GGML_OP_CONV_2D_DW:
            case GGML_OP_CONV_TRANSPOSE_2D:
            case GGML_OP_POOL_1D:
            case GGML_OP_POOL_2D:
            case GGML_OP_POOL_2D_BACK:
            case GGML_OP_UPSCALE: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_PAD: {
                split_state = handle_pad(src_ss);
            } break;
            case GGML_OP_PAD_REFLECT_1D:
            case GGML_OP_ROLL:
            case GGML_OP_ARANGE:
            case GGML_OP_TIMESTEP_EMBEDDING: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_ARGSORT: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_TOP_K: {
                if (ggml_backend_meta_topk_collective(src_ss[0].axis, tensor->src[0]->type)) {

                    split_state = {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1, {0}, false};
                } else {
                    split_state = handle_per_row(src_ss);
                }
            } break;
            case GGML_OP_LEAKY_RELU: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_TRI: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_FILL: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_FLASH_ATTN_EXT: {
                split_state = handle_flash_attn_ext(src_ss);
            } break;
            case GGML_OP_FLASH_ATTN_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SSM_CONV: {
                split_state = handle_ssm_conv(src_ss);
            } break;
            case GGML_OP_SSM_SCAN:
            case GGML_OP_WIN_PART:
            case GGML_OP_WIN_UNPART:
            case GGML_OP_GET_REL_POS:
            case GGML_OP_ADD_REL_POS:
            case GGML_OP_RWKV_WKV6:
            case GGML_OP_GATED_LINEAR_ATTN:
            case GGML_OP_RWKV_WKV7:
            case GGML_OP_SOLVE_TRI: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_GATED_DELTA_NET: {
                split_state = handle_gated_delta_net(src_ss);
            } break;
            case GGML_OP_LIGHTNING_INDEXER: {
                split_state = handle_lightning_indexer(src_ss);
            } break;
            case GGML_OP_QSA_SELECT: {
                split_state = handle_qsa_select(src_ss);
            } break;
            case GGML_OP_QSA_ATTN: {
                split_state = handle_qsa_attn(src_ss);
            } break;
            case GGML_OP_QSA_EXPAND: {
                split_state = handle_qsa_expand(src_ss);
            } break;
            case GGML_OP_DSV4_HC_COMB:
            case GGML_OP_DSV4_HC_PRE:
            case GGML_OP_DSV4_HC_POST: {
                split_state = handle_dsv4_hc(src_ss);
            } break;
            case GGML_OP_SEQ_SCATTER: {
                split_state = handle_seq_scatter(src_ss);
            } break;
            case GGML_OP_SEQ_GATHER: {
                split_state = handle_seq_gather(src_ss);
            } break;
            case GGML_OP_UNARY: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_MAP_CUSTOM1:
            case GGML_OP_MAP_CUSTOM2:
            case GGML_OP_MAP_CUSTOM3:
            case GGML_OP_CUSTOM: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_CROSS_ENTROPY_LOSS:
            case GGML_OP_CROSS_ENTROPY_LOSS_BACK: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_OPT_STEP_ADAMW:
            case GGML_OP_OPT_STEP_SGD:
            case GGML_OP_GLU: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            default: {
                GGML_ABORT("ggml op not implemented: %s", ggml_op_name(tensor->op));
                split_state = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1, {0}, false};
            } break;
        }
        if (!split_state_fixed && split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS) {
            bool first_src_split_by_axis = true;
            bool has_off_src = false;
            const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);

            for (size_t i = 0; i < GGML_MAX_SRC; i++) {
                if (tensor->src[i] == nullptr || src_ss[i].axis < 0 || src_ss[i].axis >= GGML_MAX_DIMS) {
                    continue;
                }
                if (src_ss[i].has_off) {
                    if (tensor->op == GGML_OP_VIEW || tensor->op == GGML_OP_RESHAPE || tensor->op == GGML_OP_CONT ||
                            tensor->op == GGML_OP_CPY || tensor->op == GGML_OP_PERMUTE) {
                        split_state = ggml_backend_meta_map_has_off_state(tensor, tensor->src[i], src_ss[i],
                            split_state.axis, local_offs, n_bufs);
                    }
                    has_off_src = true;
                    first_src_split_by_axis = false;
                    continue;
                }
                if (has_off_src) {

                    continue;
                }
                if (first_src_split_by_axis) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        // Take over ratio from src:
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            split_state.ne[s*n_bufs + j] = 0;
                        }
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            split_state.ne[j] += src_ss[i].ne[s*n_bufs + j] * src_ss[i].nr[s];
                        }
                        split_state.ne[j] *= tensor->ne[split_state.axis];
                        if (split_state.ne[j] != 0 || tensor->src[i]->ne[src_ss[i].axis] != 0) {
                            const int64_t div = tensor->src[i]->ne[src_ss[i].axis] * split_state.nr[0];
                            GGML_ASSERT(split_state.ne[j] % div == 0);
                            split_state.ne[j] /= div;
                        }
                    }
                } else {
                    GGML_ASSERT(split_state.n_segments == 1);
                    for (size_t j = 0; j < n_bufs; j++) {
                        // Assert that ratio is consistent:
                        int64_t sum = 0;
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            sum += src_ss[i].ne[s*n_bufs + j] * src_ss[i].nr[s];
                        }
                        GGML_ASSERT(split_state.ne[j]*split_state.nr[0] * tensor->src[i]->ne[src_ss[i].axis]
                                                                 == sum * tensor->ne[split_state.axis]);
                    }
                }
                first_src_split_by_axis = false;
            }
            GGML_ASSERT(!first_src_split_by_axis);
        }

        if ((tensor->flags & GGML_TENSOR_FLAG_EXPERT_PARALLEL_PARTIAL) != 0 &&
                split_state.axis == GGML_BACKEND_SPLIT_AXIS_LOCAL_PARTIAL) {
            split_state = {assume_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_PARTIAL,
                {0}, {1}, 1, {0}, false};
        }
        return split_state;
    };

    const std::pair key = std::make_pair(tensor, assume_sync);
    auto it = buf_ctx->split_state_cache[meta_descriptor_lane].find(key);
    if (it != buf_ctx->split_state_cache[meta_descriptor_lane].end() && memcmp(it->second.tensor_copy, (const char *) tensor, sizeof(it->second.tensor_copy)) != 0) {
        buf_ctx->split_state_cache[meta_descriptor_lane].clear();
        it = buf_ctx->split_state_cache[meta_descriptor_lane].end();
    }

    ggml_backend_meta_split_state ret;
    if (it == buf_ctx->split_state_cache[meta_descriptor_lane].end()) {

        static thread_local bool walking = false;
        if (!walking && ggml_backend_meta_pipeline_mode()) {
            struct guard { bool & flag; ~guard() { flag=false; } } reset{walking};
            walking=true;
            struct frame { const ggml_tensor * t; int next; };
            std::vector<frame> todo{{tensor,0}};
            std::unordered_set<const ggml_tensor *> active{tensor}, done;
            while (!todo.empty()) {
                auto & f=todo.back();
                if (f.next < GGML_MAX_SRC && (ggml_backend_buffer_get_usage(f.t->buffer)==GGML_BACKEND_BUFFER_USAGE_COMPUTE || f.t->view_src)) {
                    const ggml_tensor * child=f.t->src[f.next++];
                    if (!child || child==f.t || done.count(child) || !child->buffer || !ggml_backend_buffer_is_meta(child->buffer)) { continue; }

                    auto * cb = static_cast<ggml_backend_meta_buffer_context *>(child->buffer->context);
                    const auto & cache = cb->split_state_cache[meta_descriptor_lane];
                    auto cached = cache.find(std::make_pair(child,true));
                    if (cached != cache.end() && memcmp(cached->second.tensor_copy, child, sizeof(cached->second.tensor_copy)) == 0) {
                        done.insert(child);
                        continue;
                    }
                    if (!active.insert(child).second) { GGML_ABORT("cycle in Meta split graph: %s -> %s", f.t->name, child->name); }
                    todo.push_back({child,0});
                } else {
                    const ggml_tensor * completed=f.t;
                    todo.pop_back(); active.erase(completed); done.insert(completed);
                    if (completed!=tensor) { ggml_backend_meta_get_split_state(stc,completed,true); }
                }
            }
        }
        const ggml_backend_meta_split_state split_state = calculate_split_state();

        it = buf_ctx->split_state_cache[meta_descriptor_lane].try_emplace(key).first;
        it->second.split_state = split_state;
        it->second.local_offs  = std::move(local_offs);
        memcpy(it->second.tensor_copy, tensor, sizeof(it->second.tensor_copy));
        ret = split_state;
        if (buf_ctx->debug > 0) {
            std::string srcs_info;
            for (size_t i = 0; i < GGML_MAX_SRC; i++) {
                if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                    continue;
                }
                if (!srcs_info.empty()) {
                    srcs_info += ", ";
                }
                const ggml_backend_meta_split_state split_state =
                        ggml_backend_meta_get_split_state(tensor->src[i], true);
                const char * axis_name = ggml_backend_meta_split_axis_name(split_state.axis);
                std::string ne_info;
                if (split_state.has_off) {
                    for (size_t s = 0; s < split_state.n_segments; s++) {
                        for (size_t j = 0; j < n_bufs; j++) {
                            if (!ne_info.empty()) {
                                ne_info += ", ";
                            }
                            ne_info += std::to_string(split_state.ne[s*n_bufs + j]) + "@" + std::to_string(split_state.off[s*n_bufs + j]);
                        }
                    }
                } else {
                    GGML_ASSERT(split_state.n_segments == 1);
                    for (size_t j = 0; j < n_bufs; j++) {
                        if (!ne_info.empty()) {
                            ne_info += ", ";
                        }
                        ne_info += std::to_string(split_state.ne[j]) + "x" + std::to_string(split_state.nr[0]);
                    }
                }
                srcs_info += std::string(tensor->src[i]->name) + "[" + ggml_op_name(tensor->src[i]->op) + ", " + axis_name + ", {" + ne_info + "}]";
            }
            std::string ne_info;
            for (size_t j = 0; j < n_bufs; j++) {
                if (!ne_info.empty()) {
                    ne_info += ", ";
                }
                const ggml_backend_meta_split_state & ss = ret;
                if (ss.has_off) {
                    ne_info += std::to_string(ss.ne[j]) + "@" + std::to_string(ss.off[j]);
                } else {
                    ne_info += std::to_string(ss.ne[j]) + "x" + std::to_string(ss.nr[0]);
                }
            }
            std::string local_info;
            for (size_t j = 0; j < it->second.local_offs.size(); j++) {
                local_info += (j > 0 ? ", " : " local {") + std::to_string(it->second.local_offs[j]);
            }
            if (!local_info.empty()) {
                local_info += "}";
            }
            GGML_LOG_DEBUG("SPLIT_STATE: {%s} -> %s[%s, %s, {%s}]%s\n", srcs_info.c_str(), tensor->name, ggml_op_name(tensor->op),
                ggml_backend_meta_split_axis_name(ret.axis), ne_info.c_str(), local_info.c_str());
        }
    } else {
        ret = it->second.split_state;
    }

    GGML_ASSERT(ret.axis != GGML_BACKEND_SPLIT_AXIS_NONE);
#ifndef NDEBUG
    if (ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
        if (ret.has_off) {

            for (size_t s = 0; s < ret.n_segments; s++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    assert(ret.off[s*n_bufs + j] >= 0);
                    assert(ret.off[s*n_bufs + j] + ret.ne[s*n_bufs + j] <= tensor->ne[int(ret.axis)]);
                }
            }
        } else {
            int64_t ne_ret = 0;
            for (size_t s = 0; s < ret.n_segments; s++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    ne_ret += ret.ne[s*n_bufs + j] * ret.nr[s];
                }
            }
            assert(ne_ret == tensor->ne[int(ret.axis)]);
        }
    }
#endif // NDEBUG
    return ret;
}

static bool ggml_backend_meta_is_host_view(const struct ggml_tensor * tensor) {
    return ggml_is_view(tensor) && ggml_backend_buffer_is_host(tensor->view_src->buffer);
}

static struct ggml_backend_meta_split_state ggml_backend_meta_get_split_state(const struct ggml_tensor * tensor, bool assume_sync) {
    // [TAG_META_HOST_VIEWS]
    // TODO: technically, this check should not be needed if the backend scheduler correctly prevents assigning
    //       such host-buffer views to the meta backend. figure out how to update the scheduler logic to achieve that
    //       ref: https://github.com/ggml-org/llama.cpp/pull/30217
    if (!ggml_backend_buffer_is_meta(tensor->buffer)) {
        GGML_ASSERT(ggml_backend_meta_is_host_view(tensor));

        // the view is not allocated in the meta buffer, it is not split across the sub-devices
        return { GGML_BACKEND_SPLIT_AXIS_NONE, {0}, {1}, 1, {0}, false };
    }

    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    ggml_backend_meta_simple_tensor_container * p_stc = &buf_ctx->get_simple_tensor_container(tensor);
    if (buf_ctx->meta_is_external_batch() && p_stc != &buf_ctx->stc_static &&
            p_stc->simple_tensors.find(tensor) == p_stc->simple_tensors.end()) {
        p_stc = &buf_ctx->get_external_container();
    }
    return ggml_backend_meta_get_split_state(*p_stc, tensor, assume_sync);
}

bool ggml_single_pool(const ggml_tensor * tensor, size_t rank,
        ggml_left_cell emit, void * user) {
    const auto * part = ggml_next_column(tensor, rank);
    if (!part || !emit) return false;
    auto * ctx = static_cast<ggml_backend_meta_buffer_context *>(tensor->buffer->context);
    const auto ss = ggml_backend_meta_get_split_state(ctx->stc_static, tensor, true);
    if (ss.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) return emit(user, -1, 0, 0, 0);
    if (ss.axis < 0 || ss.axis >= 4 || tensor->ne[ss.axis] <= 0 || part->ne[ss.axis] < 0) return false;
    const auto ranks = ctx->bufs.size();
    const auto dim = size_t(tensor->ne[ss.axis]);
    const auto part_dim = size_t(part->ne[ss.axis]);
    size_t logical = 0, physical = 0;
    if (ss.has_off) {
        if (ss.n_segments != 1 || ss.nr[0] != 1 || ss.off[rank] < 0 || ss.ne[rank] < 0) return false;
        const auto off = size_t(ss.off[rank]);
        return off <= dim && part_dim == size_t(ss.ne[rank]) && part_dim <= dim-off &&
                (!part_dim || emit(user, int(ss.axis), off, 0, part_dim));
    }
    for (size_t s = 0; s < size_t(ss.n_segments); ++s) {
        for (size_t r = 0; r < size_t(ss.nr[s]); ++r) {
            for (size_t j = 0; j < ranks; ++j) {
                const auto ne = ss.ne[s*ranks+j];
                if (ne < 0 || size_t(ne) > dim-logical) return false;
                const auto n = size_t(ne);
                if (j == rank && n) {
                    if (n > part_dim-physical || !emit(user, int(ss.axis), logical, physical, n)) return false;
                    physical += n;
                }
                logical += n;
            }
        }
    }
    return logical == dim && physical == part_dim;
}

static size_t ggml_backend_meta_get_split_state_local_offs(const struct ggml_tensor * tensor, size_t j) {
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    const auto it = buf_ctx->split_state_cache[meta_descriptor_lane].find(std::make_pair(tensor, true));
    GGML_ASSERT(it != buf_ctx->split_state_cache[meta_descriptor_lane].end());
    if (j >= it->second.local_offs.size()) {

        return tensor->view_offs;
    }
    return it->second.local_offs[j];
}

static void * ggml_backend_meta_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_UNUSED(buffer);
    return (void *) 0x1000000000000000; // FIXME
}

static enum ggml_status ggml_backend_meta_buffer_init_tensor_impl(ggml_backend_meta_simple_tensor_container & stc, ggml_tensor * tensor) {
    meta_arena_lease lease(stc.writer.get(), "init", &stc);
    GGML_ASSERT(ggml_backend_buffer_is_meta(tensor->buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    if (lease.acquired) {
        meta_external_recycle(stc, buf_ctx);
    }
    meta_submission_refresh(stc, buf_ctx);
    const size_t n_simple_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);

    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(stc, tensor, /*assume_sync =*/ true);
    GGML_ASSERT(ggml_nelements(tensor) == 0 || split_state.axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
    GGML_ASSERT(split_state.n_segments <= GGML_BACKEND_META_MAX_SEGMENTS);

    int split_dim = split_state.axis;
    int64_t ne[GGML_MAX_DIMS];
    size_t  nb[GGML_MAX_DIMS];
    for (size_t k = 0; k < GGML_MAX_DIMS; k++) {
        ne[k] = tensor->ne[k];
        nb[k] = tensor->nb[k];
    }

    const bool view_src_is_meta = tensor->view_src != nullptr && ggml_backend_buffer_is_meta(tensor->view_src->buffer);
    ggml_backend_meta_split_state split_state_view_src = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1, {0}, false};
    if (view_src_is_meta && split_dim >= 0 && split_dim < GGML_MAX_DIMS) {
        split_state_view_src = ggml_backend_meta_get_split_state(tensor->view_src, /*assume_sync =*/ true);
    }

    const bool view_src_full_copy = view_src_is_meta && split_dim >= 0 && split_dim < GGML_MAX_DIMS &&
        (split_state_view_src.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED ||
         split_state_view_src.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL  ||
         split_state_view_src.axis == GGML_BACKEND_SPLIT_AXIS_LOCAL_PARTIAL);

    std::vector<ggml_tensor *> simple_tensors;
    simple_tensors.reserve(n_simple_bufs);

    const bool tensor_is_expert = (tensor->flags & GGML_TENSOR_FLAG_EXPERT) != 0;
    for (size_t j = 0; j < n_simple_bufs; j++) {
        const bool j_expert = tensor_is_expert && j < stc.expert_ctxs.size() &&
            ggml_backend_meta_buft_simple_expert_buft(tensor->buffer->buft, j) != nullptr;
        ggml_context          * simple_ctx = j_expert ? stc.expert_ctxs[j].get() : stc.ctxs[j].get();
        ggml_backend_buffer_t   simple_buf = j_expert ? buf_ctx->expert_bufs[j].get() : buf_ctx->bufs[j];

        if (split_dim >= 0 && split_dim < GGML_MAX_DIMS) {
            // TODO: the following assert fails for llama-parallel even though the results are correct:
            // GGML_ASSERT(ggml_is_contiguously_allocated(tensor));
            ne[split_dim] = 0;
            for (size_t s = 0; s < split_state.n_segments; s++) {
                ne[split_dim] += split_state.ne[s*n_simple_bufs + j] * split_state.nr[s];
            }
            const ggml_tensor * view_src_simple = nullptr;
            if (split_state_view_src.has_off) {
                view_src_simple = ggml_backend_meta_buffer_simple_tensor(tensor->view_src, j);
                if (view_src_simple == nullptr) {
                    GGML_ABORT("fatal error: %s: view source %s has no simple tensor on device %zu\n",
                        tensor->name, tensor->view_src->name, j);
                }
            }
            for (int i = 0; i < GGML_MAX_DIMS; i++) {
                if (tensor->nb[i] <= tensor->nb[split_dim] || view_src_full_copy) {

                    continue;
                }
                if (view_src_simple != nullptr) {
                    int dim_src = -1;
                    for (int d = 0; d < GGML_MAX_DIMS; d++) {
                        if (tensor->view_src->nb[d] == tensor->nb[i]) {
                            dim_src = d;
                            break;
                        }
                    }
                    if (dim_src < 0) {
                        GGML_ABORT("fatal error: %s: no source dimension matches nb[%d] = %zu\n",
                            tensor->name, i, tensor->nb[i]);
                    }
                    GGML_ASSERT((tensor->nb[i] * view_src_simple->nb[dim_src]) % tensor->view_src->nb[dim_src] == 0);
                    nb[i] = tensor->nb[i] * view_src_simple->nb[dim_src] / tensor->view_src->nb[dim_src];
                } else {
                    nb[i] = tensor->nb[i] * ne[split_dim]/tensor->ne[split_dim];
                }
            }
        }

        if (meta_submission_bound != 0 &&
                &stc != &buf_ctx->stc_static && !j_expert) {
            auto & allocated = stc.descriptor_allocated[j];
            if (allocated >= meta_submission_bound) { GGML_ABORT("submission descriptor graph bound exceeded"); }
            if (stc.descriptor_pages.empty()) { stc.descriptor_pages.resize(n_simple_bufs); }
            auto & pages = stc.descriptor_pages[j];
            if (!pages.empty()) { simple_ctx = pages.back().get(); }
            if (ggml_get_mem_size(simple_ctx)-ggml_used_mem(simple_ctx) < ggml_tensor_overhead()) {
                const size_t entries = std::min<size_t>(256, meta_submission_bound - allocated);
                ggml_init_params page{entries*ggml_tensor_overhead(),nullptr,true};
                pages.emplace_back(ggml_init(page));
                GGML_ASSERT(pages.back());
                simple_ctx = pages.back().get();
            }
            ++allocated;
        }
        const size_t capacity = ggml_get_mem_size(simple_ctx);
        const size_t used = ggml_used_mem(simple_ctx);
        if (used > capacity || ggml_tensor_overhead() > capacity - used) {
            GGML_ABORT("Meta descriptor budget exhausted: node=%s op=%s rank=%zu lane=%d arena=%p indexed=%zu used=%zu capacity=%zu need=%zu", tensor->name, ggml_op_name(tensor->op), j, meta_descriptor_lane, (void *)&stc, stc.simple_tensors.size(), used, capacity, ggml_tensor_overhead());
        }
        ggml_tensor * t_ij = ggml_new_tensor(simple_ctx, tensor->type, GGML_MAX_DIMS, ne);
        t_ij->op = tensor->op;
        for (int i = 0; i < GGML_MAX_DIMS; i++) {
            t_ij->nb[i] = nb[i];
        }
        t_ij->flags = tensor->flags;
        memcpy(t_ij->op_params, tensor->op_params, sizeof(tensor->op_params));
        if (tensor->op == GGML_OP_SEQ_SCATTER) {

            const int axis = ggml_get_op_params_i32(tensor, 0);
            GGML_ASSERT(axis == split_dim && tensor->ne[axis] == tensor->src[0]->ne[axis]);
            int64_t t0 = 0, nj = 0;
            ggml_seq_token_share(tensor->ne[axis], (int64_t) n_simple_bufs, (int64_t) j, &t0, &nj);
            GGML_ASSERT(nj == ne[axis]);
            ggml_set_op_params_i32(t_ij, 1, (int32_t) t0);
            ggml_set_op_params_i32(t_ij, 2, (int32_t) nj);
        }
        if (tensor->op == GGML_OP_MUL_MAT_ID && tensor->src[0] != nullptr) {

            const ggml_backend_meta_split_state weight_ss =
                ggml_backend_meta_get_split_state(stc, tensor->src[0], /*assume_sync =*/ true);
            if (weight_ss.axis == GGML_BACKEND_SPLIT_AXIS_2) {

                int64_t expert_offset = 0;
                for (size_t jj = 0; jj < j; jj++) {
                    for (size_t s = 0; s < weight_ss.n_segments; s++) {
                        expert_offset += weight_ss.ne[s*n_simple_bufs + jj] * weight_ss.nr[s];
                    }
                }
                ggml_mul_mat_id_set_expert_parallel(t_ij, true);
                ggml_mul_mat_id_set_expert_offset(t_ij, (int32_t) expert_offset);

                ggml_mul_mat_id_set_n_expert_total(t_ij, (int32_t) tensor->src[0]->ne[2]);

                ggml_mul_mat_id_set_layer(t_ij, ggml_expert_layer_of_name(tensor->src[0]->name));
                ggml_mul_mat_id_set_device(t_ij, ggml_backend_meta_buft_simple_device(tensor->buffer->buft, j));
                ggml_mul_mat_id_set_assignment(t_ij, ggml_expert_assignment_of_weight(tensor->src[0]));
            }
        }
        if (tensor_is_expert && split_state.axis == GGML_BACKEND_SPLIT_AXIS_2) {

            int64_t expert_base = 0;
            for (size_t jj = 0; jj < j; jj++) {
                for (size_t s = 0; s < split_state.n_segments; s++) {
                    expert_base += split_state.ne[s*n_simple_bufs + jj] * split_state.nr[s];
                }
            }
            ggml_backend_buffer_type_t expert_buft = ggml_backend_meta_buft_simple_expert_buft(tensor->buffer->buft, j);
            ggml_backend_dev_t expert_dev = expert_buft != nullptr ? ggml_backend_buft_get_device(expert_buft) : nullptr;
            ggml_backend_reg_t expert_reg = expert_dev != nullptr ? ggml_backend_dev_backend_reg(expert_dev) : nullptr;
            if (expert_reg != nullptr) {
                typedef void (*ggml_backend_expert_set_tensor_base_t)(ggml_backend_buffer_type_t, const ggml_tensor *, int64_t);
                auto set_tensor_base = (ggml_backend_expert_set_tensor_base_t)
                    ggml_backend_reg_get_proc_address(expert_reg, "ggml_backend_cuda_expert_set_tensor_base");
                if (set_tensor_base != nullptr) {
                    set_tensor_base(expert_buft, t_ij, expert_base);
                }
            }
        }
        if (tensor->op == GGML_OP_FLASH_ATTN_EXT && ggml_get_op_params_i32(tensor, 5) < 0) {

            const ggml_tensor * q_src = tensor->src[0];
            const ggml_tensor * k_src = tensor->src[1];
            GGML_ASSERT(q_src != nullptr && k_src != nullptr);

            const ggml_backend_meta_split_state q_ss = ggml_backend_meta_get_split_state(stc, q_src, /*assume_sync =*/ true);
            const ggml_backend_meta_split_state k_ss = ggml_backend_meta_get_split_state(stc, k_src, /*assume_sync =*/ true);
            GGML_ASSERT(q_ss.has_off && k_ss.has_off);
            GGML_ASSERT(q_ss.axis == GGML_BACKEND_SPLIT_AXIS_2 && k_ss.axis == GGML_BACKEND_SPLIT_AXIS_2);
            GGML_ASSERT(q_ss.n_segments == 1 && k_ss.n_segments == 1 && q_ss.nr[0] == 1 && k_ss.nr[0] == 1);

            const int64_t n_gqa = q_src->ne[2] / k_src->ne[2];
            const int64_t q0    = q_ss.off[j];
            const int64_t kv0   = k_ss.off[j];

            int64_t g0 = (kv0 + 1)*n_gqa - q0;
            if (g0 < 0 || g0 >= q_ss.ne[j]) {

                g0 = 0;
            } else {

                GGML_ASSERT(g0 <= 6 && q_ss.ne[j] - g0 <= 6);
            }
            ggml_set_op_params_i32(t_ij, 5, (int32_t) g0);
        }
        ggml_set_name(t_ij, tensor->name);
        t_ij->buffer = simple_buf;
        t_ij->view_src = tensor->view_src;
        t_ij->view_offs = tensor->view_offs;
        if (t_ij->view_src != nullptr && ggml_backend_buffer_is_meta(t_ij->view_src->buffer)) {
            t_ij->view_src = ggml_backend_meta_buffer_simple_tensor(tensor->view_src, j);
            if (split_dim >= 0 && split_dim < GGML_MAX_DIMS) {
                if (split_state_view_src.has_off) {

                    ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ true);
                    t_ij->view_offs = ggml_backend_meta_get_split_state_local_offs(tensor, j);
                } else if (t_ij->view_offs > 0) {
                    GGML_ASSERT(tensor->ne[split_dim] != 0);
                    if (view_src_full_copy) {

                        if (split_state.n_segments != 1) {
                            GGML_ABORT("%s: %s: view source %s is not split along a dimension and the copy has %u "
                                "segments, which this backend cannot place\n",
                                __func__, tensor->name, tensor->view_src->name, (unsigned) split_state.n_segments);
                        }
                        int64_t off_j = 0;
                        if (split_state.has_off) {
                            off_j = split_state.off[j];
                        } else {
                            for (size_t jj = 0; jj < j; jj++) {
                                off_j += split_state.ne[jj] * split_state.nr[0];
                            }
                        }
                        int64_t unit = 0;
                        if (split_dim == 0) {
                            const int64_t blck = (int64_t) ggml_blck_size(tensor->type);
                            if ((int64_t) tensor->nb[0] % blck != 0) {
                                GGML_ABORT("%s: %s: split axis 0 of type %s has no byte offset per element\n",
                                    __func__, tensor->name, ggml_type_name(tensor->type));
                            }
                            unit = (int64_t) tensor->nb[0] / blck;
                        } else {
                            unit = (int64_t) tensor->nb[split_dim];
                        }
                        t_ij->view_offs = tensor->view_offs + (size_t) (off_j * unit);
                    } else {
                        const int split_dim_view_src = split_state_view_src.axis;
                        if (split_dim_view_src < 0 || split_dim_view_src >= GGML_MAX_DIMS) {
                            GGML_ABORT("%s: %s: view offset %zu cannot be resolved, the view source %s has split "
                                "axis %s and the tensor has split axis %d\n",
                                __func__, tensor->name, (size_t) t_ij->view_offs, tensor->view_src->name,
                                ggml_backend_meta_split_axis_name(split_state_view_src.axis), split_dim);
                        }

                        // The offset can be internal to the data split, in those cases the view offset should not be scaled.
                        // If however, the offset is larger than the data split then it needs to be scaled proportionally.
                        bool split_internal_offset = t_ij->view_offs <= tensor->view_src->nb[split_dim_view_src];
                        for (int i = 0; i < GGML_MAX_DIMS; i++) {
                            const size_t dim_size = tensor->ne[i] * tensor->nb[i];
                            if (tensor->view_offs <= dim_size && dim_size < tensor->nb[split_dim]) {
                                split_internal_offset = true;
                                break;
                            }
                        }
                        if (!split_internal_offset) {
                            t_ij->view_offs = t_ij->view_offs * ne[split_dim]/tensor->ne[split_dim];
                        }
                    }
                }
            }
        }
        // TODO: revisit once the graph allocator has been refactored, see https://github.com/ggml-org/llama.cpp/pull/25051#issuecomment-4842873396
        ggml_backend_buffer_t init_buf = simple_buf;
        if (t_ij->view_src != nullptr) {
            t_ij->data = (char *) t_ij->view_src->data + t_ij->view_offs;
            // views inherit the source slice's concrete sub-buffer (issue 22197)
            if (tensor->view_src != nullptr && ggml_backend_buffer_is_meta(tensor->view_src->buffer)
                    && t_ij->view_src->buffer != nullptr) {
                t_ij->buffer = t_ij->view_src->buffer;
                init_buf     = t_ij->view_src->buffer;
            }
        } else if (simple_buf != nullptr) {
            if (ggml_backend_buffer_is_multi_buffer(simple_buf)) {
                GGML_ABORT("multi buffers are not supported by the meta backend");
            }
            t_ij->data = (char *) ggml_backend_buffer_get_base(simple_buf)
                + size_t(tensor->data) - size_t(ggml_backend_buffer_get_base(tensor->buffer));
        }

        if (init_buf) {
            // the backend that owns the buffer will set .extra
            ggml_backend_buffer_init_tensor(init_buf, t_ij);
        } else {
            t_ij->extra = tensor->extra;
        }

        for (int i = 0; i < GGML_MAX_SRC; i++) {
            t_ij->src[i] = tensor->src[i];
            if (tensor->src[i] == tensor) {
                t_ij->src[i] = t_ij;
            } else if (t_ij->src[i] != nullptr && ggml_backend_buffer_is_meta(t_ij->src[i]->buffer)) {
                t_ij->src[i] = ggml_backend_meta_buffer_simple_tensor(tensor->src[i], j);
            }
        }

        simple_tensors.push_back(t_ij);
    }

    if (tensor->op == GGML_OP_CONCAT) {
        for (size_t j = 0; j < n_simple_bufs; j++) {
            if (ggml_nelements(simple_tensors[j]) == 0) {
                simple_tensors[j]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
            }
        }
        stc.simple_tensors.insert_or_assign(tensor, std::move(simple_tensors));
        return GGML_STATUS_SUCCESS;
    }
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (tensor->src[i] == nullptr || !ggml_backend_buffer_is_meta(tensor->src[i]->buffer)) {
            continue;
        }

        const ggml_backend_meta_split_state split_state_src = ggml_backend_meta_get_split_state(tensor->src[i], /*assume_sync =*/ true);
        if (split_state_src.axis < 0 || split_state_src.axis >= GGML_MAX_DIMS) {
            continue;
        }
        for (size_t j = 0; j < n_simple_bufs; j++) {
            int64_t ne_sum = 0;
            for (size_t s = 0; s < split_state_src.n_segments; s++) {
                ne_sum += split_state_src.ne[s*n_simple_bufs + j] * split_state_src.nr[s];
            }
            if (ne_sum == 0) {
                simple_tensors[j]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
            }
        }
    }

    if (tensor->op == GGML_OP_GATED_DELTA_NET) {
        for (size_t j = 0; j < n_simple_bufs; ++j) {
            const auto * local = simple_tensors[j];
            if (local && (local->flags & GGML_TENSOR_FLAG_COMPUTE) && !local->src[2]) {
                GGML_LOG_ERROR("GDN missing value slice: tensor=%s rank=%zu/%zu local_elements=%lld global_value=%s\n",
                        tensor->name, j, n_simple_bufs, (long long) ggml_nelements(local),
                        tensor->src[2] ? tensor->src[2]->name : "(null)");
                return GGML_STATUS_FAILED;
            }
        }
    }
    stc.simple_tensors.insert_or_assign(tensor, std::move(simple_tensors));

    return GGML_STATUS_SUCCESS;
}

static enum ggml_status ggml_backend_meta_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    buf_ctx->stc_compute_index[meta_descriptor_lane] = buf_ctx->stc_compute_index_next[meta_descriptor_lane];
    const bool outer_allocating = meta_allocating;
    meta_allocating = true;
    const enum ggml_status status = ggml_backend_meta_buffer_init_tensor_impl(buf_ctx->get_simple_tensor_container(tensor), tensor);
    meta_allocating = outer_allocating;
    return status;
}

static void ggml_backend_meta_buffer_memset_tensor(
        ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {

    const size_t n_bufs = ggml_backend_meta_buffer_is_shared(buffer) ? 1 : ggml_backend_meta_buffer_n_bufs(buffer);
    const ggml_backend_meta_split_state split_state =
            ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    ggml_backend_meta_check_tensor(__func__, tensor, split_state);

    if (split_state.has_off || split_state.n_segments != 1 || split_state.nr[0] != 1) {
        GGML_ASSERT(split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS);
        GGML_ASSERT(split_state.nr[0] != 0);
        GGML_ASSERT(tensor->ne[3] == 1);

        std::vector<size_t> simple_offsets(n_bufs, 0);
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(tensor->ne[2] == 1);

            const size_t row_stride = tensor->nb[1];
            GGML_ASSERT(offset % row_stride == 0);
            GGML_ASSERT(size   % row_stride == 0);
            const int64_t row_start = offset / row_stride;
            const int64_t row_count = size   / row_stride;
            GGML_ASSERT(row_start + row_count <= tensor->ne[1]);

            const int64_t blck_size = ggml_blck_size(tensor->type);
            for (size_t s = 0; s < split_state.n_segments; s++) {
                for (size_t r = 0; r < split_state.nr[s]; r++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                        GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                        for (int64_t row = 0; row < row_count; row++) {
                            ggml_backend_tensor_memset(simple_tensor, value,
                                    simple_offsets[j] + (row_start + row)*simple_tensor->nb[1], nbytes);
                        }
                        simple_offsets[j] += nbytes;
                    }
                }
            }
            return;
        }

        GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);

        const size_t row_stride = tensor->nb[2];
        GGML_ASSERT(offset % row_stride == 0);
        GGML_ASSERT(size   % row_stride == 0);
        const int64_t row_start = offset / row_stride;
        const int64_t row_count = size   / row_stride;
        GGML_ASSERT(row_start + row_count <= tensor->ne[2]);

        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t r = 0; r < split_state.nr[s]; r++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t nbytes = split_state.ne[s*n_bufs + j] * tensor->nb[1];
                    for (int64_t row = 0; row < row_count; row++) {
                        ggml_backend_tensor_memset(simple_tensor, value,
                                simple_offsets[j] + (row_start + row)*simple_tensor->nb[2], nbytes);
                    }
                    simple_offsets[j] += nbytes;
                }
            }
        }
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        / chunk_size_full;
            const int64_t i_stop  = (offset + size) / chunk_size_full;
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size == 0) {
                    continue;
                }
                for (int64_t i = i_start; i < i_stop; i++) {
                    ggml_backend_tensor_memset(simple_tensor, value, i*chunk_size, chunk_size);
                }
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
            GGML_ASSERT(value == 0);
            [[fallthrough]];
        }
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                ggml_backend_tensor_memset(simple_tensor, value, offset, size);
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static bool ggml_backend_meta_exact_allreduce();

static void ggml_backend_meta_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {

    const size_t n_bufs = ggml_backend_meta_buffer_is_shared(buffer) ? 1 : ggml_backend_meta_buffer_n_bufs(buffer);
    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    ggml_backend_meta_check_tensor(__func__, tensor, split_state);

    if (split_state.has_off) {

        GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 || split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);
        std::vector<size_t> simple_offsets(n_bufs, 0);

        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(tensor->ne[2] == 1);

            const size_t row_stride = tensor->nb[1];
            GGML_ASSERT(offset % row_stride == 0);
            GGML_ASSERT(size   % row_stride == 0);
            const int64_t row_start = offset / row_stride;
            const int64_t row_count = size   / row_stride;
            GGML_ASSERT(row_start + row_count <= tensor->ne[1]);

            const int64_t blck_size = ggml_blck_size(tensor->type);
            for (size_t s = 0; s < split_state.n_segments; s++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    const int64_t ne = split_state.ne[s*n_bufs + j];
                    GGML_ASSERT(ne % blck_size == 0);
                    const size_t nbytes     = ne/blck_size * tensor->nb[0];
                    const size_t src_offset = split_state.off[s*n_bufs + j]/blck_size * tensor->nb[0];
                    ggml_backend_tensor_set_2d(simple_tensor, (const char *) data + src_offset,
                        simple_offsets[j] + row_start * simple_tensor->nb[1], nbytes,
                        row_count, simple_tensor->nb[1], tensor->nb[1]);
                    simple_offsets[j] += nbytes;
                }
            }
            return;
        }

        GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);

        const size_t row_stride = tensor->nb[2];
        GGML_ASSERT(offset % row_stride == 0);
        GGML_ASSERT(size   % row_stride == 0);
        const int64_t row_start = offset / row_stride;
        const int64_t row_count = size   / row_stride;
        GGML_ASSERT(row_start + row_count <= tensor->ne[2]);

        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const int64_t ne = split_state.ne[s*n_bufs + j];
                const size_t nbytes     = ne * tensor->nb[1];
                const size_t src_offset = split_state.off[s*n_bufs + j] * tensor->nb[1];
                ggml_backend_tensor_set_2d(simple_tensor, (const char *) data + src_offset,
                    simple_offsets[j] + row_start * simple_tensor->nb[2], nbytes,
                    row_count, simple_tensor->nb[2], tensor->nb[2]);
                simple_offsets[j] += nbytes;
            }
        }
        return;
    }

    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        GGML_ASSERT(split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS);
        GGML_ASSERT(split_state.nr[0] != 0);
        GGML_ASSERT(tensor->ne[3] == 1);

        size_t offset_data = 0;
        std::vector<size_t> simple_offsets(n_bufs, 0);
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(tensor->ne[2] == 1);

            const size_t row_stride = tensor->nb[1];
            GGML_ASSERT(offset % row_stride == 0);
            GGML_ASSERT(size   % row_stride == 0);
            const int64_t row_start = offset / row_stride;
            const int64_t row_count = size   / row_stride;
            GGML_ASSERT(row_start + row_count <= tensor->ne[1]);

            const int64_t blck_size = ggml_blck_size(tensor->type);
            for (size_t s = 0; s < split_state.n_segments; s++) {
                for (size_t r = 0; r < split_state.nr[s]; r++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                        GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                        ggml_backend_tensor_set_2d(simple_tensor, (const char *) data + offset_data,
                            simple_offsets[j] + row_start * simple_tensor->nb[1], nbytes,
                            row_count, simple_tensor->nb[1], tensor->nb[1]);
                        offset_data       += nbytes;
                        simple_offsets[j] += nbytes;
                    }
                }
            }
            GGML_ASSERT(offset_data*row_count == size);
            return;
        }
        GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);

        const size_t row_stride = tensor->nb[2];
        GGML_ASSERT(offset % row_stride == 0);
        GGML_ASSERT(size   % row_stride == 0);
        const int64_t row_start = offset / row_stride;
        const int64_t row_count = size   / row_stride;
        GGML_ASSERT(row_start + row_count <= tensor->ne[2]);

        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t r = 0; r < split_state.nr[s]; r++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t nbytes = split_state.ne[s*n_bufs + j] * tensor->nb[1];
                    ggml_backend_tensor_set_2d(simple_tensor, (const char *) data + offset_data,
                        simple_offsets[j] + row_start * simple_tensor->nb[2], nbytes,
                        row_count, simple_tensor->nb[2], tensor->nb[2]);
                    offset_data       += nbytes;
                    simple_offsets[j] += nbytes;
                }
            }
        }
        GGML_ASSERT(offset_data*row_count == size);
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                const size_t simple_offset = i_start * chunk_size_j;
                if (tensor->ne[2] > 1 && split_state.axis < GGML_BACKEND_SPLIT_AXIS_2 &&
                        strstr(tensor->name, "_exps.weight") != nullptr && ggml_backend_meta_exact_allreduce()) {
                    const size_t rows = size / chunk_size_full;
                    const size_t batch_rows = std::min(rows, std::max<size_t>(1, (8u << 20) / chunk_size_j));
                    std::vector<uint8_t> packed(batch_rows * chunk_size_j);
                    for (size_t first = 0; first < rows; first += batch_rows) {
                        const size_t count = std::min(batch_rows, rows - first);
                        for (size_t r = 0; r < count; ++r) {
                            memcpy(packed.data() + r*chunk_size_j, (const uint8_t *)data + (first+r)*chunk_size_full + offset_j, chunk_size_j);
                        }
                        ggml_backend_tensor_set(simple_tensor, packed.data(), simple_offset + first*chunk_size_j, count*chunk_size_j);
                    }
                } else {
                    ggml_backend_tensor_set_2d(simple_tensor, (const char *) data + offset_j, simple_offset, chunk_size_j, i_stop - i_start, chunk_size_j, chunk_size_full);
                }
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                ggml_backend_tensor_set(simple_tensor, data, offset, size);
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
            GGML_ASSERT(tensor->type == GGML_TYPE_F32);
            GGML_ASSERT(offset % sizeof(float) == 0);
            GGML_ASSERT(size   % sizeof(float) == 0);
            const size_t n_values = size / sizeof(float);
            size_t n_contributors = 0;
            for (size_t j = 0; j < n_bufs; j++) {
                n_contributors += split_state.ne[j] != 0;
            }
            const bool has_contributor_mask = n_contributors != 0;
            if (!has_contributor_mask) {
                n_contributors = n_bufs;
            }
            std::vector<float> tmp(n_values);
            for (size_t i = 0; i < n_values; i++) {
                tmp[i] = ((const float *) data)[i] / n_contributors;
            }
            std::vector<float> zero;
            if (has_contributor_mask) {
                zero.resize(n_values, 0.0f);
            }
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const float * partial = has_contributor_mask && split_state.ne[j] == 0 ? zero.data() : tmp.data();
                ggml_backend_tensor_set(simple_tensor, partial, offset, size);
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

template<typename PartAt>
static void ggml_backend_meta_read_parts(const ggml_tensor * tensor, void * data, size_t offset, size_t size,
        size_t n_bufs, const ggml_backend_meta_split_state & split_state, const PartAt & part_at) {
    ggml_backend_meta_check_tensor(__func__, tensor, split_state);

    if (split_state.has_off) {

        GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 || split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);
        std::vector<size_t> simple_offsets(n_bufs, 0);

        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(tensor->ne[2] == 1);

            const size_t row_stride = tensor->nb[1];
            GGML_ASSERT(offset % row_stride == 0);
            GGML_ASSERT(size   % row_stride == 0);
            const int64_t row_start = offset / row_stride;
            const int64_t row_count = size   / row_stride;
            GGML_ASSERT(row_start + row_count <= tensor->ne[1]);

            const int64_t blck_size = ggml_blck_size(tensor->type);
            std::vector<uint8_t> covered(tensor->ne[0], 0);
            for (size_t s = 0; s < split_state.n_segments; s++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    const ggml_tensor * simple_tensor = part_at(j);
                    const int64_t ne  = split_state.ne[s*n_bufs + j];
                    const int64_t off = split_state.off[s*n_bufs + j];
                    GGML_ASSERT(ne % blck_size == 0);
                    const size_t nbytes = ne/blck_size * tensor->nb[0];

                    int64_t i_start = off;
                    const int64_t i_stop = off + ne;
                    while (i_start < i_stop) {
                        if (covered[i_start]) {
                            i_start++;
                            continue;
                        }
                        int64_t i_end = i_start + 1;
                        while (i_end < i_stop && !covered[i_end]) {
                            i_end++;
                        }
                        const size_t src_offset = simple_offsets[j] + (i_start - off)/blck_size * tensor->nb[0];
                        ggml_backend_tensor_get_2d(simple_tensor, (char *) data + i_start/blck_size * tensor->nb[0],
                            src_offset, (i_end - i_start)/blck_size * tensor->nb[0],
                            row_count, simple_tensor->nb[1], tensor->nb[1]);
                        std::fill(covered.begin() + i_start, covered.begin() + i_end, 1);
                        i_start = i_end;
                    }
                    simple_offsets[j] += nbytes;
                }
            }
            return;
        }

        GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);

        const size_t row_stride = tensor->nb[2];
        GGML_ASSERT(offset % row_stride == 0);
        GGML_ASSERT(size   % row_stride == 0);
        const int64_t row_start = offset / row_stride;
        const int64_t row_count = size   / row_stride;
        GGML_ASSERT(row_start + row_count <= tensor->ne[2]);

        std::vector<uint8_t> covered(tensor->ne[1], 0);
        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t j = 0; j < n_bufs; j++) {
                const ggml_tensor * simple_tensor = part_at(j);
                const int64_t ne  = split_state.ne[s*n_bufs + j];
                const int64_t off = split_state.off[s*n_bufs + j];
                const size_t nbytes = ne * tensor->nb[1];

                int64_t i_start = off;
                const int64_t i_stop = off + ne;
                while (i_start < i_stop) {
                    if (covered[i_start]) {
                        i_start++;
                        continue;
                    }
                    int64_t i_end = i_start + 1;
                    while (i_end < i_stop && !covered[i_end]) {
                        i_end++;
                    }
                    const size_t src_offset = simple_offsets[j] + (i_start - off) * tensor->nb[1];
                    ggml_backend_tensor_get_2d(simple_tensor, (char *) data + i_start * tensor->nb[1],
                        src_offset, (i_end - i_start) * tensor->nb[1],
                        row_count, simple_tensor->nb[2], tensor->nb[2]);
                    std::fill(covered.begin() + i_start, covered.begin() + i_end, 1);
                    i_start = i_end;
                }
                simple_offsets[j] += nbytes;
            }
        }
        return;
    }

    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        GGML_ASSERT(split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS);
        GGML_ASSERT(split_state.nr[0] != 0);
        GGML_ASSERT(tensor->ne[3] == 1);

        size_t offset_data = 0;
        std::vector<size_t> simple_offsets(n_bufs, 0);
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(tensor->ne[2] == 1);

            const size_t row_stride = tensor->nb[1];
            GGML_ASSERT(offset % row_stride == 0);
            GGML_ASSERT(size   % row_stride == 0);
            const int64_t row_start = offset / row_stride;
            const int64_t row_count = size   / row_stride;
            GGML_ASSERT(row_start + row_count <= tensor->ne[1]);

            const int64_t blck_size = ggml_blck_size(tensor->type);
            for (size_t s = 0; s < split_state.n_segments; s++) {
                for (size_t r = 0; r < split_state.nr[s]; r++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        const ggml_tensor * simple_tensor = part_at(j);
                        GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                        ggml_backend_tensor_get_2d(simple_tensor, (char *) data + offset_data,
                            simple_offsets[j] + row_start * simple_tensor->nb[1], nbytes,
                            row_count, simple_tensor->nb[1], tensor->nb[1]);
                        offset_data       += nbytes;
                        simple_offsets[j] += nbytes;
                    }
                }
            }
            GGML_ASSERT(offset_data*row_count == size);
            return;
        }
        GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);

        const size_t row_stride = tensor->nb[2];
        GGML_ASSERT(offset % row_stride == 0);
        GGML_ASSERT(size   % row_stride == 0);
        const int64_t row_start = offset / row_stride;
        const int64_t row_count = size   / row_stride;
        GGML_ASSERT(row_start + row_count <= tensor->ne[2]);

        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t r = 0; r < split_state.nr[s]; r++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    const ggml_tensor * simple_tensor = part_at(j);
                    const size_t nbytes = split_state.ne[s*n_bufs + j] * tensor->nb[1];
                    ggml_backend_tensor_get_2d(simple_tensor, (char *) data + offset_data,
                        simple_offsets[j] + row_start * simple_tensor->nb[2], nbytes,
                        row_count, simple_tensor->nb[2], tensor->nb[2]);
                    offset_data       += nbytes;
                    simple_offsets[j] += nbytes;
                }
            }
        }
        GGML_ASSERT(offset_data*row_count == size);
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_bufs; j++){
                const ggml_tensor * simple_tensor = part_at(j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                const size_t simple_offset = i_start * chunk_size_j;
                ggml_backend_tensor_get_2d(simple_tensor, (char *) data + offset_j, simple_offset, chunk_size_j, i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            // TODO other simple backend may be better
            const ggml_tensor * simple_tensor = part_at(0);
            ggml_backend_tensor_get(simple_tensor, data, offset, size);
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    const size_t n_bufs = ggml_backend_meta_buffer_is_shared(buffer) ? 1 : ggml_backend_meta_buffer_n_bufs(buffer);
    const auto split = ggml_backend_meta_get_split_state(tensor, false);
    ggml_backend_meta_read_parts(tensor, data, offset, size, n_bufs, split,
            [tensor](size_t j) { return ggml_backend_meta_buffer_simple_tensor(tensor, j); });
}

static void ggml_backend_meta_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    const size_t n_bufs = buf_ctx->shared_bufs ? 1 : buf_ctx->bufs.size();
    for (size_t i = 0; i < n_bufs; i++) {
        ggml_backend_buffer_clear(buf_ctx->bufs[i], value);
    }
    for (size_t i = 0; i < buf_ctx->expert_bufs.size(); i++) {
        if (buf_ctx->expert_bufs[i]) {
            ggml_backend_buffer_clear(buf_ctx->expert_bufs[i].get(), value);
        }
    }
}

static void ggml_backend_meta_buffer_reset(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    const size_t n_bufs = buf_ctx->shared_bufs ? 1 : buf_ctx->bufs.size();
    for (size_t i = 0; i < n_bufs; i++) {
        ggml_backend_buffer_reset(buf_ctx->bufs[i]);
    }
    for (size_t i = 0; i < buf_ctx->expert_bufs.size(); i++) {
        if (buf_ctx->expert_bufs[i]) {
            ggml_backend_buffer_reset(buf_ctx->expert_bufs[i].get());
        }
    }
}

static const ggml_backend_buffer_i ggml_backend_meta_buffer_iface = {
    /* .free_buffer     = */ ggml_backend_meta_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_meta_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_meta_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_meta_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_meta_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_meta_buffer_get_tensor,
    /* .set_tensor_2d   = */ nullptr,
    /* .get_tensor_2d   = */ nullptr,
    /* .cpy_tensor      = */ nullptr,
    /* .clear           = */ ggml_backend_meta_buffer_clear,
    /* .reset           = */ ggml_backend_meta_buffer_reset,
};

bool ggml_backend_buffer_is_meta(ggml_backend_buffer_t buf) {
    return buf != nullptr && buf->iface.free_buffer == ggml_backend_meta_buffer_iface.free_buffer;
}

static constexpr float GGML_META_COLLECT_PAD_VAL = -FLT_MAX;
static constexpr float GGML_META_COLLECT_PAD_ID  = 16777215.0f;

enum ggml_backend_meta_collect_kind {
    GGML_BACKEND_META_COLLECT_ALLREDUCE = 0,
    GGML_BACKEND_META_COLLECT_TOPK,
    GGML_BACKEND_META_COLLECT_GETROWS,
    GGML_BACKEND_META_COLLECT_PAD,
    GGML_BACKEND_META_COLLECT_ASSIST,
    GGML_BACKEND_META_COLLECT_QSA_SELECT,

    GGML_BACKEND_META_COLLECT_REDUCE_SCATTER,
    GGML_BACKEND_META_COLLECT_ALL_GATHER,
};

static bool ggml_backend_meta_collect_gathers(int kind) {
    return kind == GGML_BACKEND_META_COLLECT_TOPK || kind == GGML_BACKEND_META_COLLECT_GETROWS ||
           kind == GGML_BACKEND_META_COLLECT_QSA_SELECT;
}

static bool ggml_backend_meta_collect_merges(int kind) {
    return kind == GGML_BACKEND_META_COLLECT_TOPK;
}

struct ggml_backend_meta_aux_bind {
    ggml_tensor * tensor;
    ggml_tensor * dst;
    size_t        offset;
};

struct ggml_backend_meta_aux_graph {
    ggml_cgraph *                                graph = nullptr;
    std::vector<ggml_backend_meta_aux_bind>      binds;
};

struct ggml_backend_meta_collect {
    int                                      kind   = GGML_BACKEND_META_COLLECT_ALLREDUCE;
    int                                      i_node = -1;

    int                                      i_gather = -1;

    int                                      i_delayed = -1;
    std::vector<ggml_tensor *>                reduce_first;

    int                                      axis   = -1;
    std::vector<ggml_backend_meta_aux_graph> local;
    std::vector<ggml_backend_meta_aux_graph> merge;
    std::vector<ggml_tensor *>               reduce;
    std::vector<ggml_tensor *>               reduce_out;
    std::vector<int64_t>                     off;
    std::vector<ggml_tensor *>               ag_src;

    struct ag_member {
        int i_node = -1;    
        int i_src  = -1;    
    };
    std::vector<ag_member>                   ag_extra;
    std::vector<ggml_tensor *>               ag_src2;    
    std::vector<ggml_tensor *>               ag_dst2;
    std::vector<int64_t>                     ag_off2;

    size_t n_ag() const { return 1 + ag_extra.size(); }
    std::vector<ggml_backend_meta_assist_rank> assist;
};

static bool ggml_backend_meta_node_topk_collective(const struct ggml_tensor * node) {
    return node->op == GGML_OP_TOP_K && node->src[0] != nullptr && node->src[0]->buffer != nullptr &&
           ggml_backend_buffer_is_meta(node->src[0]->buffer) &&
           ggml_backend_meta_topk_collective(ggml_backend_meta_get_split_state(node->src[0],   true).axis, node->src[0]->type);
}

static bool ggml_backend_meta_node_getrows_collective(const struct ggml_tensor * node) {
    return node->op == GGML_OP_GET_ROWS && node->src[0] != nullptr && node->src[1] != nullptr &&
           node->src[0]->buffer != nullptr && ggml_backend_buffer_is_meta(node->src[0]->buffer) &&
           node->src[1]->buffer != nullptr && ggml_backend_buffer_is_meta(node->src[1]->buffer) &&
           ggml_backend_meta_getrows_collective(
               ggml_backend_meta_get_split_state(node->src[0],   true).axis,
               ggml_backend_meta_get_split_state(node->src[1],   true).axis, node->type);
}

static constexpr int64_t GGML_META_QSA_SELECT_TOKENS_PER_BACKEND = 16;

static bool ggml_backend_meta_node_qsa_select_collective(const struct ggml_tensor * node) {
    if (node->op != GGML_OP_QSA_SELECT || ggml_get_op_params_i32(node, 3) != 1) {
        return false;
    }

    for (int i = 0; i < 4; i++) {
        const ggml_tensor * src = node->src[i];
        if (src == nullptr || src->buffer == nullptr || !ggml_backend_buffer_is_meta(src->buffer) ||
                ggml_backend_meta_get_split_state(src,   true).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return false;
        }
    }
    const int64_t n_backends = (int64_t) ggml_backend_meta_buft_n_bufts(node->src[0]->buffer->buft);
    return n_backends > 1 && node->ne[1] >= GGML_META_QSA_SELECT_TOKENS_PER_BACKEND*n_backends;
}

static bool ggml_backend_meta_node_pad_uneven(const struct ggml_tensor * node) {
    return node->op == GGML_OP_PAD && node->src[0] != nullptr && node->src[0]->buffer != nullptr &&
           ggml_backend_buffer_is_meta(node->src[0]->buffer) &&
           ggml_backend_meta_pad_uneven(node, ggml_backend_meta_get_split_state(node->src[0],   true));
}

static bool ggml_backend_meta_node_seq_scatter_split(const struct ggml_tensor * node) {
    return node->op == GGML_OP_SEQ_SCATTER && node->src[0] != nullptr && node->src[0]->buffer != nullptr &&
           ggml_backend_buffer_is_meta(node->src[0]->buffer) &&
           ggml_backend_meta_buffer_n_bufs(node->src[0]->buffer) > 1;
}

static bool ggml_backend_meta_node_noop_view(const struct ggml_tensor * node, const struct ggml_tensor * src) {
    if ((node->op != GGML_OP_RESHAPE && node->op != GGML_OP_VIEW) || node->src[0] != src) {
        return false;
    }
    const struct ggml_tensor * root = src->view_src != nullptr ? src->view_src : src;
    const size_t               offs = src->view_src != nullptr ? src->view_offs : 0;
    return node->view_src == root && node->view_offs == offs && node->type == src->type &&
           ggml_nelements(node) == ggml_nelements(src) && ggml_is_contiguous(node) && ggml_is_contiguous(src);
}

static bool ggml_backend_meta_node_seq_gather(const struct ggml_tensor * node) {
    return node->op == GGML_OP_SEQ_GATHER && node->src[0] != nullptr && node->src[0]->buffer != nullptr &&
           ggml_backend_buffer_is_meta(node->src[0]->buffer) &&
           ggml_backend_meta_buffer_n_bufs(node->src[0]->buffer) > 1;
}

struct ggml_backend_meta_collect_plan {
    int64_t k;
    int64_t n_cols;
    int64_t n_slots;
    int64_t n_rows;
    int64_t row0;
};

static ggml_tensor * ggml_backend_meta_aux_copy(ggml_context * ctx, ggml_tensor * tensor, ggml_tensor * view) {
    ggml_tensor * result = ggml_view_4d(ctx, view, view->ne[0], view->ne[1], view->ne[2], view->ne[3],
            view->nb[1], view->nb[2], view->nb[3], 0);
    result->op     = GGML_OP_CPY;
    result->src[0] = tensor;
    result->src[1] = result;
    return result;
}

static ggml_tensor * ggml_backend_meta_aux_input(ggml_context * ctx, ggml_tensor * t, ggml_backend_meta_aux_graph & aux) {
    ggml_tensor * leaf = ggml_new_tensor(ctx, t->type, GGML_MAX_DIMS, t->ne);
    std::copy(t->nb, t->nb + GGML_MAX_DIMS, leaf->nb);
    aux.binds.push_back({leaf, t, 0});
    return leaf;
}

static void ggml_backend_meta_build_topk_local(
        ggml_context * ctx, const ggml_backend_meta_collect_plan & p,
        ggml_tensor * src, ggml_tensor * cand, int64_t i_slot, ggml_backend_meta_aux_graph & aux) {
    const int64_t slot_off  = i_slot * p.k;
    const int64_t k_loc     = std::min(p.k, p.n_rows);
    const size_t  plane_off = (size_t) p.n_slots * (size_t) p.n_cols * sizeof(float);

    aux.graph = ggml_new_graph_custom(ctx, 64, /*grads =*/ false);
    src = ggml_backend_meta_aux_input(ctx, src, aux);

    ggml_tensor * zero = ggml_fill(ctx, cand, 0.0f);
    aux.binds.push_back({zero, cand, 0});
    ggml_build_forward_expand(aux.graph, zero);

    if (k_loc > 0) {
        ggml_tensor * loc = ggml_top_k(ctx, ggml_reshape_2d(ctx, src, p.n_rows, p.n_cols), k_loc);
        ggml_tensor * gids = ggml_backend_meta_aux_copy(ctx,
                ggml_scale_bias(ctx, ggml_cast(ctx, loc, GGML_TYPE_F32), 1.0f, (float) p.row0),
                ggml_view_2d(ctx, cand, k_loc, p.n_cols, (size_t) p.n_slots * sizeof(float),
                    plane_off + (size_t) slot_off * sizeof(float)));
        ggml_tensor * vals = ggml_backend_meta_aux_copy(ctx,
                ggml_get_rows(ctx, ggml_reshape_3d(ctx, src, 1, p.n_rows, p.n_cols), ggml_reshape_3d(ctx, loc, k_loc, p.n_cols, 1)),
                ggml_view_3d(ctx, cand, 1, k_loc, p.n_cols, sizeof(float), (size_t) p.n_slots * sizeof(float),
                    (size_t) slot_off * sizeof(float)));

        ggml_build_forward_expand(aux.graph, gids);
        ggml_build_forward_expand(aux.graph, vals);
    }

    for (int i_plane = 0; i_plane < 2 && k_loc < p.k; i_plane++) {
        ggml_tensor * tmpl = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, p.k - k_loc, p.n_cols);
        ggml_tensor * view = ggml_view_3d(ctx, cand, 1, p.k - k_loc, p.n_cols, sizeof(float),
                (size_t) p.n_slots * sizeof(float),
                (size_t) i_plane * plane_off + (size_t) (slot_off + k_loc) * sizeof(float));
        ggml_tensor * pad = ggml_backend_meta_aux_copy(ctx,
                ggml_fill(ctx, tmpl, i_plane == 0 ? GGML_META_COLLECT_PAD_VAL : GGML_META_COLLECT_PAD_ID), view);
        ggml_build_forward_expand(aux.graph, pad);
    }
}

static void ggml_backend_meta_build_getrows_local(
        ggml_context * ctx, const ggml_backend_meta_collect_plan & p,
        ggml_tensor * src,         ggml_tensor * ids, ggml_tensor * dst, ggml_backend_meta_aux_graph & aux) {
    aux.graph = ggml_new_graph_custom(ctx, 64,   false);

    if (p.n_rows == 0) {
        ggml_tensor * zero = ggml_fill(ctx, ggml_backend_meta_aux_input(ctx, dst, aux), 0.0f);
        aux.binds.push_back({zero, dst, 0});
        ggml_build_forward_expand(aux.graph, zero);
        return;
    }
    src = ggml_backend_meta_aux_input(ctx, src, aux);
    ids = ggml_backend_meta_aux_input(ctx, ids, aux);

    ggml_tensor * loc = ggml_scale_bias(ctx, ggml_cast(ctx, ids, GGML_TYPE_F32), 1.0f, -(float) p.row0);

    ggml_tensor * lo = ggml_clamp(ctx, ggml_scale_bias(ctx, ggml_sgn(ctx, loc), 1.0f, 1.0f), 0.0f, 1.0f);
    ggml_tensor * hi = ggml_clamp(ctx, ggml_scale_bias(ctx,
            ggml_sgn(ctx, ggml_scale_bias(ctx, loc, -1.0f, (float) (p.n_rows - 1))), 1.0f, 1.0f), 0.0f, 1.0f);
    ggml_tensor * in_shard = ggml_mul(ctx, lo, hi);

    ggml_tensor * sel = ggml_clamp(ctx,
            ggml_add(ctx, ggml_mul(ctx, in_shard, loc), ggml_scale_bias(ctx, in_shard, -(float) p.n_rows, (float) p.n_rows)),
            0.0f, (float) p.n_rows);
    ggml_tensor * out = ggml_get_rows(ctx, ggml_pad(ctx, src, 0, 1, 0, 0), ggml_cast(ctx, sel, GGML_TYPE_I32));
    aux.binds.push_back({out, dst, 0});
    ggml_build_forward_expand(aux.graph, out);
}

static void ggml_backend_meta_build_pad_local(ggml_context * ctx, ggml_tensor * dst, ggml_backend_meta_aux_graph & aux) {
    aux.graph = ggml_new_graph_custom(ctx, 64,   false);

    ggml_tensor * tmpl = ggml_new_tensor_4d(ctx, dst->type, dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3]);
    ggml_tensor * fill = ggml_fill(ctx, tmpl, GGML_META_COLLECT_PAD_VAL);
    aux.binds.push_back({fill, dst, 0});
    ggml_build_forward_expand(aux.graph, fill);

    ggml_tensor * src = dst->src[0];
    if (src != nullptr && src->ne[0] > 0) {
        src = ggml_backend_meta_aux_input(ctx, src, aux);
        ggml_tensor * view = ggml_view_4d(ctx, dst, src->ne[0], src->ne[1], src->ne[2], src->ne[3],
                dst->nb[1], dst->nb[2], dst->nb[3], 0);
        ggml_tensor * cpy = ggml_backend_meta_aux_copy(ctx, src, view);
        ggml_build_forward_expand(aux.graph, cpy);
    }
}

static void ggml_backend_meta_build_topk_merge(
        ggml_context * ctx, const ggml_backend_meta_collect_plan & p,
        ggml_tensor * cand, ggml_tensor * dst, ggml_backend_meta_aux_graph & aux) {
    const int64_t M = p.n_slots;

    aux.graph = ggml_new_graph_custom(ctx, 64,   false);

    ggml_tensor * vals = ggml_view_2d(ctx, cand, M, p.n_cols, (size_t) M * sizeof(float), 0);
    ggml_tensor * gids = ggml_view_2d(ctx, cand, M, p.n_cols, (size_t) M * sizeof(float),
            (size_t) M * (size_t) p.n_cols * sizeof(float));
    ggml_tensor * tmpl = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, M, M, p.n_cols);

    ggml_tensor * v = ggml_clamp(ctx, vals, -FLT_MAX, FLT_MAX);
    ggml_tensor * vq = ggml_repeat(ctx, ggml_reshape_3d(ctx, v, M, 1, p.n_cols), tmpl);
    ggml_tensor * vp = ggml_repeat(ctx, ggml_reshape_3d(ctx, v, 1, M, p.n_cols), tmpl);
    ggml_tensor * s  = ggml_sgn(ctx, ggml_sub(ctx, vq, vp));
    ggml_tensor * gt = ggml_clamp(ctx, s, 0.0f, 1.0f);
    ggml_tensor * eq = ggml_scale_bias(ctx, ggml_mul(ctx, s, s), -1.0f, 1.0f);
    ggml_tensor * iq = ggml_repeat(ctx, ggml_reshape_3d(ctx, gids, M, 1, p.n_cols), tmpl);
    ggml_tensor * ip = ggml_repeat(ctx, ggml_reshape_3d(ctx, gids, 1, M, p.n_cols), tmpl);
    ggml_tensor * lt = ggml_clamp(ctx, ggml_sgn(ctx, ggml_sub(ctx, ip, iq)), 0.0f, 1.0f);
    ggml_tensor * rank = ggml_reshape_2d(ctx,
            ggml_sum_rows(ctx, ggml_add(ctx, gt, ggml_mul(ctx, eq, lt))), M, p.n_cols);
    ggml_tensor * perm = ggml_argsort(ctx, rank, GGML_SORT_ORDER_ASC);
    ggml_tensor * got = ggml_get_rows(ctx, ggml_reshape_3d(ctx, gids, 1, M, p.n_cols),
            ggml_view_2d(ctx, perm, p.k, p.n_cols, perm->nb[1], 0));
    ggml_tensor * out = ggml_cast(ctx, got, GGML_TYPE_I32);
    aux.binds.push_back({out, dst, 0});
    ggml_build_forward_expand(aux.graph, out);
}

static void ggml_backend_meta_qsa_select_slice(int64_t T, size_t j, size_t n_backends, int64_t & t0, int64_t & T_j) {
    ggml_seq_token_share(T, (int64_t) n_backends, (int64_t) j, &t0, &T_j);
}

static void ggml_backend_meta_build_qsa_select_local(
        ggml_context * ctx, ggml_tensor * node, ggml_tensor * rows, size_t j, size_t n_backends,
        ggml_backend_meta_aux_graph & aux) {
    const int64_t n_top = node->ne[0];
    int64_t t0, T_j;
    ggml_backend_meta_qsa_select_slice(node->ne[1], j, n_backends, t0, T_j);
    GGML_ASSERT(T_j > 0 && rows != nullptr && rows->ne[0] == n_top && rows->ne[1] == T_j);

    const float   head_scale = ggml_get_op_params_f32(node, 0);
    const int32_t sentinel   = ggml_get_op_params_i32(node, 2);

    aux.graph = ggml_new_graph_custom(ctx, 64,   false);
    ggml_tensor * q     = ggml_backend_meta_aux_input(ctx, node->src[0], aux);
    ggml_tensor * k     = ggml_backend_meta_aux_input(ctx, node->src[1], aux);
    ggml_tensor * prng  = ggml_backend_meta_aux_input(ctx, node->src[2], aux);
    ggml_tensor * pcell = ggml_backend_meta_aux_input(ctx, node->src[3], aux);

    ggml_tensor * q_j    = ggml_view_3d(ctx, q, q->ne[0], q->ne[1], T_j, q->nb[1], q->nb[2], t0*q->nb[2]);
    ggml_tensor * prng_j = ggml_view_2d(ctx, prng, prng->ne[0], T_j, prng->nb[1], t0*prng->nb[1]);
    ggml_tensor * ids_j  = ggml_qsa_select_pool(ctx, q_j, k, pcell, prng_j, head_scale, (int32_t) n_top, sentinel);
    aux.binds.push_back({ids_j, rows, 0});
    ggml_build_forward_expand(aux.graph, ids_j);
}

void ggml_backend_meta_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    for (size_t i = 0; i < buf_ctx->bufs.size(); i++) {
        if (buf_ctx->bufs[i]) {
            ggml_backend_buffer_set_usage(buf_ctx->bufs[i], usage);
        }
    }
    for (size_t i = 0; i < buf_ctx->expert_bufs.size(); i++) {
        if (buf_ctx->expert_bufs[i]) {
            ggml_backend_buffer_set_usage(buf_ctx->expert_bufs[i].get(), usage);
        }
    }
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);

    const ggml_init_params params = {
        /*.mem_size   =*/ 1024*1024*ggml_tensor_overhead(), // FIXME
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_backend_meta_simple_tensor_container stc_static;
    ggml_backend_meta_simple_tensor_container stc_compute[GGML_META_N_STC];
    for (int i = 0; i < GGML_META_N_STC; i++) {
        stc_compute[i] = ggml_backend_meta_simple_tensor_container(params, n_simple_bufts);
    }

    size_t max_size = 0;
    std::vector<ggml_backend_buffer_t> bufs;
    std::vector<ggml_backend_buffer_t> expert_bufs;
    bufs.reserve(n_simple_bufts);
    const bool shared_bufs = ggml_backend_meta_buft_is_shared(buft);
    for (size_t i = 0; i < n_simple_bufts; i++) {

        if (shared_bufs && i > 0) {
            bufs.push_back(bufs[0]);
            continue;
        }
        bufs.push_back(ggml_backend_buft_alloc_buffer(ggml_backend_meta_buft_simple_buft(buft, i), size));
        GGML_ASSERT(bufs.back() != nullptr);
        max_size = std::max(max_size, ggml_backend_buffer_get_size(bufs.back()));
    }
    ggml_backend_meta_buffer_context * buf_ctx = new ggml_backend_meta_buffer_context(stc_static, stc_compute, bufs, expert_bufs, shared_bufs);
    buf_ctx->stc_external.init(params, n_simple_bufts);
    buf_ctx->stc_reserve.init(params, n_simple_bufts);

    return ggml_backend_buffer_init(buft, ggml_backend_meta_buffer_iface, buf_ctx, max_size);
}

static thread_local std::vector<const ggml_tensor *> g_meta_shared_mapped_tensors;

void ggml_backend_meta_set_shared_mapped_tensors(const struct ggml_tensor * const * tensors, size_t count) {
    g_meta_shared_mapped_tensors.clear();
    if (tensors != nullptr && count > 0) {
        g_meta_shared_mapped_tensors.assign(tensors, tensors + count);
    }
}

static ggml_backend_buffer_t ggml_backend_meta_alloc_buffer_n_impl(ggml_backend_buffer_type_t buft,
        ggml_tensor ** tensors, int n_tensors, const ggml_tensor * mapped_alias) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);

    constexpr size_t compute_headroom = 16; // Maximum number of views per statically allocated tensor that can be created between evals.
    const ggml_init_params params_static = {
        /*.mem_size   =*/ n_tensors * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    const ggml_init_params params_compute = {
        /*.mem_size   =*/ compute_headroom * n_tensors * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_backend_meta_simple_tensor_container stc_static (params_static,  n_simple_bufts, true);
    ggml_backend_meta_simple_tensor_container stc_compute[GGML_META_N_STC];
    for (int i = 0; i < GGML_META_N_STC; i++) {
        stc_compute[i] = ggml_backend_meta_simple_tensor_container(params_compute, n_simple_bufts);
    }

    const bool shared_bufs = ggml_backend_meta_buft_is_shared(buft);
    std::vector<ggml_backend_buffer_t> bufs(n_simple_bufts, nullptr);
    std::vector<ggml_backend_buffer_t> expert_bufs(n_simple_bufts, nullptr);
    ggml_backend_meta_buffer_context * meta_buf_ctx = new ggml_backend_meta_buffer_context(stc_static, stc_compute, bufs, expert_bufs, shared_bufs);
    meta_buf_ctx->stc_external.init(params_compute, n_simple_bufts);
    meta_buf_ctx->stc_reserve.init(params_compute, n_simple_bufts);

    ggml_backend_buffer_t meta_buf = ggml_backend_buffer_init(buft, ggml_backend_meta_buffer_iface, meta_buf_ctx, 0);
    meta_allocating = true;
    for (int i = 0; i < n_tensors; i++) {
        ggml_tensor * t = tensors[i];
        t->buffer = meta_buf;
        ggml_backend_meta_buffer_init_tensor_impl(meta_buf_ctx->stc_static, t);
        t->data = (void *) 0x2000000000000000; // FIXME
    }
    meta_allocating = false;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        ggml_backend_buffer_type_t simple_buft = ggml_backend_meta_buft_simple_buft(buft, i);

        auto alloc_container = [&](ggml_context * ctx, ggml_backend_buffer_type_t container_buft,
                                   ggml_backend_buffer_ptr & out_buf) -> bool {
            // If a ggml_context only has zero-sized tensors, ggml_backend_alloc_ctx_tensors_from_buft returns NULL.
            // For those edge cases, allocate a dummy buffer instead.
            bool any_nonzero_slice = false;
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                if (ggml_nelements(t) != 0) {
                    any_nonzero_slice = true;
                    break;
                }
            }
            if (any_nonzero_slice) {
                out_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, container_buft));
            } else {
                out_buf.reset(ggml_backend_buft_alloc_buffer(container_buft, 0));
                for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                    t->buffer = out_buf.get();
                }
            }
            if (!out_buf) {

                GGML_LOG_ERROR("%s: device %zu: failed to allocate the %s buffer\n",
                        __func__, i, ggml_backend_buft_name(container_buft));
                return false;
            }
            meta_buf->size = std::max(meta_buf->size, ggml_backend_buffer_get_size(out_buf.get()));
            return true;
        };

        if (shared_bufs && i > 0) {
            meta_buf_ctx->bufs[i] = meta_buf_ctx->bufs[0];

            GGML_ASSERT(ggml_get_first_tensor(meta_buf_ctx->stc_static.expert_ctxs[i].get()) == nullptr);

            ggml_context * ctx_0 = meta_buf_ctx->stc_static.ctxs[0].get();
            ggml_context * ctx_i = meta_buf_ctx->stc_static.ctxs[i].get();
            ggml_tensor * t_0 = ggml_get_first_tensor(ctx_0);
            for (ggml_tensor * t_i = ggml_get_first_tensor(ctx_i); t_i != nullptr; t_i = ggml_get_next_tensor(ctx_i, t_i)) {
                GGML_ASSERT(t_0 != nullptr);
                GGML_ASSERT(strcmp(t_0->name, t_i->name) == 0);
                GGML_ASSERT(ggml_nbytes(t_0) == ggml_nbytes(t_i));
                GGML_ASSERT(t_0->buffer == meta_buf_ctx->bufs[0]);
                t_i->data   = t_0->data;
                t_i->buffer = meta_buf_ctx->bufs[0];
                t_0 = ggml_get_next_tensor(ctx_0, t_0);
            }
            GGML_ASSERT(t_0 == nullptr);

            continue;
        }

        if (shared_bufs && i == 0 && (mapped_alias || !g_meta_shared_mapped_tensors.empty())) {
            ggml_context * ctx_0 = meta_buf_ctx->stc_static.ctxs[0].get();
            ggml_backend_buffer_t on_loan_buf = nullptr;
            std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> matched;
            bool all_match = true;
            for (ggml_tensor * t_0 = ggml_get_first_tensor(ctx_0); t_0 != nullptr; t_0 = ggml_get_next_tensor(ctx_0, t_0)) {
                const ggml_tensor * src = mapped_alias;
                if (!src) for (const ggml_tensor * cand : g_meta_shared_mapped_tensors) {
                    if (cand != nullptr && cand->buffer != nullptr && cand->data != nullptr &&
                            strcmp(cand->name, t_0->name) == 0 && cand->type == t_0->type &&
                            ggml_nbytes(cand) == ggml_nbytes(t_0) &&
                            cand->ne[0] == t_0->ne[0] && cand->ne[1] == t_0->ne[1] &&
                            cand->ne[2] == t_0->ne[2] && cand->ne[3] == t_0->ne[3]) {
                        src = cand;
                        break;
                    }
                }
                if (src == nullptr || (on_loan_buf != nullptr && on_loan_buf != src->buffer)) {
                    all_match = false;
                    break;
                }
                on_loan_buf = src->buffer;
                matched.emplace_back(t_0, src);
            }
            if (all_match && on_loan_buf != nullptr && !matched.empty()) {
                meta_buf_ctx->bufs[0] = on_loan_buf;
                for (const auto & item : matched) {
                    item.first->data   = item.second->data;
                    item.first->buffer = on_loan_buf;
                }
                meta_buf->size = std::max(meta_buf->size, ggml_backend_buffer_get_size(on_loan_buf));
                continue;
            }
        }

        if (mapped_alias) {
            tensors[0]->buffer = nullptr;
            tensors[0]->data = nullptr;
            ggml_backend_buffer_free(meta_buf);
            return nullptr;
        }
        ggml_backend_buffer_ptr owned_buf;
        bool ok = alloc_container(meta_buf_ctx->stc_static.ctxs[i].get(), simple_buft, owned_buf);
        if (ok) {
            meta_buf_ctx->owned_bufs.push_back(std::move(owned_buf));
            meta_buf_ctx->bufs[i] = meta_buf_ctx->owned_bufs.back().get();
        }

        ggml_backend_buffer_type_t simple_expert_buft = ggml_backend_meta_buft_simple_expert_buft(buft, i);
        if (ok && simple_expert_buft != nullptr && ggml_get_first_tensor(meta_buf_ctx->stc_static.expert_ctxs[i].get()) != nullptr) {
            ok = alloc_container(meta_buf_ctx->stc_static.expert_ctxs[i].get(), simple_expert_buft, meta_buf_ctx->expert_bufs[i]);
        }

        if (!ok) {

            for (int k = 0; k < n_tensors; k++) {
                tensors[k]->buffer = nullptr;
            }
            ggml_backend_buffer_free(meta_buf);
            return nullptr;
        }
    }
#ifdef GGML_T204_LAYOUT_DIAGNOSTIC
    for (int k = 0; k < n_tensors; ++k) {
        const auto * parent = tensors[k];
        const auto ss = ggml_backend_meta_get_split_state(meta_buf_ctx->stc_static, parent, true);
        for (size_t j = 0; j < n_simple_bufts; ++j) {
            const auto * part = ggml_backend_meta_buffer_simple_tensor(parent, j);
            if (!part || !part->buffer || !part->data || ggml_nelements(part) == 0) {
                continue;
            }
            GGML_LOG_INFO("T204_META\t%p\t%s\t%s\t%zu\t%d\t%zu\t%p\t%zu\t%zu\n", (void *) meta_buf, parent->name,
                    ggml_backend_buft_name(part->buffer->buft), j, int(ss.axis), size_t(ss.n_segments),
                    (void *) part->buffer, ggml_nbytes(parent), ggml_nbytes(part));
            for (size_t s = 0; s < size_t(ss.n_segments); ++s) {
                const size_t pos = s*n_simple_bufts+j;
                GGML_LOG_INFO("T204_SEG\t%p\t%s\t%zu\t%zu\t%lld\t%lld\t%lld\t%d\n", (void *) meta_buf, parent->name,
                        j, s, (long long) ss.ne[pos], (long long) ss.off[pos], (long long) ss.nr[s], int(ss.has_off));
            }
        }
    }
#endif
    return meta_buf;
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer_n(ggml_backend_buffer_type_t buft,
        ggml_tensor ** tensors, int n_tensors) {
    return ggml_backend_meta_alloc_buffer_n_impl(buft, tensors, n_tensors, nullptr);
}

ggml_backend_buffer_t ggml_backend_meta_alias_mapped_weight(ggml_backend_dev_t dst,
        ggml_tensor * alias, const ggml_tensor * src, bool no_alloc) {
    if (!dst || !ggml_backend_dev_is_meta(dst) || !alias || !src || !src->buffer ||
        alias->buffer || alias->data || alias->view_src || src->view_src ||
        !ggml_backend_buffer_is_meta(src->buffer) || !ggml_backend_meta_buffer_is_shared(src->buffer) ||
        ggml_backend_buffer_get_usage(src->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
        !ggml_are_same_shape(alias, src) || alias->type != src->type || !ggml_is_contiguous(src)) return nullptr;
    auto * buft = ggml_backend_meta_mapped_weights_buffer_type(dst);
    if (!buft) return nullptr;
    if (no_alloc) {
        auto * buf = ggml_backend_buft_alloc_buffer(buft, 0);
        if (buf) alias->buffer = buf;
        return buf;
    }
    const auto * part = ggml_next_column(src, 0);
    if (!part || !part->buffer || !part->data || !ggml_are_same_shape(part, src) || part->type != src->type) return nullptr;
    for (size_t i = 0; i < ggml_backend_meta_dev_n_devs(dst); ++i) {
        if (!ggml_backend_dev_supports_buft(ggml_backend_meta_dev_simple_dev(dst, i), part->buffer->buft)) return nullptr;
    }
    auto * buf = ggml_backend_meta_alloc_buffer_n_impl(buft, &alias, 1, part);
    if (buf) ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    return buf;
}

//
// meta backend
//

static ggml_guid_t ggml_backend_meta_guid() {
    static ggml_guid guid = {0xf1, 0x0e, 0x34, 0xcf, 0x9c, 0x6f, 0x43, 0xcb, 0x96, 0x92, 0xbe, 0x8e, 0xbb, 0x71, 0x3f, 0xda};
    return &guid;
}

struct ggml_backend_meta_cgraph_config {
    ggml_cgraph * cgraph_main = nullptr;
    int           offset      = 0; // Node offset vs. original graph

    std::vector<ggml_cgraph *> cgraphs_aux;
};

struct ggml_backend_meta_plan {
    uint64_t uid         = 0;
    uint64_t last_use    = 0;
    size_t   n_subgraphs = 0;
    int      n_runs      = 0;

    bool     prefill_sized = false;

    std::vector<std::vector<ggml_backend_meta_cgraph_config>> cgraphs;  
    std::vector<std::vector<ggml_tensor *>>                   nodes;    

    ggml_context_ptr                                          ctx_graphs;

    std::vector<ggml_backend_meta_collect>            collects;
    std::vector<ggml_context_ptr>                     ctx_collect;
    std::vector<ggml_backend_buffer_ptr>              buf_collect;
    std::vector<ggml_backend_buffer_ptr>              buf_assist;

    std::vector<std::pair<ggml_backend_buffer_t, int>> slots;

    int                              full_state = 0;
    std::vector<size_t>              full_seg;
    std::vector<std::vector<void *>> full_exec;

    std::vector<int32_t>             topo;
    std::vector<std::vector<void *>> exec_prev;

    void clear() {
        GGML_ASSERT(full_exec.empty() && exec_prev.empty());
        uid         = 0;
        last_use    = 0;
        n_subgraphs = 0;
        n_runs      = 0;
        prefill_sized = false;
        full_state  = 0;
        full_seg.clear();
        topo.clear();
        collects.clear();
        ctx_collect.clear();
        buf_collect.clear();
        buf_assist.clear();
        slots.clear();

        for (auto & cs : cgraphs) {
            for (auto & cc : cs) {
                cc.cgraph_main = nullptr;
            }
        }
        ctx_graphs.reset();
    }
};

static std::vector<int32_t> ggml_backend_meta_plan_topology(const ggml_backend_meta_plan & plan, size_t n_backends) {
    std::vector<int32_t> topo;
    topo.reserve(1 + plan.n_subgraphs*(2 + 3*n_backends));
    topo.push_back((int32_t) plan.n_subgraphs);
    for (size_t i = 0; i < plan.n_subgraphs; i++) {
        const ggml_backend_meta_collect & collect = plan.collects[i];
        topo.push_back(collect.kind);
        topo.push_back((int32_t) collect.assist.size());
        for (size_t j = 0; j < n_backends; j++) {
            topo.push_back(plan.cgraphs[j][i].cgraph_main->n_nodes);
            const ggml_cgraph * local = j < collect.local.size() ? collect.local[j].graph : nullptr;
            const ggml_cgraph * merge = j < collect.merge.size() ? collect.merge[j].graph : nullptr;
            topo.push_back(local != nullptr ? local->n_nodes : -1);
            topo.push_back(merge != nullptr ? merge->n_nodes : -1);
        }
    }
    return topo;
}

static constexpr int GGML_META_ASSIST_N_SLOTS   = 2;
static constexpr int GGML_META_ASSIST_HEAD_DIM  = 256;
static constexpr int GGML_META_ASSIST_N_OWNERS  = 2;

struct ggml_backend_meta_assist_layer {
    int     i_node    = -1;
    int     slot      = 0;
    int64_t q_len     = 0;
    int     q_pad     = 0;
    int     heads_q   = 0;
    int64_t kv_view   = 0;
    int     kv_type   = GGML_TYPE_F16;
    float   scale     = 1.0f;
    size_t  qs_offset = 0;
    int     idle[2]   = {-1, -1};
    int     owners[2][GGML_META_ASSIST_N_OWNERS] = {{-1, -1}, {-1, -1}};

    std::vector<int> free_prev;
    std::vector<int> free_lag;
    std::vector<ggml_backend_meta_assist_rank> desc;
};

struct ggml_backend_meta_assist_buf {
    ggml_backend_buffer_t buf = nullptr;
    char *   base             = nullptr;
    size_t   slot_off[GGML_META_ASSIST_N_SLOTS] = {0, 0};
    int64_t  rows             = 0;
    size_t   work_off         = 0;
    size_t   work_bytes       = 0;
    size_t   epochs_off       = 0;
    size_t   split_off        = 0;
    size_t   gens_off         = 0;
    size_t   n_layers         = 0;
    size_t   n_backends       = 0;
};

static float * ggml_backend_meta_assist_p_out(const ggml_backend_meta_assist_buf & b, int slot) {
    return (float *) (b.base + b.slot_off[slot]);
}

static float * ggml_backend_meta_assist_p_max(const ggml_backend_meta_assist_buf & b, int slot) {
    return (float *) (b.base + b.slot_off[slot] + (size_t) b.rows * GGML_META_ASSIST_HEAD_DIM * sizeof(float));
}

static float * ggml_backend_meta_assist_p_sum(const ggml_backend_meta_assist_buf & b, int slot) {
    return (float *) (b.base + b.slot_off[slot] + (size_t) b.rows * (GGML_META_ASSIST_HEAD_DIM + 1) * sizeof(float));
}

static uint32_t * ggml_backend_meta_assist_epoch(const ggml_backend_meta_assist_buf & b, size_t layer, int which) {
    GGML_ASSERT(layer < b.n_layers);
    return (uint32_t *) (b.base + b.epochs_off + (layer*3 + which)*sizeof(uint32_t));
}

static ggml_backend_meta_assist_split * ggml_backend_meta_assist_split_at(const ggml_backend_meta_assist_buf & b, int slot) {
    return (ggml_backend_meta_assist_split *) (b.base + b.split_off + (size_t) slot * sizeof(ggml_backend_meta_assist_split));
}

static uint32_t * ggml_backend_meta_assist_gen_owner(const ggml_backend_meta_assist_buf & b, size_t layer) {
    GGML_ASSERT(layer < b.n_layers);
    return (uint32_t *) (b.base + b.gens_off + layer*sizeof(uint32_t));
}

static uint32_t * ggml_backend_meta_assist_gen_idle(const ggml_backend_meta_assist_buf & b, size_t layer, int owner) {
    GGML_ASSERT(layer < b.n_layers && (size_t) owner < b.n_backends);
    return (uint32_t *) (b.base + b.gens_off + (b.n_layers + layer*b.n_backends + owner)*sizeof(uint32_t));
}

static bool ggml_backend_meta_assist_check(
        const ggml_cgraph * cgraph,
        const ggml_backend_meta_plan & plan,
        int i_node,
        size_t n_backends,
        const ggml_backend_assist_scratch_layout_t scratch_layout,
        const ggml_backend_assist_workspace_size_t workspace_size,
        ggml_backend_meta_assist_layer & layer) {
    const ggml_tensor * node = cgraph->nodes[i_node];
    if (node->op != GGML_OP_FLASH_ATTN_EXT || !ggml_flash_attn_ext_get_assist_capable(node)) {
        return false;
    }
    const ggml_tensor * q    = node->src[0];
    const ggml_tensor * k    = node->src[1];
    const ggml_tensor * v    = node->src[2];
    const ggml_tensor * mask = node->src[3];
    if (q == nullptr || k == nullptr || v == nullptr || mask == nullptr) {
        return false;
    }
    if (mask->type != GGML_TYPE_I32) {
        return false;
    }
    if (q->ne[3] != 1) {
        return false;
    }
    if (q->ne[1] < GGML_BACKEND_META_ASSIST_MIN_Q || k->ne[1] < GGML_BACKEND_META_ASSIST_MIN_KV) {
        return false;
    }
    if (k->type != GGML_TYPE_Q8_0 && k->type != GGML_TYPE_Q4_0) {
        return false;
    }
    if (v->type != k->type) {
        return false;
    }
    if (k->ne[0] != GGML_META_ASSIST_HEAD_DIM || v->ne[0] != GGML_META_ASSIST_HEAD_DIM || k->ne[3] != 1 || v->ne[3] != 1) {
        return false;
    }

    const size_t row_bytes = ggml_row_size(k->type, GGML_META_ASSIST_HEAD_DIM);
    int owners[8] = {0};
    int idles[8]  = {0};
    int n_owners  = 0;
    int n_idles   = 0;
    for (size_t j = 0; j < n_backends; j++) {
        const ggml_tensor * fa_j = plan.nodes[j][i_node];
        GGML_ASSERT(fa_j != nullptr);
        const ggml_tensor * q_j = fa_j->src[0];
        const ggml_tensor * k_j = fa_j->src[1];
        const ggml_tensor * v_j = fa_j->src[2];
        if (q_j == nullptr || k_j == nullptr || v_j == nullptr || fa_j->src[3] == nullptr) {
            return false;
        }
        if (k_j->ne[2] > 0) {

            if (k_j->ne[0] != GGML_META_ASSIST_HEAD_DIM || k_j->ne[1] != k->ne[1] || k_j->ne[2] != 1 || k_j->ne[3] != 1) {
                return false;
            }
            if (v_j->ne[0] != GGML_META_ASSIST_HEAD_DIM || v_j->ne[1] != v->ne[1] || v_j->ne[2] != 1 || v_j->ne[3] != 1) {
                return false;
            }
            if (k_j->nb[1] != row_bytes || v_j->nb[1] != row_bytes) {
                return false;
            }

            if ((uintptr_t) k_j->data % 16 != 0 || (uintptr_t) v_j->data % 16 != 0) {
                return false;
            }
            if (q_j->ne[2] <= 0) {
                return false;
            }
            owners[n_owners++] = (int) j;
        } else {
            idles[n_idles++] = (int) j;
        }
    }
    if (n_owners != 4 || n_idles != 2) {
        return false;
    }

    const int64_t heads_q = plan.nodes[owners[0]][i_node]->src[0]->ne[2];
    for (int ii = 1; ii < n_owners; ii++) {
        if (plan.nodes[owners[ii]][i_node]->src[0]->ne[2] != heads_q) {
            return false;
        }
    }

    int q_pad = -1;
    size_t qs_offset = 0;
    for (int ii = 0; ii < n_owners; ii++) {
        ggml_backend_meta_assist_scratch scratch = {};
        if (!scratch_layout(plan.nodes[owners[ii]][i_node], &scratch)) {
            return false;
        }
        if (q_pad < 0) {
            q_pad     = scratch.q_pad;
            qs_offset = scratch.qs_offset;
        } else if (q_pad != scratch.q_pad) {
            return false;
        }
    }
    if (q_pad < GGML_BACKEND_META_ASSIST_MIN_Q) {
        return false;
    }

    for (int ii = 0; ii < n_idles; ii++) {
        const int r = idles[ii];
        int n_paired = 0;
        for (int oi = 0; oi < n_owners; oi++) {
            if (owners[oi] / 3 == r / 3) {
                if (n_paired >= GGML_META_ASSIST_N_OWNERS) {
                    return false;
                }
                layer.owners[ii][n_paired++] = owners[oi];
            }
        }
        if (n_paired != GGML_META_ASSIST_N_OWNERS) {
            return false;
        }
        layer.idle[ii] = r;
        if (workspace_size(q_pad, (int) heads_q) == 0) {
            return false;
        }
    }
    for (int oi = 0; oi < n_owners; oi++) {
        int n_serves = 0;
        for (int ii = 0; ii < n_idles; ii++) {
            if (layer.owners[ii][0] == owners[oi] || layer.owners[ii][1] == owners[oi]) {
                n_serves++;
            }
        }
        if (n_serves != 1) {
            return false;
        }
    }

    layer.i_node    = i_node;
    layer.q_len     = q->ne[1];
    layer.q_pad     = q_pad;
    layer.heads_q   = (int) heads_q;
    layer.kv_view   = k->ne[1];
    layer.kv_type   = k->type;
    layer.qs_offset = qs_offset;
    memcpy(&layer.scale, node->op_params, sizeof(float));
    return true;
}

static bool ggml_backend_meta_assist_build(
        const ggml_cgraph * cgraph,
        ggml_backend_meta_plan & plan,
        const std::vector<ggml_backend_t> & simple_backends,
        const std::vector<int> & device_ordinal,
        const ggml_backend_assist_scratch_layout_t scratch_layout,
        const ggml_backend_assist_workspace_size_t workspace_size,
        const std::function<void()> & before_alloc,
        std::vector<ggml_backend_meta_assist_layer> & layers,
        std::vector<int> & at_node) {
    const size_t n_backends = simple_backends.size();
    at_node.assign(cgraph->n_nodes, -1);
    if (n_backends != 6 || scratch_layout == nullptr || workspace_size == nullptr || device_ordinal.size() != n_backends) {
        return false;
    }
    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_backend_meta_assist_layer layer;
        if (!ggml_backend_meta_assist_check(cgraph, plan, i, n_backends, scratch_layout, workspace_size, layer)) {
            continue;
        }
        layer.slot = (int) (layers.size() % GGML_META_ASSIST_N_SLOTS);
        layer.desc.resize(n_backends);
        at_node[i] = (int) layers.size();
        layers.push_back(std::move(layer));
    }
    if (layers.empty()) {
        return false;
    }

    for (size_t li = 0; li < layers.size(); li++) {
        auto & layer = layers[li];
        layer.free_prev.assign(n_backends, -1);
        layer.free_lag.assign(n_backends, 0);
        for (int ii = 0; ii < GGML_META_ASSIST_N_OWNERS; ii++) {
            for (int jj = 0; jj < GGML_META_ASSIST_N_OWNERS; jj++) {
                const int o = layer.owners[ii][jj];
                for (size_t step = 1; step <= layers.size(); step++) {
                    const size_t lp = (li + layers.size() - step) % layers.size();
                    const auto & prev = layers[lp];
                    if (prev.slot != layer.slot) {
                        continue;
                    }
                    bool owns = false;
                    for (int pi = 0; pi < GGML_META_ASSIST_N_OWNERS; pi++) {
                        owns = owns || prev.owners[pi][0] == o || prev.owners[pi][1] == o;
                    }
                    if (owns) {
                        layer.free_prev[o] = (int) lp;
                        layer.free_lag[o]  = lp >= li ? 1 : 0;
                        break;
                    }
                }
                GGML_ASSERT(layer.free_prev[o] >= 0);
            }
        }
    }

    int64_t rows = 0;
    std::vector<size_t> work_bytes(n_backends, 0);
    for (const auto & layer : layers) {
        rows = std::max(rows, (int64_t) layer.q_pad * layer.heads_q);
        for (int ii = 0; ii < GGML_META_ASSIST_N_OWNERS; ii++) {
            work_bytes[layer.idle[ii]] = std::max(work_bytes[layer.idle[ii]],
                workspace_size(layer.q_pad, layer.heads_q));
        }
    }
    if (rows <= 0) {
        layers.clear();
        at_node.assign(cgraph->n_nodes, -1);
        return false;
    }

    before_alloc();

    const size_t n_layers = layers.size();
    const size_t n_epochs = n_layers*3;
    const size_t n_gens   = n_layers + n_layers*n_backends;

    std::vector<ggml_backend_meta_assist_buf> bufs(n_backends);
    plan.buf_assist.clear();
    plan.buf_assist.resize(n_backends);
    for (size_t j = 0; j < n_backends; j++) {
        ggml_backend_meta_assist_buf & b = bufs[j];
        b.rows = rows;
        b.n_layers   = n_layers;
        b.n_backends = n_backends;
        size_t off = 0;
        for (int s = 0; s < GGML_META_ASSIST_N_SLOTS; s++) {
            off = (off + 127) & ~size_t(127);
            b.slot_off[s] = off;
            off += (size_t) rows * GGML_META_ASSIST_HEAD_DIM * sizeof(float) + (size_t) rows * 2 * sizeof(float);
        }
        if (work_bytes[j] > 0) {
            off = (off + 127) & ~size_t(127);
            b.work_off   = off;
            b.work_bytes = work_bytes[j];
            off += work_bytes[j];
        }
        off = (off + 3) & ~size_t(3);
        b.epochs_off = off;
        off += n_epochs * sizeof(uint32_t);
        off = (off + 7) & ~size_t(7);
        b.split_off = off;
        off += GGML_META_ASSIST_N_SLOTS * sizeof(ggml_backend_meta_assist_split);
        off = (off + 3) & ~size_t(3);
        b.gens_off = off;
        off += n_gens * sizeof(uint32_t);

        ggml_backend_buffer_t buf = ggml_backend_alloc_buffer(simple_backends[j], off);
        GGML_ASSERT(buf != nullptr);
        b.buf  = buf;
        b.base = (char *) ggml_backend_buffer_get_base(buf);
        GGML_ASSERT((uintptr_t) b.base % 128 == 0);

        ggml_backend_buffer_clear(buf, 0x00);
        plan.buf_assist[j].reset(buf);
    }

    for (size_t li = 0; li < layers.size(); li++) {
        auto & layer = layers[li];
        const int slot = layer.slot;
        for (size_t j = 0; j < n_backends; j++) {
            ggml_backend_meta_assist_rank d = {};

            int i_idle = -1;
            for (int ii = 0; ii < GGML_META_ASSIST_N_OWNERS; ii++) {
                if (layer.idle[ii] == (int) j) {
                    i_idle = ii;
                }
            }

            d.q_pad    = layer.q_pad;
            d.q_len    = (int32_t) layer.q_len;
            d.heads_q  = layer.heads_q;
            d.heads_kv = 1;
            d.batch    = 1;
            d.kv_view  = (int32_t) layer.kv_view;
            d.kv_window = GGML_BACKEND_META_ASSIST_KV_WINDOW;
            d.kv_type  = layer.kv_type;
            d.scale    = layer.scale;

            if (i_idle >= 0) {

                d.role     = 1;
                d.n_owners = GGML_META_ASSIST_N_OWNERS;
                d.split_local = ggml_backend_meta_assist_split_at(bufs[j], slot);
                d.mask_is_range   = true;

                const ggml_tensor * mask = plan.nodes[j][layer.i_node]->src[3];
                d.mask = mask->data;

                d.mask_row_stride   = (int64_t) mask->nb[1] / (4*sizeof(int32_t));
                d.mask_batch_stride = mask->ne[3] == 1 ? 0 : (int64_t) mask->nb[3] / (4*sizeof(int32_t));

                d.work       = bufs[j].base + bufs[j].work_off;
                d.work_bytes = bufs[j].work_bytes;

                for (int jj = 0; jj < GGML_META_ASSIST_N_OWNERS; jj++) {
                    const int o = layer.owners[i_idle][jj];
                    const ggml_tensor * fa_o = plan.nodes[o][layer.i_node];
                    d.owners[jj]   = o;
                    d.owner_dev[jj] = device_ordinal[o];
                    d.k_src[jj] = fa_o->src[1]->data;
                    d.v_src[jj] = fa_o->src[2]->data;
                    d.qs_src[jj] = (const char *) fa_o->data + ggml_nbytes(fa_o) + layer.qs_offset;
                    d.p_out_dst[jj] = ggml_backend_meta_assist_p_out(bufs[o], slot);
                    d.p_max_dst[jj] = ggml_backend_meta_assist_p_max(bufs[o], slot);
                    d.p_sum_dst[jj] = ggml_backend_meta_assist_p_sum(bufs[o], slot);
                    d.epoch_kv[jj]      = ggml_backend_meta_assist_epoch(bufs[o], li, 0);
                    d.epoch_partial[jj] = ggml_backend_meta_assist_epoch(bufs[o], li, 1);
                    d.epoch_free[jj]    = ggml_backend_meta_assist_epoch(bufs[o], (size_t) layer.free_prev[o], 2);
                    d.free_lag[jj]      = (uint32_t) layer.free_lag[o];
                    d.gen[jj]           = ggml_backend_meta_assist_gen_idle(bufs[j], li, o);
                    d.split_src[jj] = ggml_backend_meta_assist_split_at(bufs[o], slot);
                }
            } else {

                int idle_rank = -1;
                int idle_load = 0;
                for (int ii = 0; ii < GGML_META_ASSIST_N_OWNERS && idle_rank < 0; ii++) {
                    for (int jj = 0; jj < GGML_META_ASSIST_N_OWNERS; jj++) {
                        if (layer.owners[ii][jj] == (int) j) {
                            idle_rank = layer.idle[ii];
                            for (int kk = 0; kk < GGML_META_ASSIST_N_OWNERS; kk++) {
                                idle_load += layer.owners[ii][kk] >= 0 ? 1 : 0;
                            }
                            break;
                        }
                    }
                }
                GGML_ASSERT(idle_rank >= 0 && idle_load >= 1);

                d.role        = 0;
                d.n_owners    = 1;
                d.assist_rank = idle_rank;
                d.idle_load   = idle_load;
                d.owner_dev[0] = device_ordinal[j];
                d.split_local = ggml_backend_meta_assist_split_at(bufs[j], slot);
                d.p_out_local = ggml_backend_meta_assist_p_out(bufs[j], slot);
                d.p_max_local = ggml_backend_meta_assist_p_max(bufs[j], slot);
                d.p_sum_local = ggml_backend_meta_assist_p_sum(bufs[j], slot);
                d.epoch_kv_local      = ggml_backend_meta_assist_epoch(bufs[j], li, 0);
                d.epoch_partial_local = ggml_backend_meta_assist_epoch(bufs[j], li, 1);
                d.gen_local           = ggml_backend_meta_assist_gen_owner(bufs[j], li);
                d.epoch_free_local    = ggml_backend_meta_assist_epoch(bufs[j], li, 2);
            }
            layer.desc[j] = d;
        }
    }

    return true;
}

static bool ggml_backend_meta_exact_allreduce() {
    return ggml_backend_meta_pipeline_mode();
}

using ggml_meta_ar_pair_can_t  = bool (*)(void *, ggml_tensor **, ggml_tensor **);
using ggml_meta_ar_pair_rank_t = bool (*)(void *, size_t, ggml_tensor *, ggml_tensor *);

static constexpr int GGML_META_CAPTURE_SEGMENT_NODES = 256;

struct ggml_backend_meta_launchers {
    std::vector<ggml_backend_t> backends;
    void *                                  comm_ctx           = nullptr;
    ggml_backend_comm_allreduce_rank_can_t  allreduce_rank_can = nullptr;
    ggml_backend_comm_allreduce_rank_t      allreduce_rank     = nullptr;
    ggml_meta_ar_pair_rank_t                 ar_pair_rank      = nullptr;

    ggml_backend_comm_reduce_scatter_rank_can_t reduce_scatter_rank_can = nullptr;
    ggml_backend_comm_reduce_scatter_rank_t     reduce_scatter_rank     = nullptr;
    ggml_backend_comm_allgather_rank_can_t      allgather_rank_can      = nullptr;
    ggml_backend_comm_allgather_rank_t          allgather_rank          = nullptr;
    ggml_backend_set_assist_t               assist_set         = nullptr;
    ggml_backend_assist_run_t               assist_run         = nullptr;

    bool (*graph_uses_disk)(const ggml_cgraph *) = nullptr;
    ggml_backend_capture_begin_t  capture_begin  = nullptr;
    ggml_backend_capture_end_t    capture_end    = nullptr;
    ggml_backend_capture_update_t capture_update = nullptr;
    ggml_backend_capture_launch_t capture_launch = nullptr;
    ggml_backend_capture_free_t   capture_free   = nullptr;

    std::vector<std::thread> threads;

    std::atomic<uint64_t>   job{0};
    std::atomic<int>        n_done{0};
    std::atomic<bool>       stop{false};
    std::mutex              mutex;
    std::condition_variable cv;

    ggml_backend_meta_plan * plan = nullptr;
    bool capture_run = false;
    ggml_backend_set_graph_uncached_t set_graph_uncached = nullptr;

    std::vector<char> capture_ok;

    std::atomic<int>  bar_count{0};
    std::atomic<int>  bar_gen{0};
    std::atomic<bool> failed{false};

    std::vector<ggml_status> statuses;

    ggml_backend_meta_launchers(std::vector<ggml_backend_t> backends,
            void * comm_ctx,
            ggml_backend_comm_allreduce_rank_can_t allreduce_rank_can,
            ggml_backend_comm_allreduce_rank_t allreduce_rank,
            ggml_backend_comm_reduce_scatter_rank_can_t reduce_scatter_rank_can,
            ggml_backend_comm_reduce_scatter_rank_t reduce_scatter_rank,
            ggml_backend_comm_allgather_rank_can_t allgather_rank_can,
            ggml_backend_comm_allgather_rank_t allgather_rank,
            ggml_backend_set_assist_t assist_set,
            ggml_backend_assist_run_t assist_run) :
        backends(std::move(backends)), comm_ctx(comm_ctx),
        allreduce_rank_can(allreduce_rank_can), allreduce_rank(allreduce_rank),
        reduce_scatter_rank_can(reduce_scatter_rank_can), reduce_scatter_rank(reduce_scatter_rank),
        allgather_rank_can(allgather_rank_can), allgather_rank(allgather_rank),
        assist_set(assist_set), assist_run(assist_run),
        capture_ok(this->backends.size(), 0),
        statuses(this->backends.size(), GGML_STATUS_SUCCESS) {
        threads.reserve(this->backends.size());
        for (size_t j = 0; j < this->backends.size(); j++) {
            threads.emplace_back(&ggml_backend_meta_launchers::worker, this, j);
        }
    }

    ~ggml_backend_meta_launchers() {
        stop.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lock(mutex);
            cv.notify_all();
        }
        for (std::thread & t : threads) {
            t.join();
        }
    }

    void worker(size_t j) {

        uint64_t seen = 0;
        while (true) {
            uint64_t cur = job.load(std::memory_order_acquire);
            if (cur == seen && !stop.load(std::memory_order_acquire)) {
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2);
                int i_spin = 0;
                while (cur == seen && !stop.load(std::memory_order_relaxed) && std::chrono::steady_clock::now() < deadline) {
                    if ((++i_spin & 63) == 0) {
                        std::this_thread::yield();
                    }
                    cur = job.load(std::memory_order_acquire);
                }
            }
            if (cur == seen) {
                std::unique_lock<std::mutex> lock(mutex);
                while (job.load(std::memory_order_acquire) == seen && !stop.load(std::memory_order_acquire)) {
                    cv.wait(lock);
                }
                cur = job.load(std::memory_order_acquire);
            }
            if (stop.load(std::memory_order_acquire)) {

                return;
            }

            seen = cur;
            statuses[j] = launch_rank(j);
            if (statuses[j] != GGML_STATUS_SUCCESS) {
                failed.store(true, std::memory_order_relaxed);
            }
            n_done.fetch_add(1, std::memory_order_release);
        }
    }

    bool barrier() {
        const int gen = bar_gen.load(std::memory_order_acquire);
        if (bar_count.fetch_add(1, std::memory_order_acq_rel) == (int) backends.size() - 1) {
            bar_count.store(0, std::memory_order_relaxed);
            bar_gen.fetch_add(1, std::memory_order_release);
            return true;
        }
        while (bar_gen.load(std::memory_order_acquire) == gen) {
            if (failed.load(std::memory_order_relaxed)) {
                return false;
            }
        }
        return true;
    }

    ggml_status launch_rank(size_t j) {
        ggml_backend_meta_plan * p = plan;
        ggml_backend_t backend = backends[j];

        if (p->full_state == 1) {
            for (void * exec : p->full_exec[j]) {
                if (!capture_launch(backend, exec)) {
                    return GGML_STATUS_FAILED;
                }
            }
            return GGML_STATUS_SUCCESS;
        }
        if (!capture_run) {
            const bool uncached = p->prefill_sized && set_graph_uncached != nullptr;
            if (uncached) {
                set_graph_uncached(backend, true);
            }
            const ggml_status status = launch_sequence(j, 0, p->n_subgraphs, true);
            if (uncached) {
                set_graph_uncached(backend, false);
            }
            return status;
        }

        std::vector<void *> * prev = p->exec_prev.empty() ? nullptr : &p->exec_prev[j];
        GGML_ASSERT(prev == nullptr || prev->size() + 1 == p->full_seg.size());
        std::vector<void *> execs;
        bool        ok     = true;
        ggml_status status = GGML_STATUS_SUCCESS;
        for (size_t s = 0; s + 1 < p->full_seg.size() && status == GGML_STATUS_SUCCESS; s++) {
            if (!capture_begin(backend)) {
                GGML_ABORT("%s: failed to begin the capture on backend %zu", __func__, j);
            }
            status = launch_sequence(j, p->full_seg[s], p->full_seg[s + 1], false);
            if (prev != nullptr) {
                execs.push_back(capture_update(backend, (*prev)[s]));
                (*prev)[s] = nullptr;
            } else {
                execs.push_back(capture_end(backend));
            }
            ok = ok && execs.back() != nullptr;
        }
        if (prev != nullptr) {
            for (void * exec : *prev) {
                capture_free(exec);
            }
            prev->clear();
        }
        auto free_execs = [&]() {
            for (void * exec : execs) {
                capture_free(exec);
            }
        };
        if (status != GGML_STATUS_SUCCESS) {
            free_execs();
            return status;
        }

        capture_ok[j] = ok;
        if (!barrier()) {
            free_execs();
            return GGML_STATUS_FAILED;
        }
        bool all_ok = true;
        for (char rank_ok : capture_ok) {
            all_ok = all_ok && rank_ok;
        }
        if (!all_ok) {
            free_execs();
            return launch_sequence(j, 0, p->n_subgraphs, true);
        }
        p->full_exec[j] = execs;
        for (void * exec : execs) {
            if (!capture_launch(backend, exec)) {
                return GGML_STATUS_FAILED;
            }
        }
        return GGML_STATUS_SUCCESS;
    }

    ggml_status launch_sequence(size_t j, size_t i0, size_t i1, bool execute) {
        const ggml_backend_meta_plan * p = plan;
        const size_t n_backends = backends.size();
        ggml_backend_t backend = backends[j];

        for (size_t i = i0; i < i1; i++) {
            const ggml_backend_meta_collect & collect = p->collects[i];
            const bool assist = collect.kind == GGML_BACKEND_META_COLLECT_ASSIST;

            if (assist && collect.assist[j].role == 0) {
                if (!assist_set(backend, &collect.assist[j])) {
                    return GGML_STATUS_FAILED;
                }
            }
            if (p->cgraphs[j][i].cgraph_main->n_nodes > 0) {
                const ggml_status status = ggml_backend_graph_compute_async(backend, p->cgraphs[j][i].cgraph_main);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
            if (assist && collect.assist[j].role == 0) {
                if (!assist_set(backend, nullptr)) {
                    return GGML_STATUS_FAILED;
                }
            }

            if (assist) {

                if ((execute && !barrier()) || !assist_run(backend, &collect.assist[j]) || !barrier()) {
                    return GGML_STATUS_FAILED;
                }
                continue;
            }
            if (collect.kind == GGML_BACKEND_META_COLLECT_REDUCE_SCATTER) {
                if (n_backends > 1) {

                    if (reduce_scatter_rank == nullptr ||
                        (execute && !barrier()) ||
                        !reduce_scatter_rank(comm_ctx, j, collect.reduce[j], collect.reduce_out[j], collect.axis, collect.off[j]) ||
                        !barrier()) {
                        return GGML_STATUS_FAILED;
                    }
                }
            } else if (collect.kind == GGML_BACKEND_META_COLLECT_ALL_GATHER) {
                if (n_backends > 1) {

                    if (allgather_rank == nullptr || (execute && !barrier())) {
                        return GGML_STATUS_FAILED;
                    }

                    bool ok = true;
                    for (size_t g = 0; ok && g < collect.n_ag(); g++) {
                        ok = allgather_rank(comm_ctx, j, collect.ag_src2[g*n_backends + j],
                                collect.ag_dst2[g*n_backends + j], collect.axis, collect.ag_off2[g*n_backends + j]);
                    }
                    if (!ok || !barrier()) {
                        return GGML_STATUS_FAILED;
                    }
                }
            } else if (collect.kind != GGML_BACKEND_META_COLLECT_ALLREDUCE) {
                if (collect.local[j].graph != nullptr) {
                    const ggml_status status = ggml_backend_graph_compute_async(backend, collect.local[j].graph);
                    if (status != GGML_STATUS_SUCCESS) {
                        return status;
                    }
                }
                const bool gather = ggml_backend_meta_collect_gathers(collect.kind);
                if (gather && n_backends > 1) {
                    bool ok;
                    if (collect.kind == GGML_BACKEND_META_COLLECT_QSA_SELECT) {

                        int64_t t0, T_j;
                        ggml_seq_token_share(collect.reduce[j]->ne[1], (int64_t) n_backends, (int64_t) j, &t0, &T_j);
                        ok = allgather_rank(comm_ctx, j, collect.ag_src[j], collect.reduce[j], 1, t0);
                    } else {
                        ok = allreduce_rank(comm_ctx, j, collect.reduce[j], true);
                    }
                    if ((execute && !barrier()) || !ok || !barrier()) {
                        return GGML_STATUS_FAILED;
                    }
                }
                if (ggml_backend_meta_collect_merges(collect.kind)) {
                    const ggml_status status = ggml_backend_graph_compute_async(backend, collect.merge[j].graph);
                    if (status != GGML_STATUS_SUCCESS) {
                        return status;
                    }
                }
            } else if (n_backends > 1 && i < p->n_subgraphs - 1) {
                if (execute && !barrier()) {
                    return GGML_STATUS_FAILED;
                }
                const bool ok = collect.reduce_first.empty()
                    ? allreduce_rank(comm_ctx, j, collect.reduce[j], ggml_backend_meta_exact_allreduce())
                    : ar_pair_rank(comm_ctx, j, collect.reduce_first[j], collect.reduce[j]);
                if (!ok || !barrier()) {
                    return GGML_STATUS_FAILED;
                }
            }
        }
        return GGML_STATUS_SUCCESS;
    }

    bool can(ggml_tensor ** tensors, bool exact) const {
        return allreduce_rank_can(comm_ctx, tensors, exact);
    }

    bool can_qsa_allgather(ggml_tensor ** srcs, ggml_tensor ** dsts, int axis) const {
        return allgather_rank_can != nullptr && allgather_rank_can(comm_ctx, srcs, dsts, axis);
    }

    bool can_capture() const {
        return capture_begin != nullptr && capture_end != nullptr && capture_update != nullptr &&
               capture_launch != nullptr && capture_free != nullptr;
    }

    ggml_status compute(ggml_backend_meta_plan * p, bool capture) {
        plan        = p;
        capture_run = capture;
        if (capture) {
            GGML_ASSERT(p->full_state == 0 && p->full_exec.empty());
            p->full_exec.assign(backends.size(), {});

            p->full_seg.assign(1, 0);
            int n_nodes = 0;
            for (size_t i = 0; i + 1 < p->n_subgraphs; i++) {
                n_nodes += p->cgraphs[0][i].cgraph_main->n_nodes;
                if (n_nodes >= GGML_META_CAPTURE_SEGMENT_NODES) {
                    p->full_seg.push_back(i + 1);
                    n_nodes = 0;
                }
            }
            p->full_seg.push_back(p->n_subgraphs);
        }
        for (ggml_status & s : statuses) {
            s = GGML_STATUS_SUCCESS;
        }
        n_done.store(0, std::memory_order_relaxed);
        bar_count.store(0, std::memory_order_relaxed);
        failed.store(false, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lock(mutex);
            job.fetch_add(1, std::memory_order_release);
        }
        cv.notify_all();

        int i_spin = 0;
        while (n_done.load(std::memory_order_acquire) != (int) backends.size()) {
            if ((++i_spin & 63) == 0) {
                std::this_thread::yield();
            }
        }

        if (capture) {
            bool all_captured = true;
            for (const auto & execs : p->full_exec) {
                all_captured = all_captured && !execs.empty();
            }
            if (!all_captured) {

                for (const auto & execs : p->full_exec) {
                    for (void * exec : execs) {
                        capture_free(exec);
                    }
                }
                p->full_exec.clear();
            }
            p->full_state = all_captured ? 1 : -1;
            if (all_captured) {
                ggml_backend_meta_hot_add(p->uid);
            }
        }

        for (size_t j = 0; j < backends.size(); j++) {
            if (statuses[j] != GGML_STATUS_SUCCESS) {
                return statuses[j];
            }
        }
        return GGML_STATUS_SUCCESS;
    }
};

static thread_local std::vector<ggml_backend_t> g_meta_shared_backends;

void ggml_backend_meta_set_shared_backends(ggml_backend_t const * backends, size_t count) {
    g_meta_shared_backends.clear();
    if (backends && count) {
        g_meta_shared_backends.assign(backends, backends + count);
    }
}

struct ggml_backend_meta_context {
    struct backend_config {
        ggml_backend_t backend;

        std::vector<ggml_backend_buffer_ptr> bufs;
        backend_config(ggml_backend_t backend, const size_t n_reduce_steps) : backend(backend) {
            bufs.resize(n_reduce_steps);
        }
    };
    std::string                       name;
    std::vector<backend_config>       backend_configs;

    std::vector<std::deque<ggml_backend_buffer_ptr>> collect_pool;

    std::vector<ggml_backend_buffer_ptr> tmp_bufs_retired;
    ggml_backend_meta_plan            plans[GGML_META_N_PLANS];
    ggml_context_ptr                  ctx;
    std::vector<ggml_cgraph *>  cgraphs_aux;
    std::vector<ggml_tensor *>  nodes_aux;
    size_t                      n_reduce_steps;
    int                         max_nnodes    = 0;
    size_t                      max_tmp_size  = 0;
    size_t                      max_subgraphs = 0;

    void *                               comm_ctx       = nullptr;
    ggml_backend_comm_allreduce_tensor_t comm_allreduce = nullptr;
    ggml_backend_comm_allreduce_tensor_t comm_allreduce_exact = nullptr;
    ggml_meta_ar_pair_can_t              ar_pair_can = nullptr;

    ggml_backend_comm_reduce_scatter_rank_can_t comm_reduce_scatter_rank_can = nullptr;
    ggml_backend_comm_reduce_scatter_rank_t     comm_reduce_scatter_rank     = nullptr;
    ggml_backend_comm_allgather_rank_can_t      comm_allgather_rank_can      = nullptr;
    ggml_backend_comm_allgather_rank_t          comm_allgather_rank          = nullptr;

    std::unique_ptr<ggml_backend_meta_launchers> launchers;

    ggml_backend_comm_allreduce_rank_capturable_t comm_allreduce_rank_capturable = nullptr;

    bool                                    qsa_allgather_available  = false;

    ggml_backend_graph_optimize_fusion_deps_t fusion_deps = nullptr;

    ggml_backend_graph_prefill_sized_t graph_prefill_sized = nullptr;
    ggml_backend_set_graph_uncached_t  set_graph_uncached  = nullptr;

    void (*expert_maintain)(ggml_backend_t backend, ggml_cgraph * cgraph) = nullptr;

    ggml_backend_set_assist_t            assist_set            = nullptr;
    ggml_backend_assist_run_t            assist_run            = nullptr;
    ggml_backend_assist_workspace_size_t assist_workspace_size = nullptr;
    ggml_backend_assist_scratch_layout_t assist_scratch_layout = nullptr;
    std::vector<int>                     device_ordinal;

    void plan_clear(ggml_backend_meta_plan & plan) {
        if (plan.uid != 0) {
            ggml_backend_meta_hot_remove(plan.uid);
        }
        if (!plan.full_exec.empty()) {
            for (auto & bc : backend_configs) {
                ggml_backend_synchronize(bc.backend);
            }
            for (const auto & execs : plan.full_exec) {
                for (void * exec : execs) {
                    launchers->capture_free(exec);
                }
            }
            plan.full_exec.clear();
        }
        plan_free_exec_prev(plan);

        for (size_t j = 0; j < plan.buf_collect.size(); j++) {
            if (plan.buf_collect[j]) {
                collect_scratch_put(j, std::move(plan.buf_collect[j]));
            }
        }
        plan.clear();
    }

    void collect_scratch_put(size_t j, ggml_backend_buffer_ptr buf) {
        if (collect_pool.size() <= j) {
            collect_pool.resize(j + 1);
        }
        auto & pool = collect_pool[j];
        pool.push_back(std::move(buf));
        while (pool.size() > GGML_META_N_COLLECT_POOL) {
            pool.pop_front();
        }
    }

    ggml_backend_buffer_ptr collect_scratch_take(size_t j, ggml_backend_t simple_backend, size_t size) {
        if (j < collect_pool.size()) {
            auto & pool = collect_pool[j];
            auto best = pool.end();
            for (auto it = pool.begin(); it != pool.end(); ++it) {
                const size_t sz = ggml_backend_buffer_get_size(it->get());
                if (sz >= size && (best == pool.end() || sz < ggml_backend_buffer_get_size(best->get()))) {
                    best = it;
                }
            }
            if (best != pool.end()) {
                ggml_backend_buffer_ptr buf = std::move(*best);
                pool.erase(best);
                return buf;
            }
        }
        return ggml_backend_buffer_ptr(ggml_backend_alloc_buffer(simple_backend, size));
    }

    void plan_free_exec_prev(ggml_backend_meta_plan & plan) {
        for (const auto & execs : plan.exec_prev) {
            for (void * exec : execs) {
                launchers->capture_free(exec);
            }
        }
        plan.exec_prev.clear();
    }

    std::vector<std::vector<void *>> plan_retire(ggml_backend_meta_plan & plan, std::vector<int32_t> & topo) {
        GGML_ASSERT(plan.full_state == 1);
        for (auto & bc : backend_configs) {
            ggml_backend_synchronize(bc.backend);
        }
        std::vector<std::vector<void *>> execs = std::move(plan.full_exec);
        plan.full_exec.clear();
        topo = plan.topo;
        plan_clear(plan);
        return execs;
    }

    bool owns_simple_backends = true;

    ggml_backend_meta_context(ggml_backend_dev_t meta_dev, const char * params) {
        const size_t n_devs = ggml_backend_meta_dev_n_devs(meta_dev);
        n_reduce_steps = std::ceil(std::log2(n_devs));
        name = "Meta(";
        std::vector<ggml_backend_t> simple_backends;
        backend_configs.reserve(n_devs);
        simple_backends.reserve(n_devs);
        std::vector<ggml_backend_t> shared_backends(n_devs, nullptr);
        bool all_on_loan = !g_meta_shared_backends.empty();
        if (all_on_loan) {
            for (size_t i = 0; i < n_devs; i++) {
                ggml_backend_dev_t simple_dev = ggml_backend_meta_dev_simple_dev(meta_dev, i);
                for (ggml_backend_t cand : g_meta_shared_backends) {
                    if (cand && ggml_backend_get_device(cand) == simple_dev) {
                        shared_backends[i] = cand;
                        break;
                    }
                }
                if (!shared_backends[i]) {
                    all_on_loan = false;
                    break;
                }
            }
        }
        owns_simple_backends = !all_on_loan;
        for (size_t i = 0; i < n_devs; i++) {
            ggml_backend_dev_t simple_dev = ggml_backend_meta_dev_simple_dev(meta_dev, i);
            if (i > 0) {
                name += ",";
            }
            name += ggml_backend_dev_name(simple_dev);
            simple_backends.push_back(all_on_loan ? shared_backends[i] : ggml_backend_dev_init(simple_dev, params));
            backend_configs.emplace_back(simple_backends.back(), n_reduce_steps);
        }
        name += ")";

        {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(simple_backends[0]));
            assist_set            = (ggml_backend_set_assist_t)            ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_assist");
            assist_run            = (ggml_backend_assist_run_t)            ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_assist_run");
            assist_workspace_size = (ggml_backend_assist_workspace_size_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_assist_workspace_size");
            assist_scratch_layout = (ggml_backend_assist_scratch_layout_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_assist_scratch_layout");
            ggml_backend_device_ordinal_t get_device_ordinal = (ggml_backend_device_ordinal_t)
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_get_device_ordinal");

            expert_maintain = (void (*)(ggml_backend_t, ggml_cgraph *))
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_expert_maintain");
            for (size_t i = 0; expert_maintain != nullptr && i < n_devs; i++) {
                ggml_backend_reg_t reg_i = ggml_backend_dev_backend_reg(ggml_backend_get_device(simple_backends[i]));
                if (ggml_backend_reg_get_proc_address(reg_i, "ggml_backend_cuda_expert_maintain") == nullptr ||
                        ggml_backend_reg_get_proc_address(reg_i, "ggml_backend_cuda_expert_maintain_external") == nullptr) {
                    expert_maintain = nullptr;
                }
            }
            for (size_t i = 0; owns_simple_backends && expert_maintain != nullptr && i < n_devs; i++) {
                auto external = (void (*)(ggml_backend_t)) ggml_backend_reg_get_proc_address(
                    ggml_backend_dev_backend_reg(ggml_backend_get_device(simple_backends[i])), "ggml_backend_cuda_expert_maintain_external");
                external(simple_backends[i]);
            }

            if (assist_set != nullptr && assist_run != nullptr && assist_workspace_size != nullptr &&
                    assist_scratch_layout != nullptr && get_device_ordinal != nullptr) {
                device_ordinal.resize(n_devs);
                for (size_t i = 0; i < n_devs; i++) {
                    device_ordinal[i] = get_device_ordinal(simple_backends[i]);
                }
            } else {
                assist_set            = nullptr;
                assist_run            = nullptr;
                assist_workspace_size = nullptr;
                assist_scratch_layout = nullptr;
            }
        }

        {

            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(simple_backends[0]));
            fusion_deps = (ggml_backend_graph_optimize_fusion_deps_t)
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_graph_optimize_fusion_deps");
            GGML_ASSERT(fusion_deps != nullptr || strcmp(ggml_backend_reg_name(reg), "CUDA") != 0);

            graph_prefill_sized = (ggml_backend_graph_prefill_sized_t)
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_graph_prefill_sized");
            set_graph_uncached  = (ggml_backend_set_graph_uncached_t)
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_graph_uncached");
            if (graph_prefill_sized == nullptr || set_graph_uncached == nullptr) {
                graph_prefill_sized = nullptr;
                set_graph_uncached  = nullptr;
            }
        }

        if (n_devs > 1) {
            ggml_backend_comm_init_t comm_init = (ggml_backend_comm_init_t) ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(ggml_backend_get_device(simple_backends[0])), "ggml_backend_comm_init");
            if (comm_init != nullptr) {
                comm_ctx = comm_init(simple_backends.data(), simple_backends.size());
            }
        }
        if (comm_ctx != nullptr) {
            comm_allreduce = (ggml_backend_comm_allreduce_tensor_t)
                ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(
                    ggml_backend_get_device(simple_backends[0])), "ggml_backend_comm_allreduce_tensor");
            GGML_ASSERT(comm_allreduce != nullptr);

            comm_allreduce_exact = (ggml_backend_comm_allreduce_tensor_t)
                ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(
                    ggml_backend_get_device(simple_backends[0])), "ggml_backend_comm_allreduce_tensor_exact");

            ggml_backend_comm_allreduce_rank_can_t comm_allreduce_rank_can = (ggml_backend_comm_allreduce_rank_can_t)
                ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(
                    ggml_backend_get_device(simple_backends[0])), "ggml_backend_comm_allreduce_rank_can");
            ggml_backend_comm_allreduce_rank_t comm_allreduce_rank = (ggml_backend_comm_allreduce_rank_t)
                ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(
                    ggml_backend_get_device(simple_backends[0])), "ggml_backend_comm_allreduce_rank");

            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(simple_backends[0]));
            comm_reduce_scatter_rank_can = (ggml_backend_comm_reduce_scatter_rank_can_t)
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_reduce_scatter_rank_can");
            comm_reduce_scatter_rank = (ggml_backend_comm_reduce_scatter_rank_t)
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_reduce_scatter_rank");
            comm_allgather_rank_can = (ggml_backend_comm_allgather_rank_can_t)
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_allgather_rank_can");
            comm_allgather_rank = (ggml_backend_comm_allgather_rank_t)
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_allgather_rank");

            ggml_backend_comm_allgather_rank_available_t comm_allgather_rank_available = (ggml_backend_comm_allgather_rank_available_t)
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_allgather_rank_available");
            qsa_allgather_available = comm_allgather_rank_can != nullptr && comm_allgather_rank != nullptr &&
                comm_allgather_rank_available != nullptr && comm_allgather_rank_available(comm_ctx);

            if (n_devs > 1 && comm_allreduce_rank_can != nullptr && comm_allreduce_rank != nullptr) {
                launchers = std::make_unique<ggml_backend_meta_launchers>(
                    simple_backends, comm_ctx, comm_allreduce_rank_can, comm_allreduce_rank,
                    comm_reduce_scatter_rank_can, comm_reduce_scatter_rank,
                    comm_allgather_rank_can, comm_allgather_rank,
                    assist_set, assist_run);
                ar_pair_can = reinterpret_cast<ggml_meta_ar_pair_can_t>(
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_ar_pair_can"));
                launchers->ar_pair_rank = reinterpret_cast<ggml_meta_ar_pair_rank_t>(
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_ar_pair_rank"));

                comm_allreduce_rank_capturable = (ggml_backend_comm_allreduce_rank_capturable_t)
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_allreduce_rank_capturable");
                launchers->graph_uses_disk = reinterpret_cast<decltype(launchers->graph_uses_disk)>(ggml_backend_reg_get_proc_address(reg, "ggml_cuda_graph_uses_disk"));
                launchers->capture_begin  = (ggml_backend_capture_begin_t)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_capture_begin");
                launchers->capture_end    = (ggml_backend_capture_end_t)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_capture_end");
                launchers->capture_update = (ggml_backend_capture_update_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_capture_update");
                launchers->capture_launch = (ggml_backend_capture_launch_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_capture_launch");
                launchers->capture_free   = (ggml_backend_capture_free_t)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_capture_free");
                launchers->set_graph_uncached = set_graph_uncached;
            }
        }
    }

    ~ggml_backend_meta_context() {
        for (auto & plan : plans) {
            if (!plan.full_exec.empty() || !plan.exec_prev.empty()) {
                plan_clear(plan);
            }
        }

        launchers.reset();
        if (comm_ctx != nullptr) {
            ggml_backend_comm_free_t comm_free = (ggml_backend_comm_free_t) ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_configs[0].backend)), "ggml_backend_comm_free");
            GGML_ASSERT(comm_free != nullptr);
            comm_free(comm_ctx);
        }
        if (owns_simple_backends) {
            for (auto & bc : backend_configs) {
                ggml_backend_free(bc.backend);
            }
        }
    }
};

static const char * ggml_backend_meta_get_name(ggml_backend_t backend) {
    GGML_ASSERT(ggml_backend_is_meta(backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) backend->context;
    return backend_ctx->name.c_str();
}

static void ggml_backend_meta_free(ggml_backend_t backend) {
    GGML_ASSERT(ggml_backend_is_meta(backend));
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) backend->context;
    delete backend_ctx;
    delete backend;
}

void ggml_backend_meta_reset_graphs(ggml_backend_t backend) {
    if (!backend || !ggml_backend_is_meta(backend)) return;
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) backend->context;
    for (auto & plan : backend_ctx->plans) {
        if (!plan.full_exec.empty() || !plan.exec_prev.empty() || plan.full_state != 0) {
            backend_ctx->plan_clear(plan);
        }
        plan.n_runs = 0;
    }
}

static void ggml_backend_meta_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    GGML_ASSERT(offset == 0);

    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor,   false);

    ggml_backend_meta_check_tensor(__func__, tensor, split_state);

    if (split_state.has_off || split_state.n_segments != 1 || split_state.nr[0] != 1 ||
            split_state.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
        ggml_backend_synchronize(backend);
        ggml_backend_meta_buffer_set_tensor(tensor->buffer, tensor, data, offset, size);
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_backends; j++){
                ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                ggml_backend_tensor_set_2d_async(simple_backend, simple_tensor, (const char *) data + offset_j, offset, chunk_size_j,
                    i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            for (size_t j = 0; j < n_backends; j++) {
                ggml_backend_tensor_set_async(
                    ggml_backend_meta_simple_backend(backend, j), ggml_backend_meta_buffer_simple_tensor(tensor, j), data, offset, size);
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

template<typename PartAt>
static void ggml_backend_meta_read_parts_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data,
        size_t offset, size_t size, const ggml_backend_meta_split_state & split_state, const PartAt & part_at) {
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    GGML_ASSERT(offset == 0);
    ggml_backend_meta_check_tensor(__func__, tensor, split_state);
    if (split_state.has_off || split_state.n_segments != 1 || split_state.nr[0] != 1) {
        ggml_backend_synchronize(backend);
        const size_t n_bufs = ggml_backend_meta_buffer_is_shared(tensor->buffer) ? 1 : n_backends;
        ggml_backend_meta_read_parts(tensor, data, offset, size, n_bufs, split_state, part_at);
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_backends; j++){
                ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);
                const ggml_tensor * simple_tensor = part_at(j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1];
                if (offset_j > chunk_size_full || chunk_size_j > chunk_size_full-offset_j) {
                    GGML_ABORT("Meta read layout overflow: tensor=%s rank=%zu axis=%d parent_chunk=%zu preceding=%zu member_chunk=%zu shape=[%lld,%lld,%lld,%lld]", tensor->name,j,(int)split_state.axis,chunk_size_full,offset_j,chunk_size_j,(long long)simple_tensor->ne[0],(long long)simple_tensor->ne[1],(long long)simple_tensor->ne[2],(long long)simple_tensor->ne[3]);
                }
                if (chunk_size_j == 0) {
                    continue;
                }
                GGML_UNUSED(simple_backend);
                offset_j += chunk_size_j;
            }
            if (offset_j != chunk_size_full) {
                for (size_t j=0;j<n_backends;++j) {
                    const auto * part=part_at(j);
                    GGML_LOG_ERROR("Meta short read tensor=%s lane=%d op=%s axis=%d rank=%zu expected_extent=%lld actual_extent=%lld chunk=%zu sum=%zu parent_chunk=%zu parent_extent=%lld offset=%zu size=%zu\n",tensor->name,meta_descriptor_lane,ggml_op_name(tensor->op),(int)split_state.axis,j,(long long)split_state.ne[j],(long long)part->ne[split_state.axis],part->nb[split_state.axis+1],offset_j,chunk_size_full,(long long)tensor->ne[split_state.axis],offset,size);
                }
                GGML_ABORT("incomplete physical read layout");
            }

            offset_j = 0;
            for (size_t j=0;j<n_backends;++j) {
                const auto * part=part_at(j);
                const size_t bytes=part->nb[split_state.axis+1];
                if (bytes) { ggml_backend_tensor_get_2d_async(ggml_backend_meta_simple_backend(backend,j),part,(char *)data+offset_j,i_start*bytes,bytes,i_stop-i_start,bytes,chunk_size_full); }
                offset_j+=bytes;
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            // TODO other simple backend may be better
            ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, 0);
            const ggml_tensor * simple_tensor = part_at(0);
            ggml_backend_tensor_get_async(simple_backend, simple_tensor, data, offset, size);
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    const auto split = ggml_backend_meta_get_split_state(tensor, false);
    ggml_backend_meta_read_parts_async(backend, tensor, data, offset, size, split,
            [tensor](size_t j) { return ggml_backend_meta_buffer_simple_tensor(tensor, j); });
}

std::function<void()> ggml_backend_meta_bind_output_read(ggml_backend_t backend, const ggml_tensor * tensor,
        int allocation_lane, void * dst, size_t offset, size_t size) {
    GGML_ASSERT(ggml_backend_is_meta(backend) && tensor && tensor->buffer && ggml_backend_buffer_is_meta(tensor->buffer));
    GGML_ASSERT(offset <= ggml_nbytes(tensor) && size <= ggml_nbytes(tensor) - offset);
    struct lane_scope {
        int previous;
        ~lane_scope() { ggml_backend_meta_set_descriptor_lane(previous); }
    } scope{ggml_backend_meta_set_descriptor_lane(allocation_lane)};
    auto * ctx = static_cast<ggml_backend_meta_buffer_context *>(tensor->buffer->context);
    struct read_layout {
        ggml_tensor logical;
        ggml_backend_meta_split_state split;
        std::vector<ggml_tensor> ranks;
    };
    auto layout = std::make_shared<read_layout>();
    layout->logical = *tensor;
    layout->split = ggml_backend_meta_get_split_state(tensor, false);
    auto & table = ctx->get_simple_tensor_container(tensor).simple_tensors;
    const auto it = table.find(tensor);
    const size_t n = ggml_backend_meta_n_backends(backend);
    GGML_ASSERT(it != table.end() && it->second.size() == n);
    layout->ranks.reserve(n);
    for (size_t j = 0; j < n; ++j) {
        const auto * part = it->second[j];
        GGML_ASSERT(part && part->buffer && part->type == tensor->type && (!ggml_nelements(part) || part->data));
        if (!tensor->view_src && !(tensor->flags & GGML_TENSOR_FLAG_EXPERT) &&
                ggml_backend_buffer_get_usage(tensor->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            const auto base = uintptr_t(ggml_backend_buffer_get_base(tensor->buffer));
            GGML_ASSERT(uintptr_t(tensor->data) >= base && part->buffer == ctx->bufs[j]);
            const size_t off = uintptr_t(tensor->data) - base;
            const size_t cap = ggml_backend_buffer_get_size(part->buffer);
            GGML_ASSERT(off <= cap && ggml_nbytes(part) <= cap - off &&
                    uintptr_t(part->data) == uintptr_t(ggml_backend_buffer_get_base(part->buffer)) + off);
        }
        layout->ranks.push_back(*part);

        auto & value = layout->ranks.back();
        value.view_src = nullptr;
        value.view_offs = 0;
        std::fill_n(value.src, GGML_MAX_SRC, nullptr);
    }
    layout->logical.view_src = nullptr;
    layout->logical.view_offs = 0;
    std::fill_n(layout->logical.src, GGML_MAX_SRC, nullptr);
    return [layout, backend, dst, offset, size] {
        ggml_backend_meta_read_parts_async(backend, &layout->logical, dst, offset, size, layout->split,
                [&](size_t j) { return &layout->ranks[j]; });
    };
}

static bool ggml_backend_meta_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    GGML_UNUSED(backend_src);

    if (!ggml_backend_is_meta(backend_dst)) {
        return false;
    }
    if (dst->buffer == nullptr || !ggml_backend_buffer_is_meta(dst->buffer)) {
        return false;
    }
    if (src->buffer == nullptr || !ggml_backend_buffer_is_host(src->buffer)) {
        return false;
    }
    if (!ggml_are_same_layout(src, dst) || !ggml_is_contiguous(src) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (ggml_nelements(dst) == 0) {
        return true;
    }

    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(dst,   false);
    if (split_state.axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED && split_state.axis != GGML_BACKEND_SPLIT_AXIS_PARTIAL &&
            (split_state.axis < 0 || split_state.axis > GGML_BACKEND_SPLIT_AXIS_2)) {
        return false;
    }

    ggml_backend_meta_set_tensor_async(backend_dst, dst, src->data, 0, ggml_nbytes(dst));
    return true;
}

static void ggml_backend_meta_synchronize(ggml_backend_t backend) {
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    for (size_t i = 0; i < n_backends; i++) {
        ggml_backend_synchronize(ggml_backend_meta_simple_backend(backend, i));
    }
}

static void ggml_backend_meta_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    const ggml_backend_meta_event_context * ev_ctx = (const ggml_backend_meta_event_context *) event->context;
    GGML_ASSERT(ev_ctx->simple_events.size() == n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        ggml_backend_event_record(ev_ctx->simple_events[i], ggml_backend_meta_simple_backend(backend, i));
    }
}

static void ggml_backend_meta_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    const ggml_backend_meta_event_context * ev_ctx = (const ggml_backend_meta_event_context *) event->context;
    if (event->device == backend->device && ev_ctx->simple_events.size() == n_backends) {

        for (size_t i = 0; i < n_backends; i++) {
            ggml_backend_event_wait(ggml_backend_meta_simple_backend(backend, i), ev_ctx->simple_events[i]);
        }
        return;
    }

    const size_t n_ev = ev_ctx->simple_events.size();
    for (size_t j = 0; j < n_backends; j++) {
        ggml_backend_t b = ggml_backend_meta_simple_backend(backend, j);
        for (size_t i = 0; i < n_ev; i++) {
            ggml_backend_event_wait(b, ev_ctx->simple_events[i]);
        }
    }
}

ggml_tensor * ggml_backend_meta_rank_tensor(const ggml_tensor * t, size_t rank) {
    if (!t || !t->buffer || !ggml_backend_buffer_is_meta(t->buffer)) { return nullptr; }
    auto dev = ggml_backend_buft_get_device(t->buffer->buft);
    if (rank >= ggml_backend_meta_dev_n_devs(dev)) { return nullptr; }

    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) t->buffer->context;

    const auto it = buf_ctx->stc_static.simple_tensors.find(t);
    if (it != buf_ctx->stc_static.simple_tensors.end()) {
        return it->second[rank];
    }
    return ggml_backend_meta_buffer_simple_tensor_impl(buf_ctx->get_reserve_container(), buf_ctx, t, rank);
}

static bool meta_submit_transfer(ggml_backend_t producer, ggml_backend_t consumer,
        size_t from_rank, size_t to_rank, const ggml_tensor * src, ggml_tensor * dst,
        size_t bytes, ggml_backend_event_t source_ready, ggml_backend_event_t previous_readers,
        bool reuse, size_t * submitted_cross_bytes) {
    if (!submitted_cross_bytes) { return false; }
    *submitted_cross_bytes = 0;
    if (!producer || !consumer || producer == consumer || !ggml_backend_is_meta(producer) ||
            !ggml_backend_is_meta(consumer) || !src || !dst || !src->buffer || !dst->buffer ||
            !ggml_backend_buffer_is_meta(src->buffer) || !ggml_backend_buffer_is_meta(dst->buffer) ||
            src->view_src || dst->view_src || src->type != GGML_TYPE_F32 || dst->type != src->type ||
            !ggml_is_contiguous(src) || !ggml_is_contiguous(dst) || !bytes || bytes % sizeof(float) ||
            bytes > ggml_nbytes(src) || bytes > ggml_nbytes(dst) ||
            !ggml_backend_meta_device_supports_buft(producer->device, src->buffer->buft) ||
            !ggml_backend_meta_device_supports_buft(consumer->device, dst->buffer->buft) ||
            ggml_backend_meta_get_split_state(src, false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED ||
            ggml_backend_meta_get_split_state(dst, false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED ||
            !source_ready || source_ready->device != producer->device ||
            (reuse && !previous_readers) || (previous_readers && previous_readers->device != consumer->device)) {
        return false;
    }
    const size_t ns = ggml_backend_meta_n_backends(producer), nd = ggml_backend_meta_n_backends(consumer);
    if (from_rank >= ns || to_rank >= nd) { return false; }
    for (size_t i = 0; i < ns; ++i) {
        for (size_t j = 0; j < nd; ++j) {
            if (ggml_backend_meta_simple_backend(producer, i)->device ==
                    ggml_backend_meta_simple_backend(consumer, j)->device) { return false; }
        }
    }
    auto p = ggml_backend_meta_simple_backend(producer, from_rank);
    auto q = ggml_backend_meta_simple_backend(consumer, to_rank);
    const auto ready = static_cast<ggml_backend_meta_event_context *>(source_ready->context);
    const auto old = previous_readers ? static_cast<ggml_backend_meta_event_context *>(previous_readers->context) : nullptr;
    if (!ready || ready->simple_events.size() != ns || (reuse && (!old || old->simple_events.size() != nd)) ||
            !p->iface.event_wait) { return false; }

    auto prefix = [bytes](const ggml_tensor * t) {
        ggml_tensor v = *t;
        v.ne[0] = bytes / sizeof(float);
        v.ne[1] = v.ne[2] = v.ne[3] = 1;
        v.nb[0] = sizeof(float);
        v.nb[1] = v.nb[2] = v.nb[3] = bytes;
        return v;
    };
    const auto root = ggml_backend_meta_buffer_simple_tensor(src, from_rank);
    if (!root || !root->data || ggml_nbytes(root) < bytes) { return false; }
    for (size_t i = 0; i < nd; ++i) {
        auto d = ggml_backend_meta_buffer_simple_tensor(dst, i);
        auto b = ggml_backend_meta_simple_backend(consumer, i);
        if (!d || !d->data || ggml_nbytes(d) < bytes || !b->iface.cpy_tensor_async ||
                (reuse && !old->simple_events[i])) { return false; }
    }
    for (auto e : ready->simple_events) { if (!e) { return false; } }
    for (auto e : ready->simple_events) { ggml_backend_event_wait(p, e); }
    if (reuse) { for (auto e : old->simple_events) { ggml_backend_event_wait(p, e); } }
    auto s = prefix(root), leader = prefix(ggml_backend_meta_buffer_simple_tensor(dst, to_rank));

    ggml_backend_tensor_copy_async(p, q, &s, &leader);
    *submitted_cross_bytes = bytes;
    for (size_t j = 0; j < nd; ++j) {
        if (j == to_rank) { continue; }
        auto b = ggml_backend_meta_simple_backend(consumer, j);
        auto target = prefix(ggml_backend_meta_buffer_simple_tensor(dst, j));
        ggml_backend_tensor_copy_async(q, b, &leader, &target);
    }
    return true;
}

bool ggml_meta_sched_transfer(ggml_backend_t p, ggml_backend_t q, const ggml_tensor * src, ggml_tensor * dst,
        ggml_backend_event_t ready, ggml_backend_event_t readers, size_t * bytes) {
    if (!ready || !readers || !src || !dst || !p || !q || ready->device != p->device || readers->device != q->device) { return false; }
    size_t from = 0, to = ggml_backend_meta_n_backends(q) - 1;
    auto first = ggml_backend_meta_simple_backend(p, 0);
    auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(first));
    using score_fn = int (*)(ggml_backend_t, ggml_backend_t);
    auto score = reg ? reinterpret_cast<score_fn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_direct_peer_score")) : nullptr;
    int best = 0;
    if (score) {
        for (size_t i = 0; i < ggml_backend_meta_n_backends(p); ++i) {
            for (size_t j = 0; j < ggml_backend_meta_n_backends(q); ++j) {
                const int candidate = score(ggml_backend_meta_simple_backend(p, i), ggml_backend_meta_simple_backend(q, j));
                if (candidate > best) { best = candidate; from = i; to = j; }
            }
        }
    }
    ggml_backend_event_record(ready,p);
    return meta_submit_transfer(p,q,from,to,src,dst,ggml_nbytes(src),ready,readers,true,bytes);
}

#include <cstddef>
#include <cstdint>
#include <limits>

namespace ggml_meta_exchange {

class slot {
public:
    explicit slot(unsigned readers) : members(readers > 0 && readers <= 64 ?
            UINT64_MAX >> (64 - readers) : 0) {}

    bool can_publish(uint64_t next) const {
        return members && generation != UINT64_MAX && next == generation + 1 &&
               (!generation || recorded == members);
    }

    bool publish(uint64_t next) {
        if (!can_publish(next)) { return false; }
        generation = next;
        recorded = 0;
        return true;
    }

    bool can_release(uint64_t expected, unsigned rank) const {
        if (!expected || expected != generation || rank >= 64) { return false; }
        const uint64_t bit = UINT64_C(1) << rank;
        return (members & bit) && !(recorded & bit);
    }

    bool release(uint64_t expected, unsigned rank) {
        if (!can_release(expected, rank)) { return false; }
        recorded |= UINT64_C(1) << rank;
        return true;
    }

private:
    const uint64_t members;
    uint64_t generation = 0;
    uint64_t recorded = 0;
};

inline bool payload_budget(size_t capacity, size_t ranks, size_t & per_rank, size_t & total) {
    const size_t maximum = std::numeric_limits<size_t>::max();
    if (!capacity || !ranks || capacity > maximum / 2 || ranks > maximum / (2 * capacity)) {
        return false;
    }
    per_rank = 2 * capacity;
    total = per_rank * ranks;
    return true;
}

}  


struct ggml_meta_channel {
    ggml_backend_t p, q;
    size_t from, to;
    ggml_tensor * destination[2];
    ggml_backend_event_t completed[2];
    ggml_meta_exchange::slot slots[2];
    bool poisoned;
};

ggml_meta_exchange_t ggml_meta_exchange_new(ggml_backend_t p, ggml_backend_t q, size_t from, size_t to,
        ggml_tensor * first, ggml_tensor * second) {
    if (!p || !q || !ggml_backend_is_meta(p) || !ggml_backend_is_meta(q) || !first || !second || first == second ||
            from >= ggml_backend_meta_n_backends(p) || to >= ggml_backend_meta_n_backends(q)) { return nullptr; }
    size_t readers = ggml_backend_meta_n_backends(q);
    if (readers > 64) { return nullptr; }
    auto channel = new ggml_meta_channel{p,q,from,to,{first,second},{nullptr,nullptr},
            {ggml_meta_exchange::slot(unsigned(readers)),ggml_meta_exchange::slot(unsigned(readers))},false};
    for (auto & event : channel->completed) {
        event = ggml_backend_event_new(q->device);
        if (!event) { ggml_meta_exchange_free(channel); return nullptr; }
    }
    return channel;
}

bool ggml_meta_exchange_release(ggml_meta_exchange_t c, size_t slot, uint64_t generation, size_t reader) {
    if (!c || c->poisoned || slot >= 2 || reader >= ggml_backend_meta_n_backends(c->q) ||
            !c->slots[slot].can_release(generation, unsigned(reader))) { return false; }
    auto ev = static_cast<ggml_backend_meta_event_context *>(c->completed[slot]->context);
    ggml_backend_event_record(ev->simple_events[reader], ggml_backend_meta_simple_backend(c->q, reader));
    return c->slots[slot].release(generation, unsigned(reader));
}

bool ggml_backend_meta_exchange_async(ggml_meta_exchange_t c, size_t slot, uint64_t generation,
        const ggml_tensor * src, size_t bytes, ggml_backend_event_t ready, size_t * submitted) {
    if (!submitted) { return false; }
    *submitted = 0;
    if (!c || c->poisoned || slot >= 2 || !c->slots[slot].can_publish(generation)) { return false; }
    if (!meta_submit_transfer(c->p,c->q,c->from,c->to,src,c->destination[slot],bytes,ready,
            c->completed[slot],generation != 1,submitted)) {
        if (*submitted) { c->poisoned = true; }
        return false;
    }
    return c->slots[slot].publish(generation);
}

void ggml_meta_exchange_free(ggml_meta_exchange_t c) {
    if (!c) { return; }
    for (auto event : c->completed) { if (event) { ggml_backend_event_free(event); } }
    delete c;
}

bool ggml_backend_meta_exchange_rows(ggml_backend_t sb, ggml_tensor * src, size_t sr,
        ggml_backend_t db, ggml_tensor * dst, size_t dr, size_t rows, ggml_backend_event_t previous_readers) {
    if (!sb || !db || !src || !dst || !src->buffer || !dst->buffer || !rows ||
        src->view_src || dst->view_src || src->type != GGML_TYPE_F32 || dst->type != src->type ||
        !ggml_is_matrix(src) || !ggml_is_matrix(dst) || !ggml_is_contiguous(src) || !ggml_is_contiguous(dst) ||
        src->ne[0] != dst->ne[0] || sr >= (size_t) src->ne[1] || rows > (size_t) src->ne[1] - sr ||
        dr >= (size_t) dst->ne[1] || rows > (size_t) dst->ne[1] - dr) return false;
    const bool from_meta = ggml_backend_is_meta(sb);
    if (from_meta == ggml_backend_is_meta(db)) return false;
    auto * meta = from_meta ? sb : db;
    auto * simple = from_meta ? db : sb;
    auto * mirror = from_meta ? src : dst;
    auto * single = from_meta ? dst : src;
    if (!ggml_backend_buffer_is_meta(mirror->buffer) || ggml_backend_buffer_is_meta(single->buffer) ||
        ggml_backend_buft_get_device(ggml_backend_buffer_get_type(mirror->buffer)) != ggml_backend_get_device(meta) ||
        ggml_backend_buft_get_device(ggml_backend_buffer_get_type(single->buffer)) != ggml_backend_get_device(simple) ||
        ggml_backend_meta_get_split_state(mirror, true).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) return false;
    const size_t lanes = ggml_backend_meta_n_backends(meta);
    size_t local = lanes;
    for (size_t j = 0; j < lanes; ++j) {
        auto * part = ggml_backend_meta_buffer_simple_tensor(mirror, j);
        if (!part || !ggml_are_same_shape(part, mirror) || !ggml_is_contiguous(part)) return false;
        if (ggml_backend_get_device(ggml_backend_meta_simple_backend(meta, j)) == ggml_backend_get_device(simple)) local = j;
    }
    if (local == lanes) return false;
    if (previous_readers) {
        if (from_meta || !ggml_backend_dev_is_meta(previous_readers->device) || !simple->iface.event_wait) return false;
        const auto * readers = static_cast<const ggml_backend_meta_event_context *>(previous_readers->context);
        if (!readers || readers->simple_events.size() != lanes) return false;
        for (const auto event : readers->simple_events) ggml_backend_event_wait(simple, event);
    }
    ggml_context_ptr views(ggml_init({2 * lanes * ggml_tensor_overhead(), nullptr, true}));
    if (!views) return false;
    for (size_t j = 0; j < lanes; ++j) {
        if (from_meta && j != local) continue;
        auto * part = ggml_backend_meta_buffer_simple_tensor(mirror, j);
        if (j == local && part->data == single->data && sr == dr) continue;
        auto * lane = ggml_backend_meta_simple_backend(meta, j);
        auto * a = ggml_view_1d(views.get(), from_meta ? part : single, int64_t(rows)*src->ne[0], sr*src->nb[1]);
        auto * b = ggml_view_1d(views.get(), from_meta ? single : part, int64_t(rows)*dst->ne[0], dr*dst->nb[1]);
        if (ggml_backend_view_init(a) != GGML_STATUS_SUCCESS || ggml_backend_view_init(b) != GGML_STATUS_SUCCESS) return false;
        auto * consumer = from_meta ? simple : lane;
        ggml_backend_tensor_copy_async(from_meta ? lane : simple, consumer, a, b);
    }
    return true;
}

bool ggml_backend_meta_wait_event(ggml_backend_t simple_backend, ggml_backend_event_t meta_event) {
    if (!simple_backend || ggml_backend_is_meta(simple_backend) || !simple_backend->iface.event_wait) return false;
    if (!meta_event) return true;
    if (!ggml_backend_dev_is_meta(meta_event->device)) return false;
    const auto * ctx = static_cast<const ggml_backend_meta_event_context *>(meta_event->context);
    if (!ctx) return false;
    for (const auto event : ctx->simple_events) {
        ggml_backend_event_wait(simple_backend, event);
    }
    return true;
}

void ggml_backend_meta_copy_mirrored_async(ggml_backend_t backend,
        const struct ggml_tensor * src, size_t src_offs, struct ggml_tensor * dst, size_t dst_offs, size_t nbytes) {
    GGML_ASSERT(ggml_backend_is_meta(backend));
    GGML_ASSERT(src != nullptr && dst != nullptr);
    GGML_ASSERT(src->view_src == nullptr && dst->view_src == nullptr);
    GGML_ASSERT(ggml_backend_buffer_is_meta(src->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_meta(dst->buffer));
    GGML_ASSERT(ggml_backend_meta_get_split_state(src,   true).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
    GGML_ASSERT(ggml_backend_meta_get_split_state(dst,   true).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
    GGML_ASSERT(src_offs + nbytes <= ggml_nbytes(src));
    GGML_ASSERT(dst_offs + nbytes <= ggml_nbytes(dst));

    GGML_ASSERT(src->type == dst->type && !ggml_is_quantized(src->type));
    const size_t elsize = ggml_element_size(src);
    GGML_ASSERT(nbytes % elsize == 0 && src_offs % elsize == 0 && dst_offs % elsize == 0);

    const size_t n_backends = ggml_backend_meta_n_backends(backend);

    const ggml_init_params params = {
        /*.mem_size   =*/ 2*n_backends*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx(ggml_init(params));

    for (size_t j = 0; j < n_backends; j++) {
        ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);

        ggml_tensor * src_simple = ggml_backend_meta_buffer_simple_tensor(src, j);
        ggml_tensor * dst_simple = ggml_backend_meta_buffer_simple_tensor(dst, j);
        GGML_ASSERT(src_simple != nullptr && dst_simple != nullptr);

        ggml_tensor * src_view = ggml_view_1d(ctx.get(), src_simple, (int64_t) (nbytes / elsize), src_offs);
        ggml_tensor * dst_view = ggml_view_1d(ctx.get(), dst_simple, (int64_t) (nbytes / elsize), dst_offs);
        GGML_ASSERT(ggml_backend_view_init(src_view) == GGML_STATUS_SUCCESS);
        GGML_ASSERT(ggml_backend_view_init(dst_view) == GGML_STATUS_SUCCESS);

        ggml_backend_tensor_copy_async(simple_backend, simple_backend, src_view, dst_view);
    }
}

static enum ggml_status ggml_backend_meta_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(cgraph->grads == nullptr);

    ggml_backend_meta_submission_scope submission(meta_descriptor_lane <= 4,
        (size_t(cgraph->n_nodes) + size_t(cgraph->n_leafs)) * (1 + GGML_MAX_SRC));
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) backend->context;

    ggml_backend_meta_plan * p = nullptr;
    if (cgraph->uid != 0) {
        for (int k = 0; k < GGML_META_N_PLANS && p == nullptr; k++) {
            ggml_backend_meta_plan & plan = backend_ctx->plans[k];
            if (plan.uid != cgraph->uid) {
                continue;
            }
            bool valid = true;
            for (const auto & slot : plan.slots) {
                ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) slot.first->context;
                if ((meta_descriptor_lane && meta_descriptor_slot_lane(slot.second) != meta_descriptor_lane) || buf_ctx->stc_owner_uid[slot.second] != cgraph->uid) {
                    valid = false;
                    break;
                }
            }
            if (valid) {
                const uint64_t tick = ++ggml_backend_meta_tick;
                plan.last_use = tick;
                for (const auto & slot : plan.slots) {
                    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) slot.first->context;
                    buf_ctx->stc_compute_index[meta_descriptor_lane] = slot.second;
                    buf_ctx->stc_last_use[slot.second] = tick;
                }
                p = &plan;
            }
        }
    }

    const bool needs_rebuild = p == nullptr;

    if (needs_rebuild) {
        GGML_LOG_DEBUG("%s: uid=%llu plan REBUILD\n", __func__, (unsigned long long) cgraph->uid);
    }

    bool max_nnodes_raised = false;
    if (cgraph->n_nodes > backend_ctx->max_nnodes) {
        for (int k = 0; k < GGML_META_N_PLANS; k++) {
            backend_ctx->plans[k].nodes.resize(n_backends);
            backend_ctx->plans[k].cgraphs.resize(n_backends);
            for (size_t j = 0; j < n_backends; j++) {
                backend_ctx->plans[k].nodes[j].resize(cgraph->n_nodes);
                backend_ctx->plans[k].cgraphs[j].resize(cgraph->n_nodes);
            }
        }
        backend_ctx->max_nnodes = cgraph->n_nodes;
        max_nnodes_raised = true;
        assert(needs_rebuild);
    }

    std::vector<std::vector<void *>> exec_prev;
    std::vector<int32_t>             topo_prev;

    if (needs_rebuild) {

        int i_prev = -1;
        if (cgraph->uid_prev != 0) {
            const uint64_t now_prev = ggml_backend_meta_tick.load();
            for (int i = 0; i < GGML_META_N_PLANS; i++) {
                if (backend_ctx->plans[i].uid == cgraph->uid_prev && backend_ctx->plans[i].full_state == 1 &&
                        now_prev - backend_ctx->plans[i].last_use > GGML_META_RECENT_TICKS) {
                    i_prev = i;
                    break;
                }
            }
        }

        const uint64_t now = ggml_backend_meta_tick.load();
        int k = -1;
        for (int i = 0; i < GGML_META_N_PLANS; i++) {
            if (i != i_prev && backend_ctx->plans[i].uid == cgraph->uid) {
                k = i;
                break;
            }
        }
        if (k < 0) {
            for (int i = 0; i < GGML_META_N_PLANS; i++) {
                if (i != i_prev && backend_ctx->plans[i].uid == 0) {
                    k = i;
                    break;
                }
            }
        }
        if (k < 0) {
            for (int i = 0; i < GGML_META_N_PLANS; i++) {
                if (i == i_prev || now - backend_ctx->plans[i].last_use <= GGML_META_RECENT_TICKS) {
                    continue;
                }
                if (backend_ctx->plans[i].full_state == 1) {
                    continue;
                }
                if (k < 0 || backend_ctx->plans[i].last_use < backend_ctx->plans[k].last_use) {
                    k = i;
                }
            }
        }
        if (k < 0) {
            for (int i = 0; i < GGML_META_N_PLANS; i++) {
                if (i == i_prev || now - backend_ctx->plans[i].last_use <= GGML_META_RECENT_TICKS) {
                    continue;
                }
                if (k < 0 || backend_ctx->plans[i].last_use < backend_ctx->plans[k].last_use) {
                    k = i;
                }
            }
        }
        if (k < 0) {
            for (int i = 0; i < GGML_META_N_PLANS; i++) {
                if (i != i_prev && (k < 0 || backend_ctx->plans[i].last_use < backend_ctx->plans[k].last_use)) {
                    k = i;
                }
            }
        }
        GGML_ASSERT(k >= 0);

        ggml_backend_meta_plan & plan = backend_ctx->plans[k];
        backend_ctx->plan_clear(plan);

        std::set<ggml_backend_buffer_t> used_buffers;
        for (int i = 0; i < cgraph->n_leafs; i++) {
            if (ggml_backend_buffer_is_meta(cgraph->leafs[i]->buffer)) {
                used_buffers.emplace(cgraph->leafs[i]->buffer);
            }
        }
        for (int i = 0; i < cgraph->n_nodes; i++) {
            if (ggml_backend_buffer_is_meta(cgraph->nodes[i]->buffer)) {
                used_buffers.emplace(cgraph->nodes[i]->buffer);
            }
        }
        for (ggml_backend_buffer_t buf : used_buffers) {
            ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buf->context;

            const int s = buf_ctx->stc_compute_index_next[meta_descriptor_lane];
            buf_ctx->stc_compute_index[meta_descriptor_lane]      = s;
            buf_ctx->stc_owner_uid[s]       = cgraph->uid;
            plan.slots.emplace_back(buf, s);

            const bool isolate = ggml_backend_meta_pipeline_mode();
            int n = -1;
            for (int i = 0; i < GGML_META_N_STC; i++) {
                    if (isolate && meta_descriptor_slot_lane(i) != meta_descriptor_lane) { continue; }
                if (i != s && buf_ctx->stc_owner_uid[i] == 0) {
                    n = i;
                    break;
                }
            }
            if (n < 0) {
                for (int i = 0; i < GGML_META_N_STC; i++) {
                    if (isolate && meta_descriptor_slot_lane(i) != meta_descriptor_lane) { continue; }
                    if (i == s || ggml_backend_meta_hot_has(buf_ctx->stc_owner_uid[i])) {
                        continue;
                    }
                    if (now - buf_ctx->stc_last_use[i] <= GGML_META_RECENT_TICKS) {
                        continue;
                    }
                    if (n < 0 || buf_ctx->stc_last_use[i] < buf_ctx->stc_last_use[n]) {
                        n = i;
                    }
                }
            }
            if (n < 0) {
                for (int i = 0; i < GGML_META_N_STC; i++) {
                    if (isolate && meta_descriptor_slot_lane(i) != meta_descriptor_lane) { continue; }
                    if (i == s) {
                        continue;
                    }
                    if (now - buf_ctx->stc_last_use[i] <= GGML_META_RECENT_TICKS) {
                        continue;
                    }
                    if (n < 0 || buf_ctx->stc_last_use[i] < buf_ctx->stc_last_use[n]) {
                        n = i;
                    }
                }
            }
            if (n < 0) {
                for (int i = 0; i < GGML_META_N_STC; i++) {
                    if (isolate && meta_descriptor_slot_lane(i) != meta_descriptor_lane) { continue; }
                    if (i == s) {
                        continue;
                    }
                    if (n < 0 || buf_ctx->stc_last_use[i] < buf_ctx->stc_last_use[n]) {
                        n = i;
                    }
                }
            }
            GGML_ASSERT(n >= 0);

            if (buf_ctx->stc_owner_uid[n] != 0) {
                for (int kk = 0; kk < GGML_META_N_PLANS; kk++) {
                    if (backend_ctx->plans[kk].uid == buf_ctx->stc_owner_uid[n]) {
                        backend_ctx->plan_clear(backend_ctx->plans[kk]);
                    }
                }
            }
            ggml_backend_meta_simple_tensor_container & stc = buf_ctx->stc_compute[n];
            meta_arena_lease lease(stc.writer.get(), "reset", &stc);
            for (ggml_context_ptr & ctx : stc.ctxs) {
                ggml_reset(ctx.get());
            }

            stc.descriptor_pages.clear();
            const size_t n_simple_tensors = stc.simple_tensors.size();
            stc.simple_tensors.clear();
            stc.simple_tensors.reserve(n_simple_tensors);
            buf_ctx->stc_owner_uid[n]       = 0;
            buf_ctx->stc_compute_index_next[meta_descriptor_lane] = n;
        }
        size_t n_subgraphs  = 0;
        size_t max_tmp_size = 0;

        const bool outer_building_plan = meta_building_plan;
        meta_building_plan = true;
        for (size_t j = 0; j < n_backends; j++) {
            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                if (node->view_src != nullptr && node->view_src->op == GGML_OP_NONE && ggml_backend_buffer_is_host(node->view_src->buffer)) {

                    plan.nodes[j][i] = node;
                    continue;
                }

                if (!ggml_backend_buffer_is_meta(node->buffer)) {
                    // [TAG_META_HOST_VIEWS]
                    GGML_ASSERT(ggml_backend_meta_is_host_view(node));

                    plan.nodes[j][i] = node;
                    continue;
                }
                plan.nodes[j][i] = ggml_backend_meta_buffer_simple_tensor(node, j);
                GGML_ASSERT(plan.nodes[j][i]);
            }
        }
        meta_building_plan = outer_building_plan;

        std::vector<ggml_backend_meta_assist_layer> assist_layers;
        std::vector<int> assist_at;
        {
            std::vector<ggml_backend_t> simple_backends(n_backends);
            for (size_t j = 0; j < n_backends; j++) {
                simple_backends[j] = backend_ctx->backend_configs[j].backend;
            }
            ggml_backend_meta_assist_build(cgraph, plan, simple_backends, backend_ctx->device_ordinal,
                backend_ctx->assist_scratch_layout, backend_ctx->assist_workspace_size,
                [&]() {

                    for (auto & plan_other : backend_ctx->plans) {
                        if (&plan_other != &plan && !plan_other.buf_assist.empty()) {
                            backend_ctx->plan_clear(plan_other);
                        }
                    }
                },
                assist_layers, assist_at);
        }

        {
            // For MoE models it may make sense to delay the AllReduce in order to reduce I/O:
            auto get_i_delayed_branch = [&](const int i) -> int {
                int id = i; // i_delayed
                int idr = i; // i_delayed return, last safe return value

                ggml_tensor * node = cgraph->nodes[id];
                int32_t n_used = ggml_node_get_use_count(cgraph, id);

                // Skip MIRRORED nodes that don't consume node
                auto skip_unrelated = [&]() {
                    while (id + 1 < cgraph->n_nodes) {
                        ggml_tensor * next = cgraph->nodes[id+1];
                        if (ggml_backend_meta_get_split_state(next, false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                            break;
                        }
                        bool safe = true;
                        for (int s = 0; s < GGML_MAX_SRC; s++) {
                            if (next->src[s] == nullptr) {
                                continue;
                            }
                            if (next->src[s] == node) {
                                safe = false;
                                break;
                            }
                            if (ggml_backend_meta_get_split_state(next->src[s], false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                                safe = false;
                                break;
                            }
                        }
                        if (!safe) {
                            break;
                        }
                        id++;
                    }
                };

                skip_unrelated();
                if (id + 1 >= cgraph->n_nodes) {
                    return idr;
                }
                {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op == GGML_OP_ADD_ID && next->src[0] == node &&
                            ggml_backend_meta_get_split_state(next->src[1], false).axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL &&
                            ggml_backend_meta_get_split_state(next->src[2], false).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                        node = next;
                        id++;
                        idr = id;
                        n_used = ggml_node_get_use_count(cgraph, id);
                    }
                }
                // Chain of MULs with MIRRORED src[1]
                while (true) {
                    skip_unrelated();
                    if (id + 1 >= cgraph->n_nodes) {
                        return idr;
                    }
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op == GGML_OP_MUL && next->src[0] == node &&
                            ggml_backend_meta_get_split_state(next->src[1], false).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                        node = next;
                        id++;
                        idr = id;
                        n_used = ggml_node_get_use_count(cgraph, id);
                    } else {
                        break;
                    }
                }

                if (n_used != node->ne[1] || id + 2*n_used-1 >= cgraph->n_nodes) {
                    return idr;
                }
                for (int32_t k = 0; k < n_used; k++) {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op != GGML_OP_VIEW || next->view_src != node || next->view_offs != k*node->nb[1] ||
                            next->ne[0] != node->ne[0] || next->ne[1] != node->ne[2] || next->nb[1] != node->nb[2] ||
                            ggml_node_get_use_count(cgraph, id+1) != 1) {
                        return idr;
                    }
                    id++;
                }
                {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op != GGML_OP_ADD || next->src[0] != cgraph->nodes[id - (n_used-1)] ||
                            next->src[1] != cgraph->nodes[id - (n_used-2)] || ggml_node_get_use_count(cgraph, id+1) != 1) {
                        return idr;
                    }
                    id++;
                }
                for (int32_t k = 0; k < n_used - 2; k++) {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op != GGML_OP_ADD || next->src[0] != cgraph->nodes[id] ||
                            next->src[1] != cgraph->nodes[id - (n_used-2)] || ggml_node_get_use_count(cgraph, id+1) != 1) {
                        return idr;
                    }
                    id++;
                }
                idr = id;
                return idr;
            };

            // AllReduce(a) + AllReduce(b) == AllReduce(a + b) for independent partial branches.
            auto get_i_delayed = [&](const int i) -> int {
                const int i_delayed = get_i_delayed_branch(i);
                ggml_tensor * node = cgraph->nodes[i_delayed];

                if (ggml_node_get_use_count(cgraph, i_delayed) != 1) {
                    return i_delayed;
                }

                for (int id = i_delayed + 1; id < cgraph->n_nodes; id++) {
                    ggml_tensor * next = cgraph->nodes[id];
                    if (next->view_src == node) {
                        return i_delayed;
                    }
                    for (int s = 0; s < GGML_MAX_SRC; s++) {
                        if (next->src[s] == node) {
                            return i_delayed;
                        }
                    }

                    if (next->view_src != nullptr && next->view_src->op == GGML_OP_NONE && ggml_backend_buffer_is_host(next->view_src->buffer)) {
                        continue;
                    }
                    if (ggml_backend_meta_node_topk_collective(next) || ggml_backend_meta_node_getrows_collective(next) ||
                            ggml_backend_meta_node_pad_uneven(next) ||
                            (backend_ctx->qsa_allgather_available && ggml_backend_meta_node_qsa_select_collective(next)) ||
                            next->op == GGML_OP_SEQ_SCATTER || next->op == GGML_OP_SEQ_GATHER) {

                        return i_delayed;
                    }
                    if (ggml_backend_meta_get_split_state(next, false).axis != GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
                        continue;
                    }

                    const int i_other = id;
                    const int i_other_delayed = get_i_delayed_branch(i_other);
                    ggml_tensor * other = cgraph->nodes[i_other_delayed];
                    if (ggml_node_get_use_count(cgraph, i_other_delayed) != 1 || i_other_delayed + 1 >= cgraph->n_nodes) {
                        return i_delayed;
                    }

                    ggml_tensor * sum = cgraph->nodes[i_other_delayed + 1];
                    if (sum->op != GGML_OP_ADD ||
                            !ggml_are_same_shape(node, other) || node->type != other->type || sum->type != node->type ||
                            !((sum->src[0] == node && sum->src[1] == other) ||
                              (sum->src[0] == other && sum->src[1] == node)) ||
                            ggml_backend_meta_get_split_state(sum, false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                        return i_delayed;
                    }

                    for (size_t j = 0; j < n_backends; j++) {
                        const bool compute       = plan.nodes[j][i]->flags       & GGML_TENSOR_FLAG_COMPUTE;
                        const bool compute_other = plan.nodes[j][i_other]->flags & GGML_TENSOR_FLAG_COMPUTE;
                        if (compute != compute_other) {
                            return i_delayed;
                        }
                    }
                    return i_other_delayed + 1;
                }
                return i_delayed;
            };

            auto get_i_seq_scatter = [&](const int i_d, int & i_src) -> int {
                i_src = -1;
                if (n_backends < 2 || ggml_node_get_use_count(cgraph, i_d) != 1 ||
                        (cgraph->nodes[i_d]->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                    return -1;
                }
                std::vector<const ggml_tensor *> chain = {cgraph->nodes[i_d]};
                int i_end = i_d;
                for (int id = i_d + 1; id < cgraph->n_nodes; id++) {
                    ggml_tensor * next = cgraph->nodes[id];
                    ggml_tensor * end  = cgraph->nodes[i_end];
                    if (next->src[0] == end) {
                        if (next->op == GGML_OP_SEQ_SCATTER) {
                            if (!ggml_backend_meta_node_seq_scatter_split(next)) {
                                return -1;
                            }
                            i_src = i_end;
                            return id;
                        }
                        if (ggml_backend_meta_node_noop_view(next, end) && ggml_node_get_use_count(cgraph, id) == 1 &&
                                (next->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                            chain.push_back(next);
                            i_end = id;
                            continue;
                        }
                        return -1;
                    }
                    if (next->view_src != nullptr && next->view_src->op == GGML_OP_NONE && ggml_backend_buffer_is_host(next->view_src->buffer)) {
                        continue;
                    }
                    if (assist_at[id] >= 0 || next->op == GGML_OP_SEQ_SCATTER || ggml_backend_meta_node_seq_gather(next) ||
                            ggml_backend_meta_node_topk_collective(next) || ggml_backend_meta_node_getrows_collective(next) ||
                            ggml_backend_meta_node_pad_uneven(next) || ggml_backend_meta_node_qsa_select_collective(next) ||
                            ggml_backend_meta_get_split_state(next, false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                        return -1;
                    }
                    for (int s = 0; s < GGML_MAX_SRC; s++) {
                        const ggml_tensor * src = next->src[s];
                        if (src == nullptr) {
                            continue;
                        }
                        if (std::find(chain.begin(), chain.end(), src) != chain.end() ||
                                ggml_backend_meta_get_split_state(src, false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                            return -1;
                        }
                    }
                }
                return -1;
            };

            std::vector<int> ffn_end(cgraph->n_nodes, -1);
            std::vector<bool> ffn_local(cgraph->n_nodes, false);
            for (int s = 0; s < cgraph->n_nodes; ++s) {
                auto * shared = cgraph->nodes[s];
                if (strncmp(shared->name, "ffn_shexp-", 10) != 0 || shared->type != GGML_TYPE_F32 ||
                    (shared->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, s) != 1 ||
                    ggml_backend_meta_get_split_state(shared, false).axis != GGML_BACKEND_SPLIT_AXIS_PARTIAL) continue;
                for (int r = s+1; r+3 < cgraph->n_nodes; ++r) {
                    auto * root = cgraph->nodes[r];
                    if (ggml_backend_meta_get_split_state(root, false).axis != GGML_BACKEND_SPLIT_AXIS_PARTIAL) continue;
                    int e = get_i_delayed_branch(r);
                    if (e+3 >= cgraph->n_nodes) break;
                    auto * routed = cgraph->nodes[e]; auto * sig = cgraph->nodes[e+1];
                    auto * mul = cgraph->nodes[e+2]; auto * sum = cgraph->nodes[e+3];
                    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
                        mul->op != GGML_OP_MUL || mul->src[0] != shared || mul->src[1] != sig ||
                        sum->op != GGML_OP_ADD || sum->src[0] != routed || sum->src[1] != mul) continue;
                    bool valid = ggml_are_same_shape(shared, routed) && routed->type == GGML_TYPE_F32 &&
                        ggml_backend_meta_get_split_state(sig, false).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                        ggml_node_get_use_count(cgraph, e) == 1 && ggml_node_get_use_count(cgraph, e+2) == 1 &&
                        !((routed->flags | mul->flags) & GGML_TENSOR_FLAG_OUTPUT);
                    for (int k = r; k <= e+3; ++k) valid &= assist_at[k] < 0;
                    for (size_t rank = 0; rank < n_backends; ++rank) {
                        valid &= (plan.nodes[rank][s]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                                 (plan.nodes[rank][r]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
                    }
                    if (valid) { ffn_local[s] = true; ffn_end[r] = e+3; }
                    break;
                }
            }
            int i_start = 0;
            plan.collects.clear();

            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                if (node->view_src != nullptr && node->view_src->op == GGML_OP_NONE && ggml_backend_buffer_is_host(node->view_src->buffer)) {
                    continue;
                }
                const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(node,   false);
                if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
                    max_tmp_size = std::max(max_tmp_size, ggml_nbytes(node));
                }
                int collect_kind = GGML_BACKEND_META_COLLECT_ALLREDUCE;
                if (ggml_backend_meta_node_topk_collective(node)) {
                    collect_kind = GGML_BACKEND_META_COLLECT_TOPK;
                } else if (ggml_backend_meta_node_getrows_collective(node)) {
                    collect_kind = GGML_BACKEND_META_COLLECT_GETROWS;
                } else if (ggml_backend_meta_node_pad_uneven(node)) {
                    collect_kind = GGML_BACKEND_META_COLLECT_PAD;
                } else if (backend_ctx->qsa_allgather_available && ggml_backend_meta_node_qsa_select_collective(node)) {
                    collect_kind = GGML_BACKEND_META_COLLECT_QSA_SELECT;
                } else if (ggml_backend_meta_node_seq_gather(node)) {
                    collect_kind = GGML_BACKEND_META_COLLECT_ALL_GATHER;
                }

                const int i_assist = assist_at[i];
                if (i_assist >= 0) {
                    collect_kind = GGML_BACKEND_META_COLLECT_ASSIST;
                }

                if ((collect_kind == GGML_BACKEND_META_COLLECT_ALL_GATHER) && !plan.collects.empty() &&
                        plan.collects.back().kind == GGML_BACKEND_META_COLLECT_ALL_GATHER &&
                        ggml_get_op_params_i32(node, 0) == plan.collects.back().axis) {
                    const int i_prev = plan.collects.back().i_node;
                    int i_src_extra = -1;
                    for (int ii = 0; ii < i; ii++) {
                        if (cgraph->nodes[ii] == node->src[0]) {
                            i_src_extra = ii;
                            break;
                        }
                    }
                    if (i_src_extra >= 0 && i_src_extra < i_prev && i_prev == i - 1) {

                        GGML_ASSERT(plan.collects.back().i_gather >= 0);
                        GGML_ASSERT(i != plan.collects.back().i_gather);
                        for (const auto & merged : plan.collects.back().ag_extra) {

                            GGML_ASSERT(merged.i_node != i);
                        }
                        plan.collects.back().ag_extra.push_back({ i, i_src_extra });
                        plan.collects.back().i_node = i;
                        i_start = i + 1;
                        continue;
                    }

                    if (i - i_prev <= 8) {
                        std::string between;
                        for (int ii = i_prev + 1; ii < i && ii <= i_prev + 4; ii++) {
                            between += std::string(" ") + cgraph->nodes[ii]->name +
                                       "[" + ggml_op_name(cgraph->nodes[ii]->op) + "]";
                        }
                        GGML_LOG_WARN("%s: all-gather %s is %d node(s) after the boundary at %s, between:%s "
                                      "-> keeping a separate collective (one extra barrier pair, still correct)\n",
                                __func__, node->name, i - i_prev, cgraph->nodes[i_prev]->name, between.c_str());
                    }
                }

                const bool new_subgraph = i + 1 == cgraph->n_nodes || split_state.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL ||
                                          collect_kind != GGML_BACKEND_META_COLLECT_ALLREDUCE;
                if (!new_subgraph) {
                    continue;
                }

                if (ffn_local[i]) {
                    GGML_ASSERT(collect_kind == GGML_BACKEND_META_COLLECT_ALLREDUCE);
                    continue;
                }
                int i_delayed = ffn_end[i] >= 0 ? ffn_end[i] :
                        (collect_kind == GGML_BACKEND_META_COLLECT_ALLREDUCE ? get_i_delayed(i) : i);
                int i_reduce  = i_delayed;
                int i_first   = -1;
                std::vector<ggml_tensor *> reduce_first;

                if (collect_kind == GGML_BACKEND_META_COLLECT_ALLREDUCE && i_delayed == i &&
                        ggml_backend_meta_exact_allreduce() && backend_ctx->ar_pair_can != nullptr &&
                        backend_ctx->launchers->ar_pair_rank != nullptr && n_backends >= 2 && n_backends <= 4 &&
                        strncmp(node->name, "ffn_shexp-", sizeof("ffn_shexp-") - 1) == 0 &&
                        !(node->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(cgraph, i) == 1) {
                    for (int j = i + 1; j + 3 < cgraph->n_nodes; ++j) {
                        ggml_tensor * next = cgraph->nodes[j];
                        if (assist_at[j] >= 0 || next->view_src == node ||
                                next->op == GGML_OP_SEQ_SCATTER || next->op == GGML_OP_SEQ_GATHER ||
                                ggml_backend_meta_node_topk_collective(next) || ggml_backend_meta_node_getrows_collective(next) ||
                                ggml_backend_meta_node_pad_uneven(next) || ggml_backend_meta_node_qsa_select_collective(next) ||
                                std::find(next->src, next->src + GGML_MAX_SRC, node) != next->src + GGML_MAX_SRC) {
                            break;
                        }
                        if (ggml_backend_meta_get_split_state(next, false).axis != GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
                            continue;
                        }
                        const int end = get_i_delayed(j);
                        if (end + 3 >= cgraph->n_nodes || (end != j &&
                                strncmp(cgraph->nodes[end]->name, "ffn_moe_out-", sizeof("ffn_moe_out-") - 1) != 0)) {
                            break;
                        }
                        ggml_tensor * routed = cgraph->nodes[end];
                        ggml_tensor * sig = cgraph->nodes[end + 1];
                        ggml_tensor * mul = cgraph->nodes[end + 2];
                        ggml_tensor * add = cgraph->nodes[end + 3];
                        if (strncmp(routed->name, "ffn_moe_out-", sizeof("ffn_moe_out-") - 1) != 0 ||
                                sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
                                mul->op != GGML_OP_MUL || mul->src[0] != node || mul->src[1] != sig ||
                                add->op != GGML_OP_ADD || add->src[0] != routed || add->src[1] != mul) {
                            break;
                        }
                        std::vector<ggml_tensor *> a(n_backends), b(n_backends);
                        bool independent = true;
                        for (int k = j + 1; k <= end; ++k) {
                            auto * current = cgraph->nodes[k];
                            independent &= assist_at[k] < 0 && current->view_src != node &&
                                std::find(current->src, current->src + GGML_MAX_SRC, node) == current->src + GGML_MAX_SRC;
                        }
                        for (size_t rank = 0; rank < n_backends; ++rank) {
                            a[rank] = plan.nodes[rank][i];
                            b[rank] = plan.nodes[rank][end];
                            independent &= (plan.nodes[rank][j]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
                        }
                        if (independent && backend_ctx->ar_pair_can(backend_ctx->comm_ctx, a.data(), b.data())) {
                            i_first = i;
                            i = j;
                            i_reduce = i_delayed = end;
                            reduce_first = std::move(a);
                        }
                        break;
                    }
                }
                if (collect_kind == GGML_BACKEND_META_COLLECT_ALLREDUCE && i_first < 0 && ffn_end[i] < 0) {
                    int i_src = -1;
                    const int i_scatter = get_i_seq_scatter(i_delayed, i_src);
                    if (i_scatter >= 0) {
                        i_reduce     = i_src;
                        i_delayed    = i_scatter;
                        collect_kind = GGML_BACKEND_META_COLLECT_REDUCE_SCATTER;
                    }
                }

                // If we can delay the AllReduce we need to consider the interaction with zero-sized tensor slices.
                // A backend with such a slice would normally have valid data after participating in the AllReduce with a node that has
                //     its compute flag disabled and thus gets its data zeroed out.
                // If the AllReduce is delayed then the nodes until that point also need to have their compute flag disabled.

                if (i_delayed > i) {
                    const int i_stop = collect_kind == GGML_BACKEND_META_COLLECT_REDUCE_SCATTER ? i_delayed - 1 : i_delayed;
                    for (size_t j = 0; j < n_backends; j++) {
                        if ((plan.nodes[j][i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                            for (int ii = i + 1; ii <= i_stop; ii++) {
                                plan.nodes[j][ii]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
                            }
                        }
                    }
                }

                i = i_delayed;

                for (size_t j = 0; j < n_backends; j++) {
                    plan.cgraphs[j][n_subgraphs].offset = i_start;
                }
                plan.collects.emplace_back();
                plan.collects.back().kind     = collect_kind;
                plan.collects.back().i_node   = i;
                plan.collects.back().i_delayed = i_reduce;
                if (i_first >= 0) {
                    GGML_ASSERT(i_start <= i_first && i_first < i && reduce_first.size() == n_backends);
                    plan.collects.back().reduce_first = std::move(reduce_first);
                }
                if (collect_kind == GGML_BACKEND_META_COLLECT_REDUCE_SCATTER || collect_kind == GGML_BACKEND_META_COLLECT_ALL_GATHER) {
                    plan.collects.back().axis = ggml_get_op_params_i32(cgraph->nodes[i], 0);
                }
                if (collect_kind == GGML_BACKEND_META_COLLECT_ALL_GATHER) {

                    plan.collects.back().i_gather = i;
                }
                if (i_assist >= 0) {
                    plan.collects.back().assist = std::move(assist_layers[i_assist].desc);
                }
                n_subgraphs++;
                i_start = i + 1;
            }
            GGML_ASSERT(i_start == cgraph->n_nodes);
        }

        plan.n_subgraphs = n_subgraphs;

        {

            size_t n_ag_extra = 0;
            for (const auto & collect : plan.collects) {
                n_ag_extra += collect.ag_extra.size();
            }
            if (n_ag_extra > 0) {
                GGML_LOG_INFO("%s: %zu extra all-gathers merged into the %zu collect boundaries of the plan\n",
                        __func__, n_ag_extra, plan.collects.size());
            }
        }

        backend_ctx->max_tmp_size = std::max(backend_ctx->max_tmp_size, max_tmp_size);

        if (max_nnodes_raised || n_subgraphs > backend_ctx->max_subgraphs) {

            for (auto & plan_other : backend_ctx->plans) {
                if (&plan_other != &plan) {
                    backend_ctx->plan_clear(plan_other);
                }
            }

            size_t n_subgraphs_reserve = n_subgraphs;
            if (backend_ctx->assist_set != nullptr) {
                for (int i = 0; i < cgraph->n_nodes; i++) {
                    const ggml_tensor * node = cgraph->nodes[i];

                    if (node->op == GGML_OP_FLASH_ATTN_EXT) {
                        n_subgraphs_reserve += 2;
                    }
                }
            }
            backend_ctx->max_subgraphs = std::max(backend_ctx->max_subgraphs, n_subgraphs_reserve);
            const size_t n_nodes_per_device = 3 * backend_ctx->n_reduce_steps; // tmp + ADD (+zeroing) graph per step and device
            const size_t n_cgraphs_per_device = 2 * backend_ctx->n_reduce_steps; // ADD ( + zeroing) graph per step and device
            const size_t mem_per_device_graphs_aux = n_cgraphs_per_device*backend_ctx->max_subgraphs*ggml_graph_overhead_custom(1, cgraph->grads);
            const size_t mem_per_device_nodes_aux = n_nodes_per_device*backend_ctx->max_subgraphs*ggml_tensor_overhead();
            const ggml_init_params params = {
                  n_backends * (mem_per_device_graphs_aux + mem_per_device_nodes_aux),
                  nullptr,
                  true,
            };
            backend_ctx->ctx.reset(ggml_init(params));
            backend_ctx->cgraphs_aux.resize(n_backends*n_cgraphs_per_device*backend_ctx->max_subgraphs);
            for (size_t k = 0; k < backend_ctx->cgraphs_aux.size(); k++) {
                backend_ctx->cgraphs_aux[k] = ggml_new_graph_custom(backend_ctx->ctx.get(), 1, cgraph->grads);
            }
            backend_ctx->nodes_aux.resize(n_backends*n_nodes_per_device*backend_ctx->max_subgraphs);
            for (size_t k = 0; k < backend_ctx->nodes_aux.size(); k++) {
                backend_ctx->nodes_aux[k] = ggml_new_tensor_1d(backend_ctx->ctx.get(), GGML_TYPE_F32, 1);
            }
        }

        plan.uid = cgraph->uid;
        plan.prefill_sized = backend_ctx->graph_prefill_sized != nullptr && backend_ctx->graph_prefill_sized(cgraph);

        {
            size_t mem_graphs = 0;
            for (size_t j = 0; j < n_backends; j++) {
                for (size_t i_graph = 0; i_graph < n_subgraphs; i_graph++) {
                    const size_t i_node_start = plan.cgraphs[j][i_graph].offset;
                    const size_t i_node_stop = i_graph + 1 < n_subgraphs ? plan.cgraphs[j][i_graph + 1].offset : cgraph->n_nodes;
                    mem_graphs += ggml_graph_overhead_custom(std::max<size_t>(i_node_stop - i_node_start, 1),   false);
                }
            }
            const ggml_init_params params = {
                  mem_graphs,
                  nullptr,
                  true,
            };
            plan.ctx_graphs.reset(ggml_init(params));
        }

        for (size_t j = 0; j < n_backends; j++) {
            for (size_t i_graph = 0; i_graph < n_subgraphs; i_graph++) {
                const size_t i_node_start = plan.cgraphs[j][i_graph].offset;
                const size_t i_node_stop = i_graph + 1 < n_subgraphs ? plan.cgraphs[j][i_graph + 1].offset : cgraph->n_nodes;
                plan.cgraphs[j][i_graph].cgraph_main = ggml_new_graph_custom(plan.ctx_graphs.get(),
                    std::max<size_t>(i_node_stop - i_node_start, 1),   false);
                ggml_cgraph * cgraph_ij = plan.cgraphs[j][i_graph].cgraph_main;
                size_t n_nodes_ij = i_node_stop - i_node_start;
                const int kind_ij = plan.collects[i_graph].kind;
                if (kind_ij != GGML_BACKEND_META_COLLECT_ALLREDUCE && kind_ij != GGML_BACKEND_META_COLLECT_ASSIST) {

                    GGML_ASSERT(plan.collects[i_graph].i_node == (int) i_node_stop - 1);

                    const size_t n_realized = 1 + plan.collects[i_graph].ag_extra.size();
                    GGML_ASSERT(n_nodes_ij >= n_realized);
                    n_nodes_ij -= n_realized;

                    if (j == 0 && kind_ij == GGML_BACKEND_META_COLLECT_ALL_GATHER) {
                        std::set<int> realized;
                        realized.insert(plan.collects[i_graph].i_gather);
                        for (const auto & extra : plan.collects[i_graph].ag_extra) {
                            if (!realized.insert(extra.i_node).second) {
                                GGML_ABORT("%s: all-gather %s is issued twice on the boundary at %s while another "
                                           "gather of the same boundary is not issued at all - the boundary would "
                                           "compute wrong numbers\n", __func__,
                                        cgraph->nodes[extra.i_node]->name,
                                        cgraph->nodes[i_node_stop - 1]->name);
                            }
                        }
                        size_t n_gathers = 0;
                        for (size_t i_node = i_node_start; i_node < i_node_stop; i_node++) {
                            if (!ggml_backend_meta_node_seq_gather(cgraph->nodes[i_node])) {
                                continue;
                            }
                            n_gathers++;
                            if (realized.count((int) i_node) == 0) {
                                GGML_ABORT("%s: all-gather %s of the boundary at %s is dropped from the "
                                           "per-device graph but never issued by the collective (%zu of %zu "
                                           "gathers realized) - the boundary would compute wrong numbers\n",
                                        __func__, cgraph->nodes[i_node]->name,
                                        cgraph->nodes[i_node_stop - 1]->name, realized.size(), n_gathers);
                            }
                        }
                        GGML_ASSERT(n_gathers == realized.size());

                        for (size_t i_node = i_node_stop - n_realized; i_node < i_node_stop; i_node++) {
                            if (!ggml_backend_meta_node_seq_gather(cgraph->nodes[i_node])) {
                                GGML_ABORT("%s: the %zu nodes dropped from the boundary at %s are not all "
                                           "all-gathers (%s[%s] is not one) - the boundary would compute "
                                           "wrong numbers\n", __func__, n_realized,
                                        cgraph->nodes[i_node_stop - 1]->name, cgraph->nodes[i_node]->name,
                                        ggml_op_name(cgraph->nodes[i_node]->op));
                            }
                        }
                    }
                }
                cgraph_ij->n_nodes = n_nodes_ij;
                ggml_hash_set_reset(&cgraph_ij->visited_hash_set);
                for (size_t i_node = i_node_start; i_node < i_node_start + n_nodes_ij; i_node++) {
                    ggml_tensor * node_ij = plan.nodes[j][i_node];
                    cgraph_ij->nodes[i_node - i_node_start] = node_ij;
                    const size_t hash_pos_orig = ggml_hash_find(&cgraph->visited_hash_set, cgraph->nodes[i_node]);
                    const size_t hash_pos_ij = ggml_hash_insert(&cgraph_ij->visited_hash_set, node_ij);
                    cgraph_ij->use_counts[hash_pos_ij] = cgraph->use_counts[hash_pos_orig];
                }
                cgraph_ij->uid = ggml_graph_next_uid();
            }
        }

        bool any_collective = false;
        for (const auto & collect : plan.collects) {
            any_collective = any_collective || collect.kind != GGML_BACKEND_META_COLLECT_ALLREDUCE;
        }
        plan.ctx_collect.clear();
        plan.ctx_collect.resize(n_backends);
        plan.buf_collect.resize(n_backends);
        if (any_collective) {
            const size_t collect_mem_size = plan.collects.size() *
                (64*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(64,   false));
            for (size_t j = 0; j < n_backends; j++) {
                const ggml_init_params params = {
                      collect_mem_size,
                      nullptr,
                      true,
                };
                plan.ctx_collect[j].reset(ggml_init(params));
            }
        }

        std::vector<ggml_tensor *> qsa_rows(n_backends, nullptr);
        for (auto & collect : plan.collects) {
            collect.local.resize(n_backends);
            collect.merge.resize(n_backends);
            collect.reduce.resize(n_backends, nullptr);
            if (collect.kind == GGML_BACKEND_META_COLLECT_ALLREDUCE) {
                for (size_t j = 0; j < n_backends; j++) {
                    collect.reduce[j] = plan.nodes[j][collect.i_node];
                }
                continue;
            }
            if (collect.kind == GGML_BACKEND_META_COLLECT_ASSIST) {

                continue;
            }
            if (collect.kind == GGML_BACKEND_META_COLLECT_REDUCE_SCATTER || collect.kind == GGML_BACKEND_META_COLLECT_ALL_GATHER) {

                const int i_out = collect.kind == GGML_BACKEND_META_COLLECT_ALL_GATHER ?
                        collect.i_gather : collect.i_node;
                GGML_ASSERT(i_out >= 0 && i_out <= collect.i_node);
                ggml_tensor * node_out = cgraph->nodes[i_out];
                ggml_tensor * node_in  = collect.kind == GGML_BACKEND_META_COLLECT_REDUCE_SCATTER ?
                    cgraph->nodes[collect.i_delayed] : node_out->src[0];
                int i_in = collect.kind == GGML_BACKEND_META_COLLECT_ALL_GATHER ? i_out : collect.i_delayed;
                if (node_in != node_out) {
                    i_in = -1;
                    for (int i = 0; i < cgraph->n_nodes; i++) {
                        if (cgraph->nodes[i] == node_in) {
                            i_in = i;
                            break;
                        }
                    }
                    GGML_ASSERT(i_in >= 0);
                    GGML_ASSERT(i_in < i_out);
                }
                const int64_t n_tokens = node_in->ne[collect.axis];
                collect.reduce_out.resize(n_backends);
                collect.off.resize(n_backends);
                for (size_t j = 0; j < n_backends; j++) {
                    collect.reduce     [j] = plan.nodes[j][i_in];
                    collect.reduce_out[j] = plan.nodes[j][i_out];
                    int64_t t0 = 0, nj = 0;
                    ggml_seq_token_share(n_tokens, (int64_t) n_backends, (int64_t) j, &t0, &nj);
                    collect.off[j] = t0;
                }
                if (collect.kind == GGML_BACKEND_META_COLLECT_ALL_GATHER) {

                    collect.ag_src2.assign(collect.n_ag()*n_backends, nullptr);
                    collect.ag_dst2.assign(collect.n_ag()*n_backends, nullptr);
                    collect.ag_off2.assign(collect.n_ag()*n_backends, 0);
                    for (size_t j = 0; j < n_backends; j++) {
                        collect.ag_src2[j] = collect.reduce     [j];
                        collect.ag_dst2[j] = collect.reduce_out [j];
                        collect.ag_off2[j] = collect.off        [j];
                    }
                    for (size_t g = 1; g < collect.n_ag(); g++) {
                        const auto & extra = collect.ag_extra[g - 1];
                        GGML_ASSERT(extra.i_src >= 0 && extra.i_src < extra.i_node && extra.i_node <= collect.i_node);
                        GGML_ASSERT(cgraph->nodes[extra.i_node]->op == GGML_OP_SEQ_GATHER);
                        GGML_ASSERT(cgraph->nodes[extra.i_src]->ne[collect.axis] == n_tokens);
                        for (size_t j = 0; j < n_backends; j++) {
                            collect.ag_src2[g*n_backends + j] = plan.nodes[j][extra.i_src];
                            collect.ag_dst2[g*n_backends + j] = plan.nodes[j][extra.i_node];
                            collect.ag_off2[g*n_backends + j] = collect.off[j];
                        }
                    }
                }
                continue;
            }
            if (collect.kind == GGML_BACKEND_META_COLLECT_PAD) {

                for (size_t j = 0; j < n_backends; j++) {
                    ggml_context * ctx_j = plan.ctx_collect[j].get();
                    ggml_tensor  * node_j = plan.nodes[j][collect.i_node];
                    ggml_backend_meta_build_pad_local(ctx_j, node_j, collect.local[j]);
                }
                continue;
            }
            if (collect.kind == GGML_BACKEND_META_COLLECT_QSA_SELECT) {
                ggml_tensor * node = cgraph->nodes[collect.i_node];
                collect.ag_src.resize(n_backends, nullptr);
                for (size_t j = 0; j < n_backends; j++) {
                    ggml_context * ctx_j  = plan.ctx_collect[j].get();
                    ggml_tensor  * node_j = plan.nodes[j][collect.i_node];
                    int64_t t0, T_j;
                    ggml_backend_meta_qsa_select_slice(node->ne[1], j, n_backends, t0, T_j);
                    GGML_ASSERT(T_j > 0);

                    if (qsa_rows[j] == nullptr) {
                        qsa_rows[j] = ggml_new_tensor_2d(ctx_j, GGML_TYPE_I32, node->ne[0], T_j);
                    }
                    GGML_ASSERT(qsa_rows[j]->ne[0] == node->ne[0] && qsa_rows[j]->ne[1] == T_j);

                    ggml_tensor * full_j = ggml_new_tensor_2d(ctx_j, GGML_TYPE_I32, node->ne[0], node->ne[1]);
                    collect.local[j].binds.push_back({full_j, node_j, 0});
                    collect.ag_src[j] = qsa_rows[j];
                    collect.reduce[j] = full_j;
                    ggml_backend_meta_build_qsa_select_local(ctx_j, node_j, qsa_rows[j], j, n_backends, collect.local[j]);
                }
                continue;
            }
            ggml_tensor * node = cgraph->nodes[collect.i_node];
            ggml_backend_meta_collect_plan collect_plan = {};
            collect_plan.k       = collect.kind == GGML_BACKEND_META_COLLECT_TOPK ? node->ne[0] : 0;
            collect_plan.n_cols  = ggml_nrows(node);
            collect_plan.n_slots = (int64_t) n_backends * collect_plan.k;

            const ggml_backend_meta_split_state src_ss = ggml_backend_meta_get_split_state(node->src[0],   true);

            GGML_ASSERT(src_ss.n_segments == 1 && src_ss.nr[0] == 1);
            GGML_ASSERT(node->src[0]->ne[src_ss.axis] < 0xFFFFFF);

            for (size_t j = 0; j < n_backends; j++) {
                ggml_context * ctx_j = plan.ctx_collect[j].get();
                ggml_tensor  * node_j = plan.nodes[j][collect.i_node];
                collect_plan.n_rows = src_ss.ne[j];
                collect_plan.row0   = 0;
                for (size_t jj = 0; jj < j; jj++) {
                    collect_plan.row0 += src_ss.ne[jj];
                }
                if (collect.kind == GGML_BACKEND_META_COLLECT_TOPK) {
                    ggml_tensor * cand = ggml_new_tensor_3d(ctx_j, GGML_TYPE_F32, collect_plan.n_slots, collect_plan.n_cols, 2);

                    cand->flags |= GGML_TENSOR_FLAG_COMPUTE;
                    collect.reduce[j] = cand;
                    ggml_backend_meta_build_topk_local(ctx_j, collect_plan, node_j->src[0], cand, (int64_t) j, collect.local[j]);
                    ggml_backend_meta_build_topk_merge(ctx_j, collect_plan, cand, node_j, collect.merge[j]);
                } else {
                    ggml_backend_meta_build_getrows_local(ctx_j, collect_plan, node_j->src[0], node_j->src[1], node_j, collect.local[j]);
                    collect.reduce[j] = node_j;
                }
            }
        }

        for (size_t j = 0; j < n_backends; j++) {
            if (plan.ctx_collect[j] == nullptr) {
                continue;
            }
            ggml_backend_t simple_backend = backend_ctx->backend_configs[j].backend;
            ggml_context * ctx_j = plan.ctx_collect[j].get();

            std::set<ggml_tensor *> bound;
            std::vector<ggml_backend_meta_aux_graph *> aux_graphs;
            for (auto & collect : plan.collects) {
                for (ggml_backend_meta_aux_graph * aux : { &collect.local[j], &collect.merge[j] }) {
                    if (aux->graph == nullptr) {
                        continue;
                    }
                    aux_graphs.push_back(aux);
                    for (const auto & b : aux->binds) {
                        bound.insert(b.tensor);
                    }
                }
            }

            ggml_backend_buffer_type_t scratch_buft = ggml_backend_get_default_buffer_type(simple_backend);
            std::map<const ggml_tensor *, size_t> room;
            for (ggml_backend_meta_aux_graph * aux : aux_graphs) {
                for (const auto & b : aux->binds) {
                    size_t & r = room[b.dst];
                    r = std::max(r, b.offset + ggml_backend_buft_get_alloc_size(scratch_buft, b.tensor));
                }
            }
            auto scratch_size = [&](const ggml_tensor * t) {
                auto it = room.find(t);
                return std::max(ggml_nbytes(t), it == room.end() ? 0 : it->second);
            };

            size_t needed  = 0;
            size_t n_alloc = 0;
            for (ggml_tensor * t = ggml_get_first_tensor(ctx_j); t != nullptr; t = ggml_get_next_tensor(ctx_j, t)) {
                if (t->buffer == nullptr && t->view_src == nullptr && bound.count(t) == 0) {
                    needed = (needed + 15) & ~size_t(15);
                    needed += scratch_size(t);
                    n_alloc++;
                }
            }

            if (n_alloc > 0 && (!plan.buf_collect[j] || ggml_backend_buffer_get_size(plan.buf_collect[j].get()) < needed)) {
                plan.buf_collect[j] = backend_ctx->collect_scratch_take(j, simple_backend, std::max<size_t>(needed, 16));
            }

            size_t offset = 0;
            for (ggml_tensor * t = ggml_get_first_tensor(ctx_j); t != nullptr; t = ggml_get_next_tensor(ctx_j, t)) {
                if (t->buffer != nullptr || t->view_src != nullptr || bound.count(t) != 0) {
                    continue;
                }
                offset = (offset + 15) & ~size_t(15);
                ggml_backend_tensor_alloc(plan.buf_collect[j].get(), t, (char *) ggml_backend_buffer_get_base(plan.buf_collect[j].get()) + offset);
                offset += scratch_size(t);
            }
            for (ggml_backend_meta_aux_graph * aux : aux_graphs) {
                for (const auto & b : aux->binds) {
                    ggml_backend_tensor_alloc(b.dst->buffer, b.tensor, (char *) b.dst->data + b.offset);
                }
            }
            for (ggml_tensor * t = ggml_get_first_tensor(ctx_j); t != nullptr; t = ggml_get_next_tensor(ctx_j, t)) {
                if (t->buffer == nullptr) {
                    GGML_ASSERT(t->view_src != nullptr);
                    ggml_backend_view_init(t);
                }
            }
        }

        plan.topo = ggml_backend_meta_plan_topology(plan, n_backends);
        if (i_prev >= 0 && backend_ctx->plans[i_prev].topo == plan.topo) {
            exec_prev = backend_ctx->plan_retire(backend_ctx->plans[i_prev], topo_prev);
            GGML_ASSERT(topo_prev == plan.topo);
            plan.exec_prev = std::move(exec_prev);
            exec_prev.clear();
        }

        const uint64_t tick = ++ggml_backend_meta_tick;
        plan.last_use = tick;
        for (const auto & slot : plan.slots) {
            ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) slot.first->context;
            buf_ctx->stc_last_use[slot.second] = tick;
        }
        p = &plan;
    }

    size_t iga = 0; // i graph aux
    size_t ina = 0; // i node aux

    auto get_node_aux = [&](ggml_tensor * t) -> ggml_tensor * {
        ggml_tensor * ret = backend_ctx->nodes_aux[ina++];
        memset(ret, 0, sizeof(ggml_tensor));
        ret->op   = GGML_OP_NONE;
        ret->type = t->type;
        for (size_t k = 0; k < GGML_MAX_DIMS; k++) {
            ret->ne[k] = t->ne[k];
            ret->nb[k] = t->nb[k];
        }
        return ret;
    };
    auto set_tmp_data = [&](ggml_tensor * tensor, const size_t j, const size_t i_buf) {
        auto & bcj = backend_ctx->backend_configs[j];
        ggml_backend_buffer_ptr & buf_ptr = bcj.bufs[i_buf];
        if (!buf_ptr || ggml_backend_buffer_get_size(buf_ptr.get()) < backend_ctx->max_tmp_size) {

            if (buf_ptr) {
                backend_ctx->tmp_bufs_retired.push_back(std::move(buf_ptr));
            }

            size_t size = 1;
            while (size < backend_ctx->max_tmp_size) {
                size *= 2;
            }
            buf_ptr.reset(ggml_backend_alloc_buffer(bcj.backend, size));
        }
        tensor->buffer = buf_ptr.get();
        tensor->data   = ggml_backend_buffer_get_base(buf_ptr.get());
    };
    // FIXME usage_counts
    auto get_cgraph_aux = [&]() -> ggml_cgraph * {
        ggml_cgraph * ret = backend_ctx->cgraphs_aux[iga++];
        return ret;
    };

    // Preferentially use backend-specific allreduce_tensor_async (e.g. NCCL for CUDA), use a generic fallback if unavailable:
    auto allreduce_fallback = [&](std::vector<ggml_tensor *> & nodes) -> ggml_status {
        std::vector<ggml_cgraph *> step_cgraphs(n_backends, nullptr);

        // Zero out nodes that were disabled due to having a zero-sized slice:
        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            ggml_tensor * node = nodes[j];
            if (node->flags & GGML_TENSOR_FLAG_COMPUTE) {
                continue;
            }
            if (ggml_nelements(node) > 0) {
                ggml_tensor * node_zero = get_node_aux(node);
                node_zero->op = GGML_OP_FILL;
                node_zero->src[0] = node; // only used for the shape, the data is not read
                ggml_set_op_params_f32(node_zero, 0, 0.0f);
                node_zero->data = node->data;
                node_zero->buffer = node->buffer;
                node_zero->flags |= GGML_TENSOR_FLAG_COMPUTE;

                step_cgraphs[j] = get_cgraph_aux();
                step_cgraphs[j]->nodes[0] = node_zero;
                step_cgraphs[j]->n_nodes = 1;
                const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, step_cgraphs[j]);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
        }
        std::fill(step_cgraphs.begin(), step_cgraphs.end(), nullptr);

        auto push_data = [&](const size_t j_src, const size_t j_dst, const size_t i_buf) {
            assert(step_cgraphs[j_dst] == nullptr);
            auto & bcj_src = backend_ctx->backend_configs[j_src];
            auto & bcj_dst = backend_ctx->backend_configs[j_dst];

            ggml_tensor * node_src = nodes[j_src];
            ggml_tensor * node_dst = nodes[j_dst];
            GGML_ASSERT(ggml_is_contiguous(node_src));
            GGML_ASSERT(ggml_is_contiguous(node_dst));

            ggml_tensor * node_tmp = get_node_aux(node_dst);
            set_tmp_data(node_tmp, j_dst, i_buf);

            ggml_backend_tensor_copy_async(bcj_src.backend, bcj_dst.backend, node_src, node_tmp);

            ggml_tensor * node_red = get_node_aux(node_dst);
            node_red->view_src = node_dst->view_src == nullptr ? node_dst : node_dst->view_src;
            node_red->view_offs = node_dst->view_offs;
            node_red->op = GGML_OP_ADD;
            node_red->src[0] = node_dst;
            node_red->src[1] = node_tmp;
            node_red->flags |= GGML_TENSOR_FLAG_COMPUTE;
            ggml_backend_view_init(node_red);

            ggml_cgraph * cgraph_aux = get_cgraph_aux();
            cgraph_aux->nodes[0] = node_red;
            cgraph_aux->n_nodes = 1;
            step_cgraphs[j_dst] = cgraph_aux;
        };

        size_t offset_j = n_backends/2;
        while ((offset_j & (offset_j - 1)) != 0) {
            offset_j--;
        }
        const size_t offset_j_max = offset_j;
        size_t i_buf = 0;

        // If n_backends is not a power of 2, fold in the excess prior to butterfly reduction:
        for (size_t j_src = 2*offset_j_max; j_src < n_backends; j_src++) {
            const size_t j_dst = j_src - 2*offset_j_max;
            push_data(j_src, j_dst, i_buf);
            const ggml_status status = ggml_backend_graph_compute_async(backend_ctx->backend_configs[j_dst].backend, step_cgraphs[j_dst]);
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
            i_buf = 1;
        }

        // Butterfly reduction:
        for (; offset_j >= 1; offset_j /= 2) {
            std::fill(step_cgraphs.begin(), step_cgraphs.end(), nullptr);

            for (size_t j = 0; j < 2*offset_j_max; j++) {
                const size_t j_other = j ^ offset_j;
                if (j_other >= n_backends) {
                    continue;
                }
                push_data(j, j_other, i_buf);
            }

            for (size_t j = 0; j < 2*offset_j_max; j++) {
                if (step_cgraphs[j] == nullptr) {
                    continue;
                }
                auto & bcj = backend_ctx->backend_configs[j];
                const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, step_cgraphs[j]);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
            i_buf++;
        }
        assert(i_buf == backend_ctx->n_reduce_steps);

        // If n_backends is not a power of 2, copy back the reduced tensors to the excess:
        for (size_t j = 2*offset_j_max; j < n_backends; j++) {
            auto & bcj_src = backend_ctx->backend_configs[j - 2*offset_j_max];
            auto & bcj_dst = backend_ctx->backend_configs[j];

            ggml_backend_tensor_copy_async(bcj_src.backend, bcj_dst.backend, nodes[j - 2*offset_j_max], nodes[j]);
        }

        return GGML_STATUS_SUCCESS;
    };

    auto allreduce = [&](std::vector<ggml_tensor *> & nodes) -> ggml_status {
        if (backend_ctx->comm_ctx != nullptr && backend_ctx->comm_allreduce(backend_ctx->comm_ctx, nodes.data())) {
            return GGML_STATUS_SUCCESS;
        }
        return allreduce_fallback(nodes);
    };

    auto allreduce_exact = [&](std::vector<ggml_tensor *> & nodes) -> ggml_status {
        if (backend_ctx->comm_ctx != nullptr && backend_ctx->comm_allreduce_exact != nullptr &&
            backend_ctx->comm_allreduce_exact(backend_ctx->comm_ctx, nodes.data())) {
            return GGML_STATUS_SUCCESS;
        }
        return allreduce_fallback(nodes);
    };

    GGML_ASSERT(p != nullptr);

    auto expert_step = [&]() {
        if (backend_ctx->expert_maintain != nullptr) {
            for (size_t j = 0; j < n_backends; j++) {
                backend_ctx->expert_maintain(backend_ctx->backend_configs[j].backend, cgraph);
            }
        }
    };

    if (backend_ctx->launchers != nullptr) {
        const bool try_capture = p->full_state == 0 && (p->n_runs >= 1 || !p->exec_prev.empty()) &&
                                 backend_ctx->launchers->can_capture() && backend_ctx->comm_allreduce_rank_capturable != nullptr;
        bool can_launch  = true;
        bool can_capture = try_capture;
        if (can_capture && backend_ctx->launchers->graph_uses_disk) {
            for (size_t j=0; j<n_backends && can_capture; ++j) {
                for (size_t i=0; i<p->n_subgraphs && can_capture; ++i) {
                    if (backend_ctx->launchers->graph_uses_disk(p->cgraphs[j][i].cgraph_main)) {
                        can_capture = false;
                    }
                }
            }
        }
        for (size_t i = 0; i < p->n_subgraphs && can_launch && p->full_state != 1; i++) {
            ggml_backend_meta_collect & collect = p->collects[i];
            const bool gather = ggml_backend_meta_collect_gathers(collect.kind);
            const bool seq_par = collect.kind == GGML_BACKEND_META_COLLECT_REDUCE_SCATTER ||
                                 collect.kind == GGML_BACKEND_META_COLLECT_ALL_GATHER;
            const bool do_reduce = collect.kind == GGML_BACKEND_META_COLLECT_ALLREDUCE
                ? n_backends > 1 && i < p->n_subgraphs - 1
                : (gather || seq_par) && n_backends > 1;
            if (!do_reduce) {
                continue;
            }
            if (collect.kind == GGML_BACKEND_META_COLLECT_REDUCE_SCATTER) {
                if (backend_ctx->launchers->reduce_scatter_rank == nullptr ||
                    backend_ctx->launchers->reduce_scatter_rank_can == nullptr) {
                    can_launch = false;
                    continue;
                }
                can_launch = backend_ctx->launchers->reduce_scatter_rank_can(backend_ctx->comm_ctx,
                    collect.reduce.data(), collect.reduce_out.data(), collect.axis);

                can_capture = false;
                continue;
            }
            if (collect.kind == GGML_BACKEND_META_COLLECT_ALL_GATHER) {
                if (backend_ctx->launchers->allgather_rank == nullptr ||
                    backend_ctx->launchers->allgather_rank_can == nullptr) {
                    can_launch = false;
                    continue;
                }
                can_launch = backend_ctx->launchers->allgather_rank_can(backend_ctx->comm_ctx,
                    collect.reduce.data(), collect.reduce_out.data(), collect.axis);
                for (size_t g = 1; can_launch && g < collect.n_ag(); g++) {
                    std::vector<ggml_tensor *> srcs(n_backends, nullptr);
                    std::vector<ggml_tensor *> dsts(n_backends, nullptr);
                    for (size_t j = 0; j < n_backends; j++) {
                        srcs[j] = collect.ag_src2[g*n_backends + j];
                        dsts[j] = collect.ag_dst2[g*n_backends + j];
                    }
                    can_launch = backend_ctx->launchers->allgather_rank_can(backend_ctx->comm_ctx,
                        srcs.data(), dsts.data(), collect.axis);
                }

                can_capture = false;
                continue;
            }
            if (collect.kind == GGML_BACKEND_META_COLLECT_QSA_SELECT) {
                can_launch  = backend_ctx->launchers->can_qsa_allgather(collect.ag_src.data(), collect.reduce.data(), 1);

                can_capture = false;
                continue;
            }
            if (!collect.reduce_first.empty()) {

                continue;
            }
            const bool exact = gather || ggml_backend_meta_exact_allreduce();
            can_launch  = backend_ctx->launchers->can(collect.reduce.data(), exact);
            can_capture = can_capture && can_launch &&
                backend_ctx->comm_allreduce_rank_capturable(backend_ctx->comm_ctx, collect.reduce.data(), exact);
        }

        if (!can_capture) {
            backend_ctx->plan_free_exec_prev(*p);
        }
        if (can_launch) {
            const ggml_status status = backend_ctx->launchers->compute(p, can_capture);

            p->exec_prev.clear();
            if (status == GGML_STATUS_SUCCESS) {
                p->n_runs++;
                expert_step();
            }
            return status;
        }
    }
    backend_ctx->plan_free_exec_prev(*p);

    struct uncached_scope {
        ggml_backend_meta_context * ctx;
        bool                        on;
        uncached_scope(ggml_backend_meta_context * ctx, bool on) : ctx(ctx), on(on) { set(true); }
        ~uncached_scope() { set(false); }
        void set(bool v) {
            for (auto & bc : ctx->backend_configs) {
                if (on) {
                    ctx->set_graph_uncached(bc.backend, v);
                }
            }
        }
    } uncached(backend_ctx, p->prefill_sized && backend_ctx->set_graph_uncached != nullptr);
    for (size_t i = 0; i < p->n_subgraphs; i++) {
        ggml_backend_meta_collect & collect = p->collects[i];
        const bool assist = collect.kind == GGML_BACKEND_META_COLLECT_ASSIST;
        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            if (assist && collect.assist[j].role == 0) {
                if (!backend_ctx->assist_set(bcj.backend, &collect.assist[j])) {
                    return GGML_STATUS_FAILED;
                }
            }
            if (p->cgraphs[j][i].cgraph_main->n_nodes > 0) {
                const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, p->cgraphs[j][i].cgraph_main);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
            if (assist && collect.assist[j].role == 0) {
                if (!backend_ctx->assist_set(bcj.backend, nullptr)) {
                    return GGML_STATUS_FAILED;
                }
            }
        }

        if (assist) {

            for (size_t j = 0; j < n_backends; j++) {
                if (!backend_ctx->assist_run(backend_ctx->backend_configs[j].backend, &collect.assist[j])) {
                    return GGML_STATUS_FAILED;
                }
            }
            continue;
        }
        if (collect.kind == GGML_BACKEND_META_COLLECT_REDUCE_SCATTER || collect.kind == GGML_BACKEND_META_COLLECT_ALL_GATHER) {

            const bool reduce_scatter = collect.kind == GGML_BACKEND_META_COLLECT_REDUCE_SCATTER;
            GGML_ASSERT(backend_ctx->comm_ctx != nullptr);
            if (reduce_scatter) {
                GGML_ASSERT(backend_ctx->comm_reduce_scatter_rank != nullptr);
            } else {
                GGML_ASSERT(backend_ctx->comm_allgather_rank != nullptr);
            }
            for (size_t j = 0; j < n_backends; j++) {
                if (reduce_scatter) {
                    const bool ok = backend_ctx->comm_reduce_scatter_rank(backend_ctx->comm_ctx, j,
                        collect.reduce[j], collect.reduce_out[j], collect.axis, collect.off[j]);
                    if (!ok) {
                        return GGML_STATUS_FAILED;
                    }
                    continue;
                }
                for (size_t g = 0; g < collect.n_ag(); g++) {
                    const bool ok = backend_ctx->comm_allgather_rank(backend_ctx->comm_ctx, j,
                        collect.ag_src2[g*n_backends + j], collect.ag_dst2[g*n_backends + j],
                        collect.axis, collect.ag_off2[g*n_backends + j]);
                    if (!ok) {
                        return GGML_STATUS_FAILED;
                    }
                }
            }
        } else if (collect.kind != GGML_BACKEND_META_COLLECT_ALLREDUCE) {
            for (size_t j = 0; j < n_backends; j++) {
                if (collect.local[j].graph == nullptr) {
                    continue;
                }
                const ggml_status status = ggml_backend_graph_compute_async(backend_ctx->backend_configs[j].backend, collect.local[j].graph);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
            const bool gather = ggml_backend_meta_collect_gathers(collect.kind);
            if (gather && n_backends > 1) {
                if (collect.kind == GGML_BACKEND_META_COLLECT_QSA_SELECT) {

                    for (size_t j = 0; j < n_backends; j++) {
                        int64_t t0, T_j;
                        ggml_seq_token_share(collect.reduce[j]->ne[1], (int64_t) n_backends, (int64_t) j, &t0, &T_j);
                        if (!backend_ctx->comm_allgather_rank(backend_ctx->comm_ctx, j, collect.ag_src[j],
                                collect.reduce[j], 1, t0)) {
                            return GGML_STATUS_FAILED;
                        }
                    }
                } else {

                    const ggml_status status = allreduce_exact(collect.reduce);
                    if (status != GGML_STATUS_SUCCESS) {
                        return status;
                    }
                }
            }
            if (ggml_backend_meta_collect_merges(collect.kind)) {
                for (size_t j = 0; j < n_backends; j++) {
                    const ggml_status status = ggml_backend_graph_compute_async(backend_ctx->backend_configs[j].backend, collect.merge[j].graph);
                    if (status != GGML_STATUS_SUCCESS) {
                        return status;
                    }
                }
            }
        } else if (n_backends > 1 && i < p->n_subgraphs - 1) {

            if (!collect.reduce_first.empty()) {
                for (size_t j = 0; j < n_backends; ++j) {
                    if (!backend_ctx->launchers->ar_pair_rank(backend_ctx->comm_ctx, j, collect.reduce_first[j], collect.reduce[j])) {
                        return GGML_STATUS_FAILED;
                    }
                }
                continue;
            }
            const ggml_status status = ggml_backend_meta_exact_allreduce()
                     ? allreduce_exact(collect.reduce) : allreduce(collect.reduce);
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
        }
    }
    p->n_runs++;
    expert_step();
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_meta_graph_optimize(ggml_backend_t backend, struct ggml_cgraph * cgraph, struct ggml_backend_graph_optimize_params * params) {
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) backend->context;
    if (backend_ctx->fusion_deps != nullptr) {
        backend_ctx->fusion_deps(cgraph, params);
    }
}

static const ggml_backend_i ggml_backend_meta_i = {
    /* .get_name                = */ ggml_backend_meta_get_name,
    /* .free                    = */ ggml_backend_meta_free,
    /* .set_tensor_async        = */ ggml_backend_meta_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_meta_get_tensor_async,
    /* .set_tensor_2d_async     = */ nullptr,
    /* .get_tensor_2d_async     = */ nullptr,
    /* .cpy_tensor_async        = */ ggml_backend_meta_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_meta_synchronize,
    /* .graph_plan_create       = */ nullptr,
    /* .graph_plan_free         = */ nullptr,
    /* .graph_plan_update       = */ nullptr,
    /* .graph_plan_compute      = */ nullptr,
    /* .graph_compute           = */ ggml_backend_meta_graph_compute,
    /* .event_record            = */ ggml_backend_meta_event_record,
    /* .event_wait              = */ ggml_backend_meta_event_wait,
    /* .graph_optimize          = */ ggml_backend_meta_graph_optimize,
};

bool ggml_backend_is_meta(ggml_backend_t backend) {
    return backend != nullptr && backend->iface.get_name == ggml_backend_meta_i.get_name;
}

static ggml_backend_t ggml_backend_meta_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    ggml_backend_meta_context * backend_ctx = new ggml_backend_meta_context(dev, params);

    ggml_backend_t backend = new struct ggml_backend;
    backend->guid    = ggml_backend_meta_guid();
    backend->iface   = ggml_backend_meta_i;
    backend->device  = dev;
    backend->context = backend_ctx;
    return backend;
}

size_t ggml_backend_meta_n_backends(ggml_backend_t meta_backend) {
    GGML_ASSERT(ggml_backend_is_meta(meta_backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) meta_backend->context;
    return backend_ctx->backend_configs.size();
}

ggml_backend_t ggml_backend_meta_simple_backend(ggml_backend_t meta_backend, size_t index) {
    GGML_ASSERT(ggml_backend_is_meta(meta_backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) meta_backend->context;
    return backend_ctx->backend_configs[index].backend;
}

void ggml_backend_meta_comm_connect(ggml_backend_t backend, int64_t ne_allreduce, int64_t ne_reduce_scatter) {
    if (backend == nullptr || !ggml_backend_is_meta(backend)) {
        return;
    }
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) backend->context;
    if (backend_ctx->comm_ctx == nullptr) {
        return;
    }
    ggml_backend_comm_connect_t comm_connect = (ggml_backend_comm_connect_t) ggml_backend_reg_get_proc_address(
        ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_ctx->backend_configs[0].backend)), "ggml_backend_comm_connect");
    if (comm_connect != nullptr) {
        comm_connect(backend_ctx->comm_ctx, ne_allreduce, ne_reduce_scatter);
    }
}

