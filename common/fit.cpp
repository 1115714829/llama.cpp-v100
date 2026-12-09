#include <cstddef>
#include <cstdint>
#include <limits>

namespace ggml_domains {

struct device_charge { int id; size_t first, second, scratch; };
struct budget_row { int id; size_t remaining; };
struct shortage { int id; size_t needed, available; };
inline bool admit(const device_charge * plan, size_t ranks, budget_row * rows, size_t count, shortage & error) {
    error = {-1,0,0};
    if (!plan || !rows || !ranks || ranks > count) { return false; }
    const size_t maximum = std::numeric_limits<size_t>::max();

    for (size_t i=0; i<ranks; ++i) {
        const auto & p=plan[i];
        if (p.id<0 || !p.first || !p.second || p.first>maximum-p.second || p.first+p.second>maximum-p.scratch) { return false; }
        for (size_t k=0;k<i;++k) { if(plan[k].id==p.id) { return false; } }
        const size_t need=p.first+p.second+p.scratch;
        size_t matches=0;
        for (size_t j=0;j<count;++j) { if(rows[j].id==p.id) {
            ++matches;
            if(rows[j].remaining<need) { error={p.id,need,rows[j].remaining}; return false; }
        } }
        if(matches!=1) { return false; }
    }
    for(size_t i=0;i<ranks;++i) { for(size_t j=0;j<count;++j) { if(rows[j].id==plan[i].id) {
        rows[j].remaining-=plan[i].first+plan[i].second+plan[i].scratch;
    } } }
    return true;
}

inline size_t choose_boundary(const size_t * budget, const size_t * fixed, const size_t * costs,
        size_t layers, size_t ranks, size_t first_width, const size_t * experts = nullptr) {
    if (!budget || !fixed || !costs || !first_width || first_width>=ranks || layers<2 ||
            layers>std::numeric_limits<size_t>::max()/ranks) { return 0; }
    size_t best=0;
    long double best_stage=std::numeric_limits<long double>::max();
    long double lowest=2, best_residency=-1;
    for(size_t cut=1;cut<layers;++cut) {
        long double peak=0, residency=1, bottleneck=0;
        for(size_t r=0;r<ranks;++r) {
            size_t used=fixed[r];
            if(!budget[r] || used>budget[r]) { peak=2; break; }
            const size_t begin=r<first_width ? 0 : cut, end=r<first_width ? cut : layers;
            for(size_t l=begin;l<end;++l) {
                const size_t bytes=costs[l*ranks+r];
                if(bytes>budget[r]-used) { peak=2; break; }
                used+=bytes;
            }
            if(peak==2) { break; }
            if (experts) {
                long double requested = 0, miss = 0;
                for (size_t l=begin;l<end;++l) { requested += experts[l*ranks+r]; }
                if (requested > 0) {
                    const long double fraction = (budget[r]-used)/requested;
                    miss = fraction < 1 ? 1 - fraction : 0;
                    if (fraction < residency) { residency = fraction; }
                    used += size_t(requested < budget[r]-used ? requested : budget[r]-used);
                }
                const size_t width = r < first_width ? first_width : ranks - first_width;
                const long double stage = (end - begin) * (1 + miss) / width;
                if (stage > bottleneck) { bottleneck = stage; }
            }
            const long double ratio=(long double)used/budget[r];
            if(ratio>peak) { peak=ratio; }
        }

        const bool resident = residency == 1, best_resident = best_residency == 1;
        const bool faster = bottleneck < best_stage || (bottleneck == best_stage &&
                (residency > best_residency || (residency == best_residency && peak < lowest)));
        if (peak < 2 && (!best || (resident && !best_resident) || (resident == best_resident && faster))) {
            best_stage=bottleneck;
            lowest=peak; best=cut; best_residency=residency;
        }
    }
    return best;
}

inline int contiguous_owner(const int * members, size_t n, size_t experts, size_t expert) {
    if(!members || !n || expert>=experts) { return -1; }
    for(size_t i=0;i<n;++i) {
        const size_t cap=experts/n+(i<experts%n);
        if(expert<cap) { return members[i]; }
        expert-=cap;
    }
    return -1;
}
}

#include "../src/llama-layer-split.h"
#include "../src/llama-ext.h"
#include "fit.h"

#include "admission_gate.h"
#include "fit-host-account.h"

#include "json.h"
#include "log.h"

#include "../src/llama-ext.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <cinttypes>
#include <set>
#include <string>
#include <vector>

// this enum is only used in llama_params_fit_impl but needs to be defined outside of it to fix a Windows compilation issue
// enum to identify part of a layer for distributing its tensors:
enum common_layer_fraction_t {
    LAYER_FRACTION_NONE = 0, // nothing
    LAYER_FRACTION_ATTN = 1, // attention
    LAYER_FRACTION_UP   = 2, // attention + up
    LAYER_FRACTION_GATE = 3, // attention + up + gate
    LAYER_FRACTION_MOE  = 4, // everything but sparse MoE weights
};

class common_params_fit_exception : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

static constexpr int64_t COMMON_FIT_GPU_PAGE = 4096;
static constexpr int64_t COMMON_FIT_GPU_PTE  = 8;

#include "common.h"
#include "../ggml/src/ggml-expert-store.h"
#include <climits>

bool common_interval_check(const std::vector<ggml_backend_dev_t> & physical,
        const std::vector<common_fit_rank_snapshot> & fixed_entry, const std::vector<common_fit_rank_snapshot> & open_block,
        const std::vector<size_t> & live_free, const std::vector<size_t> & live_total,
        int32_t cur_cut, int32_t block_count, int first, int second, uint32_t h_sink_rows,
        int32_t forced_cut, const std::string & file, std::vector<size_t> & trial_caps, int (&trial_hot)[2],
        std::string & plan_fail_reason) {
    auto plan_fail = [&](const std::string & why) {
        if (plan_fail_reason.empty()) {
            plan_fail_reason = why;
        }
        return false;
    };
    auto find_row = [&](const std::vector<common_fit_rank_snapshot> & v, ggml_backend_dev_t dev) -> const common_fit_rank_snapshot * {
        for (const auto & row : v) {
            if (row.device == dev) {
                return &row;
            }
        }
        return nullptr;
    };
    bool has_ep_snapshots = (fixed_entry.size() == physical.size() && open_block.size() == physical.size());
    for (size_t i = 0; has_ep_snapshots && i < physical.size(); ++i) {
        const auto * h = find_row(fixed_entry, physical[i]);
        const auto * q = find_row(open_block, physical[i]);
        if (!h || !q || h->group_index >= 2 || h->expert_count <= 0 || q->expert_count != h->expert_count ||
                h->all_expert_bytes <= 0 || q->all_expert_bytes <= 0 || h->decode_compute <= 0) {
            has_ep_snapshots = false;
        }
    }
    if (has_ep_snapshots) {
        int64_t k_est[2] = { INT32_MAX, INT32_MAX };
        for (size_t i = 0; i < physical.size(); ++i) {
            const auto * h = find_row(fixed_entry, physical[i]);
            k_est[h->group_index] = std::min(k_est[h->group_index], h->expert_count);
        }

        constexpr uint64_t arena_align_slack   = 96ull << 20;
        constexpr uint64_t output_extra_margin = 96ull << 20;

        for (int iter = 0; iter < 4; ++iter) {
            trial_hot[0] = trial_hot[1] = INT32_MAX;
            for (size_t i = 0; i < physical.size(); ++i) {
                const auto & h = *find_row(fixed_entry, physical[i]);
                const auto & q = *find_row(open_block, physical[i]);
                const uint64_t n_exp = uint64_t(h.expert_count);
                const uint64_t k_cur = uint64_t(std::min<int64_t>(h.expert_count, std::max<int64_t>(0, k_est[h.group_index])));
                const uint64_t max_exp = uint64_t(std::max(q.all_expert_bytes, h.all_expert_bytes));
                const uint64_t cold_bytes = (n_exp - k_cur) * max_exp / n_exp;
                const uint64_t isl_layers = uint64_t(h.group_index == 0 ? cur_cut : (block_count - cur_cut));
                const uint64_t isl_width  = uint64_t(h.group_index == 0 ? first : second);
                const uint64_t layers_per_rank = std::max<uint64_t>(1, isl_layers / std::max<uint64_t>(1, isl_width));
                const uint64_t base_frame = k_cur >= n_exp ? 0 : (cold_bytes / layers_per_rank) + (16ull << 20);
                const int64_t common_item = q.sinks;

                uint64_t cap = live_free[i];
                for (int64_t term : { q.target_compute, h.target_compute, h.draft_weights, h.draft_context,
                        h.draft_compute, h.sinks, common_item, std::max(q.communication, h.communication) }) {
                    if (term < 0 || uint64_t(term) >= cap) {
                        return plan_fail("the compute and communication buffers do not fit into a rank");
                    }
                    cap -= uint64_t(term);
                }

                const uint64_t common_pool = std::min<uint64_t>(544ull << 20,
                        std::max<uint64_t>(448ull << 20, uint64_t(live_total[i]) / 35ull));
                const uint64_t page_table_bytes = (cold_bytes / (64ull << 10)) * 8ull + (64ull << 20);
                const uint64_t spare_record = common_pool +
                    ((h_sink_rows > 0 && i + 1 == physical.size()) ? output_extra_margin : 0ull);
                const uint64_t extra_out = page_table_bytes + spare_record + base_frame;
                if (extra_out >= cap) {
                    return plan_fail("the scratch area and the runtime headroom do not fit into a rank");
                }
                cap -= extra_out;
                const uint64_t core_mark = uint64_t(q.target_weights + q.target_context) + arena_align_slack;
                const uint64_t normal_page = uint64_t(h.target_weights + h.target_context) + arena_align_slack;
                if (cap <= core_mark || cap <= normal_page) {
                    return plan_fail("the weights and the context of one phase do not fit into the arena");
                }
                const uint64_t q_exp_pad = uint64_t(q.all_expert_bytes) + uint64_t(q.all_expert_bytes) / 256;
                const uint64_t h_exp_pad = uint64_t(h.all_expert_bytes) + uint64_t(h.all_expert_bytes) / 256;
                const uint64_t shared_record = std::min<uint64_t>(n_exp, (cap - core_mark) * n_exp / q_exp_pad);
                const uint64_t fixed_frame = std::min<uint64_t>(n_exp, (cap - normal_page) * n_exp / h_exp_pad);
                trial_hot[h.group_index] = std::min<int>(trial_hot[h.group_index], int(std::min(shared_record, fixed_frame)));
                trial_caps[i] = size_t(cap);
            }
            k_est[0] = trial_hot[0];
            k_est[1] = trial_hot[1];
        }

        if (trial_hot[0] <= 0 || trial_hot[1] <= 0) {
            return plan_fail("the expert hot set does not fit into the arena of either device set");
        }

        if (forced_cut > 0 && int64_t(std::min(trial_hot[0], trial_hot[1])) * 5 < fixed_entry[0].expert_count * 3) {
            return plan_fail("the requested layer cut leaves one device set with too few hot experts");
        }

        for (size_t i = 0; i < physical.size(); ++i) {
            const auto & h = *find_row(fixed_entry, physical[i]);
            const auto & q = *find_row(open_block, physical[i]);
            const uint64_t n_exp = uint64_t(h.expert_count);
            const uint64_t k_fin = uint64_t(trial_hot[h.group_index]);
            const uint64_t q_exp_pad = uint64_t(q.all_expert_bytes) + uint64_t(q.all_expert_bytes) / 256;
            const uint64_t h_exp_pad = uint64_t(h.all_expert_bytes) + uint64_t(h.all_expert_bytes) / 256;
            const uint64_t other_field = uint64_t(q.target_weights + q.target_context) +
                    (k_fin * q_exp_pad + n_exp - 1) / n_exp + arena_align_slack;
            const uint64_t ready_sample = uint64_t(h.target_weights + h.target_context) +
                    (k_fin * h_exp_pad + n_exp - 1) / n_exp + arena_align_slack;
            trial_caps[i] = size_t(std::min<uint64_t>(trial_caps[i], std::max(other_field, ready_sample)));
        }

        ggml_expert_store_set_hot_limit(trial_hot[0], trial_hot[1], cur_cut);
    } else {

        const auto total_model_bytes = common_file_extent(file);
        const uint64_t est_rank_arena = (total_model_bytes * 3 / (2 * physical.size())) + (768ull << 20);
        constexpr uint64_t min_free_keep = 2048ull << 20;
        for (size_t i = 0; i < physical.size(); ++i) {
            if (live_free[i] <= min_free_keep + (256ull << 20)) {
                return plan_fail("a device does not have enough free VRAM left for the resident layout");
            }
            trial_caps[i] = size_t(std::min<uint64_t>(est_rank_arena, live_free[i] - min_free_keep));
        }
        ggml_expert_store_set_hot_limit(-1, -1, 0);
    }

    return true;
}

static bool common_buft_is_host_memory(ggml_backend_buffer_type_t buft) {
    return ggml_backend_buft_is_host(buft) || ggml_backend_buft_is_device_mapped(buft);
}

static ggml_backend_buffer_type_t common_dev_mapped_buft(ggml_backend_dev_t dev) {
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
    ggml_backend_buffer_type_t * extra = get_extra(dev);
    while (extra != nullptr && *extra != nullptr) {
        if (ggml_backend_buft_is_device_mapped(*extra)) {
            return *extra;
        }
        ++extra;
    }
    return nullptr;
}

static bool common_buft_is_device_expert(ggml_backend_buffer_type_t buft) {
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (dev == nullptr) {
        return false;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg == nullptr) {
        return false;
    }
    typedef bool (*ggml_backend_buft_is_expert_t)(ggml_backend_buffer_type_t);
    auto is_expert = (ggml_backend_buft_is_expert_t)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_buft_is_device_expert");
    return is_expert != nullptr && is_expert(buft);
}

static ggml_backend_buffer_type_t common_dev_expert_buft(ggml_backend_dev_t dev) {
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
    ggml_backend_buffer_type_t * extra = get_extra(dev);
    while (extra != nullptr && *extra != nullptr) {
        if (common_buft_is_device_expert(*extra)) {
            return *extra;
        }
        ++extra;
    }
    return nullptr;
}

static void common_expert_reset_allocation(ggml_backend_buffer_type_t buft) {
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (dev == nullptr) {
        return;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg == nullptr) {
        return;
    }
    typedef void (*ggml_backend_expert_reset_allocation_t)(ggml_backend_buffer_type_t);
    auto reset = (ggml_backend_expert_reset_allocation_t)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_expert_reset_allocation");
    if (reset != nullptr) {
        reset(buft);
    }
}

static void common_comm_memory_reset(ggml_backend_dev_t dev) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg == nullptr) {
        return;
    }
    typedef void (*ggml_backend_comm_memory_reset_t)(void);
    auto reset = (ggml_backend_comm_memory_reset_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_memory_reset");
    if (reset != nullptr) {
        reset();
    }
}

static int64_t common_comm_memory(ggml_backend_dev_t dev) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg == nullptr) {
        return 0;
    }
    typedef size_t (*ggml_backend_comm_memory_t)(ggml_backend_dev_t);
    auto mem = (ggml_backend_comm_memory_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_memory");
    return mem != nullptr ? (int64_t) mem(dev) : 0;
}

static void common_expert_device_ready(ggml_backend_buffer_type_t buft) {
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (dev == nullptr) {
        return;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg == nullptr) {
        return;
    }
    typedef void (*ggml_backend_expert_device_ready_t)(ggml_backend_buffer_type_t);
    auto ready = (ggml_backend_expert_device_ready_t)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_expert_device_ready");
    if (ready != nullptr) {
        ready(buft);
    }
}

static thread_local bool local_scope = false;
static thread_local std::vector<common_fit_rank_snapshot> * rank_snapshot_output = nullptr;
void common_fit_rank_snapshot_sink(std::vector<common_fit_rank_snapshot> * sink) {
    rank_snapshot_output = sink;
    if (sink) sink->clear();
}

void common_fit_set_local_scope(bool enabled) {
    local_scope = enabled;
}

static bool common_fit_uses_full_budget(void) {
    if (local_scope) return false;

    return true;
}

static size_t spare_bytes(size_t first_range) {
    const size_t pct = (size_t) ((double) first_range * 0.005);
    const size_t floor_bytes = (size_t) (8 * 1024 * 1024);
    return std::max(pct, floor_bytes);
}

static size_t common_expert_workspace_size(size_t first_range, size_t reserve_margin) {
    const size_t align = 4096;  
    const size_t bytes = first_range + reserve_margin;
    return (bytes + align - 1) / align * align;
}

static void set_limit(ggml_backend_buffer_type_t buft, size_t slot_bytes, size_t stage_bytes,
        size_t first_range) {
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (dev == nullptr) {
        return;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg == nullptr) {
        return;
    }
    typedef void (*ggml_backend_expert_set_budget_t)(ggml_backend_buffer_type_t, size_t, size_t, size_t);
    auto set_budget = (ggml_backend_expert_set_budget_t)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_expert_set_budget");
    if (set_budget != nullptr) {
        set_budget(buft, slot_bytes, stage_bytes, first_range);
    }
}

static bool common_expert_get_allocation(ggml_backend_buffer_type_t buft, size_t * slot_bytes, size_t * host_bytes, size_t * stage_bytes) {
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (dev == nullptr) {
        return false;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg == nullptr) {
        return false;
    }
    typedef bool (*ggml_backend_expert_get_allocation_t)(ggml_backend_buffer_type_t, size_t *, size_t *, size_t *);
    auto get_alloc = (ggml_backend_expert_get_allocation_t)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_expert_get_allocation");
    return get_alloc != nullptr && get_alloc(buft, slot_bytes, host_bytes, stage_bytes);
}

struct common_expert_tensor {
    int        layer      = -1;
    int64_t    expert_base = 0;
    int64_t    n_expert   = 0;
    size_t     blob_bytes = 0;
    ggml_type  type       = GGML_TYPE_COUNT;
    int64_t    ne0        = 0;

    int        kind       = -1;
};

static int common_expert_tensor_layer(const std::string & name) {
    const size_t pos = name.find("blk.");
    if (pos == std::string::npos) {
        return -1;
    }
    size_t p = pos + 4;
    if (p >= name.size() || name[p] < '0' || name[p] > '9') {
        return -1;
    }
    int layer = 0;
    while (p < name.size() && name[p] >= '0' && name[p] <= '9') {
        layer = layer * 10 + (name[p] - '0');
        p++;
    }
    return layer;
}

static bool common_expert_plan(ggml_backend_buffer_type_t buft,
        const std::vector<common_expert_tensor> & tensors, size_t slot_budget,
        size_t * slot_bytes, size_t * host_bytes, size_t * host_peak,
        std::vector<size_t> * host_each = nullptr, int n_expert_used = 0, double * routed_share = nullptr) {
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (dev == nullptr) {
        return false;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg == nullptr) {
        return false;
    }
    typedef void (*ggml_backend_expert_plan_t)(ggml_backend_buffer_type_t,
        const int *, const int64_t *, const int64_t *, const size_t *, const int *, const int64_t *, const int *, int, size_t,
        size_t, size_t *, size_t *, size_t *, size_t *, double *);
    auto plan = (ggml_backend_expert_plan_t)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_expert_plan");
    if (plan == nullptr) {
        return false;
    }

    std::vector<int>     layers;
    std::vector<int64_t> expert_bases;
    std::vector<int64_t> n_experts;
    std::vector<size_t>  blobs;
    std::vector<int>     types;
    std::vector<int64_t> ne0s;
    std::vector<int>     kinds;
    layers.reserve(tensors.size());
    expert_bases.reserve(tensors.size());
    n_experts.reserve(tensors.size());
    blobs.reserve(tensors.size());
    types.reserve(tensors.size());
    ne0s.reserve(tensors.size());
    kinds.reserve(tensors.size());
    for (const common_expert_tensor & t : tensors) {
        layers.push_back(t.layer);
        expert_bases.push_back(t.expert_base);
        n_experts.push_back(t.n_expert);
        blobs.push_back(t.blob_bytes);
        types.push_back((int) t.type);
        ne0s.push_back(t.ne0);
        kinds.push_back(t.kind);
    }

    if (host_each != nullptr) {
        host_each->assign(tensors.size(), 0);
    }
    plan(buft, layers.data(), expert_bases.data(), n_experts.data(), blobs.data(), types.data(), ne0s.data(), kinds.data(),
        n_expert_used, tensors.size(), slot_budget, slot_bytes, host_bytes, host_peak,
        host_each != nullptr ? host_each->data() : nullptr, routed_share);
    return true;
}

static void common_expert_record_plan(ggml_backend_buffer_type_t buft, size_t slot_bytes, size_t host_bytes) {
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (dev == nullptr) {
        return;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg == nullptr) {
        return;
    }
    typedef void (*ggml_backend_expert_record_plan_t)(ggml_backend_buffer_type_t, size_t, size_t);
    auto record = (ggml_backend_expert_record_plan_t)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_expert_record_plan");
    if (record != nullptr) {
        record(buft, slot_bytes, host_bytes);
    }
}

struct common_fit_fixed_tensor {
    std::string name;
    std::string buft;
    int64_t     bytes = 0;
    int         layer = -1;
};

 static int common_fit_tensor_layer(const std::string & name) {
    int layer = -1;
    if (sscanf(name.c_str(), "blk.%d.", &layer) == 1) {
        return layer;
    }
    return -1;
}

static void common_fit_host_fixed(ggml_backend_dev_t dev, const llama_model * model,
        const llama_context * ctx, const llama_context * ctx_dft,
        int64_t * mapped, int64_t * pinned,
        std::vector<common_fit_fixed_tensor> * breakdown = nullptr) {
    *mapped = 0;
    *pinned = 0;

    const bool breakdown_on = breakdown != nullptr;

    if (model != nullptr) {
        for (const auto & kv : llama_internal_get_tensor_map(model)) {
            const ggml_tensor * t = kv.second;
            if (t == nullptr || t->view_src != nullptr || ggml_nelements(t) == 0) {
                continue;
            }
            if ((t->flags & GGML_TENSOR_FLAG_EXPERT) != 0) {
                continue;
            }
            if (t->buffer != nullptr && ggml_backend_buft_is_device_mapped(ggml_backend_buffer_get_type(t->buffer))) {
                const int64_t nbytes = (int64_t) ggml_nbytes(t);
                *mapped += nbytes;
                if (breakdown_on) {
                    common_fit_fixed_tensor item;
                    item.name  = kv.first;
                    item.buft  = ggml_backend_buft_name(ggml_backend_buffer_get_type(t->buffer));
                    item.bytes = nbytes;
                    item.layer = common_fit_tensor_layer(kv.first);
                    breakdown->push_back(item);
                    LOG_INF("%s: host fixed mapped: tensor %s (layer %d), %.1f MiB, buffer %s\n",
                            __func__, item.name.c_str(), item.layer, (double) nbytes/1048576.0, item.buft.c_str());
                }
            }
        }
    }

    if (dev == nullptr) {
        return;
    }
    const ggml_backend_buffer_type_t pinned_buft = ggml_backend_dev_host_buffer_type(dev);
    for (const llama_context * c : { ctx, ctx_dft }) {
        if (c == nullptr) {
            continue;
        }
        for (const auto & [buft, data] : llama_get_memory_breakdown(c)) {
            if (buft == pinned_buft) {

                *pinned += (int64_t) (data.context + data.compute);
                if (breakdown_on) {
                    common_fit_fixed_tensor item;
                    item.name  = c == ctx ? "<ctx main>" : "<ctx dft>";
                    item.buft  = ggml_backend_buft_name(buft);
                    item.bytes = (int64_t) (data.context + data.compute);
                    breakdown->push_back(item);
                    LOG_INF("%s: host fixed pinned: %s, context %.1f MiB, compute %.1f MiB (buffer %s)\n",
                            __func__, item.name.c_str(), (double) data.context/1048576.0,
                            (double) data.compute/1048576.0, item.buft.c_str());
                }
            }
        }
    }
    if (breakdown_on) {
        LOG_INF("%s: host fixed total: mapped %.1f MiB, pinned %.1f MiB (%zu contributions)\n",
                __func__, (double) *mapped/1048576.0, (double) *pinned/1048576.0, breakdown->size());
    }
}

static int64_t extra_bytes(const llama_model * model, const llama_model * model_extra) {
    if (model_extra == nullptr) {
        return 0;
    }
    const int n_layer = (int) llama_model_n_layer(model_extra);
    const auto & map_main = llama_internal_get_tensor_map(model);
    const auto & map_extra = llama_internal_get_tensor_map(model_extra);

    int64_t bytes = 0;
    for (const auto & kv : map_extra) {
        const ggml_tensor * t = kv.second;
        if (t == nullptr || t->view_src != nullptr || ggml_nelements(t) == 0) {
            continue;
        }
        bool aliased = false;
        for (const auto & kv_main : map_main) {
            if (kv_main.first == kv.first && kv_main.second == t) {
                aliased = true;
                break;
            }
        }
        if (aliased) {
            continue;
        }
        int layer = -1;
        if (sscanf(kv.first.c_str(), "blk.%d.", &layer) == 1 && layer < n_layer) {
            continue;
        }
        bytes += (int64_t) ggml_nbytes(t);
    }
    return bytes;
}

static void common_fit_ple_bytes(const llama_model * model, int64_t * ple_bytes, int64_t * embd_bytes) {
    *ple_bytes  = 0;
    *embd_bytes = 0;
    for (const auto & kv : llama_internal_get_tensor_map(model)) {
        const ggml_tensor * t = kv.second;
        if (t == nullptr) {
            continue;
        }
        if (kv.first == "per_layer_token_embd.weight") {
            if (t->buffer != nullptr && ggml_backend_buft_is_device_mapped(ggml_backend_buffer_get_type(t->buffer))) {
                *ple_bytes = (int64_t) ggml_nbytes(t);
            }
        } else if (kv.first == "token_embd.weight") {
            *embd_bytes = (int64_t) ggml_nbytes(t);
        }
    }
}

static std::string common_fit_host_nodes_per_node(const int64_t * node_bytes, const int64_t * node_avail,
        const int * node_ids, size_t n_nodes, int64_t MiB) {
    std::string per_node;
    for (size_t n = 0; n < n_nodes; n++) {
        const int64_t need  = node_bytes[n];
        const int64_t avail = node_avail[n];
        const int64_t gap   = need > avail ? need - avail : 0;
        per_node += (per_node.empty() ? "" : ", ") + std::string("node ") + std::to_string(node_ids[n]) + ": need " +
            std::to_string(need/MiB) + " MiB, have " + std::to_string(avail/MiB) + " MiB, gap " +
            std::to_string(gap/MiB) + " MiB";
    }
    if (per_node.empty()) {
        per_node = "no NUMA node";
    }
    return per_node;
}

static int common_expert_check_host_nodes(
        const std::vector<ggml_backend_dev_t> & devs,
        const std::vector<int> & seq_dev,
        const std::vector<size_t> & seq_size,
        int64_t fixed_mapped, int64_t fixed_pinned,
        bool ple_host_read,
        int64_t * node_bytes, int64_t * node_avail, int * node_ids, size_t * n_nodes,
        int * fail_node, size_t * fail_bytes, int64_t * fail_avail) {
    if (seq_dev.empty()) {
        if (n_nodes != nullptr) {
            *n_nodes = 0;
        }
        return 1;
    }
    if (seq_dev[0] < 0 || (size_t) seq_dev[0] >= devs.size() || devs[(size_t) seq_dev[0]] == nullptr) {
        return 0;
    }
    ggml_backend_dev_t dev = devs[(size_t) seq_dev[0]];
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg == nullptr) {
        return 0;
    }
    typedef int (*ggml_backend_expert_check_host_nodes_t)(
        const int *, const size_t *, size_t, int64_t, int64_t, int64_t *, int64_t *, int *, size_t *, int *, size_t *, int64_t *, int);
    auto check = (ggml_backend_expert_check_host_nodes_t)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_expert_check_host_nodes");
    if (check == nullptr) {
        return 0;
    }
    return check(seq_dev.data(), seq_size.data(), seq_dev.size(), fixed_mapped, fixed_pinned,
        node_bytes, node_avail, node_ids, n_nodes, fail_node, fail_bytes, fail_avail, ple_host_read ? 1 : 0);
}

static int common_expert_host_nodes_fit_query(
        const std::vector<ggml_backend_dev_t> & devs,
        const std::vector<int> & seq_dev,
        const std::vector<size_t> & seq_size,
        int64_t fixed_mapped, int64_t fixed_pinned,
        int64_t * node_need, int64_t * node_avail, int64_t * node_free, int * node_ids, size_t * n_nodes) {
    if (seq_dev.empty()) {
        if (n_nodes != nullptr) {
            *n_nodes = 0;
        }
        return 1;
    }
    if (seq_dev[0] < 0 || (size_t) seq_dev[0] >= devs.size() || devs[(size_t) seq_dev[0]] == nullptr) {
        if (n_nodes != nullptr) {
            *n_nodes = 0;
        }
        return -1;
    }
    ggml_backend_dev_t dev = devs[(size_t) seq_dev[0]];
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg == nullptr) {
        if (n_nodes != nullptr) {
            *n_nodes = 0;
        }
        return -1;
    }
    typedef int (*ggml_backend_host_nodes_fit_query_t)(
        const int *, const size_t *, size_t, int64_t, int64_t, int64_t *, int64_t *, int64_t *, int *, size_t *);
    auto query = (ggml_backend_host_nodes_fit_query_t)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_nodes_fit_query");
    if (query == nullptr) {
        if (n_nodes != nullptr) {
            *n_nodes = 0;
        }
        return -1;
    }
    return query(seq_dev.data(), seq_size.data(), seq_dev.size(), fixed_mapped, fixed_pinned,
        node_need, node_avail, node_free, node_ids, n_nodes);
}

static int64_t common_fit_process_anon_bytes() {
#if defined(__linux__)
    FILE * f = fopen("/proc/self/status", "r");
    if (f == nullptr) {
        return 0;
    }
    int64_t kb = 0;
    char line[256] = {};
    while (fgets(line, sizeof(line), f) != nullptr) {
        long long v = 0;
        if (sscanf(line, "RssAnon: %lld kB", &v) == 1) {
            kb = (int64_t) v;
            break;
        }
    }
    fclose(f);
    return kb * 1024;
#else
    return 0;
#endif
}

static void check_limit(
        const char * func,
        int64_t arena_total, int64_t mapped, int64_t pinned,
        const char * what) {
    constexpr int64_t MiB = 1024*1024;

    const common_admission_paths paths;
    const common_admission_supply supply = common_admission_probe(paths);
    const common_admission_config   config = common_admission_config_from_env();

    common_admission_demand demand;
    demand.committed_bytes = (uint64_t) (arena_total + mapped + pinned);

    demand.resident_bytes   = (uint64_t) (mapped > 0 ? mapped : 0);
    demand.transient        = 0;

    const common_admission_result result = common_admission_check(supply, demand, config);

    LOG_INF("%s: the host memory gate of %s: %s\n", func, what,
        common_admission_detail(supply, result).c_str());

    if (result.verdict == COMMON_ADMISSION_ADMIT) {
        return;
    }

    std::string msg = "the host memory gate refuses " + std::string(what) + ": ";
    msg += result.detail;
    msg += "; ";
    msg += common_admission_detail(supply, result);
    if (result.verdict == COMMON_ADMISSION_DEGRADE) {
        msg += "; " + std::to_string((result.shed_bytes + MiB - 1)/MiB) +
            " MiB have to move to the disk tier (use --expert-disk-gib with a routing profile)";
    }
    msg += "; reduce the context size, use more devices, use a lower quantization"
           " or free the memory of the machine";
    throw std::runtime_error(msg);
}

struct common_fit_host_budget {
    bool        admits  = false;  
    uint64_t    demand  = 0;      
    uint64_t    usable  = 0;      
    uint64_t    deficit = 0;      
    std::string detail;           
};

static common_fit_host_budget common_fit_host_budget_of(
        int64_t arena_total, int64_t mapped, int64_t pinned) {
    common_fit_host_budget budget;

    const common_admission_paths paths;
    const common_admission_supply supply = common_admission_probe(paths);
    const common_admission_config   config = common_admission_config_from_env();

    common_admission_demand demand;
    demand.committed_bytes = (uint64_t) (arena_total + mapped + pinned);
    demand.resident_bytes   = (uint64_t) (mapped > 0 ? mapped : 0);
    demand.transient        = 0;

    const common_admission_result result = common_admission_check(supply, demand, config);

    budget.admits  = result.verdict == COMMON_ADMISSION_ADMIT;
    budget.demand  = result.demand;
    budget.usable  = result.usable;
    budget.deficit = result.deficit;
    budget.detail  = common_admission_detail(supply, result);
    return budget;
}

static bool common_fit_ple_host_read(
        llama_model_params * mparams,
        const std::vector<ggml_backend_dev_t> & devs,
        const std::vector<int> & seq_dev,
        const std::vector<size_t> & seq_size,
        int64_t arena_total,
        int64_t * fixed_mapped, int64_t fixed_pinned,
        int64_t ple_bytes, int64_t embd_bytes, int32_t cache_ram_mib,
        bool decide_only = false) {
    constexpr int64_t MiB = 1024*1024;

    if (ple_bytes <= 0) {
        return false;
    }

    const int64_t fixed_mapped_in = *fixed_mapped;

    constexpr size_t max_nodes = 64;
    int64_t node_need [max_nodes] = {};
    int64_t node_avail[max_nodes] = {};
    int64_t node_free [max_nodes] = {};
    int     node_ids [max_nodes] = {};
    size_t  n_nodes = max_nodes;

    const char * ple_move_reason = "pinned host memory";

    const int fits = common_expert_host_nodes_fit_query(devs, seq_dev, seq_size,
        *fixed_mapped + embd_bytes, fixed_pinned, node_need, node_avail, node_free, node_ids, &n_nodes);
    if (fits != 0) {

        const common_fit_host_budget with_table = common_fit_host_budget_of(
            arena_total, *fixed_mapped + embd_bytes, fixed_pinned);
        if (with_table.admits) {
            return false;
        }
        const common_fit_host_budget without_table = common_fit_host_budget_of(
            arena_total, *fixed_mapped + embd_bytes - ple_bytes, fixed_pinned);
        if (!without_table.admits) {
            LOG_INF("%s: the n-gram table stays in the model file: the placement does not fit into the host memory budget of the machine with or without it (%s)\n",
                __func__, with_table.detail.c_str());
            return false;
        }
        LOG_INF("%s: the n-gram table (%.0f MiB) does not fit into the host memory budget of the machine: %s; without the table the placement fits (%llu bytes of new memory, %llu usable bytes), so the table stays in the model file and is read row by row\n",
            __func__, (double) ple_bytes/MiB, with_table.detail.c_str(),
            (unsigned long long) without_table.demand, (unsigned long long) without_table.usable);

        ple_move_reason = "host memory budget of the machine";
    }

    mparams->ple_host_read = true;
    *fixed_mapped = *fixed_mapped - ple_bytes + embd_bytes;

    std::string per_node;
    for (size_t n = 0; n < n_nodes; n++) {
        const int64_t gap = node_need[n] > node_avail[n] ? node_need[n] - node_avail[n] : 0;
        per_node += (per_node.empty() ? "" : ", ") + std::to_string(node_ids[n]) + ": need " +
            std::to_string(node_need[n]/MiB) + " MiB, have " + std::to_string(node_avail[n]/MiB) +
            " MiB, gap " + std::to_string(gap/MiB) + " MiB";
    }
    if (per_node.empty()) {
        per_node = "no NUMA node";
    }

    LOG_INF("%s: the n-gram table (%.0f MiB) does not fit into the %s: the placement of one node per device needs %s; the table stays in the model file and is read row by row\n",
        __func__, (double) ple_bytes/MiB, ple_move_reason, per_node.c_str());

    int64_t need_total = 0;
    int64_t free_total = 0;
    for (size_t n = 0; n < n_nodes; n++) {
        need_total += node_need[n];

        free_total += node_free[n] >= 0 ? node_free[n] : node_avail[n];
    }
    need_total -= ple_bytes;

    {
        int64_t node_sum = 0;
        for (size_t n = 0; n < n_nodes; n++) {
            node_sum += node_need[n];
        }
        const int64_t expected = common_fit_host_demand(arena_total, fixed_mapped_in + embd_bytes - ple_bytes, fixed_pinned);
        if (node_sum <= 0) {

            LOG_WRN("%s: the NUMA nodes could not take the expert arenas (%s MiB), the host memory of the placement is not accounted for\n",
                __func__, std::to_string(arena_total/MiB).c_str());
        } else if (need_total != expected) {
            throw std::runtime_error(
                "expert store host complement: the host memory accounting does not add up: the nodes need " +
                std::to_string(need_total/MiB) + " MiB, but the expert arenas (" + std::to_string(arena_total/MiB) +
                " MiB), the mapped weights (" + std::to_string(fixed_mapped_in/MiB) + " MiB), the embedding (" +
                std::to_string(embd_bytes/MiB) + " MiB), the pinned buffers (" + std::to_string(fixed_pinned/MiB) +
                " MiB) and the n-gram table (" + std::to_string(ple_bytes/MiB) + " MiB) add up to " +
                std::to_string(expected/MiB) + " MiB; abort");
        }
    }

    if (decide_only) {

        return true;
    }

    const int64_t anon      = common_fit_process_anon_bytes();
    const int64_t cache_ram = cache_ram_mib > 0 ? (int64_t) cache_ram_mib * MiB : 0;
    const int64_t row_cache = 0;
    const int64_t other     = anon + row_cache;
    const int64_t slack     = free_total - need_total - other;
    LOG_TRC("%s: the host memory of the nodes: %.0f MiB free, %.0f MiB pinned host memory, %.0f MiB of it not pinned (%.0f MiB anonymous, %.0f MiB prompt cache, %.0f MiB row cache), %.0f MiB left after the anonymous memory and the row cache\n",
        __func__, (double) free_total/MiB, (double) need_total/MiB, (double) (other + cache_ram)/MiB,
        (double) anon/MiB, (double) cache_ram/MiB, (double) row_cache/MiB, (double) slack/MiB);
    if (cache_ram_mib < 0) {
        LOG_WRN("%s: the prompt cache has no limit, it can take the memory the nodes have left\n", __func__);
    } else if (slack >= 0 && cache_ram > slack) {

        LOG_WRN("%s: the prompt cache of the server can take %.0f MiB, but the nodes have only %.0f MiB left for it: lower --cache-ram\n",
            __func__, (double) cache_ram/MiB, (double) slack/MiB);
    }
    if (slack < 0) {
        LOG_WRN("%s: the host memory of the nodes is %.0f MiB short of what the model needs on top of the pinned host memory\n",
            __func__, (double) (-slack)/MiB);

        if (slack < -(int64_t) (4*1024*1024*1024ll)) {
            throw std::runtime_error(
                "expert store host complement: the host memory of the nodes is " + std::to_string((-slack)/MiB) +
                " MiB short of what the model needs on top of the pinned host memory (" +
                std::to_string(anon/MiB) + " MiB anonymous, " + std::to_string(row_cache/MiB) +
                " MiB row cache) and the prompt cache of the server can take another " +
                std::to_string(cache_ram/MiB) + " MiB; "
                "reduce the context size, use more devices or a lower quantization");
        }
    }
    return true;
}

static void collect_device_memory_breakdown(
        const llama_model * model, const llama_context * ctx, std::vector<llama_device_memory_data> & ret) {
    const size_t nd = llama_model_n_devices(model);
    GGML_ASSERT(ret.size() == nd + 1);

    llama_memory_breakdown memory_breakdown = llama_get_memory_breakdown(ctx);

    for (const auto & [buft, mb] : memory_breakdown) {
        if (common_buft_is_device_expert(buft)) {

            size_t slot_bytes = 0;
            size_t host_bytes = 0;
            size_t stage_bytes = 0;
            const bool allocated = common_expert_get_allocation(buft, &slot_bytes, &host_bytes, &stage_bytes);
            if (allocated) {
                ret.back().mb.model += host_bytes;
                ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
                for (size_t i = 0; i < nd; i++) {
                    if (dev == llama_model_get_device(model, i)) {
                        ret[i].mb.model += slot_bytes + stage_bytes;
                        break;
                    }
                }
            } else {

                ret.back().mb.model   += mb.model;
                ret.back().mb.context += mb.context;
                ret.back().mb.compute += mb.compute;
                ret.back().mb.compute_prefill += mb.compute_prefill;
                ret.back().mb.compute_decode  += mb.compute_decode;
            }
            continue;
        }
        if (common_buft_is_host_memory(buft)) {

            ret.back().mb.model   += mb.model;
            ret.back().mb.context += mb.context;
            ret.back().mb.compute += mb.compute;
            ret.back().mb.compute_prefill += mb.compute_prefill;
            ret.back().mb.compute_decode  += mb.compute_decode;
            continue;
        }

        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (!dev) {
            continue;
        }
        for (size_t i = 0; i < nd; i++) {
            if (dev == llama_model_get_device(model, i)) {
                ret[i].mb.model   += mb.model;
                ret[i].mb.context += mb.context;
                ret[i].mb.compute += mb.compute;

                ret[i].mb.compute_prefill += mb.compute_prefill;
                ret[i].mb.compute_decode  += mb.compute_decode;
                break;
            }
        }
    }
}

 static std::vector<llama_device_memory_data> common_get_device_memory_data_impl(
        const char * path_model,
        const llama_model_params * mparams,
        const llama_context_params * cparams,
        std::vector<ggml_backend_dev_t> & devs,
        uint32_t & hp_ngl,
        uint32_t & hp_n_ctx_train,
        uint32_t & hp_n_expert,
        uint32_t & hp_n_expert_used,
        ggml_log_level log_level,
        std::vector<common_expert_tensor> * expert_tensors = nullptr,
        const common_fit_extra_model * extra = nullptr,
        std::vector<llama_device_memory_data> * extra_mem = nullptr,
        std::vector<ggml_backend_dev_t> * extra_devs = nullptr,
        common_fit_host_account * account = nullptr) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } original_logger;
        ggml_log_level min_level; // prints below this log level go to debug log
    };
    user_data_t ud;
    llama_log_get(&ud.original_logger.callback, &ud.original_logger.user_data);
    ud.min_level = log_level;

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        const ggml_log_level level_eff = level >= ud->min_level ? level : GGML_LOG_LEVEL_DEBUG;
        ud->original_logger.callback(level_eff, text, ud->original_logger.user_data);
    }, &ud);

    llama_model_params mparams_copy = *mparams;
    mparams_copy.no_alloc  = true;
    mparams_copy.load_mode = LLAMA_LOAD_MODE_NONE;

    llama_model * model = llama_model_load_from_file(path_model, mparams_copy);
    if (model == nullptr) {
        llama_log_set(ud.original_logger.callback, ud.original_logger.user_data);
        throw std::runtime_error("failed to load model");
    }

    llama_context * ctx = llama_init_from_model(model, *cparams);
    if (ctx == nullptr) {
        llama_model_free(model);
        llama_log_set(ud.original_logger.callback, ud.original_logger.user_data);
        throw std::runtime_error("failed to create llama_context from model");
    }

    const size_t nd = llama_model_n_devices(model);
    std::vector<llama_device_memory_data> ret(nd + 1);

    collect_device_memory_breakdown(model, ctx, ret);
    if (rank_snapshot_output && mparams_copy.split_mode == LLAMA_SPLIT_MODE_LAYER) {
        rank_snapshot_output->clear();
        const auto breakdown = llama_get_memory_breakdown(ctx);
        const int64_t n_exp = llama_model_n_expert(model);
        for (size_t i = 0; i < nd; ++i) {
            auto dev = llama_model_get_device(model, i);
            size_t free = 0, total = 0;
            ggml_backend_dev_memory(dev, &free, &total);
            int64_t fixed = 0;
            int64_t expert_bytes = 0;
            for (const auto & entry : breakdown) {
                const auto buft = entry.first;
                if (ggml_backend_buft_get_device(buft) == dev) {
                    if (common_buft_is_device_expert(buft)) {
                        expert_bytes += int64_t(entry.second.model);
                    } else if (!common_buft_is_host_memory(buft)) {
                        fixed += int64_t(entry.second.model);
                    }
                }
            }

            rank_snapshot_output->push_back({dev, size_t(-1), int64_t(free), fixed,
                    int64_t(ret[i].mb.context), int64_t(ret[i].mb.compute), 0, 0, 0, 0, common_comm_memory(dev),
                    int64_t(ret[i].mb.compute_decode), expert_bytes, n_exp});
        }
    }

    int64_t fixed_mapped = 0;
    int64_t fixed_pinned = 0;
    std::vector<common_fit_fixed_tensor> breakdown;
    if (account != nullptr) {
        common_fit_host_fixed(llama_model_get_device(model, 0), model, ctx, nullptr,
            &fixed_mapped, &fixed_pinned, &breakdown);
    }

    int64_t ple_bytes  = 0;
    int64_t embd_bytes = 0;
    common_fit_ple_bytes(model, &ple_bytes, &embd_bytes);

    {
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (cpu_dev == nullptr) {
            throw std::runtime_error("no CPU backend found");
        }
        size_t free;
        size_t total;
        ggml_backend_dev_memory(cpu_dev, &free, &total);
        ret.back().free  = free;
        ret.back().total = total;
    }
    for (size_t i = 0; i < nd; i++) {
        ggml_backend_dev_t dev = llama_model_get_device(model, i);

        size_t free;
        size_t total;
        ggml_backend_dev_memory(dev, &free, &total);

        // Some non-GPU accelerator backends, such as BLAS, report 0/0 and rely on
        // the host-memory fallback. For GPU-like backends, keep 0/0 so --fit does
        // not assign anything to a device with an unknown memory budget.
        if (free == 0 && total == 0) {
            const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                LOG_WRN("%s: device %s did not report memory; --fit will not use it\n",
                        __func__, ggml_backend_dev_name(dev));
            } else {
                free  = ret.back().free;
                total = ret.back().total;
            }
        }
        ret[i].free  = free;
        ret[i].total = total;
    }

    devs.clear();
    for (int i = 0; i < llama_model_n_devices(model); i++) {
        devs.push_back(llama_model_get_device(model, i));
    }

    hp_ngl         = llama_model_n_layer(model);
    if (mparams->load_mtp) {
        hp_ngl    += llama_model_n_layer_nextn(model);
    }
    hp_n_ctx_train = llama_model_n_ctx_train(model);
    hp_n_expert    = llama_model_n_expert(model);
    hp_n_expert_used = llama_model_n_expert_used(model);

    common_memory_breakdown_print(ctx);

    if (expert_tensors != nullptr) {

        expert_tensors->clear();
        for (const auto & [name, t] : llama_internal_get_tensor_map(model)) {
            if (t == nullptr || (t->flags & GGML_TENSOR_FLAG_EXPERT) == 0) {
                continue;
            }
            if (t->view_src != nullptr || t->ne[2] <= 1) {
                continue;
            }
            if (!ggml_is_quantized(t->type) && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_BF16) {
                continue;
            }
            const int layer = common_expert_tensor_layer(name);
            if (layer < 0) {
                continue;
            }
            expert_tensors->push_back({ layer, 0, t->ne[2], (size_t) t->nb[2], t->type, t->ne[0], ggml_expert_kind_of_name(name.c_str()) });
        }
    }

    if (extra != nullptr && extra_mem != nullptr) {
        llama_model_params mparams_extra = *extra->mparams;
        mparams_extra.no_alloc      = true;
        mparams_extra.load_mode     = LLAMA_LOAD_MODE_NONE;
        mparams_extra.model_shared  = model;

        llama_model * model_extra = llama_model_load_from_file(extra->path_model, mparams_extra);
        if (model_extra == nullptr) {
            llama_free(ctx);
            llama_log_set(ud.original_logger.callback, ud.original_logger.user_data);
            throw std::runtime_error(std::string("failed to load the extra model '") + extra->path_model + "'");
        }

        extra->cparams->ctx_other = ctx;

        if (extra->h_sink_rows > 0) {
            extra->cparams->n_h_sink_rows = extra->h_sink_rows;
        }

        llama_context * ctx_extra = llama_init_from_model(model_extra, *extra->cparams);
        if (ctx_extra == nullptr) {
            llama_model_free(model_extra);
            llama_free(ctx);
            llama_log_set(ud.original_logger.callback, ud.original_logger.user_data);
            throw std::runtime_error(std::string("failed to create llama_context from the extra model '") + extra->path_model + "'");
        }

        const size_t nd_extra = llama_model_n_devices(model_extra);
        std::vector<llama_device_memory_data> ret_extra(nd_extra + 1);

        collect_device_memory_breakdown(model_extra, ctx_extra, ret_extra);

        if (account != nullptr) {
            int64_t draft_mapped = 0;
            int64_t draft_pinned = 0;
            common_fit_host_fixed(llama_model_get_device(model_extra, 0), model_extra, ctx_extra,
                nullptr, &draft_mapped, &draft_pinned);
            fixed_pinned += draft_pinned;
            if (extra->mtp_host) {
                fixed_pinned += extra_bytes(model, model_extra);
            }
        }

        {
            const size_t sink_row = (size_t) llama_model_n_embd(model) * sizeof(float);

            if (extra->dflash_sink) {
                const uint32_t n_lids = llama_model_target_layer_ids_n(model_extra);
                const bool layer_moe = hp_n_expert > 0 && mparams->split_mode == LLAMA_SPLIT_MODE_LAYER;
                if (layer_moe) {
                    try {
                        const auto * ids = llama_model_target_layer_ids(model_extra);
                        if (ids == nullptr || n_lids == 0 || std::any_of(ids, ids + n_lids, [&](int32_t id) {
                                return id < 0 || id >= llama_model_n_layer(model);
                            })) {
                            throw std::runtime_error("DFlash: invalid target layer IDs for memory fit");
                        }
                        std::vector<uint32_t> layers(ids, ids + n_lids);
                        for (auto layer : layers) {
                            llama_set_embeddings_layer_inp(ctx, layer, true);
                        }
                        if (!llama_enable_layer_inp_sink(ctx, layers.data(), n_lids)) {
                            throw std::runtime_error("DFlash: could not model target layer input sink");
                        }
                        llama_reserve(ctx);
                        std::vector<llama_device_memory_data> with_sink(nd + 1);
                        collect_device_memory_breakdown(model, ctx, with_sink);
                        for (size_t i = 0; i < ret.size(); ++i) {
                            ret[i].mb = with_sink[i].mb;
                        }
                    } catch (...) {
                        llama_free(ctx_extra);
                        llama_model_free(model_extra);
                        llama_free(ctx);
                        llama_model_free(model);
                        extra->cparams->ctx_other = nullptr;
                        llama_log_set(ud.original_logger.callback, ud.original_logger.user_data);
                        throw;
                    }
                } else {
                    ret[0].mb.context += sink_row * n_lids * cparams->n_batch;
                }
                ret_extra[0].mb.context += sink_row * n_lids * extra->cparams->n_ubatch;
            }

            if (extra->h_sink_rows > 0) {

                const size_t row = (size_t) llama_model_n_embd_out(model) * sizeof(float);
                ret[nd > 0 ? nd - 1 : 0].mb.context +=
                    row * ((size_t) cparams->n_batch + extra->h_sink_rows);
            }
        }

        llama_free(ctx_extra);
        if (extra_devs != nullptr) {
            extra_devs->clear();
            for (size_t i = 0; i < nd_extra; i++) {
                extra_devs->push_back(llama_model_get_device(model_extra, i));
            }
        }
        llama_model_free(model_extra);

        *extra_mem = std::move(ret_extra);
    }

    if (extra != nullptr) {

        extra->cparams->ctx_other = nullptr;
    }
    if (account != nullptr) {
        account->mapped = fixed_mapped;
        account->pinned = fixed_pinned;
        account->ple    = ple_bytes;
        account->embd   = embd_bytes;
        account->valid  = true;

        LOG_TRC("%s: host fixed measurement #%llu: the plan has n_gpu_layers %d, placement %s, mapped %.1f MiB, pinned %.1f MiB, n-gram table %.1f MiB, embedding %.1f MiB\n",
                __func__, (unsigned long long) account->id, mparams_copy.n_gpu_layers,
                account->placement.empty() ? "none" : account->placement.c_str(),
                (double) fixed_mapped/1048576.0, (double) fixed_pinned/1048576.0,
                (double) ple_bytes/1048576.0, (double) embd_bytes/1048576.0);
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_log_set(ud.original_logger.callback, ud.original_logger.user_data);

    return ret;
}

common_device_memory_data_vec common_get_device_memory_data(
        const char * path_model,
        const llama_model_params * mparams,
        const llama_context_params * cparams,
        std::vector<ggml_backend_dev_t> & devs,
        uint32_t & hp_ngl,
        uint32_t & hp_n_ctx_train,
        uint32_t & hp_n_expert,
        ggml_log_level log_level) {
    uint32_t hp_n_expert_used = 0;
    std::vector<llama_device_memory_data> impl = common_get_device_memory_data_impl(
            path_model, mparams, cparams, devs, hp_ngl, hp_n_ctx_train, hp_n_expert, hp_n_expert_used, log_level);

    common_device_memory_data_vec ret(impl.size());
    for (size_t i = 0; i < impl.size(); i++) {
        ret[i].total   = impl[i].total;
        ret[i].free    = impl[i].free;
        ret[i].model   = impl[i].mb.model;
        ret[i].context = impl[i].mb.context;
        ret[i].compute = impl[i].mb.compute;
    }
    return ret;
}

void common_fit_log_memory_stage(const struct llama_model * model, const char * stage) {
    if (model == nullptr || stage == nullptr) {
        common_fit_log_memory_stage_devs(nullptr, 0, nullptr);
        return;
    }

    const int nd = llama_model_n_devices(model);
    if (nd <= 0) {
        return;
    }

    std::vector<ggml_backend_dev_t> devs;
    for (int i = 0; i < nd; i++) {
        ggml_backend_dev_t dev = llama_model_get_device(model, i);
        if (ggml_backend_dev_is_meta(dev)) {
            for (size_t j = 0; j < ggml_backend_meta_dev_n_devs(dev); j++) {
                devs.push_back(ggml_backend_meta_dev_simple_dev(dev, j));
            }
        } else {
            devs.push_back(dev);
        }
    }
    common_fit_log_memory_stage_devs(devs.data(), (int) devs.size(), stage);
}

void common_fit_log_host_resident_pools(const struct llama_model * model) {
    if (model == nullptr) {
        return;
    }

    std::vector<ggml_backend_dev_t> devs;
    const int nd = llama_model_n_devices(model);
    for (int i = 0; i < nd; i++) {
        ggml_backend_dev_t dev = llama_model_get_device(model, i);
        if (ggml_backend_dev_is_meta(dev)) {
            for (size_t j = 0; j < ggml_backend_meta_dev_n_devs(dev); j++) {
                devs.push_back(ggml_backend_meta_dev_simple_dev(dev, j));
            }
        } else {
            devs.push_back(dev);
        }
    }
    if (devs.empty()) {
        return;
    }

    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(devs[0]);
    if (reg == nullptr) {
        return;
    }
    typedef int (*ggml_backend_cuda_host_resident_pools_t)(char *, size_t);
    auto pools = (ggml_backend_cuda_host_resident_pools_t)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_resident_pools");
    if (pools == nullptr) {
        return;
    }

    char buf[2048];
    const int n = pools(buf, sizeof(buf));
    if (n <= 0) {
        return;
    }
    LOG_INF("%s: %s\n", __func__, buf);
}

void common_fit_log_memory_stage_devs(struct ggml_backend_device ** devs, int nd, const char * stage) {
    static std::vector<size_t> prev_free;
    static std::vector<size_t> ref_free;
    static int64_t             sum_growth = 0;

    if (devs == nullptr || stage == nullptr) {
        prev_free.clear();
        ref_free.clear();
        sum_growth = 0;
        return;
    }

    if (nd <= 0 || common_log_get_verbosity_thold() < LOG_LEVEL_TRACE) {
        return;
    }

    std::vector<size_t> cur_free((size_t) nd, 0);
    for (int i = 0; i < nd; i++) {
        size_t free = 0;
        size_t total = 0;
        ggml_backend_dev_memory(devs[i], &free, &total);
        cur_free[(size_t) i] = free;
    }
    if (ref_free.size() != (size_t) nd) {
        ref_free = cur_free;
    }

    int64_t stage_growth = 0;
    for (int i = 0; i < nd; i++) {
        const int64_t growth = prev_free.size() == (size_t) nd ? (int64_t) prev_free[(size_t) i] - (int64_t) cur_free[(size_t) i] : 0;
        const int64_t growth_ref = (int64_t) ref_free[(size_t) i] - (int64_t) cur_free[(size_t) i];
        stage_growth += growth;
        LOG_TRC("%s: stage '%s' device %d (%s): free %.0f MiB, %+.0f MiB since the previous stage, %+.0f MiB since the reference sample\n",
            __func__, stage, i, ggml_backend_dev_name(devs[i]),
            (double) cur_free[(size_t) i] / 1024.0 / 1024.0, (double) growth / 1024.0 / 1024.0,
            (double) growth_ref / 1024.0 / 1024.0);
    }
    sum_growth += stage_growth;
    LOG_TRC("%s: stage '%s': device free memory changed by %+.0f MiB (%.0f MiB since the reference sample)\n",
        __func__, stage, (double) stage_growth / 1024.0 / 1024.0, (double) sum_growth / 1024.0 / 1024.0);

    prev_free = std::move(cur_free);
}

 static void common_fit_ep(
        const char * path_model, struct llama_model_params * mparams, struct llama_context_params * cparams,
        const size_t * margins_raw, bool margins_set, enum ggml_log_level log_level,
        int32_t cache_ram_mib, const common_fit_extra_model * extra) {
    constexpr int64_t MiB = 1024*1024;

    llama_model_params mparams_copy = *mparams;
    mparams_copy.no_alloc  = true;
    mparams_copy.load_mode = LLAMA_LOAD_MODE_NONE;

    llama_model * model = llama_model_load_from_file(path_model, mparams_copy);
    if (model == nullptr) {
        throw common_params_fit_exception("failed to load model");
    }

    const int hp_neu = llama_model_n_expert_used(model);

    struct domain_range { ggml_backend_dev_t dev; size_t first, count; size_t index; };
    std::vector<domain_range> rank_rows;
    std::vector<ggml_backend_dev_t> simple_devs;
    for (int32_t i = 0; i < llama_model_n_devices(model); ++i) {
        auto meta_dev = llama_model_get_device(model, i);
        if (!ggml_backend_dev_is_meta(meta_dev)) {
            llama_model_free(model);
            throw common_params_fit_exception("expert parallel fit requires Meta groups");
        }
        const size_t width = ggml_backend_meta_dev_n_devs(meta_dev);
        rank_rows.push_back({meta_dev, simple_devs.size(), width, size_t(i)});
        for (size_t j = 0; j < width; ++j) {
            simple_devs.push_back(ggml_backend_meta_dev_simple_dev(meta_dev, j));
        }
    }

    auto tensor_domain = [&](const ggml_tensor * t) -> domain_range {
        if (rank_rows.size() == 1) { return rank_rows.front(); }
        if (t->buffer) {
            auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer));
            for (const auto & group_index : rank_rows) { if (group_index.dev == dev) { return group_index; } }
        }
        throw common_params_fit_exception(std::string("no physical device set for tensor: ") + t->name);
    };

    auto split_state_for = [&](const ggml_tensor * t, const domain_range & group_index) {
        return llama_model_tensor_split_state_domain(model, t, (int) group_index.index);
    };
    const size_t nd = simple_devs.size();
    if (nd < 1) {
        llama_model_free(model);
        throw common_params_fit_exception("expert parallel fit needs a meta device with at least one simple device, abort");
    }

    common_comm_memory_reset(simple_devs[0]);
    if (local_scope && rank_rows.size() > 1) {
        llama_single_cell(*model, cparams->n_ubatch ? cparams->n_ubatch : cparams->n_batch, nd);
    }

    llama_context * ctx = llama_init_from_model(model, *cparams);
    if (ctx == nullptr) {
        llama_model_free(model);
        throw common_params_fit_exception("failed to create llama_context from model");
    }

    llama_internal_comm_connect(ctx);

    std::vector<ggml_backend_buffer_type_t> expert_bufts(nd, nullptr);
    for (size_t j = 0; j < nd; j++) {
        expert_bufts[j] = common_dev_expert_buft(simple_devs[j]);
        if (expert_bufts[j] == nullptr) {
            llama_free(ctx);
            llama_model_free(model);
            throw common_params_fit_exception("device " + std::to_string(j) +
                " has no expert buffer type, expert parallelism needs the expert store on every device, abort");
        }
    }

    const int repeating = llama_model_n_layer(model);
    const bool two_domains = rank_rows.size() == 2;
    std::vector<size_t> domain_layer_cost(two_domains ? size_t(repeating)*nd : 0, 0);
    std::vector<size_t> expert_cost(two_domains ? size_t(repeating)*nd : 0, 0);
    std::vector<int64_t> dev_model(nd, 0);

    auto account_layer = [&](const ggml_tensor * t, const domain_range & group_index, int layer_index,
                             const ggml_backend_meta_split_state & ss) {
        if (!two_domains || layer_index < 0 || layer_index >= repeating) { return; }
        const int64_t ne_axis = (ss.axis >= 0 && ss.axis < GGML_MAX_DIMS) ? t->ne[ss.axis] : 0;
        const int64_t nbytes  = (int64_t) ggml_nbytes(t);
        for (size_t g = 0; g < rank_rows.size(); ++g) {
            const ggml_backend_meta_split_state sg = g == group_index.index ? ss
                : llama_model_tensor_split_state_domain(model, t, (int) g);
            const size_t width = rank_rows[g].count;
            for (size_t j = 0; j < width; ++j) {
                int64_t bytes = nbytes;
                if (ne_axis > 0 && sg.axis >= 0 && sg.axis < GGML_MAX_DIMS) {
                    int64_t ne_j = 0;
                    for (size_t s = 0; s < sg.n_segments; ++s) {
                        ne_j += sg.ne[s*width + j] * sg.nr[s];
                    }
                    bytes = nbytes * ne_j / ne_axis;
                }
                domain_layer_cost[size_t(layer_index)*nd + rank_rows[g].first + j] += size_t(bytes);
            }
        }
    };

    int64_t mapped_host = 0;
    for (const auto & kv : llama_internal_get_tensor_map(model)) {
        const ggml_tensor * t = kv.second;
        if (t == nullptr || t->view_src != nullptr || ggml_nelements(t) == 0) {
            continue;
        }
        if ((t->flags & GGML_TENSOR_FLAG_EXPERT) != 0) {
            continue;
        }
        if (t->buffer != nullptr && ggml_backend_buft_is_device_mapped(ggml_backend_buffer_get_type(t->buffer))) {
            continue;
        }
        if (t->buffer == nullptr || common_buft_is_host_memory(ggml_backend_buffer_get_type(t->buffer))) {
            continue;
        }
        const auto group_index = tensor_domain(t);
        const ggml_backend_meta_split_state ss = split_state_for(t, group_index);
        int layer_index = -1;
        if (two_domains) { sscanf(t->name,"blk.%d.",&layer_index); }
        if (!(ss.axis >= 0 && ss.axis < GGML_MAX_DIMS)) {

            for (size_t j = 0; j < group_index.count; j++) {
                dev_model[group_index.first+j] += (int64_t) ggml_nbytes(t);
            }
            account_layer(t, group_index, layer_index, ss);
            continue;
        }
        const int64_t ne_axis = t->ne[ss.axis];
        if (ne_axis <= 0) {
            continue;
        }
        for (size_t j = 0; j < group_index.count; j++) {
            int64_t ne_j = 0;
            for (size_t s = 0; s < ss.n_segments; s++) {
                ne_j += ss.ne[s*group_index.count + j] * ss.nr[s];
            }
            const int64_t bytes = (int64_t) ggml_nbytes(t) * ne_j / ne_axis;
            dev_model[group_index.first+j] += bytes;
        }
        account_layer(t, group_index, layer_index, ss);
    }

    struct ep_tensor { int layer; std::vector<int64_t> expert_base; std::vector<int64_t> n_expert; std::vector<size_t> blob_bytes; ggml_type type; std::vector<int64_t> ne0; int kind; };
    std::vector<ep_tensor> expert_tensors;
    for (const auto & kv : llama_internal_get_tensor_map(model)) {
        const ggml_tensor * t = kv.second;
        if (t == nullptr || (t->flags & GGML_TENSOR_FLAG_EXPERT) == 0) {
            continue;
        }
        if (t->view_src != nullptr || t->ne[2] <= 1) {
            continue;
        }
        if (!ggml_is_quantized(t->type) && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_BF16) {
            continue;
        }
        const int layer = common_expert_tensor_layer(kv.first);
        if (layer < 0) {
            continue;
        }
        const auto group_index = tensor_domain(t);
        const ggml_backend_meta_split_state ss = split_state_for(t, group_index);
        if (two_domains && layer >= 0 && layer < repeating && ss.axis >= 0 && ss.axis < GGML_MAX_DIMS) {

            const int64_t ne_axis = t->ne[ss.axis];
            const int64_t nbytes  = (int64_t) ggml_nbytes(t);
            if (ne_axis > 0) {
                for (size_t g = 0; g < rank_rows.size(); ++g) {
                    const ggml_backend_meta_split_state sg = g == group_index.index ? ss
                        : llama_model_tensor_split_state_domain(model, t, (int) g);
                    for (size_t j = 0; j < rank_rows[g].count; ++j) {
                        int64_t ne_j = 0;
                        for (size_t s = 0; s < sg.n_segments; ++s) {
                            ne_j += sg.ne[s*rank_rows[g].count + j] * sg.nr[s];
                        }
                        expert_cost[size_t(layer)*nd + rank_rows[g].first + j] += size_t(nbytes * ne_j / ne_axis);
                    }
                }
            }
        }
        const bool width_split = rank_rows.size() == 2 &&
            (ss.axis == GGML_BACKEND_SPLIT_AXIS_0 || ss.axis == GGML_BACKEND_SPLIT_AXIS_1);
        if (!width_split && ss.axis != GGML_BACKEND_SPLIT_AXIS_2) {
            throw common_params_fit_exception("unsupported expert split for " + kv.first);
        }
        std::vector<size_t> blob(nd, t->nb[2]);
        std::vector<int64_t> ne0(nd, t->ne[0]);
        std::vector<int64_t> n_expert(nd, 0);
        std::vector<int64_t> expert_base(nd, 0);
        int64_t prefix = 0;
        for (size_t j = 0; j < group_index.count; j++) {
            int64_t ne_j = 0;
            for (size_t s = 0; s < ss.n_segments; s++) {
                ne_j += ss.ne[s*group_index.count + j] * ss.nr[s];
            }
            if (width_split) {
                const size_t d = group_index.first+j;
                ne0[d] = ss.axis == GGML_BACKEND_SPLIT_AXIS_0 ? ne_j : t->ne[0];
                const int64_t rows = ss.axis == GGML_BACKEND_SPLIT_AXIS_1 ? ne_j : t->ne[1];
                if (ne0[d] % ggml_blck_size(t->type) || rows <= 0 || ne0[d] <= 0) {
                    throw common_params_fit_exception("invalid quantized FF slice for " + kv.first);
                }
                blob[d] = ggml_row_size(t->type, ne0[d]) * rows;
                n_expert[d] = t->ne[2];
                LOG_INF("expert FF slice: %s rank %zu shape %lld x %lld bytes/slot %zu experts %lld\n", t->name, d,
                        (long long)ne0[d], (long long)rows, blob[d], (long long)n_expert[d]);
                continue;
            }
            n_expert[group_index.first+j]   = ne_j;
            expert_base[group_index.first+j] = prefix;
            prefix += ne_j;
        }
        expert_tensors.push_back({ layer, std::move(expert_base), std::move(n_expert), std::move(blob), t->type, std::move(ne0),
            ggml_expert_kind_of_name(kv.first.c_str()) });
    }

    std::set<const ggml_tensor *> counted;
    std::vector<int64_t> ctx_dev(nd, 0);
    for (const auto & kv : llama_internal_get_memory_tensors(ctx)) {
        const ggml_tensor * t = kv.second;
        if (t == nullptr || t->view_src != nullptr || ggml_nelements(t) == 0) {
            continue;
        }
        if (t->buffer == nullptr || common_buft_is_host_memory(ggml_backend_buffer_get_type(t->buffer))) {
            continue;
        }
        if (!counted.insert(t).second) {
            continue;
        }
        const auto group_index = tensor_domain(t);
        const ggml_backend_meta_split_state ss = split_state_for(t, group_index);
        if (!(ss.axis >= 0 && ss.axis < GGML_MAX_DIMS)) {

            for (size_t j = 0; j < group_index.count; j++) {
                ctx_dev[group_index.first+j] += (int64_t) ggml_nbytes(t);
            }
            continue;
        }
        const int64_t ne_axis = t->ne[ss.axis];
        if (ne_axis <= 0) {
            continue;
        }
        for (size_t j = 0; j < group_index.count; j++) {
            int64_t ne_j = 0;
            for (size_t s = 0; s < ss.n_segments; s++) {
                ne_j += ss.ne[s*group_index.count + j] * ss.nr[s];
            }
            ctx_dev[group_index.first+j] += (int64_t) ggml_nbytes(t) * ne_j / ne_axis;
        }
    }

    std::vector<int64_t> compute_dev(nd), draft_compute_dev(nd), prefill_dev(nd), decode_dev(nd);
    auto charge_compute = [&](ggml_backend_buffer_type_t buft, int64_t bytes, std::vector<int64_t> & ledger) {
        auto dev = ggml_backend_buft_get_device(buft);
        if (dev && ggml_backend_dev_is_meta(dev)) {
            for (size_t r=0; r<ggml_backend_meta_dev_n_devs(dev); ++r) {
                auto it = std::find(simple_devs.begin(), simple_devs.end(), ggml_backend_meta_dev_simple_dev(dev,r));
                if (it != simple_devs.end()) { ledger[it-simple_devs.begin()] += bytes; }
            }
        } else {
            auto it = std::find(simple_devs.begin(), simple_devs.end(), dev);
            if (it != simple_devs.end()) { ledger[it-simple_devs.begin()] += bytes; }
        }
    };
    int64_t compute_total = 0;
    int64_t compute_prefill_total = 0;
    {
        const llama_memory_breakdown mb = llama_get_memory_breakdown(ctx);
        for (const auto & [buft, data] : mb) {
            if (common_buft_is_host_memory(buft)) {

                continue;
            }
            compute_total         += (int64_t) data.compute;
            charge_compute(buft, data.compute, compute_dev);
            charge_compute(buft, data.compute_prefill, prefill_dev);
            charge_compute(buft, data.compute_decode, decode_dev);
            compute_prefill_total += (int64_t) data.compute_prefill;
        }
    }

    size_t first_range = common_fit_uses_full_budget() ? (size_t) compute_prefill_total : 0;

    std::vector<int64_t> dev_draft(nd, 0);
    std::vector<int64_t> draft_ctx_dev(nd, 0);
    int64_t draft_compute_total  = 0;
    int64_t sinks_total = 0;
    int64_t output_sink = 0;
    const auto sink_bytes = [&](size_t rank) {
        return sinks_total + (rank >= rank_rows.back().first ? output_sink : 0);
    };
    int64_t pinned_host          = 0;
    bool    host_fixed_counted   = false;
    if (extra != nullptr) {

        extra->cparams->n_ctx = cparams->n_ctx;

        llama_model_params mparams_extra = *extra->mparams;
        mparams_extra.no_alloc       = true;
        mparams_extra.load_mode      = LLAMA_LOAD_MODE_NONE;
        mparams_extra.model_shared   = model;
        mparams_extra.no_expert_store = true;

        llama_model * model_extra = llama_model_load_from_file(extra->path_model, mparams_extra);
        if (model_extra == nullptr) {
            llama_free(ctx);
            llama_model_free(model);
            throw common_params_fit_exception(std::string("failed to load the extra model '") + extra->path_model + "'");
        }

        if (extra->dflash_sink) {
            const int32_t * lids = llama_model_target_layer_ids(model_extra);
            const uint32_t  n_lids = llama_model_target_layer_ids_n(model_extra);
            if (lids != nullptr && n_lids > 0) {
                const int64_t compute_before = compute_total;

                for (uint32_t i = 0; i < n_lids; i++) {
                    llama_set_embeddings_layer_inp(ctx, (uint32_t) lids[i], true);
                }
                llama_reserve(ctx);

                compute_total = 0;
                std::fill(compute_dev.begin(), compute_dev.end(), 0);
                std::fill(prefill_dev.begin(), prefill_dev.end(), 0);
                compute_prefill_total = 0;
                {
                    const llama_memory_breakdown mb = llama_get_memory_breakdown(ctx);
                    for (const auto & [buft, data] : mb) {
                        if (common_buft_is_host_memory(buft)) {
                            continue;
                        }
                        compute_total         += (int64_t) data.compute;
            charge_compute(buft, data.compute, compute_dev);
                    charge_compute(buft, data.compute_prefill, prefill_dev);
            charge_compute(buft, data.compute_decode, decode_dev);
                        compute_prefill_total += (int64_t) data.compute_prefill;
                    }
                }

                first_range  = common_fit_uses_full_budget() ? (size_t) compute_prefill_total : 0;

                LOG_TRC("%s: DFlash layer-input extraction: target compute %.2f -> %.2f MiB (%.2f MiB more)\n",
                        __func__, (double) compute_before/MiB, (double) compute_total/MiB,
                        (double) (compute_total - compute_before)/MiB);
            }
        }

        extra->cparams->ctx_other = ctx;
        if (extra->h_sink_rows > 0) {
            extra->cparams->n_h_sink_rows = extra->h_sink_rows;
        }

        llama_context * ctx_extra = llama_init_from_model(model_extra, *extra->cparams);
        if (ctx_extra == nullptr) {
            extra->cparams->ctx_other = nullptr;
            llama_model_free(model_extra);
            llama_free(ctx);
            llama_model_free(model);
            throw common_params_fit_exception(std::string("failed to create llama_context from the extra model '") + extra->path_model + "'");
        }

        auto charge_draft = [&](const ggml_tensor * t, std::vector<int64_t> & ledger) {
            auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer));
            if (!dev) {
                throw common_params_fit_exception("draft tensor buffer has no device");
            }
            const bool meta = ggml_backend_dev_is_meta(dev);
            const size_t width = meta ? ggml_backend_meta_dev_n_devs(dev) : 1;
            const int domain_index = meta ? ggml_backend_meta_dev_domain(dev) : -1;
            const auto ss = domain_index >= 0 ? llama_model_tensor_split_state_domain(model_extra, t, domain_index)
                                              : llama_model_tensor_split_state(model_extra, t);
            for (size_t rank = 0; rank < width; ++rank) {
                auto member = meta ? ggml_backend_meta_dev_simple_dev(dev, rank) : dev;
                auto it = std::find(simple_devs.begin(), simple_devs.end(), member);
                if (it == simple_devs.end()) {
                    throw common_params_fit_exception("draft tensor device is absent from the physical ledger");
                }
                int64_t bytes = ggml_nbytes(t);
                if (meta && ss.axis >= 0 && ss.axis < GGML_MAX_DIMS && t->ne[ss.axis] > 0) {
                    int64_t extent = 0;
                    for (size_t seg = 0; seg < ss.n_segments; ++seg) {
                        extent += ss.ne[seg*width + rank] * ss.nr[seg];
                    }
                    bytes = bytes * extent / t->ne[ss.axis];
                }
                ledger[it - simple_devs.begin()] += bytes;
            }
        };

        const auto & map_main = llama_internal_get_tensor_map(model);
        for (const auto & kv : llama_internal_get_tensor_map(model_extra)) {
            const ggml_tensor * t = kv.second;
            if (t == nullptr || t->view_src != nullptr || ggml_nelements(t) == 0) {
                continue;
            }
            if (t->buffer == nullptr || common_buft_is_host_memory(ggml_backend_buffer_get_type(t->buffer))) {
                continue;
            }
            bool aliased = false;
            for (const auto & kv_main : map_main) {
                if (kv_main.first == kv.first && kv_main.second == t) {
                    aliased = true;
                    break;
                }
            }
            if (aliased) {
                continue;
            }
            charge_draft(t, dev_draft);
        }

        for (const auto & kv : llama_internal_get_memory_tensors(ctx_extra)) {
            const ggml_tensor * t = kv.second;
            if (t == nullptr || t->view_src != nullptr || ggml_nelements(t) == 0) {
                continue;
            }
            if (t->buffer == nullptr || common_buft_is_host_memory(ggml_backend_buffer_get_type(t->buffer))) {
                continue;
            }
            if (!counted.insert(t).second) {
                continue;
            }
            charge_draft(t, draft_ctx_dev);
        }

        {
            const llama_memory_breakdown mb = llama_get_memory_breakdown(ctx_extra);
            for (const auto & [buft, data] : mb) {
                if (common_buft_is_host_memory(buft)) {
                    continue;
                }
                draft_compute_total  += (int64_t) data.compute;
                charge_compute(buft, data.compute, draft_compute_dev);
            }
        }

        {
            const size_t sink_row = (size_t) llama_model_n_embd(model) * sizeof(float);

            if (extra->dflash_sink) {
                const uint32_t n_lids = llama_model_target_layer_ids_n(model_extra);
                if (n_lids > 0) {

                    sinks_total += (int64_t) (sink_row * n_lids * cparams->n_batch +
                                              sink_row * n_lids * extra->cparams->n_ubatch);
                }
            }

            if (extra->h_sink_rows > 0) {

                const size_t row = (size_t) llama_model_n_embd_out(model) * sizeof(float);
                output_sink += (int64_t) (row * ((size_t) cparams->n_batch + extra->h_sink_rows));
            }
        }

        common_fit_host_fixed(simple_devs[0], model, ctx, ctx_extra, &mapped_host, &pinned_host);
        if (extra->mtp_host) {

            pinned_host += extra_bytes(model, model_extra);
        }
        host_fixed_counted = true;

        llama_free(ctx_extra);
        llama_model_free(model_extra);
        extra->cparams->ctx_other = nullptr;
    }

    if (!host_fixed_counted) {

        common_fit_host_fixed(simple_devs[0], model, ctx, nullptr, &mapped_host, &pinned_host);
    }

    int64_t ple_bytes  = 0;
    int64_t embd_bytes = 0;
    common_fit_ple_bytes(model, &ple_bytes, &embd_bytes);
    if (mparams->ple_host_read) {

        mapped_host += embd_bytes - ple_bytes;
    }

    std::vector<int64_t> comm_dev(nd, 0);
    for (size_t j = 0; j < nd; j++) {
        comm_dev[j] = common_comm_memory(simple_devs[j]);
    }

    const int snapshot_experts = llama_model_n_expert(model);
    llama_free(ctx);
    llama_model_free(model);

    if (expert_tensors.empty()) {
        throw common_params_fit_exception("tensor split with experts: the model carries no expert tensor, abort");
    }

    for (size_t j = 0; j < nd; j++) {
        common_expert_reset_allocation(expert_bufts[j]);
        common_expert_device_ready(expert_bufts[j]);
    }

    std::vector<int64_t> free_mem(nd, 0);
    for (size_t j = 0; j < nd; j++) {
        size_t free = 0;
        size_t total = 0;
        ggml_backend_dev_memory(simple_devs[j], &free, &total);
        free_mem[j] = (int64_t) free;
    }

    if (rank_rows.size()==2 && !mparams->local_part) {
        std::vector<size_t> budget(nd), fixed(nd);
        const bool uses_workspace = common_fit_uses_full_budget();
        for (size_t j=0;j<nd;++j) {
            const bool first=j<rank_rows[0].count;
            int64_t nonlayer=dev_model[j];
            for(int l=0;l<repeating;++l) {
                if ((l<(repeating+1)/2)==first) { nonlayer-=int64_t(domain_layer_cost[size_t(l)*nd+j]); }
            }
            budget[j]=size_t(std::max<int64_t>(free_mem[j] - int64_t(margins_raw[j] + (margins_set ? 0 : COMMON_FIT_EP_MARGIN_DEFAULT)),0));
            fixed[j]=size_t(std::max<int64_t>(nonlayer,0)+ctx_dev[j]+(rank_rows.size()==2 ? compute_dev[j] : compute_total)+dev_draft[j]+draft_ctx_dev[j]+(rank_rows.size()==2 ? draft_compute_dev[j] : draft_compute_total)+sink_bytes(j)+comm_dev[j]);
            if (uses_workspace && prefill_dev[j] > 0) {
                fixed[j] += spare_bytes(size_t(prefill_dev[j]));
            }
        }
        const size_t cut=ggml_domains::choose_boundary(budget.data(),fixed.data(),domain_layer_cost.data(),repeating,nd,rank_rows[0].count,expert_cost.data());
        if(!cut) { throw common_params_fit_exception("no device set boundary fits measured member budgets"); }
        mparams->local_part=int32_t(cut);

        return common_fit_ep(path_model,mparams,cparams,margins_raw,margins_set,log_level,cache_ram_mib,extra);
    }
    common_fit_log_memory_stage_devs(nullptr, 0, nullptr);
    common_fit_log_memory_stage_devs(simple_devs.data(), (int) nd, "fit");
    if (rank_snapshot_output) {
        rank_snapshot_output->clear();
        for (const auto & group_index : rank_rows) {
            for (size_t j = group_index.first; j < group_index.first + group_index.count; ++j) {
                rank_snapshot_output->push_back({simple_devs[j], group_index.index, free_mem[j], dev_model[j],
                    ctx_dev[j], compute_dev[j], dev_draft[j], draft_ctx_dev[j], draft_compute_dev[j],
                    sink_bytes(j), comm_dev[j]});
                auto & row = rank_snapshot_output->back(); row.decode_compute = decode_dev[j]; row.expert_count = snapshot_experts;
                for (const auto & t : expert_tensors) row.all_expert_bytes += t.blob_bytes[j]*t.n_expert[j];
            }
        }
    }

    std::vector<std::vector<common_expert_tensor>> dev_tensors(nd);
    int64_t host_complement = 0;
    std::vector<std::vector<size_t>> host_each(nd);
    std::vector<size_t> slot_budgets(nd, 0);
    bool has_experts = false;

    if (extra != nullptr) {
        LOG_TRC("%s: expert parallel draft: compute %.0f MiB per rank, peak sinks %.0f MiB per device\n",
            __func__, draft_compute_total/(1024.0*1024.0), (sinks_total + output_sink)/(1024.0*1024.0));
    }

    const size_t n_stage = 1;

    std::vector<int64_t> margin_dev(nd, 0);
    for (size_t j = 0; j < nd; j++) {
        margin_dev[j] = (int64_t) (margins_raw[j] + (margins_set ? 0 : COMMON_FIT_EP_MARGIN_DEFAULT));
    }
    const auto page_table = [](int64_t host_bytes) -> int64_t {
        return (host_bytes + COMMON_FIT_GPU_PAGE - 1) / COMMON_FIT_GPU_PAGE * COMMON_FIT_GPU_PTE;
    };

    for (size_t j = 0; j < nd; j++) {
        for (const ep_tensor & t : expert_tensors) {

            if (rank_rows.size() > 1 && t.n_expert[j] == 0) { continue; }
            dev_tensors[j].push_back({ t.layer, t.expert_base[j], t.n_expert[j], t.blob_bytes[j], t.type, t.ne0[j], t.kind });
        }
    }

    struct ep_plan { int64_t surplus; size_t slot_budget; size_t stage_bytes; size_t slot_used; size_t host_bytes; size_t stage_peak;
        double routed_share = -1.0; };

    const auto reserve_for = [&](size_t j) -> size_t {
        return rank_rows.size() == 2 && common_fit_uses_full_budget() ? size_t(prefill_dev[j]) : first_range;
    };
    const auto reserve_margin_for = [&](size_t j) -> size_t {
        const auto bytes = reserve_for(j);
        return bytes ? spare_bytes(bytes) : 0;
    };
    const auto plan_device = [&](size_t j, int64_t reserve, std::vector<size_t> * host_each_j, size_t slot_cap) -> ep_plan {
        ep_plan pl = {};
        pl.surplus = free_mem[j] - dev_model[j] - ctx_dev[j] - (rank_rows.size()==2 ? compute_dev[j] : compute_total)
                   - dev_draft[j] - draft_ctx_dev[j] - (rank_rows.size()==2 ? draft_compute_dev[j] : draft_compute_total) - sink_bytes(j) - reserve;

        const int64_t margin_taken = std::min((int64_t) reserve_margin_for(j), std::max<int64_t>(pl.surplus, 0));
        if (margin_taken < (int64_t) reserve_margin_for(j)) {
            LOG_WRN("%s: device %zu: the surplus (%.2f MiB) cannot pay the reserve margin (%.2f MiB);"
                    " the slot block grows by %.2f MiB\n",
                __func__, j, (double) pl.surplus/MiB, (double) reserve_margin_for(j)/MiB,
                (double) ((int64_t) reserve_margin_for(j) - margin_taken)/MiB);
        }
        pl.surplus -= margin_taken;
        if (pl.surplus <= 0) {

            size_t slot_used_none = 0;
            size_t host_bytes_none = 0;
            size_t host_peak_none = 0;
            if (!common_expert_plan(expert_bufts[j], dev_tensors[j], 0, &slot_used_none, &host_bytes_none,
                    &host_peak_none, host_each_j)) {
                throw common_params_fit_exception("expert store: the buffer type of device " + std::to_string(j) +
                    " has no placement plan, abort");
            }
            throw common_params_fit_exception(
                "expert store: device " + std::to_string(j) + " has no VRAM surplus for expert slots,"
                " so the " + std::to_string((host_peak_none + MiB - 1)/MiB) +
                " MiB scratch of one prefill batch cannot be allocated; reduce the context size,"
                " use more devices or a lower quantization");
        }
        pl.slot_budget = std::min((size_t) pl.surplus, slot_cap);
        for (int round = 0; round < 64; ++round) {
            if (!common_expert_plan(expert_bufts[j], dev_tensors[j], pl.slot_budget, &pl.slot_used, &pl.host_bytes, &pl.stage_peak)) {
                throw common_params_fit_exception("expert store: the buffer type of device " + std::to_string(j) +
                    " has no placement plan, abort");
            }
            const size_t next = std::min(pl.stage_peak, (size_t) pl.surplus / n_stage);
            if (next == pl.stage_bytes) {
                break;
            }
            pl.stage_bytes = next;
            pl.slot_budget = std::min((size_t) pl.surplus - pl.stage_bytes * n_stage, slot_cap);
        }
        if (!common_expert_plan(expert_bufts[j], dev_tensors[j], pl.slot_budget, &pl.slot_used, &pl.host_bytes, &pl.stage_peak,
                host_each_j, hp_neu, &pl.routed_share)) {
            throw common_params_fit_exception("expert store: the buffer type of device " + std::to_string(j) +
                " has no placement plan, abort");
        }

        if (pl.stage_peak > pl.stage_bytes) {
            throw common_params_fit_exception(
                "expert store: device " + std::to_string(j) + " needs " +
                std::to_string((pl.stage_peak + MiB - 1)/MiB) + " MiB of scratch for the host experts of one prefill batch (one region per expert tensor kind)"
                " and " + std::to_string(n_stage) + " CUDA streams stage on these weights, but only " +
                std::to_string(pl.stage_bytes/MiB) + " MiB per stream fit (short by " +
                std::to_string((pl.stage_peak - pl.stage_bytes + MiB - 1)/MiB) +
                " MiB per stream); reduce the context size, use more devices or a lower quantization");
        }
        return pl;
    };

    const auto plan_devices = [&](const int64_t & pt_fixed_in, std::vector<std::vector<size_t>> & host_each_out, int64_t & pt_hc_out) {
        int64_t host_first = 0;
        for (size_t j = 0; j < nd; j++) {
            host_first += (int64_t) plan_device(j, comm_dev[j] + pt_fixed_in + margin_dev[j], nullptr, SIZE_MAX).host_bytes;
        }
        int64_t pt_hc = page_table(host_first);
        pt_hc += page_table((int64_t) nd * pt_hc);
        pt_hc_out = pt_hc;

        std::vector<ep_plan> plans(nd);
        for (size_t j = 0; j < nd; j++) {
            const int64_t reserve = comm_dev[j] + pt_fixed_in + pt_hc + margin_dev[j];
            plans[j] = plan_device(j, reserve, &host_each_out[j], SIZE_MAX);
        }
        return plans;
    };

    int64_t pt_fixed = page_table(mapped_host + pinned_host);
    int64_t pt_hc    = 0;
    std::vector<ep_plan> plans = plan_devices(pt_fixed, host_each, pt_hc);

    if (!mparams->ple_host_read && ple_bytes > 0) {
        std::vector<int>    seq_dev;
        std::vector<size_t> seq_size;
        for (size_t j = 0; j < nd; j++) {
            for (const size_t bytes : host_each[j]) {
                seq_dev.push_back((int) j);
                seq_size.push_back(bytes);
            }
        }

        int64_t arena_total = 0;
        for (const size_t bytes : seq_size) {
            arena_total += (int64_t) bytes;
        }
        if (common_fit_ple_host_read(mparams, simple_devs, seq_dev, seq_size, arena_total, &mapped_host,
                pinned_host, ple_bytes, embd_bytes, cache_ram_mib,  true)) {

            LOG_INF("%s: re-measuring the n-gram row-read graph\n", __func__);
            return common_fit_ep(path_model, mparams, cparams, margins_raw, margins_set, log_level, cache_ram_mib, extra);
        }
    }

    std::vector<size_t> slot_budgets_own(nd, 0);
    size_t slot_equal = SIZE_MAX;
    for (size_t j = 0; j < nd; j++) {
        slot_budgets_own[j] = plans[j].slot_budget;
        slot_equal = std::min(slot_equal, plans[j].slot_budget);
    }
    if (rank_rows.size() != 2) {
        for (size_t j = 0; j < nd; j++) {
            if (plans[j].slot_budget != slot_equal) {
                const int64_t reserve = comm_dev[j] + pt_fixed + pt_hc + margin_dev[j];
                plans[j] = plan_device(j, reserve, &host_each[j], slot_equal);
            }
        }
    }

    for (size_t j = 0; j < nd; j++) {
        const int64_t pt_j    = pt_fixed + pt_hc;
        const ep_plan & pl    = plans[j];

        LOG_TRC("%s: device %zu: free %.0f MiB, dense %.0f MiB, context %.0f MiB, compute %.0f MiB,"
                " draft %.0f MiB, draft context %.0f MiB, draft compute %.0f MiB, sinks %.0f MiB,"
                " comm %.0f MiB, page tables %.0f MiB, margin %.0f MiB -> surplus %.0f MiB\n",
            __func__, j, (double) free_mem[j]/MiB, (double) dev_model[j]/MiB, (double) ctx_dev[j]/MiB,
            (double) (rank_rows.size()==2 ? compute_dev[j] : compute_total)/MiB, (double) dev_draft[j]/MiB, (double) draft_ctx_dev[j]/MiB,
            (double) (rank_rows.size()==2 ? draft_compute_dev[j] : draft_compute_total)/MiB, (double) sink_bytes(j)/MiB, (double) comm_dev[j]/MiB,
            (double) pt_j/MiB, (double) margin_dev[j]/MiB, (double) pl.surplus/MiB);

        set_limit(expert_bufts[j], pl.slot_budget, pl.stage_bytes, reserve_for(j) + reserve_margin_for(j));
        common_expert_record_plan(expert_bufts[j], pl.slot_used, pl.host_bytes);

        const double hit = pl.slot_used + pl.host_bytes > 0
            ? 100.0 * (double) pl.slot_used / (double) (pl.slot_used + pl.host_bytes) : 0.0;
        LOG_TRC("%s: device %zu: dense %.0f MiB, context %.0f MiB, compute %.0f MiB, expert slots %.0f MiB (budget %.0f MiB), scratch %.0f MiB, host complement %.0f MiB, decode hit %.0f%% (uniform), reserve %.0f MiB (margin %.0f MiB)\n",
            __func__, j,
            (double) dev_model[j]/MiB, (double) ctx_dev[j]/MiB,
            (double) (rank_rows.size()==2 ? compute_dev[j] : compute_total)/MiB,
            pl.slot_used/1024.0/1024.0, pl.slot_budget/1024.0/1024.0, pl.stage_bytes/1024.0/1024.0,
            pl.host_bytes/1024.0/1024.0, hit, (double) (reserve_for(j) + reserve_margin_for(j))/MiB, (double) reserve_margin_for(j)/MiB);
        LOG_TRC("%s: device %zu: scratch reserved for %zu CUDA stream(s): %.0f MiB each, %.0f MiB in total\n",
            __func__, j, n_stage, pl.stage_bytes/1024.0/1024.0, (double) n_stage * pl.stage_bytes/1024.0/1024.0);
        slot_budgets[j] = slot_budgets_own[j];
        host_complement += (int64_t) pl.host_bytes;
        has_experts = true;
    }
    LOG_TRC("%s: runtime reserve per device: page tables %.0f MiB (%.0f MiB mapped weights, %.0f MiB pinned host buffers,"
            " %.0f MiB host complement of all devices), margin %s\n",
        __func__, (double) (pt_fixed + pt_hc)/MiB, (double) mapped_host/MiB, (double) pinned_host/MiB,
        (double) host_complement/MiB, margins_set ? "from --fit-target" : "expert parallel default");

    if (has_experts) {
        size_t min_slot = SIZE_MAX;
        size_t max_slot = 0;
        size_t min_id   = 0;
        size_t max_id   = 0;
        for (size_t j = 0; j < nd; j++) {
            if (slot_budgets[j] < min_slot) {
                min_slot = slot_budgets[j];
                min_id   = j;
            }
            if (slot_budgets[j] > max_slot) {
                max_slot = slot_budgets[j];
                max_id   = j;
            }
        }
        LOG_TRC("%s: expert slot budgets: min %.0f MiB (device %zu), max %.0f MiB (device %zu), difference %.0f MiB\n",
            __func__, min_slot/1024.0/1024.0, min_id, max_slot/1024.0/1024.0, max_id,
            (max_slot - min_slot)/1024.0/1024.0);
        if (max_slot > min_slot) {
            std::string cuts;
            for (size_t j = 0; j < nd; j++) {
                char buf[32];
                snprintf(buf, sizeof(buf), "%s%.0f", j == 0 ? "" : ",", (slot_budgets[j] - min_slot)/1024.0/1024.0);
                cuts += buf;
            }
            if (!(rank_rows.size() == 2)) {
                LOG_TRC("%s: expert slot budgets equalized to %.0f MiB on every device (cut per device %s MiB)\n",
                    __func__, min_slot/1024.0/1024.0, cuts.c_str());
            }
        }
    }

    {
        std::vector<int>    seq_dev;
        std::vector<size_t> seq_size;
        for (size_t j = 0; j < nd; j++) {
            for (const size_t bytes : host_each[j]) {
                seq_dev.push_back((int) j);
                seq_size.push_back(bytes);
            }
        }
        constexpr size_t max_nodes = 64;
        int64_t node_bytes[max_nodes] = {};
        int64_t node_avail[max_nodes] = {};
        int     node_ids  [max_nodes] = {};
        size_t  n_nodes   = max_nodes;
        int     fail_node  = -1;
        size_t  fail_bytes = 0;
        int64_t fail_avail = 0;
        {

            int64_t arena_total = 0;
            for (const size_t bytes : seq_size) {
                arena_total += (int64_t) bytes;
            }

            check_limit(__func__, arena_total, mapped_host, pinned_host,
                "the expert parallel placement");
        }
        const int check = common_expert_check_host_nodes(simple_devs, seq_dev, seq_size,
            mapped_host, pinned_host, mparams->ple_host_read,
            node_bytes, node_avail, node_ids, &n_nodes, &fail_node, &fail_bytes, &fail_avail);
        if (check < 0) {
            const int64_t deficit = (int64_t) fail_bytes - fail_avail;
            throw std::runtime_error(
                "expert store host complement: the host arenas need " + std::to_string(fail_bytes/MiB) +
                " MiB of NUMA node memory, the nodes hold " + std::to_string(fail_avail/MiB) +
                " MiB (including " + std::to_string(mapped_host/MiB) + " MiB mapped weights and " +
                std::to_string(pinned_host/MiB) + " MiB pinned buffers; short by " +
                std::to_string((deficit > 0 ? deficit : 0)/MiB) +
                " MiB); per node: " + common_fit_host_nodes_per_node(node_bytes, node_avail, node_ids, n_nodes, MiB) +
                "; reduce the context size, use more devices or a lower quantization");
        }
        if (check > 0) {
            std::string per_node;
            int64_t total = 0;
            for (size_t n = 0; n < n_nodes; n++) {
                if (node_bytes[n] == 0) {
                    continue;
                }
                total += node_bytes[n];
                per_node += " node " + std::to_string(node_ids[n]) + ": " + std::to_string(node_bytes[n]/MiB) + " MiB,";
            }
            if (per_node.empty()) {
                per_node = " none";
            }
            LOG_TRC("%s: expert store host complement %" PRId64 " MiB fits, per NUMA node:%s\n",
                __func__, total/MiB, per_node.c_str());

            const int64_t disk_bytes = ggml_expert_store_disk_bytes();
            if (disk_bytes > 0) {
                int64_t avail_total = 0;
                for (size_t n = 0; n < n_nodes; n++) {
                    avail_total += node_avail[n];
                }
                if (disk_bytes > avail_total) {
                    throw std::runtime_error(
                        "expert store disk tier: the pack file needs " + std::to_string(disk_bytes/MiB) +
                        " MiB of page cache but the NUMA nodes hold " + std::to_string(avail_total/MiB) +
                        " MiB; use a smaller --expert-disk-gib or free the nodes");
                }
                LOG_TRC("%s: expert store disk tier %" PRId64 " MiB, page cache budget %" PRId64 " MiB\n",
                    __func__, disk_bytes/MiB, disk_bytes/MiB);
            }
        }
    }
}

static void common_params_fit_impl(
        const char * path_model, struct llama_model_params * mparams, struct llama_context_params * cparams,
        float * tensor_split, struct llama_model_tensor_buft_override * tensor_buft_overrides,
        size_t * margins_s, const size_t * margins_raw, bool margins_set, uint32_t n_ctx_min,
        int32_t cache_ram_mib, const common_fit_extra_model * extra, enum ggml_log_level log_level) {
    constexpr int64_t MiB = 1024*1024;
    typedef std::vector<llama_device_memory_data> dmds_t;
    const llama_model_params default_mparams = llama_model_default_params();

    std::vector<ggml_backend_dev_t> devs;
    uint32_t hp_ngl = 0; // hparams.n_gpu_layers
    uint32_t hp_nct = 0; // hparams.n_ctx_train
    uint32_t hp_nex = 0; // hparams.n_expert
    uint32_t hp_neu = 0;

    // with non-unified kv, we need to take into account n_streams
    // for example, if memory can hold more than model's trained context size, we must extend the n_ctx to hold enough n_streams
    const uint32_t n_streams  = cparams->kv_unified ? 1 : std::max<uint32_t>(1, cparams->n_seq_max);
    const bool     n_ctx_auto = cparams->n_ctx == 0;

    dmds_t   dmds_extra;       // memory of the extra model, laid out on the devices of the main model
    uint32_t n_ctx_extra = 0;  // context that memory was measured at

    auto add_extra_memory = [&](dmds_t & dmds, const dmds_t & measured_extra, const std::vector<ggml_backend_dev_t> & devs_extra) {
        if (extra == nullptr) {
            return;
        }

        if (!measured_extra.empty()) {
            dmds_extra = dmds_t(devs.size() + 1);
            dmds_extra.back().mb = measured_extra.back().mb;
            for (size_t je = 0; je < devs_extra.size(); je++) {
                for (size_t id = 0; id < devs.size(); id++) {
                    if (devs_extra[je] == devs[id]) {
                        dmds_extra[id].mb.model   += measured_extra[je].mb.model;
                        dmds_extra[id].mb.context += measured_extra[je].mb.context;
                        dmds_extra[id].mb.compute += measured_extra[je].mb.compute;
                        break;
                    }
                }
            }
            if (extra->shares_model) {
                for (llama_device_memory_data & dmd : dmds_extra) {
                    dmd.mb.model = 0;
                }
            }

            std::string per_dev;
            for (size_t id = 0; id < devs.size(); id++) {
                const llama_memory_breakdown_data & mb = dmds_extra[id].mb;
                if (mb.total() == 0) {
                    continue;
                }
                per_dev += std::string(" ") + ggml_backend_dev_name(devs[id]) + " "
                    + std::to_string(mb.total()/MiB) + " MiB (model " + std::to_string(mb.model/MiB)
                    + ", context " + std::to_string(mb.context/MiB) + ", compute " + std::to_string(mb.compute/MiB) + "),";
            }
            LOG_TRC("%s: extra model '%s' memory: host %.0f MiB,%s\n",
                __func__, extra->path_model, (double) dmds_extra.back().mb.total()/MiB, per_dev.c_str());

            n_ctx_extra = cparams->n_ctx;
        }

        for (size_t id = 0; id < dmds.size(); id++) {
            dmds[id].mb.model   += dmds_extra[id].mb.model;
            dmds[id].mb.context += dmds_extra[id].mb.context;
            dmds[id].mb.compute += dmds_extra[id].mb.compute;
        }
    };

    uint64_t fit_measurement_seq = 0;

    auto measure_main = [&](dmds_t & dmds, std::vector<common_expert_tensor> * expert_tensors = nullptr,
            const llama_model_params * mparams_over = nullptr,
            const std::string & placement = std::string()) -> common_fit_host_account {

        const bool need_extra = extra != nullptr && (dmds_extra.empty() || n_ctx_extra != cparams->n_ctx ||
                (hp_nex > 0 && extra->dflash_sink && mparams->split_mode == LLAMA_SPLIT_MODE_LAYER));
        dmds_t measured_extra;
        std::vector<ggml_backend_dev_t> devs_extra;
        if (need_extra) {
            extra->cparams->n_ctx = cparams->n_ctx;

            LOG_TRC("%s: getting device memory data for the extra model at a context size of %" PRIu32 ":\n",
                __func__, cparams->n_ctx);
        }

        common_fit_host_account account;
        account.id        = ++fit_measurement_seq;
        account.placement = placement;

        dmds = common_get_device_memory_data_impl(
            path_model, mparams_over != nullptr ? mparams_over : mparams, cparams, devs, hp_ngl, hp_nct, hp_nex, hp_neu, log_level,
            expert_tensors, extra, need_extra ? &measured_extra : nullptr, need_extra ? &devs_extra : nullptr,
            &account);

        add_extra_memory(dmds, measured_extra, devs_extra);

        return account;
    };

    // step 1: get data for default parameters and check whether any changes are necessary in the first place

    LOG_TRC("%s: getting device memory data for initial parameters:\n", __func__);
    dmds_t dmds_full;
    measure_main(dmds_full);

    // saturate instead of overflowing, this also preserves the UINT32_MAX sentinel of n_ctx_min:
    const uint32_t n_ctx_max       = (uint32_t) std::min<uint64_t>(uint64_t(hp_nct)    * n_streams, UINT32_MAX);
    const uint32_t n_ctx_min_total = (uint32_t) std::min<uint64_t>(uint64_t(n_ctx_min) * n_streams, UINT32_MAX);

    // llama_context would use only hp_nct in total for n_ctx == 0, resolve the context before measuring anything else:
    if (n_ctx_auto) {
        cparams->n_ctx = n_ctx_max;
        if (n_streams > 1) {
            LOG_TRC("%s: context size unset and KV cache not unified -> using %" PRIu32 " for %" PRIu32 " sequences:\n",
                __func__, n_ctx_max, n_streams);
            measure_main(dmds_full);
        }
    }

    const size_t nd = devs.size(); // number of devices

    if (!devs.empty() && ggml_backend_dev_is_meta(devs.front())) {
        if (hp_nex == 0) {
            throw common_params_fit_exception("expert parallel fit is not implemented without experts, abort");
        }
        common_fit_ep(path_model, mparams, cparams, margins_raw, margins_set, log_level, cache_ram_mib, extra);
        return;
    }

    common_fit_log_memory_stage_devs(devs.data(), (int) nd, "fit");

    std::vector<int64_t> margins; // this function uses int64_t rather than size_t for memory sizes to more conveniently handle deficits
    margins.reserve(nd);
    if (nd == 0) {
        margins.push_back(margins_s[0]);
    } else {
        for (size_t id = 0; id < nd; id++) {
            margins.push_back(margins_s[id]);
        }
    }

    std::vector<std::string> dev_names;
    {
        dev_names.reserve(nd);
        size_t max_length = 0;
        for (const auto & dev : devs) {
            std::string name = ggml_backend_dev_name(dev);
            name += " (";
            name += ggml_backend_dev_description(dev);
            name += ")";
            dev_names.push_back(name);
            max_length = std::max(max_length, name.length());
        }
        for (std::string & dn : dev_names) {
            dn.insert(dn.end(), max_length - dn.length(), ' ');
        }
    }

    int64_t sum_free            = 0;
    int64_t sum_projected_free  = 0;
    int64_t sum_projected_used  = 0;
    int64_t sum_projected_model = 0;
    std::vector<int64_t> projected_free_per_device;
    projected_free_per_device.reserve(nd);

    const bool expert_tiers_explicit = hp_nex > 0 && nd > 0 &&
        (ggml_expert_store_host_budget() >= 0 || ggml_expert_store_disk_budget() >= 0);
    if (expert_tiers_explicit) {
        LOG_INF("%s: the expert tiers were sized by the operator (host %" PRId64 " MiB, disk %" PRId64
            " MiB): the expert store is planned for the placement, the memory fit does not shortcut it\n",
            __func__, ggml_expert_store_host_budget()/MiB, ggml_expert_store_disk_budget()/MiB);
    }

    if (nd == 0) {
        sum_projected_used = dmds_full.back().mb.total();
        sum_free           = dmds_full.back().total;
        sum_projected_free = sum_free - sum_projected_used;
        LOG_TRC("%s: projected to use %" PRId64 " MiB of host memory vs. %" PRId64 " MiB of total host memory\n",
            __func__, sum_projected_used/MiB, sum_free/MiB);
        if (sum_projected_free >= margins[0]) {
            LOG_TRC("%s: will leave %" PRId64 " >= %" PRId64 " MiB of system memory, no changes needed\n",
                __func__, sum_projected_free/MiB, margins[0]/MiB);
            return;
        }
    } else {
        if (nd > 1) {
            LOG_TRC("%s: projected memory use with initial parameters [MiB]:\n", __func__);
        }
        for (size_t id = 0; id < nd; id++) {
            const llama_device_memory_data & dmd = dmds_full[id];

            const int64_t projected_used = dmd.mb.total();
            const int64_t projected_free = dmd.free - projected_used;
            projected_free_per_device.push_back(projected_free);

            sum_free            += dmd.free;
            sum_projected_used  += projected_used;
            sum_projected_free  += projected_free;
            sum_projected_model += dmd.mb.model;

            if (nd > 1) {
                LOG_TRC("%s:   - %s: %6" PRId64 " total, %6" PRId64 " used, %6" PRId64 " free vs. target of %6" PRId64 "\n",
                    __func__, dev_names[id].c_str(), dmd.total/MiB, projected_used/MiB, projected_free/MiB, margins[id]/MiB);
            }
        }
        assert(sum_free >= 0 && sum_projected_used >= 0);
        LOG_TRC("%s: projected to use %" PRId64 " MiB of device memory vs. %" PRId64 " MiB of free device memory\n",
            __func__, sum_projected_used/MiB, sum_free/MiB);
        if (nd == 1) {
            if (projected_free_per_device[0] >= margins[0] && !expert_tiers_explicit) {
                LOG_TRC("%s: will leave %" PRId64 " >= %" PRId64 " MiB of free device memory, no changes needed\n",
                    __func__, projected_free_per_device[0]/MiB, margins[0]/MiB);
                return;
            }
        } else {
            bool changes_needed = bool(expert_tiers_explicit);
            for (size_t id = 0; id < nd; id++) {
                if (projected_free_per_device[id] < margins[id]) {
                    changes_needed = true;
                    break;
                }
            }
            if (!changes_needed) {
                LOG_TRC("%s: targets for free memory can be met on all devices, no changes needed\n", __func__);
                return;
            }
        }
    }

    // step 2: try reducing memory use by reducing the context size

    {
        int64_t global_surplus = sum_projected_free;
        if (nd == 0) {
            global_surplus -= margins[0];
        } else {
            for (size_t id = 0; id < nd; id++) {
                global_surplus -= margins[id];
            }
        }
        if (global_surplus < 0) {
            if (nd <= 1) {
                LOG_TRC("%s: cannot meet free memory target of %" PRId64 " MiB, need to reduce device memory by %" PRId64 " MiB\n",
                    __func__, margins[0]/MiB, -global_surplus/MiB);
            } else {
                LOG_TRC(
                    "%s: cannot meet free memory targets on all devices, need to use %" PRId64 " MiB less in total\n",
                    __func__, -global_surplus/MiB);
            }
            if (n_ctx_auto) {
                if (n_ctx_max > n_ctx_min_total) {
                    int64_t sum_used_target = sum_free;
                    if (nd == 0) {
                        sum_used_target -= margins[0];
                    } else {
                        for (size_t id = 0; id < nd; id++) {
                            sum_used_target -= margins[id];
                        }
                    }
                    if (nd > 1) {
                        // for multiple devices we need to be more conservative in terms of how much context we think can fit:
                        //   - for dense models only whole layers can be assigned to devices
                        //   - for MoE models only whole tensors can be assigned to devices, which we estimate to be <= 1/3 of a layer
                        //   - on average we expect a waste of 0.5 layers/tensors per device
                        //   - use slightly more than the expected average for nd devices to be safe
                        const int64_t model_per_layer = sum_projected_model / std::min(uint32_t(mparams->n_gpu_layers), hp_ngl);
                        sum_used_target -= (nd + 1) * model_per_layer / (hp_nex == 0 ? 2 : 6);
                    }

                    int64_t sum_projected_used_min_ctx = 0;
                    cparams->n_ctx = n_ctx_min_total;
                    dmds_t dmds_min_ctx;
                    measure_main(dmds_min_ctx);
                    if (nd == 0) {
                        sum_projected_used_min_ctx = dmds_min_ctx.back().mb.total();
                    } else {
                        for (size_t id = 0; id < nd; id++) {
                            sum_projected_used_min_ctx += dmds_min_ctx[id].mb.total();
                        }
                    }
                    if (sum_used_target > sum_projected_used_min_ctx) {
                        // linear interpolation between minimum and maximum context size:
                        cparams->n_ctx += (n_ctx_max - n_ctx_min_total) * (sum_used_target - sum_projected_used_min_ctx)
                            / (sum_projected_used - sum_projected_used_min_ctx);
                        // round down context for CUDA backend, keep it divisible by the number of streams:
                        const uint32_t align = 256 * n_streams;
                        cparams->n_ctx = std::max(cparams->n_ctx - cparams->n_ctx % align, n_ctx_min_total);

                        const int64_t bytes_per_ctx = (sum_projected_used - sum_projected_used_min_ctx) / (n_ctx_max - n_ctx_min_total);
                        const int64_t memory_reduction = (n_ctx_max - cparams->n_ctx) * bytes_per_ctx;
                        LOG_TRC("%s: context size reduced from %" PRIu32 " to %" PRIu32 " -> need %" PRId64 " MiB less memory in total\n",
                            __func__, n_ctx_max, cparams->n_ctx, memory_reduction/MiB);
                        if (nd <= 1) {
                            LOG_TRC("%s: entire model can be fit by reducing context\n", __func__);
                            if (!expert_tiers_explicit) {
                                return;
                            }
                        }
                        LOG_TRC("%s: entire model should be fit across devices by reducing context\n", __func__);
                    } else {
                        const int64_t memory_reduction = sum_projected_used - sum_projected_used_min_ctx;
                        LOG_TRC("%s: context size reduced from %" PRIu32 " to %" PRIu32 " -> need %" PRId64 " MiB less memory in total\n",
                            __func__, n_ctx_max, cparams->n_ctx, memory_reduction/MiB);
                    }
                } else {
                    if (n_ctx_min == UINT32_MAX) {
                        LOG_TRC("%s: user has requested full context size of %" PRIu32 " -> no change\n", __func__, n_ctx_max);
                    } else {
                        LOG_TRC("%s: default model context size is %" PRIu32 " which is <= the min. context size of %" PRIu32 " -> no change\n",
                            __func__, n_ctx_max, n_ctx_min_total);
                    }
                }
            } else {
                LOG_TRC("%s: context size set by user to %" PRIu32 " -> no change\n", __func__, cparams->n_ctx);
            }
        }
    }
    if (nd == 0) {
        throw common_params_fit_exception("was unable to fit model into system memory by reducing context, abort");
    }

    const bool user_ngl = mparams->n_gpu_layers != default_mparams.n_gpu_layers;
    bool user_ts = false;
    if (nd > 1) {
        if (!tensor_split) {
            throw common_params_fit_exception("did not provide a buffer to write the tensor_split to, abort");
        }
        if (mparams->tensor_split) {
            for (size_t id = 0; id < nd; id++) {
                if (mparams->tensor_split[id] != 0.0f) {
                    user_ts = true;
                    break;
                }
            }
        }
        if (mparams->split_mode == LLAMA_SPLIT_MODE_ROW) {
            throw common_params_fit_exception("changing weight allocation for LLAMA_SPLIT_MODE_ROW not implemented, abort");
        }
    }
    if (!tensor_buft_overrides) {
        throw common_params_fit_exception("did not provide buffer to set tensor_buft_overrides, abort");
    }
    if (mparams->tensor_buft_overrides && (mparams->tensor_buft_overrides->pattern || mparams->tensor_buft_overrides->buft)) {
        throw common_params_fit_exception("model_params::tensor_buft_overrides already set by user, abort");
    }

    // step 3: iteratively fill the back to front with "dense" layers
    //   - for a dense model simply fill full layers, giving each device a contiguous slice of the model
    //   - for a MoE model, same as dense model but with all MoE tensors in system memory

    // utility function that returns a static C string matching the tensors for a specific layer index and layer fraction:
    auto get_overflow_pattern = [&](const size_t il, const common_layer_fraction_t lf) -> const char * {
        constexpr size_t n_strings = 1000;
        if (il >= n_strings) {
            throw std::runtime_error("at most " + std::to_string(n_strings) + " model layers are supported");
        }
        switch (lf) {
            case LAYER_FRACTION_ATTN: {
                static std::array<std::string, n_strings> patterns;
                if (patterns[il].empty()) {
                    patterns[il] = "blk\\." + std::to_string(il) + "\\.ffn_(gate|up|gate_up|down).*";
                }
                return patterns[il].c_str();
            }
            case LAYER_FRACTION_UP: {
                static std::array<std::string, n_strings> patterns;
                if (patterns[il].empty()) {
                    patterns[il] = "blk\\." + std::to_string(il) + "\\.ffn_(gate|gate_up|down).*";
                }
                return patterns[il].c_str();
            }
            case LAYER_FRACTION_GATE: {
                static std::array<std::string, n_strings> patterns;
                if (patterns[il].empty()) {
                    patterns[il] = "blk\\." + std::to_string(il) + "\\.ffn_down.*";
                }
                return patterns[il].c_str();
            }
            case LAYER_FRACTION_MOE: {
                static std::array<std::string, n_strings> patterns;
                if (patterns[il].empty()) {

                    patterns[il] = "blk\\." + std::to_string(il) + "\\.ffn_(up|down|gate_up|gate)_(ch|)exps\\.weight";
                }
                return patterns[il].c_str();
            }
            default:
                GGML_ABORT("fatal error");
        }
    };

    struct ngl_t {
        uint32_t n_layer = 0; // number of total layers
        uint32_t n_part  = 0; // number of partial layers, <= n_layer

        // for the first partial layer varying parts can overflow, all further layers use LAYER_FRACTION_MOE:
        common_layer_fraction_t overflow_type = LAYER_FRACTION_MOE;

        uint32_t n_full() const {
            assert(n_layer >= n_part);
            return n_layer - n_part;
        }
    };

    const size_t ntbo = llama_max_tensor_buft_overrides();

    std::vector<ggml_backend_buffer_type_t> moe_bufts;
    moe_bufts.reserve(nd);
    for (size_t id = 0; id < nd; id++) {
        ggml_backend_buffer_type_t mapped = common_dev_mapped_buft(devs[id]);
        if (mapped != nullptr && ggml_backend_buft_get_device(mapped) != devs[id]) {
            LOG_ERR("%s: mapped buffer type %s does not belong to device %s\n",
                __func__, ggml_backend_buft_name(mapped), ggml_backend_dev_name(devs[id]));
            throw common_params_fit_exception("mapped buffer type does not belong to the device, abort");
        }
        moe_bufts.push_back(mapped != nullptr ? mapped : ggml_backend_cpu_buffer_type());
    }

    for (size_t id = 0; id < nd; id++) {
        common_expert_reset_allocation(moe_bufts[id]);
    }

    for (size_t id = 0; id < nd; id++) {
        common_expert_device_ready(moe_bufts[id]);
    }

    measure_main(dmds_full);
    common_fit_log_memory_stage_devs(nullptr, 0, nullptr);
    common_fit_log_memory_stage_devs(devs.data(), (int) nd, "fit_ready");

    bool all_expert_store = hp_nex > 0;
    for (size_t id = 0; id < nd; id++) {
        if (!common_buft_is_device_expert(moe_bufts[id])) {
            all_expert_store = false;
            break;
        }
    }
    if (hp_nex > 0 && !all_expert_store) {
        LOG_WRN("%s: not every device supports the expert store, keeping the per-layer MoE overflow placement\n", __func__);
    }
    if ((user_ngl || user_ts) && !all_expert_store) {
        if (user_ngl) {
            throw common_params_fit_exception("n_gpu_layers already set by user to " + std::to_string(mparams->n_gpu_layers) + ", abort");
        }
        throw common_params_fit_exception("model_params::tensor_split already set by user, abort");
    }

    std::vector<float> ts_work(nd > 0 ? nd : 1, 0.0f);
    std::vector<llama_model_tensor_buft_override> tbo_work(ntbo);

    // utility function to set n_gpu_layers and tensor_split
    auto set_ngl_tensor_split_tbo = [&](
            const std::vector<ngl_t> & ngl_per_device,
            const std::vector<ggml_backend_buffer_type_t> & overflow_bufts,
            llama_model_params & mparams,
            float * ts_out,
            llama_model_tensor_buft_override * tbo_out,
            bool keep_split = false) {

        std::fill(tbo_out, tbo_out + ntbo, llama_model_tensor_buft_override{nullptr, nullptr});

        if (!keep_split) {
            mparams.n_gpu_layers = 0;
            for (size_t id = 0; id < nd; id++) {
                mparams.n_gpu_layers += ngl_per_device[id].n_layer;
                if (nd > 1) {
                    ts_out[id] = ngl_per_device[id].n_layer;
                }
            }
        }
        assert(uint32_t(mparams.n_gpu_layers) <= hp_ngl + 1);

        const uint32_t n_gpu       = uint32_t(mparams.n_gpu_layers);
        const uint32_t i_gpu_start = hp_ngl + 1 > n_gpu ? hp_ngl + 1 - n_gpu : 0;
        const uint32_t act_gpu     = n_gpu < hp_ngl + 1 ? n_gpu : hp_ngl + 1;

        std::vector<float> split_points(nd);
        float split_sum = 0.0f;
        for (size_t id = 0; id < nd; id++) {
            split_sum += ts_out[id];
            split_points[id] = split_sum;
        }
        if (split_sum > 0.0f) {
            for (size_t id = 0; id < nd; id++) {
                split_points[id] /= split_sum;
            }
        }

        auto is_gpu_layer = [&](uint32_t il) {
            return act_gpu > 0 && il >= i_gpu_start && il - i_gpu_start < act_gpu;
        };

        auto get_layer_dev = [&](uint32_t il) -> size_t {
            GGML_ASSERT(is_gpu_layer(il));
            return nd == 1 ? 0 :
                std::upper_bound(split_points.begin(), split_points.end(), llama_layer_split_fraction(il, i_gpu_start, act_gpu, hp_ngl)) - split_points.begin();
        };

        uint32_t il0 = i_gpu_start; // start index for tensor buft overrides

        mparams.tensor_split = ts_out;

        size_t itbo = 0;
        for (size_t id = 0; id < nd; id++) {

            if (all_expert_store) {
                for (uint32_t il = il0; il < il0 + ngl_per_device[id].n_full(); il++) {
                    if (!is_gpu_layer(il)) {
                        continue;
                    }
                    if (itbo + 1 >= ntbo) {
                        tbo_out[itbo].pattern = nullptr;
                        tbo_out[itbo].buft    = nullptr;
                        itbo++;
                        mparams.tensor_buft_overrides = tbo_out;
                        throw common_params_fit_exception("llama_max_tensor_buft_overrides() == "
                            + std::to_string(ntbo) + " is insufficient for model");
                    }

                    const size_t id_dev = get_layer_dev(il);
                    if (id_dev != id) {
                        LOG_ERR("%s: layer %" PRIu32 " is computed on device %s, but its expert weights would be placed on device %s\n",
                            __func__, il, ggml_backend_dev_name(devs[id]), id_dev < nd ? ggml_backend_dev_name(devs[id_dev]) : "out of range");
                        tbo_out[itbo].pattern = nullptr;
                        tbo_out[itbo].buft    = nullptr;
                        itbo++;
                        mparams.tensor_buft_overrides = tbo_out;
                        throw common_params_fit_exception("layer-to-device mapping does not match llama_model::load_tensors, abort");
                    }

                    tbo_out[itbo].pattern = get_overflow_pattern(il, LAYER_FRACTION_MOE);
                    tbo_out[itbo].buft    = moe_bufts[id_dev];
                    itbo++;
                }
            }
            il0 += ngl_per_device[id].n_full();
            for (uint32_t il = il0; il < il0 + ngl_per_device[id].n_part; il++) {
                if (!is_gpu_layer(il)) {
                    continue;
                }
                if (itbo + 2 >= ntbo) {
                    tbo_out[itbo].pattern = nullptr;
                    tbo_out[itbo].buft    = nullptr;
                    itbo++;
                    mparams.tensor_buft_overrides = tbo_out;
                    throw common_params_fit_exception("llama_max_tensor_buft_overrides() == "
                        + std::to_string(ntbo) + " is insufficient for model");
                }

                const size_t id_dev = get_layer_dev(il);
                if (id_dev != id) {
                    LOG_ERR("%s: layer %" PRIu32 " is computed on device %s, but its overflowing weights would be placed on device %s\n",
                        __func__, il, ggml_backend_dev_name(devs[id]), id_dev < nd ? ggml_backend_dev_name(devs[id_dev]) : "out of range");
                    tbo_out[itbo].pattern = nullptr;
                    tbo_out[itbo].buft    = nullptr;
                    itbo++;
                    mparams.tensor_buft_overrides = tbo_out;
                    throw common_params_fit_exception("layer-to-device mapping does not match llama_model::load_tensors, abort");
                }

                const common_layer_fraction_t lf = il == il0 ? ngl_per_device[id].overflow_type : LAYER_FRACTION_MOE;

                tbo_out[itbo].pattern = get_overflow_pattern(il, LAYER_FRACTION_MOE);
                tbo_out[itbo].buft    = moe_bufts[id_dev];
                itbo++;

                if (ggml_backend_buft_is_device_mapped(moe_bufts[id_dev])) {
                    LOG_TRC("%s: layer %" PRIu32 " (compute device %s): MoE weights on %s (device %s)\n",
                        __func__, il, ggml_backend_dev_name(devs[id]),
                        ggml_backend_buft_name(moe_bufts[id_dev]),
                        ggml_backend_dev_name(ggml_backend_buft_get_device(moe_bufts[id_dev])));
                }

                if (lf != LAYER_FRACTION_MOE) {
                    tbo_out[itbo].pattern = get_overflow_pattern(il, lf);
                    tbo_out[itbo].buft    = overflow_bufts[id];
                    itbo++;
                }
            }
            il0 += ngl_per_device[id].n_part;
        }
        tbo_out[itbo].pattern = nullptr;
        tbo_out[itbo].buft    = nullptr;
        itbo++;
        mparams.tensor_buft_overrides = tbo_out;
    };

    // utility function that returns the memory use per device for given numbers of layers per device

    int64_t host_used = 0;
    dmds_t  dmds_last;
    auto get_memory_for_layers = [&](
            const char * func_name,
            const std::vector<ngl_t> & ngl_per_device,
            const std::vector<ggml_backend_buffer_type_t> & overflow_bufts) -> common_fit_layer_measurement {
        llama_model_params mparams_copy = *mparams;
        set_ngl_tensor_split_tbo(ngl_per_device, overflow_bufts, mparams_copy, ts_work.data(), tbo_work.data());

        std::string placement;
        for (size_t id = 0; id < nd; id++) {
            const ngl_t & n = ngl_per_device[id];
            if (!placement.empty()) {
                placement += ", ";
            }
            placement += "device " + std::to_string(id) + ": " + std::to_string(n.n_layer) + " layers";
            if (n.n_part > 0) {
                placement += " + " + std::to_string(n.n_part) + " partial";
            }
        }
        if (placement.empty()) {
            placement = "no layers";
        }

        dmds_t dmd_nl;
        const common_fit_host_account account = measure_main(dmd_nl, nullptr, &mparams_copy, placement);

        host_used = dmd_nl.back().mb.total();

        LOG_TRC("%s: memory for test allocation by device:\n", func_name);
        for (size_t id = 0; id < nd; id++) {
            const ngl_t & n = ngl_per_device[id];
            LOG_TRC(
                "%s: id=%zu, n_layer=%2" PRIu32 ", n_part=%2" PRIu32 ", overflow_type=%d, mem=%6" PRId64 " MiB\n",
                func_name, id, n.n_layer, n.n_part, int(n.overflow_type), dmd_nl[id].mb.total()/MiB);
        }
        LOG_TRC("%s: host fixed of measurement #%llu (%s): mapped %.1f MiB, pinned %.1f MiB\n",
                func_name, (unsigned long long) account.id, placement.c_str(),
                (double) account.mapped/1048576.0, (double) account.pinned/1048576.0);

        common_fit_layer_measurement ret;
        ret.account = account;
        ret.mem.reserve(nd);
        for (size_t id = 0; id < nd; id++) {
            ret.mem.push_back(dmd_nl[id].mb.total());
        }

        dmds_last = std::move(dmd_nl);
        return ret;
    };

    auto check_host_memory = [&](
            const std::vector<ngl_t> & ngl_per_device,
            const std::vector<ggml_backend_buffer_type_t> & overflow_bufts) {

        if (hp_nex == 0) {
            return;
        }
        bool uses_mapped = false;
        for (size_t id = 0; id < nd; id++) {

            if (ngl_per_device[id].n_part > 0 && ggml_backend_buft_is_device_mapped(moe_bufts[id]) &&
                    !common_buft_is_device_expert(moe_bufts[id])) {
                uses_mapped = true;
                break;
            }
        }
        if (!uses_mapped) {
            return;
        }
        (void) get_memory_for_layers(__func__, ngl_per_device, overflow_bufts);

        const int64_t host_free   = dmds_full.back().free;
        const int64_t host_margin = nd < llama_max_devices() ? (int64_t) margins_s[nd] : 0;
        LOG_TRC("%s: mapped MoE weights use %" PRId64 " MiB of host memory, %" PRId64 " MiB free, margin %" PRId64 " MiB\n",
            __func__, host_used/MiB, host_free/MiB, host_margin/MiB);
        if (host_used + host_margin > host_free) {
            throw common_params_fit_exception(
                "the expert weights that do not fit in device memory need " + std::to_string((host_used + host_margin)/MiB) +
                " MiB of host memory, but only " + std::to_string(host_free/MiB) +
                " MiB is available; reduce the context size, use more devices or a lower quantization");
        }
    };

    int64_t global_surplus_cpu_moe = 0;
    dmds_t dmds_cpu_moe;
    std::vector<common_expert_tensor> moe_expert_tensors;
    if (hp_nex > 0) {
        const static std::string pattern_moe_all = "blk\\.\\d+\\.ffn_(up|down|gate_up|gate)_(ch|)exps"; // matches all MoE tensors
        ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
        tbo_work[0] = {pattern_moe_all.c_str(), cpu_buft};
        tbo_work[1] = {nullptr, nullptr};

        llama_model_params mparams_copy = *mparams;
        mparams_copy.tensor_buft_overrides = tbo_work.data();

        LOG_TRC("%s: getting device memory data with all MoE tensors moved to system memory:\n", __func__);
        measure_main(dmds_cpu_moe, &moe_expert_tensors, &mparams_copy);

        for (size_t id = 0; id < nd; id++) {
            global_surplus_cpu_moe += dmds_cpu_moe[id].free;
            global_surplus_cpu_moe -= int64_t(dmds_cpu_moe[id].mb.total()) + margins[id];
        }

        if (global_surplus_cpu_moe > 0) {
            LOG_TRC("%s: with only dense weights in device memory there is a total surplus of %" PRId64 " MiB\n",
                __func__, global_surplus_cpu_moe/MiB);
        } else {
            LOG_TRC("%s: with only dense weights in device memory there is still a total deficit of %" PRId64 " MiB\n",
                __func__, -global_surplus_cpu_moe/MiB);
        }

        std::fill(tbo_work.begin(), tbo_work.end(), llama_model_tensor_buft_override{nullptr, nullptr});
    }

    std::vector<int64_t> targets; // maximum acceptable memory use per device
    targets.reserve(nd);
    for (size_t id = 0; id < nd; id++) {
        targets.push_back(dmds_full[id].free - margins[id]);
        LOG_TRC("%s: id=%zu, target=%" PRId64 " MiB\n", __func__, id, targets[id]/MiB);
    }

    std::vector<ggml_backend_buffer_type_t> overflow_bufts; // which bufts the first partial layer of a device overflows to:
    overflow_bufts.reserve(nd);
    for (size_t id = 0; id < nd; id++) {
        overflow_bufts.push_back(ggml_backend_cpu_buffer_type());
    }

    std::vector<ngl_t> ngl_per_device(nd);
    std::vector<int64_t> mem = get_memory_for_layers(__func__, ngl_per_device, overflow_bufts).mem;

    auto apply_expert_budgets = [&](const std::vector<ngl_t> & ngl_cur) {
        if (hp_nex == 0) {
            return;
        }

        std::vector<int> layer_dev((size_t) hp_ngl + 2, -1);
        std::vector<int> dev_first(nd, -1);
        std::vector<int> dev_last(nd, -1);
        uint32_t i_gpu_start = 0;
        uint32_t act_gpu     = 0;
        {
            const uint32_t n_gpu = (uint32_t) mparams->n_gpu_layers;
            i_gpu_start = hp_ngl + 1 > n_gpu ? hp_ngl + 1 - n_gpu : 0;
            act_gpu     = n_gpu < hp_ngl + 1 ? n_gpu : hp_ngl + 1;

            std::vector<float> split_points(nd);
            float split_sum = 0.0f;
            for (size_t id = 0; id < nd; id++) {
                split_sum += tensor_split[id];
                split_points[id] = split_sum;
            }
            if (split_sum > 0.0f) {
                for (size_t id = 0; id < nd; id++) {
                    split_points[id] /= split_sum;
                }
            }

            auto get_layer_dev = [&](uint32_t il) -> size_t {
                if (act_gpu == 0 || il < i_gpu_start || il - i_gpu_start >= act_gpu) {
                    return (size_t) -1;
                }
                return nd == 1 ? 0 :
                    std::upper_bound(split_points.begin(), split_points.end(), llama_layer_split_fraction(il, i_gpu_start, act_gpu, hp_ngl)) - split_points.begin();
            };

            for (uint32_t il = i_gpu_start; il < i_gpu_start + act_gpu && (size_t) il < layer_dev.size(); il++) {
                const size_t id_dev = get_layer_dev(il);
                if (id_dev < nd) {
                    layer_dev[il] = (int) id_dev;
                    if (dev_first[id_dev] < 0) {
                        dev_first[id_dev] = (int) il;
                    }
                    dev_last[id_dev] = (int) il;
                }
            }

            std::string ranges = i_gpu_start > 0 ? "CPU 0.." + std::to_string(i_gpu_start - 1) : "CPU none";
            for (size_t id = 0; id < nd; id++) {
                ranges += ", " + dev_names[id] + " ";
                if (dev_first[id] < 0) {
                    ranges += "none";
                } else {
                    ranges += std::to_string(dev_first[id]) + ".." + std::to_string(dev_last[id]);
                    if (dev_last[id] == (int) hp_ngl) {
                        ranges += " (out)";
                    }
                }
            }
            LOG_TRC("%s: layer ranges: %s\n", __func__, ranges.c_str());
        }

        std::vector<int> tensor_dev = layer_dev;
        if (!all_expert_store) {
            std::fill(tensor_dev.begin(), tensor_dev.end(), -1);
            uint32_t il0 = i_gpu_start;
            for (size_t id = 0; id < nd; id++) {
                il0 += ngl_cur[id].n_full();
                for (uint32_t il = il0; il < il0 + ngl_cur[id].n_part && (size_t) il < tensor_dev.size(); il++) {
                    if (layer_dev[il] == (int) id) {
                        tensor_dev[il] = (int) id;
                    }
                }
                il0 += ngl_cur[id].n_part;
            }
        }

        std::vector<std::vector<common_expert_tensor>> dev_tensors(nd);
        for (const common_expert_tensor & t : moe_expert_tensors) {
            if (t.layer >= 0 && (size_t) t.layer < tensor_dev.size() && tensor_dev[t.layer] >= 0) {
                dev_tensors[(size_t) tensor_dev[t.layer]].push_back(t);
            }
        }

        std::vector<int64_t> mem_final;

        common_fit_host_account gate_account;
        if (all_expert_store) {
            const common_fit_layer_measurement final_measurement = get_memory_for_layers(__func__, ngl_cur, overflow_bufts);
            mem_final    = final_measurement.mem;
            gate_account = final_measurement.account;
            if (rank_snapshot_output && rank_snapshot_output->size() == nd) {
                for (size_t id = 0; id < nd; ++id) {
                    int64_t exp_total = 0;
                    for (const auto & t : dev_tensors[id]) {
                        exp_total += int64_t(t.blob_bytes) * int64_t(t.n_expert);
                    }
                    if (exp_total > 0) {
                        (*rank_snapshot_output)[id].all_expert_bytes = exp_total;
                    }
                }
            }
        }

        int64_t host_complement = 0;

        const size_t n_stage = 1;

        std::vector<size_t> slot_budgets(nd, 0);
        bool has_experts = false;

        std::vector<std::vector<size_t>> host_each(nd);
        for (size_t id = 0; id < nd; id++) {
            if (!common_buft_is_device_expert(moe_bufts[id])) {
                continue;
            }

            int64_t surplus;
            if (all_expert_store) {

                surplus = dmds_last[id].free - mem_final[id] - margins[id];
            } else {
                surplus = dmds_cpu_moe[id].free - int64_t(dmds_cpu_moe[id].mb.total()) - margins[id];
            }

            const llama_memory_breakdown_data & mb_dev = all_expert_store ? dmds_last[id].mb : dmds_cpu_moe[id].mb;
            const size_t first_range = common_fit_uses_full_budget() ? mb_dev.compute_prefill : 0;
            const size_t reserve_margin = first_range > 0 ? spare_bytes(first_range) : 0;
            size_t reserve_total = first_range + reserve_margin;
            if (reserve_total > 0) {
                const size_t reserve_region = common_expert_workspace_size(first_range, reserve_margin);
                const int64_t region_cost  = (int64_t) (reserve_region - first_range);
                if (surplus < region_cost) {

                    reserve_total = 0;
                } else {
                    surplus -= region_cost;
                }
            }

            if (surplus <= 0) {

                size_t slot_used_none = 0;
                size_t host_bytes_none = 0;
                size_t host_peak_none = 0;
                if (!common_expert_plan(moe_bufts[id], dev_tensors[id], 0, &slot_used_none, &host_bytes_none,
                        &host_peak_none, &host_each[id])) {
                    throw common_params_fit_exception("expert store: the buffer type of device " + std::to_string(id) +
                        " has no placement plan, abort");
                }
                if (!dev_tensors[id].empty()) {
                    throw common_params_fit_exception(
                        "expert store: device " + std::to_string(id) + " has no VRAM surplus for expert slots,"
                        " so the " + std::to_string((host_peak_none + MiB - 1)/MiB) +
                        " MiB scratch of one prefill batch cannot be allocated; reduce the context size,"
                        " use more devices or a lower quantization");
                }

                set_limit(moe_bufts[id], 0, 0, 0);
                continue;
            }
            if (dev_tensors[id].empty()) {

                set_limit(moe_bufts[id], 0, 0, 0);
                continue;
            }

            size_t stage_bytes = 0;
            size_t stage_peak  = 0;
            size_t slot_budget = (size_t) surplus;
            size_t slot_used   = 0;
            size_t host_bytes  = 0;
            for (int round = 0; round < 64; ++round) {
                if (!common_expert_plan(moe_bufts[id], dev_tensors[id], slot_budget, &slot_used, &host_bytes, &stage_peak)) {
                    throw common_params_fit_exception("expert store: the buffer type of device " + std::to_string(id) +
                        " has no placement plan, abort");
                }
                const size_t next = std::min(stage_peak, (size_t) surplus / n_stage);
                if (next == stage_bytes) {
                    break;
                }
                stage_bytes = next;
                slot_budget = (size_t) surplus - stage_bytes * n_stage;
            }
            double routed_share = -1.0;
            if (!common_expert_plan(moe_bufts[id], dev_tensors[id], slot_budget, &slot_used, &host_bytes, &stage_peak,
                    &host_each[id], (int) hp_neu, &routed_share)) {
                throw common_params_fit_exception("expert store: the buffer type of device " + std::to_string(id) +
                    " has no placement plan, abort");
            }

            if (stage_peak > stage_bytes) {

                throw common_params_fit_exception(
                    "expert store: device " + std::to_string(id) + " needs " +
                    std::to_string((stage_peak + MiB - 1)/MiB) + " MiB of scratch for the host experts of one prefill batch (one region per expert tensor kind)"
                    " and " + std::to_string(n_stage) + " CUDA streams stage on these weights, but only " +
                    std::to_string(stage_bytes/MiB) + " MiB per stream fit (short by " +
                    std::to_string((stage_peak - stage_bytes + MiB - 1)/MiB) +
                    " MiB per stream); reduce the context size, use more devices or a lower quantization");
            }
            set_limit(moe_bufts[id], slot_budget, stage_bytes, reserve_total);

            common_expert_record_plan(moe_bufts[id], slot_used, host_bytes);

            const llama_memory_breakdown_data & mb = mb_dev;
            const double hit = slot_used + host_bytes > 0
                ? 100.0 * (double) slot_used / (double) (slot_used + host_bytes) : 0.0;
            const std::string range = dev_first[id] < 0 ? "none" :
                std::to_string(dev_first[id]) + ".." + std::to_string(dev_last[id]) +
                (dev_last[id] == (int) hp_ngl ? " (out)" : "");
            LOG_INF("%s: device %zu (layers %s): dense %.0f MiB, context %.0f MiB, compute %.0f MiB, expert slots %.0f MiB (budget %.0f MiB), scratch %.0f MiB, host complement %.0f MiB, decode hit %.0f%% (uniform), reserve %.0f MiB\n",
                __func__, id, range.c_str(),
                (double) mb.model/MiB, (double) mb.context/MiB, (double) mb.compute/MiB,
                slot_used/1024.0/1024.0, slot_budget/1024.0/1024.0, stage_bytes/1024.0/1024.0,
                host_bytes/1024.0/1024.0, hit, (double) reserve_total/1024.0/1024.0);
            LOG_TRC("%s: device %zu: scratch reserved for %zu CUDA stream(s): %.0f MiB each, %.0f MiB in total\n",
                __func__, id, n_stage, stage_bytes/1024.0/1024.0, (double) n_stage * stage_bytes/1024.0/1024.0);

            const size_t slot_slack    = slot_budget > slot_used  ? slot_budget - slot_used  : 0;
            const size_t scratch_slack = stage_bytes > stage_peak ? stage_bytes - stage_peak : 0;
            LOG_TRC("%s: device %zu budget: margin %.0f MiB (user target), slot remainder %.0f MiB (whole experts), scratch slack %.0f MiB; basis surplus %.0f MiB = free %.0f - accounted %.0f - margin %.0f\n",
                __func__, id,
                margins[id]/1024.0/1024.0, slot_slack/1024.0/1024.0, scratch_slack/1024.0/1024.0,
                surplus/1024.0/1024.0, dmds_last[id].free/1024.0/1024.0, mem_final[id]/1024.0/1024.0, margins[id]/1024.0/1024.0);
            slot_budgets[id] = slot_budget;
            has_experts = true;
            host_complement += (int64_t) host_bytes;
        }

        if (has_experts) {
            size_t min_slot = SIZE_MAX;
            size_t max_slot = 0;
            size_t min_id   = 0;
            size_t max_id   = 0;
            for (size_t id = 0; id < nd; id++) {
                if (slot_budgets[id] < min_slot) {
                    min_slot = slot_budgets[id];
                    min_id   = id;
                }
                if (slot_budgets[id] > max_slot) {
                    max_slot = slot_budgets[id];
                    max_id   = id;
                }
            }
            LOG_TRC("%s: expert slot budgets: min %.0f MiB (device %zu), max %.0f MiB (device %zu), difference %.0f MiB\n",
                __func__, min_slot/1024.0/1024.0, min_id, max_slot/1024.0/1024.0, max_id,
                (max_slot - min_slot)/1024.0/1024.0);
        }

        if (all_expert_store) {

            std::vector<int> order(nd);
            for (size_t id = 0; id < nd; id++) {
                order[id] = (int) id;
            }
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                return strcmp(ggml_backend_buft_name(moe_bufts[(size_t) a]),
                              ggml_backend_buft_name(moe_bufts[(size_t) b])) < 0;
            });
            std::vector<int>    seq_dev;
            std::vector<size_t> seq_size;
            for (int id : order) {
                if (!common_buft_is_device_expert(moe_bufts[(size_t) id])) {
                    continue;
                }
                for (const size_t bytes : host_each[(size_t) id]) {
                    seq_dev.push_back(id);
                    seq_size.push_back(bytes);
                }
            }

            int64_t arena_total = 0;
            for (const size_t bytes : seq_size) {
                arena_total += (int64_t) bytes;
            }
            if (arena_total != host_complement) {
                throw std::runtime_error(
                    "expert store host complement: the expert plan does not add up: the per tensor breakdown of the "
                    "host arenas is " + std::to_string(arena_total/MiB) + " MiB, the plan says " +
                    std::to_string(host_complement/MiB) + " MiB; abort");
            }

            constexpr size_t max_nodes = 64;
            int64_t node_bytes[max_nodes] = {};
            int64_t node_avail[max_nodes] = {};
            int     node_ids  [max_nodes] = {};
            size_t  n_nodes   = max_nodes;
            int     fail_node  = -1;
            size_t  fail_bytes = 0;
            int64_t fail_avail = 0;

            if (!gate_account.valid) {
                throw std::runtime_error(
                    "expert store host complement: the final placement has no host memory accounting, abort");
            }
            int64_t gate_mapped = gate_account.mapped;
            const int64_t gate_pinned = gate_account.pinned;
            const int64_t gate_ple    = gate_account.ple;
            const int64_t gate_embd   = gate_account.embd;

            const bool ple_read_before = mparams->ple_host_read;
            if (ple_read_before) {
                gate_mapped += gate_embd - gate_ple;
            }

            if (!ple_read_before) {
                common_fit_ple_host_read(mparams, devs, seq_dev, seq_size, arena_total, &gate_mapped,
                    gate_pinned, gate_ple, gate_embd, cache_ram_mib,  true);
                if (mparams->ple_host_read) {

                    return;
                }
            }

            LOG_INF("%s: the host memory gate uses the fixed terms of measurement #%llu (%s) for the plan of the placement: mapped %.1f MiB, pinned %.1f MiB, n-gram table %.1f MiB, embedding %.1f MiB; the expert arenas are %.1f MiB\n",
                __func__, (unsigned long long) gate_account.id,
                gate_account.placement.empty() ? "no placement" : gate_account.placement.c_str(),
                (double) gate_mapped/MiB, (double) gate_pinned/MiB,
                (double) gate_ple/MiB, (double) gate_embd/MiB, (double) arena_total/MiB);

            check_limit(__func__, arena_total, gate_mapped, gate_pinned,
                "the layer placement");

            const int check = common_expert_check_host_nodes(devs, seq_dev, seq_size,
                gate_mapped, gate_pinned, mparams->ple_host_read,
                node_bytes, node_avail, node_ids, &n_nodes, &fail_node, &fail_bytes, &fail_avail);

            if (check != 0 && n_nodes > 0) {
                int64_t node_total = 0;
                for (size_t n = 0; n < n_nodes; n++) {
                    node_total += node_bytes[n];
                }
                const int64_t expected = common_fit_host_demand(arena_total, gate_mapped, gate_pinned);
                if (node_total == arena_total) {

                    LOG_TRC("%s: the nodes carry the expert arenas per tensor, the fixed terms are accounted per node in the plan\n",
                        __func__);
                } else if (node_total != expected) {
                    throw std::runtime_error(
                        "expert store host complement: the host memory accounting does not add up: the nodes need " +
                        std::to_string(node_total/MiB) + " MiB, but the expert arenas (" + std::to_string(arena_total/MiB) +
                        " MiB), the mapped weights (" + std::to_string(gate_mapped/MiB) + " MiB) and the pinned buffers (" +
                        std::to_string(gate_pinned/MiB) + " MiB) add up to " + std::to_string(expected/MiB) + " MiB; abort");
                }
            }

            if (check < 0) {

                const int64_t deficit = (int64_t) fail_bytes - fail_avail;
                throw std::runtime_error(
                    "expert store host complement: the host arenas need " + std::to_string(fail_bytes/MiB) +
                    " MiB of NUMA node memory, the nodes hold " + std::to_string(fail_avail/MiB) +
                    " MiB (including " + std::to_string(gate_mapped/MiB) + " MiB mapped weights and " +
                    std::to_string(gate_pinned/MiB) + " MiB pinned buffers; short by " +
                    std::to_string((deficit > 0 ? deficit : 0)/MiB) +
                    " MiB); per node: " + common_fit_host_nodes_per_node(node_bytes, node_avail, node_ids, n_nodes, MiB) +
                    "; reduce the context size, use more devices or a lower quantization");
            }
            if (check == 0) {
                const int64_t host_free   = dmds_full.back().free;
                const int64_t host_margin = nd < llama_max_devices() ? (int64_t) margins_s[nd] : 0;
                const int64_t host_needed = host_complement + host_margin;
                LOG_TRC("%s: expert store host complement %" PRId64 " MiB, %" PRId64 " MiB free, margin %" PRId64 " MiB\n",
                    __func__, host_complement/MiB, host_free/MiB, host_margin/MiB);
                if (host_needed > host_free) {

                    throw std::runtime_error(
                        "expert store host complement needs " + std::to_string(host_needed/MiB) +
                        " MiB of host memory, but only " + std::to_string(host_free/MiB) +
                        " MiB is available (short by " + std::to_string((host_needed - host_free)/MiB) +
                        " MiB); reduce the context size, use more devices or a lower quantization");
                }
            } else {

                std::string per_node;
                int64_t     total = 0;
                for (size_t n = 0; n < n_nodes; n++) {
                    if (node_bytes[n] == 0) {
                        continue;
                    }
                    total += node_bytes[n];
                    per_node += " node " + std::to_string(node_ids[n]) + ": " + std::to_string(node_bytes[n]/MiB) + " MiB,";
                }
                if (per_node.empty()) {
                    per_node = " none";
                }
                LOG_TRC("%s: expert store host complement %" PRId64 " MiB fits, per NUMA node:%s\n",
                    __func__, total/MiB, per_node.c_str());
            }
        }
    };

    auto apply_expert_budgets_fixed = [&](const std::vector<ngl_t> & ngl_cur) {
        const bool ple_read_before = mparams->ple_host_read;
        apply_expert_budgets(ngl_cur);
        if (mparams->ple_host_read && !ple_read_before) {
            LOG_INF("%s: the n-gram table is read row by row: re-measuring the final placement with that graph\n", __func__);
            apply_expert_budgets(ngl_cur);
        }
    };

    auto balanced_expert_split = [&](std::vector<ngl_t> & ngl_out, std::vector<int64_t> & mem_out,
                                      const std::vector<ngl_t> * = nullptr) {
        const uint32_t n_gpu_layers = hp_ngl + 1;

        auto split_layers = [&](const std::vector<int64_t> & weight, std::vector<uint32_t> & out) -> bool {

            out.assign(nd, 0);

            int64_t sum = 0;
            for (size_t id = 0; id < nd; id++) {
                sum += std::max<int64_t>(weight[id], 0);
            }
            if (sum <= 0) {
                return false;
            }
            std::vector<int64_t> rem(nd, 0);
            uint32_t assigned = 0;
            for (size_t id = 0; id < nd; id++) {
                const int64_t scaled = (int64_t) n_gpu_layers * std::max<int64_t>(weight[id], 0);
                out[id] = (uint32_t) (scaled / sum);
                rem[id] = scaled % sum;
                assigned += out[id];
            }
            while (assigned < n_gpu_layers) {
                size_t best_id = nd;
                for (size_t id = 0; id < nd; id++) {
                    if (rem[id] > 0 && (best_id == nd || rem[id] > rem[best_id])) {
                        best_id = id;
                    }
                }
                if (best_id == nd) {
                    break;
                }
                out[best_id]++;
                rem[best_id] = 0;
                assigned++;
            }
            if (nd > 1 && out[nd - 1] == 0) {
                size_t best_id = 0;
                for (size_t id = 1; id + 1 < nd; id++) {
                    if (out[id] > out[best_id]) {
                        best_id = id;
                    }
                }
                if (out[best_id] == 0) {
                    return false;
                }
                out[best_id]--;
                out[nd - 1] = 1;
            }
            return true;
        };

        std::vector<int64_t> weight(targets.begin(), targets.end());
        std::vector<uint32_t> layers(nd);
        if (!split_layers(weight, layers)) {
            throw common_params_fit_exception("expert store: cannot split the " + std::to_string(n_gpu_layers) +
                " layers over " + std::to_string(nd) + " devices with a non-negative memory target, abort");
        }

        std::vector<uint32_t> best = layers;
        std::vector<int64_t> best_mem;
        int64_t best_min = INT64_MIN;
        bool measured = false;

        std::vector<int64_t> fail_mem;
        int64_t fail_deficit = INT64_MAX;

        for (int round = 0; round < 32; round++) {
            for (size_t id = 0; id < nd; id++) {
                ngl_out[id].n_layer = layers[id];
                ngl_out[id].n_part  = 0;
            }
            mem_out = get_memory_for_layers(__func__, ngl_out, overflow_bufts).mem;

            bool fits = true;
            int64_t deficit = 0;
            for (size_t id = 0; id < nd; id++) {
                if (mem_out[id] > targets[id]) {
                    fits = false;
                    deficit += mem_out[id] - targets[id];
                }
            }
            if (deficit < fail_deficit) {
                fail_deficit = deficit;
                fail_mem     = mem_out;
            }
            if (fits) {

                int64_t worst = INT64_MAX;
                for (size_t id = 0; id < nd; id++) {
                    worst = std::min(worst, targets[id] - mem_out[id]);
                }
                if (!measured || worst > best_min) {
                    best_min = worst;
                    best     = layers;
                    best_mem = mem_out;
                    measured = true;
                }
            }

            std::vector<int64_t> avail(nd);
            for (size_t id = 0; id < nd; id++) {
                avail[id] = std::max<int64_t>(targets[id] - mem_out[id], 0);
            }
            std::vector<uint32_t> next;
            if (!split_layers(avail, next) || next == layers) {
                break;
            }
            layers = next;
        }

        if (!measured) {

            const std::vector<int64_t> & need = fail_mem.empty() ? mem_out : fail_mem;
            std::string detail;
            for (size_t id = 0; id < nd; id++) {
                const int64_t short_by = need[id] > targets[id] ? need[id] - targets[id] : 0;
                detail += "\n  " + dev_names[id] + ": needs " + std::to_string(need[id]/MiB) +
                    " MiB, target " + std::to_string(targets[id]/MiB) + " MiB, short " +
                    std::to_string(short_by/MiB) + " MiB";
            }
            throw common_params_fit_exception(
                "expert store: no integer layer split keeps the dense weights, the KV cache and the compute buffers"
                " of every device within its memory target:" + detail +
                "\nreduce the context size, use more devices or a lower quantization");
        }
        for (size_t id = 0; id < nd; id++) {
            ngl_out[id].n_layer = best[id];
            ngl_out[id].n_part  = 0;
        }
        mem_out = best_mem;
        return true;
    };

    if (user_ts || user_ngl) {
        int64_t n_gpu = mparams->n_gpu_layers;
        if (n_gpu < 0 || n_gpu > (int64_t) hp_ngl + 1) {
            n_gpu = (int64_t) hp_ngl + 1;
        }
        mparams->n_gpu_layers = (int) n_gpu;

        std::vector<float> split(nd, 1.0f);
        if (nd > 1) {
            for (size_t id = 0; id < nd; id++) {
                split[id] = user_ts ? mparams->tensor_split[id] : (float) dmds_full[id].free;
            }
        }

        if (!user_ts && nd > 1) {
            for (size_t id = 0; id < nd; id++) {
                tensor_split[id] = split[id];
            }
        }

        std::vector<ngl_t> ngl_user(nd);
        {
            const uint32_t n_all       = hp_ngl + 1;
            const uint32_t i_gpu_start = n_all > uint32_t(n_gpu) ? n_all - uint32_t(n_gpu) : 0;
            const uint32_t act_gpu     = std::min(uint32_t(n_gpu), n_all);

            float split_sum = 0.0f;
            for (size_t id = 0; id < nd; id++) {
                split_sum += split[id];
                split[id] = split_sum;
            }
            if (split_sum > 0.0f) {
                for (size_t id = 0; id < nd; id++) {
                    split[id] /= split_sum;
                }
            }
            for (uint32_t il = i_gpu_start; il < i_gpu_start + act_gpu; il++) {
                const size_t id_dev = nd == 1 ? 0 :
                    std::upper_bound(split.begin(), split.end(), llama_layer_split_fraction(il, i_gpu_start, act_gpu, hp_ngl)) - split.begin();
                ngl_user[id_dev].n_layer++;
            }
        }

                check_host_memory(ngl_user, overflow_bufts);
        set_ngl_tensor_split_tbo(ngl_user, overflow_bufts, *mparams, tensor_split, tensor_buft_overrides, true);
        apply_expert_budgets_fixed(ngl_user);
        return;
    }

    if (all_expert_store) {
        balanced_expert_split(ngl_per_device, mem);
        check_host_memory(ngl_per_device, overflow_bufts);
        set_ngl_tensor_split_tbo(ngl_per_device, overflow_bufts, *mparams, tensor_split, tensor_buft_overrides);
        apply_expert_budgets_fixed(ngl_per_device);
        return;
    }

    // optimize the number of layers per device using the method of false position:
    //   - ngl_per_device has 0 layers for each device, lower bound
    //   - try a "high" configuration where a device is given all unassigned layers
    //   - interpolate the memory use / layer between low and high linearly to get a guess where it meets our target
    //   - check memory use of our guess, replace either the low or high bound
    //   - once we only have a difference of a single layer, stop and return the lower bound that just barely still fits
    //   - the last device has the output layer, which cannot be a partial layer
    if (hp_nex == 0) {
        LOG_TRC("%s: filling dense layers back-to-front:\n", __func__);
    } else {
        LOG_TRC("%s: filling dense-only layers back-to-front:\n", __func__);
    }
    for (int id = nd - 1; id >= 0; id--) {
        uint32_t n_unassigned = hp_ngl + 1;
        for (size_t jd = id + 1; jd < nd; ++jd) {
            assert(n_unassigned >= ngl_per_device[jd].n_layer);
            n_unassigned -= ngl_per_device[jd].n_layer;
        }

        std::vector<ngl_t> ngl_per_device_high = ngl_per_device;
        ngl_per_device_high[id].n_layer = n_unassigned;
        if (hp_nex > 0) {
            ngl_per_device_high[id].n_part = size_t(id) < nd - 1 ? ngl_per_device_high[id].n_layer : ngl_per_device_high[id].n_layer - 1;
        }
        if (ngl_per_device_high[id].n_layer > 0) {
            std::vector<int64_t> mem_high = get_memory_for_layers(__func__, ngl_per_device_high, overflow_bufts).mem;
            if (mem_high[id] > targets[id]) {
                assert(ngl_per_device_high[id].n_layer > ngl_per_device[id].n_layer);
                uint32_t delta = ngl_per_device_high[id].n_layer - ngl_per_device[id].n_layer;
                LOG_TRC("%s: start filling device %" PRIu32 ", delta=%" PRIu32 "\n", __func__, id, delta);
                while (delta > 1) {
                    uint32_t step_size = int64_t(delta) * (targets[id] - mem[id]) / (mem_high[id] - mem[id]);
                    step_size = std::max(step_size, uint32_t(1));
                    step_size = std::min(step_size, delta - 1);

                    std::vector<ngl_t> ngl_per_device_test = ngl_per_device;
                    ngl_per_device_test[id].n_layer += step_size;
                    if (hp_nex) {
                        ngl_per_device_test[id].n_part += size_t(id) == nd - 1 && ngl_per_device_test[id].n_part == 0 ?
                            step_size - 1 : step_size; // the first layer is the output layer which must always be full
                    }
                    const std::vector<int64_t> mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts).mem;

                    if (mem_test[id] <= targets[id]) {
                        ngl_per_device = ngl_per_device_test;
                        mem            = mem_test;
                        LOG_TRC("%s: set ngl_per_device[%d].n_layer=%" PRIu32 "\n", __func__, id, ngl_per_device[id].n_layer);
                    } else {
                        ngl_per_device_high = ngl_per_device_test;
                        mem_high            = mem_test;
                        LOG_TRC("%s: set ngl_per_device_high[%d].n_layer=%" PRIu32 "\n", __func__, id, ngl_per_device_high[id].n_layer);
                    }
                    delta = ngl_per_device_high[id].n_layer - ngl_per_device[id].n_layer;
                }
            } else {
                assert(ngl_per_device_high[id].n_layer == n_unassigned);
                ngl_per_device = ngl_per_device_high;
                mem            = mem_high;
                LOG_TRC("%s: set ngl_per_device[%d].n_layer=%" PRIu32 "\n", __func__, id, ngl_per_device[id].n_layer);
            }
        }

        const int64_t projected_margin = dmds_full[id].free - mem[id];
        LOG_TRC(
            "%s:   - %s: %2" PRIu32 " layers, %6" PRId64 " MiB used, %6" PRId64 " MiB free\n",
            __func__, dev_names[id].c_str(), ngl_per_device[id].n_layer, mem[id]/MiB, projected_margin/MiB);
    }
    if (hp_nex == 0 || global_surplus_cpu_moe <= 0) {
        check_host_memory(ngl_per_device, overflow_bufts);
        set_ngl_tensor_split_tbo(ngl_per_device, overflow_bufts, *mparams, tensor_split, tensor_buft_overrides);
        apply_expert_budgets_fixed(ngl_per_device);
        return;
    }

    // step 4: for a MoE model where all dense tensors fit,
    //     convert the dense-only layers in the back to full layers in the front until all devices are full
    // essentially the same procedure as for the dense-only layers except front-to-back
    // also, try fitting at least part of one more layer to reduce waste for "small" GPUs with e.g. 24 GiB VRAM

    size_t id_dense_start = nd;
    for (int id = nd - 1; id >= 0; id--) {
        if (ngl_per_device[id].n_layer > 0) {
            id_dense_start = id;
            continue;
        }
        break;
    }
    assert(id_dense_start < nd);

    LOG_TRC("%s: converting dense-only layers to full layers and filling them front-to-back with overflow to next device/system memory:\n", __func__);
    for (size_t id = 0; id <= id_dense_start && id_dense_start < nd; id++) {
        std::vector<ngl_t> ngl_per_device_high = ngl_per_device;
        for (size_t jd = id_dense_start; jd < nd; jd++) {
            const uint32_t n_layer_move = jd < nd - 1 ? ngl_per_device_high[jd].n_layer : ngl_per_device_high[jd].n_layer - 1;
            ngl_per_device_high[id].n_layer += n_layer_move;
            ngl_per_device_high[jd].n_layer -= n_layer_move;
            ngl_per_device_high[jd].n_part = 0;
        }
        size_t id_dense_start_high = nd - 1;
        std::vector<int64_t> mem_high = get_memory_for_layers(__func__, ngl_per_device_high, overflow_bufts).mem;

        if (mem_high[id] > targets[id]) {
            assert(ngl_per_device_high[id].n_full() >= ngl_per_device[id].n_full());
            uint32_t delta = ngl_per_device_high[id].n_full() - ngl_per_device[id].n_full();

            while (delta > 1 && id_dense_start < nd) {
                uint32_t step_size = int64_t(delta) * (targets[id] - mem[id]) / (mem_high[id] - mem[id]);
                step_size = std::max(step_size, uint32_t(1));
                step_size = std::min(step_size, delta - 1);

                std::vector<ngl_t> ngl_per_device_test = ngl_per_device;
                size_t id_dense_start_test = id_dense_start;
                uint32_t n_converted_test = 0;
                for (;id_dense_start_test < nd; id_dense_start_test++) {
                    const uint32_t n_convert_jd = std::min(step_size - n_converted_test, ngl_per_device_test[id_dense_start_test].n_part);
                    ngl_per_device_test[id_dense_start_test].n_layer -= n_convert_jd;
                    ngl_per_device_test[id_dense_start_test].n_part -= n_convert_jd;
                    ngl_per_device_test[id].n_layer += n_convert_jd;
                    n_converted_test += n_convert_jd;

                    if (ngl_per_device_test[id_dense_start_test].n_part > 0) {
                        break;
                    }
                }
                const std::vector<int64_t> mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts).mem;

                if (mem_test[id] <= targets[id]) {
                    ngl_per_device = ngl_per_device_test;
                    mem            = mem_test;
                    id_dense_start = id_dense_start_test;
                    LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part)=(%" PRIu32 ", %" PRIu32 "), id_dense_start=%zu\n",
                        __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);
                } else {
                    ngl_per_device_high = ngl_per_device_test;
                    mem_high            = mem_test;
                    id_dense_start_high = id_dense_start_test;
                    LOG_TRC("%s: set ngl_per_device_high[%zu].(n_layer, n_part)=(%" PRIu32 ", %" PRIu32 "), id_dense_start_high=%zu\n",
                        __func__, id, ngl_per_device_high[id].n_layer, ngl_per_device_high[id].n_part, id_dense_start_high);
                }
                assert(ngl_per_device_high[id].n_full() >= ngl_per_device[id].n_full());
                delta = ngl_per_device_high[id].n_full() - ngl_per_device[id].n_full();
            }
        } else {
            ngl_per_device = ngl_per_device_high;
            mem            = mem_high;
            id_dense_start = id_dense_start_high;
            LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part)=(%" PRIu32 ", %" PRIu32 "), id_dense_start=%zu\n",
                __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);
        }

        if (id_dense_start < nd && ngl_per_device[id_dense_start].n_part > 0 &&
                ngl_per_device[id_dense_start].n_layer > (id < nd - 1 ? 0 : 1)) {
            std::vector<ngl_t> ngl_per_device_test = ngl_per_device;
            size_t id_dense_start_test = id_dense_start;
            ngl_per_device_test[id_dense_start_test].n_layer--;
            ngl_per_device_test[id_dense_start_test].n_part--;
            ngl_per_device_test[id].n_layer++;
            ngl_per_device_test[id].n_part++;
            if (ngl_per_device_test[id_dense_start_test].n_part == 0) {
                id_dense_start_test++;
            }
            ngl_per_device_test[id].overflow_type = LAYER_FRACTION_UP;
            std::vector<ggml_backend_buffer_type_t> overflow_bufts_test = overflow_bufts;
            if (id < nd - 1) {
                overflow_bufts_test[id] = ggml_backend_dev_buffer_type(devs[id + 1]);
            }
            LOG_TRC("%s: trying to fit one extra layer with overflow_type=LAYER_FRACTION_UP\n", __func__);
            std::vector<int64_t> mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts_test).mem;
            if (mem_test[id] < targets[id] && (id + 1 == nd || mem_test[id + 1] < targets[id + 1])) {
                ngl_per_device = ngl_per_device_test;
                overflow_bufts = overflow_bufts_test;
                mem            = mem_test;
                id_dense_start = id_dense_start_test;
                LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part, overflow_type)=(%" PRIu32 ", %" PRIu32 ", UP), id_dense_start=%zu\n",
                    __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);

                ngl_per_device_test[id].overflow_type = LAYER_FRACTION_GATE;
                LOG_TRC("%s: trying to fit one extra layer with overflow_type=LAYER_FRACTION_GATE\n", __func__);
                mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts_test).mem;
                if (mem_test[id] < targets[id] && (id + 1 == nd || mem_test[id + 1] < targets[id + 1])) {
                    ngl_per_device = ngl_per_device_test;
                    overflow_bufts = overflow_bufts_test;
                    mem            = mem_test;
                    id_dense_start = id_dense_start_test;
                    LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part, overflow_type)=(%" PRIu32 ", %" PRIu32 ", GATE), id_dense_start=%zu\n",
                        __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);
                }
            } else {
                ngl_per_device_test[id].overflow_type = LAYER_FRACTION_ATTN;
                LOG_TRC("%s: trying to fit one extra layer with overflow_type=LAYER_FRACTION_ATTN\n", __func__);
                mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts_test).mem;
                if (mem_test[id] < targets[id] && (id + 1 == nd || mem_test[id + 1] < targets[id + 1])) {
                    ngl_per_device = ngl_per_device_test;
                    overflow_bufts = overflow_bufts_test;
                    mem            = mem_test;
                    id_dense_start = id_dense_start_test;
                    LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part, overflow_type)=(%" PRIu32 ", %" PRIu32 ", ATTN), id_dense_start=%zu\n",
                        __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);
                }
            }
        }

        const int64_t projected_margin = dmds_full[id].free - mem[id];
        LOG_TRC(
            "%s:   - %s: %2" PRIu32 " layers (%2" PRIu32 " overflowing), %6" PRId64 " MiB used, %6" PRId64 " MiB free\n",
            __func__, dev_names[id].c_str(), ngl_per_device[id].n_layer, ngl_per_device[id].n_part, mem[id]/MiB, projected_margin/MiB);
    }

    // print info for devices that were not changed during the conversion from dense only to full layers:
    for (size_t id = id_dense_start + 1; id < nd; id++) {
        const int64_t projected_margin = dmds_full[id].free - mem[id];
        LOG_TRC(
            "%s:   - %s: %2" PRIu32 " layers (%2" PRIu32 " overflowing), %6" PRId64 " MiB used, %6" PRId64 " MiB free\n",
            __func__, dev_names[id].c_str(), ngl_per_device[id].n_layer, ngl_per_device[id].n_part, mem[id]/MiB, projected_margin/MiB);
    }

    check_host_memory(ngl_per_device, overflow_bufts);
    set_ngl_tensor_split_tbo(ngl_per_device, overflow_bufts, *mparams, tensor_split, tensor_buft_overrides);
    apply_expert_budgets_fixed(ngl_per_device);
}

enum common_params_fit_status common_fit_params(
        const char * path_model,
        llama_model_params * mparams,
        llama_context_params * cparams,
        float * tensor_split,
        llama_model_tensor_buft_override * tensor_buft_overrides,
        size_t * margins,
        bool margins_set,
        uint32_t n_ctx_min,
        int32_t cache_ram_mib,
        const common_fit_extra_model * extra,
        ggml_log_level log_level) {
    const int64_t t0_us = llama_time_us();

    common_fit_log_memory_stage(nullptr, nullptr);

    std::vector<size_t> margins_layer(llama_max_devices());
    for (size_t i = 0; i < margins_layer.size(); i++) {
        margins_layer[i] = margins[i] + (margins_set ? 0 : COMMON_FIT_TARGET_DEFAULT);
    }

    common_params_fit_status status = COMMON_PARAMS_FIT_STATUS_SUCCESS;
    try {
        common_params_fit_impl(path_model, mparams, cparams, tensor_split, tensor_buft_overrides, margins_layer.data(),
            margins, margins_set, n_ctx_min, cache_ram_mib, extra, log_level);
        LOG_TRC("%s: successfully fit params to free device memory\n", __func__);
    } catch (const common_params_fit_exception & e) {
        LOG_WRN("%s: failed to fit params to free device memory: %s\n", __func__, e.what());
        status = COMMON_PARAMS_FIT_STATUS_FAILURE;
    } catch (const std::runtime_error & e) {
        LOG_ERR("%s: encountered an error while trying to fit params to free device memory: %s\n", __func__, e.what());
        status = COMMON_PARAMS_FIT_STATUS_ERROR;
    }
    const int64_t t1_us = llama_time_us();
    LOG_TRC("%s: fitting params to free memory took %.2f seconds\n", __func__, (t1_us - t0_us) * 1e-6);
    return status;
}

void common_memory_breakdown_print(const struct llama_context * ctx) {
    //const auto & devices = ctx->get_model().devices;
    const auto * model = llama_get_model(ctx);

    std::vector<ggml_backend_dev_t> devices;
    for (int i = 0; i < llama_model_n_devices(model); i++) {
        devices.push_back(llama_model_get_device(model, i));
    }

    llama_memory_breakdown memory_breakdown = llama_get_memory_breakdown(ctx);

    std::vector<std::array<std::string, 9>> table_data;
    table_data.reserve(devices.size());

    // same data as the table below, for --log-jsonl consumers
    common_json rows = common_json::array();
    const std::string template_header = "%s: | %s | %s   %s    %s   %s   %s   %s    %s |\n";
    const std::string template_gpu    = "%s: | %s | %s = %s + (%s = %s + %s + %s) + %s |\n";
    const std::string template_other  = "%s: | %s | %s   %s    %s = %s + %s + %s    %s |\n";

    table_data.push_back({template_header, "memory breakdown [MiB]", "total", "free", "self", "model", "context", "compute", "unaccounted"});

    constexpr size_t MiB = 1024 * 1024;
    const std::vector<std::string> desc_prefixes_strip = {"NVIDIA ", "GeForce ", "Tesla ", "AMD ", "Radeon ", "Instinct "};

    // track seen buffer types to avoid double counting:
    std::set<ggml_backend_buffer_type_t> seen_buffer_types;

    // accumulative memory breakdown for each device and for host:
    std::vector<llama_memory_breakdown_data> mb_dev(devices.size());
    llama_memory_breakdown_data              mb_host;

    for (const auto & buft_mb : memory_breakdown) {
        ggml_backend_buffer_type_t          buft = buft_mb.first;
        const llama_memory_breakdown_data & mb   = buft_mb.second;
        if (common_buft_is_device_expert(buft)) {

            size_t slot_bytes = 0;
            size_t host_bytes = 0;
            size_t stage_bytes = 0;
            if (common_expert_get_allocation(buft, &slot_bytes, &host_bytes, &stage_bytes)) {
                mb_host.model += host_bytes;
                ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
                for (size_t i = 0; i < devices.size(); i++) {
                    if (devices[i] == dev) {
                        mb_dev[i].model += slot_bytes + stage_bytes;
                        break;
                    }
                }
            } else {
                mb_host.model   += mb.model;
                mb_host.context += mb.context;
                mb_host.compute += mb.compute;
            }
            seen_buffer_types.insert(buft);
            continue;
        }
        if (common_buft_is_host_memory(buft)) {

            mb_host.model   += mb.model;
            mb_host.context += mb.context;
            mb_host.compute += mb.compute;
            seen_buffer_types.insert(buft);
            continue;
        }
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (dev) {
            int i_dev = -1;
            for (size_t i = 0; i < devices.size(); i++) {
                if (devices[i] == dev) {
                    i_dev = i;
                    break;
                }
            }
            if (i_dev != -1) {
                mb_dev[i_dev].model   += mb.model;
                mb_dev[i_dev].context += mb.context;
                mb_dev[i_dev].compute += mb.compute;
                seen_buffer_types.insert(buft);
                continue;
            }
        }
    }

    // print memory breakdown for each device:
    for (size_t i = 0; i < devices.size(); i++) {
        ggml_backend_dev_t dev = devices[i];
        llama_memory_breakdown_data mb = mb_dev[i];

        const std::string name = ggml_backend_dev_name(dev);
        std::string desc = ggml_backend_dev_description(dev);
        for (const std::string & prefix : desc_prefixes_strip) {
            if (desc.length() >= prefix.length() && desc.substr(0, prefix.length()) == prefix) {
                desc = desc.substr(prefix.length());
            }
        }

        size_t free, total;
        ggml_backend_dev_memory(dev, &free, &total);

        const size_t self = mb.model + mb.context + mb.compute;
        const int64_t unaccounted = static_cast<int64_t>(total) - static_cast<int64_t>(free) - static_cast<int64_t>(self);

        table_data.push_back({
            template_gpu,
            "  - " + name + " (" + desc + ")",
            std::to_string(total / MiB),
            std::to_string(free / MiB),
            std::to_string(self / MiB),
            std::to_string(mb.model / MiB),
            std::to_string(mb.context / MiB),
            std::to_string(mb.compute / MiB),
            std::to_string(unaccounted / static_cast<int64_t>(MiB))});

        rows.push_back({
            {"kind",        "device"},
            {"name",        name},
            {"description", desc},
            {"total",       total / MiB},
            {"free",        free / MiB},
            {"self",        self / MiB},
            {"model",       mb.model / MiB},
            {"context",     mb.context / MiB},
            {"compute",     mb.compute / MiB},
            {"unaccounted", unaccounted / static_cast<int64_t>(MiB)},
        });
    }

    // print memory breakdown for host:
    {
        const size_t self = mb_host.model + mb_host.context + mb_host.compute;
        table_data.push_back({
            template_other,
            "  - Host",
            "", // total
            "", // free
            std::to_string(self / MiB),
            std::to_string(mb_host.model / MiB),
            std::to_string(mb_host.context / MiB),
            std::to_string(mb_host.compute / MiB),
            ""}); // unaccounted

        rows.push_back({
            {"kind",    "host"},
            {"name",    "Host"},
            {"self",    self / MiB},
            {"model",   mb_host.model / MiB},
            {"context", mb_host.context / MiB},
            {"compute", mb_host.compute / MiB},
        });
    }

    // print memory breakdown for all remaining buffer types:
    for (const auto & buft_mb : memory_breakdown) {
        ggml_backend_buffer_type_t          buft = buft_mb.first;
        const llama_memory_breakdown_data & mb   = buft_mb.second;
        if (seen_buffer_types.count(buft) == 1) {
            continue;
        }
        const std::string name = ggml_backend_buft_name(buft);
        const size_t self = mb.model + mb.context + mb.compute;
        table_data.push_back({
            template_other,
            "  - " + name,
            "", // total
            "", // free
            std::to_string(self / MiB),
            std::to_string(mb.model / MiB),
            std::to_string(mb.context / MiB),
            std::to_string(mb.compute / MiB),
            ""}); // unaccounted

        rows.push_back({
            {"kind",    "buffer_type"},
            {"name",    name},
            {"self",    self / MiB},
            {"model",   mb.model / MiB},
            {"context", mb.context / MiB},
            {"compute", mb.compute / MiB},
        });

        seen_buffer_types.insert(buft);
    }

    for (size_t j = 1; j < table_data[0].size(); j++) {
        size_t max_len = 0;
        for (const auto & td : table_data) {
            max_len = std::max(max_len, td[j].length());
        }
        for (auto & td : table_data) {
            td[j].insert(j == 1 ? td[j].length() : 0, max_len - td[j].length(), ' ');
        }
    }
    for (const auto & td : table_data) {
        LOG_TRC(td[0].c_str(),
            __func__, td[1].c_str(), td[2].c_str(), td[3].c_str(), td[4].c_str(), td[5].c_str(),
            td[6].c_str(), td[7].c_str(), td[8].c_str());
    }

    LOG_JSON("fit_memory_breakdown", common_json({
        {"unit", "MiB"},
        {"rows", rows},
    }));
}

void common_fit_print(
        const char * path_model,
        llama_model_params * mparams,
        llama_context_params * cparams) {
    std::vector<ggml_backend_dev_t> devs;
    uint32_t hp_ngl = 0; // hparams.n_gpu_layers
    uint32_t hp_nct = 0; // hparams.n_ctx_train
    uint32_t hp_nex = 0; // hparams.n_expert
    uint32_t hp_neu = 0;  

    auto dmd = common_get_device_memory_data_impl(path_model, mparams, cparams, devs, hp_ngl, hp_nct, hp_nex, hp_neu, GGML_LOG_LEVEL_ERROR);
    GGML_ASSERT(dmd.size() == devs.size() + 1);

    for (size_t id = 0; id < devs.size(); id++) {
        printf("%s ",  ggml_backend_dev_name(devs[id]));
        printf("%zu ", dmd[id].mb.model/1024/1024);
        printf("%zu ", dmd[id].mb.context/1024/1024);
        printf("%zu ", dmd[id].mb.compute/1024/1024);
        printf("\n");
    }

    printf("Host ");
    printf("%zu ", dmd.back().mb.model/1024/1024);
    printf("%zu ", dmd.back().mb.context/1024/1024);
    printf("%zu ", dmd.back().mb.compute/1024/1024);
    printf("\n");
}
