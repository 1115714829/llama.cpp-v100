#include "llama-memory.h"

#include "llama-ext.h"
#include "llama-io.h"

#include <set>
#include <vector>

#include "llama-context.h"
#include "llama-model.h"
#include "llama-impl.h"
#include "llama-memory-hybrid-idx.h"
#include "../ggml/src/ggml-backend-impl.h"
#include <algorithm>
#include <cstring>

struct llama_full_range {
    size_t tensor_id;
    size_t expert;
    const ggml_tensor * weight;
    int64_t packed_pos;
    void * host_ptr;
    size_t blob_bytes;
    size_t stride_bytes;
};

static bool llama_final_index(const llama_context & ctx,
        const std::vector<ggml_backend_buffer_t> & owners,
        std::vector<std::pair<std::string, size_t>> & ids,
        std::vector<ggml_rebind::span> & spans,
        std::vector<llama_full_range> * host_out,
        bool mixed_column = false);

bool llama_rebind_transition::configure_contexts(const std::vector<ggml_backend_buffer_t> & owners,
        const std::vector<size_t> & rank_rows, const llama_context & pp, const llama_context & resident_ctx,
        size_t admitted_reference_bytes, size_t scratch_limit) {
    if (!admitted_reference_bytes || &pp == &resident_ctx || owners.empty() || !owners.front() || pp.get_model().single_cell ||
            !resident_ctx.get_model().single_cell) return false;
    const auto type = ggml_backend_buffer_get_type(owners.front());
    auto * dev = ggml_backend_buft_get_device(type);
    if (!dev) return false;
    auto * reg = ggml_backend_dev_backend_reg(dev);
    if (!reg) return false;
    auto apply = reinterpret_cast<apply_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_apply_layout"));
    auto prepare = reinterpret_cast<prepare_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_prepare_layout"));
    auto run = reinterpret_cast<run_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_run_layout"));
    auto release = reinterpret_cast<release_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_release_layout"));
    std::vector<std::pair<std::string, size_t>> ids;
    std::vector<ggml_rebind::span> first, second;
    std::vector<llama_full_range> next_frame, extra_unit;
    auto read = reinterpret_cast<read_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_read_entry"));
    if (!apply || !read) {
        return false;
    }
    if (!llama_final_index(pp, owners, ids, first, &next_frame)) {
        return false;
    }
    if (!llama_final_index(resident_ctx, owners, ids, second, &extra_unit)) {
        return false;
    }
    if (!next_frame.empty() || !extra_unit.empty()) {
        auto by_key = [](const llama_full_range & a, const llama_full_range & b) {
            return a.tensor_id != b.tensor_id ? a.tensor_id < b.tensor_id : a.expert < b.expert;
        };
        std::sort(next_frame.begin(), next_frame.end(), by_key);
        std::sort(extra_unit.begin(), extra_unit.end(), by_key);
        if (next_frame.size() != extra_unit.size()) {
            return false;
        }
        using bind_host_fn = bool (*)(const ggml_tensor *, int64_t, const ggml_tensor *, int64_t);
        auto bind_host = reinterpret_cast<bind_host_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_bind_host"));
        size_t total_cold_bytes = 0;
        size_t bound_direct_view = 0;
        std::vector<const ggml_tensor *> bound_weights;
        for (size_t i = 0; i < next_frame.size(); ++i) {
            const auto & a = next_frame[i];
            const auto & b = extra_unit[i];
            if (a.tensor_id != b.tensor_id || a.expert != b.expert || a.blob_bytes != b.blob_bytes ||
                    !a.host_ptr || b.stride_bytes < a.blob_bytes) {
                return false;
            }
            if (!b.host_ptr && bind_host && b.weight) {
                if (!bind_host(b.weight, b.packed_pos, a.weight, a.packed_pos)) {
                    return false;
                }
                bound_weights.push_back(b.weight);
                ++bound_direct_view;
            } else {
                if (!b.host_ptr) {
                    return false;
                }
                std::memcpy(b.host_ptr, a.host_ptr, a.blob_bytes);
                if (b.stride_bytes > a.blob_bytes) {
                    std::memset(static_cast<unsigned char *>(b.host_ptr) + a.blob_bytes, 0, b.stride_bytes - a.blob_bytes);
                }
            }
            total_cold_bytes += a.blob_bytes;
        }
        if (bind_host && !bound_weights.empty()) {
            std::sort(bound_weights.begin(), bound_weights.end());
            bound_weights.erase(std::unique(bound_weights.begin(), bound_weights.end()), bound_weights.end());
            for (const ggml_tensor * w : bound_weights) {
                if (!bind_host(w, 0, nullptr, 0)) {
                    return false;
                }
            }
        }
    }
    std::vector<size_t> capacity;
    for (auto * b : owners) {
        if (!b) return false;
        capacity.push_back(ggml_backend_buffer_get_size(b));
    }
    std::vector<ggml_rebind::transfer> probes;
    if (!ggml_rebind::normal_group(first, second, capacity, rank_rows, probes)) {
        for (const auto & key : ids) {
            std::vector<ggml_rebind::span> a, b;
            for (auto s : first) if (s.tensor == key.second) a.push_back(s);
            for (auto s : second) if (s.tensor == key.second) b.push_back(s);
            ggml_rebind::normal_group(a, b, capacity, rank_rows, probes);
        }
        return false;
    }
    if (!configure(owners, rank_rows, first, second, apply, prepare, run, release, scratch_limit)) {

        return false;
    }

    {
        std::vector<std::pair<std::string, size_t>> inner_section;
        std::vector<ggml_rebind::span> normal_item, mixed_frame;
        std::vector<llama_full_range> shared_item, other_group;
        if (llama_final_index(pp, owners, inner_section, normal_item, &shared_item, true) &&
                llama_final_index(resident_ctx, owners, inner_section, mixed_frame, &other_group, true)) {
            common_mark(normal_item, mixed_frame, scratch_limit);
        }
    }
    payload_names_.resize(ids.size());
    for (const auto & id : ids) payload_names_[id.second] = id.first;
    read_ = read;
    admitted_reference_bytes_ = admitted_reference_bytes;
    return true;
}

std::vector<llama_outer_index> llama_common_section(
        const llama_context & target, const llama_context * draft) {
    using domain = llama_outer_index::domain;
    std::vector<llama_outer_index> out;
    auto append = [&](const llama_context & ctx, domain weights, domain state) {
        for (const auto & entry : ctx.get_model().tensors_by_name) {
            if (entry.second) out.push_back({weights, entry.second});
        }
        for (const auto & entry : ctx.get_memory_tensors()) {
            if (entry.second) out.push_back({state, entry.second});
        }
    };
    append(target, domain::target_weight, domain::target_memory);
    if (draft) append(*draft, domain::draft_weight, domain::draft_memory);
    return out;
}

bool llama_extra_node(const llama_context & ctx,
        const std::vector<ggml_backend_buffer_t> & owners,
        std::vector<std::pair<std::string, size_t>> & ids,
        std::vector<ggml_rebind::span> & spans) {
    return llama_final_index(ctx, owners, ids, spans, nullptr);
}

static bool llama_final_index(const llama_context & ctx,
        const std::vector<ggml_backend_buffer_t> & owners,
        std::vector<std::pair<std::string, size_t>> & ids,
        std::vector<ggml_rebind::span> & spans,
        std::vector<llama_full_range> * host_out,
        bool mixed_column) {
    using namespace ggml_rebind;
    auto keys = ids;
    std::vector<span> result;
    std::vector<llama_full_range> small_part;
    auto rank_for = [&](ggml_backend_dev_t dev) -> size_t {
        if (!dev) return owners.size();
        for (size_t i = 0; i < owners.size(); ++i) {
            if (owners[i] && ggml_backend_buft_get_device(ggml_backend_buffer_get_type(owners[i])) == dev) return i;
        }
        return owners.size();
    };
    using lookup_fn = bool (*)(const ggml_tensor *, int64_t, ggml_backend_buffer_t *, size_t *, size_t *);
    using host_fn   = bool (*)(const ggml_tensor *, int64_t, void **, size_t *, size_t *);
    for (const auto & ref : llama_common_section(ctx, nullptr)) {
        const auto & t = *ref.tensor;
        if (t.view_src) continue;
        if (ref.kind == llama_outer_index::domain::target_memory &&
                (std::strcmp(t.name, "cache_k_rot") == 0 || std::strcmp(t.name, "cache_v_rot") == 0)) continue;
        if (mixed_column && ref.kind == llama_outer_index::domain::target_memory &&
                (std::strncmp(t.name, "cache_k_", 8) == 0 ||
                 std::strncmp(t.name, "cache_v_", 8) == 0 ||
                 std::strncmp(t.name, "cache_idx_", 10) == 0)) continue;
        if (&t == ctx.get_model().per_layer_tok_embd && ctx.get_model().ple_reader) continue;
        if (!(t.flags & GGML_TENSOR_FLAG_EXPERT) && t.buffer && ggml_backend_buft_is_device_mapped(ggml_backend_buffer_get_type(t.buffer))) continue;
        if (&t == ctx.get_model().tok_embd && t.buffer && ggml_backend_buffer_is_host(t.buffer)) continue;
        if (!t.buffer) return false;
        const bool expert = (t.flags & GGML_TENSOR_FLAG_EXPERT) != 0;
        if (!expert && !t.data) return false;
        const auto key = std::to_string(int(ref.kind)) + ':' + t.name;
        auto it = std::find_if(keys.begin(), keys.end(), [&](const auto & k) { return k.first == key; });
        if (it == keys.end()) {
            keys.emplace_back(key, keys.size());
            it = keys.end() - 1;
        }
        const auto id = it->second;
        auto buft = ggml_backend_buffer_get_type(t.buffer);
        auto dev = ggml_backend_buft_get_device(buft);
        if (!ggml_backend_buffer_is_meta(t.buffer)) {
            const auto rank = rank_for(dev);
            if (rank == owners.size()) {
                return false;
            }
            if (expert && buft != ggml_backend_dev_buffer_type(dev)) {
                int layer = -1;
                if (sscanf(t.name, "blk.%d.", &layer) != 1 || layer < 0 || t.ne[2] > INT32_MAX) return false;
                auto * reg = ggml_backend_dev_backend_reg(dev);
                auto lookup = reinterpret_cast<lookup_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_assign_slot"));
                auto host_lookup = reinterpret_cast<host_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_block"));
                if (!lookup) return false;
                for (int e = 0; e < t.ne[2]; ++e) {
                    ggml_backend_buffer_t slab = nullptr;
                    size_t offset = 0, size = 0;
                    auto pos = ctx.get_model().shared_block(layer, e);
                    if (pos < 0) return false;
                    if (lookup(&t, pos, &slab, &offset, &size)) {
                        if (size != t.nb[2] || !append_expert_slot(result, id, rank, owners[rank], slab, offset, size_t(e), size)) return false;
                        continue;
                    }
                    void * hptr = nullptr;
                    size_t bbytes = 0, sbytes = 0;
                    if (host_out && host_lookup && host_lookup(&t, pos, &hptr, &bbytes, &sbytes) && bbytes == t.nb[2]) {
                        small_part.push_back({id, size_t(e), &t, pos, hptr, bbytes, sbytes});
                        continue;
                    }
                    return false;
                }
                continue;
            }
            const size_t origin[4]{};
            if (!t.data || !append_tensor_slice(result, id, rank, owners[rank], t, t, origin)) {
                return false;
            }
            continue;
        }
        if (!dev || !ggml_backend_dev_is_meta(dev)) return false;
        const auto lanes = ggml_backend_meta_dev_n_devs(dev);
        int layer = -1;
        if (expert && (sscanf(t.name, "blk.%d.", &layer) != 1 || layer < 0 || t.ne[2] > INT32_MAX)) return false;
        std::vector<unsigned char> covered(expert ? size_t(t.ne[2]) : 0, 0);
        for (size_t lane = 0; lane < lanes; ++lane) {
            auto simple = ggml_backend_meta_dev_simple_dev(dev, lane);
            const auto rank = rank_for(simple);
            if (rank == owners.size()) return false;
            if (!expert) {
                if (!append_meta_tensor(result, id, rank, lane, owners[rank], t)) return false;
                continue;
            }
            auto * sreg = ggml_backend_dev_backend_reg(simple);
            auto lookup = reinterpret_cast<lookup_fn>(ggml_backend_reg_get_proc_address(sreg, "ggml_backend_cuda_assign_slot"));
            auto host_lookup = reinterpret_cast<host_fn>(ggml_backend_reg_get_proc_address(sreg, "ggml_backend_cuda_host_block"));
            auto * part = ggml_next_column(&t, lane);
            if (!lookup || !part) return false;
            for (int e = 0; e < t.ne[2]; ++e) {
                ggml_backend_buffer_t slab = nullptr;
                size_t offset = 0, size = 0;
                auto pos = ctx.get_model().shared_block(layer, e);
                if (pos < 0) return false;
                if (lookup(part, pos, &slab, &offset, &size)) {
                    if (size != t.nb[2] || !append_expert_slot(result, id, rank, owners[rank], slab, offset, size_t(e), size)) return false;
                    if (covered[size_t(e)]) return false;
                    covered[size_t(e)] = 1;
                    continue;
                }
                void * hptr = nullptr;
                size_t bbytes = 0, sbytes = 0;
                if (host_out && host_lookup && host_lookup(part, pos, &hptr, &bbytes, &sbytes) && bbytes == t.nb[2]) {
                    if (covered[size_t(e)]) return false;
                    covered[size_t(e)] = 1;
                    small_part.push_back({id, size_t(e), part, pos, hptr, bbytes, sbytes});
                }
            }
        }
        if (std::find(covered.begin(), covered.end(), 0) != covered.end()) return false;
    }
    if (result.empty()) return false;
    ids.swap(keys);
    spans.swap(result);
    if (host_out) host_out->swap(small_part);
    return true;
}

llama_memory_status llama_memory_status_combine(llama_memory_status s0, llama_memory_status s1) {
    bool has_update = false;

    switch (s0) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
            {
                has_update = true;
                break;
            }
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                break;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return s0;
            }
    }

    switch (s1) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
            {
                has_update = true;
                break;
            }
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                break;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return s1;
            }
    }

    // if either status has an update, then the combined status has an update
    return has_update ? LLAMA_MEMORY_STATUS_SUCCESS : LLAMA_MEMORY_STATUS_NO_UPDATE;
}

bool llama_memory_status_is_fail(llama_memory_status status) {
    switch (status) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                return false;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return true;
            }
    }

    return false;
}

// collects the buffers of the tensors that a state write visits, without keeping the data
struct llama_memory_buffers_writer : public llama_io_write_i {
    std::set<ggml_backend_buffer_t> buffers;
    size_t size = 0;

    void write(const void *, size_t n) override {
        size += n;
    }

    void write_tensor(ggml_tensor * tensor, size_t, size_t n) override {
        buffers.insert(tensor->buffer);
        size += n;
    }

    size_t n_bytes() override {
        return size;
    }
};

std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem) {
    llama_memory_buffers_writer writer;

    mem->state_write(writer);

    return std::vector<ggml_backend_buffer_t>(writer.buffers.begin(), writer.buffers.end());
}
