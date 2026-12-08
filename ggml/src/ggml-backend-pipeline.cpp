#include "ggml-backend-sched.h"
#include "ggml-backend-impl.h"

#include <string.h>
#include <stdlib.h>

namespace ggml_rebind {

bool normal_group(const std::vector<span> & from, const std::vector<span> & to,
        const std::vector<size_t> & rank_bytes, const std::vector<size_t> & rank_rows,
        std::vector<transfer> & result) {
    if (rank_bytes.size() != rank_rows.size()) return false;
    auto valid = [&](const span & s) {
        return s.bytes && s.rank < rank_bytes.size() && s.offset <= rank_bytes[s.rank] &&
            s.bytes <= rank_bytes[s.rank] - s.offset && s.logical <= size_t(-1) - s.bytes;
    };
    auto disjoint = [&](const std::vector<span> & spans) {
        std::vector<const span *> physical;
        physical.reserve(spans.size());
        for (const auto & s : spans) {
            if (!valid(s)) return false;
            physical.push_back(&s);
        }
        std::sort(physical.begin(), physical.end(), [](const span * a, const span * b) {
            return a->rank != b->rank ? a->rank < b->rank : a->offset < b->offset;
        });
        for (size_t i = 1; i < physical.size(); ++i) {
            const auto & a = *physical[i - 1];
            const auto & b = *physical[i];
            if (a.rank == b.rank && a.bytes > b.offset - a.offset) return false;
        }
        return true;
    };
    if (!disjoint(from) || !disjoint(to)) return false;
    using key = std::pair<size_t, size_t>;
    using groups = std::map<key, std::vector<span>>;
    auto index = [&](const std::vector<span> & input) {
        groups g;
        for (const auto & x : input) g[{x.tensor, rank_rows[x.rank]}].push_back(x);
        for (auto & kv : g) {
            auto & v = kv.second;
            std::sort(v.begin(), v.end(), [](const span & a, const span & b) {
                return a.logical != b.logical ? a.logical < b.logical : a.bytes > b.bytes;
            });
            size_t end = 0, used = 0;
            for (auto x : v) {
                const auto e = x.logical + x.bytes;
                if (e <= end) continue;
                const auto skip = x.logical < end ? end - x.logical : 0;
                x.logical += skip; x.offset += skip; x.bytes -= skip;
                v[used++] = x;
                end = e;
            }
            v.resize(used);
        }
        return g;
    };
    auto emit = [&](const groups & src, const std::vector<span> & dst, std::vector<transfer> * out) {
        for (const auto & d : dst) {
            const auto g = src.find({d.tensor, rank_rows[d.rank]});
            if (g == src.end()) return false;
            const auto & v = g->second;
            auto it = std::lower_bound(v.begin(), v.end(), d.logical,
                    [](const span & x, size_t pos) { return x.logical+x.bytes <= pos; });
            for (size_t p = d.logical, end = p+d.bytes; p < end; ++it) {
                if (it == v.end() || it->logical > p) return false;
                const auto n = std::min(end,it->logical+it->bytes)-p;
                if (out) {
                    transfer x{it->rank,it->offset+p-it->logical,d.rank,d.offset+p-d.logical,n};
                    if (!out->empty()) {
                        auto & y = out->back();
                        if (x.src_rank == y.src_rank && x.dst_rank == y.dst_rank &&
                            x.src_offset == y.src_offset+y.bytes && x.dst_offset == y.dst_offset+y.bytes) {
                            y.bytes += n;
                        } else out->push_back(x);
                    } else out->push_back(x);
                }
                p += n;
            }
        }
        return true;
    };
    std::vector<transfer> next;
    if (!emit(index(from), to, &next) || !emit(index(to), from, nullptr)) return false;
    result.swap(next);
    return true;
}

}

void ggml_backend_sched_set_n_stages(ggml_backend_sched_t sched, int n_stages) {
    GGML_ASSERT(sched);
    GGML_ASSERT(n_stages >= 1 && n_stages <= GGML_SCHED_MAX_STAGES);
    GGML_ASSERT(!sched->is_alloc);

    sched->n_stages = n_stages;
    sched->next_stage = 0;
    sched->oldest_stage = 0;
    sched->pipeline_stage = -1;
    sched->pipeline_post_stage = -1;
    sched->pipeline_last_ubatch_id = -1;
    sched->pipeline_error = GGML_STATUS_SUCCESS;

    if (n_stages > 1) {

        for (int s = 0; s < n_stages; s++) {
            if (s == 0) {
                sched->stages[s].context_buffer      = sched->context_buffer;
                sched->stages[s].context_buffer_size = sched->context_buffer_size;
                sched->stages[s].ctx                 = sched->ctx;
            } else {
                sched->stages[s].context_buffer      = (char *) malloc(sched->context_buffer_size);
                sched->stages[s].context_buffer_size = sched->context_buffer_size;
                sched->stages[s].ctx                 = NULL;
            }
        }
        sched->ctx                 = sched->stages[0].ctx;
        sched->context_buffer      = sched->stages[0].context_buffer;
        sched->context_buffer_size = sched->stages[0].context_buffer_size;

        for (int s = 0; s < n_stages; s++) {
            for (int b = 0; b < sched->n_backends; b++) {
                if (sched->stages[s].done[b] == NULL) {
                    sched->stages[s].done[b] = ggml_backend_event_new(ggml_backend_get_device(sched->backends[b]));
                }
                if (sched->staging[b].done[s] == NULL) {
                    sched->staging[b].done[s] = ggml_backend_event_new(ggml_backend_get_device(sched->backends[b]));
                }
            }
        }
        ggml_backend_sched_workers_start(sched);
    }
}

namespace ggml_rebind {

void ggml_iv_insert(iv_map & m, size_t lo, size_t hi) {
        if (lo >= hi) return;
        auto it = m.lower_bound(lo);
        if (it != m.begin() && std::prev(it)->second >= lo) --it;
        while (it != m.end() && it->first <= hi) {
            lo = std::min(lo, it->first);
            hi = std::max(hi, it->second);
            it = m.erase(it);
        }
        m.emplace(lo, hi);
    }

void ggml_iv_remove(iv_map & m, size_t lo, size_t hi) {
        if (lo >= hi) return;
        auto it = m.lower_bound(lo);
        if (it != m.begin() && std::prev(it)->second > lo) --it;
        while (it != m.end() && it->first < hi) {
            const size_t a = it->first;
            const size_t b = it->second;
            it = m.erase(it);
            if (a < lo) m.emplace(a, lo);
            if (b > hi) m.emplace(hi, b);
        }
    }

void ggml_main_item(std::vector<iv_map> & first_cell, std::vector<iv_map> & next_index, std::vector<size_t> & free_bytes, size_t min_big_hole, size_t space, size_t lo, size_t hi) {
        if (lo >= hi) return;
        auto & m = first_cell[space];
        auto & bm = next_index[space];
        auto it = m.lower_bound(lo);
        if (it != m.begin() && std::prev(it)->second >= lo) --it;
        size_t removed = 0;
        while (it != m.end() && it->first <= hi) {
            if (it->second - it->first >= min_big_hole) bm.erase(it->first);
            lo = std::min(lo, it->first);
            hi = std::max(hi, it->second);
            removed += it->second - it->first;
            it = m.erase(it);
        }
        m.emplace(lo, hi);
        if (hi - lo >= min_big_hole) bm.emplace(lo, hi);
        free_bytes[space] += (hi - lo) - removed;
    }

void ggml_short_node(std::vector<iv_map> & first_cell, std::vector<iv_map> & next_index, std::vector<size_t> & free_bytes, size_t min_big_hole, size_t space, size_t lo, size_t hi) {
        if (lo >= hi) return;
        auto & m = first_cell[space];
        auto & bm = next_index[space];
        auto it = m.lower_bound(lo);
        if (it != m.begin() && std::prev(it)->second > lo) --it;
        while (it != m.end() && it->first < hi) {
            const size_t a = it->first;
            const size_t b = it->second;
            if (b - a >= min_big_hole) bm.erase(a);
            it = m.erase(it);
            free_bytes[space] -= (b - a);
            if (a < lo) {
                m.emplace(a, lo);
                if (lo - a >= min_big_hole) bm.emplace(a, lo);
                free_bytes[space] += (lo - a);
            }
            if (b > hi) {
                m.emplace(hi, b);
                if (b - hi >= min_big_hole) bm.emplace(hi, b);
                free_bytes[space] += (b - hi);
            }
        }
    }
}

bool ggml_backend_sched_pipeline_async_reclaim() {

    return true;
}

static void ggml_backend_sched_stage_wait(ggml_backend_sched_t sched, int stage_id, bool recycle) {
    struct ggml_backend_sched_stage * stage = &sched->stages[stage_id];

    for (int b = 0; b < sched->n_backends; b++) {
        if (stage->backend_seq[b] == 0) {
            continue;
        }

        if (ggml_backend_sched_has_workers(sched)) {
            ggml_backend_sched_worker_wait_done(sched, b, stage->backend_seq[b]);
        }
        const bool defer = recycle && ggml_backend_sched_pipeline_async_reclaim() &&
            ggml_backend_dev_type(ggml_backend_get_device(sched->backends[b])) == GGML_BACKEND_DEVICE_TYPE_GPU;
        if (!defer && stage->done[b] != NULL) {
            ggml_backend_event_synchronize(stage->done[b]);
        }

    }

    if (stage->error != NULL) {
        const int ec = stage->error->load();
        if (ec != (int) GGML_STATUS_SUCCESS) {
            sched->pipeline_error = (enum ggml_status) ec;
        }
        stage->error.reset();
    }

    stage->in_flight = false;
}

bool ggml_backend_sched_pipeline_begin(ggml_backend_sched_t sched, struct ggml_cgraph * graph, int64_t ubatch_id) {
    GGML_ASSERT(sched);
    GGML_ASSERT(graph);
    GGML_ASSERT(sched->n_stages > 1);

    const int s = sched->next_stage;
    struct ggml_backend_sched_stage * stage = &sched->stages[s];

    if (stage->in_flight) {
        ggml_backend_sched_stage_wait(sched, s, true);
    }
    if (sched->pipeline_error != GGML_STATUS_SUCCESS) {

        return false;
    }

    sched->pipeline_post_stage = -1;
    memset(stage->backend_seq, 0, sizeof(stage->backend_seq));

    sched->ctx                 = stage->ctx;
    sched->context_buffer      = stage->context_buffer;
    sched->context_buffer_size = stage->context_buffer_size;

    const int slot = (int) (ubatch_id % sched->n_copies);

    std::vector<std::pair<ggml_tensor *, ggml_backend_t>> placements;
    const bool domain_allocation = ggml_backend_meta_pipeline_mode();
    if (domain_allocation) {
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_SEQ_SCATTER && strncmp(node->name, "hc_member_scatter-", 18) == 0) {
                auto backend = ggml_backend_sched_get_tensor_backend(sched, node);
                if (!backend) { return false; }
                placements.emplace_back(node, backend);
            }
        }
    }
    ggml_backend_sched_reset(sched);
    for (const auto & p : placements) { ggml_backend_sched_set_tensor_backend(sched, p.first, p.second); }
    sched->next_copy = slot;

    stage->allocation_lane = domain_allocation ? 5 + slot : 0;
    const int old_lane = domain_allocation ? ggml_backend_meta_set_descriptor_lane(stage->allocation_lane) : 0;
    const bool allocated = [&] {
        const size_t nodes = size_t(ggml_graph_n_nodes(graph)) + size_t(graph->n_leafs);
        ggml_backend_meta_submission_scope submission(domain_allocation, nodes*(1+GGML_MAX_SRC));
        return ggml_backend_sched_alloc_graph(sched, graph);
    }();
    if (domain_allocation) { ggml_backend_meta_set_descriptor_lane(old_lane); }
    if (!allocated) {
        return false;
    }

    stage->slot = sched->cur_copy;
    sched->pipeline_stage = s;

    return true;
}

enum ggml_status ggml_backend_sched_pipeline_submit(ggml_backend_sched_t sched, int64_t ubatch_id) {
    GGML_ASSERT(sched);

    if (sched->n_stages == 1) {

        return GGML_STATUS_SUCCESS;
    }

    GGML_ASSERT(sched->pipeline_stage >= 0);
    GGML_ASSERT(ubatch_id > sched->pipeline_last_ubatch_id);
    sched->pipeline_last_ubatch_id = ubatch_id;

    const int s = sched->pipeline_stage;
    struct ggml_backend_sched_stage * stage = &sched->stages[s];

    const enum ggml_status status = ggml_backend_sched_compute_splits(sched);
    GGML_ASSERT(!sched->pipeline_before_fn || status != GGML_STATUS_SUCCESS);
    delete sched->pipeline_before_fn;
    sched->pipeline_before_fn = nullptr;
    if (status != GGML_STATUS_SUCCESS) {
        return status;
    }

    stage->ubatch_id = ubatch_id;
    stage->in_flight = true;

    sched->pipeline_post_stage = s;
    sched->pipeline_stage = -1;
    sched->next_stage = (s + 1) % sched->n_stages;

    return GGML_STATUS_SUCCESS;
}

int ggml_backend_sched_pipeline_next_stage(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->next_stage;
}

void ggml_backend_sched_pipeline_wait_shape_change(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);

    for (int s = 0; s < sched->n_stages; ++s) {
        if (sched->stages[s].in_flight) { ggml_backend_sched_stage_wait(sched, s, false); }
    }
}

void ggml_backend_sched_pipeline_wait_next_stage(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    const int s = sched->next_stage;

    if (sched->stages[s].in_flight) {
        ggml_backend_sched_stage_wait(sched, s, true);
    }
}

void ggml_backend_sched_pipeline_wait(ggml_backend_sched_t sched, int64_t ubatch_id) {
    GGML_ASSERT(sched);

    for (int s = 0; s < sched->n_stages; s++) {
        struct ggml_backend_sched_stage * stage = &sched->stages[s];
        if (!stage->in_flight || stage->ubatch_id != ubatch_id) {
            continue;
        }

        ggml_backend_sched_stage_wait(sched, s, false);
        return;
    }

    if (ggml_backend_sched_pipeline_async_reclaim() && sched->n_stages > 1) {
        ggml_backend_sched_workers_drain(sched);
        for (int b = 0; b < sched->n_backends; ++b) {
            ggml_backend_synchronize(sched->backends[b]);
        }
    }
}

void ggml_backend_sched_pipeline_advance(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);

    bool in_flight = false;
    for (int s = 0; s < sched->n_stages; s++) {
        in_flight = in_flight || sched->stages[s].in_flight;
    }

    if (in_flight || (sched->n_stages > 1 && ggml_backend_sched_pipeline_async_reclaim())) {

        ggml_backend_sched_workers_drain(sched);
        for (int b = 0; b < sched->n_backends; b++) {
            ggml_backend_synchronize(sched->backends[b]);
        }
    }

    for (int s = 0; s < sched->n_stages; s++) {
        if (sched->stages[s].error != NULL) {
            const int ec = sched->stages[s].error->load();
            if (ec != (int) GGML_STATUS_SUCCESS) {
                sched->pipeline_error = (enum ggml_status) ec;
            }
            sched->stages[s].error.reset();
        }
        sched->stages[s].in_flight = false;
    }

    sched->pipeline_error = GGML_STATUS_SUCCESS;

    sched->next_stage = 0;
    sched->oldest_stage = 0;
    sched->pipeline_stage = -1;
    sched->pipeline_post_stage = -1;
    sched->pipeline_last_ubatch_id = -1;
}
