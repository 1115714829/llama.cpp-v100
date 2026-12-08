#pragma once

#include "llama.h"
#include "llama-ext.h"
#include "llama-cparams.h"
#include "llama-graph.h"
#include "llama-adapter.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-moe-cache.h"

#include "ggml-cpp.h"
#include "ggml-opt.h"

#include <array>
#include <atomic>
#include <future>
#include <map>
#include <unordered_map>
#include <vector>

struct llama_model;
class llama_batch_allocr;
class llama_moe_cache;

class llama_io_read_i;
class llama_io_write_i;

// "memory" as in abstract memory for the context
struct llama_memory_i;
struct llama_memory_context_i;

// stores copy of the memory in device buffer. used for fast state save/load
struct llama_memory_buffer {
    int n_tensors = 0;
    size_t total_size = 0;

    ggml_backend_buffer_ptr buf;

    ggml_context_ptr ctx;

    std::vector<ggml_tensor *> org;
    std::vector<ggml_tensor *> cpy;
};

using llama_memory_buffers = std::map<ggml_backend_buffer_type_t, llama_memory_buffer>;

struct llama_embd_link {
    ggml_backend_event_t ev_tgt_done  = nullptr;
    ggml_backend_event_t ev_copy_done = nullptr;

    ggml_tensor * t_layer_inp_sink = nullptr;
    ggml_tensor * t_embd_src_sink  = nullptr;

    struct pending_slot {
        uint64_t generation = 0;
        std::shared_future<void> tgt_submitted;
        std::shared_ptr<std::promise<void>> dft_done_promise;
        std::shared_ptr<std::atomic<bool>> dft_done_set;
        std::shared_future<void> dft_done;
        std::shared_ptr<std::vector<float>> spooled_rows;
        size_t spooled_row_offset = 0;
        size_t spooled_n_rows = 0;
        void signal_dft_done() {
            if (dft_done_promise && dft_done_set && !dft_done_set->exchange(true, std::memory_order_acq_rel)) {
                dft_done_promise->set_value();
            }
        }
    };
    static constexpr size_t k_pending_ring = 16;

    ggml_backend_event_t ev_h_tgt_done[2]  = { nullptr, nullptr };
    ggml_backend_event_t ev_h_read_done[2] = { nullptr, nullptr };
    ggml_tensor * t_h_sink_tgt = nullptr;
    int32_t h_sink_group_last = 0;
    std::shared_future<void> h_submitted[2];
    std::shared_future<void> h_last_dft_done[2];
    pending_slot h_pending[k_pending_ring];
    uint64_t h_generation = 0;
    uint64_t h_slot_generation[2] = {};

    ~llama_embd_link() {
        for (auto & slot : h_pending) {
            slot.signal_dft_done();
        }
        ggml_backend_event_free(ev_tgt_done);
        ggml_backend_event_free(ev_copy_done);
        for (int i = 0; i < 2; ++i) {
            ggml_backend_event_free(ev_h_tgt_done[i]);
            ggml_backend_event_free(ev_h_read_done[i]);
        }
    }
};

struct llama_context {
    // init scheduler and compute buffers, reserve worst-case graphs
    llama_context(
            const llama_model & model,
                  llama_context_params params);

    ~llama_context();

    // reserve a new backend scheduler (if needed)
    // for example, when:
    //   - changing loras
    //   - changing samplers
    //   - changing attention type
    //   - etc.
    void sched_reserve();

    void synchronize();

    void synchronize_outputs();

    void wait_outputs();

    void pipeline_drain();

    const llama_model   & get_model()   const;
    const llama_cparams & get_cparams() const;

    ggml_backend_sched_t get_sched() const;
    const std::vector<ggml_backend_ptr> & get_backends() const { return backends; }

    uint32_t n_ctx()     const;
    uint32_t n_ctx_seq() const;
    uint32_t n_batch()   const;
    uint32_t n_ubatch()  const;
    uint32_t n_seq_max() const;

    uint32_t n_threads()       const;
    uint32_t n_threads_batch() const;

    llama_memory_t get_memory() const;

    // return true if the memory was updated
    bool memory_update(bool optimize);

    enum llama_pooling_type pooling_type() const;

    float * get_logits();
    float * get_logits_ith(int32_t i);

    void    set_logits_topk(int32_t k);
    void    set_logits_topk_only(bool only);
    void    reserve_if_needed();
    int32_t get_logits_topk_ith(int32_t i, const llama_token ** ids, const float ** logits);

    float * get_embeddings();
    float * get_embeddings_ith(int32_t i);
    float * get_embeddings_seq(llama_seq_id seq_id);

    float * get_embeddings_nextn();
    float * get_embeddings_nextn_ith(int32_t i);

    float * get_embeddings_layer_inp(uint32_t lid);

    llama_token * get_sampled_tokens() const;
    llama_token   get_sampled_token_ith(int32_t idx);

    float * get_sampled_logits_ith(int32_t idx);
    size_t  get_sampled_logits_count(int32_t idx);

    float * get_sampled_probs_ith(int32_t idx);
    size_t  get_sampled_probs_count(int32_t idx);

    const llama_token * get_sampled_candidates_ith(int32_t idx);
    size_t get_sampled_candidates_count(int32_t idx);

    bool get_causal_attn() const;

    void attach_threadpool(
            ggml_threadpool_t threadpool,
            ggml_threadpool_t threadpool_batch);

    void detach_threadpool();

    void set_n_threads(int32_t n_threads, int32_t n_threads_batch);

    void set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data);

    void set_embeddings (bool value);
    void set_embeddings_nextn(bool value, bool masked);
    void set_embeddings_layer_inp(uint32_t lid, bool enable);
    void set_nextn_layer_offset(int32_t offset);
    void set_causal_attn(bool value);
    void set_warmup(bool value);

    bool enable_layer_inp_sink(const std::vector<uint32_t> & lids);

    bool link_embd(llama_context * ctx_dft);

    void set_embd_source(bool enable, int32_t token_offset);

    bool layer_inp_sink_get(size_t token_offset, size_t n_tokens, float * dst);

    int32_t layer_inp_sink_col(llama_seq_id seq_id, llama_pos pos) const;

    bool enable_h_nextn_sink(bool is_target, uint32_t n_h_rows);

    bool enable_draft_ring(int32_t n_max, bool with_p);
    void draft_ring_end() { draft_ring_active = false; }
    void draft_ring_begin(const llama_seq_id * seqs, const llama_token * ids, size_t n);
    const llama_token * draft_ring_tokens(int32_t step, llama_seq_id seq) const;
    const float       * draft_ring_p     (int32_t step, llama_seq_id seq) const;

    bool link_h_nextn(llama_context * ctx_dft);
    bool bind_mtp_prefill_mirror(llama_context & linked_target);
    void detach_h_nextn_mirror();
    llama_context * mtp_mirror_target = nullptr;  
    bool saved_slot();

    void set_h_source(bool enable, const int32_t * cols, size_t n_cols);

    void set_h_src_group(int32_t group);

    int32_t h_nextn_sink_group() const;

    void set_h_sink_offset(int32_t offset);

    void set_h_sink_write(bool write);

    void set_h_sink_first_pos(llama_seq_id seq_id, llama_pos pos_first);

    bool h_sink_ubatch_skip(const llama_ubatch & ubatch) const;

    bool h_nextn_sink_capture(const int32_t * src_cols, size_t n_cols);

    bool h_nextn_sink_get(int32_t group, size_t token_offset, size_t n_tokens, float * dst);

    int32_t h_nextn_sink_col(llama_seq_id seq_id, llama_pos pos) const;

    bool synchronize_ubatch(int64_t ubatch_id);

    void set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end);

    // process a single ubatch with a specific graph type
    // if memory_context is provided, it will be applied first to the context's memory
    // ret contains the status of the graph computation
    // returns nullptr only if ret != GGML_STATUS_SUCCESS

    llm_graph_result * process_ubatch(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                       ggml_status & ret,
                         size_t     token_offset = 0,
                           bool     pipeline = false,
                        int64_t     ubatch_id = 0);

    int encode(const llama_batch_ext & batch_inp);
    int decode(const llama_batch_ext & batch_inp);

    // compat version
    int encode(const llama_batch & batch_inp);
    int decode(const llama_batch & batch_inp);

    //
    // state save/load
    //

    size_t state_get_size();
    size_t state_get_data(      uint8_t * dst, size_t size);
    size_t state_set_data(const uint8_t * src, size_t size);

    size_t state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags);

    size_t state_seq_get_data(llama_seq_id seq_id,       uint8_t * dst, size_t size, llama_state_seq_flags flags);
    size_t state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags);

    bool state_load_file(
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    bool state_save_file(
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    size_t state_seq_load_file(
          llama_seq_id   seq_id,
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    size_t state_seq_save_file(
          llama_seq_id   seq_id,
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    //
    // perf
    //

    llama_perf_context_data perf_get_data() const;
    void perf_reset();

    llama_memory_breakdown memory_breakdown() const;

    const std::vector<std::pair<std::string, ggml_tensor *>> & get_memory_tensors() const;

    void comm_connect();

    //
    // training
    //

    void opt_init(struct llama_model * model, struct llama_opt_params lopt_params);

    // TODO: more flexible combinations of logical/physical batch size and context size
    void opt_epoch(
            ggml_opt_dataset_t      dataset,
            ggml_opt_result_t       result_train,
            ggml_opt_result_t       result_eval,
            int64_t                 idata_split,
            ggml_opt_epoch_callback callback_train,
            ggml_opt_epoch_callback callback_eval);

    void opt_epoch_iter(
            ggml_opt_dataset_t               dataset,
            ggml_opt_result_t                result,
            const std::vector<llama_token> & tokens,
            const std::vector<llama_token> & labels_sparse,
            llama_batch                    & batch,
            ggml_opt_epoch_callback          callback,
            bool                             train,
            int64_t                          idata_in_loop,
            int64_t                          ndata_in_loop,
            int64_t                          t_loop_start);

private:
    //
    // output
    //

    // Make sure enough space is available for outputs.
    // Returns max number of outputs for which space was reserved.
    uint32_t output_reserve(int32_t n_outputs);

    void output_reorder();

    // map the output row index `i` to batch index
    int64_t output_resolve_row(int32_t i) const;

    // async-copy enabled layer-input tensors (per cparams.output_layer_inp)
    // from backend into host-side embd_layer_inp buffers
    bool extract_layer_inputs(ggml_backend_sched_t sched, const llm_graph_result * res, size_t token_offset, size_t n_tokens);

    //
    // graph
    //

public:
    uint32_t graph_max_nodes(uint32_t n_tokens) const;

    // can reuse the llm_graph_result instance of the context (for example to update a memory module)
    llm_graph_result * get_gf_res_reserve() const;

    // returns the result of ggml_backend_sched_graph_compute_async execution
    ggml_status graph_compute(ggml_cgraph * gf, bool batched);

    // reserve a graph with a dummy ubatch of the specified size

    ggml_cgraph * graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr, uint32_t n_embd = 0,
        ggml_backend_sched_t sched_override = nullptr);

    bool set_sampler(llama_seq_id seq_id, llama_sampler * sampler);

private:
    llm_graph_result * get_gf_res_prev(int slot);

    llm_graph_result * get_gf_res_pipe(int stage);

    int gf_res_slot(const llama_ubatch & ubatch) const;

    ggml_backend_sched_t sched_for_slot(int slot) const;

    llm_graph_params graph_params(
                     ggml_backend_sched_t sched,
                         llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype,
                             size_t        token_offset = 0) const;

    llm_graph_cb graph_get_cb(ggml_backend_sched_t sched) const;

    ggml_status graph_compute_impl(ggml_backend_sched_t sched, ggml_cgraph * gf, bool batched);

    void wait_submitted(ggml_backend_t backend);
    friend class llama_memory_recurrent;
    ggml_backend_t recurrent_replay_backend(const ggml_tensor * tensor);

    void recurrent_replay(const ggml_tensor * state, const ggml_tensor * log,
            uint32_t cell, uint32_t size, int width, int heads, int keep);

    void graph_set_threads(bool batched);

    void perf_eval_update();

    // create a new backend scheduler for a graph of the specified size and register the callbacks below
    void sched_new(size_t max_nodes, bool parallel);

    void reserve_arm(bool arm);
    bool independent_draft_scratch = false;

    void reserve_set_interval(bool decode, bool single_token = false);

    // ggml_backend_sched copy callback, copies only the experts used by MUL_MAT_ID and updates the MoE cache
    static bool sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data);

    // ggml_backend_sched realloc callback, counts and traces the graph reallocations of this context
    static void sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data);

    // disable auto fused ops (Flash Attention, Gated Delta Net) whose op lands on a device
    // that differs from the layer it belongs to (usually due to missing backend support)
    void resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs);

    // TODO: read/write lora adapters and cvec
    size_t state_write_data(llama_io_write_i & io);
    size_t state_read_data (llama_io_read_i  & io);

    size_t state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t state_seq_read_data (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

    //
    // members
    //

    const llama_model & model;

    llama_cparams cparams;

    llama_adapter_cvec_ptr  cvec;
    llama_adapter_loras_ptr loras;

    llama_cross cross; // TODO: tmp for handling cross-attention - need something better probably

    llama_memory_ptr memory;
    llama_moe_cache_ptr moe_cache;

    std::vector<std::pair<std::string, ggml_tensor *>> memory_tensors;

    // decode output (2-dimensional array: [n_outputs][n_vocab])
    buffer_view<float> logits = {nullptr, 0};

    // embeddings output (2-dimensional array: [n_outputs][n_embd])
    // populated only when pooling_type == LLAMA_POOLING_TYPE_NONE
    buffer_view<float> embd = {nullptr, 0};

    // hidden state required by the nextn layers (2-dimensional array: [n_outputs][n_embd])
    // populated only when cparams.embeddings_nextn is enabled and the model graph
    // sets llm_graph_result::t_h_nextn
    buffer_view<float> embd_nextn = {nullptr, 0};

    // host buffers for output layer input embeddings, per layer
    // populated when cparams.output_layer_inp[il] is true
    std::vector<buffer_view<float>> embd_layer_inp;
    std::vector<int32_t> embd_batch_idxs; // extracted index -> original batch index

    ggml_context_ptr        ctx_sink;
    ggml_backend_buffer_ptr buf_sink;
    ggml_tensor *           t_layer_inp_sink = nullptr;
    std::vector<uint32_t>   layer_inp_sink_layers;

    std::vector<std::pair<llama_seq_id, llama_pos>> sink_cols;

    std::unordered_map<llama_seq_id, std::vector<std::pair<llama_pos, int32_t>>> sink_cols_by_seq;

    ggml_context_ptr        ctx_embd_src;
    ggml_backend_buffer_ptr buf_embd_src;
    ggml_tensor *           t_embd_src_sink = nullptr;

    ggml_context_ptr        ctx_h_sink;
    ggml_backend_buffer_ptr buf_h_sink;
    ggml_tensor *           t_h_sink = nullptr;
    bool                    h_sink_is_target = false;

    ggml_backend_t          backend_h_sink = nullptr;
    uint32_t                h_sink_extra = 0;

    std::vector<std::pair<llama_seq_id, llama_pos>> h_sink_cols;

    std::unordered_map<llama_seq_id, std::vector<std::pair<llama_pos, int32_t>>> h_sink_cols_by_seq;

    bool                 h_src_enable = false;
    std::vector<int32_t> h_src_cols;

    int32_t h_sink_offset = 0;

    bool    h_sink_write = true;

    int32_t h_sink_group = 0;

    int32_t h_src_group = -1;
public:
    uint64_t mtp_sink_generation() const { return embd_link ? embd_link->h_generation : 0; }
    bool mtp_defer_sink = false;
    int32_t mtp_selected_sink = -1;
    uint64_t mtp_selected_generation = 0;
    bool mtp_can_defer_sink() const;
    int32_t mtp_max_pending() const;
    bool mtp_can_overlap_tail(uint32_t tokens, int32_t pending_group) const;
    void mtp_select_sink(int32_t group, uint64_t generation);
    void mtp_release_sink(uint64_t generation);
private:
    int32_t mtp_read_group() const;
    void mtp_wait_sink(int32_t group);

    std::vector<llama_pos> h_sink_first_pos;

    int64_t pipeline_ubatch_last = -1;

    std::shared_ptr<llama_embd_link> embd_link;
    bool    embd_src_enable = false;
    int32_t embd_src_offset = 0;

    buffer_view<float>       topk_logits = {nullptr, 0};
    buffer_view<int32_t>     topk_ids    = {nullptr, 0};
    std::vector<llama_token> topk_ids_row;

    bool logits_full = true;

    ggml_context_ptr        ctx_mtp_tok_embd;
    ggml_backend_buffer_ptr buf_mtp_tok_embd;
    ggml_context_ptr        ctx_draft_vocab;
    ggml_backend_buffer_ptr buf_draft_vocab;
    void init_draft_vocab();

    ggml_context_ptr        ctx_draft_ring;
    ggml_context_ptr        ctx_draft_ring_host;
    ggml_backend_buffer_ptr buf_draft_ring;
    ggml_backend_buffer_ptr buf_draft_ring_host;
    ggml_tensor *           t_draft_ring       = nullptr;
    ggml_tensor *           t_draft_ring_stage = nullptr;
    ggml_tensor *           t_draft_ring_tok   = nullptr;
    ggml_tensor *           t_draft_ring_p     = nullptr;
    ggml_backend_t          backend_draft_ring = nullptr;
    bool                    draft_ring_ptop    = false;
    int32_t                 draft_ring_n_max   = 0;
    int32_t                 draft_ring_i       = 0;  
    std::vector<int32_t>    draft_ring_steps;
    bool                    draft_ring_active  = false;

    ggml_backend_event_t    ev_inputs_dec      = nullptr;

    bool outputs_ready = true;

    ggml_backend_event_t ev_outputs          = nullptr;
    ggml_backend_t       ev_outputs_backend  = nullptr;
    bool                 ev_outputs_recorded = false;

    struct sampling_info {
        // !samplers.empty() to check if any samplers are active
        std::map<llama_seq_id, llama_sampler *> samplers;

        buffer_view<float>       logits     = {nullptr, 0};
        buffer_view<llama_token> sampled    = {nullptr, 0};
        buffer_view<float>       probs      = {nullptr, 0};
        buffer_view<llama_token> candidates = {nullptr, 0};

        std::vector<uint32_t> logits_count;
        std::vector<uint32_t> probs_count;
        std::vector<uint32_t> candidates_count;

        // optimization
        std::vector<llama_token> token_ids_full_vocab;
    };

    sampling_info sampling;

    // sequence embeddings output (map of [n_embd] vectors)
    // populated only when pooling_type != LLAMA_POOLING_TYPE_NONE
    std::map<llama_seq_id, std::vector<float>> embd_seq;

    // reuse the batch_allocr to avoid unnecessary memory allocations
    std::unique_ptr<llama_batch_allocr> balloc;

    uint32_t n_input_tensors = 0; // number of tensors marked as input during the last graph reserve
    uint32_t n_outputs = 0; // number of actually-used outputs in the current ubatch or last logical batch

    std::vector<int32_t> output_ids; // map batch token positions to ids of the logits and embd buffers

    struct swap_info {
        uint32_t i0;
        uint32_t i1;
    };

    std::vector<swap_info> output_swaps;

    ggml_backend_sched_ptr sched;

    ggml_backend_sched_ptr sched_slot0;

    ggml_backend_sched_ptr sched_dec;
    std::array<ggml_backend_sched_ptr, 5> sched_dec_buckets;
    bool is_decode_sched(ggml_backend_sched_t backend) const;
    size_t decode_bucket_bytes(ggml_backend_t backend) const;

    uint32_t n_dec_max = 0;

    int64_t pipeline_ubatch_id = 0;

    bool sched_need_reserve = true;

    // whether the reserve graph has a logits tensor, set in sched_reserve()
    // true until then, because the first output_reserve() runs before any graph is reserved
    bool graph_has_logits = true;

    // state of sched_copy_experts, reset before each graph compute
    struct copy_experts_info {
        const ggml_tensor *  ids = nullptr;
        std::vector<int32_t> ids_data;
        std::vector<bool>    used;

        void reset() {
            ids = nullptr;
            ids_data.clear();
            used.clear();
        }
    };

    copy_experts_info copy_experts;

    // graph reallocations during inference where the backend assignments did not change, split by whether the
    // graph size is the same as the previously scheduled one (unexpected) or different
    int32_t n_reallocs_same = 0;
    int32_t n_reallocs_diff = 0;

    ggml_backend_t backend_cpu = nullptr;
    std::vector<ggml_backend_ptr> backends;

    // training
    ggml_opt_context_t opt_ctx = nullptr;

    ggml_threadpool_t threadpool       = nullptr;
    ggml_threadpool_t threadpool_batch = nullptr;

    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;

    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    // pointers and buffer types used for the compute buffer of each backend
    std::vector<ggml_backend_t>             backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;
    std::vector<size_t>                     backend_buf_exp_size;  

    std::vector<size_t>                     backend_buf_decode_size;

    int64_t comm_ne_allreduce      = 0;
    int64_t comm_ne_reduce_scatter = 0;

    std::array<llm_graph_result_ptr, 8> gf_res_prev;
    llm_graph_result_ptr gf_res_reserve;

    std::vector<llm_graph_result_ptr> gf_res_pipe;
    llm_graph_result_ptr gf_res_pipe_pending;

    std::array<llm_graph_result *, 8> gf_res_prev_active = {};

    // host buffer for the model output (logits and embeddings)
    ggml_backend_buffer_ptr buf_output;

    // keep copies of the per-sequence memory on the device
    std::map<llama_seq_id, llama_memory_buffers> mem_storage;

    bool has_evaluated_once = false;

    // env: LLAMA_GRAPH_REUSE_DISABLE
    bool graph_reuse_disable = false;

    // true after the prism.hadamard coverage check passes on a reserved graph
    bool hadamard_verified = false;

    // perf
    mutable int64_t t_start_us  = 0;
    mutable int64_t t_load_us   = 0;
    mutable int64_t t_p_eval_us = 0;
    mutable int64_t t_eval_us   = 0;

    mutable int64_t t_compute_start_us = 0;
    mutable int64_t n_queued_tokens    = 0;

    mutable int32_t n_p_eval = 0; // number of tokens in eval calls for the prompt (with batch size > 1)
    mutable int32_t n_eval   = 0; // number of eval calls

    mutable int32_t n_reused = 0; // number of times the previous graph was reused
};

struct llama_outer_index {
    enum class domain { target_weight, target_memory, draft_weight, draft_memory } kind;
    const ggml_tensor * tensor;
};

std::vector<llama_outer_index> llama_common_section(
        const llama_context & target, const llama_context * draft);

bool llama_extra_node(const llama_context & ctx,
        const std::vector<ggml_backend_buffer_t> & owners,
        std::vector<std::pair<std::string, size_t>> & ids,
        std::vector<ggml_rebind::span> & spans);

class llama_rebind_transition {
public:
    llama_rebind_transition() = default;
    ~llama_rebind_transition() {
        reset();
    }
    void reset() {
        if (release_) {
            if (ready_blocks[0]) { release_(ready_blocks[0]); ready_blocks[0] = nullptr; }
            if (ready_blocks[1]) { release_(ready_blocks[1]); ready_blocks[1] = nullptr; }
            if (ready_record) { release_(ready_record); ready_record = nullptr; }
        }
        status_bits &= ~1u;
    }
    llama_rebind_transition(const llama_rebind_transition &) = delete;
    llama_rebind_transition & operator=(const llama_rebind_transition &) = delete;

    using apply_fn = bool (*)(ggml_backend_buffer_t const *, const size_t *, size_t,
            const ggml_rebind::full_range *, size_t);
    using prepare_fn = void * (*)(ggml_backend_buffer_t const *, const size_t *, size_t,
            const ggml_rebind::full_range *, size_t);
    using run_fn = bool (*)(void *);
    using release_fn = void (*)(void *);
    using interval_fn = bool (*)(void *, size_t);

    bool configure(const std::vector<ggml_backend_buffer_t> & owners, const std::vector<size_t> & rank_rows,
            const std::vector<ggml_rebind::span> & pp, const std::vector<ggml_rebind::span> & resident_ctx,
            apply_fn apply, prepare_fn prepare = nullptr, run_fn run = nullptr, release_fn release = nullptr,
            size_t scratch_limit = size_t(128) << 20) {
        if ((status_bits & 1u) || !apply || owners.empty() || owners.size() != rank_rows.size() || pp.empty() || resident_ctx.empty()) {
            return false;
        }
        if (scratch_limit < (size_t(16) << 20)) scratch_limit = size_t(16) << 20;
        if (scratch_limit > (size_t(512) << 20)) scratch_limit = size_t(512) << 20;
        std::vector<size_t> capacity;
        for (auto * owner : owners) {
            if (!owner) return false;
            capacity.push_back(ggml_backend_buffer_get_size(owner));
        }
        std::vector<ggml_rebind::full_range> forward, reverse;
        std::vector<ggml_rebind::transfer> work;
        using items = std::vector<ggml_rebind::span>;
        const items * const inputs[] = {&pp, &resident_ctx};
        std::vector<ggml_rebind::full_range> * const outputs[] = {&forward, &reverse};
        for (unsigned i : {0u, 1u}) {
            if (!ggml_rebind::normal_group(*inputs[i], *inputs[i ^ 1u], capacity, rank_rows, work) ||
                    !ggml_rebind::next_point(work, capacity, rank_rows, scratch_limit, *outputs[i])) {
                return false;
            }
        }
        owners_ = owners;
        rank_cols = rank_rows;
        pending_cells[0] = pp;
        pending_cells[1] = resident_ctx;
        spare_rows[0].swap(forward);
        spare_rows[1].swap(reverse);
        apply_ = apply;
        prepare_ = prepare;
        run_ = run;
        release_ = release;
        if (prepare && run && release) {
            void * p0 = prepare(owners_.data(), rank_cols.data(), owners_.size(), spare_rows[0].data(), spare_rows[0].size());
            void * p1 = p0 ? prepare(owners_.data(), rank_cols.data(), owners_.size(), spare_rows[1].data(), spare_rows[1].size()) : nullptr;
            if (!p0 || !p1) {
                if (p0) release(p0);
                if (p1) release(p1);
                return false;
            }
            ready_blocks[0] = p0;
            ready_blocks[1] = p1;

            std::vector<ggml_rebind::full_range>().swap(spare_rows[0]);
            std::vector<ggml_rebind::full_range>().swap(spare_rows[1]);
        }
        status_bits |= 1u;
        return true;
    }

    bool common_mark(const std::vector<ggml_rebind::span> & spare_row,
            const std::vector<ggml_rebind::span> & last_unit, size_t scratch_limit = size_t(128) << 20) {
        if (!(status_bits & 1u) || !prepare_ || !run_ || !release_ || spare_row.empty() || last_unit.empty()) {
            return false;
        }
        if (scratch_limit < (size_t(16) << 20)) scratch_limit = size_t(16) << 20;
        if (scratch_limit > (size_t(512) << 20)) scratch_limit = size_t(512) << 20;
        std::vector<size_t> capacity;
        for (auto * owner : owners_) capacity.push_back(ggml_backend_buffer_get_size(owner));
        std::vector<ggml_rebind::transfer> work;
        std::vector<ggml_rebind::full_range> ready_section;
        if (!ggml_rebind::normal_group(last_unit, spare_row, capacity, rank_cols, work)) return false;
        if (!ggml_rebind::next_point(work, capacity, rank_cols, scratch_limit, ready_section)) return false;
        void * p = prepare_(owners_.data(), rank_cols.data(), owners_.size(), ready_section.data(), ready_section.size());
        if (!p) return false;
        if (ready_record) release_(ready_record);
        ready_record = p;
        return true;
    }

    bool configure_contexts(const std::vector<ggml_backend_buffer_t> & owners,
            const std::vector<size_t> & rank_rows, const llama_context & pp, const llama_context & resident_ctx,
            size_t admitted_reference_bytes, size_t scratch_limit = size_t(128) << 20);

    bool switch_to(size_t entry_choice, interval_fn drain, interval_fn commit, void * ctx, bool shared_row = false) {
        if ((status_bits & 3u) != 1u || entry_choice > 1 || !drain || !commit) return false;
        if (entry_choice == active_) return true;
        struct local_call { llama_rebind_transition * self; void * user; size_t index; interval_fn first, last; bool alternate; };
        local_call call{this, ctx, entry_choice, drain, commit, shared_row};
        if (!call.first(call.user, call.self->active_)) return false;
        auto & t = *call.self;
        t.status_bits |= 2u;
        {
            const auto n = t.active_;
            void * p = n == 1 && call.index == 0 && call.alternate && t.ready_record
                    ? t.ready_record : t.ready_blocks[n];
            const bool applied = p && t.run_ ? t.run_(p) : t.apply_(t.owners_.data(), t.rank_cols.data(),
                    t.owners_.size(), t.spare_rows[n].data(), t.spare_rows[n].size());
            if (!applied) return false;
        }
        if (!call.last(call.user, call.index)) return false;
        active_ = entry_choice;
        status_bits &= ~2u;
        return true;
    }

    using context_step = bool (*)(void *, llama_context &, llama_context &);
    struct frame_ops {

        context_step admit;
        context_step snapshot;
        context_step prepare_target;
        context_step validate;
        context_step commit;
        void * user;
    };
    bool outer_record(size_t entry_choice, llama_context & pp, llama_context & resident_ctx, const frame_ops & plan, bool validate = true);

    int decode(size_t entry_choice, llama_context & pp, llama_context & resident_ctx,
            const llama_batch & batch, const frame_ops & plan);

    bool set_external_scratch(const std::vector<ggml_backend_buffer_t> & bufs) {
        if (!(status_bits & 1u) || owners_.empty() || bufs.size() != owners_.size()) return false;
        auto * dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(owners_.front()));
        auto * reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (!reg) return false;
        using set_scratch_fn = bool (*)(void *, ggml_backend_buffer_t const *, size_t);
        auto fn = reinterpret_cast<set_scratch_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_scratch"));
        if (!fn) return false;
        bool ok = true;
        if (ready_blocks[0]) ok = ok && fn(ready_blocks[0], bufs.data(), bufs.size());
        if (ready_blocks[1]) ok = ok && fn(ready_blocks[1], bufs.data(), bufs.size());
        if (ready_record) ok = ok && fn(ready_record, bufs.data(), bufs.size());
        return ok;
    }

    bool usable() const { return (status_bits & 3u) == 1u; }
    size_t active() const { return active_; }

private:
    std::vector<ggml_backend_buffer_t> owners_;
    std::vector<size_t> rank_cols;
    std::vector<ggml_rebind::full_range> spare_rows[2];
    std::vector<ggml_rebind::span> pending_cells[2];
    std::vector<std::string> payload_names_;
    using read_fn = bool (*)(ggml_backend_buffer_t, size_t, void *, size_t);
    read_fn read_ = nullptr;
    size_t admitted_reference_bytes_ = 0;
    apply_fn apply_ = nullptr;
    prepare_fn prepare_ = nullptr;
    run_fn run_ = nullptr;
    release_fn release_ = nullptr;
    void * ready_blocks[2] = {nullptr, nullptr};
    void * ready_record = nullptr;
    size_t active_ = 0;
    unsigned status_bits = 0;
};

struct llama_current_index::impl {
    uint64_t record_epoch = 0;
    std::vector<ggml_rebind::view_ptr> arena;
    std::vector<ggml_backend_dev_t> devices;
    std::vector<ggml_backend_t> shared_backends;
    std::vector<ggml_backend_buffer_t> current_record;
    struct extra_block { ggml_tensor * tensor; size_t rank; };
    using item_fn = bool (*)(ggml_tensor *, ggml_backend_buffer_t);
    using item_test_fn = bool (*)(const ggml_tensor *);
    using area_test_fn  = bool (*)(ggml_backend_buffer_t);
    using mark_fn = bool (*)(ggml_backend_buffer_t, bool);
    using finish_fn = bool (*)(ggml_tensor *);
    using end_item_fn = bool (*)(const ggml_tensor *);
    using wait_item_fn = bool (*)(ggml_backend_dev_t);
    using last_record = bool (*)(ggml_tensor * const *, size_t, ggml_backend_buffer_t, bool, bool, size_t *, ggml_tensor **, size_t *);
    item_fn first_fn = nullptr;
    item_fn second_fn = nullptr;
    item_test_fn check_item = nullptr;
    item_test_fn ready_field = nullptr;
    area_test_fn  check_area = nullptr;
    mark_fn mark_item = nullptr;
    finish_fn apply_item = nullptr;
    end_item_fn end_item = nullptr;
    wait_item_fn wait_item = nullptr;
    last_record run_batch = nullptr;
    struct entry_index {
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};
        std::unique_ptr<llama_context, decltype(&llama_free)> ctx{nullptr, llama_free};
        std::vector<extra_block> weights, open_part;
        std::vector<ggml_backend_buffer_t> item_handles;
        bool observed = false;
    } entry_list[2];

    bool main_frame(entry_index & p) const;

    bool inner_row(entry_index & p, bool local_view);
    llama_rebind_transition task_control;
    llama_context * draft = nullptr;
    void * driver = nullptr;
    saved_frame pre_call = nullptr;
    saved_frame post_call = nullptr;
    uint32_t mtp_rows = 0;

    ~impl();
};
