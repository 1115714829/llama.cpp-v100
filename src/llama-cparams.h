#pragma once

#include "llama.h"

#include <cstdint>
#include <string>
#include <vector>

#define LLAMA_MAX_SEQ 256
#define LLAMA_MAX_DEVICES 16

struct llama_cparams {
    uint32_t n_ctx;           // context size used during inference
    uint32_t n_ctx_seq;       // context for a single sequence
    uint32_t n_swa_mtp = 0;
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    uint32_t n_rs_seq;        // number of recurrent-state snapshots per seq for rollback
    uint32_t n_mtp_qsa_rollback;
    uint32_t n_outputs_max;   // max outputs supported by the context
    uint32_t n_outputs_max_per_seq;
    int32_t  n_threads;       // number of threads to use for generation
    int32_t  n_threads_batch; // number of threads to use for batch processing

    int32_t  nextn_layer_offset = 0;

    float rope_freq_base;
    float rope_freq_scale;

    uint32_t n_ctx_orig_yarn;
    // These hyperparameters are not exposed in GGUF, because all
    // existing YaRN models use the same values for them.
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;

    bool embeddings;
    bool embeddings_nextn;        // also extract the hidden state before the final output norm
    bool embeddings_nextn_masked; // extract for only rows where batch.logits != 0
    bool causal_attn;
    bool offload_kqv;
    bool flash_attn;
    bool auto_fa;
    bool fused_gdn_ar;       // use fused gated delta net (autoregressive)
    bool fused_gdn_ch;       // use fused gated delta net (chunked)
    bool auto_fgdn;
    bool fused_lid;          // use fused lightning indexer
    bool auto_flid;
    bool fused_dsv4_hc_pre;
    bool fused_dsv4_hc_comb;
    bool fused_dsv4_hc_post;
    bool auto_fhc;
    bool no_perf;
    bool warmup;             // TODO: remove [TAG_LLAMA_GRAPH_NO_WARMUP]
    bool op_offload;
    bool kv_unified;
    bool pipeline_parallel;
    bool training;           // set by llama_opt_init()

    size_t moe_cache_size;

    std::vector<bool> embeddings_layer_inp; // [n_layer()] extract input embeddings for layer

    int32_t logits_topk        = 0;
    int32_t logits_topk_shards = 1;

    int32_t logits_topk_shard_max = 0;
    int32_t logits_topk_shard_off[LLAMA_MAX_DEVICES] = {0};

    bool    logits_topk_active = false;

    bool    logits_topk_only   = false;

    enum llama_context_type ctx_type;
    enum llama_rope_scaling_type rope_scaling_type;
    enum llama_pooling_type pooling_type;

    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;

    llama_context * ctx_other;

    struct ggml_tensor * draft_vocab_head = nullptr;
    struct ggml_tensor * draft_vocab_ids  = nullptr;

    const llama_model * model_tgt = nullptr;
    struct ggml_tensor * mtp_tok_embd = nullptr;
};

inline bool llama_draft_vocab_auto_room(size_t total_bytes) {
    static constexpr size_t amply_vram = 24ull*1024*1024*1024;  
    return total_bytes >= amply_vram;
}

inline std::string llama_draft_vocab_resolve_mode(const char * requested, size_t total_bytes) {
    const std::string mode = requested ? requested : "auto";
    if (mode != "auto" && mode != "full" && mode != "bilingual") {
        return std::string();
    }
    if (mode == "auto") {
        return llama_draft_vocab_auto_room(total_bytes) ? "bilingual" : "full";
    }
    return mode;
}
