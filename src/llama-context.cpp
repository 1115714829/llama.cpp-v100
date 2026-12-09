#include "llama-context.h"
#include "llama-ext.h"

#include "llama-ext.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>

namespace llama_rebind_verify {

// Byte snapshot used before a context is reused: read the bytes of a set
// of tensor ranges through the caller's callback, keep them, then compare
// a second set of ranges against the stored copy.  Only bytes are compared,
// no tensor metadata is interpreted here, so the caller decides what a
// mismatch means.
class mirror {
public:
    using read_fn = bool (*)(void *, size_t, size_t, unsigned char *, size_t);

    // Read and keep the bytes of every span.  Refuse an empty request or a
    // range that would overflow the host limit.
    bool snapshot(const std::vector<ggml_rebind::span> & spans, size_t host_limit, read_fn read, void * user) {
        rows_.clear();
        if (!read || spans.empty()) return false;
        size_t total = 0;
        for (const auto & s : spans) {
            if (!valid_span(s) || s.bytes > host_limit - total) return false;
            total += s.bytes;
        }
        std::vector<row> captured;
        captured.reserve(spans.size());
        for (const auto & s : spans) {
            row r{s, std::vector<unsigned char>(s.bytes)};
            if (!read(user, s.rank, s.offset, r.data.data(), s.bytes)) return false;
            captured.push_back(std::move(r));
        }
        rows_.swap(captured);
        return true;
    }

    // Compare the spans against the stored snapshot, range by range, and
    // report the first mismatch.
    bool validate(const std::vector<ggml_rebind::span> & spans, const std::vector<size_t> & rank_rows, read_fn read, void * user) const {
        if (!read || spans.empty() || rows_.empty()) return false;
        std::vector<unsigned char> got(size_t(1) << 20);
        for (const auto & d : spans) {
            if (!valid_span(d) || d.rank >= rank_rows.size()) return false;
            for (size_t off = 0; off < d.bytes;) {
                const size_t pos = d.logical + off;
                const row * ref = nullptr;
                for (const auto & r : rows_) {
                    if (d.rank >= rank_rows.size() || r.span.rank >= rank_rows.size()) return false;
                    if (rank_rows[r.span.rank] == rank_rows[d.rank] && r.span.tensor == d.tensor &&
                            pos >= r.span.logical && pos - r.span.logical < r.span.bytes) {
                        ref = &r;
                        break;
                    }
                }
                if (!ref) return false;
                const size_t ref_off = pos - ref->span.logical;
                const size_t n = std::min({d.bytes - off, ref->span.bytes - ref_off, got.size()});
                if (!read(user, d.rank, d.offset + off, got.data(), n)) {
                    return false;
                }
                const auto * expected = ref->data.data() + ref_off;
                if (std::memcmp(got.data(), expected, n) != 0) {
                    return false;
                }
                off += n;
            }
        }
        return true;
    }

private:
    static bool valid_span(const ggml_rebind::span & s) {
        return s.bytes && s.logical <= size_t(-1) - s.bytes && s.offset <= size_t(-1) - s.bytes;
    }
    struct row { ggml_rebind::span span; std::vector<unsigned char> data; };
    std::vector<row> rows_;
};

}  

#include "../ggml/src/ggml-backend-impl.h"
#include "llama-memory-hybrid-idx.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-moe-cache.h"
#include "llama-ext.h"
#include "llama-sampler.h"
#include "llama.h"
#include "unicode.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <set>
#include <string>
#include <unordered_map>

//
// llama_context
//

// check that each folded weight in the graph gets its Hadamard transform, and each latent lookup gets the inverse
// without this check, an arch that skips the transform helpers loads and computes wrong results
static void llama_verify_hadamard_graph(
        ggml_cgraph * gf,
        const llama_hadamard_rotations & rotations,
        const llama_hadamard_rotations & inverses,
        const llama_moe_cache * moe_cache) {
    // the MoE cache gives the matmul a copy of the expert weights, so the copy also needs the transform of its source
    llama_hadamard_rotations forward = rotations;
    for (const auto & [w, t] : rotations) {
        if (const ggml_tensor * cached = moe_cache ? moe_cache->get_experts(w) : nullptr) {
            forward.emplace(cached, t);
        }
    }

    auto unwrap = [](const ggml_tensor * t) {
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) {
            t = t->src[0];
        }
        return t;
    };

    std::map<const ggml_tensor *, bool> lookups; // get_rows results of latent tables

    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);

        if (node->op == GGML_OP_GET_ROWS && inverses.count(node->src[0])) {
            lookups.emplace(node, false);
            continue;
        }

        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }

        if (node->op == GGML_OP_MUL_MAT && ((const int32_t *) node->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD) {
            const auto lk = lookups.find(unwrap(node->src[1]));
            if (lk != lookups.end()) {
                lk->second = true;
            }
            continue;
        }

        const auto it = forward.find(node->src[0]);
        if (it == forward.end()) {
            if (inverses.count(node->src[0])) {
                throw std::runtime_error(format(
                    "Hadamard-latent table '%s' is used as a head without a forward transform", node->src[0]->name));
            }
            continue;
        }
        const ggml_tensor * src = unwrap(node->src[1]);
        const bool transformed = src && src->op == GGML_OP_MUL_MAT &&
            ((const int32_t *) src->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD &&
            src->src[0] == it->second.rot;
        if (!transformed) {
            throw std::runtime_error(format(
                "Hadamard-folded weight '%s' is consumed without its activation transform; "
                "this graph's matmul path does not support prism.hadamard folding",
                node->src[0]->name));
        }
    }

    for (const auto & [node, ok] : lookups) {
        if (!ok) {
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                const ggml_tensor * n2 = ggml_graph_node(gf, i);
                for (int s = 0; s < GGML_MAX_SRC && n2->src[s]; ++s) {
                    if (unwrap(n2->src[s]) == node) {
                        LLAMA_LOG_WARN("%s: latent lookup '%s' consumed by op=%s name='%s' src%d hint=%d\n",
                                __func__, node->name, ggml_op_name(n2->op), n2->name, s,
                                ((const int32_t *) n2->op_params)[1]);
                    }
                }
            }
            throw std::runtime_error(format(
                "Hadamard-latent table '%s' is read without the inverse transform",
                node->src[0]->name));
        }
    }
}

static llm_graph_type ctx_type_to_graph_type(llama_context_type ctx_type) {
    switch (ctx_type) {
        case LLAMA_CONTEXT_TYPE_DEFAULT: return LLM_GRAPH_TYPE_DEFAULT;
        case LLAMA_CONTEXT_TYPE_MTP    : return LLM_GRAPH_TYPE_DECODER_MTP;
    }
    throw std::runtime_error("Unsupported ctx type");
}

#define LLAMA_LOG_MTP(...) LLAMA_LOG_INFO(__VA_ARGS__)

static bool llm_devices_compatible(ggml_backend_t a, ggml_backend_t b) {
    ggml_backend_dev_t dev_a = ggml_backend_get_device(a);
    ggml_backend_dev_t dev_b = ggml_backend_get_device(b);

    if (dev_a == nullptr || dev_b == nullptr) {
        return false;
    }
    if (dev_a == dev_b) {
        return true;
    }

    return ggml_backend_dev_type(dev_a) == GGML_BACKEND_DEVICE_TYPE_META &&
           ggml_backend_dev_type(dev_b) == GGML_BACKEND_DEVICE_TYPE_META &&
           strcmp(ggml_backend_dev_name(dev_a), ggml_backend_dev_name(dev_b)) == 0;
}

static ggml_backend_t llm_backend_for_device(const std::vector<ggml_backend_ptr> & backends, ggml_backend_dev_t dev) {
    for (const auto & backend : backends) {
        if (ggml_backend_get_device(backend.get()) == dev) {
            return backend.get();
        }
    }

    return nullptr;
}

static void llm_embd_src_copy(ggml_backend_t backend, ggml_tensor * src, size_t src_col, ggml_tensor * dst, size_t n_tokens) {
    GGML_ASSERT(src->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src->ne[0] == dst->ne[0]);

    const size_t row_bytes = (size_t) src->ne[0] * sizeof(float);
    const size_t src_offs  = src_col * row_bytes;
    const size_t nbytes    = n_tokens * row_bytes;
    GGML_ASSERT(src_offs + nbytes <= ggml_nbytes(src));
    GGML_ASSERT(nbytes <= ggml_nbytes(dst));

    if (ggml_backend_buffer_is_meta(src->buffer)) {
        GGML_ASSERT(ggml_backend_buffer_is_meta(dst->buffer));

        ggml_backend_meta_copy_mirrored_async(backend, src, src_offs, dst, 0, nbytes);
        return;
    }

    const ggml_init_params params = {
        /*.mem_size   =*/ 2*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx(ggml_init(params));

    const int64_t nel = (int64_t) (nbytes / sizeof(float));
    ggml_tensor * src_view = ggml_view_1d(ctx.get(), src, nel, src_offs);
    ggml_tensor * dst_view = ggml_view_1d(ctx.get(), dst, nel, 0);
    GGML_ASSERT(ggml_backend_view_init(src_view) == GGML_STATUS_SUCCESS);
    GGML_ASSERT(ggml_backend_view_init(dst_view) == GGML_STATUS_SUCCESS);

    ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);
}

struct llm_fused_op_probe {
    llm_fused_op op;
    const char * name;
    uint32_t n_tokens_per_seq;
};

static const llm_fused_op_probe llm_fused_op_flash_attn_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN,
    /*.name             =*/ "Flash Attention",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_gdn_ar_probe = {
    /*.op               =*/ LLM_FUSED_OP_GDN_AR,
    /*.name             =*/ "fused Gated Delta Net (autoregressive)",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_gdn_ch_probe = {
    /*.op               =*/ LLM_FUSED_OP_GDN_CH,
    /*.name             =*/ "fused Gated Delta Net (chunked)",
    /*.n_tokens_per_seq =*/ 16,
};

static const llm_fused_op_probe llm_fused_op_lid_probe = {
    /*.op               =*/ LLM_FUSED_OP_LIGHTNING_INDEXER,
    /*.name             =*/ "Lightning Indexer",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_pre_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_PRE,
    /*.name             =*/ "fused DeepSeek V4 HC pre",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_comb_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_COMB,
    /*.name             =*/ "fused DeepSeek V4 HC comb",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_post_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_POST,
    /*.name             =*/ "fused DeepSeek V4 HC post",
    /*.n_tokens_per_seq =*/ 1,
};

static constexpr uint32_t LLAMA_DEC_SLOT_MAX_TOKENS       = 16;
static constexpr uint32_t LLAMA_DEC_SLOT_MAX_TOKENS_MULTI = 64;

static int count_layer_devices(const llama_model & model, const llama_cparams & cparams) {
    if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        return 0;
    }

    std::vector<ggml_backend_dev_t> devices;
    for (uint32_t il = 0; il < model.hparams.n_layer(); ++il) {
        ggml_backend_dev_t dev = model.dev_layer(il);
        if (std::find(devices.begin(), devices.end(), dev) == devices.end()) {
            devices.push_back(dev);
        }
    }

    return (int) devices.size();
}

llama_context::llama_context(
        const llama_model & model,
              llama_context_params params) :
    model(model),
    cvec(std::make_unique<llama_adapter_cvec>()),
    loras(std::make_unique<llama_adapter_loras>()),
    // MTP uses the embd input for the hidden state
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd(),
                llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT)) {
    // TODO warning when creating llama_context with awkward ctx size that is not a power of 2,
    //     may need to be backend-dependent
    LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);

    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    const auto & hparams = model.hparams;

    cparams.n_seq_max = std::max(1u, params.n_seq_max);
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.n_mtp_qsa_rollback = params.n_mtp_qsa_rollback;
    cparams.n_rs_seq = params.n_rs_seq;
    if (cparams.n_rs_seq > 0 && !llm_arch_supports_rs_rollback(model.arch)) {
        LLAMA_LOG_DEBUG("%s: n_rs_seq=%u requested but model does not support recurrent partial rollback; clamping to 0\n",
                        __func__, cparams.n_rs_seq);
        cparams.n_rs_seq = 0;
    }

    cparams.n_threads               = params.n_threads;
    cparams.n_threads_batch         = params.n_threads_batch;
    cparams.yarn_ext_factor         = params.yarn_ext_factor  >= 0.0f ? params.yarn_ext_factor  : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor        = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast          = params.yarn_beta_fast   >= 0.0f ? params.yarn_beta_fast   : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow          = params.yarn_beta_slow   >= 0.0f ? params.yarn_beta_slow   : hparams.yarn_beta_slow;
    cparams.embeddings              = params.embeddings;
    cparams.embeddings_nextn        = false;
    cparams.embeddings_nextn_masked = false;
    cparams.offload_kqv             = params.offload_kqv;
    cparams.no_perf                 = params.no_perf;
    cparams.warmup                  = false;

    // +1: id n_layer() taps the output of the last layer ("input" of the head)
    cparams.embeddings_layer_inp.resize(hparams.n_layer() + 1, false);
    embd_layer_inp.resize(hparams.n_layer() + 1);

    cparams.ctx_type          = params.ctx_type;
    cparams.n_swa_mtp         = params.n_swa_mtp;
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.pooling_type      = params.pooling_type;

    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;

    cparams.ctx_other = nullptr;

    // TODO: more generic
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        if (params.ctx_other == nullptr) {
            // TODO: change from runtime_error to llama_exception to avoid printing error message
            throw std::runtime_error("Gemma4Assistant requires ctx_other to be set");
        }

        cparams.ctx_other = params.ctx_other;
    }

    if (model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_DFLASH) {
        if (model.tok_embd == nullptr || model.output == nullptr) {
            if (params.ctx_other == nullptr) {
                throw std::runtime_error(model.arch_name() + " requires ctx_other to be set");
            }
            cparams.ctx_other = params.ctx_other;
        }
    }

    cparams.model_tgt = nullptr;
    if (model.arch == LLM_ARCH_QWEN4EXP && (model.tok_embd == nullptr || model.output == nullptr)) {
        const llama_model * tgt = params.ctx_other ? llama_get_model(params.ctx_other) : nullptr;
        if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP || !tgt || !tgt->tok_embd || !tgt->output ||
            tgt->hparams.n_embd != model.hparams.n_embd || tgt->vocab.n_tokens() != model.vocab.n_tokens()) {
            throw std::runtime_error(model.arch_name() + " head without token_embd/output only works as an MTP draft (--spec-type draft-mtp) of a matching target");
        }
        cparams.model_tgt = tgt;
    }
    independent_draft_scratch = (model.arch == LLM_ARCH_QWEN4EXP && cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
            params.ctx_other && llama_get_model(params.ctx_other) != &model && model.expert_store_disabled());
    if (independent_draft_scratch) LLAMA_LOG_INFO("%s: MTP uses independent compute scratch\n", __func__);

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        cparams.rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    if (cparams.yarn_ext_factor != 0) {
        static auto get_mscale = [](float scale, float mscale) {
            return scale <= 1.0f ? 1.0f : (0.1f * mscale * logf(scale) + 1.0f);
        };

        const float factor = 1.0f / cparams.rope_freq_scale;

        // ref: https://github.com/huggingface/transformers/blob/6d00f6b0a5679c36510f203e4226e36f517c3032/src/transformers/modeling_rope_utils.py#L336-L348
        if (hparams.rope_yarn_log_mul != 0.0f) {
            // note: here we assume `mscale == 1.0f`
            // TODO: start reading the actual value of mscale and handle the case where it is not 1.0f
                  float mscale          = 1.0f;
            const float mscale_all_dims = hparams.rope_yarn_log_mul;

            // [TAG_DEEPSEEK2_YARN_LOG_MUL_FIX]
            // special-case DEEPSEEK v2:
            // https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat/blob/main/config.json#L42-L43
            if (model.arch == LLM_ARCH_DEEPSEEK2 && mscale_all_dims != 1.0f) {
                mscale = mscale_all_dims;
            }

            cparams.yarn_attn_factor = get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dims);

            LLAMA_LOG_WARN("%s: setting new yarn_attn_factor = %.4f (mscale == %.1f, mscale_all_dim = %.1f)\n",
                    __func__, cparams.yarn_attn_factor, mscale, mscale_all_dims);
        } else {
            cparams.yarn_attn_factor = get_mscale(factor, 1.0f);
        }

        // when YARN is applied with yarn_ext_factor != 0.0f, we need to cancel this factor:
        // https://github.com/ggml-org/llama.cpp/blob/a81a569577cc38b32558958b048228150be63eae/ggml/src/ggml-cpu/ops.cpp#L5541-L5544
        //
        // ref: https://github.com/ggml-org/llama.cpp/discussions/7416
        //      https://github.com/ggml-org/llama.cpp/pull/17945
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }

    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    cparams.flash_attn = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.auto_fa    = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    cparams.fused_gdn_ar = true;
    cparams.fused_gdn_ch = true;
    cparams.auto_fgdn    = false;

    cparams.fused_lid = true;
    cparams.auto_flid = false;

    cparams.fused_dsv4_hc_pre  = true;
    cparams.fused_dsv4_hc_comb = true;
    cparams.fused_dsv4_hc_post = true;
    cparams.auto_fhc           = true;

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    uint32_t n_ubatch = params.n_ubatch == 0 ? params.n_batch : params.n_ubatch;
    if (params.mtp_auto_ubatch && params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
            model.arch == LLM_ARCH_QWEN4EXP && model.hparams.n_layer_nextn == 1) {

        n_ubatch = std::min(n_ubatch, 512u);
    }
    cparams.n_ubatch = std::min(cparams.n_batch, n_ubatch);

    cparams.n_outputs_max = params.n_outputs_max == 0 || llama_model_has_encoder(&model) ? cparams.n_batch : params.n_outputs_max;
    cparams.n_outputs_max_per_seq = params.n_outputs_max_per_seq == 0 ?
            cparams.n_outputs_max : std::min(params.n_outputs_max_per_seq, cparams.n_outputs_max);

    if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && model.arch == LLM_ARCH_QWEN4EXP &&
            model.hparams.n_layer_nextn == 1) {

        n_dec_max = std::max<uint32_t>(1u, cparams.n_seq_max);
    } else {
        n_dec_max = cparams.n_seq_max <= 1 ? LLAMA_DEC_SLOT_MAX_TOKENS :
                std::min<uint32_t>(LLAMA_DEC_SLOT_MAX_TOKENS_MULTI, std::max<uint32_t>(LLAMA_DEC_SLOT_MAX_TOKENS, 8*cparams.n_seq_max));
    }
    n_dec_max = std::min(n_dec_max, cparams.n_ubatch);

    // Initialize backend samplers here so they are part of the sampling graph
    // before the reserve passes run later in this function. This avoids a later
    // re-reserve when graph nodes change.
    if (params.samplers != nullptr && params.n_samplers > 0) {
        for (size_t i = 0; i < params.n_samplers; ++i) {
            const auto & config = params.samplers[i];

            if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
                throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
            }

            if (set_sampler(config.seq_id, config.sampler)) {
                const int n_samplers = llama_sampler_chain_n(config.sampler);

                LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, n_samplers);
            }
        }
    }

    cparams.op_offload     = params.op_offload;
    cparams.kv_unified     = params.kv_unified;
    cparams.moe_cache_size = params.moe_cache_size;

    // initialized later
    cparams.pipeline_parallel = false;
    cparams.training = false;

    {
        const char * LLAMA_GRAPH_REUSE_DISABLE = getenv("LLAMA_GRAPH_REUSE_DISABLE");
        graph_reuse_disable = LLAMA_GRAPH_REUSE_DISABLE ? (atoi(LLAMA_GRAPH_REUSE_DISABLE) != 0) : graph_reuse_disable;

        if (graph_reuse_disable) {
            LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
        }
    }

    // ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified) {
        cparams.n_ctx_seq = cparams.n_ctx;
    } else {
        cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);

        if (cparams.n_ctx_seq == 0) {
            throw std::runtime_error("n_ctx_seq == 0");
        }

        if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
            cparams.n_ctx =  cparams.n_ctx_seq * cparams.n_seq_max;
            LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
        }
    }

    LLAMA_LOG_INFO("%s: n_seq_max             = %u\n",   __func__, cparams.n_seq_max);
    LLAMA_LOG_INFO("%s: n_ctx                 = %u\n",   __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_ctx_seq             = %u\n",   __func__, cparams.n_ctx_seq);
    LLAMA_LOG_INFO("%s: n_batch               = %u\n",   __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch              = %u\n",   __func__, cparams.n_ubatch);
    LLAMA_LOG_INFO("%s: causal_attn           = %d\n",   __func__, cparams.causal_attn);
    LLAMA_LOG_INFO("%s: flash_attn            = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
    LLAMA_LOG_INFO("%s: kv_unified            = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
    LLAMA_LOG_INFO("%s: freq_base             = %.1f\n", __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale            = %g\n",   __func__, cparams.rope_freq_scale);
    LLAMA_LOG_INFO("%s: n_rs_seq              = %u\n",   __func__, cparams.n_rs_seq);
    LLAMA_LOG_INFO("%s: n_outputs_max         = %u\n",   __func__, cparams.n_outputs_max);
    LLAMA_LOG_INFO("%s: n_outputs_max_per_seq = %u\n",   __func__, cparams.n_outputs_max_per_seq);

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        LLAMA_LOG_INFO("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (cparams.n_ctx_seq > hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (!hparams.vocab_only) {
        // GPU backends
        for (const auto & dev : model.devices) {
            ggml_backend_t backend = ggml_backend_dev_init(dev.dev, nullptr);
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev.dev)));
            }
            backends.emplace_back(backend);
        }

        // add ACCEL backends (such as BLAS)
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add CPU backend
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        // create a list of the set_n_threads functions in the backends
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    set_n_threads_fns.emplace_back(backend.get(), ggml_backend_set_n_threads_fn);
                }
            }
        }

        llama_set_abort_callback(this, params.abort_callback, params.abort_callback_data);

        // graph outputs buffer
        {
            if (output_reserve(params.n_seq_max) < params.n_seq_max) {
                throw std::runtime_error("failed to reserve initial output buffer");
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name    (buf_output.get()),
                    ggml_backend_buffer_get_size(buf_output.get()) / 1024.0 / 1024.0);
        }
    }

    // init the memory module
    if (!hparams.vocab_only) {
        llama_memory_params params_mem = {
            /*.type_k    =*/ params.type_k,
            /*.type_v    =*/ params.type_v,
            /*.swa_full  =*/ params.swa_full,
            /*.ctx_type  =*/ cparams.ctx_type,
            /*.mem_other =*/ llama_get_memory(cparams.ctx_other),
        };

        memory.reset(model.create_memory(params_mem, cparams));
        if (memory) {
            memory->set_owner(this);
            memory->collect_tensors(memory_tensors);
        }
    }

    // init backends
    if (!hparams.vocab_only) {
        LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);

        backend_buft.clear();
        backend_ptrs.clear();
        backend_buf_exp_size.clear();
        backend_buf_decode_size.clear();

        for (auto & backend : backends) {
            auto * buft = ggml_backend_get_default_buffer_type(backend.get());
            auto backend_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));

            if (backend_type == GGML_BACKEND_DEVICE_TYPE_CPU && !model.devices.empty()) {
                // use the host buffer of the first device CPU for faster transfer of the intermediate state
                const auto & dev = model.devices[0];
                auto * host_buft = ggml_backend_dev_host_buffer_type(dev.dev);
                if (host_buft) {
                    buft = host_buft;
                }
            }

            backend_buft.push_back(buft);
            backend_ptrs.push_back(backend.get());
            backend_buf_exp_size.push_back(0);
            backend_buf_decode_size.push_back(0);
        }

        LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());

        // TODO: move these checks to ggml_backend_sched

        const int n_layer_devices = count_layer_devices(model, cparams);
        const bool layers_span_devices = n_layer_devices > 1;

        bool pipeline_parallel =
            layers_span_devices &&
            model.n_devices() > 1 &&
            (model.split_mode() == LLAMA_SPLIT_MODE_LAYER || model.domain_pipeline) &&
            cparams.offload_kqv &&
            !model.has_host_tensor_overrides() &&
            cparams.moe_cache_size == 0; // not supported by the MoE cache

        // pipeline parallelism requires support for async compute and events in all devices
        if (pipeline_parallel) {
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // ignore CPU backend
                    // TODO: should we ignore ACCEL types too?
                    continue;
                }
                auto * dev = ggml_backend_get_device(backend.get());
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (!props.caps.async || !props.caps.events) {
                    // device does not support async compute or events
                    pipeline_parallel = false;
                    break;
                }
            }
        }

        if (model.domain_pipeline) {
            for (const auto & backend : backends) {
                ggml_backend_dev_props props{};
                ggml_backend_dev_get_props(ggml_backend_get_device(backend.get()), &props);
            }
        }
        cparams.pipeline_parallel = pipeline_parallel;

        if (cparams.pipeline_parallel) {
            LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
        }

        if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && model.h_nextn_sink_ok) {
            if (params.ctx_other == nullptr || params.n_h_sink_rows == 0) {
                throw std::runtime_error("the auxiliary context needs both the target context and its sink rows.");
            }

            if (!params.ctx_other->enable_h_nextn_sink(true, params.n_h_sink_rows)) {
                throw std::runtime_error("failed to enable the target nextn h sink");
            }
            if (!enable_h_nextn_sink(false, params.n_h_sink_rows) ||
                !params.ctx_other->link_h_nextn(this)) {
                throw std::runtime_error("failed to link the MTP h sink to the target context");
            }

            std::vector<int32_t> h_cols(cparams.n_batch);
            for (size_t i = 0; i < h_cols.size(); ++i) {
                h_cols[i] = (int32_t) i;
            }
            set_h_source(true, h_cols.data(), h_cols.size());
        }

        if (cparams.moe_cache_size > 0) {
            moe_cache = std::make_unique<llama_moe_cache>(model, backend_ptrs, backend_buft, cparams.moe_cache_size);
        }

        if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && model.arch == LLM_ARCH_QWEN4EXP) {
            const auto * emb = model.tok_embd ? model.tok_embd : cparams.model_tgt->tok_embd;
            auto * dev = model.dev_output();
            if (emb->buffer && ggml_backend_buffer_is_meta(emb->buffer) && dev && ggml_backend_dev_is_meta(dev) &&
                !ggml_backend_dev_supports_buft(dev, ggml_backend_buffer_get_type(emb->buffer)) &&
                ggml_backend_buft_is_device_mapped(ggml_backend_buffer_get_type(emb->buffer))) {
                ctx_mtp_tok_embd.reset(ggml_init({ggml_tensor_overhead(), nullptr, true}));
                auto * alias = ggml_dup_tensor(ctx_mtp_tok_embd.get(), emb);
                ggml_set_name(alias, emb->name);
                buf_mtp_tok_embd.reset(ggml_backend_meta_alias_mapped_weight(dev, alias, emb, model.hparams.no_alloc));
                if (!buf_mtp_tok_embd) throw std::runtime_error("cannot alias MTP token embeddings on the draft device set");
                cparams.mtp_tok_embd = alias;
            }
        }
        init_draft_vocab();
        sched_reserve();

        if (!cparams.flash_attn) {
            if (ggml_is_quantized(params.type_v)) {
                throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
            }
        }
    }

    // Initialize the full vocabulary token ids for backend samplers.
    {
        const int n_vocab = model.vocab.n_tokens();

        sampling.token_ids_full_vocab.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            sampling.token_ids_full_vocab[i] = i;
        }
    }
}

llama_context::~llama_context() {
    // wait for any pending asynchronous copies into the output buffers before they are freed
    synchronize();

    if (ev_outputs != nullptr) {
        ggml_backend_event_free(ev_outputs);
        ev_outputs = nullptr;
    }
    if (ev_inputs_dec != nullptr) {
        if (sched_dec) {
            ggml_backend_sched_set_inputs_event(sched_dec.get(), backend_draft_ring, nullptr);
        }
        ggml_backend_event_free(ev_inputs_dec);
        ev_inputs_dec = nullptr;
    }

    // when training, ggml_opt allocates extra buffers through the scheduler, so the sizes no longer match the expectation
    if (!model.hparams.no_alloc && !opt_ctx) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_t             backend = backend_ptrs[i];
            ggml_backend_buffer_type_t buft    = backend_buft[i];

            const size_t size_exp = backend_buf_exp_size[i];
            size_t size_act = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            if (sched_slot0) {
                size_act += ggml_backend_sched_get_buffer_size(sched_slot0.get(), backend);
            }
            if (sched_dec) {
                size_act += ggml_backend_sched_get_buffer_size(sched_dec.get(), backend) + decode_bucket_bytes(backend);
            }
            if (size_exp == size_act) {
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else {
                LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            }
        }
    }
    ggml_opt_free(opt_ctx);
}

static constexpr uint32_t decode_bucket_rows[5] = {2, 3, 4, 8, 16};

void llama_context::resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs) {
    const char * func = __func__;
    auto resolve = [&](const llm_fused_op_probe & probe, bool & enabled) {
        if (!enabled) {
            return;
        }

        const uint32_t n_tokens_probe = probe.n_tokens_per_seq*n_seqs;

        auto * gf = graph_reserve(n_tokens_probe, n_seqs, n_tokens_probe, mctx, true);
        if (!gf) {
            throw std::runtime_error(std::string("failed to reserve graph for ") + probe.name + " check");
        }

        bool device_mismatch = false;
        for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
            if (node.op != probe.op) {
                continue;
            }

            GGML_ASSERT(node.il >= 0);

            ggml_backend_t backend_fused = ggml_backend_sched_get_tensor_backend(sched.get(), node.tensor);
            ggml_backend_dev_t device_fused = backend_fused ? ggml_backend_get_device(backend_fused) : nullptr;

            // TODO: make this descriptor-specific; model.dev_layer() preserves the current behavior,
            // but is still wrong for cases like --no-kv-offload.
            ggml_backend_dev_t device_layer = model.dev_layer(node.il);

            if (device_fused != device_layer) {
                LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but %s "
                        "is assigned to device %s (usually due to missing support)\n",
                        func, node.il,
                        device_layer ? ggml_backend_dev_name(device_layer) : "none",
                        probe.name,
                        device_fused ? ggml_backend_dev_name(device_fused) : "none");
                device_mismatch = true;
                break;
            }
        }

        if (device_mismatch) {
            enabled = false;
            LLAMA_LOG_WARN("%s: %s not supported, set to disabled\n", func, probe.name);
        } else {
            enabled = true;
            LLAMA_LOG_INFO("%s: %s enabled\n", func, probe.name);
        }
    };

    if (cparams.auto_fa) {
        resolve(llm_fused_op_flash_attn_probe, cparams.flash_attn);
        cparams.auto_fa = false;
    }

    if (cparams.auto_fgdn) {
        LLAMA_LOG_INFO("%s: resolving fused Gated Delta Net support:\n", func);
        resolve(llm_fused_op_gdn_ar_probe, cparams.fused_gdn_ar);
        resolve(llm_fused_op_gdn_ch_probe, cparams.fused_gdn_ch);
        cparams.auto_fgdn = false;
    }

    if (cparams.auto_flid) {
        LLAMA_LOG_INFO("%s: resolving fused Lightning Indexer support:\n", func);
        resolve(llm_fused_op_lid_probe, cparams.fused_lid);
        cparams.auto_flid = false;
    }

    if (cparams.auto_fhc) {
        LLAMA_LOG_INFO("%s: resolving fused DeepSeek V4 HC support:\n", func);
        resolve(llm_fused_op_dsv4_hc_pre_probe,  cparams.fused_dsv4_hc_pre);
        resolve(llm_fused_op_dsv4_hc_comb_probe, cparams.fused_dsv4_hc_comb);
        resolve(llm_fused_op_dsv4_hc_post_probe, cparams.fused_dsv4_hc_post);
        cparams.auto_fhc = false;
    }
}

static int llama_graph_n_input_tensors(ggml_cgraph * gf) {
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> users;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            users[node].push_back(node);
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            ggml_tensor * src = node->src[j];
            if (!src) {
                break;
            }
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                users[src].push_back(node);
            }
        }
    }

    for (const auto & [tensor, nodes] : users) {
        GGML_ASSERT(tensor->op == GGML_OP_NONE);
        for (const ggml_tensor * node : nodes) {
            LLAMA_LOG_DEBUG("%s: input tensor '%32s' [%s, ne = { %5" PRId64 ", %5" PRId64 ", %5" PRId64 ", %5" PRId64 " }] is used by node '%s' (%s)\n",
                    __func__, tensor->name, ggml_type_name(tensor->type),
                    tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3],
                    node->name, ggml_op_name(node->op));
        }
    }

    return (int) users.size();
}

static bool is_dflash_draft(const llama_model & model, const llama_cparams & cparams) {
    return model.arch == LLM_ARCH_DFLASH
        && cparams.ctx_other != nullptr
        && model.hparams.dflash_block_size > 0
        && model.dspark_markov_w1 == nullptr
        && model.hparams.dsv4_hc_mult == 0;
}

void llama_context::sched_new(size_t max_nodes, bool parallel) {
    sched.reset(ggml_backend_sched_new(
            backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes, parallel, cparams.op_offload));

    ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);
    ggml_backend_sched_set_realloc_callback(sched.get(), sched_graph_realloc, this);
}

void llama_context::reserve_arm(bool arm) {
    if (independent_draft_scratch) return;
    for (const auto & ld : model.devices) {
        std::vector<ggml_backend_dev_t> devs;
        if (ld.is_meta) {
            const size_t n = ggml_backend_meta_dev_n_devs(ld.dev);
            for (size_t j = 0; j < n; j++) {
                devs.push_back(ggml_backend_meta_dev_simple_dev(ld.dev, j));
            }
        } else {
            devs.push_back(ld.dev);
        }
        for (auto * dev : devs) {
            if (dev == nullptr) {
                continue;
            }
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            if (reg == nullptr) {
                continue;
            }
            typedef void (*reserve_fn_t)(ggml_backend_dev_t);
            auto fn = (reserve_fn_t) ggml_backend_reg_get_proc_address(reg,
                    arm ? "ggml_cuda_reserve_arm" : "ggml_cuda_reserve_disarm");
            if (fn != nullptr) {
                fn(dev);
            }
        }
    }
}

void llama_context::reserve_set_interval(bool decode, bool single_token) {
    if (independent_draft_scratch) return;

    for (const auto & ld : model.devices) {
        std::vector<ggml_backend_dev_t> devs;
        if (ld.is_meta) {
            const size_t n = ggml_backend_meta_dev_n_devs(ld.dev);
            for (size_t j = 0; j < n; j++) {
                devs.push_back(ggml_backend_meta_dev_simple_dev(ld.dev, j));
            }
        } else {
            devs.push_back(ld.dev);
        }
        for (auto * dev : devs) {
            if (dev == nullptr) {
                continue;
            }
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            if (reg == nullptr) {
                continue;
            }
            typedef void (*saved_field)(ggml_backend_dev_t, bool, uint64_t);
            auto fn = (saved_field) ggml_backend_reg_get_proc_address(reg,
                    "ggml_first_entry");
            if (fn != nullptr) {
                fn(dev, decode, model.arch == LLM_ARCH_QWEN4EXP ? uint64_t(bool(single_token) ? 1 : n_dec_max) * model.hparams.n_expert_used_max() : 0);
            }
        }
    }
}

static bool draft_vocab_common_han(uint32_t cp) {

    static constexpr uint64_t bits[] = {
        0x6f152cb43f5a6f8bULL, 0x400b0043e35dfb28ULL, 0x84047bf60c36db40ULL, 0xa8c5143883fa6ce3ULL,
        0x15518451c783e402ULL, 0x800992091a2be048ULL, 0x8020c3e928802910ULL, 0x0402e20261818418ULL,
        0x5400044287142000ULL, 0x80c0002014008080ULL, 0x0804110800002121ULL, 0x0828008004008000ULL,
        0x8000000200040000ULL, 0x3bfb392414122b7aULL, 0x08ed90111aa43321ULL, 0xaf49a01328029a51ULL,
        0x2fc14b112f8604cbULL, 0x800486a00053240eULL, 0x800e0f0be8000100ULL, 0xc400001081040a88ULL,
        0x8e00040b22c00161ULL, 0x81bb889754eec78aULL, 0x8800034485201a74ULL, 0x13cdfc790bd23f06ULL,
        0x5b32fbc1e8abf71aULL, 0x3928010419210541ULL, 0x210a91000265d841ULL, 0x14046760808263d3ULL,
        0x4002d010000102c2ULL, 0x1100447200000458ULL, 0x0888008031000695ULL, 0x2000000a10080020ULL,
        0x8856000009004200ULL, 0x0040150000004000ULL, 0x108000080000c000ULL, 0x641320154c000400ULL,
        0x4401210880000148ULL, 0x00808453ec83e481ULL, 0x0000484c0804081cULL, 0x060000018010480cULL,
        0x0021041200220044ULL, 0x0000080041121000ULL, 0x00000300c20c0028ULL, 0x0249581000200002ULL,
        0x0792ce809460a090ULL, 0x2358002500d2cb90ULL, 0x0a004120024c05d4ULL, 0x88001120141b0840ULL,
        0x004202219100009aULL, 0x8050040004000240ULL, 0x0008000004040000ULL, 0x0000020200001206ULL,
        0x0000000000000000ULL, 0x24210658b3b10000ULL, 0xe2790c5f7f809baaULL, 0x9f000122e00d10f4ULL,
        0xf702009025528652ULL, 0x820280234022cf27ULL, 0x8108220008900006ULL, 0x0801254202000000ULL,
        0x0000220000504080ULL, 0x0000000000001000ULL, 0x0000000000000000ULL, 0x409e4be660002000ULL,
        0x210060c03d61116eULL, 0xb95c000400201024ULL, 0x01c020c0d6b984d0ULL, 0x04c0000000480600ULL,
        0x060280e189a8841dULL, 0x1a033654202c0000ULL, 0x2080440201850d33ULL, 0xa822088103803068ULL,
        0x080085a130744007ULL, 0x9049bb1400252808ULL, 0x1104914980102210ULL, 0x0649ebc190220c20ULL,
        0x8000009084008302ULL, 0x0081018400225100ULL, 0x4000010000004800ULL, 0x0000004000040504ULL,
        0x809844000547f500ULL, 0xd249fac8091e6883ULL, 0xb22219370dee0611ULL, 0xf09ab3ec9b5d73f4ULL,
        0x24008d3bec424286ULL, 0x08c0408ec021f264ULL, 0x058807ad01459385ULL, 0x2010260a0045a200ULL,
        0x2400340050198027ULL, 0x03000280011005d0ULL, 0x10217210402600a4ULL, 0x0000004040046024ULL,
        0xca40880001040001ULL, 0x0095104c6a429120ULL, 0x2201a2b292821880ULL, 0x04c233e500808822ULL,
        0x5000a1a18018d044ULL, 0x4451c150042c1808ULL, 0x0010400000c20084ULL, 0xd21d000022000000ULL,
        0x2432bd00a8902b01ULL, 0xc001a1239043c24dULL, 0x00c08c0c34a10212ULL, 0x801a9021501f8010ULL,
        0x3380040200ca89a0ULL, 0x00400328001b116cULL, 0x0009a1c400800062ULL, 0x0422400105242a01ULL,
        0xa001200000046020ULL, 0x1080000044100000ULL, 0x0090010010100044ULL, 0x2000000008010000ULL,
        0x0002040280000400ULL, 0x0002000202000080ULL, 0x0000100000000011ULL, 0x0000000000000000ULL,
        0x4404008f00000000ULL, 0x1a0004fc00001280ULL, 0x80b0000000400e48ULL, 0x000088020af4a822ULL,
        0x0111c1c4885a8000ULL, 0x62050413e8a10287ULL, 0xfb084cf28a00830eULL, 0x3829052e48201630ULL,
        0x7806042048840802ULL, 0x01904640060a4ce2ULL, 0x012487daa8205324ULL, 0x0a8a581201421851ULL,
        0x0510a21b20912420ULL, 0xc000000009402008ULL, 0x0440840410010228ULL, 0x00100372441a0882ULL,
        0x400a080100188044ULL, 0x0000604051002000ULL, 0x0008000210004110ULL, 0x0000000000040001ULL,
        0x0000000000020000ULL, 0xd161a80000001000ULL, 0x3308f00002344600ULL, 0x2280bad08b00010eULL,
        0x0041004006200600ULL, 0x2000409040005000ULL, 0x0000100082108410ULL, 0x0000002000204008ULL,
        0x23e2140000000040ULL, 0x062402868a001180ULL, 0x0240900000000403ULL, 0x1103700342810114ULL,
        0xc0104e0018404000ULL, 0x0000200000000000ULL, 0x08058a0008400a90ULL, 0x0000200100012400ULL,
        0x1078000400010268ULL, 0x00410000c4000000ULL, 0x0000000000000008ULL, 0x00c0405c10000000ULL,
        0x09af2b2095000010ULL, 0x0110046012109020ULL, 0x7224c83286828040ULL, 0x02110404493407a0ULL,
        0x01100e5080000002ULL, 0x6900000800001000ULL, 0x80024000004208d4ULL, 0x5114c00089d7c564ULL,
        0x14c0830180000a02ULL, 0x0200184a08000003ULL, 0x080816a000044030ULL, 0xe0086a2c08800000ULL,
        0x4191008004543006ULL, 0x1080580020240021ULL, 0x401b008081827200ULL, 0x0480010000210c22ULL,
        0x5400000000000002ULL, 0x01802120e0400102ULL, 0x6a00000000008012ULL, 0x290182d081062a4bULL,
        0xb808000104806801ULL, 0x84d0000000800040ULL, 0x80000020b1c6201aULL, 0x8200a029c2400800ULL,
        0x1400114008120840ULL, 0x4280000008578a00ULL, 0x0002220200b02001ULL, 0x00824002020800c0ULL,
        0x8000008000000080ULL, 0x2808000000002000ULL, 0x420a443081a40200ULL, 0x0800800192600400ULL,
        0x0000888500000400ULL, 0x0000400000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
        0x0000000000000000ULL, 0x0000000000000002ULL, 0xa7ee9cd500000004ULL, 0xb1b926ecf72ee5f8ULL,
        0x0510430125784271ULL, 0x0004460404a30000ULL, 0x2200001244105400ULL, 0x1803000181101022ULL,
        0xa948040003a1302bULL, 0x0000040005101c04ULL, 0xc404c6372d401ad8ULL, 0x254980025440504bULL,
        0x41028000044b8644ULL, 0xce01402000330c40ULL, 0x0008010039008401ULL, 0x181824080000004dULL,
        0x02e31400d0143061ULL, 0x440d800001000080ULL, 0x220ab06030042804ULL, 0x02028860c892a080ULL,
        0x036019800000403eULL, 0x0080889a04150240ULL, 0x2286080000004240ULL, 0x0006020110009480ULL,
        0x200001b020007010ULL, 0x0022180a08800000ULL, 0x0104000012000804ULL, 0x00001000a0420210ULL,
        0x30801802048a0000ULL, 0x4010000000000600ULL, 0x0000840008000010ULL, 0x0800021000218200ULL,
        0x0100000000020000ULL, 0x620208004403c000ULL, 0x0000001010201407ULL, 0x420140100a100cc1ULL,
        0x0000000211a40005ULL, 0x0050000000804280ULL, 0x0400000080002000ULL, 0x0200000000000000ULL,
        0x0000000400200000ULL, 0x0081192a02903021ULL, 0x0002280010442812ULL, 0x0318001002300026ULL,
        0x0000042000050004ULL, 0x8000000080000010ULL, 0x0000000000000042ULL, 0x0000004800040376ULL,
        0x0000000000000001ULL, 0x0200000000000000ULL, 0x0000000000080600ULL, 0x0000000000000000ULL,
        0x0000000000000000ULL, 0x0000104000000000ULL, 0xf74deb3e00000000ULL, 0x6db6b8ee6ca23773ULL,
        0x0093335c14896d6aULL, 0x06000c0600001042ULL, 0x0000000000001200ULL, 0x0000000000000000ULL,
        0xd7b3fffee0000000ULL, 0x00f1085f4d51dc1eULL, 0x4018000880000c22ULL, 0x04288500a0021808ULL,
        0x0000060440009400ULL, 0x8004304000000910ULL, 0x0404980000000082ULL, 0x0000000000000000ULL,
        0x0000000000000000ULL, 0xa811d3c000000000ULL, 0x62030b08daeb0768ULL, 0x23812c04fb1341b6ULL,
        0x59004005ec95864fULL, 0x802060280088a086ULL, 0x0a22c44c000a0001ULL, 0x2110218220024402ULL,
        0x0000000002000004ULL, 0x81e2542864843a00ULL, 0x000000000c040a80ULL, 0x000000001002f680ULL,
        0x0000000000000000ULL, 0x0010000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
        0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
        0x0000000000000000ULL, 0x0000000000000000ULL, 0x482a43e7e20c4300ULL, 0x4547300a3000006fULL,
        0x0a01e17a06831933ULL, 0x8041200810032483ULL, 0x0000000000000000ULL, 0x2f95e50000000000ULL,
        0x887c400090134227ULL, 0x00e00716082139f1ULL, 0x4040008013118860ULL, 0x42c005000020b0f3ULL,
        0x0304000050482291ULL, 0x005802074a440000ULL, 0x0000200101002800ULL, 0x006822c000000000ULL,
        0x0000000000000000ULL, 0xeee0000000000000ULL, 0x0000009131cb05f6ULL, 0x00000000c1004000ULL,
        0x0000000000010000ULL, 0x9467e02000000000ULL, 0x0000000002448962ULL, 0x0000000000000000ULL,
        0x0000000000000000ULL, 0x5a5bf00000000000ULL, 0x01000112048298d4ULL, 0x0000000001080000ULL,
        0x1000000000000008ULL, 0x0000000000108016ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
        0x0000000000000000ULL, 0x1000000000000000ULL, 0x0100001010002002ULL, 0x0000000040400008ULL,
        0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
        0xa028a06a80000000ULL, 0x8001001000008428ULL, 0x0800004000080000ULL, 0x0000000001126010ULL,
        0x0800000100084000ULL, 0x8000000000010000ULL, 0x0000000086000810ULL, 0x0000000000000000ULL,
    };
    return cp >= 0x4e00 && cp < 0xa000 &&
        ((bits[(cp - 0x4e00)/64] >> ((cp - 0x4e00)%64)) & 1);
}

void llama_context::init_draft_vocab() {
    if (model.arch != LLM_ARCH_QWEN4EXP || cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP) {
        return;
    }
    const char * env = getenv("LLAMA_MTP_DRAFT_VOCAB");
    const std::string requested = env ? env : "auto";

    size_t dev_free = 0, dev_total = 0;
    ggml_backend_dev_t out_dev = model.dev_output();
    if (out_dev != nullptr && ggml_backend_dev_is_meta(out_dev)) {
        const size_t members = ggml_backend_meta_dev_n_devs(out_dev);
        for (size_t i = 0; i < members; ++i) {
            size_t free_i = 0, total_i = 0;
            ggml_backend_dev_memory(ggml_backend_meta_dev_simple_dev(out_dev, i), &free_i, &total_i);
            if (i == 0 || total_i < dev_total) {
                dev_total = total_i;
                dev_free  = free_i;
            }
        }
    } else if (out_dev != nullptr) {
        ggml_backend_dev_memory(out_dev, &dev_free, &dev_total);
    }
    const std::string mode = llama_draft_vocab_resolve_mode(requested.c_str(), dev_total);
    if (mode.empty()) {
        throw std::runtime_error("LLAMA_MTP_DRAFT_VOCAB must be auto, full or bilingual");
    }
    LLAMA_LOG_INFO("%s: mode=%s requested=%s device_free=%zu device_total=%zu\n", __func__, mode.c_str(), requested.c_str(), dev_free, dev_total);
    if (mode == "full") {

        return;
    }
    const auto & head = model.output ? model : *cparams.model_tgt;
    const auto * w = head.output;
    const auto & vocab = model.vocab;
    const bool compact_possible = w != nullptr && w->buffer != nullptr && !head.output_s &&
            head.hdmd.rot.empty() && head.hdmd.inv.empty() &&
            head.split_mode() != LLAMA_SPLIT_MODE_TENSOR && model.split_mode() != LLAMA_SPLIT_MODE_TENSOR &&
            !head.domain_pipeline && !model.domain_pipeline &&
            model.dev_output() != nullptr && ggml_backend_dev_backend_reg(model.dev_output()) != nullptr &&
            w->ne[1] == vocab.n_tokens() && ggml_is_matrix(w) && ggml_is_contiguous(w);
    if (!compact_possible) {

        if (requested == "auto") {
            LLAMA_LOG_WARN("%s: the output head is not a plain layer-split head, auto keeps the full MTP draft vocabulary\n", __func__);
            return;
        }
        throw std::runtime_error("compact MTP vocabulary requires an unscaled contiguous layer-split output head");
    }
    std::vector<int32_t> ids;

    const int32_t n_tokens = (int32_t) vocab.n_tokens();
    for (int32_t id = 0; id < n_tokens; ++id) {
        const auto attr = vocab.token_get_attr(id);
        bool keep = attr & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_BYTE | LLAMA_TOKEN_ATTR_USER_DEFINED);
        if (!keep) {
            const auto & piece = vocab.token_to_piece(id);
            keep = !piece.empty();
            try {
                for (size_t pos = 0; keep && pos < piece.size();) {
                    const uint32_t cp = unicode_cpt_from_utf8(piece, pos);
                    keep = cp < 128 || (mode == "bilingual" &&
                        (draft_vocab_common_han(cp) || (cp >= 0x3000 && cp <= 0x303f) ||
                         cp == 0xff01 || cp == 0xff0c || cp == 0xff1a || cp == 0xff1b || cp == 0xff1f));
                }
            } catch (const std::invalid_argument &) {
                keep = false;
            }
        }
        if (keep || vocab.is_eog(id)) {
            ids.push_back(id);
        }
    }

    const size_t initial = ids.size();
    for (int32_t id = 0; ids.size()%32 && id < n_tokens; ++id) {
        if (std::binary_search(ids.begin(), ids.begin()+initial, id)) { continue; }
        const auto & piece = vocab.token_to_piece(id);
        if (piece.empty()) { continue; }
        size_t off = 0;
        try {
            const auto cp = unicode_cpt_from_utf8(piece, off);
            if (off == piece.size() && cp >= 0x2000 && cp <= 0x206f) { ids.push_back(id); }
        } catch (const std::invalid_argument &) { continue; }
    }
    if (ids.size()%32) { throw std::runtime_error("not enough byte tokens to align draft output"); }
    std::sort(ids.begin(), ids.end());
    if (ids.size() < 64 || ids.size() >= (size_t) vocab.n_tokens()) {
        throw std::runtime_error("compact MTP vocabulary does not form a proper subset");
    }
    ctx_draft_vocab.reset(ggml_init({2*ggml_tensor_overhead(), nullptr, true}));
    if (!ctx_draft_vocab) {
        throw std::runtime_error("cannot create compact MTP vocabulary context");
    }
    auto * compact = ggml_new_tensor_2d(ctx_draft_vocab.get(), w->type, w->ne[0], ids.size());
    auto * map = ggml_new_tensor_2d(ctx_draft_vocab.get(), GGML_TYPE_I32, 1, ids.size());
    ggml_set_name(compact, "mtp_vocab_output.weight");
    ggml_set_name(map, "mtp_vocab_global_ids");
    auto * buft = ggml_backend_dev_buffer_type(model.dev_output());
    if (model.hparams.no_alloc) {

        buf_draft_vocab.reset(ggml_backend_buft_alloc_buffer(buft, 0));
        if (!buf_draft_vocab) {
            throw std::runtime_error("cannot describe compact MTP vocabulary placement");
        }
        compact->buffer = map->buffer = buf_draft_vocab.get();
        cparams.draft_vocab_head = compact;
        cparams.draft_vocab_ids = map;
        return;
    }
    const size_t row = ggml_row_size(w->type, w->ne[0]);

    if (!ggml_backend_buft_is_host(buft) &&
            ggml_backend_buft_get_alloc_size(buft, compact) + ggml_backend_buft_get_alloc_size(buft, map) > dev_free) {
        throw std::runtime_error("insufficient device memory for compact MTP vocabulary");
    }
    buf_draft_vocab.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_draft_vocab.get(), buft));
    if (!buf_draft_vocab) {
        throw std::runtime_error("cannot allocate compact MTP vocabulary");
    }
    ggml_backend_buffer_set_usage(buf_draft_vocab.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(map, ids.data(), 0, ids.size()*sizeof(ids[0]));
    const auto reg = ggml_backend_dev_backend_reg(model.dev_output());
    if (reg == nullptr) {
        throw std::runtime_error("compact MTP vocabulary requires a backend registry on the output device");
    }
    using extract_fn = bool (*)(const ggml_tensor *, ggml_tensor *, const ggml_tensor *);
    auto extract = reinterpret_cast<extract_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_q8_extract_rows"));
    if (cparams.ctx_other) { cparams.ctx_other->synchronize(); }
    bool packed = extract && extract(w, compact, map);
    if (!packed) {
    std::vector<uint8_t> staging(std::max<size_t>(row, 4*1024*1024));

    for (size_t first = 0; first < ids.size();) {
        size_t end = first + 1;
        while (end < ids.size() && end - first < staging.size()/row && ids[end] == ids[end - 1] + 1) {
            ++end;
        }
        const size_t bytes = (end - first)*row;
        ggml_backend_tensor_get(w, staging.data(), ids[first]*row, bytes);
        ggml_backend_tensor_set(compact, staging.data(), first*row, bytes);
        first = end;
    }
    }

    LLAMA_LOG_INFO("%s: compact Q8 source repacked=%d alignment_added=%zu\n", __func__, (int)packed, ids.size()-initial);
    cparams.draft_vocab_head = compact;
    cparams.draft_vocab_ids = map;
    LLAMA_LOG_INFO("%s: mode=%s rows=%zu/%d head_bytes=%zu buffer=%s\n", __func__, mode.c_str(),
        ids.size(), vocab.n_tokens(), ggml_nbytes(compact), ggml_backend_buft_name(buft));
}

void llama_context::sched_reserve() {
    if (!sched_need_reserve) {
        return;
    }

    sched_need_reserve = false;

    LLAMA_LOG_INFO("%s: reserving ...\n", __func__);

    synchronize();

    const int64_t t_start_us = ggml_time_us();

    const uint32_t n_seqs = cparams.n_seq_max;
    const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

    const bool dflash_draft = is_dflash_draft(model, cparams);

    const uint32_t n_tokens_pp = dflash_draft ? model.hparams.dflash_block_size*n_seqs
            : (model.full_point ? std::min(n_tokens, model.full_point) : n_tokens);

    const size_t max_nodes = this->graph_max_nodes(n_tokens);

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

    for (auto & res : gf_res_prev) {
        res.reset();
    }

    gf_res_pipe.clear();
    gf_res_reserve.reset(new llm_graph_result(max_nodes));
    gf_res_prev_active.fill(nullptr);

    const bool double_buffer_inputs = cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP;

    sched_new(max_nodes, cparams.pipeline_parallel || double_buffer_inputs);
    ggml_backend_sched_set_async_inputs(sched.get(), true);
    if ((double_buffer_inputs && !cparams.pipeline_parallel && model.arch == LLM_ARCH_QWEN4EXP &&
            model.n_devices() == 1)) {

        const uint32_t chunks = 1 + (cparams.n_batch - 1) / cparams.n_ubatch;
        ggml_backend_sched_set_upload_slots(sched.get(), int(std::min(64u, std::max(8u, 8u * chunks))));
    }

    if (cparams.pipeline_parallel) {
        ggml_backend_sched_set_n_stages(sched.get(), count_layer_devices(model, cparams));
        gf_res_pipe.resize(ggml_backend_sched_get_n_stages(sched.get()));
    }

    const bool domain_tail = (model.domain_pipeline && model.arch == LLM_ARCH_QWEN4EXP &&
            cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP && cparams.embeddings_nextn &&
            cparams.n_seq_max == 1);
    if (dflash_draft || domain_tail) {
        sched_slot0.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes, false, cparams.op_offload));
        ggml_backend_sched_set_copy_callback(sched_slot0.get(), sched_copy_experts, this);
        ggml_backend_sched_set_async_inputs(sched_slot0.get(), true);
    } else {
        sched_slot0.reset();
    }

    if (!dflash_draft) {
        sched_dec.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes, false, cparams.op_offload));
        ggml_backend_sched_set_copy_callback(sched_dec.get(), sched_copy_experts, this);
        ggml_backend_sched_set_async_inputs(sched_dec.get(), true);

        if (ev_inputs_dec != nullptr) {
            ggml_backend_sched_set_inputs_event(sched_dec.get(), backend_draft_ring, ev_inputs_dec);
        }
    } else {
        sched_dec.reset();
    }

    if (memory) {
        memory->set_kq_range_allowed(model.kq_range_mask_supported() && cparams.flash_attn && cparams.causal_attn &&
                model.hparams.f_max_alibi_bias == 0.0f);
    }

    llama_memory_context_ptr mctx;
    if (memory) {
        LLAMA_LOG_DEBUG("%s: reserving full memory module\n", __func__);
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // avoid reserving graphs with zero outputs - assume one output per sequence
    const int n_outputs = n_seqs;

    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", __func__, n_tokens, n_seqs, n_outputs);

    resolve_fused_ops(mctx.get(), n_seqs);

    // reserve worst-case graph
    int n_splits_pp        = -1;
    int n_nodes_pp         = -1;
    int n_inputs_pp        = -1;
    int n_input_tensors_pp = -1;

    int n_splits_tg        = -1;
    int n_nodes_tg         = -1;
    int n_inputs_tg        = -1;
    int n_input_tensors_tg = -1;

    const bool mtp_pp_kv_only = cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
            model.arch == LLM_ARCH_QWEN4EXP && model.hparams.n_layer_nextn == 1 &&
            n_tokens_pp > n_seqs && cparams.n_outputs_max <= n_seqs;
    const uint32_t n_outputs_pp = mtp_pp_kv_only ? 0u : std::min(n_tokens_pp, cparams.n_outputs_max);

    // reserve pp (prompt processing) graph first so that buffers are only allocated once
    {

        reserve_arm(true);
        auto * gf = graph_reserve(n_tokens_pp, n_seqs, n_outputs_pp, mctx.get(),
                model.hparams.no_alloc, model.hparams.no_alloc ? backend_buf_exp_size.data() : nullptr);
        reserve_arm(false);
        if (!gf) {
            throw std::runtime_error("failed to allocate compute pp buffers");
        }

        n_splits_pp        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_pp         = ggml_graph_n_nodes(gf);
        n_inputs_pp        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_pp = this->n_input_tensors;

        graph_has_logits = get_gf_res_reserve()->get_logits() != nullptr;

        comm_ne_allreduce      = (int64_t) model.hparams.n_embd * n_tokens_pp;
        comm_ne_reduce_scatter = 0;
        for (int i = 0; i < n_nodes_pp; ++i) {
            const ggml_tensor * node = ggml_graph_node(gf, i);
            if (node->op == GGML_OP_SEQ_SCATTER) {
                comm_ne_reduce_scatter = std::max(comm_ne_reduce_scatter, ggml_nelements(node->src[0]));
            }
        }
    }

    // reserve with tg (token generation) graph to get the number of splits and nodes
    if (cparams.training) {
        // no tg graph for training
        n_splits_tg = n_splits_pp;
        n_nodes_tg  = n_nodes_pp;
    } else {
        std::vector<size_t> sizes_tg;
        if (model.hparams.no_alloc && mtp_pp_kv_only) {
            sizes_tg.assign(backend_ptrs.size(), 0);
        }
        auto * gf = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), model.hparams.no_alloc,
                sizes_tg.empty() ? nullptr : sizes_tg.data());
        if (!gf) {
            throw std::runtime_error("failed to allocate compute tg buffers");
        }
        for (size_t i = 0; i < sizes_tg.size(); ++i) {
            backend_buf_exp_size[i] = std::max(backend_buf_exp_size[i], sizes_tg[i]);
        }
        if (mtp_pp_kv_only) {
            graph_has_logits = graph_has_logits || get_gf_res_reserve()->get_logits() != nullptr;
        }

        n_splits_tg        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_tg         = ggml_graph_n_nodes(gf);
        n_inputs_tg        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_tg = this->n_input_tensors;
    }

    if (dflash_draft) {

        std::vector<size_t> sizes_inject;
        if (model.hparams.no_alloc) {
            sizes_inject.assign(backend_ptrs.size(), 0);
        }

        auto * gf = graph_reserve(n_tokens, 1, 1, mctx.get(), model.hparams.no_alloc,
                model.hparams.no_alloc ? sizes_inject.data() : nullptr, model.hparams.n_embd_inp_enc());
        if (!gf) {
            throw std::runtime_error("failed to allocate compute inject buffers");
        }

        for (size_t i = 0; i < sizes_inject.size(); ++i) {
            backend_buf_decode_size[i] += sizes_inject[i];
        }
    }

    if (model.arch == LLM_ARCH_QWEN4EXP && cparams.n_seq_max == 1 && cparams.n_rs_seq == 15 && cparams.n_ubatch >= 16) {
        std::vector<size_t> sizes;
        if (model.hparams.no_alloc) {
            sizes.resize(backend_ptrs.size());
        }
        if (!graph_reserve(16, 1, std::min<uint32_t>(16, cparams.n_outputs_max), mctx.get(),
                model.hparams.no_alloc, model.hparams.no_alloc ? sizes.data() : nullptr)) {
            throw std::runtime_error("failed to allocate wide verification compute buffers");
        }
        for (size_t i = 0; i < sizes.size(); ++i) {
            backend_buf_exp_size[i] = std::max(backend_buf_exp_size[i], sizes[i]);
        }
    }

    // reserve again with pp graph to avoid ggml-alloc reallocations during inference
    {
        // TODO: the worst case graph is not always reached for `n_seqs > 1`
        //       need to implement a more robust mechanism that tries a few different inputs and analyzes the results
        ggml_cgraph * gf = nullptr;
        switch (model.arch) {
            case LLM_ARCH_KIMI_LINEAR:
            case LLM_ARCH_MINIMAX_01:
                // [TAG_RESERVE_DIAG_DECAY]
                // the `inp_diag_decay` tensor size scales with `n_seq_tokens^2` which
                // makes `n_seqs == 1` use more memory for the compute graph compared to `n_seqs > 1`
                gf = graph_reserve(n_tokens_pp, 1,      n_outputs_pp, mctx.get(), model.hparams.no_alloc);
                break;
            default:
                gf = graph_reserve(n_tokens_pp, n_seqs, n_outputs_pp, mctx.get(), model.hparams.no_alloc);
        };

        if (!gf) {
            throw std::runtime_error("failed to allocate compute pp buffers");
        }
    }

    if (domain_tail) {
        std::vector<size_t> sizes(backend_ptrs.size(), 0);
        if (!graph_reserve(n_dec_max, 1, 1, mctx.get(), model.hparams.no_alloc,
                    model.hparams.no_alloc ? sizes.data() : nullptr, 0, sched_slot0.get())) {
            throw std::runtime_error("failed to reserve device set tail scheduler");
        }
        if (model.hparams.no_alloc) {
            for (size_t i = 0; i < sizes.size(); ++i) { backend_buf_decode_size[i] += sizes[i]; }
        }
    }
    if (sched_dec) {
        std::vector<size_t> sizes_dec;
        if (model.hparams.no_alloc) {
            sizes_dec.assign(backend_ptrs.size(), 0);
        }

        auto * gf = graph_reserve(n_dec_max, 1, n_dec_max, mctx.get(), model.hparams.no_alloc,
                model.hparams.no_alloc ? sizes_dec.data() : nullptr, 0, sched_dec.get());
        if (!gf) {
            throw std::runtime_error("failed to allocate compute decode buffers");
        }

        for (size_t i = 0; i < sizes_dec.size(); ++i) {
            backend_buf_decode_size[i] += sizes_dec[i];
        }
    }

    for (size_t k = 0; k < sched_dec_buckets.size(); ++k) {
        auto & bucket = sched_dec_buckets[k];
        const uint32_t rows = decode_bucket_rows[k];
        bucket.reset();

        if (!sched_dec || !model.domain_pipeline || cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP ||
                cparams.n_rs_seq == 0 || rows > n_dec_max) continue;
        bucket.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), this->graph_max_nodes(cparams.n_ubatch), false, cparams.op_offload));
        ggml_backend_sched_set_copy_callback(bucket.get(), sched_copy_experts, this);
        ggml_backend_sched_set_async_inputs(bucket.get(), true);
        std::vector<size_t> sizes(backend_ptrs.size());
        if (!graph_reserve(rows, 1, rows, mctx.get(), model.hparams.no_alloc,
                model.hparams.no_alloc ? sizes.data() : nullptr, 0, bucket.get())) {
            throw std::runtime_error("failed to reserve decode bucket");
        }
        if (model.hparams.no_alloc) {
            for (size_t i = 0; i < sizes.size(); ++i) backend_buf_decode_size[i] += sizes[i];
        }
    }

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_t             backend = backend_ptrs[i];
        ggml_backend_buffer_type_t buft    = backend_buft[i];
        if (!model.hparams.no_alloc) {
            backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            backend_buf_decode_size[i] = 0;
            if (sched_slot0) {
                backend_buf_decode_size[i] += ggml_backend_sched_get_buffer_size(sched_slot0.get(), backend);
            }
            if (sched_dec) {
                backend_buf_decode_size[i] += ggml_backend_sched_get_buffer_size(sched_dec.get(), backend) + decode_bucket_bytes(backend);
            }
        }
        if (backend_buf_exp_size[i] > 1) {
            LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB (prefill %.2f + decode %.2f)\n", __func__,
                    ggml_backend_buft_name(buft),
                    (backend_buf_exp_size[i] + backend_buf_decode_size[i]) / 1024.0 / 1024.0,
                    backend_buf_exp_size[i] / 1024.0 / 1024.0,
                    backend_buf_decode_size[i] / 1024.0 / 1024.0);
        }
    }

    {
        const bool diff = n_nodes_pp != n_nodes_tg || n_splits_pp != n_splits_tg ||
                          n_inputs_pp != n_inputs_tg || n_input_tensors_pp != n_input_tensors_tg;

        const auto val = [diff](int v_pp, int v_tg) -> std::string {
            return diff ? format("%d / %d", v_pp, v_tg) : format("%d", v_pp);
        };

        LLAMA_LOG_INFO("%s: graph%s: nodes = %s, splits = %s, input objects = %s, input tensors = %s\n",
                __func__,
                diff ? format(" (pp bs=%d, tg bs=%d)", n_tokens_pp, n_seqs).c_str() : "",
                val(n_nodes_pp, n_nodes_tg).c_str(),
                val(n_splits_pp, n_splits_tg).c_str(),
                val(n_inputs_pp, n_inputs_tg).c_str(),
                val(n_input_tensors_pp, n_input_tensors_tg).c_str());
    }

    const int64_t t_end_us = ggml_time_us();

    {
        std::string dec_info = "disabled";
        if (sched_dec) {
            dec_info = "enabled";
            for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                dec_info += format(" %s=%.2f MiB", ggml_backend_buft_name(backend_buft[i]),
                        ggml_backend_sched_get_buffer_size(sched_dec.get(), backend_ptrs[i]) / 1024.0 / 1024.0);
            }
            LLAMA_LOG_INFO("%s: decode scheduler for up to %u tokens\n", __func__, n_dec_max);
        }
        LLAMA_LOG_INFO("%s: decode scheduler %s\n", __func__, dec_info.c_str());
    }

    LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (t_end_us - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));
}

void llama_context::pipeline_drain() {
    if (!sched) {
        return;
    }

    ggml_backend_sched_pipeline_advance(sched.get());
}

bool llama_context::synchronize_ubatch(int64_t ubatch_id) {
    if (!sched || pipeline_ubatch_last < 0) {
        return false;
    }

    if (ubatch_id < 0) {
        ubatch_id = pipeline_ubatch_last;
    } else if (ubatch_id > pipeline_ubatch_last) {
        return false;
    }

    ggml_backend_sched_pipeline_wait(sched.get(), ubatch_id);

    return true;
}

void llama_context::synchronize() {
    if (!sched) {
        return;
    }

    pipeline_drain();

    ggml_backend_sched_synchronize(sched.get());
    if (sched_slot0 && ggml_backend_sched_get_n_copies(sched_slot0.get()) > 1) {
        ggml_backend_sched_synchronize(sched_slot0.get());
    }
    if (sched_dec && ggml_backend_sched_get_n_copies(sched_dec.get()) > 1) {
        ggml_backend_sched_synchronize(sched_dec.get());
    }

    outputs_ready = true;

    perf_eval_update();
}

void llama_context::synchronize_outputs() {
    if (!sched) {
        return;
    }

    GGML_ASSERT((ev_outputs_recorded || ev_outputs_backend == nullptr || ev_outputs == nullptr) &&
            "synchronize_outputs() needs a preceding non-pipelined decode");

    if (ev_outputs_recorded) {
        ggml_backend_event_synchronize(ev_outputs);
    }

    outputs_ready = true;

    perf_eval_update();
}

void llama_context::wait_outputs() {
    if (!outputs_ready) {
        synchronize();
    }
}

void llama_context::perf_eval_update() {
    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (n_queued_tokens == 1) {
        if (!cparams.no_perf) {
            t_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_eval++;
    } else if (n_queued_tokens > 1) {
        if (!cparams.no_perf) {
            t_p_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_p_eval += n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (n_queued_tokens > 0 && !has_evaluated_once) {
        t_load_us = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }

    n_queued_tokens = 0;
    t_compute_start_us = 0;
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

ggml_backend_sched_t llama_context::get_sched() const {
    return sched.get();
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

bool llama_context::memory_update(bool optimize) {
    if (!memory) {
        return false;
    }

    {
        const auto mctx = memory->init_update(this, optimize);
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {

                    ggml_backend_sched_pipeline_advance(sched.get());
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    // no updates need to be performed
                    return false;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return false;
                }
        }

        // reset the previous graph results to make sure that they won't be reused
        // TODO: make mctx->apply() report if a graph reserve is needed, then reset graph results only if the memory module reset the scheduler
        for (auto & res : gf_res_prev) {
            if (res) {
                res->reset();
            }
        }

        for (auto & res : gf_res_pipe) {
            if (res) {
                res->reset();
            }
        }
        gf_res_prev_active.fill(nullptr);

        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
        }
    }

    // if the memory module did any computation, we have to reserve a new worst-case graph
    {
        const auto mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory context");
        }

        const uint32_t n_seqs = cparams.n_seq_max;
        const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

        const bool dflash_draft = is_dflash_draft(model, cparams);

        const uint32_t n_tokens_pp = dflash_draft ? model.hparams.dflash_block_size*n_seqs
                : (model.full_point ? std::min(n_tokens, model.full_point) : n_tokens);

        const uint32_t n_outputs_max = std::min(n_tokens_pp, cparams.n_outputs_max);

        auto * gf = graph_reserve(n_tokens_pp, n_seqs, n_outputs_max, mctx.get());
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
        }

        if (dflash_draft) {
            gf = graph_reserve(n_tokens, 1, 1, mctx.get(), false, nullptr, model.hparams.n_embd_inp_enc());
            if (!gf) {
                LLAMA_LOG_ERROR("%s: failed to reserve inject graph after the memory update\n", __func__);
            }
        }
    }

    return true;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

float * llama_context::get_logits() {
    output_reorder();

    return logits.data;
}

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j = -1;

    // support negative indices (last output row)
    if (i < 0) {
        j = n_outputs + i;
        if (j < 0) {
            throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
        }
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        // use output_ids to translate the batch token index into a row number
        // that holds this token's data.
        j = output_ids[i];
    }

    if (j < 0) {
        // the batch token was not configured to output anything
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

float * llama_context::get_logits_ith(int32_t i) {
    output_reorder();

    try {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }
        if (!logits_full) {
            throw std::runtime_error("only the top-k logits of this batch are available");
        }

        const int64_t j = output_resolve_row(i);
        return logits.data + j*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

void llama_context::set_logits_topk(int32_t k) {
    const int64_t n_vocab = model.vocab.n_tokens();

    k = (int32_t) std::min<int64_t>(std::max<int32_t>(k, 0), n_vocab);

    if (k > 0) {
        int32_t k_graph = 64;
        while (k_graph < k) {
            k_graph *= 2;
        }
        k = (int32_t) std::min<int64_t>(k_graph, n_vocab);
    }

    int32_t n_shards  = 1;
    int32_t shard_max = (int32_t) n_vocab;
    int32_t shard_off[LLAMA_MAX_DEVICES] = {0};

    const llama_model & model_head = (model.output == nullptr && cparams.model_tgt != nullptr) ? *cparams.model_tgt : model;
    if (k > 0 && (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR || model.domain_pipeline) && model_head.output != nullptr) {

        int group_index = -1;
        if (model.domain_pipeline) {
            ggml_backend_dev_t out_dev = model_head.dev_output();
            group_index = out_dev != nullptr && ggml_backend_dev_is_meta(out_dev) ? ggml_backend_meta_dev_domain(out_dev) : -1;
        }
        const ggml_backend_meta_split_state ss = group_index >= 0
            ? llama_model_tensor_split_state_domain(&model_head, model_head.output, group_index)
            : llama_meta_device_get_split_state(model_head.output,
                const_cast<llama_meta_device_get_split_state_userdata *>(&model_head.get_split_state_ud));
        const size_t n_devs = group_index >= 0 ? ggml_backend_meta_dev_n_devs(model_head.dev_output())
                                          : model_head.get_split_state_ud.n_devices;

        bool split = ss.axis == GGML_BACKEND_SPLIT_AXIS_1 && ss.n_segments == 1 && ss.nr[0] == 1 &&
            !ss.has_off && n_devs > 1;
        int64_t off    = 0;
        int64_t ne_max = 0;
        for (size_t j = 0; j < n_devs; ++j) {
            split = split && ss.ne[j] >= k;
            shard_off[j] = (int32_t) off;
            off    += ss.ne[j];
            ne_max  = std::max(ne_max, ss.ne[j]);
        }

        if (split && off == n_vocab) {
            n_shards  = (int32_t) n_devs;
            shard_max = (int32_t) ne_max;
        }
    }

    if (k == 0) {

        cparams.logits_topk_active = false;
        return;
    }

    cparams.logits_topk_active = true;

    if (k <= cparams.logits_topk && n_shards == cparams.logits_topk_shards) {
        return;
    }

    LLAMA_LOG_DEBUG("%s: k = %d, n_shards = %d, shard_max = %d\n", __func__, k, n_shards, shard_max);

    cparams.logits_topk           = k;
    cparams.logits_topk_shards    = n_shards;
    cparams.logits_topk_shard_max = shard_max;
    std::copy(shard_off, shard_off + LLAMA_MAX_DEVICES, cparams.logits_topk_shard_off);

    sched_need_reserve = true;
}

void llama_context::set_logits_topk_only(bool only) {

    if (cparams.draft_vocab_head && cparams.logits_topk_only != only) {
        sched_need_reserve = true;
    }
    cparams.logits_topk_only = only;
}

void llama_context::reserve_if_needed() {

    sched_reserve();
}

int32_t llama_context::get_logits_topk_ith(int32_t i, const llama_token ** ids, const float ** logits_out) {
    output_reorder();

    const int32_t k        = cparams.logits_topk;
    const int32_t n_shards = cparams.logits_topk_shards;
    if (k <= 0 || topk_logits.data == nullptr) {
        return 0;
    }

    try {
        const int64_t j = output_resolve_row(i);
        const int32_t n = k * n_shards;

        const int32_t * ids_row = topk_ids.data + j*n;
        topk_ids_row.resize(n);
        for (int32_t s = 0; s < n_shards; ++s) {
            for (int32_t c = 0; c < k; ++c) {
                topk_ids_row[s*k + c] = ids_row[s*k + c] + cparams.logits_topk_shard_off[s];
            }
        }

        *ids        = topk_ids_row.data();
        *logits_out = topk_logits.data + j*n;
        return n;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return 0;
#endif
    }
}

float * llama_context::get_embeddings() {
    output_reorder();

    return embd.data;
}

llama_token * llama_context::get_sampled_tokens()  const{
    return sampling.sampled.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
    output_reorder();

    try {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        const int64_t j = output_resolve_row(i);
        const uint32_t n_embd_out = model.hparams.n_embd_out();
        return embd.data + j*n_embd_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
    auto it = embd_seq.find(seq_id);
    if (it == embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

float * llama_context::get_embeddings_nextn() {
    output_reorder();

    return embd_nextn.data;
}

float * llama_context::get_embeddings_nextn_ith(int32_t i) {
    output_reorder();

    try {
        if (embd_nextn.data == nullptr) {
            throw std::runtime_error("no nextn embeddings");
        }

        const uint32_t n_embd = model.hparams.n_embd_out();

        if (!cparams.embeddings_nextn_masked) {
            // unmasked: nextn rows are stored densely, indexed by raw token position.
            if (i < 0 || (size_t)(i + 1) * n_embd > embd_nextn.size) {
                throw std::runtime_error(format("out of range [0, %zu)", embd_nextn.size / n_embd));
            }
            return embd_nextn.data + (size_t) i * n_embd;
        }

        const int64_t j = output_resolve_row(i);
        return embd_nextn.data + j*n_embd;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid nextn embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_layer_inp(uint32_t lid) {
    if (t_layer_inp_sink != nullptr) {
        GGML_ABORT("layer inputs are in the device sink, use llama_layer_inp_sink_get");
    }

    output_reorder();

    GGML_ASSERT(lid < embd_layer_inp.size() && embd_layer_inp[lid].has_data());

    return embd_layer_inp[lid].data;
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
    output_reorder();

    if (!sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled token id %d, reason: %s\n", __func__, idx, err.what());
        return LLAMA_TOKEN_NULL;
    }
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size() || sampling.probs_count[row] == 0) {
            return nullptr;
        }
        return sampling.probs.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return nullptr;
        }
        return sampling.logits.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    try {
        const int64_t row = output_resolve_row(idx);
        if (sampling.candidates.has_data() &&
            (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            return sampling.candidates.data + row*model.vocab.n_tokens();
        }
    } catch (const std::exception & err) {
        // fallback to full vocab list
        GGML_UNUSED(err);
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    output_reorder();

    if (!sampling.candidates.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.candidates_count.size()) {
            return 0;
        }
        return sampling.candidates_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled candidates count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_logits_count(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return model.vocab.n_tokens();
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size()) {
            return 0;
        }
        return sampling.logits_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size()) {
            return 0;
        }
        return sampling.probs_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

void llama_context::attach_threadpool(
           ggml_threadpool_t threadpool,
           ggml_threadpool_t threadpool_batch) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool;
    this->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = nullptr;
    this->threadpool_batch = nullptr;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

void llama_context::set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback;
    this->abort_callback_data = abort_callback_data;

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        if (reg) {
            auto * set_abort_callback_fn = (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
            if (set_abort_callback_fn) {
                set_abort_callback_fn(backend.get(), this->abort_callback, this->abort_callback_data);
            }
        }
    }
}

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // a pooled context computes the logits only without embeddings, so the toggle changes the graph shape
    if (cparams.embeddings != value && cparams.pooling_type != LLAMA_POOLING_TYPE_NONE) {
        sched_need_reserve = true;
    }

    cparams.embeddings = value;
}

void llama_context::set_embeddings_nextn(bool value, bool masked) {
    LLAMA_LOG_DEBUG("%s: value = %d, masked = %d\n", __func__, value, masked);

    if (cparams.embeddings_nextn != value || cparams.embeddings_nextn_masked != masked) {
        // these flags change the graph shape
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn        = value;
    cparams.embeddings_nextn_masked = masked;

    sched_need_reserve = true;

    LLAMA_LOG_MTP("%s: ctx=%s value=%d masked=%d -> sched_need_reserve\n",
            __func__, cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP ? "dft" : "tgt", (int) value, (int) masked);
}

void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %d, enable = %d\n", __func__, lid, enable);

    GGML_ASSERT(lid <= model.hparams.n_layer());

    cparams.embeddings_layer_inp[lid] = enable;

    // note: without this reserve, the draft acceptance drops to zero. not sure why - this is unexpected
    sched_need_reserve = true;
}

bool llama_context::enable_layer_inp_sink(const std::vector<uint32_t> & lids) {
    if (t_layer_inp_sink != nullptr) {
        return layer_inp_sink_layers == lids;
    }

    if (lids.empty() || backends.empty()) {
        return false;
    }

    const int64_t n_embd = model.hparams.n_embd;

    const ggml_init_params params = {
        /*.mem_size   =*/ 2*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_sink.reset(ggml_init(params));

    ggml_tensor * sink = ggml_new_tensor_2d(ctx_sink.get(), GGML_TYPE_F32, n_embd * (int64_t) lids.size(), cparams.n_batch);
    ggml_set_name(sink, "embd_layer_inp_sink");

    auto buft = ggml_backend_get_default_buffer_type(backends[0].get());
    if (model.hparams.no_alloc) {
        buf_sink.reset(ggml_backend_buft_alloc_buffer(buft, 0));
        sink->buffer = buf_sink.get();
    } else {
        buf_sink.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_sink.get(), buft));
    }
    if (!buf_sink) {
        LLAMA_LOG_WARN("%s: failed to allocate the layer input sink\n", __func__);
        ctx_sink.reset();
        return false;
    }

    t_layer_inp_sink      = sink;
    layer_inp_sink_layers = lids;

    sched_need_reserve = true;

    return true;
}

bool llama_context::link_embd(llama_context * ctx_dft) {
    if (t_layer_inp_sink == nullptr || ctx_dft == nullptr || ctx_dft == this) {
        return false;
    }

    if (backends.empty() || ctx_dft->backends.empty()) {
        return false;
    }

    if (embd_link || ctx_dft->embd_link) {

        return embd_link != nullptr && embd_link == ctx_dft->embd_link;
    }

    if (!llm_devices_compatible(backends[0].get(), ctx_dft->backends[0].get())) {
        LLAMA_LOG_WARN("%s: target and draft devices are not compatible for the device feature path\n", __func__);
        return false;
    }

    if ((int64_t) ctx_dft->model.hparams.n_embd_inp_enc() != t_layer_inp_sink->ne[0]) {
        LLAMA_LOG_WARN("%s: draft input width does not match the target sink\n", __func__);
        return false;
    }

    ggml_backend_event_t ev_tgt_done  = ggml_backend_event_new(ggml_backend_get_device(backends[0].get()));
    ggml_backend_event_t ev_copy_done = ggml_backend_event_new(ggml_backend_get_device(ctx_dft->backends[0].get()));
    if (ev_tgt_done == nullptr || ev_copy_done == nullptr) {
        ggml_backend_event_free(ev_tgt_done);
        ggml_backend_event_free(ev_copy_done);
        return false;
    }

    {
        const ggml_init_params params = {
            /*.mem_size   =*/ 2*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ctx_dft->ctx_embd_src.reset(ggml_init(params));

        ggml_tensor * sink = ggml_new_tensor_2d(ctx_dft->ctx_embd_src.get(), GGML_TYPE_F32,
                ctx_dft->model.hparams.n_embd_inp_enc(), ctx_dft->cparams.n_ubatch);
        ggml_set_name(sink, "embd_src_sink");

        ctx_dft->buf_embd_src.reset(ggml_backend_alloc_ctx_tensors_from_buft(
                ctx_dft->ctx_embd_src.get(), ggml_backend_get_default_buffer_type(ctx_dft->backends[0].get())));
        if (!ctx_dft->buf_embd_src) {
            LLAMA_LOG_WARN("%s: failed to allocate the draft scratch sink\n", __func__);
            ctx_dft->ctx_embd_src.reset();
            ggml_backend_event_free(ev_tgt_done);
            ggml_backend_event_free(ev_copy_done);
            return false;
        }

        ctx_dft->t_embd_src_sink = sink;
    }

    auto link = std::make_shared<llama_embd_link>();
    link->ev_tgt_done      = ev_tgt_done;
    link->ev_copy_done     = ev_copy_done;
    link->t_layer_inp_sink = t_layer_inp_sink;
    link->t_embd_src_sink  = ctx_dft->t_embd_src_sink;

    embd_link          = link;
    ctx_dft->embd_link = link;

    ctx_dft->embd_src_enable = false;

    ctx_dft->sched_need_reserve = true;

    return true;
}

void llama_context::set_embd_source(bool enable, int32_t token_offset) {
    if (!embd_link || t_embd_src_sink == nullptr) {
        return;
    }

    if (embd_src_enable != enable) {
        embd_src_enable = enable;

        sched_need_reserve = true;
    }

    embd_src_offset = token_offset;
}

bool llama_context::layer_inp_sink_get(size_t token_offset, size_t n_tokens, float * dst) {
    if (t_layer_inp_sink == nullptr || dst == nullptr) {
        return false;
    }

    const size_t row = (size_t) t_layer_inp_sink->ne[0];
    GGML_ASSERT(row == (size_t) model.hparams.n_embd * layer_inp_sink_layers.size());

    if (token_offset + n_tokens > (size_t) t_layer_inp_sink->ne[1]) {
        return false;
    }

    synchronize();
    ggml_backend_tensor_get(t_layer_inp_sink, dst, token_offset*row*sizeof(float), n_tokens*row*sizeof(float));

    return true;
}

int32_t llama_context::layer_inp_sink_col(llama_seq_id seq_id, llama_pos pos) const {
    if (t_layer_inp_sink == nullptr || cparams.n_seq_max == 1) {
        return -1;
    }

    const auto it = sink_cols_by_seq.find(seq_id);
    if (it == sink_cols_by_seq.end()) {
        return -1;
    }

    const auto & cols = it->second;

    const auto lo = std::lower_bound(cols.begin(), cols.end(), std::make_pair(pos, -1));
    if (lo == cols.end() || lo->first != pos) {
        return -1;
    }

    return lo->second;
}

bool llama_context::enable_h_nextn_sink(bool is_target, uint32_t n_h_rows) {
    if (t_h_sink != nullptr) {
        return h_sink_is_target == is_target;
    }

    if (backends.empty()) {
        return false;
    }

    if (!model.h_nextn_sink_ok) {
        LLAMA_LOG_ERROR("%s: this architecture does not read the nextn h from the device sink\n", __func__);
        return false;
    }

    const int64_t n_embd_out = model.hparams.n_embd_out();
    if (n_embd_out <= 0) {
        return false;
    }

    ggml_backend_dev_t dev = model.dev_output();
    if (dev == nullptr) {
        LLAMA_LOG_ERROR("%s: the model has no output device\n", __func__);
        return false;
    }

    const bool dev_meta = ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_META;

    ggml_backend_t backend_h = dev_meta && !model.domain_pipeline ? backends[0].get() : llm_backend_for_device(backends, dev);
    if (backend_h == nullptr) {
        LLAMA_LOG_ERROR("%s: the output device is not one of the context backends\n", __func__);
        return false;
    }

    if (!is_target) {
        t_h_sink         = nullptr;
        h_sink_is_target = false;
        backend_h_sink   = backend_h;
        h_sink_extra     = n_h_rows;
        return true;
    }

    ggml_backend_buffer_type_t buft = dev_meta ?
        ggml_backend_get_default_buffer_type(backend_h) : ggml_backend_dev_buffer_type(dev);

    const ggml_init_params params = {
        /*.mem_size   =*/ 2*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_h_sink.reset(ggml_init(params));

    ggml_tensor * sink = ggml_new_tensor_2d(ctx_h_sink.get(), GGML_TYPE_F32, n_embd_out, (int64_t) cparams.n_batch + n_h_rows);
    ggml_set_name(sink, "h_nextn_sink");

    buf_h_sink.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_h_sink.get(), buft));
    if (!buf_h_sink) {
        size_t free = 0;
        size_t total = 0;
        ggml_backend_dev_memory(dev, &free, &total);
        LLAMA_LOG_ERROR("%s: %s h sink allocation failed: need %.1f MiB, device has %.1f MiB free of %.1f MiB\n",
                __func__, is_target ? "target" : "draft",
                n_embd_out * ((int64_t) cparams.n_batch + n_h_rows) * sizeof(float) / 1024.0 / 1024.0,
                free / 1024.0 / 1024.0, total / 1024.0 / 1024.0);
        ctx_h_sink.reset();
        return false;
    }

    t_h_sink         = sink;
    h_sink_is_target = is_target;
    backend_h_sink   = backend_h;
    h_sink_extra     = n_h_rows;

    llama_clear_tensor_data(sink, 0, ggml_nbytes(sink));

    sched_need_reserve = true;

    return true;
}

bool llama_context::bind_mtp_prefill_mirror(llama_context & target) {
    if (embd_link || mtp_mirror_target || !target.embd_link || !target.h_sink_is_target ||
        !target.t_h_sink || !ggml_backend_is_meta(target.backend_h_sink) ||
        target.cparams.n_batch != cparams.n_batch || target.cparams.n_seq_max != cparams.n_seq_max) return false;
    ggml_backend_dev_t dev = model.dev_output();
    if (!dev || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_META) return false;
    ggml_backend_t backend_h = llm_backend_for_device(backends, dev);
    if (!backend_h || ggml_backend_is_meta(backend_h)) return false;
    auto meta_dev = ggml_backend_get_device(target.backend_h_sink);
    size_t local = SIZE_MAX;
    for (size_t i = 0; i < ggml_backend_meta_dev_n_devs(meta_dev); ++i) {
        if (ggml_backend_meta_dev_simple_dev(meta_dev, i) == dev) {
            local = i;
            break;
        }
    }
    if (local == SIZE_MAX) return false;
    ggml_tensor * part = ggml_next_column(target.t_h_sink, local);
    if (!part || !part->buffer || !part->data || part->view_src ||
        !ggml_are_same_shape(part, target.t_h_sink)) return false;

    t_h_sink = part;
    h_sink_is_target = true;
    backend_h_sink = backend_h;
    h_sink_extra = target.h_sink_extra;
    sched_need_reserve = true;
    mtp_mirror_target = &target;
    embd_link = target.embd_link;
    return true;
}

void llama_context::detach_h_nextn_mirror() {
    if (mtp_mirror_target && !buf_h_sink) {
        t_h_sink = nullptr;
        h_sink_is_target = false;
    }
    mtp_mirror_target = nullptr;
    embd_link.reset();
}

bool llama_context::saved_slot() {
    if (draft_ring_active || mtp_selected_sink >= 0 || mtp_defer_sink || !embd_link) return false;
    for (auto & slot : embd_link->h_pending) {
        slot.signal_dft_done();
        if (slot.tgt_submitted.valid()) slot.tgt_submitted.get();
        slot.spooled_rows.reset();
        slot.spooled_n_rows = 0;
    }
    for (const auto & pending : embd_link->h_submitted) {
        if (pending.valid()) pending.get();
    }
    synchronize();
    if (backend_h_sink) ggml_backend_synchronize(backend_h_sink);
    return true;
}

bool llama_context::link_h_nextn(llama_context * ctx_dft) {
    if (t_h_sink == nullptr || !h_sink_is_target || ctx_dft == nullptr || ctx_dft == this) {
        return false;
    }

    if (ctx_dft->h_sink_is_target || ctx_dft->backend_h_sink == nullptr) {
        return false;
    }

    if (backends.empty() || ctx_dft->backends.empty()) {
        return false;
    }

    if (embd_link || ctx_dft->embd_link) {
        if (embd_link == nullptr || embd_link != ctx_dft->embd_link) {
            return false;
        }
        if (embd_link->t_h_sink_tgt != nullptr) {
            return embd_link->t_h_sink_tgt == t_h_sink;
        }
    }

    const auto src_dev = ggml_backend_get_device(backend_h_sink);
    const auto dst_dev = ggml_backend_get_device(ctx_dft->backend_h_sink);

    bool ordered_mirror = ggml_backend_dev_is_meta(src_dev) && ggml_backend_dev_is_meta(dst_dev) &&
            ggml_backend_meta_dev_n_devs(src_dev) == ggml_backend_meta_dev_n_devs(dst_dev);
    if (ordered_mirror) {
        for (size_t r = 0; r < ggml_backend_meta_dev_n_devs(src_dev); ++r) {
            ordered_mirror &= ggml_backend_meta_dev_simple_dev(src_dev, r) == ggml_backend_meta_dev_simple_dev(dst_dev, r);
        }
    }
    if (!llm_devices_compatible(backend_h_sink, ctx_dft->backend_h_sink) && !ordered_mirror) {
        LLAMA_LOG_WARN("%s: target and draft h sinks are not on compatible devices\n", __func__);
        return false;
    }

    if ((int64_t) ctx_dft->model.hparams.n_embd_out() != t_h_sink->ne[0]) {
        LLAMA_LOG_WARN("%s: draft h width does not match the target sink\n", __func__);
        return false;
    }

    if (ctx_dft->h_sink_extra != h_sink_extra) {
        return false;
    }

    if (ctx_dft->cparams.n_batch != cparams.n_batch) {
        LLAMA_LOG_WARN("%s: draft and target batch sizes do not match\n", __func__);
        return false;
    }

    ggml_backend_event_t ev_h_tgt_done[2]  = { nullptr, nullptr };
    ggml_backend_event_t ev_h_read_done[2] = { nullptr, nullptr };
    for (int i = 0; i < 2; ++i) {
        ev_h_tgt_done[i]  = ggml_backend_event_new(ggml_backend_get_device(backend_h_sink));
        ev_h_read_done[i] = ggml_backend_event_new(ggml_backend_get_device(ctx_dft->backend_h_sink));
    }

    bool events_ok = true;
    for (int i = 0; i < 2; ++i) {
        events_ok = events_ok && ev_h_tgt_done[i] != nullptr && ev_h_read_done[i] != nullptr;
    }
    if (!events_ok) {
        for (int i = 0; i < 2; ++i) {
            ggml_backend_event_free(ev_h_tgt_done[i]);
            ggml_backend_event_free(ev_h_read_done[i]);
        }
        return false;
    }

    std::shared_ptr<llama_embd_link> link = embd_link;
    if (!link) {
        link = std::make_shared<llama_embd_link>();
    }
    for (int i = 0; i < 2; ++i) {
        link->ev_h_tgt_done[i]  = ev_h_tgt_done[i];
        link->ev_h_read_done[i] = ev_h_read_done[i];
    }
    link->t_h_sink_tgt      = t_h_sink;
    link->h_sink_group_last = 0;

    embd_link          = link;
    ctx_dft->embd_link = link;

    ctx_dft->t_h_sink       = t_h_sink;
    ctx_dft->h_sink_extra   = h_sink_extra;

    ctx_dft->h_src_enable = false;
    ctx_dft->sched_need_reserve = true;

    return true;
}

void llama_context::set_h_source(bool enable, const int32_t * cols, size_t n_cols) {
    if (!embd_link || embd_link->t_h_sink_tgt == nullptr || t_h_sink == nullptr || h_sink_is_target) {
        return;
    }

    const bool gather = enable && cols != nullptr && n_cols > 0;

    if (gather) {

        if (h_src_cols.capacity() < n_cols) {
            h_src_cols.reserve(std::max(n_cols, (size_t) cparams.n_batch));
        }
        h_src_cols.assign(cols, cols + n_cols);
    } else {
        h_src_cols.clear();
    }

    if (h_src_enable != gather) {
        h_src_enable = gather;

        sched_need_reserve = true;
    }
}

void llama_context::set_h_sink_offset(int32_t offset) {
    if (h_sink_is_target || t_h_sink == nullptr) {
        return;
    }

    if (h_sink_offset == offset) {
        return;
    }

    h_sink_offset = offset;
}

void llama_context::set_h_sink_write(bool write) {
    if (h_sink_is_target || t_h_sink == nullptr) {
        return;
    }

    if (h_sink_write == write) {
        return;
    }

    h_sink_write = write;
}

void llama_context::set_h_src_group(int32_t group) {
    if (h_sink_is_target || t_h_sink == nullptr) {
        return;
    }

    h_src_group = group;
}

void llama_context::set_h_sink_first_pos(llama_seq_id seq_id, llama_pos pos_first) {
    if (t_h_sink == nullptr || !h_sink_is_target || seq_id < 0) {
        return;
    }

    if ((size_t) seq_id >= h_sink_first_pos.size()) {
        h_sink_first_pos.resize((size_t) seq_id + 1, 0);
    }

    h_sink_first_pos[seq_id] = pos_first;
}

bool llama_context::h_sink_ubatch_skip(const llama_ubatch & ubatch) const {
    if (h_sink_first_pos.empty() || ubatch.pos == nullptr || ubatch.seq_id == nullptr || ubatch.n_seq_id == nullptr) {
        return false;
    }

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const llama_pos pos = ubatch.pos[i*ubatch.n_pos];
        for (int32_t s = 0; s < ubatch.n_seq_id[i]; ++s) {
            const llama_seq_id seq_id = ubatch.seq_id[i][s];
            if (seq_id < 0 || (size_t) seq_id >= h_sink_first_pos.size() || pos >= h_sink_first_pos[seq_id]) {
                return false;
            }
        }
    }

    return true;
}

int32_t llama_context::h_nextn_sink_group() const {
    if (!embd_link || embd_link->t_h_sink_tgt == nullptr) {
        return 0;
    }

    return mtp_read_group();
}

int32_t llama_context::mtp_read_group() const {
    return mtp_selected_sink >= 0 ? mtp_selected_sink : embd_link->h_sink_group_last;
}

void llama_context::mtp_wait_sink(int32_t group) {

    const uint64_t want_gen = mtp_selected_sink >= 0 ? mtp_selected_generation : embd_link->h_slot_generation[group];
    if (want_gen > 0) {
        auto & pslot = embd_link->h_pending[want_gen % llama_embd_link::k_pending_ring];
        if (pslot.generation == want_gen) {
            if (pslot.tgt_submitted.valid()) {
                pslot.tgt_submitted.get();
            }
            if (pslot.spooled_rows && !pslot.spooled_rows->empty()) {

                if (embd_link->h_generation > 0) {
                    auto & latest = embd_link->h_pending[embd_link->h_generation % llama_embd_link::k_pending_ring];
                    if (latest.generation == embd_link->h_generation && latest.tgt_submitted.valid()) {
                        latest.tgt_submitted.get();
                    }
                }
                ggml_backend_event_synchronize(embd_link->ev_h_read_done[group]);
                const size_t offset = pslot.spooled_row_offset * embd_link->t_h_sink_tgt->nb[1];
                const size_t nbytes = pslot.spooled_n_rows * embd_link->t_h_sink_tgt->nb[1];
                ggml_backend_tensor_set(embd_link->t_h_sink_tgt, pslot.spooled_rows->data(), offset, nbytes);
                pslot.spooled_rows.reset();
                pslot.spooled_n_rows = 0;
                ggml_backend_event_record(embd_link->ev_h_tgt_done[group], backend_h_sink);
            }
        }
    } else if (mtp_selected_sink < 0) {
        const auto & submitted = embd_link->h_submitted[group];
        if (submitted.valid()) {
            submitted.get();
        }
    }
    ggml_backend_event_wait(backend_h_sink, embd_link->ev_h_tgt_done[group]);

}

bool llama_context::enable_draft_ring(int32_t n_max, bool with_p) {
    if (t_draft_ring != nullptr) {

        return draft_ring_n_max >= n_max && draft_ring_ptop == with_p;
    }

    if (backends.empty() || n_max <= 0) {
        return false;
    }

    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP || !model.draft_ring_ok) {
        LLAMA_LOG_INFO("%s: this architecture keeps the draft token chain on the host\n", __func__);
        return false;
    }

    ggml_backend_dev_t dev = model.dev_output();
    if (dev == nullptr) {
        LLAMA_LOG_ERROR("%s: the model has no output device\n", __func__);
        return false;
    }
    const bool dev_meta = ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_META;
    ggml_backend_t backend_ring = dev_meta && !model.domain_pipeline ? backends[0].get() : llm_backend_for_device(backends, dev);
    if (backend_ring == nullptr) {
        LLAMA_LOG_ERROR("%s: the output device is not one of the context backends\n", __func__);
        return false;
    }
    ggml_backend_buffer_type_t buft = dev_meta ?
        ggml_backend_get_default_buffer_type(backend_ring) : ggml_backend_dev_buffer_type(dev);

    ggml_backend_buffer_type_t buft_host = ggml_backend_dev_host_buffer_type(dev);
    if (buft_host == nullptr) {
        buft_host = ggml_backend_cpu_buffer_type();
    }

    const int64_t n_seq = cparams.n_seq_max;

    const ggml_init_params params_dev = {
          2*ggml_tensor_overhead(),
          nullptr,
          true,
    };
    ctx_draft_ring.reset(ggml_init(params_dev));
    ggml_tensor * ring = ggml_new_tensor_1d(ctx_draft_ring.get(), GGML_TYPE_I32, n_seq);
    ggml_set_name(ring, "draft_ring");
    buf_draft_ring.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_draft_ring.get(), buft));
    if (!buf_draft_ring) {
        LLAMA_LOG_ERROR("%s: draft ring allocation failed\n", __func__);
        ctx_draft_ring.reset();
        return false;
    }

    const ggml_init_params params_host = {
          4*ggml_tensor_overhead(),
          nullptr,
          true,
    };
    ctx_draft_ring_host.reset(ggml_init(params_host));
    ggml_tensor * stage = ggml_new_tensor_1d(ctx_draft_ring_host.get(), GGML_TYPE_I32, n_seq);
    ggml_tensor * tok   = ggml_new_tensor_2d(ctx_draft_ring_host.get(), GGML_TYPE_I32, n_seq, n_max);
    ggml_tensor * p     = with_p ? ggml_new_tensor_2d(ctx_draft_ring_host.get(), GGML_TYPE_F32, n_seq, n_max) : nullptr;
    ggml_set_name(stage, "draft_ring_stage");
    ggml_set_name(tok,   "draft_ring_tok");
    if (p) {
        ggml_set_name(p, "draft_ring_p");
    }
    buf_draft_ring_host.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_draft_ring_host.get(), buft_host));
    if (!buf_draft_ring_host) {
        LLAMA_LOG_ERROR("%s: draft ring host buffers allocation failed\n", __func__);
        buf_draft_ring.reset();
        ctx_draft_ring.reset();
        ctx_draft_ring_host.reset();
        return false;
    }

    llama_clear_tensor_data(ring, 0, ggml_nbytes(ring));
    ggml_backend_buffer_clear(buf_draft_ring_host.get(), 0);

    t_draft_ring       = ring;
    t_draft_ring_stage = stage;
    t_draft_ring_tok   = tok;
    t_draft_ring_p     = p;
    backend_draft_ring = backend_ring;
    draft_ring_ptop    = with_p;
    draft_ring_n_max   = n_max;
    draft_ring_i       = 0;
    if (n_seq > 1) {
        draft_ring_steps.resize(n_seq);
    }

    ev_inputs_dec = ggml_backend_event_new(ggml_backend_get_device(backend_ring));
    if (ev_inputs_dec != nullptr && sched_dec) {
        ggml_backend_sched_set_inputs_event(sched_dec.get(), backend_draft_ring, ev_inputs_dec);
    }

    sched_need_reserve = true;

    LLAMA_LOG_INFO("%s: draft token ring enabled: n_seq_max = %" PRId64 ", n_max = %d, ptop = %d\n", __func__, n_seq, n_max, (int) with_p);

    return true;
}

void llama_context::draft_ring_begin(const llama_seq_id * seqs, const llama_token * ids, size_t n) {
    GGML_ASSERT(t_draft_ring != nullptr && "the draft ring is not enabled");
    GGML_ASSERT(ids != nullptr && n > 0 && n <= (size_t) cparams.n_seq_max);

    GGML_ASSERT(!draft_ring_active && seqs != nullptr);
    draft_ring_active = true;
    if (!draft_ring_steps.empty()) {
        wait_submitted(backend_draft_ring);
        auto * stage = static_cast<llama_token *>(t_draft_ring_stage->data);
        for (size_t i = 0; i < n; ++i) {
            const llama_seq_id seq = seqs[i];
            GGML_ASSERT(seq >= 0 && (size_t) seq < draft_ring_steps.size());
            draft_ring_steps[seq] = 0;
            stage[seq] = ids[i];
            ggml_backend_tensor_set_async(backend_draft_ring, t_draft_ring, stage + seq,
                    seq*sizeof(llama_token), sizeof(llama_token));
        }
        return;
    }
    memcpy(t_draft_ring_stage->data, ids, n*sizeof(llama_token));

    wait_submitted(backend_draft_ring);
    ggml_backend_tensor_set_async(backend_draft_ring, t_draft_ring, t_draft_ring_stage->data, 0, n*sizeof(llama_token));

    draft_ring_i = 0;
}

const llama_token * llama_context::draft_ring_tokens(int32_t step, llama_seq_id seq) const {
    GGML_ASSERT(t_draft_ring_tok != nullptr && step >= 0 && step < draft_ring_n_max);
    return (const llama_token *) t_draft_ring_tok->data + (size_t) step * cparams.n_seq_max + seq;
}

const float * llama_context::draft_ring_p(int32_t step, llama_seq_id seq) const {
    if (t_draft_ring_p == nullptr) {
        return nullptr;
    }
    GGML_ASSERT(step >= 0 && step < draft_ring_n_max);
    return (const float *) t_draft_ring_p->data + (size_t) step * cparams.n_seq_max + seq;
}

bool llama_context::h_nextn_sink_capture(const int32_t * src_cols, size_t n_cols) {

    if (h_sink_is_target || t_h_sink == nullptr || embd_link == nullptr || embd_link->t_h_sink_tgt == nullptr ||
            src_cols == nullptr || n_cols == 0) {
        return false;
    }

    const size_t n_batch = cparams.n_batch;
    if (2*n_batch + n_cols > (size_t) t_h_sink->ne[1]) {
        return false;
    }

    wait_submitted(backend_h_sink);

    const int32_t src_group = mtp_read_group();
    mtp_wait_sink(src_group);

    const ggml_init_params params = {
          (2*n_cols + 1)*ggml_tensor_overhead(),
          nullptr,
          true,
    };
    ggml_context_ptr ctx_view(ggml_init(params));

    const bool sink_meta = ggml_backend_buffer_is_meta(t_h_sink->buffer);
    const size_t col_bytes = (size_t) t_h_sink->nb[1];

    for (size_t i = 0; i < n_cols; ++i) {
        const int32_t src_col = src_cols[i];
        if (src_col < 0) {

            continue;
        }
        if ((size_t) src_col >= 2*n_batch) {

            return false;
        }

        const size_t src_offs = (size_t) src_col * col_bytes;
        const size_t dst_offs = (2*n_batch + i) * col_bytes;

        if (sink_meta) {
            ggml_backend_meta_copy_mirrored_async(backend_h_sink, t_h_sink, src_offs, t_h_sink, dst_offs, col_bytes);
            continue;
        }

        ggml_tensor * src = ggml_view_2d(ctx_view.get(), t_h_sink, t_h_sink->ne[0], 1,
                t_h_sink->nb[1], src_offs);
        ggml_tensor * dst = ggml_view_2d(ctx_view.get(), t_h_sink, t_h_sink->ne[0], 1,
                t_h_sink->nb[1], dst_offs);

        GGML_ASSERT(ggml_backend_view_init(src) == GGML_STATUS_SUCCESS);
        GGML_ASSERT(ggml_backend_view_init(dst) == GGML_STATUS_SUCCESS);

        ggml_backend_tensor_copy_async(backend_h_sink, backend_h_sink, src, dst);
    }

    ggml_backend_event_record(embd_link->ev_h_read_done[src_group], backend_h_sink);

    return true;
}

bool llama_context::h_nextn_sink_get(int32_t group, size_t token_offset, size_t n_tokens, float * dst) {
    if (t_h_sink == nullptr || !h_sink_is_target || dst == nullptr) {
        return false;
    }

    if (group != 0 && group != 1) {
        return false;
    }

    const size_t row = (size_t) t_h_sink->ne[0];
    GGML_ASSERT(row == (size_t) model.hparams.n_embd_out());

    const size_t batch = cparams.n_batch;
    if (token_offset > batch || n_tokens > batch - token_offset) {
        return false;
    }
    const size_t col0 = (size_t) group * batch + token_offset;
    const size_t rows = (size_t) t_h_sink->ne[1];
    if (col0 > rows || n_tokens > rows - col0) {
        return false;
    }

    synchronize();
    ggml_backend_tensor_get(t_h_sink, dst, col0*row*sizeof(float), n_tokens*row*sizeof(float));

    return true;
}

int32_t llama_context::h_nextn_sink_col(llama_seq_id seq_id, llama_pos pos) const {
    if (t_h_sink == nullptr || !h_sink_is_target || cparams.n_seq_max == 1) {
        return -1;
    }

    const auto it = h_sink_cols_by_seq.find(seq_id);
    if (it == h_sink_cols_by_seq.end()) {
        return -1;
    }

    const auto & cols = it->second;

    const auto lo = std::lower_bound(cols.begin(), cols.end(), std::make_pair(pos, -1));
    if (lo == cols.end() || lo->first != pos) {
        return -1;
    }

    return lo->second;
}

void llama_context::set_nextn_layer_offset(int32_t offset) {
    cparams.nextn_layer_offset = offset;
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.causal_attn == value) {
        return;
    }

    cparams.causal_attn = value;

    // no scheduler reserve needed because graph shapes must not depend on causal_attn, a flip only rebuilds the graph
    //sched_need_reserve = true;
}

bool llama_context::get_causal_attn() const {
    return cparams.causal_attn;
}

void llama_context::set_warmup(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.warmup == value) {
        return;
    }

    cparams.warmup = value;

    // warmups are usually with small batches, so no need to reserve
    //sched_need_reserve = true;
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    if (!sampler && sampling.samplers.count(seq_id) == 0) {
        return true;
    }

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    if (sampler && (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR || model.domain_pipeline)) {
        static bool warned = false;
        if (!warned) {
            LLAMA_LOG_WARN("%s: backend sampling not supported with tensor parallelism; using CPU\n", __func__);
            warned = true;
        }
        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }
        sampling.samplers.erase(seq_id);
        return false;
    }

    const bool can_offload =
        sampler &&
        sampler->iface->backend_init &&
        sampler->iface->backend_apply &&
        llama_sampler_chain_n(sampler) > 0;

    if (sampler && can_offload) {
        auto * buft = ggml_backend_dev_buffer_type(model.dev_output());

        sampler->iface->backend_init(sampler, buft, cparams.n_outputs_max_per_seq);

        sampling.samplers[seq_id] = sampler;

        sched_need_reserve = true;

        return true;
    }

    if (sampler && !can_offload) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__, llama_sampler_name(sampler), seq_id);

        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }

        sampling.samplers.erase(seq_id);

        return false;
    }

    sampling.samplers.erase(seq_id);

    sched_need_reserve = true;

    return true;
}

void llama_context::set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    if (adapters_lora_are_same(adapters, n_adapters, scales)) {
        return;
    }

    loras.reset(new llama_adapter_loras());

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] != 0.0f) {
            loras->insert({adapters[i], scales[i]});
        }
    }

    sched_need_reserve = true;
}

bool llama_context::adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    // Adapters with a zero scale are never added to `loras`, so also ignore them for the comparison.
    size_t n_non_zero = 0;

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] == 0.0f) {
            continue;
        }
        n_non_zero++;

        auto it = loras->find(adapters[i]);

        if (it == loras->end() || it->second != scales[i]) {
            return false;
        }
    }

    if (n_non_zero != loras->size()) {
        return false;
    }

    return true;
}

bool llama_context::set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d\n", __func__, il_start, il_end);

    bool res = cvec->apply(model, data, len, n_embd, il_start, il_end);

    sched_need_reserve = true;

    return res;
}

llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret, size_t token_offset,
        bool pipeline, int64_t ubatch_id) {
    if (mctx && !mctx->apply()) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }

    const int slot = gf_res_slot(ubatch);

    auto * sched_cur = sched_for_slot(slot);

    const bool prepare_first = bool(pipeline);
    const int stage = pipeline ? ggml_backend_sched_pipeline_next_stage(sched_cur) : -1;
    if (prepare_first && !gf_res_pipe_pending) {
        gf_res_pipe_pending.reset(new llm_graph_result(gf_res_reserve->get_max_nodes()));
    }
    auto * res = prepare_first ? gf_res_pipe_pending.get() :
        pipeline ? get_gf_res_pipe(stage) : get_gf_res_prev(slot);
    auto * gf  = res->get_gf();

    bool writes_h_sink = embd_link && embd_link->t_h_sink_tgt != nullptr && t_h_sink != nullptr && h_sink_is_target;
    const bool reads_h_sink  = embd_link && embd_link->t_h_sink_tgt != nullptr && h_src_enable && !h_sink_is_target;

    const bool h_sink_skip = writes_h_sink && h_sink_ubatch_skip(ubatch);

    int32_t sink_group = 0;

    if (writes_h_sink) {
        sink_group = pipeline ? h_sink_group : 0;

        h_sink_offset = sink_group * (int32_t) cparams.n_batch;
    }

    // the new graph parameters
    // in order to correctly reuse a graph, it's full topology has to be uniquely determined by these parameters
    auto gparams = graph_params(sched_cur, res, ubatch, mctx, gtype, token_offset);
    if (h_sink_skip) {

        if (bool((!pipeline || cparams.n_seq_max != 1 ||
                model.arch != LLM_ARCH_QWEN4EXP || ubatch.n_tokens != cparams.n_batch))) {
            gparams.h_sink_write = false;
        }
    }

    const bool stable_mtp_head = (writes_h_sink && !cparams.embeddings_nextn_masked);
    if (pipeline && model.arch == LLM_ARCH_QWEN4EXP && gtype == LLM_GRAPH_TYPE_DEFAULT &&
            cparams.n_seq_max == 1 && !cparams.embeddings && sampling.samplers.empty() && n_outputs == 0 &&
            ((!cparams.embeddings_nextn && cparams.n_outputs_max == 1) || stable_mtp_head)) {
        gparams.n_outputs = 1;
    }

    if (!pipeline && !graph_reuse_disable && gf_res_prev_active[slot] == res && res->can_reuse(gparams)) {
        //LLAMA_LOG_DEBUG("%s: reusing previous graph\n", __func__);

        n_reused++;

        if (cparams.embeddings_nextn) {
            LLAMA_LOG_MTP("%s: ctx=%s slot=%d sched=%s gtype=%d n_tokens=%u n_outputs=%d embd_nextn=%d REUSED graph\n",
                    __func__, cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP ? "dft" : "tgt",
                    slot, is_decode_sched(sched_cur) ? "sched_dec" : (sched_slot0 && sched_cur == sched_slot0.get() ? "sched_slot0" : "sched"),
                    (int) gtype, ubatch.n_tokens, n_outputs, (int) cparams.embeddings_nextn);
        }
    } else {

        for (int i = 0; i < (sched_dec ? 8 : 2); ++i) {
            if (sched_for_slot(i) == sched_cur) {
                gf_res_prev_active[i] = nullptr;
            }
        }

        if (pipeline && model.domain_pipeline && ubatch.n_tokens < cparams.n_ubatch) {
            ggml_backend_sched_pipeline_wait_shape_change(sched_cur);
        }
        if (pipeline && !prepare_first) {
            ggml_backend_sched_pipeline_wait_next_stage(sched_cur);

        }

        LLAMA_LOG_DEBUG("%s: ctx=%s slot=%d sched=%s gtype=%d n_tokens=%u n_outputs=%d REBUILD graph\n",
                __func__, cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP ? "dft" : "tgt",
                slot, is_decode_sched(sched_cur) ? "sched_dec" : (sched_slot0 && sched_cur == sched_slot0.get() ? "sched_slot0" : "sched"),
                (int) gtype, ubatch.n_tokens, n_outputs);

        res->reset();

        ggml_backend_sched_reset(sched_cur);
        ggml_backend_sched_set_eval_callback(sched_cur, cparams.cb_eval, cparams.cb_eval_user_data);

        if (cparams.embeddings_nextn) {
            LLAMA_LOG_MTP("%s: ctx=%s slot=%d sched=%s gtype=%d n_tokens=%u n_outputs=%d embd_nextn=%d REBUILD graph\n",
                    __func__, cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP ? "dft" : "tgt",
                    slot, is_decode_sched(sched_cur) ? "sched_dec" : (sched_slot0 && sched_cur == sched_slot0.get() ? "sched_slot0" : "sched"),
                    (int) gtype, ubatch.n_tokens, n_outputs, (int) cparams.embeddings_nextn);
        }

        //const auto t_start_us = ggml_time_us();

        gf = model.build_graph(gparams);

        //LLAMA_LOG_INFO("graph build time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);

        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }

        if (pipeline) {

            if (prepare_first) {
                res->prepare_inputs(&ubatch);
                ggml_backend_sched_pipeline_wait_next_stage(sched_cur);

                gf_res_pipe_pending.swap(gf_res_pipe[stage]);
            }
            if (!ggml_backend_sched_pipeline_begin(sched_cur, gf, ubatch_id)) {
                LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
                ret = GGML_STATUS_ALLOC_FAILED;
                return nullptr;
            }

        } else if (!ggml_backend_sched_alloc_graph(sched_cur, gf)) {
            LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            ret = GGML_STATUS_ALLOC_FAILED;
            return nullptr;
        }

        if (!pipeline) {
            gf_res_prev_active[slot] = res;
        }
    }

    if (!prepare_first) {
        res->prepare_inputs(&ubatch);
    }

    if (!pipeline) {

        if (ggml_backend_sched_get_n_copies(sched_cur) == 1) {
            if (is_decode_sched(sched_cur) && ev_inputs_dec != nullptr) {

                ggml_backend_event_synchronize(ev_inputs_dec);
            } else {
                ggml_backend_sched_synchronize(sched_cur);
            }
        }
    }

    // set the input data for the input tensors
    {
        //const auto t_start_us = ggml_time_us();

        // FIXME this call causes a crash if any model inputs were not used in the graph and were therefore not allocated
        res->set_inputs(&ubatch);

        //LLAMA_LOG_INFO("graph set inputs time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);
    }

    const bool writes_sink = embd_link && t_layer_inp_sink != nullptr;
    const bool copies_src  = embd_link && embd_src_enable && t_embd_src_sink != nullptr && ubatch.embd != nullptr;

    if (writes_sink) {

        wait_submitted(backends[0].get());

        ggml_backend_event_wait(backends[0].get(), embd_link->ev_copy_done);
    }

    int deferred_backend = -1;
    std::shared_future<void> prev_dft_done;
    if (writes_h_sink && !h_sink_skip) {
        prev_dft_done = embd_link->h_last_dft_done[sink_group];
        if (pipeline && mtp_defer_sink) {
            for (int i = 0; i < ggml_backend_sched_get_n_backends(sched_cur); ++i) {
                if (ggml_backend_sched_get_backend(sched_cur, i) == backend_h_sink) {
                    deferred_backend = i;
                    break;
                }
            }
            GGML_ASSERT(deferred_backend >= 0);
            if (!mtp_mirror_target) {
                const auto event = embd_link->ev_h_read_done[sink_group];
                const auto backend = backend_h_sink;
                const auto prev = prev_dft_done;
                ggml_backend_sched_pipeline_before(sched_cur, deferred_backend, [=] {
                    if (prev.valid()) {
                        prev.wait();
                    }
                    ggml_backend_event_wait(backend, event);
                });
            }

        } else if (!mtp_mirror_target) {
            if (prev_dft_done.valid()) {
                prev_dft_done.wait();
            }
            wait_submitted(backend_h_sink);
            ggml_backend_event_wait(backend_h_sink, embd_link->ev_h_read_done[sink_group]);
        } else if (!buf_h_sink) {
            if (prev_dft_done.valid()) {
                prev_dft_done.wait();
            }
            wait_submitted(backend_h_sink);
            const bool ok = ggml_backend_meta_wait_event(backend_h_sink, embd_link->ev_h_read_done[sink_group]);
            GGML_ASSERT(ok);
        }
    }

    if (copies_src) {

        ggml_backend_event_wait(backends[0].get(), embd_link->ev_tgt_done);

        llm_embd_src_copy(backends[0].get(), embd_link->t_layer_inp_sink, embd_src_offset + token_offset, embd_link->t_embd_src_sink, ubatch.n_tokens);
        ggml_backend_event_record(embd_link->ev_copy_done, backends[0].get());
    }

    if (reads_h_sink) {

        mtp_wait_sink(mtp_read_group());
    }

    ggml_status status;
    if (pipeline) {

        reserve_set_interval(false);

        graph_set_threads(ubatch.n_tokens > 1);
        status = ggml_backend_sched_pipeline_submit(sched_cur, ubatch_id);

    } else {
        status = graph_compute_impl(sched_cur, res->get_gf(), ubatch.n_tokens > 1);
    }

    if (writes_sink) {

        wait_submitted(backends[0].get());
        ggml_backend_event_record(embd_link->ev_tgt_done, backends[0].get());
    }

    if (writes_h_sink && !h_sink_skip) {
        const auto ready = embd_link->ev_h_tgt_done[sink_group];
        const uint64_t gen = ++embd_link->h_generation;
        auto & pslot = embd_link->h_pending[gen % llama_embd_link::k_pending_ring];
        pslot.signal_dft_done();
        pslot.spooled_rows.reset();
        pslot.spooled_n_rows = 0;
        pslot.generation = gen;
        embd_link->h_slot_generation[sink_group] = gen;
        if (mtp_mirror_target && deferred_backend >= 0 && status == GGML_STATUS_SUCCESS) {

            auto submitted = std::make_shared<std::promise<void>>();
            auto dft_promise = std::make_shared<std::promise<void>>();
            auto dft_set = std::make_shared<std::atomic<bool>>(false);
            const size_t row = size_t(h_sink_offset) + token_offset;
            const size_t n_rows = size_t(ubatch.n_tokens);
            auto spool = std::make_shared<std::vector<float>>(n_rows * size_t(t_h_sink->ne[0]));
            pslot.tgt_submitted = submitted->get_future().share();
            pslot.dft_done_promise = dft_promise;
            pslot.dft_done_set = dft_set;
            pslot.dft_done = dft_promise->get_future().share();
            pslot.spooled_rows = spool;
            pslot.spooled_row_offset = row;
            pslot.spooled_n_rows = n_rows;
            embd_link->h_submitted[sink_group] = pslot.tgt_submitted;
            embd_link->h_last_dft_done[sink_group] = pslot.dft_done;
            embd_link->h_slot_generation[sink_group] = gen;
            const auto src_backend = backend_h_sink;
            auto * const src_tensor = t_h_sink;
            ggml_backend_sched_post_task(sched_cur, deferred_backend,
                [submitted, spool, src_backend, src_tensor, row, n_rows] {
                    const size_t nbytes = n_rows * src_tensor->nb[1];
                    const size_t offset = row * src_tensor->nb[1];
                    ggml_backend_tensor_get_async(src_backend, src_tensor, spool->data(), offset, nbytes);
                    ggml_backend_synchronize(src_backend);
                    submitted->set_value();
                });
        } else if (mtp_mirror_target) {

            if (prev_dft_done.valid()) {
                prev_dft_done.wait();
            }
            wait_submitted(backend_h_sink);
            const size_t row = size_t(h_sink_offset) + token_offset;
            if (status != GGML_STATUS_SUCCESS || !ggml_backend_meta_exchange_rows(backend_h_sink, t_h_sink, row,
                    mtp_mirror_target->backend_h_sink, mtp_mirror_target->t_h_sink, row, ubatch.n_tokens,
                    embd_link->ev_h_read_done[sink_group])) {
                ret = GGML_STATUS_FAILED;
                return nullptr;
            }
            ggml_backend_event_record(ready, mtp_mirror_target->backend_h_sink);
            pslot.tgt_submitted = {};
            pslot.dft_done_promise.reset();
            pslot.dft_done_set.reset();
            pslot.dft_done = {};
            embd_link->h_submitted[sink_group] = {};
            embd_link->h_last_dft_done[sink_group] = {};
        } else if (deferred_backend >= 0 && status == GGML_STATUS_SUCCESS) {
            auto submitted = std::make_shared<std::promise<void>>();
            auto dft_promise = std::make_shared<std::promise<void>>();
            auto dft_set = std::make_shared<std::atomic<bool>>(false);
            pslot.tgt_submitted = submitted->get_future().share();
            pslot.dft_done_promise = dft_promise;
            pslot.dft_done_set = dft_set;
            pslot.dft_done = dft_promise->get_future().share();
            embd_link->h_submitted[sink_group] = pslot.tgt_submitted;
            embd_link->h_last_dft_done[sink_group] = pslot.dft_done;
            const auto link = embd_link;
            const auto backend = backend_h_sink;
            ggml_backend_sched_post_task(sched_cur, deferred_backend, [link, submitted, sink_group, backend] {
                ggml_backend_event_record(link->ev_h_tgt_done[sink_group], backend);
                submitted->set_value();
            });
        } else {
            wait_submitted(backend_h_sink);
            ggml_backend_event_record(ready, backend_h_sink);
            pslot.tgt_submitted = {};
            pslot.dft_done_promise.reset();
            pslot.dft_done_set.reset();
            pslot.dft_done = {};
            embd_link->h_submitted[sink_group] = {};
            embd_link->h_last_dft_done[sink_group] = {};
        }

        embd_link->h_slot_generation[sink_group] = gen;
        embd_link->h_sink_group_last = sink_group;
        if (pipeline) {
            h_sink_group ^= 1;
        }
    }

    if (reads_h_sink) {

        if (h_src_group >= 0) {
            ggml_backend_event_record(embd_link->ev_h_read_done[h_src_group], backend_h_sink);
        }
    }

    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
        ret = status;
        return nullptr;
    }

    if (pipeline) {

        pipeline_ubatch_last = ubatch_id;
    }

    ret = GGML_STATUS_SUCCESS;

    return res;
}

int llama_context::encode(const llama_batch_ext & batch_inp) {
    if (model.single_cell) {
        LLAMA_LOG_ERROR("%s: model weights have not been published\n", __func__);
        return -1;
    }
    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & hparams = model.hparams;

    ggml_backend_sched_pipeline_advance(sched.get());

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != hparams.n_embd_inp_enc()) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the encoder input %u\n",
                __func__, batch_inp.n_embd, hparams.n_embd_inp_enc());
        return -1;
    }

    // eagle3/DFlash: features as encoder input, and non-draft paths fall back to model's input dim
    const int64_t n_vocab = model.vocab.n_tokens();

    // note: during encode, we always output all tokens and skip position continuity checks (output_all=true)
    if (!balloc->init(batch_inp, model.vocab, true)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    // [TAG_NO_CACHE_PAD]
    // TODO: add new split mode where we pad the input sequences so that ubatch.equal_seqs == true
    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    GGML_ASSERT(cparams.n_ubatch >= n_tokens && "encoder requires n_ubatch >= n_tokens");

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty()) {
        synchronize();
    }
    embd_seq.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }

    sched_reserve();

    n_queued_tokens += n_tokens;

    // reserve output buffer
    if (output_reserve(n_tokens) < n_tokens) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_tokens);
        return -2;
    };

    for (uint32_t i = 0; i < n_tokens; ++i) {
        output_ids[i] = i;
    }

    n_outputs = n_tokens;

    const auto causal_attn_org = cparams.causal_attn;

    // always use non-causal attention for encoder graphs
    // TODO: this is a tmp solution until we have a proper way to support enc-dec models
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12181#issuecomment-2730451223
    cparams.causal_attn = false;

    ggml_status status;
    const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status);

    cparams.causal_attn = causal_attn_org;

    outputs_ready       = false;
    ev_outputs_recorded = false;
    ev_outputs_backend  = nullptr;

    if (!res) {
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
        }
    }

    auto * sched_res = sched_for_slot(gf_res_slot(ubatch));

    for (const auto & backend : backends) {
        wait_submitted(backend.get());
    }

    auto * t_logits  = res->get_logits();
    auto * t_embd    = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();
    auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

    // extract logits
    if (logits.data && t_logits) {
        ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched_res, t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, n_tokens*n_vocab*sizeof(float));
    }

    // extract embeddings
    if (embd.data && t_embd) {
        ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched_res, t_embd);
        GGML_ASSERT(backend_embd != nullptr);

        switch (cparams.pooling_type) {
            case LLAMA_POOLING_TYPE_NONE:
                {
                    // extract token embeddings
                    GGML_ASSERT(embd.data != nullptr);
                    const uint32_t n_embd_out = hparams.n_embd_out();

                    GGML_ASSERT(n_tokens*n_embd_out <= (int64_t) embd.size);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd.data, 0, n_tokens*n_embd_out*sizeof(float));
                } break;
            case LLAMA_POOLING_TYPE_MEAN:
            case LLAMA_POOLING_TYPE_CLS:
            case LLAMA_POOLING_TYPE_LAST:
                {
                    // extract sequence embeddings
                    auto & embd_seq_out = embd_seq;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        embd_seq_out[seq_id].resize(n_embd_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_RANK:
                {
                    // extract the rerank score - n_cls_out floats per sequence
                    auto & embd_seq_out = embd_seq;

                    const uint32_t n_cls_out = hparams.n_cls_out;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_cls_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_UNSPECIFIED:
                {
                    GGML_ABORT("unknown pooling type");
                }
        }
    }

    // extract nextn embeddings (hidden state before the final output norm)
    if (embd_nextn.data && t_h_nextn && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched_res, t_h_nextn);
        GGML_ASSERT(backend_h != nullptr);

        const uint32_t n_embd = hparams.n_embd_out();
        GGML_ASSERT(n_tokens*n_embd <= (int64_t) embd_nextn.size);
        ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data, 0, n_tokens*n_embd*sizeof(float));
    }

    // TODO: hacky solution
    if (model.arch == LLM_ARCH_T5 && t_embd) {
        //cross.t_embd = t_embd;

        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd*cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        // remember the sequence ids used during the encoding - needed for cross attention later
        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();

            for (int s = 0; s < batch.n_seq_id[i]; s++) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                cross.seq_ids_enc[i].insert(seq_id);
            }
        }
    }

    return 0;
}

static void post_tensor_get_async(
        ggml_backend_sched_t sched, ggml_backend_t backend, ggml_tensor * tensor,
        void * dst, size_t offset, size_t size) {
    ggml_backend_sched_tensor_get_async(sched, backend, tensor, dst, offset, size);
}

template<typename T>
static void copy_tensor_async_rows(
    const std::vector<ggml_tensor *> & tensors,
    const buffer_view<T> & dst,
    size_t stride,
    uint32_t row_offset,
    ggml_backend_sched_t sched,
    std::vector<uint32_t> * counts = nullptr) {
    if (!dst.has_data()) {
        return;
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        auto * tensor = tensors[i];
        if (tensor == nullptr) {
            continue;
        }

        const uint32_t row = row_offset + i;
        const size_t n_elements = ggml_nelements(tensor);
        GGML_ASSERT(ggml_is_contiguous(tensor) && "sampling tensor must be contiguous for async copy");
        GGML_ASSERT(n_elements <= stride);
        GGML_ASSERT((size_t) row * stride + n_elements <= dst.size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        T * row_ptr = dst.data + (size_t) row * stride;
        post_tensor_get_async(sched, backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        if (counts) {
            GGML_ASSERT(row < counts->size());
            (*counts)[row] = n_elements;
        }
    }
}

static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers) {
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (!ubatch.output[i]) {
            continue;
        }

        // Check if the output token has at least one sequence without a backend sampler.
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            llama_seq_id seq_id = ubatch.seq_id[i][j];
            if (samplers.find(seq_id) == samplers.end()) {
                return true;
            }
        }
    }
    return false; // all sequences use backend sampling
}

int llama_context::decode(const llama_batch_ext & batch_inp) {
    if (model.single_cell) {
        LLAMA_LOG_ERROR("%s: model weights have not been published\n", __func__);
        return -1;
    }
    if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        return encode(batch_inp);
    }

    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != batch_inp.n_embd_inp) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the decoder input %zu\n",
                __func__, batch_inp.n_embd, batch_inp.n_embd_inp);
        return -1;
    }

    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;

    const int64_t n_vocab = vocab.n_tokens();

    // when computing embeddings, all tokens are output
    const bool output_all   = cparams.embeddings;
    // non-causal attention needs the whole sequence in one ubatch
    const bool embd_all     = output_all || !cparams.causal_attn;
    const bool has_samplers = !sampling.samplers.empty();

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    // TODO: avoid this workaround in the future
    // embedding contexts output every token even when no token is explicitly marked as output
    if (has_samplers) {
        std::vector<int32_t> seq_output_count(n_seq_max, 0);

        for (const auto & tok : batch_inp.tokens) {
            if (!output_all && !tok.output) {
                continue;
            }

            for (auto seq_id : tok.seq_ids) {
                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    continue;
                }

                seq_output_count[seq_id]++;
                auto sampler = sampling.samplers.find(seq_id);
                if (sampler != sampling.samplers.end() &&
                        seq_output_count[seq_id] > (int32_t) cparams.n_outputs_max_per_seq) {
                    LLAMA_LOG_ERROR("%s: backend sampling supports at most %u outputs per sequence "
                            "(seq_id %d had %d)\n", __func__, cparams.n_outputs_max_per_seq,
                            seq_id, seq_output_count[seq_id]);
                    return -1;
                }
            }
        }
    }

    if (!balloc->init(batch_inp, vocab, output_all)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    if (output_all) {
        // require that all tokens are output
        if (n_outputs_all != n_tokens_all) {
            LLAMA_LOG_ERROR("%s: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                    __func__, n_outputs_all, n_tokens_all);
            return -1;
        }
    }

    GGML_ASSERT(n_tokens_all <= cparams.n_batch);

    GGML_ASSERT((cparams.causal_attn || cparams.n_ubatch >= n_tokens_all) && "non-causal attention requires n_ubatch >= n_tokens");

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty()) {
        synchronize();
    }
    embd_seq.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += n_tokens_all;

    output_swaps.clear();
    embd_batch_idxs.clear();

    sched_reserve();

    bool did_optimize = false;

    // handle any pending shifts/copies
    memory_update(false);

    if (memory) {
        memory->set_kq_range_allowed(model.kq_range_mask_supported() && cparams.flash_attn && cparams.causal_attn &&
                model.hparams.f_max_alibi_bias == 0.0f);
    }

    llama_memory_context_ptr mctx;

    while (true) {
        mctx = memory->init_batch(*balloc, cparams.n_ubatch, embd_all);
        if (!mctx) {
            return -2;
        }

        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, mctx->get_status());

                    return -2;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                {
                    if (!did_optimize) {
                        did_optimize = true;

                        if (memory_update(true)) {
                            LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, balloc->get_n_tokens());

                            continue;
                        }
                    }

                    LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());

                    return 1;
                }
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__, balloc->get_n_tokens());

                    return -2;
                }
        }

        break;
    }

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
        return -2;
    };

    const bool logits_host_off = cparams.logits_topk_only ||
        (cparams.logits_topk > 0 && cparams.logits_topk_active && n_outputs_all > 1 && cparams.n_seq_max == 1);
    logits_full = !logits_host_off;

    outputs_ready       = false;
    ev_outputs_recorded = false;
    ev_outputs_backend  = nullptr;

    // start a new sampling transaction for this logical batch
    for (const auto & entry : sampling.samplers) {
        llama_sampler_backend_begin(entry.second);
    }

    if (t_layer_inp_sink != nullptr && cparams.n_seq_max > 1) {
        sink_cols.clear();
        sink_cols_by_seq.clear();
    }

    if (t_h_sink != nullptr && h_sink_is_target && cparams.n_seq_max > 1) {
        h_sink_cols.clear();
        h_sink_cols_by_seq.clear();
    }

    int64_t n_outputs_prev = 0;
    int64_t n_tokens_prev  = 0;

    const bool use_pipeline = ggml_backend_sched_get_n_stages(sched.get()) > 1;

    auto extract_outputs = [&](const llm_graph_result * res, ggml_backend_sched_t sched_res,
            const llama_ubatch & ubatch, int32_t n_outputs, int64_t n_outputs_prev, int64_t n_tokens_prev) {

        auto * t_logits  = res->get_logits();
        auto * t_embd    = cparams.embeddings       ? res->get_embd()     : nullptr;
        auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn()  : nullptr;

        if (t_embd && res->get_embd_pooled()) {
            t_embd = res->get_embd_pooled();
        }

        // extract logits
        if (logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers) && !logits_host_off) {
            ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched_res, t_logits);
            GGML_ASSERT(backend_res != nullptr);
            GGML_ASSERT(logits.data != nullptr);

            float * logits_out = logits.data + n_outputs_prev*n_vocab;

            if (n_outputs) {
                GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);
                post_tensor_get_async(sched_res, backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
                ev_outputs_backend = backend_res;
            }
        }

        if (topk_logits.data && res->t_logits_topk && n_outputs > 0) {
            const size_t n = (size_t) cparams.logits_topk*cparams.logits_topk_shards;
            GGML_ASSERT((n_outputs_prev + n_outputs)*n <= topk_logits.size);
            ggml_backend_t backend_topk = ggml_backend_sched_get_tensor_backend(sched_res, res->t_logits_topk);
            post_tensor_get_async(sched_res, backend_topk, res->t_logits_topk,     topk_logits.data + n_outputs_prev*n, 0, n_outputs*n*sizeof(float));
            post_tensor_get_async(sched_res, backend_topk, res->t_logits_topk_ids, topk_ids.data    + n_outputs_prev*n, 0, n_outputs*n*sizeof(int32_t));

            ev_outputs_backend = backend_topk;
        }

        if (res->t_draft_top1 && n_outputs > 0 && t_draft_ring_tok != nullptr) {
            ggml_backend_t backend_ring = ggml_backend_sched_get_tensor_backend(sched_res, res->t_draft_top1);
            auto read_rows = [&](size_t dst, size_t src, size_t count) {
                post_tensor_get_async(sched_res, backend_ring, res->t_draft_top1,
                        (llama_token *) t_draft_ring_tok->data + dst, src*sizeof(llama_token), count*sizeof(llama_token));
                if (res->t_draft_ptop && t_draft_ring_p != nullptr) {
                    post_tensor_get_async(sched_res, backend_ring, res->t_draft_ptop,
                            (float *) t_draft_ring_p->data + dst, src*sizeof(float), count*sizeof(float));
                }
            };
            if (draft_ring_steps.empty()) {
                GGML_ASSERT(n_outputs == 1 && draft_ring_i < draft_ring_n_max);
                read_rows(draft_ring_i++, 0, 1);
            } else {
                GGML_ASSERT(n_outputs == (int32_t) ubatch.n_tokens);
                for (int32_t i = 0; i < n_outputs; ++i) {
                    const llama_seq_id seq = ubatch.seq_id[i][0];
                    auto & step = draft_ring_steps[seq];
                    GGML_ASSERT(step < draft_ring_n_max);
                    read_rows((size_t) step++ * cparams.n_seq_max + seq, i, 1);
                }
            }
            ev_outputs_backend = backend_ring;
        }

        // extract embeddings
        if (embd.data && t_embd && n_outputs > 0) {
            ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched_res, t_embd);
            GGML_ASSERT(backend_embd != nullptr);

            switch (cparams.pooling_type) {
                case LLAMA_POOLING_TYPE_NONE:
                    {
                        // extract token embeddings
                        GGML_ASSERT(embd.data != nullptr);
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        float * embd_out = embd.data + n_outputs_prev*n_embd_out;

                        if (n_outputs) {
                            GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                            GGML_ASSERT((n_outputs_prev + n_outputs)*n_embd_out <= (int64_t) embd.size);
                            post_tensor_get_async(sched_res, backend_embd, t_embd, embd_out, 0, n_outputs*n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_MEAN:
                case LLAMA_POOLING_TYPE_CLS:
                case LLAMA_POOLING_TYPE_LAST:
                    {
                        // extract sequence embeddings (cleared before processing each batch)
                        auto & embd_seq_out = embd_seq;

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_embd_out);
                            post_tensor_get_async(sched_res, backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_RANK:
                    {
                        // extract the rerank score - n_cls_out floats per sequence
                        auto & embd_seq_out = embd_seq;

                        const uint32_t n_cls_out = hparams.n_cls_out;

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_cls_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_UNSPECIFIED:
                    {
                        GGML_ABORT("unknown pooling type");
                    }
            }
        }

        // [TAG_EXTRACT_TARGET_EMBEDDINGS]
        bool extract_all_idxs = extract_layer_inputs(sched_res, res, n_tokens_prev, ubatch.n_tokens);

        // extract nextn embeddings before
        // only meaningful in LLAMA_POOLING_TYPE_NONE (per-token); other pooling modes are ignored.
        {
            const bool masked    = cparams.embeddings_nextn_masked;
            const int64_t n_rows = masked ? n_outputs       : (int64_t) ubatch.n_tokens;
            const int64_t offset = masked ? n_outputs_prev  : n_tokens_prev;

            const bool nextn_on_device = t_h_sink != nullptr;

            if (cparams.embeddings_nextn && !nextn_on_device &&
                    !(embd_nextn.data && t_h_nextn && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE)) {

                LLAMA_LOG_MTP("%s: ctx=%s nextn extract SKIPPED: embd_nextn.data=%d t_h_nextn=%d n_rows=%" PRId64 " pooling=%d\n",
                        __func__, cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP ? "dft" : "tgt",
                        embd_nextn.data != nullptr, t_h_nextn != nullptr, n_rows, (int) cparams.pooling_type);
            }

            if (embd_nextn.data && t_h_nextn && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
                ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched_res, t_h_nextn);
                GGML_ASSERT(backend_h != nullptr);

                const uint32_t n_embd  = hparams.n_embd_out();
                float * embd_nextn_out = embd_nextn.data + offset*n_embd;

                GGML_ASSERT((offset + n_rows)*n_embd <= (int64_t) embd_nextn.size);
                post_tensor_get_async(sched_res, backend_h, t_h_nextn, embd_nextn_out, 0, n_rows*n_embd*sizeof(float));
                extract_all_idxs = extract_all_idxs || !masked;

                if (cparams.embeddings_nextn) {
                    const char * sched_name = is_decode_sched(sched_res) ? "sched_dec" :
                                              (sched_slot0 && sched_res == sched_slot0.get()) ? "sched_slot0" : "sched";

                    LLAMA_LOG_MTP("%s: ctx=%s nextn extract: sched=%s n_tokens=%u n_outputs=%d masked=%d n_rows=%" PRId64 " offset=%" PRId64 " t_h_nextn=[%" PRId64 ",%" PRId64 "]\n",
                            __func__, cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP ? "dft" : "tgt",
                            sched_name, ubatch.n_tokens, n_outputs, (int) masked, n_rows, offset,
                            t_h_nextn->ne[0], t_h_nextn->ne[1]);
                }
            }
        }

        if (extract_all_idxs) {
            GGML_ASSERT(ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens);
            GGML_ASSERT(embd_batch_idxs.size() == (size_t) n_tokens_prev);
            const auto & batch_idxs = ubatch.data->batch_idxs;
            embd_batch_idxs.insert(embd_batch_idxs.end(), batch_idxs.begin(), batch_idxs.end());
        }

        if (has_samplers) {
            const auto stride = n_vocab;

            // async copy the sampling data from the backend to the host
            copy_tensor_async_rows(res->t_sampled,        sampling.sampled,    1,      n_outputs_prev, sched_res);
            copy_tensor_async_rows(res->t_sampled_logits, sampling.logits,     stride, n_outputs_prev, sched_res, &sampling.logits_count);
            copy_tensor_async_rows(res->t_sampled_probs,  sampling.probs,      stride, n_outputs_prev, sched_res, &sampling.probs_count);
            copy_tensor_async_rows(res->t_candidates,     sampling.candidates, stride, n_outputs_prev, sched_res, &sampling.candidates_count);
        }
    };

    do {
        const auto & ubatch = mctx->get_ubatch();

        // count the outputs in this ubatch
        {
            int32_t n_outputs_new = 0;

            if (n_outputs_all == n_tokens_all) {
                n_outputs_new = ubatch.n_tokens;
            } else {
                for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                    n_outputs_new += (int32_t) (ubatch.output[i] != 0);
                }
            }

            // needs to happen before the graph is built
            n_outputs = n_outputs_new;
        }

        ggml_status status;

        const bool ubatch_pipeline = use_pipeline &&
            ubatch.n_tokens > n_dec_max &&
            sched_for_slot(gf_res_slot(ubatch)) == sched.get();

        if (use_pipeline && !ubatch_pipeline) {
            ggml_backend_sched_pipeline_advance(sched.get());
        }

        const int64_t ubatch_id = pipeline_ubatch_id++;
        const auto * res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status, (size_t) n_tokens_prev,
                ubatch_pipeline, ubatch_id);

        if (!res) {

            if (use_pipeline) {
                ggml_backend_sched_pipeline_advance(sched.get());
            }

            // the last ubatch failed or was aborted -> remove all positions of that ubatch from the memory module
            llama_pos pos_min[LLAMA_MAX_SEQ];
            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                pos_min[s] = std::numeric_limits<llama_pos>::max();
            }

            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                const auto & seq_id = ubatch.seq_id[i][0];

                pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
                    continue;
                }

                LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);

                memory->seq_rm(s, pos_min[s], -1);
            }

            switch (status) {
                case GGML_STATUS_ABORTED:      return  2;
                case GGML_STATUS_ALLOC_FAILED: return -2;
                case GGML_STATUS_FAILED:       return -3;
                case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
            }
        }

        if (t_layer_inp_sink != nullptr && cparams.n_seq_max > 1) {
            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                const llama_seq_id seq_id = ubatch.seq_id[i][0];
                sink_cols.emplace_back(seq_id, ubatch.pos[i]);
                sink_cols_by_seq[seq_id].emplace_back(ubatch.pos[i], (int32_t) sink_cols.size() - 1);
            }
        }

        if (embd_link && embd_link->t_h_sink_tgt != nullptr && h_sink_is_target && cparams.n_seq_max > 1 &&
                !h_sink_ubatch_skip(ubatch)) {
            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                const llama_seq_id seq_id = ubatch.seq_id[i][0];
                h_sink_cols.emplace_back(seq_id, ubatch.pos[i]);
                h_sink_cols_by_seq[seq_id].emplace_back(ubatch.pos[i], h_sink_offset + (int32_t) n_tokens_prev + (int32_t) i);
            }
        }

        // plot the computation graph in dot format (for debugging purposes)
        //if (n_past%100 == 0) {
        //    ggml_graph_dump_dot(gf, NULL, "llama.dot");
        //}

        auto * sched_res = sched_for_slot(gf_res_slot(ubatch));

        extract_outputs(res, sched_res, ubatch, n_outputs, n_outputs_prev, n_tokens_prev);

        n_outputs_prev += n_outputs;
        n_tokens_prev  += ubatch.n_tokens;
    } while (mctx->next());

    if (!use_pipeline && ev_outputs_backend != nullptr) {
        if (ev_outputs == nullptr) {
            ev_outputs = ggml_backend_event_new(ggml_backend_get_device(ev_outputs_backend));
        }
        if (ev_outputs != nullptr) {
            wait_submitted(ev_outputs_backend);
            ggml_backend_event_record(ev_outputs, ev_outputs_backend);
            ev_outputs_recorded = true;
        }
    }

    // set to total number of outputs in the batch, for use in llama_get_logits_ith
    n_outputs = n_outputs_all;

    // set output mappings
    if (n_outputs > 0) {
        bool sorted_output = true;

        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs);

        for (int64_t i = 0; i < n_outputs; ++i) {
            int64_t out_id = out_ids[i];
            output_ids[out_id] = i;
            if (out_id != i) {
                sorted_output = false;
            }
        }

        // make the outputs have the same order they had in the user-provided batch
        // note: this is mostly relevant for recurrent models atm
        if (!sorted_output && n_outputs > 1) {
            GGML_ASSERT((size_t) n_outputs == out_ids.size());

            // TODO: is there something more efficient which also minimizes swaps?
            // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
            for (uint32_t i = 0; i < n_outputs - 1; ++i) {
                uint32_t j_min = i;
                for (uint32_t j = i + 1; j < n_outputs; ++j) {
                    if (out_ids[j] < out_ids[j_min]) {
                        j_min = j;
                    }
                }
                if (j_min == i) {
                    continue;
                }
                std::swap(out_ids[i], out_ids[j_min]);

                // remember the swaps and apply them lazily upon logits/embeddings access
                output_swaps.push_back({ i, j_min });
            }

            std::fill(output_ids.begin(), output_ids.end(), -1);

            for (uint32_t i = 0; i < n_outputs; ++i) {
                output_ids[out_ids[i]] = i;
            }
        }
    }

    // wait for the computation to finish (automatically done when obtaining the model output)
    //synchronize();

    return 0;
}

//
// output
//

uint32_t llama_context::output_reserve(int32_t n_outputs) {
    const auto & hparams = model.hparams;
    const auto & vocab   = model.vocab;

    const int64_t n_outputs_max = std::max<int64_t>(n_outputs, n_seq_max());

    const auto n_batch    = cparams.n_batch;
    const auto n_vocab    = vocab.n_tokens();
    const auto n_embd     = hparams.n_embd;
    const auto n_embd_out = hparams.n_embd_out();

    bool has_logits     = !cparams.embeddings || graph_has_logits;
    bool has_embd       = cparams.embeddings;

    bool has_embd_nextn = cparams.embeddings_nextn && t_h_sink == nullptr;

    // TODO: hacky enc-dec support
    if (model.arch == LLM_ARCH_T5) {
        has_logits = true;
        has_embd   = true;
    }

    size_t backend_float_count = 0;
    size_t backend_token_count = 0;
    size_t embd_layer_inp_float_count = 0;

    const size_t topk_count = cparams.logits_topk > 0 ? (size_t) cparams.logits_topk*cparams.logits_topk_shards*n_outputs_max : 0;

    logits.size     = has_logits     ? n_vocab*n_outputs_max     : 0;
    embd.size       = has_embd       ? n_embd_out*n_outputs_max  : 0;
    embd_nextn.size = has_embd_nextn ? n_embd_out*n_outputs_max  : 0;

    if (has_embd_nextn && !cparams.embeddings_nextn_masked) {
        // unmasked: nextn row exists for every token in the batch, not just
        // those flagged via batch.logits[i] -> size by token count instead.
        embd_nextn.size = (size_t) n_embd_out * n_batch;
    }

    for (bool enabled : cparams.embeddings_layer_inp) {
        if (enabled && t_layer_inp_sink == nullptr) {
            embd_layer_inp_float_count += (size_t) n_embd * n_batch;
        }
    }

    // Allocate backend sampling output buffers if there are backend samplers configured.
    const bool has_sampling = !sampling.samplers.empty();
    if (has_sampling) {
        backend_float_count = 2 * n_vocab * n_outputs_max;      // logits + probs
        backend_token_count = (1 + n_vocab) * n_outputs_max;    // sampled + candidates
    }

    if (output_ids.empty()) {
        // init, never resized afterwards
        output_ids.resize(n_batch);
    }

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    const size_t new_size  =
        (logits.size + embd.size + embd_nextn.size + embd_layer_inp_float_count + backend_float_count + topk_count) * sizeof(float) +
        (                                                                         backend_token_count + topk_count) * sizeof(llama_token);

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    if (!buf_output || prev_size < new_size) {
        if (buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_DEBUG("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            synchronize();

            // TODO: not needed?
            buf_output = nullptr;
            logits.data = nullptr;
            embd.data = nullptr;
            embd_nextn.data = nullptr;
            topk_logits.data = nullptr;
            topk_ids.data = nullptr;
            for (auto & layer_inp : embd_layer_inp) {
                layer_inp = {nullptr, 0};
            }
        }

        auto * buft = ggml_backend_cpu_buffer_type();
        // try to use the host buffer of the device where the output tensor is allocated for faster transfer to system memory
        auto * output_dev = model.dev_output();
        auto * output_dev_host_buft = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
        if (output_dev_host_buft) {
            buft = output_dev_host_buft;
        }
        buf_output.reset(ggml_backend_buft_alloc_buffer(buft, new_size));
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
        ggml_backend_buffer_clear(buf_output.get(), 0);
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(buf_output.get());

    size_t offset = 0;
    uint8_t * base = (uint8_t *) output_base;

    logits = has_logits ? buffer_view<float>{output_base, logits.size} : buffer_view<float>{nullptr, 0};
    offset += logits.size * sizeof(float);

    embd = has_embd ? buffer_view<float>{(float *) (base + offset), embd.size} : buffer_view<float>{nullptr, 0};
    offset += embd.size * sizeof(float);

    embd_nextn = has_embd_nextn ? buffer_view<float>{(float *) (base + offset), embd_nextn.size} : buffer_view<float>{nullptr, 0};
    offset += embd_nextn.size * sizeof(float);

    for (uint32_t il = 0; il < embd_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il] && t_layer_inp_sink == nullptr) {
            embd_layer_inp[il] = buffer_view<float>{(float *) (base + offset), (size_t) n_embd * n_batch};
            offset += embd_layer_inp[il].size * sizeof(float);
        } else {
            embd_layer_inp[il] = buffer_view<float>{nullptr, 0};
        }
    }

    logits_full = true;

    if (topk_count > 0) {
        topk_logits = buffer_view<float>{(float *) (base + offset), topk_count};
        offset += topk_count * sizeof(float);
        topk_ids = buffer_view<int32_t>{(int32_t *) (base + offset), topk_count};
        offset += topk_count * sizeof(int32_t);
    } else {
        topk_logits = {nullptr, 0};
        topk_ids    = {nullptr, 0};
    }

    if (has_sampling) {
        sampling.logits = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.logits.size * sizeof(float);

        sampling.probs = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.probs.size * sizeof(float);

        sampling.sampled = {(llama_token *) (base + offset), (size_t)n_outputs_max};
        offset += sampling.sampled.size * sizeof(llama_token);

        sampling.candidates = {(llama_token *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.candidates.size * sizeof(llama_token);

        // The count vectors keep track of the actual number of logits/probs/candidates
        // copied from the backend for each output row.

        sampling.logits_count.resize(n_outputs_max);
        sampling.probs_count.resize(n_outputs_max);
        sampling.candidates_count.resize(n_outputs_max);

        std::fill(sampling.logits_count.begin(),     sampling.logits_count.end(),     0);
        std::fill(sampling.probs_count.begin(),      sampling.probs_count.end(),      0);
        std::fill(sampling.candidates_count.begin(), sampling.candidates_count.end(), 0);

        std::fill_n(sampling.sampled.data, sampling.sampled.size, LLAMA_TOKEN_NULL);
    } else {
        sampling.logits     = {nullptr, 0};
        sampling.probs      = {nullptr, 0};
        sampling.sampled    = {nullptr, 0};
        sampling.candidates = {nullptr, 0};

        sampling.logits_count.clear();
        sampling.probs_count.clear();
        sampling.candidates_count.clear();
    }

    // set all ids as invalid (negative)
    std::fill(output_ids.begin(), output_ids.end(), -1);

    this->n_outputs = 0;

    GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max);

    return n_outputs_max;
}

bool llama_context::extract_layer_inputs(ggml_backend_sched_t sched, const llm_graph_result * res, size_t token_offset, size_t n_tokens) {

    if (t_layer_inp_sink != nullptr) {
        return false;
    }

    bool extracted = false;
    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }
        if (!embd_layer_inp[il].has_data()) {
            GGML_ABORT("output layer input buffer not allocated");
        }
        ggml_tensor * t = res->get_layer_inp((int) il);
        if (!t) {
            GGML_ABORT("layer input tensor not found");
        }

        const size_t nbytes = ggml_nbytes(t);
        const size_t nfloats = nbytes / sizeof(float);
        GGML_ASSERT(n_tokens > 0);
        GGML_ASSERT(nfloats % n_tokens == 0);

        const size_t row_floats = nfloats / n_tokens;
        GGML_ASSERT(row_floats == model.hparams.n_embd);
        const size_t dst_offset = token_offset * row_floats;
        GGML_ASSERT(dst_offset + nfloats <= embd_layer_inp[il].size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, t);
        GGML_ASSERT(backend != nullptr);
        // Tensor-split backends require a zero source offset.
        post_tensor_get_async(sched, backend, t, embd_layer_inp[il].data + dst_offset, 0, nbytes);
        extracted = true;
    }
    return extracted;
}

void llama_context::output_reorder() {
    const uint64_t n_vocab     = model.vocab.n_tokens();
    const uint64_t n_embd      = model.hparams.n_embd;
    const uint64_t n_embd_out  = model.hparams.n_embd_out();

    for (size_t s = 0; s < output_swaps.size(); ++s) {
        const uint64_t i0 = output_swaps[s].i0;
        const uint64_t i1 = output_swaps[s].i1;

        if (logits.size > 0) {
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits.data[i0*n_vocab + k], logits.data[i1*n_vocab + k]);
            }
        }

        if (embd.size > 0) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd.data[i0*n_embd_out + k], embd.data[i1*n_embd_out + k]);
            }
        }

        if (topk_logits.size > 0) {
            const uint64_t n = (uint64_t) cparams.logits_topk*cparams.logits_topk_shards;
            for (uint64_t k = 0; k < n; k++) {
                std::swap(topk_logits.data[i0*n + k], topk_logits.data[i1*n + k]);
                std::swap(topk_ids.data[i0*n + k],    topk_ids.data[i1*n + k]);
            }
        }

        if (embd_nextn.size > 0 && cparams.embeddings_nextn_masked) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd_nextn.data[i0*n_embd_out + k], embd_nextn.data[i1*n_embd_out + k]);
            }
        }

        if (!sampling.samplers.empty()) {
            assert(sampling.logits.size > 0);
            assert(sampling.probs.size > 0);
            assert(sampling.candidates.size > 0);
            assert(sampling.sampled.size > 0);
            assert(sampling.logits_count.size() > 0);
            assert(sampling.probs_count.size() > 0);
            assert(sampling.candidates_count.size() > 0);

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.logits.data[i0*n_vocab + k], sampling.logits.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.probs.data[i0*n_vocab + k], sampling.probs.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.candidates.data[i0*n_vocab + k], sampling.candidates.data[i1*n_vocab + k]);
            }

            std::swap(sampling.sampled.data[i0],     sampling.sampled.data[i1]);
            std::swap(sampling.logits_count[i0],     sampling.logits_count[i1]);
            std::swap(sampling.probs_count[i0],      sampling.probs_count[i1]);
            std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
        }
    }

    output_swaps.clear();

    // [TAG_EXTRACT_TARGET_EMBEDDINGS]
    // Layer inputs and unmasked NextN embeddings contain all token rows, independent of logits selection.
    for (size_t i = 0; i < embd_batch_idxs.size(); ++i) {
        while (embd_batch_idxs[i] != (int32_t) i) {
            const int32_t j = embd_batch_idxs[i];
            GGML_ASSERT(j >= 0 && (size_t) j < embd_batch_idxs.size());
            if (embd_nextn.has_data() && !cparams.embeddings_nextn_masked) {
                for (size_t k = 0; k < n_embd_out; ++k) {
                    std::swap(embd_nextn.data[i*n_embd_out + k], embd_nextn.data[j*n_embd_out + k]);
                }
            }
            for (auto & layer : embd_layer_inp) {
                if (layer.has_data()) {
                    for (size_t k = 0; k < n_embd; ++k) {
                        std::swap(layer.data[i*n_embd + k], layer.data[j*n_embd + k]);
                    }
                }
            }
            std::swap(embd_batch_idxs[i], embd_batch_idxs[j]);
        }
    }
    embd_batch_idxs.clear();
}

//
// graph
//

uint32_t llama_context::graph_max_nodes(uint32_t n_tokens) const {
    uint32_t res;
    if (model.arch == LLM_ARCH_KIMI_K3 || model.arch == LLM_ARCH_GLM5_NEXT) {
        // the n_tokens*40 budget below is exhausted at ubatch 3840
        res = std::max<uint32_t>(n_tokens * 160, 64u * model.n_tensors());
    } else if (model.arch == LLM_ARCH_HRM_TEXT) {
        // the 128-slot looped graph needs roughly one stack per token budget
        res = std::max<uint32_t>(n_tokens * 80, 64u * model.n_tensors());
    } else if (model.arch == LLM_ARCH_QWEN3NEXT ||
        model.arch == LLM_ARCH_KIMI_LINEAR ||
        model.arch == LLM_ARCH_BAILINGMOE3 ||
        model.arch == LLM_ARCH_QWEN35 ||
        model.arch == LLM_ARCH_QWEN35MOE ||
        model.arch == LLM_ARCH_CLEF ||
        model.arch == LLM_ARCH_QWEN4EXP ||
        model.arch == LLM_ARCH_DEEPSEEK4 ||
        (model.arch == LLM_ARCH_DFLASH && model.hparams.dsv4_hc_mult > 0) ||
        model.arch == LLM_ARCH_NANBEIGE ||
        model.arch == LLM_ARCH_MINIMAX_01 ||
        model.arch == LLM_ARCH_MINIMAX_M3 ||
        model.arch == LLM_ARCH_HY_V4) {
        res = std::max<uint32_t>(n_tokens * 40, 32u * model.n_tensors());
    } else if (model.arch == LLM_ARCH_DFLASH && model.hparams.dflash_selector_rank > 0) {
        // DFlash2's convolutions and selector are shape work rather than matmuls,
        // so they cost ~8.6 nodes per tensor against ~5.9 for a plain DFlash draft
        res = std::max<uint32_t>(1024u, 12u*model.n_tensors());
    } else {
        res = std::max<uint32_t>(1024u, 8u*model.n_tensors());
        for (const auto & lora : model.loras) {
            res += lora->get_n_nodes();
        }
    }

    // every sampler builds n_outputs_max_per_seq chains, see llm_graph_context::build_sampling
    for (const auto & [seq_id, sampler] : sampling.samplers) {
        res += llama_sampler_backend_n_nodes(sampler) * cparams.n_outputs_max_per_seq;
    }

    if (cparams.training) {
        res *= 4;
    }

    return res;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    return static_cast<llm_graph_result *>(gf_res_reserve.get());
}

llm_graph_result * llama_context::get_gf_res_prev(int slot) {
    auto & res = gf_res_prev[slot];
    if (!res) {
        res.reset(new llm_graph_result(gf_res_reserve->get_max_nodes()));
    }
    return res.get();
}

llm_graph_result * llama_context::get_gf_res_pipe(int stage) {
    GGML_ASSERT(stage >= 0 && stage < (int) gf_res_pipe.size());
    auto & res = gf_res_pipe[stage];
    if (!res) {
        res.reset(new llm_graph_result(gf_res_reserve->get_max_nodes()));
    }
    return res.get();
}

bool llama_context::is_decode_sched(ggml_backend_sched_t backend) const {
    if (!backend) return false;
    if (backend == sched_dec.get()) return true;
    for (const auto & bucket : sched_dec_buckets) if (backend == bucket.get()) return true;
    return false;
}

size_t llama_context::decode_bucket_bytes(ggml_backend_t backend) const {
    size_t bytes = 0;
    for (const auto & bucket : sched_dec_buckets) if (bucket) bytes += ggml_backend_sched_get_buffer_size(bucket.get(), backend);
    return bytes;
}

int llama_context::gf_res_slot(const llama_ubatch & ubatch) const {

    const bool embd_same_graph = ubatch.embd == nullptr || cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP;
    if (sched_dec && embd_same_graph && n_outputs == ubatch.n_tokens && ubatch.n_tokens <= n_dec_max) {
        for (size_t k = 0; k < sched_dec_buckets.size(); ++k) {
            if (sched_dec_buckets[k] && ubatch.n_tokens == uint32_t(decode_bucket_rows[k])) return 3 + k;
        }
        return 2;
    }

    if (!sched_slot0) {
        return n_outputs > 0 ? 1 : 0;
    }

    if (!is_dflash_draft(model, cparams)) {
        return !ubatch.embd && n_outputs == 1 && ubatch.n_tokens <= n_dec_max ? 0 : 1;
    }
    return ubatch.embd ? 0 : 1;
}

ggml_backend_sched_t llama_context::sched_for_slot(int slot) const {
    GGML_ASSERT(slot >= 0 && slot < 8);
    if (slot >= 3) return sched_dec_buckets[slot - 3].get();

    if (slot == 2) {
        GGML_ASSERT(sched_dec);
        return sched_dec.get();
    }

    return slot == 0 && sched_slot0 ? sched_slot0.get() : sched.get();
}

// pack sampler outputs into as few sequences as possible before using sequences without samplers
static void ubatch_prepare_reserve(
              llama_ubatch                            & ubatch,
              uint32_t                                  n_outputs,
        const std::map<llama_seq_id, llama_sampler *> & samplers,
              uint32_t                                  n_outputs_max_per_seq) {
    const uint32_t n_seqs       = ubatch.n_seqs;
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;

    for (uint32_t s = 0; s < n_seqs; ++s) {
        for (uint32_t t = 0; t < n_seq_tokens; ++t) {
            const uint32_t i = s * n_seq_tokens + t;
            ubatch.n_seq_id[i] = 1;
            ubatch.seq_id[i] = &ubatch.seq_id_unq[s];
        }
    }

    // sequences with a sampler that fit in this ubatch
    std::vector<uint32_t> sampler_seqs;
    std::vector<bool> has_sampler(n_seqs, false);
    for (const auto & entry : samplers) {
        const llama_seq_id seq_id = entry.first;
        if (seq_id < 0 || (uint32_t) seq_id >= n_seqs) {
            continue;
        }

        sampler_seqs.push_back(seq_id);
        has_sampler[seq_id] = true;
    }

    uint32_t n_outputs_set = 0;

    const uint32_t n_outputs_per_seq = std::min(n_seq_tokens, n_outputs_max_per_seq);
    for (uint32_t s : sampler_seqs) {
        if (n_outputs_set >= n_outputs) {
            break;
        }

        for (uint32_t t = 0; t < n_outputs_per_seq && n_outputs_set < n_outputs; ++t) {
            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }

    // use sequences without samplers for any remaining outputs
    for (uint32_t t = 0; t < n_seq_tokens && n_outputs_set < n_outputs; ++t) {
        for (uint32_t s = 0; s < n_seqs && n_outputs_set < n_outputs; ++s) {
            if (has_sampler[s]) {
                continue;
            }

            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }
}

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes, uint32_t n_embd,
        ggml_backend_sched_t sched_override) {
    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);
    GGML_ASSERT(n_outputs >= 1 || (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && model.arch == LLM_ARCH_QWEN4EXP));

    if (n_tokens % n_seqs != 0) {
        n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs; // round to next multiple of n_seqs
        LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n", __func__, n_tokens, n_seqs, n_outputs);
    }

    ggml_backend_sched_t sched_cur = sched_override ? sched_override : (n_embd > 0 && sched_slot0 && is_dflash_draft(model, cparams) ? sched_slot0.get() : sched.get());

    ggml_backend_sched_reset(sched_cur);

    // when the scheduler is reset, we cannot reuse old graphs, so we reset the previous graph results
    for (auto & res : gf_res_prev) {
        if (res) {
            res->reset();
        }
    }
    for (auto & res : gf_res_pipe) {
        if (res) {
            res->reset();
        }
    }
    gf_res_prev_active.fill(nullptr);

    // store the n_outputs as it is, and restore it afterwards
    // TODO: not sure if needed, might simplify in the future by removing this
    const auto save_n_outputs = this->n_outputs;

    this->n_outputs = n_outputs;

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens/n_seqs, n_seqs, n_embd);

    ubatch_prepare_reserve(ubatch, n_outputs, sampling.samplers, cparams.n_outputs_max_per_seq);

    auto * res = gf_res_reserve.get();

    auto gparams = graph_params(sched_cur, res, ubatch, mctx, ctx_type_to_graph_type(cparams.ctx_type));
    gparams.t_draft_ring = t_draft_ring;

    res->reset();

    auto * gf = model.build_graph(gparams);

    // check the graph before scheduling: cross-backend copies break the producer chain that the check follows
    if (!hadamard_verified && gf && (!model.hdmd.rot.empty() || !model.hdmd.inv.empty())) {
        llama_verify_hadamard_graph(gf, model.hdmd.rot, model.hdmd.inv, moe_cache.get());
        hadamard_verified = true;
    }

    this->n_input_tensors = llama_graph_n_input_tensors(gf);
    this->n_outputs = save_n_outputs;

    // initialize scheduler with the specified graph
    if (split_only) {
        if (sizes) {
            ggml_backend_sched_reserve_size(sched_cur, gf, sizes);
        } else {
            ggml_backend_sched_split_graph(sched_cur, gf);
        }
    } else if (!ggml_backend_sched_reserve(sched_cur, gf)) {
        GGML_ASSERT(!sizes);
        LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
        return nullptr;
    }

    return gf;
}

llm_graph_params llama_context::graph_params(
                     ggml_backend_sched_t sched,
                         llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype,
                             size_t        token_offset) const {

    bool fa_assist = false;

    if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR && model.get_split_state_ud.n_devices == 6 && ubatch.n_seqs == 1 &&
            ubatch.n_tokens >= GGML_BACKEND_META_ASSIST_MIN_Q) {
        uint32_t n_kv = 0;
        if (memory && ubatch.n_seqs_unq > 0) {
            const llama_pos pos_max = memory->seq_pos_max(ubatch.seq_id_unq[0]);
            if (pos_max >= 0) {
                n_kv = uint32_t(pos_max) + 1;
            }
        }
        if (ubatch.pos != nullptr) {
            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                n_kv = std::max(n_kv, uint32_t(ubatch.pos[i*ubatch.n_pos]) + 1);
            }
        }
        fa_assist = n_kv >= GGML_BACKEND_META_ASSIST_MIN_KV;
    }

    const bool mtp_kv_only = n_outputs == 0 && cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
            gtype == LLM_GRAPH_TYPE_DECODER_MTP && model.arch == LLM_ARCH_QWEN4EXP;

    return {
        /*.arch        =*/ model.arch,
        /*.hparams     =*/ model.hparams,
        /*.cparams     =*/ cparams,
        /*.ubatch      =*/ ubatch,
        /*.gtype       =*/ gtype,
        /*.sched       =*/ sched,
        /*.backend_cpu =*/ backend_cpu,
        /*.cvec        =*/ cvec.get(),
        /*.loras       =*/ loras.get(),
        /*.mctx        =*/ mctx,
        /*.cross       =*/ &cross,
        /*.moe_cache   =*/ moe_cache.get(),
        /*.prec_policy =*/ &model.prec_policy,
        /*.hdmd        =*/ model.hdmd.rot.empty() ? nullptr : &model.hdmd,
        /*.samplers    =*/ sampling.samplers,
        /*.n_outputs   =*/ n_outputs,
        /*.cb          =*/ graph_get_cb(sched),
        /*.res         =*/ res,
        t_layer_inp_sink,
        embd_src_enable ? t_embd_src_sink : nullptr,
        layer_inp_sink_layers,

          (t_layer_inp_sink != nullptr || t_h_sink != nullptr) ? token_offset : 0,
        t_h_sink,
        (!h_sink_is_target && h_src_enable && embd_link && embd_link->t_h_sink_tgt != nullptr) ? embd_link->t_h_sink_tgt : nullptr,
        (!h_sink_is_target && h_src_enable && !h_src_cols.empty()) ? h_src_cols.data() : nullptr,
        (size_t) h_sink_offset,
        h_sink_is_target,
        h_sink_write,
        fa_assist,
        mtp_kv_only,
        draft_ring_active ? t_draft_ring : nullptr,
        draft_ring_ptop,
    };
}

void llama_context::graph_set_threads(bool batched) {
    int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
    }

    // set the number of threads for all the backends
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }
}

void llama_context::sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data) {
    // reallocating after the backend assignments changed is expected, trace only the unexpected ones
    if (backend_ids_changed) {
        return;
    }

    auto * lctx = static_cast<llama_context *>(user_data);

    if (graph_size_changed) {
        lctx->n_reallocs_diff++;
    } else {
        lctx->n_reallocs_same++;
    }

    LLAMA_LOG_INFO("%s: graph reallocation: nodes = %d (changed = %d), splits = %d, n_same = %d, n_diff = %d\n",
            __func__, ggml_graph_n_nodes(gf), graph_size_changed, ggml_backend_sched_get_n_splits(sched),
            lctx->n_reallocs_same, lctx->n_reallocs_diff);
}

ggml_status llama_context::graph_compute_impl(
     ggml_backend_sched_t sched,
            ggml_cgraph * gf,
                   bool   batched) {
    graph_set_threads(batched);

    copy_experts.reset();

    reserve_set_interval(is_decode_sched(sched), !batched);

    auto status = ggml_backend_sched_graph_compute_async(sched, gf);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }

    // fprintf(stderr, "splits: %d\n", ggml_backend_sched_get_n_splits(sched));

    return status;
}

ggml_backend_t llama_context::recurrent_replay_backend(const ggml_tensor * tensor) {
    auto * buft = ggml_backend_buffer_get_type(tensor->buffer);
    for (auto & backend : backends) {
        if (ggml_backend_get_default_buffer_type(backend.get()) == buft) {
            wait_submitted(backend.get());
            return backend.get();
        }
    }
    return nullptr;
}

void llama_context::recurrent_replay(const ggml_tensor * state, const ggml_tensor * log,
        uint32_t cell, uint32_t size, int width, int heads, int keep) {
    ggml_backend_t backend = recurrent_replay_backend(state);
    GGML_ASSERT(backend);
    if (!ggml_backend_dev_is_meta(ggml_backend_get_device(backend))) {
        using replay_fn = void (*)(ggml_backend_t, const ggml_tensor *, const ggml_tensor *,
                uint32_t, uint32_t, int, int, int);
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        auto fn = reg ? reinterpret_cast<replay_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_cuda_gdn_replay_row")) : nullptr;
        GGML_ASSERT(fn);
        fn(backend, state, log, cell, size, width, heads, keep);
        return;
    }

    const size_t ranks = ggml_backend_meta_dev_n_devs(ggml_backend_get_device(backend));
    GGML_ASSERT(ranks >= 1);
    using replay_fn = void (*)(ggml_backend_t, const ggml_tensor *, const ggml_tensor *,
            uint32_t, uint32_t, int, int, int);
    replay_fn fn = nullptr;
    for (size_t r = 0; r < ranks; ++r) {
        ggml_backend_t simple = ggml_backend_meta_simple_backend(backend, r);
        GGML_ASSERT(simple);
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(simple));
        auto candidate = reg ? reinterpret_cast<replay_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_cuda_gdn_replay_row")) : nullptr;
        GGML_ASSERT(candidate);
        if (fn && fn != candidate) {
            GGML_ABORT("%s: the ranks do not share one replay implementation", __func__);
        }
        fn = candidate;
    }
    for (size_t r = 0; r < ranks; ++r) {
        ggml_backend_t simple = ggml_backend_meta_simple_backend(backend, r);
        ggml_tensor * local_state = ggml_backend_meta_rank_tensor(state, r);
        ggml_tensor * local_log   = log ? ggml_backend_meta_rank_tensor(log, r) : nullptr;
        GGML_ASSERT(local_state);
        if (log) {
            GGML_ASSERT(local_log);
        }
        const int heads_local = width > 0 ? (int) (local_state->ne[0] / ((int64_t) width * width)) : 0;
        fn(simple, local_state, local_log, cell, size, width, heads_local, keep);
    }
}

void llama_context::wait_submitted(ggml_backend_t backend) {
    if (sched) {
        ggml_backend_sched_wait_submitted(sched.get(), backend);
    }
    if (sched_slot0) {
        ggml_backend_sched_wait_submitted(sched_slot0.get(), backend);
    }
    for (auto & bucket : sched_dec_buckets) if (bucket) ggml_backend_sched_wait_submitted(bucket.get(), backend);
    if (sched_dec) {
        ggml_backend_sched_wait_submitted(sched_dec.get(), backend);
    }
}

ggml_status llama_context::graph_compute(
            ggml_cgraph * gf,
                   bool   batched) {
    return graph_compute_impl(sched.get(), gf, batched);
}

bool llama_context::sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);

    // the slot maps of the MoE cache
    if (lctx->moe_cache && lctx->moe_cache->copy(backend, src, dst, graph)) {
        return true;
    }

    auto & st = lctx->copy_experts;

    // the ids must be computed before the split starts, so only the first node of the split is considered
    if (ggml_graph_n_nodes(graph) == 0) {
        return false;
    }
    const ggml_tensor * node = ggml_graph_node(graph, 0);
    if (node->op != GGML_OP_MUL_MAT_ID || node->src[0] != dst) {
        return false;
    }

    const ggml_tensor * ids = node->src[2];
    if (ggml_nelements(ids) == 0) {
        return true;
    }

    const int64_t n_expert    = src->ne[2];
    const size_t  expert_size = src->nb[2];

    if (ids != st.ids || (int64_t) st.used.size() != n_expert) {
        st.ids_data.resize(ggml_nbytes(ids)/sizeof(int32_t));
        ggml_backend_tensor_get_async(backend, ids, st.ids_data.data(), 0, ggml_nbytes(ids));
        ggml_backend_synchronize(backend);

        st.used.assign(n_expert, false);
        for (int64_t i1 = 0; i1 < ids->ne[1]; i1++) {
            for (int64_t i0 = 0; i0 < ids->ne[0]; i0++) {
                const int32_t id = st.ids_data[i1*ids->nb[1]/sizeof(int32_t) + i0*ids->nb[0]/sizeof(int32_t)];
                GGML_ASSERT(id >= 0 && id < n_expert);
                st.used[id] = true;
            }
        }

        st.ids = ids;
    }

    // group consecutive experts and copy them together
    for (int64_t first = 0; first < n_expert; ) {
        if (!st.used[first]) {
            first++;
            continue;
        }
        int64_t last = first;
        while (last + 1 < n_expert && st.used[last + 1]) {
            last++;
        }

        // the experts in the MoE cache are copied from device memory, the others are uploaded
        int64_t next = first;
        for (int64_t e = first; e <= last && lctx->moe_cache; ) {
            const int64_t n = lctx->moe_cache->copy_experts(backend, src, dst, e, last);
            if (n == 0) {
                e++;
                continue;
            }
            if (next < e) {
                ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + next*expert_size, next*expert_size, (e - next)*expert_size);
            }
            e   += n;
            next = e;
        }

        // copy a bit extra to ensure there are no NaNs in the padding of the last expert, this is necessary for MMQ in the CUDA backend
        const size_t offset  = next*expert_size;
        const size_t padding = last < n_expert - 1 ? std::min<size_t>(expert_size, 512) : 0;
        const size_t size    = (last + 1 - next)*expert_size + padding;
        if (size > 0) {
            ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + offset, offset, size);
        }

        first = last + 1;
    }

    return true;
}

llm_graph_cb llama_context::graph_get_cb(ggml_backend_sched_t sched) const {
    return [&, sched](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        if (model.domain_pipeline && il >= 0 && strcmp(name, "hc_member_scatter") == 0) {
            for (const auto & backend : backends) {
                if (ggml_backend_get_device(backend.get()) == model.dev_layer(il)) {
                    ggml_backend_sched_set_tensor_backend(sched, cur, backend.get());
                    return;
                }
            }
            GGML_ABORT("missing destination backend for device set scatter");
        }

        // - norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // - force the last op of the layer on the specified backend to avoid running it on the backend of the next layer due to scheduling
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = model.n_gpu_layers() > model.hparams.n_layer_all;
        if (ubatch.n_tokens < 32 || full_offload) {
            if (il != -1 && (strcmp(name, "norm") == 0 || strcmp(name, "l_last") == 0)) {
                const auto & dev_layer = model.dev_layer(il);
                for (const auto & backend : backends) {
                    if (ggml_backend_get_device(backend.get()) == dev_layer) {
                        if (ggml_backend_supports_op(backend.get(), cur)) {
                            ggml_backend_sched_set_tensor_backend(sched, cur, backend.get());
                        }
                    }
                }
            }
        }
    };
}

//
// state save/load
//

class llama_io_write_dummy : public llama_io_write_i {
public:
    llama_io_write_dummy(bool skip_tensors) : skip_tensors(skip_tensors) {}

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_tensor(ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        if (skip_tensors) {
            return;
        }

        size_written += size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    const bool skip_tensors;

    size_t size_written = 0;
};

class llama_io_write_host : public llama_io_write_i {
public:
    llama_io_write_host(
            uint8_t * p, size_t len) : ptr(p), buf_size(len) {}

    ~llama_io_write_host() {
        // TODO: add backend support to batch tensor_get? or some other way to speed this up
        for (const auto & winfo : winfos) {
            ggml_backend_tensor_get(winfo.tensor, winfo.ptr, winfo.offset, winfo.size);
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});

        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;
};

class llama_io_read_host : public llama_io_read_i {
public:
    llama_io_read_host(const uint8_t * p, size_t len) : ptr(p), buf_size(len) {}

    ~llama_io_read_host() {
        // flush the reads
        for (const auto & rinfo : rinfos) {
            ggml_backend_tensor_set(rinfo.tensor, rinfo.ptr, rinfo.offset, rinfo.size);
        }
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});

        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void discard() override {
        rinfos.clear();
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;
};

class llama_io_write_file : public llama_io_write_i {
public:
    llama_io_write_file(llama_file * f) : file(f) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        write(temp_buffer.data(), temp_buffer.size());
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    llama_file * file;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_file : public llama_io_read_i {
public:
    llama_io_read_file(llama_file * f) : file(f) {}

    void read(void * dst, size_t size) override {

        const size_t pos = file->tell();
        if (pos > file->size() || size > file->size() - pos) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        file->read_raw(dst, size);
        size_read += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        read(temp_buffer.data(), size);
        ggml_backend_tensor_set(tensor, temp_buffer.data(), offset, size);
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    llama_file * file;
    size_t size_read = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_write_device : public llama_io_write_i {
public:
    llama_io_write_device(uint8_t * p, size_t len, llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs)  {
    }

    ~llama_io_write_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += winfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                  2*mbuf.n_tensors*ggml_tensor_overhead(),
                  NULL,
                  true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
            mbuf.cpy.reserve(mbuf.n_tensors);
        }

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            GGML_ASSERT(winfo.size % ggml_type_size(winfo.tensor->type) == 0);
            const int64_t n = winfo.size/ggml_type_size(winfo.tensor->type)*ggml_blck_size(winfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d      (mbuf.ctx.get(), winfo.tensor, n, winfo.offset));
            mbuf.cpy.push_back(ggml_new_tensor_1d(mbuf.ctx.get(), winfo.tensor->type, n));
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            auto & mbuf_cur = mbufs[buft];

            bool need_alloc = false;

            need_alloc = need_alloc || (!mbuf_cur.buf);
            need_alloc = need_alloc || (mbuf_cur.org.size() != mbuf.org.size());
            need_alloc = need_alloc || (mbuf_cur.total_size != mbuf.total_size);

            if (!need_alloc) {
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    auto * org0 = mbuf_cur.org[i];
                    auto * org1 = mbuf.org[i];

                    if (!ggml_are_same_shape(org0, org1)) {
                        need_alloc = true;
                        break;
                    }

                    if (org0->view_src != org1->view_src || org0->view_offs != org1->view_offs) {
                        need_alloc = true;
                        break;
                    }
                }
            }

            if (need_alloc) {
                if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                    mbuf_cur = std::move(mbuf);

                    mbuf_cur.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(mbuf_cur.ctx.get(), buft));

                    LLAMA_LOG_INFO("%s: allocated '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);
                } else {
                    //LLAMA_LOG_INFO("%s: reallocating tensors in '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);

                    // save the old buffer and allocate the new tensors in it
                    auto buf = std::move(mbuf_cur.buf);

                    mbuf_cur = std::move(mbuf);

                    ggml_tallocr talloc = ggml_tallocr_new(buf.get());

                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_view_init(mbuf_cur.org[i]);
                        ggml_tallocr_alloc(&talloc, mbuf_cur.cpy[i]);
                    }

                    mbuf_cur.buf = std::move(buf);
                }
            }

            for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                ggml_backend_tensor_copy(mbuf_cur.org[i], mbuf_cur.cpy[i]);
            }
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;

    llama_memory_buffers & mbufs;
};

class llama_io_read_device : public llama_io_read_i {
public:
    llama_io_read_device(const uint8_t * p, size_t len, const llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs) {
    }

    ~llama_io_read_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += rinfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                  mbuf.n_tensors*ggml_tensor_overhead(),
                  NULL,
                  true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
        }

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            GGML_ASSERT(rinfo.size % ggml_type_size(rinfo.tensor->type) == 0);
            const int64_t n = rinfo.size/ggml_type_size(rinfo.tensor->type)*ggml_blck_size(rinfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d(mbuf.ctx.get(), rinfo.tensor, n, rinfo.offset));

            ggml_backend_view_init(mbuf.org.back());
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            const auto & mbuf_cur = mbufs.at(buft);

            if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                GGML_ABORT("%s: memory buffer mismatch\n", __func__);
            }

            if (mbuf_cur.n_tensors == mbuf.n_tensors) {
                // an equal tensor count does not imply the same chunking, e.g. save ranges [2,1] vs restore runs [1,2]
                bool same_chunking = true;
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    if (ggml_nbytes(mbuf_cur.cpy[i]) != ggml_nbytes(mbuf.org[i])) {
                        same_chunking = false;
                        break;
                    }
                }

                if (same_chunking) {
                    // same chunking: copy 1:1 by index
                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_tensor_copy(mbuf_cur.cpy[i], mbuf.org[i]);
                    }
                    continue;
                }
            }

            // different chunking: copy the write-side data (mbuf_cur.cpy) into the read-side targets (mbuf.org)
            // with a byte cursor. Write and read enumerate the same logical data in the same order but may chunk
            // it differently (even with an equal number of tensors), so copy across tensor boundaries rather than
            // 1:1 by index.
            const size_t total = mbuf_cur.total_size;

            ggml_init_params params_scratch = {
                  2*(mbuf_cur.cpy.size() + mbuf.org.size())*ggml_tensor_overhead(),
                  NULL,
                  true,
            };
            ggml_context * ctx_scratch = ggml_init(params_scratch);

            size_t src_pos  = 0;
            size_t dst_pos  = 0;
            size_t src_j    = 0;
            size_t dst_i    = 0;
            size_t src_base = 0;
            size_t dst_base = 0;

            while (src_pos < total) {
                const auto & src_t = mbuf_cur.cpy[src_j];
                const auto & dst_t = mbuf.org[dst_i];

                const size_t src_size = ggml_nbytes(src_t);
                const size_t dst_size = ggml_nbytes(dst_t);

                const size_t src_off  = src_pos - src_base;
                const size_t dst_off  = dst_pos - dst_base;

                const size_t n_copy = std::min(src_size - src_off, dst_size - dst_off);

                GGML_ASSERT(n_copy % ggml_type_size(src_t->type) == 0);
                const int64_t n_el = n_copy / ggml_type_size(src_t->type) * ggml_blck_size(src_t->type);

                auto * src_v = ggml_view_1d(ctx_scratch, src_t, n_el, src_off);
                ggml_backend_view_init(src_v);
                auto * dst_v = ggml_view_1d(ctx_scratch, dst_t, n_el, dst_off);
                ggml_backend_view_init(dst_v);

                ggml_backend_tensor_copy(src_v, dst_v);

                src_pos += n_copy;
                dst_pos += n_copy;

                if (src_pos - src_base == src_size) {
                    src_base = src_pos;
                    ++src_j;
                }
                if (dst_pos - dst_base == dst_size) {
                    dst_base = dst_pos;
                    ++dst_i;
                }
            }

            GGML_ASSERT(src_pos == total && dst_pos == total);
            // any tensors left unvisited hold no data
            for (size_t i = src_j; i < mbuf_cur.cpy.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf_cur.cpy[i]) == 0);
            }
            for (size_t i = dst_i; i < mbuf.org.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf.org[i]) == 0);
            }

            ggml_free(ctx_scratch);
        }

        GGML_ASSERT(buf_size == 0);
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});
    }

    void discard() override {
        rinfos.clear();
        buf_size = 0;
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;

    const llama_memory_buffers & mbufs;
};

size_t llama_context::state_get_size() {
    llama_io_write_dummy io(false);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    llama_io_write_host io(dst, size);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    llama_io_read_host io(src, size);
    try {
        return state_read_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io.discard();
        return 0;
    }
}

static constexpr uint32_t io_magic = 0xaf143cd8;

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_io_write_dummy io(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_write_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        io = std::make_unique<llama_io_write_device>(dst, size, mem_storage[seq_id]);
    } else {
        io = std::make_unique<llama_io_write_host>(dst, size);
    }

    try {
        io->write(&io_magic, sizeof(io_magic));
        io->write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_read_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        // create a temporary io to read the magic and the src seq_id
        io = std::make_unique<llama_io_read_host>(src, size);

        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        GGML_ASSERT(mem_storage.find(seq_id_read) != mem_storage.end());

        io = std::make_unique<llama_io_read_device>(src, size, mem_storage[seq_id_read]);
    } else {
        io = std::make_unique<llama_io_read_host>(src, size);
    }

    try {
        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        return state_seq_read_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io->discard();
        return 0;
    }
}

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io( &file);
        const size_t n_read = state_read_data(io);

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_write_data(io);

    return true;
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (tokens_out == nullptr) {
            const size_t n_token_max = (file.size() - file.tell()) / sizeof(llama_token);
            if (n_token_count > n_token_max) {
                LLAMA_LOG_ERROR("%s: token count in sequence state file exceeds the file size! %u > %zu\n", __func__, n_token_count, n_token_max);
                return 0;
            }

            *n_token_count_out = n_token_count;
            return file.tell();
        }

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return 0;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t state_size = file.size() - file.tell();
        llama_io_read_file io(&file);
        const size_t nread = state_seq_read_data(io, seq_id, 0);
        if (!nread) {
            LLAMA_LOG_ERROR("%s: failed to restore sequence state\n", __func__);
            return 0;
        }
        GGML_ASSERT(nread <= state_size);
        GGML_ASSERT(nread + sizeof(uint32_t) * 3 + sizeof(llama_token) * *n_token_count_out == file.tell());
    }

    return file.tell();
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_STATE_SEQ_MAGIC);
    file.write_u32(LLAMA_STATE_SEQ_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_seq_write_data(io, seq_id, 0);

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());

    return res;
}

size_t llama_context::state_write_data(llama_io_write_i & io) {
    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    ggml_backend_sched_pipeline_advance(sched.get());

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    if (memory != nullptr) {
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    ggml_backend_sched_pipeline_advance(sched.get());

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    if (memory) {
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        memory->state_read(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {

    ggml_backend_sched_pipeline_advance(sched.get());

    if (memory) {
        memory->state_write(io, seq_id, flags);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {

    ggml_backend_sched_pipeline_advance(sched.get());

    if (memory) {
        memory->state_read(io, seq_id, flags);
    }

    return io.n_bytes();
}

//
// perf
//

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    data.n_reallocs_same = n_reallocs_same;
    data.n_reallocs_diff = n_reallocs_diff;

    return data;
}

void llama_context::perf_reset() {
    t_start_us  = ggml_time_us();
    t_eval_us   = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;

    // note: the reallocation counters are not reset - they track the lifetime totals for this context
}

llama_memory_breakdown llama_context::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> ret;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ret[buft].model += size;
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (moe_cache) {
        for (const auto & [buft, size] : moe_cache->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (buf_draft_vocab) {
        auto * buft = ggml_backend_buffer_get_type(buf_draft_vocab.get());
        ggml_tensor * tensors[] = { cparams.draft_vocab_head, cparams.draft_vocab_ids };
        ret[buft].context += model.hparams.no_alloc ? ggml_backend_buft_get_alloc_size_n(buft, tensors, 2) :
            ggml_backend_buffer_get_size(buf_draft_vocab.get());
    }
    if (model.hparams.no_alloc && t_layer_inp_sink != nullptr) {
        auto buft = ggml_backend_buffer_get_type(t_layer_inp_sink->buffer);
        ggml_tensor * tensors[] = { t_layer_inp_sink };
        ret[buft].context += ggml_backend_buft_get_alloc_size_n(buft, tensors, 1);
    }
    if (model.hparams.no_alloc) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute         += backend_buf_exp_size[i] + backend_buf_decode_size[i];
            ret[buft].compute_prefill += backend_buf_exp_size[i];
            ret[buft].compute_decode  += backend_buf_decode_size[i];
        }
    } else {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            const size_t prefill = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            const size_t decode  = (sched_slot0 ? ggml_backend_sched_get_buffer_size(sched_slot0.get(), backend) : 0)
                                 + (sched_dec ? ggml_backend_sched_get_buffer_size(sched_dec.get(), backend) + decode_bucket_bytes(backend) : 0);
            ret[buft].compute         += prefill + decode;
            ret[buft].compute_prefill += prefill;
            ret[buft].compute_decode  += decode;
        }
    }
    return ret;
}

void llama_context::comm_connect() {
    if (comm_ne_allreduce <= 0) {
        return;
    }
    for (ggml_backend_t backend : backend_ptrs) {
        if (ggml_backend_dev_is_meta(ggml_backend_get_device(backend))) {
            ggml_backend_meta_comm_connect(backend, comm_ne_allreduce, comm_ne_reduce_scatter);
        }
    }
}

const std::vector<std::pair<std::string, ggml_tensor *>> & llama_context::get_memory_tensors() const {
    return memory_tensors;
}

bool llama_rebind_transition::outer_record(size_t entry_index, llama_context & pp, llama_context & resident_ctx, const frame_ops & plan, bool validate) {
    if (!usable() || !read_ || entry_index > 1 || &pp == &resident_ctx || !plan.admit || !plan.snapshot || !plan.prepare_target || !plan.validate || !plan.commit) return false;
    auto * open_pool = dynamic_cast<llama_memory_hybrid_idx *>(pp.get_memory());
    auto * base_section = dynamic_cast<llama_memory_hybrid_idx *>(resident_ctx.get_memory());
    if (!open_pool || !base_section) return false;
    struct frame_state {
        llama_context * contexts[2];
        llama_memory_hybrid_idx * memory[2];
        const frame_ops & plan;
        llama_rebind_transition & task_control;
        llama_rebind_verify::mirror mirror;
        static bool read(void * opaque, size_t rank, size_t offset, unsigned char * dst, size_t count) {
            auto & t = static_cast<frame_state *>(opaque)->task_control;
            return rank < t.owners_.size() && t.read_(t.owners_[rank], offset, dst, count);
        }
        bool validate;
        static bool finish_target(frame_state & s, size_t index) {
            auto & src = *s.contexts[1 - index];
            auto & dst = *s.contexts[index];
            if (!s.plan.prepare_target(s.plan.user, src, dst)) {
                return false;
            }
            return true;
        }
        static bool admit_source(frame_state & s, size_t index) {
            s.contexts[index]->synchronize();
            s.contexts[1 - index]->synchronize();
            if (!s.plan.admit(s.plan.user, *s.contexts[index], *s.contexts[1 - index])) return false;
            return true;
        }
        static bool verify_target(frame_state & s, size_t index) {
            auto & src = *s.contexts[1 - index];
            auto & dst = *s.contexts[index];
            auto & t = s.task_control;
            const bool accepted = !s.validate || (s.mirror.validate(t.pending_cells[index], t.rank_cols, frame_state::read, &s) &&
                    s.plan.validate(s.plan.user, src, dst));
            if (!accepted) {
                return false;
            }
            return true;
        }
        static bool adopt_metadata(frame_state & s, size_t index) {
            if (!s.memory[1 - index]->move_metadata(*s.memory[index])) {
                return false;
            }
            return true;
        }
        static bool snapshot_source(frame_state & s, size_t index) {
            s.task_control.status_bits |= 2u;
            if (!s.plan.snapshot(s.plan.user, *s.contexts[index], *s.contexts[1 - index])) {
                return false;
            }
            return true;
        }
        static bool commit_target(frame_state & s, size_t index) {
            auto & src = *s.contexts[1 - index];
            auto & dst = *s.contexts[index];
            if (!s.plan.commit(s.plan.user, src, dst)) {
                LLAMA_LOG_ERROR("update of context %zu was rejected\n", index);
                return false;
            }
            return true;
        }
        static bool inspect_source(frame_state & s, size_t index) {
            auto & t = s.task_control;
            const bool captured = !s.validate || s.mirror.snapshot(t.pending_cells[index], t.admitted_reference_bytes_, frame_state::read, &s);
            const bool accepted = captured && (!s.validate || s.mirror.validate(t.pending_cells[index], t.rank_cols, frame_state::read, &s));
            if (!accepted) {
                return false;
            }
            return true;
        }
        static bool apply(void * ptr, size_t index, unsigned stage) {
            auto & state = *static_cast<frame_state *>(ptr);
            if (stage == 0) {
                if (!admit_source(state, index)) return false;
                if (!snapshot_source(state, index)) return false;
                if (!inspect_source(state, index)) return false;
                if (!adopt_metadata(state, index)) return false;
                return true;
            }
            if (!finish_target(state, index)) return false;
            if (!verify_target(state, index)) return false;
            if (!commit_target(state, index)) return false;
            return true;
        }
    } state{{&pp, &resident_ctx}, {open_pool, base_section}, plan, *this, {}, validate};
    if (entry_index == active()) return true;
    bool shared_row = false;
    if (entry_index == 0 && !validate && active() == 1 && base_section->open_node(resident_ctx.get_cparams().n_seq_max)) {
        shared_row = true;
    }
    return switch_to(entry_index,
            [](void * v, size_t index) { return frame_state::apply(v, index, 0); },
            [](void * v, size_t index) { return frame_state::apply(v, index, 1); }, &state, shared_row);
}

int llama_rebind_transition::decode(size_t entry_index, llama_context & pp, llama_context & resident_ctx,
        const llama_batch & batch, const frame_ops & plan) {
    if (!outer_record(entry_index, pp, resident_ctx, plan)) return -1;
    return (entry_index == 0 ? pp : resident_ctx).decode(batch);
}

void llama_single_cell(llama_model & model, uint32_t ubatch, size_t members) {
    GGML_ASSERT(ubatch && members);

    const uint32_t cap = std::min<uint32_t>(ubatch, 256u);
    const size_t share = 1 + (ubatch - 1) / members;
    uint32_t rows = 1;
    while (rows < share && rows < cap && rows <= ubatch / 2) rows *= 2;
    model.full_point = std::min<uint32_t>(cap, rows < share ? ubatch : rows);
}

bool llama_current_index::small_block(llama_context & draft, void * driver, saved_frame prepare, saved_frame commit) {
    if (!state || !state->mtp_rows || !state->task_control.usable() || state->draft || !prepare || !commit ||
        draft.get_cparams().ctx_type != LLAMA_CONTEXT_TYPE_MTP) return false;
    auto & resident_ctx = *state->entry_list[1].ctx;
    if (state->task_control.active() != 0 || !resident_ctx.enable_h_nextn_sink(true, state->mtp_rows) ||
        !resident_ctx.link_h_nextn(&draft) || !state->entry_list[0].ctx->bind_mtp_prefill_mirror(resident_ctx)) return false;
    llama_set_embeddings_nextn(state->entry_list[0].ctx.get(), true, false);
    state->draft = &draft;
    state->driver = driver;
    state->pre_call = prepare;
    state->post_call = commit;
    return true;
}

bool llama_current_index::fixed_group(size_t entry_index, bool validate) {
    if (!state || !state->task_control.usable() || entry_index > 1) return false;
    using callback = llama_rebind_transition::context_step;
    const callback edge_step = [](void *, llama_context &, llama_context &) { return true; };
    const callback admit = [](void * opaque, llama_context & src, llama_context & dst) {
        auto & s = *static_cast<impl *>(opaque);
        return !s.draft || (s.draft->saved_slot() && s.pre_call(s.driver, src, dst, *s.draft));
    };
    const callback snapshot = [](void * opaque, llama_context & src, llama_context &) {
        auto & s = *static_cast<impl *>(opaque);
        const bool base_mark = &src == s.entry_list[1].ctx.get();

        for (const auto & bp : src.get_backends()) {
            if (!bp) continue;
            auto b = bp.get();
            const auto dev = ggml_backend_get_device(b);
            if (ggml_backend_dev_is_meta(dev)) {
                for (size_t r = 0; r < ggml_backend_meta_dev_n_devs(dev); ++r) {
                    ggml_backend_synchronize(ggml_backend_meta_simple_backend(b, r));
                }
                ggml_backend_meta_reset_graphs(b);
            } else {
                ggml_backend_synchronize(b);
            }
        }
        if (!base_mark) {
            std::vector<ggml_backend_buffer_t> current;
            for (auto backend : s.shared_backends) {
                if (!backend) return false;
                current.push_back(ggml_backend_sched_get_buffer(src.get_sched(), backend));
            }
            if (!s.task_control.set_external_scratch(current)) return false;
            s.current_record = std::move(current);
        } else {
            using reserve_fn = bool (*)(ggml_backend_dev_t const *, size_t, bool, ggml_backend_buffer_t const *, const void *, uint64_t);
            const auto reg = ggml_backend_dev_backend_reg(s.devices.front());
            const auto release = reinterpret_cast<reserve_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_reserve_buffers"));
            if (!release || !release(s.devices.data(),s.devices.size(),false,nullptr,&s,s.record_epoch)) return false;
        }
        using reset_fn = void (*)(ggml_backend_t);
        const auto reg = ggml_backend_dev_backend_reg(s.devices.front());
        const auto reset = reinterpret_cast<reset_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_reset_narrow_scans"));
        if (!reset) return false;
        for (auto b : s.shared_backends) if (b) reset(b);
        return s.inner_row(s.entry_list[base_mark ? 1 : 0], true);
    };
    const callback prepare_target = [](void * opaque, llama_context &, llama_context & dst) {
        auto & s = *static_cast<impl *>(opaque);
        const bool use_async = s.apply_item != nullptr && s.wait_item != nullptr;
        auto finish = [&](ggml_tensor * t) {
            if (!t) {
                return false;
            }
            if (ggml_nelements(t) == 0 || t->view_src) return true;
            if (!t->buffer || !t->data) {
                return false;
            }
            auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer));
            if ((t->flags & GGML_TENSOR_FLAG_EXPERT) &&
                    ggml_backend_buffer_get_type(t->buffer) != ggml_backend_dev_buffer_type(dev)) {
                auto end_item = s.end_item;
                if (!end_item) {
                    auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
                    end_item = reg ? reinterpret_cast<impl::end_item_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_mark_tensors")) : nullptr;
                }
                if (!end_item || !end_item(t)) {
                    return false;
                }
                return true;
            }
            auto fn = use_async ? s.apply_item : nullptr;
            if (!fn) {
                auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
                fn = reg ? reinterpret_cast<impl::finish_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_finish_sync")) : nullptr;
            }
            if (!fn || !s.mark_item || !fn(t) || !s.mark_item(t->buffer, true)) {
                return false;
            }
            return true;
        };
        auto * memory = dynamic_cast<llama_memory_hybrid_idx *>(dst.get_memory());
        if (!memory) return false;
        memory->get_mem_attn()->open_cell();
        if (auto * idx = memory->get_mem_idx()) idx->open_cell();
        for (const auto & ref : llama_common_section(dst, nullptr)) {
            auto * t = const_cast<ggml_tensor *>(ref.tensor);
            if (t->view_src || (t == dst.get_model().per_layer_tok_embd && dst.get_model().ple_reader)) continue;
            if (!(t->flags & GGML_TENSOR_FLAG_EXPERT) && t->buffer && ggml_backend_buft_is_device_mapped(ggml_backend_buffer_get_type(t->buffer))) continue;
            if (t == dst.get_model().tok_embd && t->buffer && ggml_backend_buffer_is_host(t->buffer)) continue;
            if (!t->buffer) return false;
            if (!ggml_backend_buffer_is_meta(t->buffer)) {
                if (!finish(t)) return false;
                continue;
            }
            auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer));
            if (!dev || !ggml_backend_dev_is_meta(dev)) return false;
            for (size_t r = 0; r < ggml_backend_meta_dev_n_devs(dev); ++r) {
                if (!finish(ggml_next_column(t, r))) return false;
            }
        }
        if (use_async) {
            for (auto dev : s.devices) {
                if (dev && !s.wait_item(dev)) return false;
            }
        }
        return true;
    };
    const callback commit = [](void * opaque, llama_context &, llama_context & dst) {
        auto & s = *static_cast<impl *>(opaque);
        const bool default_sample = (s.entry_list[1].ctx.get() == &dst);
        bool finished = false;
        for (auto & p : s.entry_list) {
            if (p.ctx.get() == &dst) {
                finished = !p.model->single_cell || p.model->open_record();
                break;
            }
        }
        if (!finished) {
            return false;
        }
        if (!s.devices.empty()) {
            auto * reg = ggml_backend_dev_backend_reg(s.devices.front());
            if (reg) {
                using set_ext_fn    = void (*)(ggml_backend_t, bool);
                using reserve_all_fn = bool (*)(ggml_backend_dev_t const *, size_t, bool, ggml_backend_buffer_t const *, const void *, uint64_t);
                auto set_ext    = reinterpret_cast<set_ext_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_expert_maintain_external"));
                auto reserve_all = reinterpret_cast<reserve_all_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_reserve_buffers"));
                for (ggml_backend_t b : s.shared_backends) {
                    if (b) {
                        if (set_ext) set_ext(b, default_sample);
                    }
                }

                auto & next = s.entry_list[default_sample ? 1 : 0];
                if ((default_sample || next.observed) && !s.inner_row(next, false)) return false;
                if (default_sample && reserve_all) {
                    if (!reserve_all(s.devices.data(), s.devices.size(), true, s.current_record.data(), &s, ++s.record_epoch)) {
                        return false;
                    }
                }
            }
        }
        ggml_backend_meta_set_across_relay(default_sample);
        return !s.draft || s.post_call(s.driver, *s.entry_list[default_sample ? 0 : 1].ctx, dst, *s.draft);
    };
    return state->task_control.outer_record(entry_index, *state->entry_list[0].ctx, *state->entry_list[1].ctx,
            {admit, snapshot, prepare_target, edge_step, commit, state.get()}, validate);
}

int llama_current_index::decode(size_t entry_index, const llama_batch & batch) {
    if (!fixed_group(entry_index)) return -1;
    return state->entry_list[entry_index].ctx->decode(batch);
}

size_t llama_current_index::default_frame() const {
    return state && state->task_control.usable() ? state->task_control.active() : 0;
}

llama_context * llama_current_index::current_sample(size_t entry_index) const {
    return state && state->task_control.usable() && entry_index < 2 ? state->entry_list[entry_index].ctx.get() : nullptr;
}

size_t llama_current_index::request_index(size_t count) const {
    return (uint64_t(count) >> 1) >= llama_n_ubatch(current_sample(0)) ? 0 : 1;
}

uint32_t llama_current_index::batch_limit() const {
    const auto * ctx = active_context();
    if (!ctx) return 0;
    const uint32_t rows = ctx->get_model().full_point;
    return rows ? std::min(rows, ctx->n_batch()) : ctx->n_batch();
}

bool llama_current_index::has_mtp() const {
    return state && state->draft != nullptr;
}

llama_context * llama_current_index::current_field() const {
    return state && state->task_control.usable() ? state->entry_list[1].ctx.get() : nullptr;
}

llama_context * llama_current_index::active_context() const {
    return state && state->task_control.usable() ? state->entry_list[state->task_control.active()].ctx.get() : nullptr;
}

//
// training
//

static void llama_set_param(struct ggml_tensor * tensor, llama_opt_param_filter param_filter, void * userdata) {
    if (!tensor || tensor->type != GGML_TYPE_F32) {
        return;
    }
    if (!param_filter(tensor, userdata)) {
        return;
    }
    if (strcmp(tensor->name, "token_embd.weight") == 0) {
        return; // FIXME
    }
    if (strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return; // FIXME
    }
    ggml_set_param(tensor);
}

void llama_context::opt_init(struct llama_model * model, struct llama_opt_params lopt_params) {
    GGML_ASSERT(!opt_ctx);
    model->hparams.n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();
    const uint32_t n_batch     = std::min(this->n_batch(),  model->hparams.n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(model->hparams.n_ctx_train % n_batch  == 0);
    GGML_ASSERT(n_batch                    % n_ubatch == 0);

    if (cparams.flash_attn) {
        LLAMA_LOG_INFO("%s: disabling flash attention, FLASH_ATTN_EXT has no backward pass\n", __func__);
        cparams.flash_attn = false;

        if (memory) {
            memory->set_kq_range_allowed(false);
        }
    }

    // gradients cannot flow through the KV cache, so the attention reads the K and V of the current ubatch directly
    if (n_ubatch == cparams.n_ctx) {
        cparams.training = true;
    } else {
        LLAMA_LOG_WARN("%s: n_ubatch (%u) != n_ctx (%u), the K and V projections will not receive gradients\n", __func__, n_ubatch, cparams.n_ctx);
    }

    // the training graph is different, need to reserve again
    sched_need_reserve = true;
    sched_reserve();

    ggml_opt_params opt_params = ggml_opt_default_params(sched.get(), GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_ctx = ggml_opt_init(opt_params);

    llama_opt_param_filter param_filter = lopt_params.param_filter;
    void * param_filter_ud              = lopt_params.param_filter_ud;

  //llama_set_param(model->tok_embd,        param_filter, param_filter_ud); // FIXME
    llama_set_param(model->type_embd,       param_filter, param_filter_ud);
    llama_set_param(model->pos_embd,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm_b,      param_filter, param_filter_ud);
    llama_set_param(model->output_norm,     param_filter, param_filter_ud);
    llama_set_param(model->output_norm_b,   param_filter, param_filter_ud);
    llama_set_param(model->output,          param_filter, param_filter_ud);
    llama_set_param(model->output_b,        param_filter, param_filter_ud);
    llama_set_param(model->output_norm_enc, param_filter, param_filter_ud);
    llama_set_param(model->cls,             param_filter, param_filter_ud);
    llama_set_param(model->cls_b,           param_filter, param_filter_ud);
    llama_set_param(model->cls_out,         param_filter, param_filter_ud);
    llama_set_param(model->cls_out_b,       param_filter, param_filter_ud);
    llama_set_param(model->cls_norm,        param_filter, param_filter_ud);

    for (struct llama_layer & layer : model->layers) {
        for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
            llama_set_param(reinterpret_cast<struct ggml_tensor **>(&layer)[i], param_filter, param_filter_ud);
        }
    }
}

void llama_context::opt_epoch_iter(
        ggml_opt_dataset_t               dataset,
        ggml_opt_result_t                result,
        const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & labels_sparse,
        llama_batch                    & batch,
        ggml_opt_epoch_callback          callback,
        bool                             train,
        int64_t                          idata_in_loop,
        int64_t                          ndata_in_loop,
        int64_t                          t_loop_start) {
    GGML_ASSERT(opt_ctx);
    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.n_tokens = n_batch;
        for (uint32_t pos_batch = 0; pos_batch < n_batch; ++pos_batch) {
            batch.token   [pos_batch]    = tokens[pos_ctx + pos_batch];
            batch.pos     [pos_batch]    = pos_ctx + pos_batch;
            batch.n_seq_id[pos_batch]    = 1;
            batch.seq_id  [pos_batch][0] = 0;
            batch.logits  [pos_batch]    = true;
        }

        // TODO: use llama_batch_ext here
        {
            llama_batch_compat compat(this, batch);
            if (!balloc->init(*compat.batch_ext, model.vocab, true)) {
                LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
                return;
            }
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;

        embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            GGML_ABORT("TODO: handle this error");
        };

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            const int slot = gf_res_slot(ubatch);

            auto * res = get_gf_res_prev(slot);

            const auto gparams = graph_params(sched_for_slot(slot), res, ubatch, mctx.get(), ctx_type_to_graph_type(cparams.ctx_type));

            // the optimizer graph is allocated outside sched, so the next decode must rebuild
            gf_res_prev_active.fill(nullptr);
            res->reset();

            auto * gf = model.build_graph(gparams);

            struct ggml_context * ctx_compute_opt;
            {
                const size_t size_gf = ggml_graph_size(gf);
                const size_t size_meta = 4*size_gf*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_gf, /*grads = */ true);
                struct ggml_init_params params = {
                      size_meta,
                      nullptr,
                      true,
                };
                ctx_compute_opt = ggml_init(params);
            }
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());
            ggml_opt_alloc(opt_ctx, train);

            res->set_inputs(&ubatch);
            {
                struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                GGML_ASSERT(labels->ne[1] == n_ubatch);
                ggml_set_zero(labels);
                const float onef = 1.0f;
                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);
                    ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + labels_sparse[ilabel])*sizeof(float), sizeof(float));
                }
            }
            copy_experts.reset();
            ggml_opt_eval(opt_ctx, result);
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch)/n_ubatch + 1, ndata_in_loop, t_loop_start);
            }
            ggml_free(ctx_compute_opt);

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_epoch(
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    const uint32_t n_ctx    = this->n_ctx();
    const uint32_t n_batch  = std::min(cparams.n_batch,  n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const  int64_t ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    struct llama_batch batch = llama_batch_init(n_batch, 0, 1);
    std::vector<llama_token>        tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    int64_t idata = 0;

    int64_t t_loop_start = ggml_time_us();
    int64_t ndata_in_loop = idata_split*ubatch_per_ctx;
    for (; idata < idata_split; ++idata) {
        constexpr bool train = true;
        const int64_t idata_in_loop = idata*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_train, tokens, labels_sparse, batch,
            callback_train, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    t_loop_start = ggml_time_us();
    ndata_in_loop = (ndata - idata_split)*ubatch_per_ctx;
    for (; idata < ndata; ++idata) {
        constexpr bool train = false;
        const int64_t idata_in_loop = (idata - idata_split)*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_eval, tokens, labels_sparse, batch,
            callback_eval, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    llama_batch_free(batch);
}

//
// interface implementation
//

llama_context_params llama_context_default_params() {
    llama_context_params result = {
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_rs_seq                    =*/ 0,
          0,
        /*.n_outputs_max               =*/ 0,
        /*.n_outputs_max_per_seq       =*/ 1,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.ctx_type                    =*/ LLAMA_CONTEXT_TYPE_DEFAULT,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.flash_attn_type             =*/ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        0,
        0,
        /*.defrag_thold                =*/ -1.0f,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.moe_cache_size              =*/ 0,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
          false,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.no_perf                     =*/ true,
        /*.op_offload                  =*/ true,
        /*.swa_full                    =*/ true,
        /*.kv_unified                  =*/ false,
        /*.sampler                     =*/ nullptr,
        /*.n_sampler                   =*/ 0,
        /*.ctx_other                   =*/ nullptr,
    };

    return result;
}

llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR || model->domain_pipeline) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for tensor parallelism\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: tensor parallelism requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
        if (model->get_split_state_ud.n_devices == 1) {
            LLAMA_LOG_WARN("%s: SPLIT_MODE_TENSOR being used for a single device is not recommended\n", __func__);
        }
    }

    if ((model->hparams.is_mla() || model->arch == LLM_ARCH_DEEPSEEK4) && params.type_k != params.type_v) {
        LLAMA_LOG_ERROR("%s: model does not support different K (%s) and V (%s) cache types\n", __func__, ggml_type_name(params.type_k), ggml_type_name(params.type_v));
        return nullptr;
    }

    if (ggml_is_quantized(params.type_v) && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for quantized V cache\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
            LLAMA_LOG_ERROR("%s: quantized V cache requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_k)) {
        const uint32_t blck_size = ggml_blck_size(params.type_k);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_k(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n",
                    __func__, ggml_type_name(params.type_k), blck_size, model->hparams.n_embd_head_k(il));
                return nullptr;
            }
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_v)) {
        const uint32_t blck_size = ggml_blck_size(params.type_v);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_v(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: V cache type %s with block size %u does not divide n_embd_head_v=%u\n",
                    __func__, ggml_type_name(params.type_v), blck_size, model->hparams.n_embd_head_v(il));
                return nullptr;
            }
        }
    }

    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED &&
        params.pooling_type != model->hparams.pooling_type) {
        //user-specified pooling-type is different from the model default
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       model->hparams.pooling_type, params.pooling_type);
    }

    // router_layer >= 0 means n_layer_nextn is repurposed for a router layer, not real MTP
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
        (model->hparams.n_layer_nextn == 0 || model->hparams.router_layer >= 0)) {
        LLAMA_LOG_WARN("%s: context type MTP requested but model doesn't contain MTP layers\n", __func__);
        return nullptr;
    }

    try {
        auto * ctx = new llama_context(*model, params);
        const auto & cparams = ctx->get_cparams();

        if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN && cparams.rope_freq_scale != model->hparams.rope_freq_scale_train) {
            LLAMA_LOG_INFO("%s: custom YaRN scaling detected, re-adjusting n_ctx_train(%u)...\n", __func__, model->hparams.n_ctx_train);
            model->hparams.n_ctx_train = cparams.n_ctx_orig_yarn / cparams.rope_freq_scale;
            LLAMA_LOG_INFO("%s: n_ctx_train adjusted to %u\n", __func__, model->hparams.n_ctx_train);
        }

        return ctx;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
    }

    return nullptr;
}

// deprecated
llama_context * llama_new_context_with_model(
                 llama_model * model,
        llama_context_params   params) {
    return llama_init_from_model(model, params);
}

void llama_free(llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch();
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

uint32_t llama_n_rs_seq(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq;
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

void llama_attach_threadpool(
            llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    ctx->set_embeddings(embeddings);
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    ctx->set_causal_attn(causal_attn);
}

bool llama_get_causal_attn(const llama_context * ctx) {
    return ctx->get_causal_attn();
}

void llama_set_warmup(llama_context * ctx, bool warmup) {
    ctx->set_warmup(warmup);
}

void llama_synchronize(llama_context * ctx) {
    ctx->synchronize();
}

float * llama_get_logits(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_logits();
}

void llama_set_logits_topk(llama_context * ctx, int32_t k) {
    ctx->set_logits_topk(k);
}

void llama_reserve(llama_context * ctx) {
    ctx->reserve_if_needed();
}

int32_t llama_get_logits_topk_ith(llama_context * ctx, int32_t i, const llama_token ** ids, const float ** logits) {

    ctx->wait_outputs();

    return ctx->get_logits_topk_ith(i, ids, logits);
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    float * res = nullptr;

    res = ctx->get_sampled_logits_ith(i);

    if (!res) {
        res = ctx->get_logits_ith(i);
    }

    return res;
}

float * llama_get_embeddings(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings();
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_ith(i);
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    ctx->synchronize();

    return ctx->get_embeddings_seq(seq_id);
}

void llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    ctx->set_embeddings_nextn(value, masked);
}

void llama_set_embeddings_layer_inp(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp(lid, value);
}

void llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset) {
    ctx->set_nextn_layer_offset(offset);
}

bool llama_enable_layer_inp_sink(struct llama_context * ctx, const uint32_t * lids, uint32_t n_layers) {
    std::vector<uint32_t> lids_vec;
    if (lids != nullptr) {
        lids_vec.assign(lids, lids + n_layers);
    }

    return ctx->enable_layer_inp_sink(lids_vec);
}

bool llama_context_link_embd(struct llama_context * ctx_tgt, struct llama_context * ctx_dft) {
    return ctx_tgt->link_embd(ctx_dft);
}

void llama_set_embd_source(struct llama_context * ctx, bool enable, int32_t token_offset) {
    ctx->set_embd_source(enable, token_offset);
}

bool llama_layer_inp_sink_get(struct llama_context * ctx, size_t token_offset, size_t n_tokens, float * dst) {
    return ctx->layer_inp_sink_get(token_offset, n_tokens, dst);
}

int32_t llama_layer_inp_sink_col(struct llama_context * ctx, llama_seq_id seq_id, llama_pos pos) {
    return ctx->layer_inp_sink_col(seq_id, pos);
}

bool llama_enable_h_nextn_sink(struct llama_context * ctx, bool is_target, uint32_t n_h_rows) {
    return ctx->enable_h_nextn_sink(is_target, n_h_rows);
}

bool llama_context_link_h_nextn(struct llama_context * ctx_tgt, struct llama_context * ctx_dft) {
    return ctx_tgt->link_h_nextn(ctx_dft);
}

void llama_set_h_source(struct llama_context * ctx, bool enable, const int32_t * cols, size_t n_cols) {
    ctx->set_h_source(enable, cols, n_cols);
}

void llama_set_h_src_group(struct llama_context * ctx, int32_t group) {
    ctx->set_h_src_group(group);
}

uint64_t llama_mtp_sink_generation(struct llama_context * ctx) {
    return ctx->mtp_sink_generation();
}

bool llama_context::mtp_can_defer_sink() const {
    return model.arch == LLM_ARCH_QWEN4EXP && h_sink_is_target && embd_link &&
        embd_link->t_h_sink_tgt && cparams.pipeline_parallel && cparams.n_seq_max == 1 &&
        cparams.n_batch == cparams.n_ubatch && cparams.n_ubatch > n_dec_max;
}

int32_t llama_context::mtp_max_pending() const {
    if (!mtp_can_defer_sink() || !sched) {
        return 0;
    }
    if (mtp_mirror_target != nullptr) {

        return (int32_t) llama_embd_link::k_pending_ring - 2;
    }

    return 1;
}

bool llama_context::mtp_can_overlap_tail(uint32_t tokens, int32_t pending_group) const {
    return mtp_can_defer_sink() && tokens > n_dec_max && tokens <= cparams.n_ubatch &&
        pending_group >= 0 && pending_group < 2 && h_sink_group != pending_group;
}

bool llama_mtp_can_overlap_tail(struct llama_context * ctx, uint32_t tokens, int32_t pending_group) {
    return ctx->mtp_can_overlap_tail(tokens, pending_group);
}

bool llama_mtp_can_defer_sink(struct llama_context * ctx) {
    return ctx->mtp_can_defer_sink();
}

int32_t llama_mtp_max_pending(struct llama_context * ctx) {
    return ctx->mtp_max_pending();
}

void llama_mtp_defer_sink(struct llama_context * ctx, bool enable) {
    ctx->mtp_defer_sink = enable;
}

void llama_context::mtp_select_sink(int32_t group, uint64_t generation) {
    GGML_ASSERT(group >= -1 && group < 2);
    if (group < 0 && !h_sink_is_target && mtp_selected_sink >= 0 &&
            mtp_selected_generation > 0 && embd_link) {
        auto & pslot = embd_link->h_pending[mtp_selected_generation % llama_embd_link::k_pending_ring];
        if (pslot.generation == mtp_selected_generation) {
            pslot.signal_dft_done();
        }
    }
    mtp_selected_sink = group;
    mtp_selected_generation = generation;
}

void llama_context::mtp_release_sink(uint64_t generation) {
    if (!embd_link || generation == 0) {
        return;
    }
    auto & pslot = embd_link->h_pending[generation % llama_embd_link::k_pending_ring];
    if (pslot.generation == generation) {
        pslot.signal_dft_done();
        pslot.spooled_rows.reset();
        pslot.spooled_n_rows = 0;
    }
}

void llama_mtp_select_sink(struct llama_context * ctx, int32_t group, uint64_t generation) {
    ctx->mtp_select_sink(group, generation);
}

void llama_mtp_release_sink(struct llama_context * ctx, uint64_t generation) {
    if (ctx) {
        ctx->mtp_release_sink(generation);
    }
}

int32_t llama_h_nextn_sink_group(struct llama_context * ctx) {
    return ctx->h_nextn_sink_group();
}

void llama_set_h_sink_offset(struct llama_context * ctx, int32_t offset) {
    ctx->set_h_sink_offset(offset);
}

void llama_set_h_sink_write(struct llama_context * ctx, bool write) {
    ctx->set_h_sink_write(write);
}

void llama_set_h_sink_first_pos(struct llama_context * ctx, llama_seq_id seq_id, llama_pos pos_first) {
    ctx->set_h_sink_first_pos(seq_id, pos_first);
}

bool llama_h_nextn_sink_capture(struct llama_context * ctx, const int32_t * src_cols, size_t n_cols) {
    return ctx->h_nextn_sink_capture(src_cols, n_cols);
}

bool llama_h_nextn_sink_get(struct llama_context * ctx, int32_t group, size_t token_offset, size_t n_tokens, float * dst) {
    return ctx->h_nextn_sink_get(group, token_offset, n_tokens, dst);
}

int32_t llama_h_nextn_sink_col(struct llama_context * ctx, llama_seq_id seq_id, llama_pos pos) {
    return ctx->h_nextn_sink_col(seq_id, pos);
}

bool llama_synchronize_ubatch(struct llama_context * ctx, int64_t ubatch_id) {
    return ctx->synchronize_ubatch(ubatch_id);
}

void llama_synchronize_outputs(struct llama_context * ctx) {
    ctx->synchronize_outputs();
}

void llama_set_logits_topk_only(struct llama_context * ctx, bool only) {
    ctx->set_logits_topk_only(only);
}

void llama_draft_ring_end(struct llama_context * ctx) {
    ctx->draft_ring_end();
}

bool llama_draft_ring_enable(struct llama_context * ctx, int32_t n_max, bool with_p) {
    return ctx->enable_draft_ring(n_max, with_p);
}

void llama_draft_ring_begin(struct llama_context * ctx, const llama_seq_id * seqs, const llama_token * ids, size_t n) {
    ctx->draft_ring_begin(seqs, ids, n);
}

const llama_token * llama_draft_ring_tokens(const struct llama_context * ctx, int32_t step, llama_seq_id seq) {
    return ctx->draft_ring_tokens(step, seq);
}

const float * llama_draft_ring_p(const struct llama_context * ctx, int32_t step, llama_seq_id seq) {
    return ctx->draft_ring_p(step, seq);
}

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    if (!ctx) {
        return nullptr;
    }

    return ctx->get_memory();
}

float * llama_get_embeddings_nextn(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn();
}

float * llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn_ith(i);
}

float * llama_get_embeddings_layer_inp(llama_context * ctx, uint32_t lid) {
    ctx->synchronize();

    return ctx->get_embeddings_layer_inp(lid);
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    return ctx->set_sampler(seq_id, smpl);
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_token_ith(i);
}

extern "C" LLAMA_API const float * llama_dense_logits_after_sync(llama_context *, int32_t);

extern "C" LLAMA_API const float * llama_dense_logits_after_sync(llama_context * ctx, int32_t i) {
    if (ctx->get_sampled_probs_ith(i) || ctx->get_sampled_logits_ith(i) ||
        ctx->get_sampled_token_ith(i) != LLAMA_TOKEN_NULL) {
        return nullptr;
    }
    return ctx->get_logits_ith(i);
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_probs_ith(i);
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_logits_ith(i);
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i));
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_candidates_count(i));
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_logits_count(i));
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_probs_count(i));
}

struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs) {
    auto memory = ctx->get_memory();
    llama_memory_context_ptr mctx;
    if (memory) {
        mctx = memory->init_full();
    }
    return ctx->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
}

// llama adapter API

int32_t llama_set_adapters_lora(
            llama_context * ctx,
            llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales) {
    if (adapters == nullptr || scales == nullptr) {
        GGML_ASSERT(n_adapters == 0 && "invalid llama_set_adapters_lora call");
    }

    ctx->set_adapters_lora(adapters, n_adapters, scales);

    return 0;
}

int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

//
// memory
//

static void llama_memory_drain(llama_memory_t mem) {
    if (llama_context * ctx = mem->get_owner()) {
        ctx->pipeline_drain();
    }
}

static void llama_memory_drain_seq_op(llama_memory_t mem) {
    if (mem->seq_ops_write_device()) {
        llama_memory_drain(mem);
    }
}

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (!mem) {
        return;
    }

    llama_memory_drain(mem);

    mem->clear(data);
}

bool llama_memory_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return true;
    }

    llama_memory_drain_seq_op(mem);

    return mem->seq_rm(seq_id, p0, p1);
}

void llama_memory_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return;
    }

    llama_memory_drain_seq_op(mem);

    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_seq_keep(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return;
    }

    llama_memory_drain_seq_op(mem);

    mem->seq_keep(seq_id);
}

void llama_memory_seq_add(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos delta) {
    if (!mem) {
        return;
    }

    llama_memory_drain_seq_op(mem);

    mem->seq_add(seq_id, p0, p1, delta);
}

void llama_memory_seq_div(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
                   int d) {
    if (!mem) {
        return;
    }

    llama_memory_drain_seq_op(mem);

    mem->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_seq_pos_min(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_min(seq_id);
}

llama_pos llama_memory_seq_pos_max(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_max(seq_id);
}

bool llama_memory_can_shift(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_shift();
}

// llama state API

// deprecated
size_t llama_get_state_size(llama_context * ctx) {
    return llama_state_get_size(ctx);
}

// deprecated
size_t llama_copy_state_data(llama_context * ctx, uint8_t * dst) {
    return llama_state_get_data(ctx, dst, -1);
}

// deprecated
size_t llama_set_state_data(llama_context * ctx, const uint8_t * src) {
    return llama_state_set_data(ctx, src, -1);
}

// deprecated
bool llama_load_session_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    return llama_state_load_file(ctx, path_session, tokens_out, n_token_capacity, n_token_count_out);
}

// deprecated
bool llama_save_session_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    return llama_state_save_file(ctx, path_session, tokens, n_token_count);
}

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(llama_context * ctx) {
    return ctx->state_get_size();
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    ctx->synchronize();

    return ctx->state_get_data(dst, size);
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    ctx->synchronize();

    return ctx->state_set_data(src, size);
}

bool llama_state_load_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_save_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_get_size(seq_id, flags);
}

size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_get_data(seq_id, dst, size, flags);
}
size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

size_t llama_state_seq_save_file(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

// compat: llama_batch -> llama_batch_ext -> encode/decode

int llama_context::encode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp, model.hparams.n_embd_inp_enc());
    return encode(*compat.batch_ext);
}

int llama_context::decode(const llama_batch & batch_inp) {

    const bool embd_on_device = embd_link && embd_src_enable && t_embd_src_sink != nullptr && batch_inp.embd != nullptr;

    llama_batch_compat compat(this, batch_inp, 0, embd_on_device);
    return decode(*compat.batch_ext);
}

///

int32_t llama_encode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->encode(batch);
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->decode(batch);
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

//
// perf
//

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data = ctx->perf_get_data();

    return data;
}

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
    LLAMA_LOG_INFO("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

//
// training
//

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

void llama_opt_epoch(
        struct llama_context    * ctx,
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    ctx->opt_epoch(
        dataset,
        result_train,
        result_eval,
        idata_split,
        callback_train,
        callback_eval);
}

int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    switch (type) {
        case LLAMA_PROCESS_TYPE_ENCODE: return ctx->encode(*batch);
        case LLAMA_PROCESS_TYPE_DECODE: return ctx->decode(*batch);
    }
    return -1;
}

//
// ext
//

llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx) {
    return ctx->memory_breakdown();
}

const std::vector<std::pair<std::string, ggml_tensor *>> & llama_internal_get_memory_tensors(const struct llama_context * ctx) {
    return ctx->get_memory_tensors();
}

void llama_internal_comm_connect(struct llama_context * ctx) {
    ctx->comm_connect();
}

llama_context * llama_get_ctx_other(struct llama_context * ctx) {
    return ctx->get_cparams().ctx_other;
}
