#include "gated_delta_net.cuh"
#include "ggml-cuda/common.cuh"
#include "gdn-chunk-sm70.cuh"

#include <cstdint>

constexpr int gdn_cols_per_warp = 1;

constexpr int gdn_log_records = 16;

static __device__ __forceinline__ float gdn_apply_delta(float state, float key, float delta, float decay) {

    return __fmaf_rn(decay, state, __fmul_rn(key, delta));
}

static __global__ void gdn_replay_scalar(
        const float * initial, const float * log, float * output,
        int width, int heads, int keep) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= heads * width * width) {
        return;
    }
    const int head = index / (width * width);
    const int column = (index / width) % width;
    const int row = index % width;
    float state = initial[index];
    for (int t = 0; t < keep; ++t) {
        const float * record = log + ((int64_t) head * gdn_log_records + t) * (2 * width + 1);
        state = gdn_apply_delta(state, record[row], record[width + column], record[2 * width]);
    }
    output[index] = state;
}

void ggml_cuda_gdn_replay_scalar(const float * initial, const float * log, float * output,
        int width, int heads, int keep, cudaStream_t stream) {
    GGML_ASSERT(width > 0 && heads > 0 && keep >= 1 && keep <= 16);
    constexpr int threads = 256;
    const int elements = heads * width * width;
    gdn_replay_scalar<<<(elements + threads - 1) / threads, threads, 0, stream>>>(
            initial, log, output, width, heads, keep);
    CUDA_CHECK(cudaGetLastError());
}
template <int Rows, int Lanes>
static __device__ __forceinline__ float gdn_update_scalar(
        float (&state)[Rows], const float (&key)[Rows], float value, float beta, float decay) {
    float dot = 0.0f;
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        dot += state[r] * key[r];
    }
    const float projection = warp_reduce_sum<Lanes>(dot);
    const float delta = (value - decay * projection) * beta;
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        state[r] = gdn_apply_delta(state[r], key[r], delta, decay);
    }
    return delta;
}

template <int S_v, bool KDA, bool keep_rs_t, bool Prologue, int cols_per_warp = gdn_cols_per_warp>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_cuda(const float * q,
                                     const float * k,
                                     const float * v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state,
                                     float *       dst,
                                     float *       state,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K,
                                     const ggml_cuda_gdn_prologue pro, float * log, bool compact) {
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    // the warp is split into cols_per_warp segments of lanes_per_col lanes; each segment owns
    // one state column and reduces within itself
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    static_assert(S_v % lanes_per_col == 0, "S_v must be a multiple of lanes_per_col");

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;              // column slot within the warp
    const int lane_in_col = lane - col_in_warp * lanes_per_col;  // lane within the column's reduction segment
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_in_offset      = sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset + col * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        s_shard[r]  = curr_state[i];
    }

    for (int t = 0; t < n_tokens; t++) {
        const float * q_t;
        const float * k_t;
        if constexpr (Prologue) {
            q_t = pro.q_raw + iq3 * pro.sq3 + t * pro.sq2 + iq1 * pro.sq1;
            k_t = pro.k_raw + iq3 * pro.sk3 + t * pro.sk2 + iq1 * pro.sk1;
        } else {
            q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
            k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        }
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        const float beta_val = *beta_t;

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        if constexpr (Prologue) {
            if (pro.standalone_rms_order) {
                float q_ss = 0.0f;
                float k_ss = 0.0f;
                if constexpr (lanes_per_col == 32 && rows_per_lane <= 8) {
                    float qw[8] = {}, kw[8] = {};
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        qw[r] = warp_reduce_sum<32>(__fmul_rn(q_reg[r], q_reg[r]));
                        kw[r] = warp_reduce_sum<32>(__fmul_rn(k_reg[r], k_reg[r]));
                    }
                    q_ss = __fadd_rn(__fadd_rn(__fadd_rn(qw[0], qw[4]), __fadd_rn(qw[2], qw[6])),
                                     __fadd_rn(__fadd_rn(qw[1], qw[5]), __fadd_rn(qw[3], qw[7])));
                    k_ss = __fadd_rn(__fadd_rn(__fadd_rn(kw[0], kw[4]), __fadd_rn(kw[2], kw[6])),
                                     __fadd_rn(__fadd_rn(kw[1], kw[5]), __fadd_rn(kw[3], kw[7])));
                } else {
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        q_ss += q_reg[r] * q_reg[r];
                        k_ss += k_reg[r] * k_reg[r];
                    }
                    q_ss = warp_reduce_sum<lanes_per_col>(q_ss);
                    k_ss = warp_reduce_sum<lanes_per_col>(k_ss);
                }

                const float q_norm = rsqrtf(__fadd_rn(q_ss / S_v, pro.eps_q));
                const float k_norm = rsqrtf(__fadd_rn(k_ss / S_v, pro.eps_k));
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    q_reg[r] = __fmul_rn(pro.scale_q, __fmul_rn(q_norm, q_reg[r]));
                    k_reg[r] = __fmul_rn(pro.scale_k, __fmul_rn(k_norm, k_reg[r]));
                }
            } else {
                float q_ss = 0.0f;
                float k_ss = 0.0f;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    q_ss += q_reg[r] * q_reg[r];
                    k_ss += k_reg[r] * k_reg[r];
                }

                q_ss = warp_reduce_sum<lanes_per_col>(q_ss);
                k_ss = warp_reduce_sum<lanes_per_col>(k_ss);

                const float q_norm = rsqrtf(q_ss / S_v + pro.eps_q);
                const float k_norm = rsqrtf(k_ss / S_v + pro.eps_k);
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    q_reg[r] = q_reg[r] * q_norm * pro.scale_q;
                    k_reg[r] = k_reg[r] * k_norm * pro.scale_k;
                }
            }
        }

        if constexpr (!KDA) {
            const float g_val = expf(*g_t);

            if (log == nullptr && !compact) {
                // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
                float kv_shard = 0.0f;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    kv_shard += s_shard[r] * k_reg[r];
                }
                float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

                // delta[col] = (v[col] - g * kv[col]) * beta
                float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

                // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
                // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
                float attn_partial = 0.0f;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
                    attn_partial += s_shard[r] * q_reg[r];
                }

                float attn_col = warp_reduce_sum<lanes_per_col>(attn_partial);

                if (lane_in_col == 0) {
                    attn_data[col] = attn_col * scale;
                }
            } else {
            const float delta = gdn_update_scalar<rows_per_lane, lanes_per_col>(s_shard, k_reg, v_t[col], beta_val, g_val);
            if (log != nullptr) {

                float * record = log + ((int64_t) h_idx * gdn_log_records + (sequence * n_tokens + t)) * (2 * S_v + 1);
                if (col == 0) {
#pragma unroll
                    for (int r = 0; r < rows_per_lane; ++r) {
                        record[r * lanes_per_col + lane_in_col] = k_reg[r];
                    }
                    if (lane_in_col == 0) {
                        record[2 * S_v] = g_val;
                    }
                }
                if (lane_in_col == 0) {
                    record[S_v + col] = delta;
                }
            }

            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
            }
        } else {
            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * lanes_per_col + lane_in_col;
                kv_shard += expf(g_t[i]) * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (v_t[col] - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * lanes_per_col + lane_in_col;
                s_shard[r]  = expf(g_t[i]) * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * curr_state = state + target_slot * state_slot_stride;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * lanes_per_col + lane_in_col;
                    curr_state[col * S_v + i] = s_shard[r];
                }
            }
        }
    }

    if constexpr (!keep_rs_t) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i          = r * lanes_per_col + lane_in_col;
            state[col * S_v + i] = s_shard[r];
        }
    }
}

template <bool KDA, bool keep_rs_t, bool Prologue>
static void launch_gated_delta_net(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K,
        const ggml_cuda_gdn_prologue pro, cudaStream_t stream, float * log, bool compact) {
    //TODO: Add chunked kernel for even faster pre-fill
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    // SMs without a CTA, so small head counts keep the device filled
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int cols_per_warp = gdn_cols_per_warp;
    int num_warps = 4;
    while (num_warps > 1 && H*n_seqs*(S_v / (cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    // one CTA covers cols_per_warp*num_warps columns (see the kernel)
    dim3      grid_dims(H, n_seqs, (S_v + cols_per_warp * num_warps - 1) / (cols_per_warp * num_warps));
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
    switch (S_v) {
        case 16:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<16, KDA, keep_rs_t, Prologue>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, pro, log, compact);
            break;
        case 32:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<32, KDA, keep_rs_t, Prologue>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, pro, log, compact);
            break;
        case 64: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<64, KDA, keep_rs_t, Prologue>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, pro, log, compact);
            break;
        }
        case 128: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<128, KDA, keep_rs_t, Prologue>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, pro, log, compact);
            break;
        }
        default:
            GGML_ABORT("fatal error");
    }
}

static void ggml_cuda_op_gated_delta_net_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache,
        const ggml_cuda_gdn_prologue * prologue) {
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    GGML_ASSERT(neq3 > 0 && nev3 >= neq3 && nev3 % neq3 == 0);
    GGML_ASSERT(nek3 == neq3);
    const int64_t rq3 = nev3 / neq3;

    const float * q_d = (const float *) src_q->data;
    const float * k_d = (const float *) src_k->data;
    const float * v_d = (const float *) src_v->data;
    const float * g_d = (const float *) src_g->data;
    const float * b_d = (const float *) src_beta->data;

    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in floats (beta strides used for both g and beta offset computation)
    const int64_t sq1 = nbq1 / sizeof(float);
    const int64_t sq2 = nbq2 / sizeof(float);
    const int64_t sq3 = nbq3 / sizeof(float);
    const int64_t sv1 = nbv1 / sizeof(float);
    const int64_t sv2 = nbv2 / sizeof(float);
    const int64_t sv3 = nbv3 / sizeof(float);
    const int64_t sb1 = nbb1 / sizeof(float);
    const int64_t sb2 = nbb2 / sizeof(float);
    const int64_t sb3 = nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    cudaStream_t stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;

    // recurrent state -> gdn_out tail (after attention scores), or the cache when fusing
    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_v * S_v * H * n_seqs;
    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }

    const float * q_rec   = q_d;
    const float * k_rec   = k_d;
    const float * v_rec   = v_d;
    const float * g_rec   = g_d;
    const float * b_rec   = b_d;
    const float * s_rec   = s_d;
    float *       dst_rec = dst_d;
    int64_t       n_rec   = n_tokens;
    ggml_cuda_gdn_prologue pro_rec = {};
    const ggml_cuda_gdn_prologue * pro_rec_p = prologue;
    ggml_cuda_pool_alloc<float> h_mid;

    if constexpr (GGML_CUDA_GDN_CHUNK_SM70_COMPILED) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        const int partition_k = std::max(K, ggml_get_op_params_i32(dst, 2));
        const int64_t n_c = ggml_cuda_gdn_chunk_sm70_n_tokens(cc, S_v, H, neqk1, n_tokens, n_seqs, rq3, kda, partition_k);
        if (n_c > 0 && dst->src[6] == nullptr) {
            h_mid.alloc(ctx.pool(), H * S_v * S_v);

            ggml_cuda_gdn_chunk_args args = {};
            if (prologue != nullptr) {
                args.q   = prologue->q_raw;
                args.k   = prologue->k_raw;
                args.sq1 = prologue->sq1;
                args.sq2 = prologue->sq2;
                args.sk1 = prologue->sk1;
                args.sk2 = prologue->sk2;
                args.l2norm  = true;
                args.standalone_rms_order = prologue->standalone_rms_order;
                args.eps_q   = prologue->eps_q;
                args.scale_q = prologue->scale_q;
                args.eps_k   = prologue->eps_k;
                args.scale_k = prologue->scale_k;
            } else {
                args.q   = q_d;
                args.k   = k_d;
                args.sq1 = sq1;
                args.sq2 = sq2;
                args.sk1 = sq1;
                args.sk2 = sq2;
                args.l2norm = false;
            }
            args.v        = v_d;
            args.sv1      = sv1;
            args.sv2      = sv2;
            args.g        = g_d;
            args.beta     = b_d;
            args.s0       = s_d;
            args.n_tokens = n_c;
            args.H        = H;
            args.H_k      = neqk1;
            args.dst      = dst_d;
            args.h_out    = h_mid.get();
            ggml_cuda_gdn_chunk_sm70(ctx, args);

            q_rec  = q_d + n_c * sq2;
            k_rec  = k_d + n_c * sq2;
            v_rec  = v_d + n_c * sv2;
            g_rec  = g_d + n_c * sb2;
            b_rec  = b_d + n_c * sb2;
            s_rec  = h_mid.get();
            dst_rec += n_c * H * S_v;
            n_rec   = n_tokens - n_c;
            if (prologue != nullptr) {
                pro_rec      = *prologue;
                pro_rec.q_raw += n_c * prologue->sq2;
                pro_rec.k_raw += n_c * prologue->sk2;
                pro_rec_p = &pro_rec;
            }
        }
    }

    float * log = nullptr;
    if (const auto * record = dst->src[6]) {
        GGML_ASSERT(!kda && K == 1 && n_rec == n_tokens && n_tokens <= 16);
        GGML_ASSERT(record->type == GGML_TYPE_F32 && ggml_is_contiguous(record));
        GGML_ASSERT(ggml_nelements(record) >= n_tokens * n_seqs * H * (2 * S_v + 1));
        log = static_cast<float *>(record->data);
    }

    if (kda) {
        if (keep_rs) {
            launch_gated_delta_net<true, true, false>(q_rec, k_rec, v_rec, g_rec, b_rec, s_rec, dst_rec, state_d,
                S_v, H, n_rec, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, {}, stream, log, ggml_get_op_params_i32(dst, 2) != 0);
        } else {
            launch_gated_delta_net<true, false, false>(q_rec, k_rec, v_rec, g_rec, b_rec, s_rec, dst_rec, state_d,
                S_v, H, n_rec, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, {}, stream, log, ggml_get_op_params_i32(dst, 2) != 0);
        }
    } else if (prologue != nullptr) {
        if (keep_rs) {
            launch_gated_delta_net<false, true, true>(q_rec, k_rec, v_rec, g_rec, b_rec, s_rec, dst_rec, state_d,
                S_v, H, n_rec, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, *pro_rec_p, stream, log, ggml_get_op_params_i32(dst, 2) != 0);
        } else {
            launch_gated_delta_net<false, false, true>(q_rec, k_rec, v_rec, g_rec, b_rec, s_rec, dst_rec, state_d,
                S_v, H, n_rec, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, *pro_rec_p, stream, log, ggml_get_op_params_i32(dst, 2) != 0);
        }
    } else {
        if (keep_rs) {
            launch_gated_delta_net<false, true, false>(q_rec, k_rec, v_rec, g_rec, b_rec, s_rec, dst_rec, state_d,
                S_v, H, n_rec, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, {}, stream, log, ggml_get_op_params_i32(dst, 2) != 0);
        } else {
            launch_gated_delta_net<false, false, false>(q_rec, k_rec, v_rec, g_rec, b_rec, s_rec, dst_rec, state_d,
                S_v, H, n_rec, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, {}, stream, log, ggml_get_op_params_i32(dst, 2) != 0);
        }
    }
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, nullptr, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gdn_prologue & prologue,
        const ggml_cuda_gated_delta_net_fused_cache * cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, cache, &prologue);
}
