// Q2_K/Q3_K/Q4_K/Q5_K/Q6_K skinny GEMM for sm_70 (Volta).
//
// Design follows the QPN8 execution layout of q8-skinny.cu (itself adapted from 1Cat-vLLM
// fp8_qpn8_sm70.cu, Apache-2.0) and the int4 scale/bias folding of 1Cat's awq_qpn_m1_sm70.cu
// and ninfer-v100's q4 Volta kernels. The QPN8 layout is derived from dnv2003/v100-skinny
// (MIT) and its block-scale adaptation in haohervchb/sglang-V100. See licenses/LICENSE-v100-skinny in
// the repository root; the repacked weight layout is described below.

#pragma once

#include "common.cuh"

bool ggml_cuda_q4k_skinny_can_repack(const ggml_tensor * t);
bool ggml_cuda_q4k_skinny_is_repacked(const ggml_tensor * t);

void ggml_cuda_q4k_skinny_prepass(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph);
void ggml_cuda_q4k_skinny_repack_inplace(ggml_backend_cuda_context & ctx, ggml_tensor * t);
bool ggml_cuda_q4k_skinny_repack_ext(ggml_tensor * t, void * ext_buf, size_t ext_bytes, bool sync = true, cudaStream_t stream = cudaStreamPerThread);
bool ggml_cuda_q4k_skinny_unpack_inplace(ggml_tensor * t, void * ext_buf, size_t ext_bytes, bool sync = true, cudaStream_t stream = cudaStreamPerThread);

bool ggml_cuda_q4k_skinny_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

bool ggml_cuda_q4k_skinny_mul_mat_gated(ggml_backend_cuda_context & ctx, const ggml_tensor * gate_w, const ggml_tensor * up_w, const ggml_tensor * src1, ggml_tensor * dst);

bool ggml_cuda_q4k_skinny_mul_mat_multi(ggml_backend_cuda_context & ctx, const ggml_tensor * const src0s[4], ggml_tensor * const dsts[4], int n_nodes, const ggml_tensor * src1);

void ggml_cuda_q4k_skinny_to_f16(const ggml_tensor * src0, half * dst, cudaStream_t stream);
