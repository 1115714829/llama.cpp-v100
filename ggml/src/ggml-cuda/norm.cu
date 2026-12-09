#include "norm.cuh"
#include "unary.cuh"
#include "mmvf-narrow.cuh"
#include <cstdint>

template <int block_size>
static __global__ void norm_f32(
        const float * x, float * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps) {
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float2 s_sum2[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float2 mean_var = make_float2(0.0f, 0.0f);

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = xc[col];
                mean_var.x += xi;
                mean_var.y += xi * xi;
            }

            // sum up partial sums
            mean_var = block_reduce<block_reduce_method::SUM, block_size>(mean_var, s_sum2);

            const float mean = mean_var.x / ncols;
            const float var = mean_var.y / ncols - mean * mean;
            const float inv_std = rsqrtf(var + eps);

            for (int col = tid; col < ncols; col += block_size) {
                dstc[col] = (xc[col] - mean) * inv_std;
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum2 across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

template <int block_size>
static __global__ void group_norm_f32(const float * x, float * dst, const int group_size, const int ne_elements, const float eps) {
    // blockIdx.x: num_groups idx
    // threadIdx.x: block_size idx
    const int start =     blockIdx.x*group_size + threadIdx.x;
    const int end   = min(blockIdx.x*group_size + group_size,  ne_elements);

    float tmp = 0.0f; // partial sum for thread in warp

    ggml_cuda_pdl_sync();
    for (int j = start; j < end; j += block_size) {
        tmp += x[j];
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean = tmp / group_size;
    tmp = 0.0f;

    for (int j = start; j < end; j += block_size) {
        const float xi = x[j] - mean;
        dst[j] = xi;
        tmp += xi * xi;
    }

    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum + 32);

    const float variance = tmp / group_size;
    const float scale = rsqrtf(variance + eps);
    for (int j = start; j < end; j += block_size) {
        dst[j] *= scale;
    }
}

template <int block_size, bool do_multiply = false, bool do_add = false, bool do_scale = false, bool do_pre_add = false, bool do_gate_silu = false>
static __global__ void rms_norm_f32(const float * x,
                                    float *       dst,
                                    const int     ncols,
                                    const int     nchannels,
                                    const int     nsamples,
                                    const int64_t stride_row,
                                    const int64_t stride_channel,
                                    const int64_t stride_sample,
                                    const float   eps,
                                    const float * mul                  = nullptr,
                                    const int64_t mul_stride_row       = 0,
                                    const int64_t mul_stride_channel   = 0,
                                    const int64_t mul_stride_sample    = 0,
                                    const uint3   mul_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   mul_nsamples_packed  = make_uint3(0, 0, 0),
                                    const float * add                  = nullptr,
                                    const int64_t add_stride_row       = 0,
                                    const int64_t add_stride_channel   = 0,
                                    const int64_t add_stride_sample    = 0,
                                    const uint3   add_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   add_nsamples_packed  = make_uint3(0, 0, 0),
                                    const float   scale_out            = 1.0f,
                                    const float * pre_add              = nullptr,
                                    const int64_t pre_add_stride_row     = 0,
                                    const int64_t pre_add_stride_channel = 0,
                                    const int64_t pre_add_stride_sample  = 0,
                                    float *       sum_dst              = nullptr,
                                    const int64_t sum_stride_row       = 0,
                                    const int64_t sum_stride_channel   = 0,
                                    const int64_t sum_stride_sample    = 0,
                                    const float * gate                 = nullptr,
                                    const int64_t gate_stride_row      = 0,
                                    const int64_t gate_stride_channel  = 0,
                                    const int64_t gate_stride_sample   = 0) {
    ggml_cuda_pdl_lc();
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");
    static_assert(!do_scale || !do_multiply, "fusing scale is not supported with multiplying");
    static_assert(!do_pre_add || do_multiply, "fusing pre-add is not supported without multiplying");
    static_assert(!do_pre_add || block_size > WARP_SIZE, "the pre-add fusion needs the block reduction to synchronize");
    static_assert(!do_gate_silu || do_multiply, "fusing the gated silu is not supported without multiplying");

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            [[maybe_unused]] const float * mulc = nullptr;
            if constexpr (do_multiply) {
                const uint32_t mul_row     = fastmodulo(row, mul_nrows_packed);
                const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
                const uint32_t mul_sample  = fastmodulo(sample, mul_nsamples_packed);
                mulc = mul + mul_sample * mul_stride_sample + mul_channel * mul_stride_channel + mul_row * mul_stride_row;
            }

            [[maybe_unused]] const float * addc = nullptr;
            if constexpr (do_add) {
                const int add_row     = fastmodulo(row, add_nrows_packed);
                const int add_channel = fastmodulo(channel, add_nchannels_packed);
                const int add_sample  = fastmodulo(sample, add_nsamples_packed);
                addc = add + add_sample * add_stride_sample + add_channel * add_stride_channel + add_row * add_stride_row;
            }

            [[maybe_unused]] const float * pre_addc = nullptr;
            [[maybe_unused]] float *       sum_dstc = nullptr;
            if constexpr (do_pre_add) {
                pre_addc = pre_add + sample*pre_add_stride_sample + channel*pre_add_stride_channel + row*pre_add_stride_row;
                sum_dstc = sum_dst + sample*sum_stride_sample + channel*sum_stride_channel + row*sum_stride_row;
            }

            [[maybe_unused]] const float * gatec = nullptr;
            if constexpr (do_gate_silu) {
                gatec = gate + sample*gate_stride_sample + channel*gate_stride_channel + row*gate_stride_row;
            }

            float tmp = 0.0f; // partial sum for thread in warp

            if constexpr (do_pre_add) {
                for (int col = tid; col < ncols; col += block_size) {
                    const float xi = xc[col] + pre_addc[col];
                    sum_dstc[col] = xi;
                    tmp += xi * xi;
                }
            } else {
                for (int col = tid; col < ncols; col += block_size) {
                    const float xi = xc[col];
                    tmp += xi * xi;
                }
            }

            // sum up partial sums
            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

            const float mean = tmp / ncols;
            const float scale = rsqrtf(mean + eps);

            for (int col = tid; col < ncols; col += block_size) {
                if constexpr (do_multiply && do_add) {
                    const int mul_col = fastmodulo(col, mul_ncols_packed);
                    const int add_col = fastmodulo(col, add_ncols_packed);
                    dstc[col]         = scale * xc[col] * mulc[mul_col] + addc[add_col];
                } else if constexpr (do_multiply && do_gate_silu) {
                    const int mul_col = fastmodulo(col, mul_ncols_packed);

                    dstc[col] = scale * xc[col] * mulc[mul_col] * ggml_cuda_op_silu_single(gatec[col]);
                } else if constexpr (do_multiply) {
                    const int mul_col = fastmodulo(col, mul_ncols_packed);
                    if constexpr (do_pre_add) {

                        dstc[col] = scale * sum_dstc[col] * mulc[mul_col];
                    } else {
                        dstc[col] = scale * xc[col] * mulc[mul_col];
                    }
                } else if constexpr (do_scale) {
                    dstc[col] = scale_out * (scale * xc[col]);
                } else {
                    dstc[col] = scale * xc[col];
                }
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

template <int block_size, int max_vec, bool do_multiply, bool do_pre_add>
static __global__ void rms_norm_f32_rows(
        const float * x,
        float *       dst,
        const int     ncols,
        const int64_t stride_row,
        const int64_t stride_channel,
        const int64_t stride_sample,
        const float   eps,
        const float * mul,
        const float * pre_add,
        const int64_t pre_add_stride_row,
        const int64_t pre_add_stride_channel,
        const int64_t pre_add_stride_sample,
        float *       sum_dst,
        const int64_t sum_stride_row,
        const int64_t sum_stride_channel,
        const int64_t sum_stride_sample) {
    static_assert(!do_pre_add || do_multiply, "fusing pre-add is not supported without multiplying");

    ggml_cuda_pdl_lc();
    const int nrows     = gridDim.x;
    const int nchannels = gridDim.y;

    const int row       = blockIdx.x;
    const int channel   = blockIdx.y;
    const int sample    = blockIdx.z;
    const int tid       = threadIdx.x;

    x   += sample*stride_sample + channel*stride_channel + row*stride_row;
    dst += ((sample*nchannels + channel)*nrows + row)*ncols;

    if constexpr (do_pre_add) {
        pre_add += sample*pre_add_stride_sample + channel*pre_add_stride_channel + row*pre_add_stride_row;
        sum_dst += sample*sum_stride_sample + channel*sum_stride_channel + row*sum_stride_row;
    }

    const int nvec = ncols / 4;

    float4 x_vec[max_vec];
    float4 mul_vec[max_vec];
    float4 pre_add_vec[max_vec];

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int k = 0; k < max_vec; ++k) {
        const int ivec = tid + k*block_size;
        if (ivec < nvec) {
            x_vec[k] = ((const float4 *) x)[ivec];
            if constexpr (do_pre_add) {
                pre_add_vec[k] = ((const float4 *) pre_add)[ivec];
            }
            if constexpr (do_multiply) {
                mul_vec[k] = ((const float4 *) mul)[ivec];
            }
        }
    }

    float tmp = 0.0f; // partial sum for thread in warp
#pragma unroll
    for (int k = 0; k < max_vec; ++k) {
        const int ivec = tid + k*block_size;
        if (ivec < nvec) {
            float4 xi = x_vec[k];
            if constexpr (do_pre_add) {
                const float4 p = pre_add_vec[k];
                xi.x += p.x;
                xi.y += p.y;
                xi.z += p.z;
                xi.w += p.w;
                ((float4 *) sum_dst)[ivec] = xi;
                x_vec[k] = xi;
            }
            tmp += xi.x*xi.x + xi.y*xi.y + xi.z*xi.z + xi.w*xi.w;
        }
    }

    // sum up partial sums
    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

#pragma unroll
    for (int k = 0; k < max_vec; ++k) {
        const int ivec = tid + k*block_size;
        if (ivec < nvec) {
            float4 xi = x_vec[k];
            if constexpr (do_multiply) {
                const float4 m = mul_vec[k];
                xi.x = scale * xi.x * m.x;
                xi.y = scale * xi.y * m.y;
                xi.z = scale * xi.z * m.z;
                xi.w = scale * xi.w * m.w;
            } else {
                xi.x = scale * xi.x;
                xi.y = scale * xi.y;
                xi.z = scale * xi.z;
                xi.w = scale * xi.w;
            }
            ((float4 *) dst)[ivec] = xi;
        }
    }
}

template <int block_size>
static __global__ void rms_norm_back_f32(
        const float * grad, const float * xf, float * dst, const int ncols, const float eps) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    grad += int64_t(row)*ncols;
    xf   += int64_t(row)*ncols;
    dst  += int64_t(row)*ncols;

    float sum_xx = 0.0f; // sum for squares of x, equivalent to forward pass
    float sum_xg = 0.0f; // sum for x * gradient, needed because RMS norm mixes inputs

    ggml_cuda_pdl_sync();
    for (int col = tid; col < ncols; col += block_size) {
        const float xfi = xf[col];
        sum_xx += xfi * xfi;
        sum_xg += xfi * grad[col];
    }

    // sum up partial sums
    sum_xx = warp_reduce_sum(sum_xx);
    sum_xg = warp_reduce_sum(sum_xg);
    if constexpr (block_size > WARP_SIZE) {
        static_assert(block_size == 1024, "unexpected block_size");
        __shared__ float s_sum_xx[32];
        __shared__ float s_sum_xg[32];
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum_xx[warp_id] = sum_xx;
            s_sum_xg[warp_id] = sum_xg;
        }
        __syncthreads();

        sum_xx = s_sum_xx[lane_id];
        sum_xx = warp_reduce_sum(sum_xx);

        sum_xg = s_sum_xg[lane_id];
        sum_xg = warp_reduce_sum(sum_xg);
    }

    const float mean_eps = sum_xx / ncols + eps;
    const float sum_eps  = sum_xx + ncols*eps;

    const float scale_grad = rsqrtf(mean_eps);
    const float scale_x    = -scale_grad * sum_xg/sum_eps;

    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = scale_grad*grad[col] + scale_x*xf[col];
    }
}

// template <int block_size>
// static __global__ void l2_norm_f32(const float * x, float * dst, const int ncols, const float eps) {
//     const int row = blockIdx.x*blockDim.y + threadIdx.y;
//     const int tid = threadIdx.x;

//     float tmp = 0.0f; // partial sum for thread in warp

//     for (int col = tid; col < ncols; col += block_size) {
//         const float xi = x[row*ncols + col];
//         tmp += xi * xi;
//     }

//     // sum up partial sums
//     tmp = warp_reduce_sum(tmp);
//     if (block_size > WARP_SIZE) {
//         __shared__ float s_sum[32];
//         int warp_id = threadIdx.x / WARP_SIZE;
//         int lane_id = threadIdx.x % WARP_SIZE;
//         if (lane_id == 0) {
//             s_sum[warp_id] = tmp;
//         }
//         __syncthreads();
//         tmp = s_sum[lane_id];
//         tmp = warp_reduce_sum(tmp);
//     }

//     // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
//     const float scale = rsqrtf(fmaxf(tmp, eps * eps));

//     for (int col = tid; col < ncols; col += block_size) {
//         dst[row*ncols + col] = scale * x[row*ncols + col];
//     }
// }

template <int block_size>
static __global__ void l2_norm_f32(
        const float * x, float * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps) {
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float tmp = 0.0f;  

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = xc[col];
                tmp += xi * xi;
            }

            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

            // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
            const float scale = rsqrtf(fmaxf(tmp, eps * eps));

            for (int col = tid; col < ncols; col += block_size) {
                dstc[col] = scale * xc[col];
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

static void norm_f32_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        norm_f32<WARP_SIZE><<<blocks_num, block_dims, 0, stream>>>(x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        norm_f32<1024><<<blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float2): 0, stream>>>(x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    }
}

static void group_norm_f32_cuda(
        const float * x, float * dst, const int num_groups, const float eps, const int group_size, const int ne_elements, cudaStream_t stream) {
    if (group_size < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        group_norm_f32<WARP_SIZE><<<num_groups, block_dims, 0, stream>>>(x, dst, group_size, ne_elements, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        group_norm_f32<1024><<<num_groups, block_dims, block_dims.x > WARP_SIZE ? 2 * 32 * sizeof(float): 0, stream>>>(x, dst, group_size, ne_elements, eps);
    }
}

template <bool do_scale = false>
static void rms_norm_f32_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream,
        const float scale_out = 1.0f) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (ncols < 1024) {
        const dim3 block_dims(256, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = {blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(rms_norm_f32<256, false, false, do_scale>, launch_params,
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
        // underlying cudaLaunchKernelEx does not support default params
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), scale_out, nullptr, 0, 0, 0, nullptr, 0, 0, 0, nullptr, 0, 0, 0);
    } else {
        const dim3 block_dims(1024, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(rms_norm_f32<1024, false, false, do_scale>, launch_params, x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
        // underlying cudaLaunchKernelEx does not support default params
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), scale_out, nullptr, 0, 0, 0, nullptr, 0, 0, 0, nullptr, 0, 0, 0);
    }
}

static bool rms_norm_f32_rows_ok(
        const float *  x,
        const float *  dst,
        const float *  mul,
        const float *  pre_add,
        const float *  sum_dst,
        const int      ncols,
        const int      nchannels,
        const int      nsamples,
        const int64_t  stride_row,
        const int64_t  stride_channel,
        const int64_t  stride_sample,
        const int64_t  pre_add_stride_row,
        const int64_t  pre_add_stride_channel,
        const int64_t  pre_add_stride_sample,
        const int64_t  sum_stride_row,
        const int64_t  sum_stride_channel,
        const int64_t  sum_stride_sample,
        const uint32_t mul_ncols,
        const uint32_t mul_nrows,
        const uint32_t mul_nchannels,
        const uint32_t mul_nsamples,
        const bool     do_pre_add) {
    if (ncols < 1024 || ncols > 8192 || ncols % 4 != 0) {
        return false;
    }
    if (nchannels > UINT16_MAX || nsamples > UINT16_MAX) {
        return false;
    }
    if ((uintptr_t) x % 16 != 0 || (uintptr_t) dst % 16 != 0 || (uintptr_t) mul % 16 != 0) {
        return false;
    }
    if (stride_row % 4 != 0 || stride_channel % 4 != 0 || stride_sample % 4 != 0) {
        return false;
    }
    if (do_pre_add) {
        if ((uintptr_t) pre_add % 16 != 0 || (uintptr_t) sum_dst % 16 != 0) {
            return false;
        }
        if (pre_add_stride_row % 4 != 0 || pre_add_stride_channel % 4 != 0 || pre_add_stride_sample % 4 != 0 ||
            sum_stride_row % 4 != 0 || sum_stride_channel % 4 != 0 || sum_stride_sample % 4 != 0) {
            return false;
        }
    }
    return mul_ncols == (uint32_t) ncols && mul_nrows == 1 && mul_nchannels == 1 && mul_nsamples == 1;
}

static void rms_norm_mul_f32_cuda(const float *  x,
                                  const float *  mul,
                                  const float *  add,
                                  float *        dst,
                                  const int      ncols,
                                  const int      nrows,
                                  const int      nchannels,
                                  const int      nsamples,
                                  const int64_t  stride_row,
                                  const int64_t  stride_channel,
                                  const int64_t  stride_sample,
                                  const int64_t  mul_stride_row,
                                  const int64_t  mul_stride_channel,
                                  const int64_t  mul_stride_sample,
                                  const uint32_t mul_ncols,
                                  const uint32_t mul_nrows,
                                  const uint32_t mul_nchannels,
                                  const uint32_t mul_nsamples,
                                  const int64_t  add_stride_row,
                                  const int64_t  add_stride_channel,
                                  const int64_t  add_stride_sample,
                                  const uint32_t add_ncols,
                                  const uint32_t add_nrows,
                                  const uint32_t add_nchannels,
                                  const uint32_t add_nsamples,
                                  const float    eps,
                                  cudaStream_t   stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (mul == nullptr) {
        rms_norm_f32_cuda(x, dst, ncols, nrows, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, stream);
        return;
    }
    if (add == nullptr) {
        const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
        const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
        const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
        const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);
        if (rms_norm_f32_rows_ok(x, dst, mul, nullptr, nullptr, ncols, nchannels, nsamples,
                stride_row, stride_channel, stride_sample, 0, 0, 0, 0, 0, 0,
                mul_ncols, mul_nrows, mul_nchannels, mul_nsamples, false)) {
            const dim3 block_dims(256, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
            ggml_cuda_kernel_launch(rms_norm_f32_rows<256, 8, true, false>, launch_params,
                x, dst, ncols, stride_row, stride_channel, stride_sample, eps, mul,
                nullptr, 0, 0, 0, nullptr, 0, 0, 0);
        } else if (ncols < 1024) {
            const dim3 block_dims(256, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
            ggml_cuda_kernel_launch(rms_norm_f32<256, true>, launch_params,
                x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                // underlying cudaLaunchKernelEx does not support default params
            nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), 1.0f, nullptr, 0, 0, 0, nullptr, 0, 0, 0, nullptr, 0, 0, 0);
        } else {
            const dim3 block_dims(1024, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
            ggml_cuda_kernel_launch(rms_norm_f32<1024, true>, launch_params,
                x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                // underlying cudaLaunchKernelEx does not support default params
            nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), 1.0f, nullptr, 0, 0, 0, nullptr, 0, 0, 0, nullptr, 0, 0, 0);
        }
    } else {
        const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
        const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
        const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
        const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);

        const uint3 add_ncols_packed     = init_fastdiv_values(add_ncols);
        const uint3 add_nrows_packed     = init_fastdiv_values(add_nrows);
        const uint3 add_nchannels_packed = init_fastdiv_values(add_nchannels);
        const uint3 add_nsamples_packed  = init_fastdiv_values(add_nsamples);
        if (ncols < 1024) {
            const dim3 block_dims(256, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims,block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
            ggml_cuda_kernel_launch(rms_norm_f32<256, true, true>, launch_params,
                x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, add,
                add_stride_row, add_stride_channel, add_stride_sample, add_ncols_packed, add_nrows_packed,
                add_nchannels_packed, add_nsamples_packed, 1.0f, nullptr, 0, 0, 0, nullptr, 0, 0, 0, nullptr, 0, 0, 0);
        } else {
            const dim3 block_dims(1024, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
            ggml_cuda_kernel_launch(rms_norm_f32<1024, true, true>, launch_params,
                x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, add,
                add_stride_row, add_stride_channel, add_stride_sample, add_ncols_packed, add_nrows_packed,
                add_nchannels_packed, add_nsamples_packed, 1.0f, nullptr, 0, 0, 0, nullptr, 0, 0, 0, nullptr, 0, 0, 0);
        }
    }
}

static void rms_norm_mul_silu_mul_f32_cuda(const float *  x,
                                           const float *  mul,
                                           const float *  gate,
                                           float *        dst,
                                           const int      ncols,
                                           const int      nrows,
                                           const int      nchannels,
                                           const int      nsamples,
                                           const int64_t  stride_row,
                                           const int64_t  stride_channel,
                                           const int64_t  stride_sample,
                                           const int64_t  mul_stride_row,
                                           const int64_t  mul_stride_channel,
                                           const int64_t  mul_stride_sample,
                                           const uint32_t mul_ncols,
                                           const uint32_t mul_nrows,
                                           const uint32_t mul_nchannels,
                                           const uint32_t mul_nsamples,
                                           const int64_t  gate_stride_row,
                                           const int64_t  gate_stride_channel,
                                           const int64_t  gate_stride_sample,
                                           const float    eps,
                                           cudaStream_t   stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));

    const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
    const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
    const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
    const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);

    if (ncols < 1024) {
        const dim3 block_dims(256, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(rms_norm_f32<256, true, false, false, false, true>, launch_params,
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
            mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,

            nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), 1.0f,
            nullptr, 0, 0, 0, nullptr, 0, 0, 0, gate, gate_stride_row, gate_stride_channel, gate_stride_sample);
    } else {
        const dim3 block_dims(1024, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(rms_norm_f32<1024, true, false, false, false, true>, launch_params,
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
            mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,

            nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), 1.0f,
            nullptr, 0, 0, 0, nullptr, 0, 0, 0, gate, gate_stride_row, gate_stride_channel, gate_stride_sample);
    }
}

template <int block_size, bool sigmoid, bool write_f16>
static __global__ void rms_norm_mul_gate_mul_f32(const float * x,
                                                 float *       dst,
                                                 half *        dst_f16,
                                                 const int     ncols,
                                                 const int64_t stride_row,
                                                 const int64_t stride_channel,
                                                 const int64_t stride_sample,
                                                 const float   eps,
                                                 const float * mul,
                                                 const int64_t mul_stride_row,
                                                 const int64_t mul_stride_channel,
                                                 const int64_t mul_stride_sample,
                                                 const uint3   mul_ncols_packed,
                                                 const uint3   mul_nrows_packed,
                                                 const uint3   mul_nchannels_packed,
                                                 const uint3   mul_nsamples_packed,
                                                 const float * gate,
                                                 const int64_t gate_stride_row,
                                                 const int64_t gate_stride_channel,
                                                 const int64_t gate_stride_sample) {
    ggml_cuda_pdl_lc();
    const int nrows     = gridDim.x;
    const int nchannels = gridDim.y;

    const int row     = blockIdx.x;
    const int channel = blockIdx.y;
    const int sample  = blockIdx.z;
    const int tid     = threadIdx.x;

    x += sample*stride_sample + channel*stride_channel + row*stride_row;
    const int64_t dst_offset = ((int64_t) (sample*nchannels + channel)*nrows + row)*ncols;
    dst += dst_offset;

    const uint32_t mul_row     = fastmodulo(row, mul_nrows_packed);
    const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
    const uint32_t mul_sample  = fastmodulo(sample, mul_nsamples_packed);
    mul += mul_sample * mul_stride_sample + mul_channel * mul_stride_channel + mul_row * mul_stride_row;

    gate += sample*gate_stride_sample + channel*gate_stride_channel + row*gate_stride_row;

    float tmp = 0.0f;

    ggml_cuda_pdl_sync();
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col];
        tmp += xi * xi;
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    for (int col = tid; col < ncols; col += block_size) {
        const int   mul_col = fastmodulo(col, mul_ncols_packed);
        const float g       = sigmoid ? ggml_cuda_op_sigmoid_single(gate[col]) : ggml_cuda_op_silu_single(gate[col]);

        const float value = scale * x[col] * mul[mul_col] * g;
        dst[col] = value;
        if constexpr (write_f16) {
            dst_f16[dst_offset + col] = __float2half(value);
        }
    }
}

template <bool sigmoid, bool write_f16>
static void rms_norm_mul_gate_mul_launch(const float * x, const float * mul, const float * gate, float * dst, half * dst_f16,
                                         const int ncols, const int nrows, const int nchannels, const int nsamples,
                                         const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
                                         const int64_t mul_stride_row, const int64_t mul_stride_channel,
                                         const int64_t mul_stride_sample, const uint32_t mul_ncols,
                                         const uint32_t mul_nrows, const uint32_t mul_nchannels,
                                         const uint32_t mul_nsamples, const int64_t gate_stride_row,
                                         const int64_t gate_stride_channel, const int64_t gate_stride_sample,
                                         const float eps, cudaStream_t stream) {
    const dim3 blocks_num(nrows, nchannels, nsamples);
    const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
    const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
    const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
    const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);

    if (ncols < 1024) {
        const dim3 block_dims(256, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, 32 * sizeof(float), stream};
        ggml_cuda_kernel_launch(rms_norm_mul_gate_mul_f32<256, sigmoid, write_f16>, launch_params,
            x, dst, dst_f16, ncols, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row,
            mul_stride_channel, mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed,
            mul_nsamples_packed, gate, gate_stride_row, gate_stride_channel, gate_stride_sample);
    } else {
        const dim3 block_dims(1024, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, 32 * sizeof(float), stream};
        ggml_cuda_kernel_launch(rms_norm_mul_gate_mul_f32<1024, sigmoid, write_f16>, launch_params,
            x, dst, dst_f16, ncols, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row,
            mul_stride_channel, mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed,
            mul_nsamples_packed, gate, gate_stride_row, gate_stride_channel, gate_stride_sample);
    }
}

static void add_rms_norm_mul_f32_cuda(const float *  a,
                                      const float *  b,
                                      float *        sum_dst,
                                      const float *  mul,
                                      float *        dst,
                                      const int      ncols,
                                      const int      nrows,
                                      const int      nchannels,
                                      const int      nsamples,
                                      const int64_t  stride_row,
                                      const int64_t  stride_channel,
                                      const int64_t  stride_sample,
                                      const int64_t  b_stride_row,
                                      const int64_t  b_stride_channel,
                                      const int64_t  b_stride_sample,
                                      const int64_t  sum_stride_row,
                                      const int64_t  sum_stride_channel,
                                      const int64_t  sum_stride_sample,
                                      const int64_t  mul_stride_row,
                                      const int64_t  mul_stride_channel,
                                      const int64_t  mul_stride_sample,
                                      const uint32_t mul_ncols,
                                      const uint32_t mul_nrows,
                                      const uint32_t mul_nchannels,
                                      const uint32_t mul_nsamples,
                                      const float    eps,
                                      cudaStream_t   stream) {

    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));

    const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
    const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
    const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
    const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);
    if (rms_norm_f32_rows_ok(a, dst, mul, b, sum_dst, ncols, nchannels, nsamples,
            stride_row, stride_channel, stride_sample,
            b_stride_row, b_stride_channel, b_stride_sample,
            sum_stride_row, sum_stride_channel, sum_stride_sample,
            mul_ncols, mul_nrows, mul_nchannels, mul_nsamples, true)) {
        const dim3 block_dims(256, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(rms_norm_f32_rows<256, 8, true, true>, launch_params,
            a, dst, ncols, stride_row, stride_channel, stride_sample, eps, mul,
            b, b_stride_row, b_stride_channel, b_stride_sample,
            sum_dst, sum_stride_row, sum_stride_channel, sum_stride_sample);
    } else if (ncols < 1024) {
        const dim3 block_dims(256, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(rms_norm_f32<256, true, false, false, true>, launch_params,
            a, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
            mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,

            nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), 1.0f,
            b, b_stride_row, b_stride_channel, b_stride_sample,
            sum_dst, sum_stride_row, sum_stride_channel, sum_stride_sample, nullptr, 0, 0, 0);
    } else {
        const dim3 block_dims(1024, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(rms_norm_f32<1024, true, false, false, true>, launch_params,
            a, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
            mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,

            nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), 1.0f,
            b, b_stride_row, b_stride_channel, b_stride_sample,
            sum_dst, sum_stride_row, sum_stride_channel, sum_stride_sample, nullptr, 0, 0, 0);
    }
}

static void rms_norm_back_f32_cuda(const float * grad, const float * xf, float * dst, const int ncols, const int nrows, const float eps, cudaStream_t stream) {
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        rms_norm_back_f32<WARP_SIZE><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, ncols, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        rms_norm_back_f32<1024><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, ncols, eps);
    }
}

static void l2_norm_f32_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, 0, stream};
        ggml_cuda_kernel_launch(l2_norm_f32<WARP_SIZE>, launch_params, x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(l2_norm_f32<1024>, launch_params, x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    }
}

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
}

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    int num_groups = dst->op_params[0];

    float eps;
    memcpy(&eps, dst->op_params + 1, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    int group_size = src0->ne[0] * src0->ne[1] * ((src0->ne[2] + num_groups - 1) / num_groups);
    group_norm_f32_cuda(src0_d, dst_d, num_groups * src0->ne[3], eps, group_size, ggml_nelements(src0), stream);
}

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    rms_norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
}

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    float *             dst_d  = (float *) scale_tensor->data;
    cudaStream_t        stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(scale_tensor->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    float scale;
    memcpy(&scale, (const float *) scale_tensor->op_params + 0, sizeof(float));

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    rms_norm_f32_cuda<true>(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream, scale);
}

template <int block_size, bool has_post, bool inject = false, bool keep = false>
static __global__ void dsv4_hc_post_rms_norm_mul_f32(
        const float * __restrict__ x,
        const float * __restrict__ residual,
        const float * __restrict__ post,
        float * __restrict__       dst_post,
        float * __restrict__       dst,
        half * __restrict__        dst_f16,
        const int     ncols,
        const int64_t sx0,
        const int64_t sx1,
        const int64_t sr0,
        const int64_t sr1,
        const int64_t sr2,
        const int64_t sp0,
        const int64_t sp1,
        const float   gate_inv_hc,
        const float   gate_scale,
        const float   eps,
        const float * __restrict__ mul,
        const int64_t mul_stride_row,
        const int64_t mul_stride_channel,
        const uint3   mul_ncols_packed,
        const uint3   mul_nrows_packed,
        const uint3   mul_nchannels_packed,
        const float * __restrict__ inj_w = nullptr,
        const float * __restrict__ inj_y = nullptr,
        const int64_t inj_w_stride = 0,
        const int64_t inj_y_stride = 0,
        const int     inj_ncols2 = 0) {
    const int nrows   = gridDim.x;
    const int row     = blockIdx.x;
    const int channel = blockIdx.y;  
    const int tid     = threadIdx.x;

    const float * row_in = residual + row*sr1 + channel*sr2;
    float * row_post = dst_post + ((int64_t) channel*nrows + row)*ncols;
    dst += ((int64_t) channel*nrows + row)*ncols;
    if (dst_f16 != nullptr) {
        dst_f16 += ((int64_t) channel*nrows + row)*ncols;
    }

    const uint32_t mul_row     = fastmodulo(row, mul_nrows_packed);
    const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
    mul += mul_channel*mul_stride_channel + mul_row*mul_stride_row;

    float tmp = 0.0f;  

    float saved[3];
    if constexpr (has_post) {
        float post_v;
        if constexpr (inject) {
            __shared__ float s_inj[mmvf_narrow_split_warps + 1];
            if (tid < mmvf_narrow_block_size) {
                float sumf[1] = { 0.0f };
                mul_mat_vec_f_narrow_accumulate<float, 1>(inj_w + row*inj_w_stride, (const float2 *) (inj_y + channel*inj_y_stride),
                                                          inj_ncols2, 0, tid, sumf);
                const float ws = warp_reduce_sum<WARP_SIZE>(sumf[0]);
                if (tid % WARP_SIZE == 0) {
                    s_inj[tid / WARP_SIZE] = ws;
                }
            }
            __syncthreads();
            if (tid < WARP_SIZE) {
                float v = tid < mmvf_narrow_split_warps ? s_inj[tid] : 0.0f;
                v = warp_reduce_sum<WARP_SIZE>(v);
                if (tid == 0) {
                    s_inj[mmvf_narrow_split_warps] = v;
                }
            }
            __syncthreads();
            post_v = s_inj[mmvf_narrow_split_warps];
            GGML_UNUSED_VARS(post, sp0, sp1);
        } else {
            GGML_UNUSED_VARS(inj_w, inj_y, inj_w_stride, inj_y_stride, inj_ncols2);
            post_v = post[row*sp0 + channel*sp1];
        }

        const float v = gate_inv_hc * post_v;
        const float p = gate_scale * (1.0f / (1.0f + expf(-v)));

        if constexpr (keep) {
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int col = tid + j*block_size;
                if (col < ncols) {
                    float sum = x[col*sx0 + channel*sx1] * p;
                    sum += row_in[col*sr0];
                    saved[j] = sum; row_post[col] = sum; tmp += sum*sum;
                }
            }
        } else {
        for (int col = tid; col < ncols; col += block_size) {
            float sum = x[col*sx0 + channel*sx1] * p;
            sum += row_in[col*sr0];
            row_post[col] = sum;
            tmp += sum * sum;
        }
        }
    } else {
        GGML_UNUSED_VARS(x, post, sx0, sx1, sp0, sp1, gate_inv_hc, gate_scale, row_post);
        if constexpr (keep) {
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int col = tid + j*block_size;
                if (col < ncols) {
                    const float xi = row_in[col*sr0];
                    saved[j] = xi;
                    tmp += xi * xi;
                }
            }
        } else {
            for (int col = tid; col < ncols; col += block_size) {
                const float xi = row_in[col*sr0];
                tmp += xi * xi;
            }
        }
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    if constexpr (keep) {
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int col = tid + j*block_size;
            if (col < ncols) {
                const float value = scale * saved[j] * mul[col];
                dst[col] = value;
                if (dst_f16 != nullptr) dst_f16[col] = __float2half(value);
            }
        }
        return;
    } else {
        for (int col = tid; col < ncols; col += block_size) {
            const int mul_col = keep ? col : fastmodulo(col, mul_ncols_packed);
            const float xi = keep ? saved[col / block_size] : has_post ? row_post[col] : row_in[col*sr0];
            const float value = scale * xi * mul[mul_col];
            dst[col] = value;
            if (dst_f16 != nullptr) {

                dst_f16[col] = __float2half(value);
            }
        }
    }
}

#define HC_POST_MERGED_ROWS_MIN_TOKENS 64

template <int block_size, bool has_post, int ROWS>
static __global__ void dsv4_hc_post_rms_norm_mul_f32_block(
        const float * __restrict__ x,
        const float * __restrict__ residual,
        const float * __restrict__ post,
        float * __restrict__       dst_post,
        float * __restrict__       dst,
        half * __restrict__        dst_f16,
        const int     ncols,
        const int64_t sx0,
        const int64_t sx1,
        const int64_t sr0,
        const int64_t sr1,
        const int64_t sr2,
        const int64_t sp0,
        const int64_t sp1,
        const float   gate_inv_hc,
        const float   gate_scale,
        const float   eps,
        const float * __restrict__ mul,
        const int64_t mul_stride_row,
        const int64_t mul_stride_channel,
        const uint3   mul_ncols_packed,
        const uint3   mul_nrows_packed,
        const uint3   mul_nchannels_packed,
        const float * __restrict__ inj_w = nullptr,
        const float * __restrict__ inj_y = nullptr,
        const int64_t inj_w_stride = 0,
        const int64_t inj_y_stride = 0,
        const int     inj_ncols2 = 0) {
    GGML_UNUSED_VARS(inj_w, inj_y, inj_w_stride, inj_y_stride, inj_ncols2);
    const int channel = blockIdx.x;
    const int tid     = threadIdx.x;

    float p[ROWS];
    if constexpr (has_post) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const float v = gate_inv_hc * post[r*sp0 + channel*sp1];
            p[r] = gate_scale * (1.0f / (1.0f + expf(-v)));
        }
    }

    float tmp[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        tmp[r] = 0.0f;
    }

    float saved[ROWS][3];

    if constexpr (has_post) {
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int col = tid + j*block_size;
            if (col < ncols) {
                const float xv = x[col*sx0 + channel*sx1];
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    float sum = xv * p[r];
                    sum += residual[col*sr0 + r*sr1 + channel*sr2];
                    saved[r][j] = sum;
                    dst_post[((int64_t) channel*ROWS + r)*ncols + col] = sum;
                    tmp[r] += sum*sum;
                }
            }
        }
    }

    extern __shared__ float s_sum[];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        tmp[r] = block_reduce<block_reduce_method::SUM, block_size>(tmp[r], s_sum + r*32);
    }

#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const float mean  = tmp[r] / ncols;
        const float scale = rsqrtf(mean + eps);

        const uint32_t mul_row     = fastmodulo(r, mul_nrows_packed);
        const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
        const float * mul_r = mul + mul_channel*mul_stride_channel + mul_row*mul_stride_row;

        float * dst_r = dst + ((int64_t) channel*ROWS + r)*ncols;

#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int col = tid + j*block_size;
            if (col < ncols) {
                const int mul_col = fastmodulo(col, mul_ncols_packed);
                const float value = scale * saved[r][j] * mul_r[mul_col];
                dst_r[col] = value;
                if (dst_f16 != nullptr) {
                    dst_f16[((int64_t) channel*ROWS + r)*ncols + col] = __float2half(value);
                }
            }
        }
    }
}

static bool hc_mix_norm_supported(const ggml_tensor * rms_in, const ggml_tensor * rms_norm, const ggml_tensor * mul,
                                  const ggml_tensor * gamma) {
    if (rms_in->type != GGML_TYPE_F32 || gamma->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            rms_norm->type != GGML_TYPE_F32 || rms_norm->src[0] != rms_in ||
            !ggml_is_contiguous(mul) || !ggml_are_same_shape(rms_in, mul) ||
            rms_in->nb[0] != sizeof(float) || gamma->nb[0] != sizeof(float) ||
            rms_in->ne[3] != 1 || gamma->ne[3] != 1) {
        return false;
    }
    const int64_t ncols = rms_in->ne[0];
    const int64_t nrows = rms_in->ne[1];

    if (rms_in->ne[2] > UINT16_MAX) {
        return false;
    }
    return ncols >= 1024 && gamma->ne[0] == ncols && gamma->ne[1] != 1 && gamma->ne[2] == 1 &&
           nrows % gamma->ne[1] == 0;
}

static void hc_mix_norm_launch(ggml_backend_cuda_context & ctx, ggml_tensor * hc_post, ggml_tensor * scale_inv_hc,
                               ggml_tensor * scale_gate, ggml_tensor * rms_norm, ggml_tensor * mul, half * mul_f16,
                               const ggml_tensor * inject = nullptr) {
    const ggml_tensor * rms_in = rms_norm->src[0];
    const ggml_tensor * gamma  = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];

    const ggml_tensor * x        = hc_post ? hc_post->src[0] : nullptr;
    const ggml_tensor * residual = hc_post ? hc_post->src[1] : rms_in;
    const ggml_tensor * post     = hc_post ? scale_inv_hc->src[0] : nullptr;

    const int64_t ncols     = rms_in->ne[0];
    const int64_t nrows     = rms_in->ne[1];
    const int64_t nchannels = rms_in->ne[2];

    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));
    const float inv_hc = hc_post ? ggml_get_op_params_f32(scale_inv_hc, 0) : 0.0f;
    const float factor = hc_post ? ggml_get_op_params_f32(scale_gate,   0) : 0.0f;

    const size_t ts = sizeof(float);
    const dim3 block_dims(1024, 1, 1);
    dim3 blocks_num(nrows, nchannels, 1);
    size_t shmem = 32 * sizeof(float);
    auto kernel = hc_post ? (inject ? dsv4_hc_post_rms_norm_mul_f32<1024, true, true> : dsv4_hc_post_rms_norm_mul_f32<1024, true, false>)
                          : dsv4_hc_post_rms_norm_mul_f32<1024, false>;

    const bool prefill_keep = (nchannels >= 1024);

    if ((prefill_keep || (bool(hc_post))) && ncols <= 3 * 1024 && gamma->ne[0] == ncols) {

        kernel = !hc_post ? dsv4_hc_post_rms_norm_mul_f32<1024, false, false, true> :
                  inject ? dsv4_hc_post_rms_norm_mul_f32<1024, true, true, true> :
                           dsv4_hc_post_rms_norm_mul_f32<1024, true, false, true>;
    }

    const bool merged_rows = hc_post && !inject && nrows == 4 &&
                             nchannels >= HC_POST_MERGED_ROWS_MIN_TOKENS &&
                             ncols <= 3 * 1024 && gamma->ne[0] == ncols;
    if (merged_rows) {
        kernel   = dsv4_hc_post_rms_norm_mul_f32_block<1024, true, 4>;
        blocks_num = dim3(nchannels, 1, 1);
        shmem   = 4 * 32 * sizeof(float);
    }

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, shmem, ctx.stream()};
    const ggml_tensor * inj_w = inject ? inject->src[0] : nullptr;
    const ggml_tensor * inj_y = inject ? inject->src[1] : nullptr;
    ggml_cuda_kernel_launch(kernel, launch_params,
        x ? (const float *) x->data : nullptr, (const float *) residual->data, post ? (const float *) post->data : nullptr,
        hc_post ? (float *) hc_post->data : nullptr, (float *) mul->data, mul_f16, (int) ncols,
        x ? (int64_t) (x->nb[0] / ts) : 0, x ? (int64_t) (x->nb[1] / ts) : 0,
        (int64_t) (residual->nb[0] / ts), (int64_t) (residual->nb[1] / ts), (int64_t) (residual->nb[2] / ts),
        post ? (int64_t) (post->nb[0] / ts) : 0, post ? (int64_t) (post->nb[1] / ts) : 0,
        inv_hc, factor, eps,
        (const float *) gamma->data, (int64_t) (gamma->nb[1] / ts), (int64_t) (gamma->nb[2] / ts),
        init_fastdiv_values((uint32_t) gamma->ne[0]), init_fastdiv_values((uint32_t) gamma->ne[1]),
        init_fastdiv_values((uint32_t) gamma->ne[2]),
        inj_w ? (const float *) inj_w->data : nullptr, inj_y ? (const float *) inj_y->data : nullptr,
        inj_w ? (int64_t) (inj_w->nb[1] / ts) : 0, inj_y ? (int64_t) (inj_y->nb[1] / ts) : 0,
        inj_w ? (int) (inj_w->ne[0] / 2) : 0);
}

bool ggml_cuda_op_dsv4_hc_post_rms_norm_mul_fused(ggml_backend_cuda_context & ctx,
                                                  ggml_tensor *               hc_post,
                                                  ggml_tensor *               scale_inv_hc,
                                                  ggml_tensor *               scale_gate,
                                                  ggml_tensor *               rms_norm,
                                                  ggml_tensor *               mul) {
    if (!ggml_cuda_hc_mix_norm_supported(hc_post, scale_inv_hc, rms_norm, mul)) {
        return false;
    }
    hc_mix_norm_launch(ctx, hc_post, scale_inv_hc, scale_gate, rms_norm, mul, nullptr);
    return true;
}

bool ggml_cuda_hc_mix_norm_supported(const ggml_tensor * hc_post, const ggml_tensor * scale_inv_hc,
                                     const ggml_tensor * rms_norm, const ggml_tensor * mul) {
    const ggml_tensor * gamma = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
    if (hc_post != nullptr) {
        const ggml_tensor * x        = hc_post->src[0];
        const ggml_tensor * residual = hc_post->src[1];
        const ggml_tensor * post     = scale_inv_hc->src[0];
        if (rms_norm->src[0] != hc_post || hc_post->src[3] != nullptr || x->type != GGML_TYPE_F32 || residual->type != GGML_TYPE_F32 ||
                post->type != GGML_TYPE_F32 || hc_post->type != GGML_TYPE_F32 || !ggml_is_contiguous(hc_post) ||
                x->nb[0] != sizeof(float) || residual->nb[0] != sizeof(float) || hc_post->ne[3] != 1) {
            return false;
        }
    }
    return hc_mix_norm_supported(rms_norm->src[0], rms_norm, mul, gamma);
}

void ggml_cuda_op_hc_mix_norm(ggml_backend_cuda_context & ctx, ggml_tensor * hc_post, ggml_tensor * scale_inv_hc,
                              ggml_tensor * scale_gate, ggml_tensor * rms_norm, ggml_tensor * mul, half * mul_f16,
                              const ggml_tensor * inject) {
    GGML_ASSERT(ggml_cuda_hc_mix_norm_supported(hc_post, scale_inv_hc, rms_norm, mul));
    GGML_ASSERT(inject == nullptr || (hc_post != nullptr && scale_inv_hc->src[0] == inject &&
                inject->src[0]->type == GGML_TYPE_F32 && inject->src[1]->type == GGML_TYPE_F32 &&
                inject->src[0]->ne[0] % (2*mmvf_narrow_block_size) == 0));
    hc_mix_norm_launch(ctx, hc_post, scale_inv_hc, scale_gate, rms_norm, mul, mul_f16, inject);
}

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float eps = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const float * src0_d = (const float *) rms_norm_src->data;
    const float * mul_d = nullptr;
    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_d = (float *) mul_tensor->src[1]->data;
        mul_src = mul_tensor->src[1];
    } else if(mul_tensor->src[1] == dst) {
        mul_d = (float *) mul_tensor->src[0]->data;
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    float * dst_d = (float *) mul_tensor->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(mul_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    rms_norm_mul_f32_cuda(src0_d, mul_d, nullptr, dst_d,
                          ne00, ne01, ne02, ne03,
                          /*s00*/ s01, s02, s03,
                          /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                          mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                          /*add_s00*/ 0, 0, 0,
                          0, 0, 0, 0,
                          eps, stream);
}

void ggml_cuda_op_rms_norm_mul_silu_mul_fused(ggml_backend_cuda_context & ctx,
                                              ggml_tensor *               rms_norm,
                                              ggml_tensor *               mul,
                                              ggml_tensor *               silu,
                                              ggml_tensor *               mul2,
                                              half *                      dst_f16) {
    const ggml_tensor * x      = rms_norm->src[0];
    const ggml_tensor * gate   = silu->src[0];
    const ggml_tensor * weight = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];

    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(x->type        == GGML_TYPE_F32);
    GGML_ASSERT(rms_norm->type == GGML_TYPE_F32);
    GGML_ASSERT(mul->type      == GGML_TYPE_F32);
    GGML_ASSERT(gate->type     == GGML_TYPE_F32);
    GGML_ASSERT(silu->type     == GGML_TYPE_F32);
    GGML_ASSERT(mul2->type     == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts = ggml_type_size(GGML_TYPE_F32);
    GGML_ASSERT(x->nb[0]      == ts);
    GGML_ASSERT(weight->nb[0] == ts);
    GGML_ASSERT(gate->nb[0]   == ts);

    const int64_t ncols     = mul2->ne[0];
    const int64_t nrows     = mul2->ne[1];
    const int64_t nchannels = mul2->ne[2];
    const int64_t nsamples  = mul2->ne[3];

    const bool sigmoid = ggml_get_unary_op(silu) == GGML_UNARY_OP_SIGMOID;
    GGML_ASSERT(sigmoid || ggml_get_unary_op(silu) == GGML_UNARY_OP_SILU);
    GGML_ASSERT(dst_f16 == nullptr || ggml_is_contiguous(mul2));
    if (!sigmoid && dst_f16 == nullptr) {
        rms_norm_mul_silu_mul_f32_cuda((const float *) x->data,
                                       (const float *) weight->data,
                                       (const float *) gate->data,
                                       (float *) mul2->data,
                                       ncols, nrows, nchannels, nsamples,
                                       /*s00*/ x->nb[1] / ts, x->nb[2] / ts, x->nb[3] / ts,
                                       /*mul_s00*/ weight->nb[1] / ts, weight->nb[2] / ts, weight->nb[3] / ts,
                                       weight->ne[0], weight->ne[1], weight->ne[2], weight->ne[3],
                                       gate->nb[1] / ts, gate->nb[2] / ts, gate->nb[3] / ts,
                                       eps, stream);
        return;
    }
    auto launch = sigmoid ? (dst_f16 ? rms_norm_mul_gate_mul_launch<true, true>  : rms_norm_mul_gate_mul_launch<true, false>)
                          : (dst_f16 ? rms_norm_mul_gate_mul_launch<false, true> : rms_norm_mul_gate_mul_launch<false, false>);
    launch((const float *) x->data, (const float *) weight->data, (const float *) gate->data, (float *) mul2->data, dst_f16,
           ncols, nrows, nchannels, nsamples,
           x->nb[1] / ts, x->nb[2] / ts, x->nb[3] / ts,
           weight->nb[1] / ts, weight->nb[2] / ts, weight->nb[3] / ts,
           weight->ne[0], weight->ne[1], weight->ne[2], weight->ne[3],
           gate->nb[1] / ts, gate->nb[2] / ts, gate->nb[3] / ts,
           eps, stream);
}

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float               eps          = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const float *       src0_d  = (const float *) rms_norm_src->data;
    const float *       mul_d   = nullptr;
    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_d   = (float *) mul_tensor->src[1]->data;
        mul_src = mul_tensor->src[1];
    } else if (mul_tensor->src[1] == dst) {
        mul_d   = (float *) mul_tensor->src[0]->data;
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    const float *       add_d   = nullptr;
    const ggml_tensor * add_src = nullptr;

    if (add_tensor->src[0] == mul_tensor) {
        add_d   = (float *) add_tensor->src[1]->data;
        add_src = add_tensor->src[1];
    } else if (add_tensor->src[1] == mul_tensor) {
        add_d   = (float *) add_tensor->src[0]->data;
        add_src = add_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    float *      dst_d  = (float *) add_tensor->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(mul_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(add_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    const size_t ts_add = ggml_type_size(add_src->type);
    GGML_ASSERT(add_src->nb[0] == ts_add);
    const int64_t add_s01 = add_src->nb[1] / ts_add;
    const int64_t add_s02 = add_src->nb[2] / ts_add;
    const int64_t add_s03 = add_src->nb[3] / ts_add;

    const int add_ncols     = add_src->ne[0];
    const int add_nrows     = add_src->ne[1];
    const int add_nchannels = add_src->ne[2];
    const int add_nsamples  = add_src->ne[3];

    rms_norm_mul_f32_cuda(src0_d, mul_d,add_d,dst_d,
                          ne00,ne01, ne02, ne03,
                            s01, s02, s03,
                            mul_s01, mul_s02, mul_s03,
                          mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                          /*add_s00*/ add_s01, add_s02, add_s03,
                          add_ncols, add_nrows, add_nchannels, add_nsamples,
                          eps, stream);
}

void ggml_cuda_op_add_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * add, ggml_tensor * rms_norm, ggml_tensor * mul) {
    const ggml_tensor * a     = add->src[0];
    const ggml_tensor * b     = add->src[1];
    float *             sum_d = (float *) add->data;

    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));

    const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];

    const float * a_d   = (const float *) a->data;
    const float * b_d   = (const float *) b->data;
    const float * mul_d = (const float *) mul_src->data;
    float *       dst_d = (float *) mul->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(a->type == GGML_TYPE_F32);
    GGML_ASSERT(b->type == GGML_TYPE_F32);
    GGML_ASSERT(rms_norm->type == GGML_TYPE_F32);
    GGML_ASSERT(mul->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = add->ne[0];
    const int64_t ne01 = add->ne[1];
    const int64_t ne02 = add->ne[2];
    const int64_t ne03 = add->ne[3];

    const size_t ts_a = ggml_type_size(a->type);
    GGML_ASSERT(a->nb[0] == ts_a);
    const int64_t a_s01 = a->nb[1] / ts_a;
    const int64_t a_s02 = a->nb[2] / ts_a;
    const int64_t a_s03 = a->nb[3] / ts_a;

    const size_t ts_b = ggml_type_size(b->type);
    GGML_ASSERT(b->nb[0] == ts_b);
    const int64_t b_s01 = b->nb[1] / ts_b;
    const int64_t b_s02 = b->nb[2] / ts_b;
    const int64_t b_s03 = b->nb[3] / ts_b;

    const size_t ts_sum = ggml_type_size(add->type);
    GGML_ASSERT(add->nb[0] == ts_sum);
    const int64_t sum_s01 = add->nb[1] / ts_sum;
    const int64_t sum_s02 = add->nb[2] / ts_sum;
    const int64_t sum_s03 = add->nb[3] / ts_sum;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    add_rms_norm_mul_f32_cuda(a_d, b_d, sum_d, mul_d, dst_d,
                              ne00, ne01, ne02, ne03,
                              a_s01, a_s02, a_s03,
                              b_s01, b_s02, b_s03,
                              sum_s01, sum_s02, sum_s03,
                              mul_s01, mul_s02, mul_s03,
                              mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                              eps, stream);
}

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * grad  = dst->src[0]; // gradients
    const ggml_tensor * src0f = dst->src[1]; // src0 from forward pass

    const float * grad_d  = (const float *) grad->data;
    const float * src0f_d = (const float *) src0f->data;
    float       * dst_d   = (float       *) dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(grad));

    GGML_ASSERT( grad->type == GGML_TYPE_F32);
    GGML_ASSERT(src0f->type == GGML_TYPE_F32);
    GGML_ASSERT(  dst->type == GGML_TYPE_F32);

    const int64_t ne00 = src0f->ne[0];
    const int64_t nrows = ggml_nrows(src0f);

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    rms_norm_back_f32_cuda(grad_d, src0f_d, dst_d, ne00, nrows, eps, stream);
}

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    l2_norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
}
