// Q2_K/Q3_K/Q4_K/Q5_K/Q6_K skinny GEMM for sm_70 (Volta).
//
// Design follows the QPN8 execution layout of q8-skinny.cu (itself adapted from 1Cat-vLLM
// fp8_qpn8_sm70.cu, Apache-2.0) and the int4 scale/bias folding of 1Cat's awq_qpn_m1_sm70.cu
// and ninfer-v100's q4 Volta kernels. The QPN8 layout is derived from dnv2003/v100-skinny
// (MIT) and its block-scale adaptation in haohervchb/sglang-V100. See licenses/LICENSE-v100-skinny in
// the repository root, and q4k-skinny.cuh for the repacked weight layout.

#include "common.cuh"
#include "convert.cuh"
#include "q-skinny-common.cuh"
#include "q4k-skinny.cuh"

#include <algorithm>
#include <vector>

static char q4k_skinny_marker = 0;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

struct qskinny_code {
    unsigned long long lo, hi;
};

struct qskinny_rec6  { uint8_t b[6];  };
struct qskinny_rec10 { uint8_t b[10]; };
struct qskinny_rec12 { uint8_t b[12]; };

template <ggml_type T> struct qskinny_codec;

static __device__ __forceinline__ unsigned qskinny_code_get(const qskinny_code rec, const int off, const int bits) {
    const unsigned mask = (1u << bits) - 1;
    if (off + bits <= 64) {
        return (unsigned) (rec.lo >> off) & mask;
    }
    if (off >= 64) {
        return (unsigned) (rec.hi >> (off - 64)) & mask;
    }
    return (unsigned) ((rec.lo >> off) | (rec.hi << (64 - off))) & mask;
}

static __device__ __forceinline__ void qskinny_code_put(qskinny_code & rec, const unsigned code, const int off, const int bits) {
    if (off < 64) {
        rec.lo |= (unsigned long long) code << off;
        if (off + bits > 64) {
            rec.hi |= (unsigned long long) code >> (64 - off);
        }
    } else {
        rec.hi |= (unsigned long long) code << (off - 64);
    }
}

static __device__ __forceinline__ uint8_t qskinny_scale_byte(const unsigned long long s_lo,
                                                             const unsigned long long s_hi, const int i) {
    return (uint8_t) ((i < 8 ? s_lo : s_hi) >> (8 * (i & 7)));
}

template <> struct qskinny_codec<GGML_TYPE_Q4_K> {
    using record_t = uint2;
    using meta_t   = uint4;
    static constexpr int record_bytes      = 8;
    static constexpr int meta_bytes        = 16;
    static constexpr int bits_per_value    = 4;
    static constexpr int block_bytes       = 144;
    static constexpr int values_per_record = 16;
    static constexpr int values_per_meta   = 256;
    static constexpr int values_per_sub_block = 32;

    static __host__ __device__ constexpr size_t codes_bytes(size_t n, size_t k) {
        return n * k * record_bytes / values_per_record;
    }

    static __device__ __forceinline__ qskinny_code load_record(const record_t * p) {
        const uint2 r = __ldcs(p);
        return { (unsigned long long) r.x | ((unsigned long long) r.y << 32), 0 };
    }

    static __device__ __forceinline__ meta_t load_meta(const uint8_t * p) {
        return __ldcs(reinterpret_cast<const meta_t *>(p));
    }

    static __device__ __forceinline__ void store_record(const qskinny_code rec, uint8_t * p) {
        *reinterpret_cast<uint2 *>(p) = make_uint2((unsigned) rec.lo, (unsigned) (rec.lo >> 32));
    }

    static __device__ __forceinline__ void store_meta(const meta_t meta, uint8_t * p) {
        *reinterpret_cast<meta_t *>(p) = meta;
    }

    static __device__ __forceinline__ meta_t pack_meta(const uint8_t * block) {
        return *reinterpret_cast<const meta_t *>(block);
    }

    static __device__ __forceinline__ qskinny_code pack_record(const uint8_t * block, const int g) {
        const uint8_t * qs = block + 16;
        const int qs_base  = 32 * (g >> 2) + ((g & 1) ? 16 : 0);
        const int qs_shift = (g & 2) ? 4 : 0;
        qskinny_code rec = { 0, 0 };
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int slot = qpn8_physical_k(j);
            qskinny_code_put(rec, (qs[qs_base + j] >> qs_shift) & 0xF, 4 * slot, 4);
        }
        return rec;
    }

    static __device__ __forceinline__ void unpack_block(const meta_t meta, const qskinny_code recs[16], uint8_t * block) {
        *reinterpret_cast<meta_t *>(block) = meta;
        uint8_t * qs = block + 16;
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int g_lo = sb * 4 + h;
                const int g_hi = sb * 4 + 2 + h;
                union { uint8_t b[16]; uint4 v; } u;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const int slot = qpn8_physical_k(j);
                    const unsigned lo = qskinny_code_get(recs[g_lo], 4 * slot, 4);
                    const unsigned hi = qskinny_code_get(recs[g_hi], 4 * slot, 4);
                    u.b[j] = (uint8_t) (lo | (hi << 4));
                }
                *reinterpret_cast<uint4 *>(qs + 32 * sb + 16 * h) = u.v;
            }
        }
    }

    static __device__ __forceinline__ uint8_t meta_byte(const uint4 meta, const int i) {

        const unsigned word = i < 4 ? meta.y : i < 8 ? meta.z : meta.w;
        return (uint8_t) (word >> (8 * (i & 3)));
    }

    static __device__ __forceinline__ void get_scale_min(const uint4 meta, const int j,
                                                         uint8_t & sc, uint8_t & m) {
        if (j < 4) {
            sc = meta_byte(meta, j) & 63;
            m  = meta_byte(meta, j + 4) & 63;
        } else {
            sc = (meta_byte(meta, j + 4) & 0x0F) | ((meta_byte(meta, j - 4) >> 6) << 4);
            m  = (meta_byte(meta, j + 4) >> 4)   | ((meta_byte(meta, j)     >> 6) << 4);
        }
    }

    static __device__ __forceinline__ void decode_record(const qskinny_code rec, half2 out[8]) {
        const unsigned rx = (unsigned) rec.lo;
        const unsigned ry = (unsigned) (rec.lo >> 32);

        const unsigned pairs[4] = {
            __byte_perm(rx, 0, 0x0200),   
            __byte_perm(rx, 0, 0x0301),   
            __byte_perm(ry, 0, 0x0200),   
            __byte_perm(ry, 0, 0x0301),   
        };
        const unsigned offset_bits = 0x64006400u;  
        const half2 offset = *reinterpret_cast<const half2 *>(&offset_bits);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned lo = (pairs[i] & 0x000F000Fu) | offset_bits;
            const unsigned hi = ((pairs[i] >> 4) & 0x000F000Fu) | offset_bits;
            out[2*i + 0] = __hsub2(*reinterpret_cast<const half2 *>(&lo), offset);
            out[2*i + 1] = __hsub2(*reinterpret_cast<const half2 *>(&hi), offset);
        }
    }

    static __device__ __forceinline__ void decode(const qskinny_code records[2], const uint4 meta,
                                                  const int sub_block, half2 out[16]) {
        decode_record(records[0], out);
        decode_record(records[1], out + 8);

        uint8_t sc, m;
        get_scale_min(meta, sub_block, sc, m);
        const half2 dm = *reinterpret_cast<const half2 *>(&meta.x);
        const float d    = __half2float(__low2half(dm));
        const float dmin = __half2float(__high2half(dm));

        const half2 scale2 = __float2half2_rn(d * (float) sc);
        const half2 bias2  = __float2half2_rn(-dmin * (float) m);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            out[i] = __hfma2(out[i], scale2, bias2);
        }
    }
};

template <> struct qskinny_codec<GGML_TYPE_Q5_K> {
    using record_t = qskinny_rec10;
    using meta_t   = uint4;
    static constexpr int record_bytes      = 10;
    static constexpr int meta_bytes        = 16;
    static constexpr int bits_per_value    = 5;
    static constexpr int block_bytes       = 176;
    static constexpr int values_per_record = 16;
    static constexpr int values_per_meta   = 256;
    static constexpr int values_per_sub_block = 32;

    static __host__ __device__ constexpr size_t codes_bytes(size_t n, size_t k) {
        return n * k * record_bytes / values_per_record;
    }

    static __device__ __forceinline__ qskinny_code load_record(const record_t * p) {
        const unsigned short * w = reinterpret_cast<const unsigned short *>(p);
        qskinny_code rec = { 0, 0 };
        rec.lo = (unsigned long long) w[0] | ((unsigned long long) w[1] << 16) |
                 ((unsigned long long) w[2] << 32) | ((unsigned long long) w[3] << 48);
        rec.hi = w[4];
        return rec;
    }

    static __device__ __forceinline__ meta_t load_meta(const uint8_t * p) {
        return __ldcs(reinterpret_cast<const meta_t *>(p));
    }

    static __device__ __forceinline__ void store_record(const qskinny_code rec, uint8_t * p) {
        unsigned short * w = reinterpret_cast<unsigned short *>(p);
        for (int i = 0; i < 4; ++i) {
            w[i] = (unsigned short) (rec.lo >> (16 * i));
        }
        w[4] = (unsigned short) rec.hi;
    }

    static __device__ __forceinline__ void store_meta(const meta_t meta, uint8_t * p) {
        *reinterpret_cast<meta_t *>(p) = meta;
    }

    static __device__ __forceinline__ meta_t pack_meta(const uint8_t * block) {
        return *reinterpret_cast<const meta_t *>(block);
    }

    static __device__ __forceinline__ qskinny_code pack_record(const uint8_t * block, const int g) {
        const int sb = g >> 1;
        const uint8_t * ql = block + 48;
        const uint8_t * qh = block + 16;
        const int ql_base  = 32 * (g >> 2) + ((g & 1) ? 16 : 0);
        const int ql_shift = (g & 2) ? 4 : 0;
        const int qh_base  = 16 * (g & 1);
        qskinny_code rec = { 0, 0 };
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int slot = qpn8_physical_k(j);
            const unsigned code = ((ql[ql_base + j] >> ql_shift) & 0xF) |
                                  (((qh[qh_base + j] >> sb) & 1) << 4);
            qskinny_code_put(rec, code, 5 * slot, 5);
        }
        return rec;
    }

    static __device__ __forceinline__ void unpack_block(const meta_t meta, const qskinny_code recs[16], uint8_t * block) {
        *reinterpret_cast<meta_t *>(block) = meta;
        uint8_t * qh = block + 16;
        uint8_t * ql = block + 48;
#pragma unroll
        for (int b = 0; b < 32; ++b) qh[b] = 0;
#pragma unroll
        for (int b = 0; b < 128; ++b) ql[b] = 0;
#pragma unroll
        for (int g = 0; g < 16; ++g) {
            const int sb       = g >> 1;
            const int ql_base  = 32 * (g >> 2) + ((g & 1) ? 16 : 0);
            const int ql_shift = (g & 2) ? 4 : 0;
            const int qh_base  = 16 * (g & 1);
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int slot = qpn8_physical_k(j);
                const unsigned code = qskinny_code_get(recs[g], 5 * slot, 5);
                ql[ql_base + j] |= (uint8_t) ((code & 0xF) << ql_shift);
                qh[qh_base + j] |= (uint8_t) (((code >> 4) & 1) << sb);
            }
        }
    }

    static __device__ __forceinline__ void decode(const qskinny_code records[2], const meta_t meta,
                                                  const int sub_block, half2 out[16]) {
        uint8_t sc, m;

        qskinny_codec<GGML_TYPE_Q4_K>::get_scale_min(meta, sub_block, sc, m);
        const half2 dm = *reinterpret_cast<const half2 *>(&meta.x);
        const float dall = __half2float(__low2half(dm));
        const float dmin = __half2float(__high2half(dm));

        const half2 scale2 = __float2half2_rn(dall * (float) sc);
        const half2 bias2  = __float2half2_rn(-dmin * (float) m);
        const unsigned offset_bits = 0x64006400u;  
        const half2 offset = *reinterpret_cast<const half2 *>(&offset_bits);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {

                const int s = (i & 3) + 8 * (i >> 2);
                const unsigned q0 = qskinny_code_get(records[r], 5 * s, 5);
                const unsigned q1 = qskinny_code_get(records[r], 5 * (s + 4), 5);
                const unsigned h = (0x6400u | q0) | ((0x6400u | q1) << 16);
                out[8*r + i] = __hfma2(__hsub2(*reinterpret_cast<const half2 *>(&h), offset),
                                       scale2, bias2);
            }
        }
    }
};

template <> struct qskinny_codec<GGML_TYPE_Q6_K> {
    using record_t = qskinny_rec12;
    struct meta_t {
        unsigned long long s_lo, s_hi;
        unsigned short d;
    };
    static constexpr int record_bytes      = 12;
    static constexpr int meta_bytes        = 18;
    static constexpr int bits_per_value    = 6;
    static constexpr int block_bytes       = 210;
    static constexpr int values_per_record = 16;
    static constexpr int values_per_meta   = 256;
    static constexpr int values_per_sub_block = 32;

    static __host__ __device__ constexpr size_t codes_bytes(size_t n, size_t k) {
        return n * k * record_bytes / values_per_record;
    }

    static __device__ __forceinline__ qskinny_code load_record(const record_t * p) {
        const unsigned * w = reinterpret_cast<const unsigned *>(p);
        return { (unsigned long long) w[0] | ((unsigned long long) w[1] << 32), w[2] };
    }

    static __device__ __forceinline__ meta_t load_meta(const uint8_t * p) {
        const unsigned short * w = reinterpret_cast<const unsigned short *>(p);
        meta_t meta;
        meta.s_lo = (unsigned long long) w[0] | ((unsigned long long) w[1] << 16) |
                    ((unsigned long long) w[2] << 32) | ((unsigned long long) w[3] << 48);
        meta.s_hi = (unsigned long long) w[4] | ((unsigned long long) w[5] << 16) |
                    ((unsigned long long) w[6] << 32) | ((unsigned long long) w[7] << 48);
        meta.d = w[8];
        return meta;
    }

    static __device__ __forceinline__ void store_record(const qskinny_code rec, uint8_t * p) {
        unsigned * w = reinterpret_cast<unsigned *>(p);
        w[0] = (unsigned) rec.lo;
        w[1] = (unsigned) (rec.lo >> 32);
        w[2] = (unsigned) rec.hi;
    }

    static __device__ __forceinline__ void store_meta(const meta_t meta, uint8_t * p) {
        unsigned short * w = reinterpret_cast<unsigned short *>(p);
        for (int i = 0; i < 4; ++i) {
            w[i]     = (unsigned short) (meta.s_lo >> (16 * i));
            w[4 + i] = (unsigned short) (meta.s_hi >> (16 * i));
        }
        w[8] = meta.d;
    }

    static __device__ __forceinline__ meta_t pack_meta(const uint8_t * block) {
        return load_meta(block + 192);
    }

    static __device__ __forceinline__ qskinny_code pack_record(const uint8_t * block, const int g) {
        const int sb = g >> 1;
        const uint8_t * ql = block;
        const uint8_t * qh = block + 128;
        const int ql_base  = 32 * (sb & 1) + 16 * (g & 1) + 64 * (sb >> 2);
        const int ql_shift = (sb & 2) ? 4 : 0;
        const int qh_base  = 16 * (g & 1) + 32 * (sb >> 2);
        const int qh_shift = 2 * (sb & 3);
        qskinny_code rec = { 0, 0 };
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int slot = qpn8_physical_k(j);
            const unsigned code = ((ql[ql_base + j] >> ql_shift) & 0xF) |
                                  (((qh[qh_base + j] >> qh_shift) & 3) << 4);
            qskinny_code_put(rec, code, 6 * slot, 6);
        }
        return rec;
    }

    static __device__ __forceinline__ void unpack_block(const meta_t meta, const qskinny_code recs[16], uint8_t * block) {
        uint8_t * ql = block;
        uint8_t * qh = block + 128;
#pragma unroll
        for (int b = 0; b < 192; ++b) block[b] = 0;
        store_meta(meta, block + 192);
#pragma unroll
        for (int g = 0; g < 16; ++g) {
            const int sb       = g >> 1;
            const int ql_base  = 32 * (sb & 1) + 16 * (g & 1) + 64 * (sb >> 2);
            const int ql_shift = (sb & 2) ? 4 : 0;
            const int qh_base  = 16 * (g & 1) + 32 * (sb >> 2);
            const int qh_shift = 2 * (sb & 3);
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int slot = qpn8_physical_k(j);
                const unsigned code = qskinny_code_get(recs[g], 6 * slot, 6);
                ql[ql_base + j] |= (uint8_t) ((code & 0xF) << ql_shift);
                qh[qh_base + j] |= (uint8_t) (((code >> 4) & 3) << qh_shift);
            }
        }
    }

    static __device__ __forceinline__ void decode(const qskinny_code records[2], const meta_t meta,
                                                  const int sub_block, half2 out[16]) {
        const float d = __half2float(__ushort_as_half(meta.d));

        const unsigned offset_bits = 0x64206420u;  
        const half2 offset = *reinterpret_cast<const half2 *>(&offset_bits);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int sc = (int8_t) qskinny_scale_byte(meta.s_lo, meta.s_hi, 2 * sub_block + r);
            const half2 scale2 = __float2half2_rn(d * (float) sc);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int s = (i & 3) + 8 * (i >> 2);
                const unsigned q0 = qskinny_code_get(records[r], 6 * s, 6);
                const unsigned q1 = qskinny_code_get(records[r], 6 * (s + 4), 6);
                const unsigned h = (0x6400u | q0) | ((0x6400u | q1) << 16);
                out[8*r + i] = __hmul2(__hsub2(*reinterpret_cast<const half2 *>(&h), offset), scale2);
            }
        }
    }
};

template <> struct qskinny_codec<GGML_TYPE_Q2_K> {
    using record_t = uint32_t;
    struct meta_t {
        unsigned long long s_lo, s_hi;
        unsigned dm;
    };
    static constexpr int record_bytes      = 4;
    static constexpr int meta_bytes        = 20;
    static constexpr int bits_per_value    = 2;
    static constexpr int block_bytes       = 84;
    static constexpr int values_per_record = 16;
    static constexpr int values_per_meta   = 256;
    static constexpr int values_per_sub_block = 32;

    static __host__ __device__ constexpr size_t codes_bytes(size_t n, size_t k) {
        return n * k * record_bytes / values_per_record;
    }

    static __device__ __forceinline__ qskinny_code load_record(const record_t * p) {
        return { __ldcs(p), 0 };
    }

    static __device__ __forceinline__ meta_t load_meta(const uint8_t * p) {
        const unsigned * w = reinterpret_cast<const unsigned *>(p);
        meta_t meta;
        meta.s_lo = (unsigned long long) w[1] | ((unsigned long long) w[2] << 32);
        meta.s_hi = (unsigned long long) w[3] | ((unsigned long long) w[4] << 32);
        meta.dm   = w[0];
        return meta;
    }

    static __device__ __forceinline__ void store_record(const qskinny_code rec, uint8_t * p) {
        *reinterpret_cast<uint32_t *>(p) = (uint32_t) rec.lo;
    }

    static __device__ __forceinline__ void store_meta(const meta_t meta, uint8_t * p) {
        unsigned * w = reinterpret_cast<unsigned *>(p);
        w[0] = meta.dm;
        w[1] = (unsigned) meta.s_lo;
        w[2] = (unsigned) (meta.s_lo >> 32);
        w[3] = (unsigned) meta.s_hi;
        w[4] = (unsigned) (meta.s_hi >> 32);
    }

    static __device__ __forceinline__ meta_t pack_meta(const uint8_t * block) {
        return load_meta_from(block + 80, block);
    }

    static __device__ __forceinline__ meta_t load_meta_from(const uint8_t * dm_src, const uint8_t * scales_src) {
        meta_t meta;
        meta.dm   = *reinterpret_cast<const unsigned *>(dm_src);
        meta.s_lo = (unsigned long long) reinterpret_cast<const unsigned *>(scales_src)[0] |
                    ((unsigned long long) reinterpret_cast<const unsigned *>(scales_src)[1] << 32);
        meta.s_hi = (unsigned long long) reinterpret_cast<const unsigned *>(scales_src)[2] |
                    ((unsigned long long) reinterpret_cast<const unsigned *>(scales_src)[3] << 32);
        return meta;
    }

    static __device__ __forceinline__ qskinny_code pack_record(const uint8_t * block, const int g) {
        const int sb = g >> 1;
        const uint8_t * qs = block + 16;
        const int qs_base  = 32 * (sb >> 2) + 16 * (g & 1);
        const int qs_shift = 2 * (sb & 3);
        qskinny_code rec = { 0, 0 };
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int slot = qpn8_physical_k(j);
            qskinny_code_put(rec, (qs[qs_base + j] >> qs_shift) & 3, 2 * slot, 2);
        }
        return rec;
    }

    static __device__ __forceinline__ void unpack_block(const meta_t meta, const qskinny_code recs[16], uint8_t * block) {
        unsigned * w = reinterpret_cast<unsigned *>(block);
        w[0] = (unsigned) meta.s_lo;
        w[1] = (unsigned) (meta.s_lo >> 32);
        w[2] = (unsigned) meta.s_hi;
        w[3] = (unsigned) (meta.s_hi >> 32);
        *reinterpret_cast<unsigned *>(block + 80) = meta.dm;
        uint8_t * qs = block + 16;
#pragma unroll
        for (int b = 0; b < 64; ++b) qs[b] = 0;
#pragma unroll
        for (int g = 0; g < 16; ++g) {
            const int sb       = g >> 1;
            const int qs_base  = 32 * (sb >> 2) + 16 * (g & 1);
            const int qs_shift = 2 * (sb & 3);
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int slot = qpn8_physical_k(j);
                const unsigned code = qskinny_code_get(recs[g], 2 * slot, 2);
                qs[qs_base + j] |= (uint8_t) (code << qs_shift);
            }
        }
    }

    static __device__ __forceinline__ void decode(const qskinny_code records[2], const meta_t meta,
                                                  const int sub_block, half2 out[16]) {
        const float dall = __half2float(__ushort_as_half((unsigned short) meta.dm));
        const float dmin = __half2float(__ushort_as_half((unsigned short) (meta.dm >> 16)));
        const unsigned offset_bits = 0x64006400u;  
        const half2 offset = *reinterpret_cast<const half2 *>(&offset_bits);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int is = 2 * sub_block + r;
            const int sc = qskinny_scale_byte(meta.s_lo, meta.s_hi, is) & 0xF;
            const int mn = qskinny_scale_byte(meta.s_lo, meta.s_hi, is) >> 4;

            const half2 scale2 = __float2half2_rn(dall * (float) sc);
            const half2 bias2  = __float2half2_rn(-dmin * (float) mn);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int s = (i & 3) + 8 * (i >> 2);
                const unsigned q0 = qskinny_code_get(records[r], 2 * s, 2);
                const unsigned q1 = qskinny_code_get(records[r], 2 * (s + 4), 2);
                const unsigned h = (0x6400u | q0) | ((0x6400u | q1) << 16);
                out[8*r + i] = __hfma2(__hsub2(*reinterpret_cast<const half2 *>(&h), offset),
                                       scale2, bias2);
            }
        }
    }
};

template <> struct qskinny_codec<GGML_TYPE_Q3_K> {
    using record_t = qskinny_rec6;
    struct meta_t {
        unsigned long long s_lo, s_hi;
    };
    static constexpr int record_bytes      = 6;
    static constexpr int meta_bytes        = 14;
    static constexpr int bits_per_value    = 3;
    static constexpr int block_bytes       = 110;
    static constexpr int values_per_record = 16;
    static constexpr int values_per_meta   = 256;
    static constexpr int values_per_sub_block = 32;

    static __host__ __device__ constexpr size_t codes_bytes(size_t n, size_t k) {
        return n * k * record_bytes / values_per_record;
    }

    static __device__ __forceinline__ qskinny_code load_record(const record_t * p) {
        const unsigned short * w = reinterpret_cast<const unsigned short *>(p);
        return { (unsigned long long) w[0] | ((unsigned long long) w[1] << 16) |
                 ((unsigned long long) w[2] << 32), 0 };
    }

    static __device__ __forceinline__ meta_t load_meta(const uint8_t * p) {
        const unsigned short * w = reinterpret_cast<const unsigned short *>(p);
        meta_t meta;
        meta.s_lo = (unsigned long long) w[0] | ((unsigned long long) w[1] << 16) |
                    ((unsigned long long) w[2] << 32) | ((unsigned long long) w[3] << 48);

        meta.s_hi = (unsigned long long) w[4] | ((unsigned long long) w[5] << 16) |
                    ((unsigned long long) w[6] << 32);
        return meta;
    }

    static __device__ __forceinline__ void store_record(const qskinny_code rec, uint8_t * p) {
        unsigned short * w = reinterpret_cast<unsigned short *>(p);
        w[0] = (unsigned short) rec.lo;
        w[1] = (unsigned short) (rec.lo >> 16);
        w[2] = (unsigned short) (rec.lo >> 32);
    }

    static __device__ __forceinline__ void store_meta(const meta_t meta, uint8_t * p) {
        unsigned short * w = reinterpret_cast<unsigned short *>(p);
        for (int i = 0; i < 4; ++i) {
            w[i] = (unsigned short) (meta.s_lo >> (16 * i));
        }
        for (int i = 0; i < 3; ++i) {
            w[4 + i] = (unsigned short) (meta.s_hi >> (16 * i));
        }
    }

    static __device__ __forceinline__ meta_t pack_meta(const uint8_t * block) {
        return load_meta(block + 96);
    }

    static __device__ __forceinline__ qskinny_code pack_record(const uint8_t * block, const int g) {
        const int sb = g >> 1;
        const uint8_t * qs    = block + 32;
        const uint8_t * hmask = block;
        const int qs_base  = 32 * (sb >> 2) + 16 * (g & 1);
        const int qs_shift = 2 * (sb & 3);
        const int hm_base  = 16 * (g & 1);
        qskinny_code rec = { 0, 0 };
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int slot = qpn8_physical_k(j);
            const unsigned code = ((qs[qs_base + j] >> qs_shift) & 3) |
                                  (((hmask[hm_base + j] >> sb) & 1) << 2);
            qskinny_code_put(rec, code, 3 * slot, 3);
        }
        return rec;
    }

    static __device__ __forceinline__ void unpack_block(const meta_t meta, const qskinny_code recs[16], uint8_t * block) {
        uint8_t * hmask = block;
        uint8_t * qs    = block + 32;
#pragma unroll
        for (int b = 0; b < 96; ++b) block[b] = 0;
        store_meta(meta, block + 96);
#pragma unroll
        for (int g = 0; g < 16; ++g) {
            const int sb       = g >> 1;
            const int qs_base  = 32 * (sb >> 2) + 16 * (g & 1);
            const int qs_shift = 2 * (sb & 3);
            const int hm_base  = 16 * (g & 1);
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int slot = qpn8_physical_k(j);
                const unsigned code = qskinny_code_get(recs[g], 3 * slot, 3);
                qs[qs_base + j]    |= (uint8_t) ((code & 3) << qs_shift);
                hmask[hm_base + j] |= (uint8_t) (((code >> 2) & 1) << sb);
            }
        }
    }

    static __device__ __forceinline__ void decode(const qskinny_code records[2], const meta_t meta,
                                                  const int sub_block, half2 out[16]) {
        const float d_all = __half2float(__ushort_as_half((unsigned short) (meta.s_hi >> 32)));

        const unsigned offset_bits = 0x64086408u;  
        const half2 offset = *reinterpret_cast<const half2 *>(&offset_bits);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int is = 2 * sub_block + r;

            const int8_t us = is <  4 ? (qskinny_scale_byte(meta.s_lo, meta.s_hi, is - 0) & 0xF) |
                                        (((qskinny_scale_byte(meta.s_lo, meta.s_hi, is + 8) >> 0) & 3) << 4) :
                              is <  8 ? (qskinny_scale_byte(meta.s_lo, meta.s_hi, is - 0) & 0xF) |
                                        (((qskinny_scale_byte(meta.s_lo, meta.s_hi, is + 4) >> 2) & 3) << 4) :
                              is < 12 ? (qskinny_scale_byte(meta.s_lo, meta.s_hi, is - 8) >>  4) |
                                        (((qskinny_scale_byte(meta.s_lo, meta.s_hi, is + 0) >> 4) & 3) << 4) :
                                        (qskinny_scale_byte(meta.s_lo, meta.s_hi, is - 8) >>  4) |
                                        (((qskinny_scale_byte(meta.s_lo, meta.s_hi, is - 4) >> 6) & 3) << 4);
            const half2 scale2 = __float2half2_rn(d_all * (float) (us - 32));
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int s = (i & 3) + 8 * (i >> 2);
                const unsigned c0 = qskinny_code_get(records[r], 3 * s, 3);
                const unsigned c1 = qskinny_code_get(records[r], 3 * (s + 4), 3);
                const unsigned h0 = 0x6400u | ((c0 & 3) + ((c0 & 4) ? 8 : 4));
                const unsigned h1 = 0x6400u | ((c1 & 3) + ((c1 & 4) ? 8 : 4));
                const unsigned h = h0 | (h1 << 16);
                out[8*r + i] = __hmul2(__hsub2(*reinterpret_cast<const half2 *>(&h), offset), scale2);
            }
        }
    }
};

static_assert(qskinny_codec<GGML_TYPE_Q2_K>::block_bytes == sizeof(block_q2_K), "q2_K block size");
static_assert(qskinny_codec<GGML_TYPE_Q3_K>::block_bytes == sizeof(block_q3_K), "q3_K block size");
static_assert(qskinny_codec<GGML_TYPE_Q4_K>::block_bytes == sizeof(block_q4_K), "q4_K block size");
static_assert(qskinny_codec<GGML_TYPE_Q5_K>::block_bytes == sizeof(block_q5_K), "q5_K block size");
static_assert(qskinny_codec<GGML_TYPE_Q6_K>::block_bytes == sizeof(block_q6_K), "q6_K block size");
static_assert(qskinny_codec<GGML_TYPE_Q2_K>::record_bytes * 16 + qskinny_codec<GGML_TYPE_Q2_K>::meta_bytes == qskinny_codec<GGML_TYPE_Q2_K>::block_bytes, "q2_K packing");
static_assert(qskinny_codec<GGML_TYPE_Q3_K>::record_bytes * 16 + qskinny_codec<GGML_TYPE_Q3_K>::meta_bytes == qskinny_codec<GGML_TYPE_Q3_K>::block_bytes, "q3_K packing");
static_assert(qskinny_codec<GGML_TYPE_Q4_K>::record_bytes * 16 + qskinny_codec<GGML_TYPE_Q4_K>::meta_bytes == qskinny_codec<GGML_TYPE_Q4_K>::block_bytes, "q4_K packing");
static_assert(qskinny_codec<GGML_TYPE_Q5_K>::record_bytes * 16 + qskinny_codec<GGML_TYPE_Q5_K>::meta_bytes == qskinny_codec<GGML_TYPE_Q5_K>::block_bytes, "q5_K packing");
static_assert(qskinny_codec<GGML_TYPE_Q6_K>::record_bytes * 16 + qskinny_codec<GGML_TYPE_Q6_K>::meta_bytes == qskinny_codec<GGML_TYPE_Q6_K>::block_bytes, "q6_K packing");

template <ggml_type T>
__global__ void qskinny_repack_kernel(const uint8_t * __restrict__ src, uint8_t * __restrict__ codes,
                                      uint8_t * __restrict__ meta, int n, int k, int tile0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    using codec = qskinny_codec<T>;
    const int blocks_k = k >> 8;
    const int tile = tile0 + blockIdx.x;
    uint8_t * codes_tile = codes + (size_t) blockIdx.x * 32 * (k >> 4) * codec::record_bytes;
    const int lane   = (int) (threadIdx.x & 31u);
    const int warp   = (int) (threadIdx.x >> 5);
    const int nwarps = (int) (blockDim.x >> 5);
    const int row    = qpn8_col_from_lane(lane);
    const uint8_t * row_src = src + ((size_t) blockIdx.x * 32 + row) * (size_t) blocks_k * codec::block_bytes;
    for (int kb = (int) blockIdx.y * nwarps + warp; kb < blocks_k; kb += (int) gridDim.y * nwarps) {
        const uint8_t * block = row_src + (size_t) kb * codec::block_bytes;
        codec::store_meta(codec::pack_meta(block),
                          meta + ((size_t) kb * n + (size_t) tile * 32 + lane) * codec::meta_bytes);
#pragma unroll
        for (int g = 0; g < 16; ++g) {
            codec::store_record(codec::pack_record(block, g),
                                codes_tile + (((size_t) kb * 16 + g) * 32 + lane) * codec::record_bytes);
        }
    }
#else
    NO_DEVICE_CODE;
    GGML_UNUSED_VARS(src, codes, meta, n, k, tile0);
#endif
}

template <ggml_type T>
__global__ void qskinny_unpack_kernel(const uint8_t * __restrict__ codes, const uint8_t * __restrict__ meta,
                                      uint8_t * __restrict__ dst, int n, int k, int tile0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    using codec = qskinny_codec<T>;
    const int blocks_k = k >> 8;
    const int tile = tile0 + blockIdx.x;
    const uint8_t * codes_tile = codes + (size_t) blockIdx.x * 32 * (k >> 4) * codec::record_bytes;
    const int lane   = (int) (threadIdx.x & 31u);
    const int warp   = (int) (threadIdx.x >> 5);
    const int nwarps = (int) (blockDim.x >> 5);
    const int row    = qpn8_col_from_lane(lane);
    uint8_t * row_dst = dst + ((size_t) blockIdx.x * 32 + row) * (size_t) blocks_k * codec::block_bytes;
    for (int kb = (int) blockIdx.y * nwarps + warp; kb < blocks_k; kb += (int) gridDim.y * nwarps) {
        uint8_t * block = row_dst + (size_t) kb * codec::block_bytes;
        const typename codec::meta_t m = codec::load_meta(
            meta + ((size_t) kb * n + (size_t) tile * 32 + lane) * codec::meta_bytes);
        qskinny_code recs[16];
#pragma unroll
        for (int g = 0; g < 16; ++g) {
            const uint8_t * rp = codes_tile + (((size_t) kb * 16 + g) * 32 + lane) * codec::record_bytes;
            recs[g] = codec::load_record(reinterpret_cast<const typename codec::record_t *>(rp));
        }
        codec::unpack_block(m, recs, block);
    }
#else
    NO_DEVICE_CODE;
    GGML_UNUSED_VARS(codes, meta, dst, n, k, tile0);
#endif
}

template <ggml_type T>
__global__ void qskinny_to_f16_kernel(half * __restrict__ output, const uint8_t * __restrict__ codes,
                                      int n, int k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    using codec = qskinny_codec<T>;

    __shared__ __align__(16) half2 tile_smem[32][codec::values_per_meta / 2 + 4];
    __shared__ __align__(16) typename codec::meta_t meta_smem[32];

    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int tile   = blockIdx.y;
    const int kb     = blockIdx.x;
    const int groups = k >> 4;

    if (warp == 0) {
        meta_smem[lane] = codec::load_meta(codes + codec::codes_bytes(n, k) +
                                           (size_t) codec::meta_bytes * ((size_t) kb * n + tile * 32 + lane));
    }
    __syncthreads();

    const int group = kb * (codec::values_per_meta / codec::values_per_record) + 2 * warp;
    const typename codec::record_t * code_ptr = reinterpret_cast<const typename codec::record_t *>(codes);
    const qskinny_code records[2] = {
        codec::load_record(code_ptr + ((size_t) tile * groups + group) * 32 + lane),
        codec::load_record(code_ptr + ((size_t) tile * groups + group + 1) * 32 + lane),
    };
    half2 weights[codec::values_per_sub_block / 2];
    codec::decode(records, meta_smem[lane], warp, weights);

    half2 * smem_row = tile_smem[qpn8_col_from_lane(lane)];
#pragma unroll
    for (int i = 0; i < codec::values_per_sub_block / 2; ++i) {
        smem_row[warp * (codec::values_per_sub_block / 2) + i] = weights[i];
    }
    __syncthreads();

    half * out_tile = output + (size_t) tile * 32 * k + (size_t) kb * codec::values_per_meta;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = threadIdx.x + i * 256;
        const int row = idx >> 5;
        const int col = (idx & 31) << 2;
        const uint4 value = *reinterpret_cast<const uint4 *>(&tile_smem[row][col]);
        *reinterpret_cast<uint4 *>(out_tile + (size_t) row * k + col * 2) = value;
    }
#else
    NO_DEVICE_CODE;
    GGML_UNUSED_VARS(output, codes, n, k);
#endif
}

#define Q4K_SKINNY_MMA_8N8K4(C, A0, A1, B0, B1)                      \
  asm volatile(                                                      \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "              \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                 \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]),  \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                           \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

template <ggml_type T, int SplitK, int NAcc, bool M1Only = false, int RowTiles = 1>
__global__ void __launch_bounds__(32 * SplitK, RowTiles == 1 ? 2 : 1)
q4k_skinny_kernel(
    const uint8_t * __restrict__ codes, const half * __restrict__ input,
    float * __restrict__ output, int n, int k, int m) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    using codec = qskinny_codec<T>;
    static_assert(RowTiles == 1 || RowTiles == 2,
                  "Q4_K skinny supports one or two 8-row tiles");
    static_assert(!M1Only || RowTiles == 1,
                  "Q4_K skinny M=1 specialization uses one row tile");
    __shared__ float partials[SplitK][M1Only ? 32 : RowTiles * 256];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int tile = blockIdx.x;
    const int quadpair = (lane >> 2) & 3;
    const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int groups_k16 = k >> 4;

    const int sub_blocks = k >> 5;
    const int sub_blocks_per_warp = sub_blocks / SplitK;
    const int sub_block_begin = warp * sub_blocks_per_warp;
    const typename codec::record_t * code_ptr = reinterpret_cast<const typename codec::record_t *>(codes) +
                                                (size_t) tile * groups_k16 * 32 + lane;

    const uint8_t * meta_ptr = codes + codec::codes_bytes(n, k) +
                               (size_t) codec::meta_bytes * (tile * 32 + lane);

    float accum[RowTiles][NAcc][8];
#pragma unroll
    for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
#pragma unroll
        for (int chain = 0; chain < NAcc; ++chain) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                accum[row_tile][chain][i] = 0.0f;
            }
        }
    }
    int loaded_meta_kb = -1;
    typename codec::meta_t meta = {};

#pragma unroll 2
    for (int sub_block = sub_block_begin; sub_block < sub_block_begin + sub_blocks_per_warp; ++sub_block) {
        const int kb = sub_block >> 3;
        if (kb != loaded_meta_kb) {

            meta = codec::load_meta(meta_ptr + (size_t) kb * n * codec::meta_bytes);
            loaded_meta_kb = kb;
        }

        const int group = sub_block << 1;
        const qskinny_code records[2] = {  
            codec::load_record(code_ptr + (size_t) (group + 0) * 32),
            codec::load_record(code_ptr + (size_t) (group + 1) * 32),
        };
        half2 weights[codec::values_per_sub_block / 2];
        codec::decode(records, meta, sub_block & 7, weights);

        const unsigned * b = reinterpret_cast<const unsigned *>(weights);
#pragma unroll
        for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
            uint4 input01 = make_uint4(0, 0, 0, 0);
            uint4 input23 = make_uint4(0, 0, 0, 0);
            uint4 input45 = make_uint4(0, 0, 0, 0);
            uint4 input67 = make_uint4(0, 0, 0, 0);
            const int input_row_idx = row_tile * 8 + row;
            if (input_row_idx < m) {
                const half * input_row = input + (size_t) input_row_idx * k;
                input01 = *reinterpret_cast<const uint4 *>(input_row + group * 16);
                input23 = *reinterpret_cast<const uint4 *>(input_row + group * 16 + 8);
                input45 = *reinterpret_cast<const uint4 *>(input_row + group * 16 + 16);
                input67 = *reinterpret_cast<const uint4 *>(input_row + group * 16 + 24);
            }

            const unsigned * a0 = reinterpret_cast<const unsigned *>(&input01);
            const unsigned * a1 = reinterpret_cast<const unsigned *>(&input23);
            const unsigned * a2 = reinterpret_cast<const unsigned *>(&input45);
            const unsigned * a3 = reinterpret_cast<const unsigned *>(&input67);
            Q4K_SKINNY_MMA_8N8K4(accum[row_tile][0], a0[0], a0[1], b[0], b[1]);
            Q4K_SKINNY_MMA_8N8K4(accum[row_tile][1 % NAcc], a0[2], a0[3], b[2], b[3]);
            Q4K_SKINNY_MMA_8N8K4(accum[row_tile][2 % NAcc], a1[0], a1[1], b[4], b[5]);
            Q4K_SKINNY_MMA_8N8K4(accum[row_tile][3 % NAcc], a1[2], a1[3], b[6], b[7]);
            Q4K_SKINNY_MMA_8N8K4(accum[row_tile][0], a2[0], a2[1], b[8], b[9]);
            Q4K_SKINNY_MMA_8N8K4(accum[row_tile][1 % NAcc], a2[2], a2[3], b[10], b[11]);
            Q4K_SKINNY_MMA_8N8K4(accum[row_tile][2 % NAcc], a3[0], a3[1], b[12], b[13]);
            Q4K_SKINNY_MMA_8N8K4(accum[row_tile][3 % NAcc], a3[2], a3[3], b[14], b[15]);
        }
    }

#pragma unroll
    for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
#pragma unroll
        for (int chain = 1; chain < NAcc; ++chain) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                accum[row_tile][0][i] += accum[row_tile][chain][i];
            }
        }
    }

    if constexpr (M1Only) {
        if ((lane & 17) == 0) {
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
#pragma unroll
                for (int offset = 0; offset < 2; ++offset) {
                    const int i = pair * 4 + offset;
                    const int output_col =
                        offset | (((lane >> 1) & 1) << 1) | (pair << 2);
                    partials[warp][quadpair * 8 + output_col] = accum[0][0][i];
                }
            }
        }
    } else {
#pragma unroll
        for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int output_row =
                    row_tile * 8 + (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
                const int output_col =
                    (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
                partials[warp][output_row * 32 + quadpair * 8 + output_col] =
                    accum[row_tile][0][i];
            }
        }
    }
    __syncthreads();

    constexpr int kOutputElements = M1Only ? 32 : RowTiles * 256;
    for (int element = threadIdx.x; element < kOutputElements;
         element += blockDim.x) {
        float value = 0.0f;
#pragma unroll
        for (int k_warp = 0; k_warp < SplitK; ++k_warp) {
            value += partials[k_warp][element];
        }
        if constexpr (M1Only) {
            output[tile * 32 + element] = value;
        } else {
            const int output_row = element >> 5;
            const int output_col = element & 31;
            if (output_row < m) {
                output[(size_t) output_row * n + tile * 32 + output_col] = value;
            }
        }
    }
#else
    NO_DEVICE_CODE;
    GGML_UNUSED_VARS(codes, input, output, n, k, m);
#endif
}

struct q4k_skinny_seg {
    const uint8_t * codes;
    int             n;
    float *         dst;
    int             first_tile;
};

struct q4k_skinny_multi_params {
    q4k_skinny_seg seg[4];
    int n_seg;
    int n_tiles;
    const half * input;
    int k;
    int m;
};

template <ggml_type T, int SplitK, int NAcc, bool M1Only = false, int RowTiles = 1>
__global__ void __launch_bounds__(32 * SplitK, RowTiles == 1 ? 2 : 1)
q4k_skinny_multi_kernel(const q4k_skinny_multi_params p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    using codec = qskinny_codec<T>;
    static_assert(RowTiles == 1 || RowTiles == 2,
                  "Q4_K skinny multi supports one or two 8-row tiles");
    static_assert(!M1Only || RowTiles == 1,
                  "Q4_K skinny multi M=1 specialization uses one row tile");
    __shared__ float partials[SplitK][M1Only ? 32 : RowTiles * 256];

    int seg = 0;
    while (seg + 1 < p.n_seg && (int) blockIdx.x >= p.seg[seg + 1].first_tile) {
        ++seg;
    }
    const int n = p.seg[seg].n;
    const int k = p.k;
    const int m = p.m;
    const int tile = (int) blockIdx.x - p.seg[seg].first_tile;
    const uint8_t * codes = p.seg[seg].codes;
    const half * input = p.input;
    float * output = p.seg[seg].dst;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int quadpair = (lane >> 2) & 3;
    const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int groups_k16 = k >> 4;
    const int sub_blocks = k >> 5;
    const int sub_blocks_per_warp = sub_blocks / SplitK;
    const int sub_block_begin = warp * sub_blocks_per_warp;
    const typename codec::record_t * code_ptr = reinterpret_cast<const typename codec::record_t *>(codes) +
                                                (size_t) tile * groups_k16 * 32 + lane;

    const uint8_t * meta_ptr = codes + codec::codes_bytes(n, k) +
                               (size_t) codec::meta_bytes * (tile * 32 + lane);

    float accum[RowTiles][NAcc][8];
#pragma unroll
    for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
#pragma unroll
        for (int chain = 0; chain < NAcc; ++chain) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                accum[row_tile][chain][i] = 0.0f;
            }
        }
    }
    int loaded_meta_kb = -1;
    typename codec::meta_t meta = {};

#pragma unroll 2
    for (int sub_block = sub_block_begin; sub_block < sub_block_begin + sub_blocks_per_warp; ++sub_block) {
        const int kb = sub_block >> 3;
        if (kb != loaded_meta_kb) {
            meta = codec::load_meta(meta_ptr + (size_t) kb * n * codec::meta_bytes);
            loaded_meta_kb = kb;
        }

        const int group = sub_block << 1;
        const qskinny_code records[2] = {  
            codec::load_record(code_ptr + (size_t) (group + 0) * 32),
            codec::load_record(code_ptr + (size_t) (group + 1) * 32),
        };
        half2 weights[codec::values_per_sub_block / 2];
        codec::decode(records, meta, sub_block & 7, weights);

        const unsigned * b = reinterpret_cast<const unsigned *>(weights);
#pragma unroll
        for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
            uint4 input01 = make_uint4(0, 0, 0, 0);
            uint4 input23 = make_uint4(0, 0, 0, 0);
            uint4 input45 = make_uint4(0, 0, 0, 0);
            uint4 input67 = make_uint4(0, 0, 0, 0);
            const int input_row_idx = row_tile * 8 + row;
            if (input_row_idx < m) {
                const half * input_row = input + (size_t) input_row_idx * k;
                input01 = *reinterpret_cast<const uint4 *>(input_row + group * 16);
                input23 = *reinterpret_cast<const uint4 *>(input_row + group * 16 + 8);
                input45 = *reinterpret_cast<const uint4 *>(input_row + group * 16 + 16);
                input67 = *reinterpret_cast<const uint4 *>(input_row + group * 16 + 24);
            }

            const unsigned * a0 = reinterpret_cast<const unsigned *>(&input01);
            const unsigned * a1 = reinterpret_cast<const unsigned *>(&input23);
            const unsigned * a2 = reinterpret_cast<const unsigned *>(&input45);
            const unsigned * a3 = reinterpret_cast<const unsigned *>(&input67);
            Q4K_SKINNY_MMA_8N8K4(accum[row_tile][0], a0[0], a0[1], b[0], b[1]);
            Q4K_SKINNY_MMA_8N8K4(accum[row_tile][1 % NAcc], a0[2], a0[3], b[2], b[3]);
            Q4K_SKINNY_MMA_8N8K4(accum[row_tile][2 % NAcc], a1[0], a1[1], b[4], b[5]);
            Q4K_SKINNY_MMA_8N8K4(accum[row_tile][3 % NAcc], a1[2], a1[3], b[6], b[7]);
            Q4K_SKINNY_MMA_8N8K4(accum[row_tile][0], a2[0], a2[1], b[8], b[9]);
            Q4K_SKINNY_MMA_8N8K4(accum[row_tile][1 % NAcc], a2[2], a2[3], b[10], b[11]);
            Q4K_SKINNY_MMA_8N8K4(accum[row_tile][2 % NAcc], a3[0], a3[1], b[12], b[13]);
            Q4K_SKINNY_MMA_8N8K4(accum[row_tile][3 % NAcc], a3[2], a3[3], b[14], b[15]);
        }
    }

#pragma unroll
    for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
#pragma unroll
        for (int chain = 1; chain < NAcc; ++chain) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                accum[row_tile][0][i] += accum[row_tile][chain][i];
            }
        }
    }

    if constexpr (M1Only) {
        if ((lane & 17) == 0) {
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
#pragma unroll
                for (int offset = 0; offset < 2; ++offset) {
                    const int i = pair * 4 + offset;
                    const int output_col =
                        offset | (((lane >> 1) & 1) << 1) | (pair << 2);
                    partials[warp][quadpair * 8 + output_col] = accum[0][0][i];
                }
            }
        }
    } else {
#pragma unroll
        for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int output_row =
                    row_tile * 8 + (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
                const int output_col =
                    (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
                partials[warp][output_row * 32 + quadpair * 8 + output_col] =
                    accum[row_tile][0][i];
            }
        }
    }
    __syncthreads();

    constexpr int kOutputElements = M1Only ? 32 : RowTiles * 256;
    for (int element = threadIdx.x; element < kOutputElements;
         element += blockDim.x) {
        float value = 0.0f;
#pragma unroll
        for (int k_warp = 0; k_warp < SplitK; ++k_warp) {
            value += partials[k_warp][element];
        }
        if constexpr (M1Only) {
            output[tile * 32 + element] = value;
        } else {
            const int output_row = element >> 5;
            const int output_col = element & 31;
            if (output_row < m) {
                output[(size_t) output_row * n + tile * 32 + output_col] = value;
            }
        }
    }
#else
    NO_DEVICE_CODE;
    GGML_UNUSED(p);
#endif
}

template <ggml_type T, int SplitK, int NAcc, bool M1Only = false, int RowTiles = 1>
__global__ void __launch_bounds__(32 * SplitK, RowTiles == 1 ? 2 : 1)
q4k_skinny_gated_kernel(
    const uint8_t * __restrict__ gate_codes, const uint8_t * __restrict__ up_codes,
    const half * __restrict__ input, float * __restrict__ output,
    int n, int k, int m) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    using codec = qskinny_codec<T>;
    static_assert(RowTiles == 1 || RowTiles == 2,
                  "Q4_K skinny gated pair supports one or two 8-row tiles");
    static_assert(!M1Only || RowTiles == 1,
                  "Q4_K skinny gated M=1 specialization uses one row tile");
    constexpr int kOutputElements = M1Only ? 32 : RowTiles * 256;
    __shared__ float partials[SplitK][kOutputElements];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int tile = blockIdx.x;
    const int quadpair = (lane >> 2) & 3;
    const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int groups_k16 = k >> 4;
    const int sub_blocks = k >> 5;
    const int sub_blocks_per_warp = sub_blocks / SplitK;
    const int sub_block_begin = warp * sub_blocks_per_warp;

    float gate_red[(kOutputElements + 32 * SplitK - 1) / (32 * SplitK)];

#pragma unroll 1
    for (int projection = 0; projection < 2; ++projection) {
        const uint8_t * codes = projection ? up_codes : gate_codes;
        const typename codec::record_t * code_ptr = reinterpret_cast<const typename codec::record_t *>(codes) +
                                                    (size_t) tile * groups_k16 * 32 + lane;

        const uint8_t * meta_ptr = codes + codec::codes_bytes(n, k) +
                                   (size_t) codec::meta_bytes * (tile * 32 + lane);

        float accum[RowTiles][NAcc][8];
#pragma unroll
        for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
#pragma unroll
            for (int chain = 0; chain < NAcc; ++chain) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    accum[row_tile][chain][i] = 0.0f;
                }
            }
        }
        int loaded_meta_kb = -1;
        typename codec::meta_t meta = {};

#pragma unroll 2
        for (int sub_block = sub_block_begin; sub_block < sub_block_begin + sub_blocks_per_warp; ++sub_block) {
            const int kb = sub_block >> 3;
            if (kb != loaded_meta_kb) {
                meta = codec::load_meta(meta_ptr + (size_t) kb * n * codec::meta_bytes);
                loaded_meta_kb = kb;
            }

            const int group = sub_block << 1;
            const qskinny_code records[2] = {  
                codec::load_record(code_ptr + (size_t) (group + 0) * 32),
                codec::load_record(code_ptr + (size_t) (group + 1) * 32),
            };
            half2 weights[codec::values_per_sub_block / 2];
            codec::decode(records, meta, sub_block & 7, weights);

            const unsigned * b = reinterpret_cast<const unsigned *>(weights);
#pragma unroll
            for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
                uint4 input01 = make_uint4(0, 0, 0, 0);
                uint4 input23 = make_uint4(0, 0, 0, 0);
                uint4 input45 = make_uint4(0, 0, 0, 0);
                uint4 input67 = make_uint4(0, 0, 0, 0);
                const int input_row_idx = row_tile * 8 + row;
                if (input_row_idx < m) {
                    const half * input_row = input + (size_t) input_row_idx * k;
                    input01 = *reinterpret_cast<const uint4 *>(input_row + group * 16);
                    input23 = *reinterpret_cast<const uint4 *>(input_row + group * 16 + 8);
                    input45 = *reinterpret_cast<const uint4 *>(input_row + group * 16 + 16);
                    input67 = *reinterpret_cast<const uint4 *>(input_row + group * 16 + 24);
                }

                const unsigned * a0 = reinterpret_cast<const unsigned *>(&input01);
                const unsigned * a1 = reinterpret_cast<const unsigned *>(&input23);
                const unsigned * a2 = reinterpret_cast<const unsigned *>(&input45);
                const unsigned * a3 = reinterpret_cast<const unsigned *>(&input67);
                Q4K_SKINNY_MMA_8N8K4(accum[row_tile][0], a0[0], a0[1], b[0], b[1]);
                Q4K_SKINNY_MMA_8N8K4(accum[row_tile][1 % NAcc], a0[2], a0[3], b[2], b[3]);
                Q4K_SKINNY_MMA_8N8K4(accum[row_tile][2 % NAcc], a1[0], a1[1], b[4], b[5]);
                Q4K_SKINNY_MMA_8N8K4(accum[row_tile][3 % NAcc], a1[2], a1[3], b[6], b[7]);
                Q4K_SKINNY_MMA_8N8K4(accum[row_tile][0], a2[0], a2[1], b[8], b[9]);
                Q4K_SKINNY_MMA_8N8K4(accum[row_tile][1 % NAcc], a2[2], a2[3], b[10], b[11]);
                Q4K_SKINNY_MMA_8N8K4(accum[row_tile][2 % NAcc], a3[0], a3[1], b[12], b[13]);
                Q4K_SKINNY_MMA_8N8K4(accum[row_tile][3 % NAcc], a3[2], a3[3], b[14], b[15]);
            }
        }

#pragma unroll
        for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
#pragma unroll
            for (int chain = 1; chain < NAcc; ++chain) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    accum[row_tile][0][i] += accum[row_tile][chain][i];
                }
            }
        }

        if constexpr (M1Only) {
            if ((lane & 17) == 0) {
#pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
#pragma unroll
                    for (int offset = 0; offset < 2; ++offset) {
                        const int i = pair * 4 + offset;
                        const int output_col =
                            offset | (((lane >> 1) & 1) << 1) | (pair << 2);
                        partials[warp][quadpair * 8 + output_col] = accum[0][0][i];
                    }
                }
            }
        } else {
#pragma unroll
            for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int output_row =
                        row_tile * 8 + (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
                    const int output_col =
                        (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
                    partials[warp][output_row * 32 + quadpair * 8 + output_col] =
                        accum[row_tile][0][i];
                }
            }
        }
        __syncthreads();

        for (int element = threadIdx.x, slot = 0; element < kOutputElements;
             element += blockDim.x, ++slot) {
            float value = 0.0f;
#pragma unroll
            for (int k_warp = 0; k_warp < SplitK; ++k_warp) {
                value += partials[k_warp][element];
            }
            if (projection == 0) {
                gate_red[slot] = value;
            } else {
                const float gate = gate_red[slot];
                const float silu = gate / (1.0f + expf(-gate));
                if constexpr (M1Only) {
                    output[tile * 32 + element] = silu * value;
                } else {
                    const int output_row = element >> 5;
                    const int output_col = element & 31;
                    if (output_row < m) {
                        output[(size_t) output_row * n + tile * 32 + output_col] = silu * value;
                    }
                }
            }
        }
        __syncthreads();
    }
#else
    NO_DEVICE_CODE;
    GGML_UNUSED_VARS(gate_codes, up_codes, input, output, n, k, m);
#endif
}

struct q4k_skinny_config {
    int  split_k;
    int  n_acc;
};

static q4k_skinny_config q4k_skinny_config_for(const int64_t k) {
    return { k % 512 == 0 ? 16 : 8, k >= 4096 ? 2 : 1 };
}

template <ggml_type T, int SplitK, int NAcc, bool M1Only, int RowTiles>
static void q4k_skinny_launch(const uint8_t * codes, const half * input, float * output,
                              int n, int k, int m, cudaStream_t stream) {
    q4k_skinny_kernel<T, SplitK, NAcc, M1Only, RowTiles><<<n / 32, 32 * SplitK, 0, stream>>>(
        codes, input, output, n, k, m);
}

#define Q4K_SKINNY_LAUNCH(NAcc, M1Only, RowTiles)                                               \
    do {                                                                                        \
        switch (config.split_k) {                                                               \
            case 16: q4k_skinny_launch<T, 16, NAcc, M1Only, RowTiles>(codes,                     \
                         input, output, n, k, m, stream); break;                                \
            default: q4k_skinny_launch<T, 8, NAcc, M1Only, RowTiles>(codes,                      \
                         input, output, n, k, m, stream); break;                                \
        }                                                                                       \
    } while (0)

template <ggml_type T>
static void q4k_skinny_mul_mat_launch_t(const uint8_t * codes, const half * input, float * output,
                                        int n, int k, int m, cudaStream_t stream) {
    const q4k_skinny_config config = q4k_skinny_config_for(k);
    if (config.n_acc == 2) {
        if (m == 1) { Q4K_SKINNY_LAUNCH(2, true, 1); } else if (m <= 8) { Q4K_SKINNY_LAUNCH(2, false, 1); }
        else { Q4K_SKINNY_LAUNCH(2, false, 2); }
    } else {
        if (m == 1) { Q4K_SKINNY_LAUNCH(1, true, 1); } else if (m <= 8) { Q4K_SKINNY_LAUNCH(1, false, 1); }
        else { Q4K_SKINNY_LAUNCH(1, false, 2); }
    }
    CUDA_CHECK(cudaGetLastError());
}

#undef Q4K_SKINNY_LAUNCH

__global__ void q4k_skinny_swiglu_kernel(float * __restrict__ gate, const float * __restrict__ up,
                                         int count) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        const float g = gate[i];
        gate[i] = g / (1.0f + expf(-g)) * up[i];
    }
}
template <ggml_type T, int SplitK, int NAcc, bool M1Only, int RowTiles>
static void q4k_skinny_multi_launch(const q4k_skinny_multi_params & p, cudaStream_t stream) {
    q4k_skinny_multi_kernel<T, SplitK, NAcc, M1Only, RowTiles>
        <<<p.n_tiles, 32 * SplitK, 0, stream>>>(p);
}

#define Q4K_SKINNY_MULTI_LAUNCH(NAcc, M1Only, RowTiles)                                          \
    do {                                                                                         \
        switch (config.split_k) {                                                                \
            case 16: q4k_skinny_multi_launch<T, 16, NAcc, M1Only, RowTiles>(p, stream); break;    \
            default: q4k_skinny_multi_launch<T, 8, NAcc, M1Only, RowTiles>(p, stream); break;     \
        }                                                                                        \
    } while (0)

template <ggml_type T>
static void q4k_skinny_multi_mul_mat_launch_t(const q4k_skinny_multi_params & p, cudaStream_t stream) {
    const q4k_skinny_config config = q4k_skinny_config_for(p.k);
    if (config.n_acc == 2) {
        if (p.m == 1) { Q4K_SKINNY_MULTI_LAUNCH(2, true, 1); } else if (p.m <= 8) { Q4K_SKINNY_MULTI_LAUNCH(2, false, 1); }
        else { Q4K_SKINNY_MULTI_LAUNCH(2, false, 2); }
    } else {
        if (p.m == 1) { Q4K_SKINNY_MULTI_LAUNCH(1, true, 1); } else if (p.m <= 8) { Q4K_SKINNY_MULTI_LAUNCH(1, false, 1); }
        else { Q4K_SKINNY_MULTI_LAUNCH(1, false, 2); }
    }
}

#undef Q4K_SKINNY_MULTI_LAUNCH

static void q4k_skinny_multi_mul_mat_launch(ggml_type type, const q4k_skinny_multi_params & p,
                                            cudaStream_t stream) {
    switch (type) {
        case GGML_TYPE_Q2_K: q4k_skinny_multi_mul_mat_launch_t<GGML_TYPE_Q2_K>(p, stream); break;
        case GGML_TYPE_Q3_K: q4k_skinny_multi_mul_mat_launch_t<GGML_TYPE_Q3_K>(p, stream); break;
        case GGML_TYPE_Q4_K: q4k_skinny_multi_mul_mat_launch_t<GGML_TYPE_Q4_K>(p, stream); break;
        case GGML_TYPE_Q5_K: q4k_skinny_multi_mul_mat_launch_t<GGML_TYPE_Q5_K>(p, stream); break;
        case GGML_TYPE_Q6_K: q4k_skinny_multi_mul_mat_launch_t<GGML_TYPE_Q6_K>(p, stream); break;
        default: GGML_ASSERT(!"q4k skinny: unknown type");
    }
    CUDA_CHECK(cudaGetLastError());
}

template <ggml_type T, int SplitK, int NAcc, bool M1Only, int RowTiles>
static void q4k_skinny_gated_launch(const uint8_t * gate_codes, const uint8_t * up_codes,
                                    const half * input, float * output, int n, int k, int m,
                                    cudaStream_t stream) {
    q4k_skinny_gated_kernel<T, SplitK, NAcc, M1Only, RowTiles>
        <<<n / 32, 32 * SplitK, 0, stream>>>(gate_codes, up_codes, input, output, n, k, m);
}

#define Q4K_SKINNY_GATED_LAUNCH(NAcc, M1Only, RowTiles)                                        \
    do {                                                                                       \
        switch (config.split_k) {                                                              \
            case 16: q4k_skinny_gated_launch<T, 16, NAcc, M1Only, RowTiles>(                    \
                         gate_codes, up_codes, input, output, n, k, m, stream); break;         \
            default: q4k_skinny_gated_launch<T, 8, NAcc, M1Only, RowTiles>(                     \
                         gate_codes, up_codes, input, output, n, k, m, stream); break;         \
        }                                                                                      \
    } while (0)

template <ggml_type T>
static void q4k_skinny_gated_mul_mat_launch_t(const uint8_t * gate_codes, const uint8_t * up_codes,
                                              const half * input, float * output, int n, int k, int m,
                                              cudaStream_t stream) {
    const q4k_skinny_config config = q4k_skinny_config_for(k);
    if (config.n_acc == 2) {
        if (m == 1) { Q4K_SKINNY_GATED_LAUNCH(2, true, 1); } else if (m <= 8) { Q4K_SKINNY_GATED_LAUNCH(2, false, 1); }
        else { Q4K_SKINNY_GATED_LAUNCH(2, false, 2); }
    } else {
        if (m == 1) { Q4K_SKINNY_GATED_LAUNCH(1, true, 1); } else if (m <= 8) { Q4K_SKINNY_GATED_LAUNCH(1, false, 1); }
        else { Q4K_SKINNY_GATED_LAUNCH(1, false, 2); }
    }
}

#undef Q4K_SKINNY_GATED_LAUNCH

static void q4k_skinny_gated_mul_mat_launch(ggml_type type, const uint8_t * gate_codes,
                                            const uint8_t * up_codes, const half * input,
                                            float * output, int n, int k, int m,
                                            cudaStream_t stream) {
    switch (type) {
        case GGML_TYPE_Q2_K: q4k_skinny_gated_mul_mat_launch_t<GGML_TYPE_Q2_K>(gate_codes, up_codes, input, output, n, k, m, stream); break;
        case GGML_TYPE_Q3_K: q4k_skinny_gated_mul_mat_launch_t<GGML_TYPE_Q3_K>(gate_codes, up_codes, input, output, n, k, m, stream); break;
        case GGML_TYPE_Q4_K: q4k_skinny_gated_mul_mat_launch_t<GGML_TYPE_Q4_K>(gate_codes, up_codes, input, output, n, k, m, stream); break;
        case GGML_TYPE_Q5_K: q4k_skinny_gated_mul_mat_launch_t<GGML_TYPE_Q5_K>(gate_codes, up_codes, input, output, n, k, m, stream); break;
        case GGML_TYPE_Q6_K: q4k_skinny_gated_mul_mat_launch_t<GGML_TYPE_Q6_K>(gate_codes, up_codes, input, output, n, k, m, stream); break;
        default: GGML_ASSERT(!"q4k skinny: unknown type");
    }
    CUDA_CHECK(cudaGetLastError());
}

template <ggml_type T, int SplitK>
__global__ void q4k_skinny_m32_kernel(
    const uint8_t * __restrict__ codes, const half * __restrict__ input,
    float * __restrict__ output, int n, int k, int m) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    using codec = qskinny_codec<T>;
    static_assert(SplitK == 12 || SplitK == 16,
                  "Q4_K skinny M=32 two-phase kernel supports split-12 or split-16");
    constexpr int kPhysicalWarps = SplitK / 2;
    constexpr int kRowTiles = 4;
    constexpr int kOutputElements = kRowTiles * 256;
    __shared__ float reduction_storage[kPhysicalWarps + 1][kOutputElements];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int tile = blockIdx.x;
    const int quadpair = (lane >> 2) & 3;
    const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int groups_k16 = k >> 4;
    const int sub_blocks = k >> 5;
    const int sub_blocks_per_warp = sub_blocks / SplitK;
    const typename codec::record_t * code_ptr = reinterpret_cast<const typename codec::record_t *>(codes) +
                                                (size_t) tile * groups_k16 * 32 + lane;

    const uint8_t * meta_ptr = codes + codec::codes_bytes(n, k) +
                               (size_t) codec::meta_bytes * (tile * 32 + lane);

#pragma unroll
    for (int phase = 0; phase < 2; ++phase) {
        float accum[kRowTiles][2][8];
#pragma unroll
        for (int row_tile = 0; row_tile < kRowTiles; ++row_tile) {
#pragma unroll
            for (int chain = 0; chain < 2; ++chain) {
#pragma unroll
                for (int index = 0; index < 8; ++index) {
                    accum[row_tile][chain][index] = 0.0f;
                }
            }
        }

        const int logical_warp = warp + phase * kPhysicalWarps;
        const int sub_block_begin = logical_warp * sub_blocks_per_warp;
        int loaded_meta_kb = -1;
        typename codec::meta_t meta = {};
#pragma unroll 2
        for (int sub_block = sub_block_begin; sub_block < sub_block_begin + sub_blocks_per_warp; ++sub_block) {
            const int kb = sub_block >> 3;
            if (kb != loaded_meta_kb) {
                meta = codec::load_meta(meta_ptr + (size_t) kb * n * codec::meta_bytes);
                loaded_meta_kb = kb;
            }

            const int group = sub_block << 1;
            const qskinny_code records[2] = {  
                codec::load_record(code_ptr + (size_t) (group + 0) * 32),
                codec::load_record(code_ptr + (size_t) (group + 1) * 32),
            };
            half2 weights[codec::values_per_sub_block / 2];
            codec::decode(records, meta, sub_block & 7, weights);

            const unsigned * b = reinterpret_cast<const unsigned *>(weights);
#pragma unroll
            for (int row_tile = 0; row_tile < kRowTiles; ++row_tile) {
                uint4 input01 = make_uint4(0, 0, 0, 0);
                uint4 input23 = make_uint4(0, 0, 0, 0);
                uint4 input45 = make_uint4(0, 0, 0, 0);
                uint4 input67 = make_uint4(0, 0, 0, 0);
                const int input_row_idx = row_tile * 8 + row;
                if (input_row_idx < m) {
                    const half * input_row = input + (size_t) input_row_idx * k;
                    input01 = *reinterpret_cast<const uint4 *>(input_row + group * 16);
                    input23 = *reinterpret_cast<const uint4 *>(input_row + group * 16 + 8);
                    input45 = *reinterpret_cast<const uint4 *>(input_row + group * 16 + 16);
                    input67 = *reinterpret_cast<const uint4 *>(input_row + group * 16 + 24);
                }

                const unsigned * a0 = reinterpret_cast<const unsigned *>(&input01);
                const unsigned * a1 = reinterpret_cast<const unsigned *>(&input23);
                const unsigned * a2 = reinterpret_cast<const unsigned *>(&input45);
                const unsigned * a3 = reinterpret_cast<const unsigned *>(&input67);
                Q4K_SKINNY_MMA_8N8K4(accum[row_tile][0], a0[0], a0[1], b[0], b[1]);
                Q4K_SKINNY_MMA_8N8K4(accum[row_tile][1], a0[2], a0[3], b[2], b[3]);
                Q4K_SKINNY_MMA_8N8K4(accum[row_tile][0], a1[0], a1[1], b[4], b[5]);
                Q4K_SKINNY_MMA_8N8K4(accum[row_tile][1], a1[2], a1[3], b[6], b[7]);
                Q4K_SKINNY_MMA_8N8K4(accum[row_tile][0], a2[0], a2[1], b[8], b[9]);
                Q4K_SKINNY_MMA_8N8K4(accum[row_tile][1], a2[2], a2[3], b[10], b[11]);
                Q4K_SKINNY_MMA_8N8K4(accum[row_tile][0], a3[0], a3[1], b[12], b[13]);
                Q4K_SKINNY_MMA_8N8K4(accum[row_tile][1], a3[2], a3[3], b[14], b[15]);
            }
        }

#pragma unroll
        for (int row_tile = 0; row_tile < kRowTiles; ++row_tile) {
#pragma unroll
            for (int index = 0; index < 8; ++index) {
                accum[row_tile][0][index] += accum[row_tile][1][index];
                const int output_row =
                    row_tile * 8 + (index & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
                const int output_col =
                    (index & 1) | (((lane >> 1) & 1) << 1) | ((index >> 2) << 2);
                reduction_storage[warp][output_row * 32 + quadpair * 8 + output_col] =
                    accum[row_tile][0][index];
            }
        }
        __syncthreads();

        for (int element = threadIdx.x; element < kOutputElements;
             element += blockDim.x) {
            float value = phase == 0 ? 0.0f : reduction_storage[kPhysicalWarps][element];
#pragma unroll
            for (int k_warp = 0; k_warp < kPhysicalWarps; ++k_warp) {
                value += reduction_storage[k_warp][element];
            }
            if (phase == 0) {
                reduction_storage[kPhysicalWarps][element] = value;
            } else {
                const int output_row = element >> 5;
                const int output_col = element & 31;
                if (output_row < m) {
                    output[(size_t) output_row * n + tile * 32 + output_col] = value;
                }
            }
        }
        __syncthreads();
    }
#else
    NO_DEVICE_CODE;
    GGML_UNUSED_VARS(codes, input, output, n, k, m);
#endif
}

#undef Q4K_SKINNY_MMA_8N8K4

template <ggml_type T>
static void q4k_skinny_m32_mul_mat_launch(const uint8_t * codes, const half * input,
                                          float * output, int n, int k, int m,
                                          cudaStream_t stream) {
    constexpr int kSplitK = 16;
    q4k_skinny_m32_kernel<T, kSplitK><<<n / 32, 32 * (kSplitK / 2), 0, stream>>>(
        codes, input, output, n, k, m);
    CUDA_CHECK(cudaGetLastError());
}

template <ggml_type T>
static bool q4k_skinny_mul_mat_dispatch_t(const uint8_t * codes, const half * input, float * output,
                                          int n, int k, int m, cudaStream_t stream) {
    GGML_ASSERT(m >= 1 && m <= 64);
    if (m <= 16) {
        q4k_skinny_mul_mat_launch_t<T>(codes, input, output, n, k, m, stream);
        return true;
    }
    if (q4k_skinny_config_for(k).split_k != 16) {
        return false;
    }
    if (m <= 32) {
        q4k_skinny_m32_mul_mat_launch<T>(codes, input, output, n, k, m, stream);
    } else {
        q4k_skinny_m32_mul_mat_launch<T>(codes, input, output, n, k, 32, stream);
        q4k_skinny_m32_mul_mat_launch<T>(codes, input + (size_t) 32 * k,
                                        output + (size_t) 32 * n, n, k, m - 32, stream);
    }
    return true;
}

static bool q4k_skinny_mul_mat_dispatch(ggml_type type, const uint8_t * codes, const half * input,
                                        float * output, int n, int k, int m, cudaStream_t stream) {
    switch (type) {
        case GGML_TYPE_Q2_K: return q4k_skinny_mul_mat_dispatch_t<GGML_TYPE_Q2_K>(codes, input, output, n, k, m, stream);
        case GGML_TYPE_Q3_K: return q4k_skinny_mul_mat_dispatch_t<GGML_TYPE_Q3_K>(codes, input, output, n, k, m, stream);
        case GGML_TYPE_Q4_K: return q4k_skinny_mul_mat_dispatch_t<GGML_TYPE_Q4_K>(codes, input, output, n, k, m, stream);
        case GGML_TYPE_Q5_K: return q4k_skinny_mul_mat_dispatch_t<GGML_TYPE_Q5_K>(codes, input, output, n, k, m, stream);
        case GGML_TYPE_Q6_K: return q4k_skinny_mul_mat_dispatch_t<GGML_TYPE_Q6_K>(codes, input, output, n, k, m, stream);
        default: GGML_ASSERT(!"q4k skinny: unknown type"); return false;
    }
}

bool ggml_cuda_q4k_skinny_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                  const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_q4k_skinny_is_repacked(src0));
    const int64_t k = src0->ne[0];
    const int64_t n = src0->ne[1];
    const int64_t m = src1->ne[1];
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst) ||
            src1->ne[2] != 1 || src1->ne[3] != 1 || m < 1 || m > 64) {
        return false;
    }

    ggml_cuda_pool_alloc<half> input(ctx.pool(), m * k);
    const to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(GGML_TYPE_F32);
    GGML_ASSERT(to_fp16 != nullptr);
    to_fp16(src1->data, input.get(), m * k, ctx.stream());

    return q4k_skinny_mul_mat_dispatch(src0->type, (const uint8_t *) src0->data, input.get(),
                                       (float *) dst->data, (int) n, (int) k, (int) m,
                                       ctx.stream());
}
bool ggml_cuda_q4k_skinny_mul_mat_gated(ggml_backend_cuda_context & ctx, const ggml_tensor * gate_w,
                                        const ggml_tensor * up_w, const ggml_tensor * src1,
                                        ggml_tensor * dst) {
    if (!ggml_cuda_q4k_skinny_is_repacked(gate_w) || !ggml_cuda_q4k_skinny_is_repacked(up_w)) {
        return false;
    }

    if (gate_w->type != up_w->type) {
        return false;
    }
    const int64_t k = gate_w->ne[0];
    const int64_t n = gate_w->ne[1];
    const int64_t m = src1->ne[1];
    if (!ggml_are_same_shape(gate_w, up_w) ||
            src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst) ||
            src1->ne[2] != 1 || src1->ne[3] != 1 ||
            dst->ne[0] != n || dst->ne[1] != m || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            m < 1 || m > 64) {  
        return false;
    }

    if (m > 16 && q4k_skinny_config_for(k).split_k != 16) {
        return false;
    }

    ggml_cuda_pool_alloc<half> input(ctx.pool(), m * k);
    const to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(GGML_TYPE_F32);
    GGML_ASSERT(to_fp16 != nullptr);
    to_fp16(src1->data, input.get(), m * k, ctx.stream());

    if (m <= 16) {
        q4k_skinny_gated_mul_mat_launch(gate_w->type, (const uint8_t *) gate_w->data,
                                        (const uint8_t *) up_w->data, input.get(), (float *) dst->data,
                                        (int) n, (int) k, (int) m, ctx.stream());
        return true;
    }

    float * gate = (float *) dst->data;
    ggml_cuda_pool_alloc<float> up(ctx.pool(), n * m);
    GGML_ASSERT(q4k_skinny_mul_mat_dispatch(gate_w->type, (const uint8_t *) gate_w->data, input.get(), gate,
                                            (int) n, (int) k, (int) m, ctx.stream()));
    GGML_ASSERT(q4k_skinny_mul_mat_dispatch(up_w->type, (const uint8_t *) up_w->data, input.get(), up.get(),
                                            (int) n, (int) k, (int) m, ctx.stream()));

    const int count = (int) (n * m);
    q4k_skinny_swiglu_kernel<<<(count + 255) / 256, 256, 0, ctx.stream()>>>(gate, up.get(), count);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_q4k_skinny_mul_mat_multi(ggml_backend_cuda_context & ctx,
                                        const ggml_tensor * const src0s[4], ggml_tensor * const dsts[4],
                                        int n_nodes, const ggml_tensor * src1) {
    if (n_nodes < 2 || n_nodes > 4) {
        return false;
    }
    const int64_t k = src0s[0]->ne[0];
    const int64_t m = src1->ne[1];
    if (src1->type != GGML_TYPE_F32 || !ggml_is_contiguous(src1) ||
            src1->ne[2] != 1 || src1->ne[3] != 1 || m < 1 || m > 64) {  
        return false;
    }

    if (m > 16 && q4k_skinny_config_for(k).split_k != 16) {
        return false;
    }

    q4k_skinny_multi_params p = {};
    p.k = (int) k;
    p.m = (int) m;
    p.n_seg = n_nodes;
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor * w = src0s[i];
        ggml_tensor * dst = dsts[i];
        const int64_t n = w->ne[1];
        if (!ggml_cuda_q4k_skinny_is_repacked(w) ||

                w->type != src0s[0]->type ||
                w->ne[0] != k || w->ne[2] != 1 || w->ne[3] != 1 || !ggml_is_contiguous(w) ||
                dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
                dst->ne[0] != n || dst->ne[1] != m || dst->ne[2] != 1 || dst->ne[3] != 1) {
            return false;
        }
        q4k_skinny_seg & seg = p.seg[i];
        seg.codes = (const uint8_t *) w->data;
        seg.n = (int) n;
        seg.dst = (float *) dst->data;
    }
    for (int s = 0; s < p.n_seg; ++s) {
        p.seg[s].first_tile = p.n_tiles;
        p.n_tiles += p.seg[s].n / 32;
    }

    ggml_cuda_pool_alloc<half> input(ctx.pool(), m * k);
    const to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(GGML_TYPE_F32);
    GGML_ASSERT(to_fp16 != nullptr);
    to_fp16(src1->data, input.get(), m * k, ctx.stream());
    p.input = input.get();

    if (m <= 16) {
        q4k_skinny_multi_mul_mat_launch(src0s[0]->type, p, ctx.stream());
        return true;
    }

    for (int s = 0; s < p.n_seg; ++s) {
        const q4k_skinny_seg & seg = p.seg[s];
        GGML_ASSERT(q4k_skinny_mul_mat_dispatch(src0s[s]->type, seg.codes, p.input, seg.dst, seg.n,
                                                p.k, (int) m, ctx.stream()));
    }
    return true;
}

#endif  

bool ggml_cuda_q4k_skinny_is_repacked(const ggml_tensor * t) {
    return t->extra == (const void *) &q4k_skinny_marker;
}

bool ggml_cuda_q4k_skinny_can_repack(const ggml_tensor * t) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(t);
    return false;
#else

    switch (t->type) {
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            break;
        default:
            return false;
    }
    if (t->view_src != nullptr || t->op != GGML_OP_NONE || t->extra != nullptr) {
        return false;
    }
    if (t->buffer == nullptr || ggml_backend_buffer_get_type(t->buffer) != ggml_backend_cuda_buffer_type(ggml_cuda_get_device())) {
        return false;
    }

    if (ggml_backend_cuda_repack_blocks(t)) return false;
    if (ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    if (!ggml_is_contiguous(t) || t->ne[2] != 1 || t->ne[3] != 1) {
        return false;
    }
    const int64_t k = t->ne[0];
    const int64_t n = t->ne[1];

    return k >= 256 && k % 256 == 0 && n % 32 == 0 && n >= 32;
#endif
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

template <ggml_type T>
static void q4k_skinny_repack_tiles(const void * staging, uint8_t * codes, uint8_t * meta,
                                    int n, int k, int t0, int t1, cudaStream_t stream) {
    const unsigned grid_y = (unsigned) std::max<int>(1, ((k >> 8) + 7) / 8);
    qskinny_repack_kernel<T><<<dim3((unsigned) (t1 - t0), grid_y), 256, 0, stream>>>(
        (const uint8_t *) staging, codes, meta, n, k, t0);
}

static void q4k_skinny_repack_tiles_dispatch(ggml_type type, const void * staging, uint8_t * codes,
                                             uint8_t * meta, int n, int k, int t0, int t1,
                                             cudaStream_t stream) {
    switch (type) {
        case GGML_TYPE_Q2_K: q4k_skinny_repack_tiles<GGML_TYPE_Q2_K>(staging, codes, meta, n, k, t0, t1, stream); break;
        case GGML_TYPE_Q3_K: q4k_skinny_repack_tiles<GGML_TYPE_Q3_K>(staging, codes, meta, n, k, t0, t1, stream); break;
        case GGML_TYPE_Q4_K: q4k_skinny_repack_tiles<GGML_TYPE_Q4_K>(staging, codes, meta, n, k, t0, t1, stream); break;
        case GGML_TYPE_Q5_K: q4k_skinny_repack_tiles<GGML_TYPE_Q5_K>(staging, codes, meta, n, k, t0, t1, stream); break;
        case GGML_TYPE_Q6_K: q4k_skinny_repack_tiles<GGML_TYPE_Q6_K>(staging, codes, meta, n, k, t0, t1, stream); break;
        default: GGML_ASSERT(!"q4k skinny: unknown type");
    }
    CUDA_CHECK(cudaGetLastError());
}

static void q4k_skinny_sizes(const ggml_tensor * t, size_t & tile_src_bytes, size_t & tile_dst_bytes,
                             size_t & meta_total, size_t & codes_total) {
    const int64_t k = t->ne[0];
    const int64_t n = t->ne[1];
    const size_t record_bytes = t->type == GGML_TYPE_Q2_K ? 4  :
                                t->type == GGML_TYPE_Q3_K ? 6  :
                                t->type == GGML_TYPE_Q5_K ? 10 :
                                t->type == GGML_TYPE_Q6_K ? 12 : 8;
    const size_t meta_bytes = t->type == GGML_TYPE_Q2_K ? 20 :
                              t->type == GGML_TYPE_Q3_K ? 14 :
                              t->type == GGML_TYPE_Q6_K ? 18 : 16;
    tile_src_bytes = (size_t) k * (16 * record_bytes + meta_bytes) / 8;
    tile_dst_bytes = 2 * record_bytes * (size_t) k;
    meta_total     = (size_t) n * k * meta_bytes / 256;
    codes_total    = (size_t) n * k * record_bytes / 16;
}

static bool q4k_skinny_repack_using(cudaStream_t stream, ggml_tensor * t,
                                    void * staging, size_t staging_cap,
                                    void * meta_tmp, size_t meta_cap) {
    const int64_t k = t->ne[0];
    const int64_t n = t->ne[1];
    const int64_t ntiles = n / 32;
    GGML_ASSERT(k >= 256 && ntiles >= 1);
    size_t tile_src_bytes = 0, tile_dst_bytes = 0, meta_total = 0, codes_total = 0;
    q4k_skinny_sizes(t, tile_src_bytes, tile_dst_bytes, meta_total, codes_total);
    if (!staging || !meta_tmp || staging_cap < tile_src_bytes || meta_cap < meta_total) {
        return false;
    }
    size_t tiles_per_chunk = staging_cap / tile_src_bytes;
    if (tiles_per_chunk > (size_t) ntiles) {
        tiles_per_chunk = (size_t) ntiles;
    }
    uint8_t * data = (uint8_t *) t->data;
    for (int64_t t0 = 0; t0 < ntiles; t0 += (int64_t) tiles_per_chunk) {
        const int64_t t1 = std::min(t0 + (int64_t) tiles_per_chunk, ntiles);
        CUDA_CHECK(cudaMemcpyAsync(staging, data + t0 * tile_src_bytes, (t1 - t0) * tile_src_bytes,
                                   cudaMemcpyDeviceToDevice, stream));
        q4k_skinny_repack_tiles_dispatch(t->type, staging, data + t0 * tile_dst_bytes, (uint8_t *) meta_tmp,
                                         (int) n, (int) k, (int) t0, (int) t1, stream);
    }
    CUDA_CHECK(cudaMemcpyAsync(data + codes_total, meta_tmp, meta_total,
                               cudaMemcpyDeviceToDevice, stream));
    t->extra = &q4k_skinny_marker;
    return true;
}

static bool q4k_skinny_repack_self_staged(cudaStream_t stream, ggml_tensor * t) {
    const int64_t k = t->ne[0];
    const int64_t n = t->ne[1];
    const int64_t ntiles = n / 32;
    GGML_ASSERT(k >= 256 && ntiles >= 1);
    size_t tile_src_bytes = 0, tile_dst_bytes = 0, meta_total = 0, codes_total = 0;
    q4k_skinny_sizes(t, tile_src_bytes, tile_dst_bytes, meta_total, codes_total);

    constexpr size_t staging_max = 8ull * 1024 * 1024;
    size_t tiles_per_chunk = staging_max / tile_src_bytes;
    if (tiles_per_chunk < 1) {
        tiles_per_chunk = 1;
    }
    if (tiles_per_chunk > (size_t) ntiles) {
        tiles_per_chunk = (size_t) ntiles;
    }
    const size_t staging_bytes = tiles_per_chunk * tile_src_bytes;

    void * staging = nullptr;
    void * meta_tmp = nullptr;
    if (cudaMalloc(&staging, staging_bytes) != cudaSuccess ||
            cudaMalloc(&meta_tmp, meta_total) != cudaSuccess) {
        (void) cudaGetLastError();
        if (staging) (void) cudaFree(staging);
        if (meta_tmp) (void) cudaFree(meta_tmp);
        return false;
    }

    const bool ok = q4k_skinny_repack_using(stream, t, staging, staging_bytes, meta_tmp, meta_total);

    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(staging));
    CUDA_CHECK(cudaFree(meta_tmp));
    return ok;
}

void ggml_cuda_q4k_skinny_repack_inplace(ggml_backend_cuda_context & ctx, ggml_tensor * t) {
    (void) q4k_skinny_repack_self_staged(ctx.stream(), t);
}

bool ggml_cuda_q4k_skinny_repack_ext(ggml_tensor * t, void * ext_buf, size_t ext_bytes, bool sync, cudaStream_t stream) {
    if (!t || ggml_cuda_q4k_skinny_is_repacked(t)) {
        return true;
    }
    if (!ggml_cuda_q4k_skinny_can_repack(t)) {
        return false;
    }
    size_t tile_src = 0, tile_dst = 0, meta_total = 0, codes_total = 0;
    q4k_skinny_sizes(t, tile_src, tile_dst, meta_total, codes_total);
    const size_t total_bytes = codes_total + meta_total;
    if (ext_buf && ext_bytes >= total_bytes) {
        uint8_t * data = (uint8_t *) t->data;
        uint8_t * dst_codes = (uint8_t *) ext_buf;
        uint8_t * dst_meta  = dst_codes + codes_total;
        const int64_t k = t->ne[0];
        const int64_t n = t->ne[1];
        q4k_skinny_repack_tiles_dispatch(t->type, data, dst_codes, dst_meta,
                                         (int) n, (int) k, 0, (int) (n / 32), stream);
        CUDA_CHECK(cudaMemcpyAsync(data, dst_codes, total_bytes, cudaMemcpyDeviceToDevice, stream));
        t->extra = &q4k_skinny_marker;
    } else {
        const size_t meta_aligned = (meta_total + 255) & ~size_t(255);
        if (ext_buf && meta_aligned < ext_bytes && ext_bytes - meta_aligned >= tile_src) {

            void * meta_tmp = ext_buf;
            void * staging  = (uint8_t *) ext_buf + meta_aligned;
            const size_t staging_cap = ext_bytes - meta_aligned;
            if (!q4k_skinny_repack_using(stream, t, staging, staging_cap, meta_tmp, meta_total)) {
                return false;
            }
        } else {

            GGML_LOG_WARN("%s: q4k layout repack scratch too small (ext_bytes=%zu, meta=%zu, tile=%zu), using a self-allocated scratch buffer\n",
                          t->name, ext_bytes, meta_total, tile_src);
            if (!q4k_skinny_repack_self_staged(stream, t)) {
                return false;
            }
        }
    }
    if (sync) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    return true;
}

template <ggml_type T>
static void q4k_skinny_unpack_tiles(const void * staging, const uint8_t * meta, uint8_t * dst,
                                    int n, int k, int t0, int t1, cudaStream_t stream) {
    const unsigned grid_y = (unsigned) std::max<int>(1, ((k >> 8) + 7) / 8);
    qskinny_unpack_kernel<T><<<dim3((unsigned) (t1 - t0), grid_y), 256, 0, stream>>>(
        (const uint8_t *) staging, meta, dst, n, k, t0);
}

static void q4k_skinny_unpack_tiles_dispatch(ggml_type type, const void * staging, const uint8_t * meta,
                                             uint8_t * dst, int n, int k, int t0, int t1,
                                             cudaStream_t stream) {
    switch (type) {
        case GGML_TYPE_Q2_K: q4k_skinny_unpack_tiles<GGML_TYPE_Q2_K>(staging, meta, dst, n, k, t0, t1, stream); break;
        case GGML_TYPE_Q3_K: q4k_skinny_unpack_tiles<GGML_TYPE_Q3_K>(staging, meta, dst, n, k, t0, t1, stream); break;
        case GGML_TYPE_Q4_K: q4k_skinny_unpack_tiles<GGML_TYPE_Q4_K>(staging, meta, dst, n, k, t0, t1, stream); break;
        case GGML_TYPE_Q5_K: q4k_skinny_unpack_tiles<GGML_TYPE_Q5_K>(staging, meta, dst, n, k, t0, t1, stream); break;
        case GGML_TYPE_Q6_K: q4k_skinny_unpack_tiles<GGML_TYPE_Q6_K>(staging, meta, dst, n, k, t0, t1, stream); break;
        default: GGML_ASSERT(!"q4k skinny unpack: unknown type");
    }
    CUDA_CHECK(cudaGetLastError());
}

static bool q4k_skinny_unpack_using(cudaStream_t stream, ggml_tensor * t,
                                    void * staging, size_t staging_cap,
                                    void * meta_tmp, size_t meta_cap) {
    const int64_t k = t->ne[0];
    const int64_t n = t->ne[1];
    const int64_t ntiles = n / 32;
    const size_t record_bytes = t->type == GGML_TYPE_Q2_K ? 4  :
                                t->type == GGML_TYPE_Q3_K ? 6  :
                                t->type == GGML_TYPE_Q5_K ? 10 :
                                t->type == GGML_TYPE_Q6_K ? 12 : 8;
    const size_t meta_bytes = t->type == GGML_TYPE_Q2_K ? 20 :
                              t->type == GGML_TYPE_Q3_K ? 14 :
                              t->type == GGML_TYPE_Q6_K ? 18 : 16;
    const size_t tile_src_bytes = (size_t) k * (16 * record_bytes + meta_bytes) / 8;
    const size_t tile_dst_bytes = 2 * record_bytes * (size_t) k;
    const size_t meta_total     = (size_t) n * k * meta_bytes / 256;
    const size_t codes_total    = (size_t) n * k * record_bytes / 16;
    if (!staging || !meta_tmp || staging_cap < tile_dst_bytes || meta_cap < meta_total) {
        return false;
    }
    const size_t tiles_per_chunk = std::min<size_t>((size_t) ntiles, staging_cap / tile_dst_bytes);
    auto * data = static_cast<uint8_t *>(t->data);

    CUDA_CHECK(cudaMemcpyAsync(meta_tmp, data + codes_total, meta_total, cudaMemcpyDeviceToDevice, stream));
    for (int64_t t1 = ntiles; t1 > 0; ) {
        const int64_t t0 = std::max<int64_t>(0, t1 - (int64_t) tiles_per_chunk);
        CUDA_CHECK(cudaMemcpyAsync(staging, data + (size_t) t0 * tile_dst_bytes, (size_t) (t1 - t0) * tile_dst_bytes,
                                   cudaMemcpyDeviceToDevice, stream));
        q4k_skinny_unpack_tiles_dispatch(t->type, staging, (const uint8_t *) meta_tmp,
                                         data + (size_t) t0 * tile_src_bytes,
                                         (int) n, (int) k, (int) t0, (int) t1, stream);
        t1 = t0;
    }
    return true;
}

static bool q4k_skinny_unpack_self_staged(cudaStream_t stream, ggml_tensor * t) {
    const int64_t k = t->ne[0];
    const int64_t n = t->ne[1];
    const int64_t ntiles = n / 32;
    const size_t record_bytes = t->type == GGML_TYPE_Q2_K ? 4  :
                                t->type == GGML_TYPE_Q3_K ? 6  :
                                t->type == GGML_TYPE_Q5_K ? 10 :
                                t->type == GGML_TYPE_Q6_K ? 12 : 8;
    const size_t meta_bytes = t->type == GGML_TYPE_Q2_K ? 20 :
                              t->type == GGML_TYPE_Q3_K ? 14 :
                              t->type == GGML_TYPE_Q6_K ? 18 : 16;
    const size_t tile_dst_bytes = 2 * record_bytes * (size_t) k;
    const size_t meta_total     = (size_t) n * k * meta_bytes / 256;

    constexpr size_t staging_max = 8ull * 1024 * 1024;
    size_t tiles_per_chunk = staging_max / tile_dst_bytes;
    if (tiles_per_chunk < 1) {
        tiles_per_chunk = 1;
    }
    if (tiles_per_chunk > (size_t) ntiles) {
        tiles_per_chunk = (size_t) ntiles;
    }
    const size_t staging_bytes = tiles_per_chunk * tile_dst_bytes;

    void * staging = nullptr;
    void * meta_tmp = nullptr;
    if (cudaMalloc(&staging, staging_bytes) != cudaSuccess ||
            cudaMalloc(&meta_tmp, meta_total) != cudaSuccess) {
        (void) cudaGetLastError();
        if (staging) (void) cudaFree(staging);
        if (meta_tmp) (void) cudaFree(meta_tmp);
        return false;
    }

    const bool ok = q4k_skinny_unpack_using(stream, t, staging, staging_bytes, meta_tmp, meta_total);

    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(staging));
    CUDA_CHECK(cudaFree(meta_tmp));
    return ok;
}

bool ggml_cuda_q4k_skinny_unpack_inplace(ggml_tensor * t, void * ext_buf, size_t ext_bytes, bool sync, cudaStream_t stream) {
    if (!t || !ggml_cuda_q4k_skinny_is_repacked(t)) {
        return true;
    }
    const int64_t k = t->ne[0];
    const int64_t n = t->ne[1];
    const int64_t ntiles = n / 32;
    if (k < 256 || (k % 256) != 0 || (n % 32) != 0 || ntiles < 1 || !t->data) {
        return false;
    }
    const size_t record_bytes = t->type == GGML_TYPE_Q2_K ? 4  :
                                t->type == GGML_TYPE_Q3_K ? 6  :
                                t->type == GGML_TYPE_Q5_K ? 10 :
                                t->type == GGML_TYPE_Q6_K ? 12 : 8;
    const size_t meta_bytes = t->type == GGML_TYPE_Q2_K ? 20 :
                              t->type == GGML_TYPE_Q3_K ? 14 :
                              t->type == GGML_TYPE_Q6_K ? 18 : 16;
    const size_t tile_dst_bytes = 2 * record_bytes * (size_t) k;
    const size_t meta_total     = (size_t) n * k * meta_bytes / 256;
    const size_t codes_total    = (size_t) n * k * record_bytes / 16;
    const size_t total_bytes    = codes_total + meta_total;
    auto * data = static_cast<uint8_t *>(t->data);

    if (ext_buf && ext_bytes >= total_bytes) {
        q4k_skinny_unpack_tiles_dispatch(t->type, data, data + codes_total,
                                         static_cast<uint8_t *>(ext_buf),
                                         (int) n, (int) k, 0, (int) ntiles, stream);
        CUDA_CHECK(cudaMemcpyAsync(data, ext_buf, total_bytes, cudaMemcpyDeviceToDevice, stream));
    } else {
        const size_t meta_aligned   = (meta_total + 255) & ~size_t(255);
        if (ext_buf && meta_aligned < ext_bytes && ext_bytes - meta_aligned >= tile_dst_bytes) {

            void * meta_tmp = ext_buf;
            void * staging = static_cast<uint8_t *>(ext_buf) + meta_aligned;
            const size_t staging_cap = ext_bytes - meta_aligned;
            if (!q4k_skinny_unpack_using(stream, t, staging, staging_cap, meta_tmp, meta_total)) {
                return false;
            }
        } else {

            GGML_LOG_WARN("%s: q4k layout unpack scratch too small (ext_bytes=%zu, meta=%zu, tile=%zu), using a self-allocated scratch buffer\n",
                          t->name, ext_bytes, meta_total, tile_dst_bytes);
            if (!q4k_skinny_unpack_self_staged(stream, t)) {
                return false;
            }
        }
    }
    if (sync) CUDA_CHECK(cudaStreamSynchronize(stream));
    t->extra = nullptr;
    return true;
}

void ggml_cuda_q4k_skinny_prepass(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph) {

    if (ctx.q8_skinny_idle_scans >= 1024) {
        return;
    }

    std::vector<ggml_tensor *> candidates;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_tensor * node = cgraph->nodes[i];
        if (node->op != GGML_OP_MUL_MAT) {
            continue;
        }
        ggml_tensor * src0 = node->src[0];
        if (!ggml_cuda_q4k_skinny_can_repack(src0) || ggml_cuda_q4k_skinny_is_repacked(src0)) {
            continue;
        }
        if (std::find(candidates.begin(), candidates.end(), src0) == candidates.end()) {
            candidates.push_back(src0);
        }
    }
    if (candidates.empty()) {
        return;
    }

    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture_status));
    if (capture_status != cudaStreamCaptureStatusNone) {
        return;
    }

    for (int i = 0; i < cgraph->n_nodes && !candidates.empty(); ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node->view_src != nullptr) {
            candidates.erase(std::remove(candidates.begin(), candidates.end(), node->view_src),
                             candidates.end());
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const ggml_tensor * src = node->src[j];
            if (src == nullptr) {
                continue;
            }
            if (src->view_src != nullptr) {
                candidates.erase(std::remove(candidates.begin(), candidates.end(), src->view_src),
                                 candidates.end());
            }
            if (node->op != GGML_OP_MUL_MAT || j != 0) {
                candidates.erase(std::remove(candidates.begin(), candidates.end(), src),
                                 candidates.end());
            }
        }
    }

    if (candidates.empty()) {
        return;
    }
    constexpr size_t staging_max = 8ull * 1024 * 1024;
    size_t max_staging = 0;
    size_t max_meta    = 0;
    for (ggml_tensor * t : candidates) {
        size_t tile_src = 0, tile_dst = 0, meta_total = 0, codes_total = 0;
        q4k_skinny_sizes(t, tile_src, tile_dst, meta_total, codes_total);
        const size_t ntiles   = (size_t) (t->ne[1] / 32);
        const size_t need_stg = std::min(ntiles * tile_src, std::max(staging_max, tile_src));
        max_staging = std::max(max_staging, need_stg);
        max_meta    = std::max(max_meta, meta_total);
    }
    void * shared_staging = nullptr;
    void * shared_meta    = nullptr;
    if (cudaMalloc(&shared_staging, max_staging) != cudaSuccess) {
        (void) cudaGetLastError();
        shared_staging = nullptr;
        max_staging = 0;
    }
    if (shared_staging && cudaMalloc(&shared_meta, max_meta) != cudaSuccess) {
        (void) cudaGetLastError();
        shared_meta = nullptr;
        size_t small_meta = 0;
        for (ggml_tensor * t : candidates) {
            size_t tile_src = 0, tile_dst = 0, meta_total = 0, codes_total = 0;
            q4k_skinny_sizes(t, tile_src, tile_dst, meta_total, codes_total);
            if (meta_total <= 8ull * 1024 * 1024) {
                small_meta = std::max(small_meta, meta_total);
            }
        }
        max_meta = small_meta;
        if (max_meta > 0 && cudaMalloc(&shared_meta, max_meta) != cudaSuccess) {
            (void) cudaGetLastError();
            shared_meta = nullptr;
            max_meta = 0;
        }
    }
    bool used_shared = false;
    cudaStream_t stream = ctx.stream();
    for (ggml_tensor * t : candidates) {
        if (q4k_skinny_repack_using(stream, t, shared_staging, max_staging, shared_meta, max_meta)) {
            used_shared = true;
        } else {
            ggml_cuda_q4k_skinny_repack_inplace(ctx, t);
        }
    }
    if (used_shared) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    if (shared_staging) CUDA_CHECK(cudaFree(shared_staging));
    if (shared_meta)    CUDA_CHECK(cudaFree(shared_meta));
}

void ggml_cuda_q4k_skinny_to_f16(const ggml_tensor * src0, half * dst, cudaStream_t stream) {
    const int n = (int) src0->ne[1];
    const int k = (int) src0->ne[0];
    const uint8_t * data = (const uint8_t *) src0->data;
    const dim3 grid((unsigned) (k / 256), (unsigned) (n / 32), 1);

    switch (src0->type) {
        case GGML_TYPE_Q2_K: qskinny_to_f16_kernel<GGML_TYPE_Q2_K><<<grid, 256, 0, stream>>>(dst, data, n, k); break;
        case GGML_TYPE_Q3_K: qskinny_to_f16_kernel<GGML_TYPE_Q3_K><<<grid, 256, 0, stream>>>(dst, data, n, k); break;
        case GGML_TYPE_Q4_K: qskinny_to_f16_kernel<GGML_TYPE_Q4_K><<<grid, 256, 0, stream>>>(dst, data, n, k); break;
        case GGML_TYPE_Q5_K: qskinny_to_f16_kernel<GGML_TYPE_Q5_K><<<grid, 256, 0, stream>>>(dst, data, n, k); break;
        case GGML_TYPE_Q6_K: qskinny_to_f16_kernel<GGML_TYPE_Q6_K><<<grid, 256, 0, stream>>>(dst, data, n, k); break;
        default: GGML_ASSERT(!"q4k skinny to_f16: unknown type");
    }
    CUDA_CHECK(cudaGetLastError());
}

#else  

void ggml_cuda_q4k_skinny_repack_inplace(ggml_backend_cuda_context & ctx, ggml_tensor * t) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(t);
}

bool ggml_cuda_q4k_skinny_repack_ext(ggml_tensor * t, void * ext_buf, size_t ext_bytes, bool sync, cudaStream_t stream) {
    GGML_UNUSED_VARS(t, ext_buf, ext_bytes, sync, stream);
    return false;
}

bool ggml_cuda_q4k_skinny_unpack_inplace(ggml_tensor * t, void * ext_buf, size_t ext_bytes, bool sync, cudaStream_t stream) {
    GGML_UNUSED_VARS(t, ext_buf, ext_bytes, sync, stream);
    return true;
}

void ggml_cuda_q4k_skinny_prepass(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(cgraph);
}

bool ggml_cuda_q4k_skinny_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                  const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(src0);
    GGML_UNUSED(src1);
    GGML_UNUSED(dst);
    return false;
}

void ggml_cuda_q4k_skinny_to_f16(const ggml_tensor * src0, half * dst, cudaStream_t stream) {
    GGML_UNUSED(src0);
    GGML_UNUSED(dst);
    GGML_UNUSED(stream);
}

#endif  
