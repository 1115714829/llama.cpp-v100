#pragma once

#ifndef __CUDACC_RTC__
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#endif

#if !defined(__GNUC__) && !defined(__clang__)
#define __asm__ asm
#define __volatile__ volatile
#endif

#if defined(__CUDACC_RTC__)
#include <vector_types.h>

#if defined(__CUDACC_RTC_BUILTIN_VECTOR_TYPES__) &&                            \
    (!defined(__CUDACC_VER_MAJOR__) || __CUDACC_VER_MAJOR__ < 13)
struct __device_builtin__ __builtin_align__(16) double4_16a {
  double x, y, z, w;
};

struct __device_builtin__ __builtin_align__(32) double4_32a {
  double x, y, z, w;
};
#endif
#ifndef __NV_SILENCE_DEPRECATION_BEGIN
#define __NV_SILENCE_DEPRECATION_BEGIN
#endif
#ifndef __NV_SILENCE_DEPRECATION_END
#define __NV_SILENCE_DEPRECATION_END
#endif
#endif

#include <cute/numeric/numeric_types.hpp>
#include <math_constants.h>

#include <cutlass/bfloat16.h>
#include <cutlass/float8.h>

using cutlass::bfloat16_t;
using cutlass::half_t;

using int4_t = int4;

#define uint unsigned int
#define uchar unsigned char
#define ushort unsigned short

#define TL_DEVICE __forceinline__ __device__
#define TL_DEVICE_NOINLINE __noinline__ __device__
#define TL_PATCH

#if defined(__CUDA_ARCH_FEAT_SM100_ALL) ||                                     \
    defined(__CUDA_ARCH_FEAT_SM101_ALL) ||                                     \
    defined(__CUDA_ARCH_FEAT_SM103_ALL) ||                                     \
    defined(__CUDA_ARCH_FEAT_SM110_ALL) ||                                     \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) &&                                 \
     ((__CUDA_ARCH_FAMILY_SPECIFIC__ == 1000) ||                               \
      (__CUDA_ARCH_FAMILY_SPECIFIC__ == 1010) ||                               \
      (__CUDA_ARCH_FAMILY_SPECIFIC__ == 1030) ||                               \
      (__CUDA_ARCH_FAMILY_SPECIFIC__ == 1100)))
#define TL_CUDA_ARCH_TCGEN05_ENABLED
#endif

#define TILELANG_CHECK(stmt)                                                   \
  do {                                                                         \
    cudaError_t __err = (stmt);                                                \
    if (__err != cudaSuccess) {                                                \
      snprintf(error_buf, ERROR_BUF_SIZE, "%s:%d: %s - %s", __FILE__,          \
               __LINE__, cudaGetErrorName(__err), cudaGetErrorString(__err));  \
      return -1;                                                               \
    }                                                                          \
  } while (0)

#define TILELANG_CHECK_LAST_ERROR(kernel_name)                                 \
  do {                                                                         \
    cudaError_t __err = cudaGetLastError();                                    \
    if (__err != cudaSuccess) {                                                \
      snprintf(error_buf, ERROR_BUF_SIZE, kernel_name ": %s - %s",             \
               cudaGetErrorName(__err), cudaGetErrorString(__err));            \
      return -1;                                                               \
    }                                                                          \
  } while (0)

#if defined(__CUDA_ARCH__)
#define TILELANG_UNREACHABLE(msg)                                              \
  do {                                                                         \
    printf("%s, %s:%d\n", msg, __FILE__, __LINE__);                            \
    __trap();                                                                  \
  } while (0)
#elif defined(__CUDACC_RTC__)
#define TILELANG_UNREACHABLE(msg)                                              \
  do {                                                                         \
    __builtin_trap();                                                          \
  } while (0)
#else
#define TILELANG_UNREACHABLE(msg)                                              \
  do {                                                                         \
    fprintf(stderr, "%s, %s:%d\n", msg, __FILE__, __LINE__);                   \
    abort();                                                                   \
  } while (0)
#endif

TL_PATCH TL_DEVICE half_t __habs(const half_t x) {
  return half_t(__habs(x.to_half()));
}

TL_PATCH TL_DEVICE bfloat16_t __habs(const bfloat16_t x) {
  return bfloat16_t(__habs(x.to_nv_bfloat16()));
}

TL_PATCH TL_DEVICE half_t hrsqrt(const half_t x) {
  return half_t(hrsqrt(x.to_half()));
}

TL_PATCH TL_DEVICE bfloat16_t hrsqrt(const bfloat16_t x) {
  return bfloat16_t(hrsqrt(x.to_nv_bfloat16()));
}

TL_PATCH TL_DEVICE half_t hsqrt(const half_t x) {
  return half_t(hsqrt(x.to_half()));
}

TL_PATCH TL_DEVICE bfloat16_t hsqrt(const bfloat16_t x) {
  return bfloat16_t(hsqrt(x.to_nv_bfloat16()));
}

TL_PATCH TL_DEVICE half_t hrcp(const half_t x) {
  return half_t(hrcp(x.to_half()));
}

TL_PATCH TL_DEVICE bfloat16_t hrcp(const bfloat16_t x) {
  return bfloat16_t(hrcp(x.to_nv_bfloat16()));
}

TL_PATCH TL_DEVICE half_t __hadd_rn(const half_t x, const half_t y) {
  return half_t(__hadd_rn(x.to_half(), y.to_half()));
}

TL_PATCH TL_DEVICE bfloat16_t __hadd_rn(const bfloat16_t x,
                                        const bfloat16_t y) {
  return bfloat16_t(__hadd_rn(x.to_nv_bfloat16(), y.to_nv_bfloat16()));
}

TL_PATCH TL_DEVICE half_t __hsub_rn(const half_t x, const half_t y) {
  return half_t(__hsub_rn(x.to_half(), y.to_half()));
}

TL_PATCH TL_DEVICE bfloat16_t __hsub_rn(const bfloat16_t x,
                                        const bfloat16_t y) {
  return bfloat16_t(__hsub_rn(x.to_nv_bfloat16(), y.to_nv_bfloat16()));
}

TL_PATCH TL_DEVICE half_t __hmul_rn(const half_t x, const half_t y) {
  return half_t(__hmul_rn(x.to_half(), y.to_half()));
}

TL_PATCH TL_DEVICE bfloat16_t __hmul_rn(const bfloat16_t x,
                                        const bfloat16_t y) {
  return bfloat16_t(__hmul_rn(x.to_nv_bfloat16(), y.to_nv_bfloat16()));
}

TL_PATCH TL_DEVICE half_t __hdiv(const half_t x, const half_t y) {
  return half_t(__hdiv(x.to_half(), y.to_half()));
}

TL_PATCH TL_DEVICE bfloat16_t __hdiv(const bfloat16_t x, const bfloat16_t y) {
  return bfloat16_t(__hdiv(x.to_nv_bfloat16(), y.to_nv_bfloat16()));
}

TL_PATCH TL_DEVICE half_t __hfma(const half_t x, const half_t y,
                                 const half_t z) {
  return half_t(__hfma(x.to_half(), y.to_half(), z.to_half()));
}

TL_PATCH TL_DEVICE bfloat16_t __hfma(const bfloat16_t x, const bfloat16_t y,
                                     const bfloat16_t z) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  return bfloat16_t(
      __hfma(x.to_nv_bfloat16(), y.to_nv_bfloat16(), z.to_nv_bfloat16()));
#else

  return bfloat16_t(fmaf(float(x), float(y), float(z)));
#endif
}

TL_PATCH TL_DEVICE bfloat16_t hexp(const bfloat16_t x) {
  return bfloat16_t(hexp(x.to_nv_bfloat16()));
}

TL_DEVICE unsigned __pack_half2(const half x, const half y) {
  unsigned v0 = *((unsigned short *)&x);
  unsigned v1 = *((unsigned short *)&y);
  return (v1 << 16) | v0;
}

TL_DEVICE unsigned __pack_half2(const half_t x, const half_t y) {
  unsigned v0 = *((unsigned short *)&x);
  unsigned v1 = *((unsigned short *)&y);
  return (v1 << 16) | v0;
}

TL_DEVICE unsigned __pack_half2(const bfloat16_t x, const bfloat16_t y) {
  unsigned v0 = *((unsigned short *)&x);
  unsigned v1 = *((unsigned short *)&y);
  return (v1 << 16) | v0;
}

TL_DEVICE unsigned __pack_nv_bfloat162(const bfloat16_t x, const bfloat16_t y) {
  unsigned v0 = *((unsigned short *)&x);
  unsigned v1 = *((unsigned short *)&y);
  return (v1 << 16) | v0;
}

namespace tl {
TL_DEVICE float fast_rcp(float x) {
  float ret;
  asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(ret) : "f"(x));
  return ret;
}
}  

TL_DEVICE int make_int(signed char x0, signed char x1, signed char x2,
                       signed char x3) {
  const unsigned int b0 = static_cast<unsigned char>(x0);
  const unsigned int b1 = static_cast<unsigned char>(x1);
  const unsigned int b2 = static_cast<unsigned char>(x2);
  const unsigned int b3 = static_cast<unsigned char>(x3);
  return static_cast<int>((b3 << 24) | (b2 << 16) | (b1 << 8) | b0);
}

TL_DEVICE int2 make_int2(signed char x0, signed char x1, signed char x2,
                         signed char x3, signed char y0, signed char y1,
                         signed char y2, signed char y3) {
  int2 result;
  result.x = make_int(x0, x1, x2, x3);
  result.y = make_int(y0, y1, y2, y3);
  return result;
}

TL_DEVICE int4_t make_int4(signed char x0, signed char x1, signed char x2,
                           signed char x3, signed char y0, signed char y1,
                           signed char y2, signed char y3, signed char z0,
                           signed char z1, signed char z2, signed char z3,
                           signed char w0, signed char w1, signed char w2,
                           signed char w3) {
  int4_t result;
  result.x = make_int(x0, x1, x2, x3);
  result.y = make_int(y0, y1, y2, y3);
  result.z = make_int(z0, z1, z2, z3);
  result.w = make_int(w0, w1, w2, w3);
  return result;
}

TL_DEVICE int4_t make_int4(short x0, short x1, short y0, short y1, short z0,
                           short z1, short w0, short w1) {
  int4_t result;
  *((short2 *)&result.x) = make_short2(x0, x1);
  *((short2 *)&result.y) = make_short2(y0, y1);
  *((short2 *)&result.z) = make_short2(z0, z1);
  *((short2 *)&result.w) = make_short2(w0, w1);
  return result;
}

TL_DEVICE unsigned int make_uint(unsigned char x0, unsigned char x1,
                                 unsigned char x2, unsigned char x3) {
  return (x3 << 24) | (x2 << 16) | (x1 << 8) | x0;
}

template <typename T> TL_DEVICE unsigned int pack_b8x4(T x0, T x1, T x2, T x3) {
  return make_uint(*reinterpret_cast<unsigned char *>(&x0),
                   *reinterpret_cast<unsigned char *>(&x1),
                   *reinterpret_cast<unsigned char *>(&x2),
                   *reinterpret_cast<unsigned char *>(&x3));
}

TL_DEVICE uint2 make_uint2(unsigned char x0, unsigned char x1, unsigned char x2,
                           unsigned char x3, unsigned char y0, unsigned char y1,
                           unsigned char y2, unsigned char y3) {
  uint2 result;
  result.x = make_uint(x0, x1, x2, x3);
  result.y = make_uint(y0, y1, y2, y3);
  return result;
}

TL_DEVICE uint4 make_uint4(unsigned char x0, unsigned char x1, unsigned char x2,
                           unsigned char x3, unsigned char y0, unsigned char y1,
                           unsigned char y2, unsigned char y3, unsigned char z0,
                           unsigned char z1, unsigned char z2, unsigned char z3,
                           unsigned char w0, unsigned char w1, unsigned char w2,
                           unsigned char w3) {
  uint4 result;
  result.x = make_uint(x0, x1, x2, x3);
  result.y = make_uint(y0, y1, y2, y3);
  result.z = make_uint(z0, z1, z2, z3);
  result.w = make_uint(w0, w1, w2, w3);
  return result;
}

TL_DEVICE uint4 make_uint4(unsigned short x0, unsigned short x1,
                           unsigned short y0, unsigned short y1,
                           unsigned short z0, unsigned short z1,
                           unsigned short w0, unsigned short w1) {
  uint4 result;
  *((ushort2 *)&result.x) = make_ushort2(x0, x1);
  *((ushort2 *)&result.y) = make_ushort2(y0, y1);
  *((ushort2 *)&result.z) = make_ushort2(z0, z1);
  *((ushort2 *)&result.w) = make_ushort2(w0, w1);
  return result;
}

TL_DEVICE int tl_int4_packed_load(const signed char *packed, int idx) {
  unsigned char byte = static_cast<unsigned char>(packed[idx >> 1]);
  unsigned int shift = (idx & 1) * 4;
  int value = static_cast<int>((byte >> shift) & 0xF);
  return (value << 28) >> 28;
}

TL_DEVICE unsigned int tl_uint4_packed_load(const unsigned char *packed,
                                            int idx) {
  unsigned char byte = packed[idx >> 1];
  unsigned int shift = (idx & 1) * 4;
  return (byte >> shift) & 0xF;
}

TL_DEVICE void tl_int4_packed_store(signed char *packed, int idx, int val) {
  unsigned int shift = (idx & 1) * 4;
  unsigned char mask = static_cast<unsigned char>(0xFu << shift);
  unsigned char nibble = static_cast<unsigned char>(
      (static_cast<unsigned int>(val) & 0xF) << shift);
  unsigned char byte = static_cast<unsigned char>(packed[idx >> 1]);
  packed[idx >> 1] = static_cast<signed char>((byte & ~mask) | nibble);
}

TL_DEVICE void tl_uint4_packed_store(unsigned char *packed, int idx,
                                     unsigned int val) {
  unsigned int shift = (idx & 1) * 4;
  unsigned char mask = static_cast<unsigned char>(0xFu << shift);
  unsigned char nibble = static_cast<unsigned char>((val & 0xF) << shift);
  packed[idx >> 1] =
      static_cast<unsigned char>((packed[idx >> 1] & ~mask) | nibble);
}

TL_DEVICE longlong4 make_longlong4(int x0, int x1, int y0, int y1, int z0,
                                   int z1, int w0, int w1) {
  longlong4 result;
  *((int2 *)&result.x) = make_int2(x0, x1);
  *((int2 *)&result.y) = make_int2(y0, y1);
  *((int2 *)&result.z) = make_int2(z0, z1);
  *((int2 *)&result.w) = make_int2(w0, w1);
  return result;
}

TL_DEVICE longlong4
make_longlong4(signed char x0, signed char x1, signed char x2, signed char x3,
               signed char x4, signed char x5, signed char x6, signed char x7,
               signed char y0, signed char y1, signed char y2, signed char y3,
               signed char y4, signed char y5, signed char y6, signed char y7,
               signed char z0, signed char z1, signed char z2, signed char z3,
               signed char z4, signed char z5, signed char z6, signed char z7,
               signed char w0, signed char w1, signed char w2, signed char w3,
               signed char w4, signed char w5, signed char w6, signed char w7) {
  longlong4 result;
  *((int2 *)&result.x) = make_int2(x0, x1, x2, x3, x4, x5, x6, x7);
  *((int2 *)&result.y) = make_int2(y0, y1, y2, y3, y4, y5, y6, y7);
  *((int2 *)&result.z) = make_int2(z0, z1, z2, z3, z4, z5, z6, z7);
  *((int2 *)&result.w) = make_int2(w0, w1, w2, w3, w4, w5, w6, w7);
  return result;
}

TL_DEVICE ulonglong4 make_ulonglong4(
    unsigned char x0, unsigned char x1, unsigned char x2, unsigned char x3,
    unsigned char x4, unsigned char x5, unsigned char x6, unsigned char x7,
    unsigned char y0, unsigned char y1, unsigned char y2, unsigned char y3,
    unsigned char y4, unsigned char y5, unsigned char y6, unsigned char y7,
    unsigned char z0, unsigned char z1, unsigned char z2, unsigned char z3,
    unsigned char z4, unsigned char z5, unsigned char z6, unsigned char z7,
    unsigned char w0, unsigned char w1, unsigned char w2, unsigned char w3,
    unsigned char w4, unsigned char w5, unsigned char w6, unsigned char w7) {
  ulonglong4 result;
  *((uint2 *)&result.x) = make_uint2(x0, x1, x2, x3, x4, x5, x6, x7);
  *((uint2 *)&result.y) = make_uint2(y0, y1, y2, y3, y4, y5, y6, y7);
  *((uint2 *)&result.z) = make_uint2(z0, z1, z2, z3, z4, z5, z6, z7);
  *((uint2 *)&result.w) = make_uint2(w0, w1, w2, w3, w4, w5, w6, w7);
  return result;
}

TL_DEVICE uint32_t smem_ptr_to_uint(void const *const ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

TL_DEVICE unsigned int cast_smem_ptr_to_int(const void *const smem_ptr) {
  return smem_ptr_to_uint(smem_ptr);
}

template <typename InDatatype, typename OutDatatype>
TL_DEVICE 

    void
    DP4A(InDatatype *a, InDatatype *b, OutDatatype *c) {
  const int a_int = *((int *)a);
  const int b_int = *((int *)b);
  const int c_int = *((int *)c);
  *c = __dp4a(a_int, b_int, c_int);
}

namespace tl {

enum class DataType : int {
  kInt4 = 0,
  kUInt4 = 1,
  kInt8 = 2,
  kUInt8 = 3,
  kInt16 = 4,
  kUInt16 = 5,
  kInt32 = 6,
  kUInt32 = 7,
  kInt64 = 8,
  kUInt64 = 9,
  kFloat8_e4m3 = 10,
  kFloat8_e5m2 = 11,
  kFloat16 = 12,
  kBFloat16 = 13,
  kFloat16x2 = 14,
  kFloat32 = 15,
  kTensorFloat32 = 16,
  kFloat64 = 17,
  kBit1 = 18,
  kBit8 = 19,
  kBit16 = 20,
  kBit32 = 21,
  kBit64 = 22,
  kFloat6_e2m3fn = 23,
  kFloat6_e3m2fn = 24,
  kFloat4_e2m1fn = 25
};

union GmmaDescriptor {
  CUTE_HOST_DEVICE constexpr GmmaDescriptor() noexcept : desc_(0) {}
  CUTE_HOST_DEVICE constexpr GmmaDescriptor(uint64_t desc) noexcept
      : desc_(desc) {}
  CUTE_HOST_DEVICE constexpr GmmaDescriptor(GmmaDescriptor const &t) noexcept
      : desc_(t.desc_) {}
  CUTE_HOST_DEVICE constexpr GmmaDescriptor(GmmaDescriptor &&t) noexcept
      : desc_(t.desc_) {}

  CUTE_HOST_DEVICE constexpr GmmaDescriptor &
  operator=(GmmaDescriptor const &t) noexcept {
    desc_ = t.desc_;
    return *this;
  }

  CUTE_HOST_DEVICE constexpr GmmaDescriptor &
  operator=(GmmaDescriptor &&t) noexcept {
    desc_ = t.desc_;
    return *this;
  }

  uint64_t desc_;
  uint32_t reg32_[2];
  uint16_t reg16_[4];

  struct {

    uint16_t start_address_ : 14, : 2;  

    uint16_t leading_byte_offset_ : 14, : 2;  

    uint16_t stride_byte_offset_ : 14, : 2;  

    uint8_t : 1, base_offset_ : 3,
        : 4;  

    uint8_t : 6, layout_type_ : 2;  
  } bitfield;

  CUTE_HOST_DEVICE constexpr operator uint64_t() const noexcept {
    return desc_;
  }
  template <typename T>
  CUTE_HOST_DEVICE constexpr GmmaDescriptor operator+(const T &offset) const {
    GmmaDescriptor ret;
    ret.desc_ = desc_;
    ret.reg32_[0] += uint32_t(offset);
    return ret;
  }
};

union Tcgen05SMemDescriptor {
  CUTE_HOST_DEVICE constexpr Tcgen05SMemDescriptor() noexcept : desc_(0) {}
  CUTE_HOST_DEVICE constexpr Tcgen05SMemDescriptor(uint64_t desc) noexcept
      : desc_(desc) {}
  CUTE_HOST_DEVICE constexpr Tcgen05SMemDescriptor(
      Tcgen05SMemDescriptor const &t) noexcept
      : desc_(t.desc_) {}
  CUTE_HOST_DEVICE constexpr Tcgen05SMemDescriptor(
      Tcgen05SMemDescriptor &&t) noexcept
      : desc_(t.desc_) {}

  CUTE_HOST_DEVICE constexpr Tcgen05SMemDescriptor &
  operator=(Tcgen05SMemDescriptor const &t) noexcept {
    desc_ = t.desc_;
    return *this;
  }

  CUTE_HOST_DEVICE constexpr Tcgen05SMemDescriptor &
  operator=(Tcgen05SMemDescriptor &&t) noexcept {
    desc_ = t.desc_;
    return *this;
  }

  uint64_t desc_;
  uint32_t reg32_[2];

  struct {

    uint16_t start_address_ : 14, : 2;  

    uint16_t leading_byte_offset_ : 14, : 2;  

    uint16_t stride_byte_offset_ : 14,
        version_ : 2;  

    uint8_t : 1, base_offset_ : 3, lbo_mode_ : 1,
        : 3;  

    uint8_t : 5, layout_type_ : 3;  
  } bitfield;

  struct {
    uint32_t lo;
    uint32_t hi;
  } words;

  CUTE_HOST_DEVICE constexpr operator uint64_t() const noexcept {
    return desc_;
  }
  template <typename T>
  CUTE_HOST_DEVICE constexpr Tcgen05SMemDescriptor
  operator+(const T &offset) const {
    Tcgen05SMemDescriptor ret;
    ret.desc_ = desc_;

    ret.reg32_[0] += uint32_t(offset) >> 4;
    return ret;
  }
};

union Tcgen05InstrDescriptor {
  CUTE_HOST_DEVICE constexpr Tcgen05InstrDescriptor() noexcept : desc_(0) {}
  CUTE_HOST_DEVICE constexpr Tcgen05InstrDescriptor(uint32_t desc) noexcept
      : desc_(desc) {}
  CUTE_HOST_DEVICE constexpr Tcgen05InstrDescriptor(
      Tcgen05InstrDescriptor const &t) noexcept
      : desc_(t.desc_) {}
  CUTE_HOST_DEVICE constexpr Tcgen05InstrDescriptor(
      Tcgen05InstrDescriptor &&t) noexcept
      : desc_(t.desc_) {}

  CUTE_HOST_DEVICE constexpr Tcgen05InstrDescriptor &
  operator=(Tcgen05InstrDescriptor const &t) noexcept {
    desc_ = t.desc_;
    return *this;
  }

  CUTE_HOST_DEVICE constexpr Tcgen05InstrDescriptor &
  operator=(Tcgen05InstrDescriptor &&t) noexcept {
    desc_ = t.desc_;
    return *this;
  }

  uint32_t desc_;
  uint16_t reg16_[2];

  struct {

    uint16_t sparse_id2_ : 2,

        sparse_flag_ : 1,

        saturate_ : 1,

        c_format_ : 2,

        : 1,

        a_format_ : 3,

        b_format_ : 3,

        a_negate_ : 1,

        b_negate_ : 1,

        a_major_ : 1;

    uint16_t b_major_ : 1,  
        n_dim_ : 6,         
        : 1,                
        m_dim_ : 5,         
        : 1,                
        max_shift_ : 2;     
  } bitfield;

  CUTE_HOST_DEVICE constexpr explicit operator uint32_t() const noexcept {
    return desc_;
  }
};

template <typename T> TL_DEVICE bool Any(T *a, int size) {
  for (int i = 0; i < size; i++) {
    if (a[i]) {
      return true;
    }
  }
  return false;
}

template <typename T> TL_DEVICE bool All(T *a, int size) {
  for (int i = 0; i < size; i++) {
    if (!a[i]) {
      return false;
    }
  }
  return true;
}

template <int y = 1, typename T> TL_DEVICE T pow_of_int(T x) {
  T result = x;
  for (int i = 1; i < y; i++) {
    result *= x;
  }
  return result;
}

TL_DEVICE void __sync_thread_partial(int barrier_id = 0, int thread_count = 0) {
  asm volatile("bar.sync %0, %1;" : : "r"(barrier_id), "r"(thread_count));
}

TL_DEVICE void __named_barrier_arrive(int barrier_id, int thread_count) {
  asm volatile("bar.arrive %0, %1;" : : "r"(barrier_id), "r"(thread_count));
}

template <int layout_type = 0, int leading_byte_offset = 0,
          int stride_byte_offset = 0, typename T>
TL_DEVICE void initialize_wgmma_descriptor(GmmaDescriptor &descriptor,
                                           T *start_address) {
  descriptor.bitfield.start_address_ = smem_ptr_to_uint(start_address) >> 4;
  descriptor.bitfield.layout_type_ = layout_type;
  descriptor.bitfield.base_offset_ = 0;
  descriptor.bitfield.leading_byte_offset_ = leading_byte_offset;
  descriptor.bitfield.stride_byte_offset_ = stride_byte_offset;
}

template <typename T>
TL_DEVICE void
initialize_tcgen05_descriptor(Tcgen05SMemDescriptor &descriptor,
                              T *start_address, int leading_byte_offset,
                              int stride_byte_offset, int base_offset,
                              bool leading_is_absolute, int swizzle_mode) {

  descriptor.bitfield.start_address_ =
      static_cast<uint16_t>(smem_ptr_to_uint(start_address) >> 4);
  descriptor.bitfield.leading_byte_offset_ = leading_byte_offset;
  descriptor.bitfield.stride_byte_offset_ = stride_byte_offset;
  descriptor.bitfield.version_ = 1;
  descriptor.bitfield.base_offset_ = base_offset & 0x7;
  descriptor.bitfield.lbo_mode_ = leading_is_absolute ? 1 : 0;
  descriptor.bitfield.layout_type_ = swizzle_mode & 0x7;
}

template <typename T>
TL_DEVICE void increase_descriptor_offset(GmmaDescriptor &descriptor,
                                          T offset) {
  descriptor.reg32_[0] += (offset >> 4);
}

template <typename T>
TL_DEVICE void increase_descriptor_offset(Tcgen05SMemDescriptor &descriptor,
                                          T offset) {
  descriptor.reg32_[0] += (offset >> 4);
}

struct float_e4m3_t : public cute::float_e4m3_t {
  using cute::float_e4m3_t::float_e4m3_t;
  float_e4m3_t() = default;

  CUTLASS_HOST_DEVICE
  explicit float_e4m3_t(__nv_bfloat16 x)
      : cute::float_e4m3_t(
            cute::float_e4m3_t::bitcast(__nv_cvt_bfloat16raw_to_fp8(
                *reinterpret_cast<__nv_bfloat16_raw *>(&x), __NV_SATFINITE,
                __NV_E4M3))) {}

  CUTLASS_HOST_DEVICE
  float_e4m3_t(cutlass::float_e4m3_t x)
      : cute::float_e4m3_t(*reinterpret_cast<cute::float_e4m3_t *>(&x)) {}
};

struct float_e5m2_t : public cute::float_e5m2_t {
  using cute::float_e5m2_t::float_e5m2_t;
  float_e5m2_t() = default;

  CUTLASS_HOST_DEVICE
  explicit float_e5m2_t(__nv_bfloat16 x)
      : cute::float_e5m2_t(
            cute::float_e5m2_t::bitcast(__nv_cvt_bfloat16raw_to_fp8(
                *reinterpret_cast<__nv_bfloat16_raw *>(&x), __NV_SATFINITE,
                __NV_E5M2))) {}

  CUTLASS_HOST_DEVICE
  float_e5m2_t(cutlass::float_e5m2_t x)
      : cute::float_e5m2_t(*reinterpret_cast<cute::float_e5m2_t *>(&x)) {}
};

struct tfloat32_t : public cute::tfloat32_t {
  using cute::tfloat32_t::tfloat32_t;
  tfloat32_t() = default;

  CUTLASS_HOST_DEVICE
  explicit tfloat32_t(__nv_bfloat16 x) : tfloat32_t(static_cast<float>(x)) {}

  CUTLASS_HOST_DEVICE
  tfloat32_t(cutlass::tfloat32_t x)
      : cute::tfloat32_t(*reinterpret_cast<cute::tfloat32_t *>(&x)) {}
};

template <typename T> struct to_cute_type {
  using type = T;
};
template <> struct to_cute_type<tl::float_e4m3_t> {
  using type = cute::float_e4m3_t;
};
template <> struct to_cute_type<tl::float_e5m2_t> {
  using type = cute::float_e5m2_t;
};
template <> struct to_cute_type<tl::tfloat32_t> {
  using type = cute::tfloat32_t;
};

template <typename T> TL_DEVICE T from_uint1(uint1 v) {
  T r;
  memcpy(&r, &v, sizeof(T));
  return r;
}

template <typename T> TL_DEVICE uint1 to_uint1(T v) {
  uint1 r;
  memcpy(&r, &v, sizeof(uint1));
  return r;
}

TL_DEVICE uint1 pack_half2(half_t a, half_t b) {
  unsigned packed =
      __pack_half2(static_cast<__half>(a), static_cast<__half>(b));
  return uint1{packed};
}

template <bool kDependentFalse = false>
TL_DEVICE half2 __tl_cvt_f32x2_to_f16x2_rs_sat(float2 src, unsigned int rbits) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL)
  unsigned int result;

  rbits &= 0x1fff1fffU;
  asm("cvt.rs.satfinite.f16x2.f32 %0, %1, %2, %3;"
      : "=r"(result)
      : "f"(src.y), "f"(src.x), "r"(rbits));
  return *reinterpret_cast<half2 *>(&result);
#else
  static_assert(kDependentFalse,
                "Stochastic rounding f32-to-FP16 requires sm_100a or sm_103a");
  return {};
#endif
}

template <bool kDependentFalse = false>
TL_DEVICE unsigned short __tl_cvt_f32x1_to_f16x1_rs_sat(float src,
                                                        unsigned int rbits) {
  half2 result = __tl_cvt_f32x2_to_f16x2_rs_sat(make_float2(src, 0.0f), rbits);
  return static_cast<unsigned short>(
      *reinterpret_cast<unsigned int *>(&result));
}

template <bool kDependentFalse = false>
TL_DEVICE __nv_bfloat162 __tl_cvt_f32x2_to_bf16x2_rs_sat(float2 src,
                                                         unsigned int rbits) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL)
  unsigned int result;
  asm("cvt.rs.satfinite.bf16x2.f32 %0, %1, %2, %3;"
      : "=r"(result)
      : "f"(src.y), "f"(src.x), "r"(rbits));
  return *reinterpret_cast<__nv_bfloat162 *>(&result);
#else
  static_assert(kDependentFalse,
                "Stochastic rounding f32-to-BF16 requires sm_100a or sm_103a");
  return {};
#endif
}

template <bool kDependentFalse = false>
TL_DEVICE unsigned short __tl_cvt_f32x1_to_bf16x1_rs_sat(float src,
                                                         unsigned int rbits) {
  __nv_bfloat162 result =
      __tl_cvt_f32x2_to_bf16x2_rs_sat(make_float2(src, 0.0f), rbits);
  return static_cast<unsigned short>(
      *reinterpret_cast<unsigned int *>(&result));
}

template <uint64_t bytes, uint64_t init_val>
TL_DEVICE void st_bulk_shared(void *smem_ptr) {
  static_assert(init_val == 0,
                "tl::st_bulk_shared only supports init_val == 0");
#if (__CUDACC_VER_MAJOR__ > 12) ||                                             \
    (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8)
  asm volatile("st.bulk.weak.shared::cta [%0], %1, 0;" ::"l"(
                   __cvta_generic_to_shared(smem_ptr)),
               "l"(bytes)
               : "memory");
#else
  static_assert(bytes != bytes, "tl::st_bulk_shared requires CUDA >= 12.8");  
#endif
}

TL_DEVICE float2 add2(float2 a, float2 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) &&                       \
    ((__CUDACC_VER_MAJOR__ > 12) ||                                            \
     (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
  return __fadd2_rn(a, b);
#else
  return make_float2(a.x + b.x, a.y + b.y);
#endif
}

TL_DEVICE __nv_bfloat162 add2(__nv_bfloat162 a, __nv_bfloat162 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  return __hadd2(a, b);
#else
  return __nv_bfloat162{__hadd(a.x, b.x), __hadd(a.y, b.y)};
#endif
}

TL_DEVICE __half2 add2(__half2 a, __half2 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
  return __hadd2(a, b);
#else
  return __half2{__hadd(a.x, b.x), __hadd(a.y, b.y)};
#endif
}

TL_DEVICE float2 sub2(float2 a, float2 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) &&                       \
    ((__CUDACC_VER_MAJOR__ > 12) ||                                            \
     (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
  unsigned long long const &a_bits =
      reinterpret_cast<unsigned long long const &>(a);
  unsigned long long const &b_bits =
      reinterpret_cast<unsigned long long const &>(b);
  unsigned long long result_bits;
  asm("sub.rn.f32x2 %0, %1, %2;"
      : "=l"(result_bits)
      : "l"(a_bits), "l"(b_bits));
  return reinterpret_cast<float2 const &>(result_bits);
#else
  return make_float2(a.x - b.x, a.y - b.y);
#endif
}

TL_DEVICE __nv_bfloat162 sub2(__nv_bfloat162 a, __nv_bfloat162 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  return __hsub2(a, b);
#else
  return __nv_bfloat162{__hsub(a.x, b.x), __hsub(a.y, b.y)};
#endif
}

TL_DEVICE __half2 sub2(__half2 a, __half2 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
  return __hsub2(a, b);
#else
  return __half2{__hsub(a.x, b.x), __hsub(a.y, b.y)};
#endif
}

TL_DEVICE float2 mul2(float2 a, float2 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) &&                       \
    ((__CUDACC_VER_MAJOR__ > 12) ||                                            \
     (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
  return __fmul2_rn(a, b);
#else
  return make_float2(a.x * b.x, a.y * b.y);
#endif
}

TL_DEVICE __nv_bfloat162 mul2(__nv_bfloat162 a, __nv_bfloat162 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  return __hmul2(a, b);
#else
  return __nv_bfloat162{__hmul(a.x, b.x), __hmul(a.y, b.y)};
#endif
}

TL_DEVICE __half2 mul2(__half2 a, __half2 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
  return __hmul2(a, b);
#else
  return __half2{__hmul(a.x, b.x), __hmul(a.y, b.y)};
#endif
}

TL_DEVICE float2 fma2(float2 a, float2 b, float2 c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) &&                       \
    ((__CUDACC_VER_MAJOR__ > 12) ||                                            \
     (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
  return __ffma2_rn(a, b, c);
#else
  return make_float2(a.x * b.x + c.x, a.y * b.y + c.y);
#endif
}

TL_DEVICE __nv_bfloat162 fma2(__nv_bfloat162 a, __nv_bfloat162 b,
                              __nv_bfloat162 c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  return __hfma2(a, b, c);
#else
  float a_x = __bfloat162float(a.x), a_y = __bfloat162float(a.y);
  float b_x = __bfloat162float(b.x), b_y = __bfloat162float(b.y);
  float c_x = __bfloat162float(c.x), c_y = __bfloat162float(c.y);
  return __nv_bfloat162{__float2bfloat16(a_x * b_x + c_x),
                        __float2bfloat16(a_y * b_y + c_y)};
#endif
}

TL_DEVICE __half2 fma2(__half2 a, __half2 b, __half2 c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
  return __hfma2(a, b, c);
#else
  return __half2{__hfma(a.x, b.x, c.x), __hfma(a.y, b.y, c.y)};
#endif
}

template <typename T> TL_DEVICE T fast_max(T a, T b) { return a < b ? b : a; }

template <> TL_DEVICE float fast_max(float a, float b) { return fmaxf(a, b); }

template <typename T> TL_DEVICE T fast_min(T a, T b) { return b < a ? b : a; }

template <> TL_DEVICE float fast_min(float a, float b) { return fminf(a, b); }

TL_DEVICE float2 max2(float2 a, float2 b) {
  return make_float2(fmaxf(a.x, b.x), fmaxf(a.y, b.y));
}

TL_DEVICE __nv_bfloat162 max2(__nv_bfloat162 a, __nv_bfloat162 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  return __hmax2(a, b);
#else
  return __nv_bfloat162{__hmax(a.x, b.x), __hmax(a.y, b.y)};
#endif
}

TL_DEVICE __half2 max2(__half2 a, __half2 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
  return __hmax2(a, b);
#else
  return __half2{__hmax(a.x, b.x), __hmax(a.y, b.y)};
#endif
}

TL_DEVICE float2 min2(float2 a, float2 b) {
  return make_float2(fminf(a.x, b.x), fminf(a.y, b.y));
}

TL_DEVICE __nv_bfloat162 min2(__nv_bfloat162 a, __nv_bfloat162 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  return __hmin2(a, b);
#else
  return __nv_bfloat162{__hmin(a.x, b.x), __hmin(a.y, b.y)};
#endif
}

TL_DEVICE __half2 min2(__half2 a, __half2 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
  return __hmin2(a, b);
#else
  return __half2{__hmin(a.x, b.x), __hmin(a.y, b.y)};
#endif
}

TL_DEVICE __nv_bfloat162 max2_nan(__nv_bfloat162 a, __nv_bfloat162 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  return __hmax2_nan(a, b);
#else
  return __nv_bfloat162{__hmax_nan(a.x, b.x), __hmax_nan(a.y, b.y)};
#endif
}

TL_DEVICE __half2 max2_nan(__half2 a, __half2 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
  return __hmax2_nan(a, b);
#else
  return __half2{__hmax_nan(a.x, b.x), __hmax_nan(a.y, b.y)};
#endif
}

TL_DEVICE __nv_bfloat162 min2_nan(__nv_bfloat162 a, __nv_bfloat162 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  return __hmin2_nan(a, b);
#else
  return __nv_bfloat162{__hmin_nan(a.x, b.x), __hmin_nan(a.y, b.y)};
#endif
}

TL_DEVICE __half2 min2_nan(__half2 a, __half2 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
  return __hmin2_nan(a, b);
#else
  return __half2{__hmin_nan(a.x, b.x), __hmin_nan(a.y, b.y)};
#endif
}

TL_DEVICE float2 abs2(float2 a) { return make_float2(fabsf(a.x), fabsf(a.y)); }

TL_DEVICE __nv_bfloat162 abs2(__nv_bfloat162 a) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  return __habs2(a);
#else
  return __nv_bfloat162{__habs(a.x), __habs(a.y)};
#endif
}

TL_DEVICE __half2 abs2(__half2 a) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
  return __habs2(a);
#else
  return __half2{__habs(a.x), __habs(a.y)};
#endif
}

}  

using tl::tfloat32_t;

namespace tl {

template <typename T>
TL_DEVICE T shfl_xor_sync(unsigned mask, T val, int laneMask) {
  return __shfl_xor_sync(mask, val, laneMask);
}

template <typename T>
TL_DEVICE T shfl_down_sync(unsigned mask, T val, int delta) {
  return __shfl_down_sync(mask, val, delta);
}

template <typename T>
TL_DEVICE T shfl_up_sync(unsigned mask, T val, int delta) {
  return __shfl_up_sync(mask, val, delta);
}

template <typename T> TL_DEVICE T shfl_sync(unsigned mask, T val, int srcLane) {
  return __shfl_sync(mask, val, srcLane);
}

template <>
TL_DEVICE half_t shfl_xor_sync(unsigned mask, half_t val, int laneMask) {
  uint16_t raw = reinterpret_cast<uint16_t &>(val);
  uint32_t raw32 = static_cast<uint32_t>(raw);
  uint32_t ret32 = __shfl_xor_sync(mask, raw32, laneMask);
  uint16_t ret16 = static_cast<uint16_t>(ret32);
  return reinterpret_cast<half_t &>(ret16);
}

template <>
TL_DEVICE half_t shfl_down_sync(unsigned mask, half_t val, int delta) {
  uint16_t raw = reinterpret_cast<uint16_t &>(val);
  uint32_t raw32 = static_cast<uint32_t>(raw);
  uint32_t ret32 = __shfl_down_sync(mask, raw32, delta);
  uint16_t ret16 = static_cast<uint16_t>(ret32);
  return reinterpret_cast<half_t &>(ret16);
}

template <>
TL_DEVICE half_t shfl_up_sync(unsigned mask, half_t val, int delta) {
  uint16_t raw = reinterpret_cast<uint16_t &>(val);
  uint32_t raw32 = static_cast<uint32_t>(raw);
  uint32_t ret32 = __shfl_up_sync(mask, raw32, delta);
  uint16_t ret16 = static_cast<uint16_t>(ret32);
  return reinterpret_cast<half_t &>(ret16);
}

template <> TL_DEVICE half_t shfl_sync(unsigned mask, half_t val, int srcLane) {
  uint16_t raw = reinterpret_cast<uint16_t &>(val);
  uint32_t raw32 = static_cast<uint32_t>(raw);
  uint32_t ret32 = __shfl_sync(mask, raw32, srcLane);
  uint16_t ret16 = static_cast<uint16_t>(ret32);
  return reinterpret_cast<half_t &>(ret16);
}

template <>
TL_DEVICE bfloat16_t shfl_xor_sync(unsigned mask, bfloat16_t val,
                                   int laneMask) {
  uint16_t raw = reinterpret_cast<uint16_t &>(val);
  uint32_t raw32 = static_cast<uint32_t>(raw);
  uint32_t ret32 = __shfl_xor_sync(mask, raw32, laneMask);
  uint16_t ret16 = static_cast<uint16_t>(ret32);
  return reinterpret_cast<bfloat16_t &>(ret16);
}

template <>
TL_DEVICE bfloat16_t shfl_down_sync(unsigned mask, bfloat16_t val, int delta) {
  uint16_t raw = reinterpret_cast<uint16_t &>(val);
  uint32_t raw32 = static_cast<uint32_t>(raw);
  uint32_t ret32 = __shfl_down_sync(mask, raw32, delta);
  uint16_t ret16 = static_cast<uint16_t>(ret32);
  return reinterpret_cast<bfloat16_t &>(ret16);
}

template <>
TL_DEVICE bfloat16_t shfl_up_sync(unsigned mask, bfloat16_t val, int delta) {
  uint16_t raw = reinterpret_cast<uint16_t &>(val);
  uint32_t raw32 = static_cast<uint32_t>(raw);
  uint32_t ret32 = __shfl_up_sync(mask, raw32, delta);
  uint16_t ret16 = static_cast<uint16_t>(ret32);
  return reinterpret_cast<bfloat16_t &>(ret16);
}

template <>
TL_DEVICE bfloat16_t shfl_sync(unsigned mask, bfloat16_t val, int srcLane) {
  uint16_t raw = reinterpret_cast<uint16_t &>(val);
  uint32_t raw32 = static_cast<uint32_t>(raw);
  uint32_t ret32 = __shfl_sync(mask, raw32, srcLane);
  uint16_t ret16 = static_cast<uint16_t>(ret32);
  return reinterpret_cast<bfloat16_t &>(ret16);
}

template <>
TL_DEVICE uint1 shfl_xor_sync(unsigned mask, uint1 val, int laneMask) {
  return uint1{__shfl_xor_sync(mask, val.x, laneMask)};
}

template <>
TL_DEVICE uint1 shfl_down_sync(unsigned mask, uint1 val, int delta) {
  return uint1{__shfl_down_sync(mask, val.x, delta)};
}

template <> TL_DEVICE uint1 shfl_up_sync(unsigned mask, uint1 val, int delta) {
  return uint1{__shfl_up_sync(mask, val.x, delta)};
}

template <> TL_DEVICE uint1 shfl_sync(unsigned mask, uint1 val, int srcLane) {
  return uint1{__shfl_sync(mask, val.x, srcLane)};
}

template <>
TL_DEVICE float2 shfl_xor_sync(unsigned mask, float2 val, int laneMask) {
  unsigned long long raw = reinterpret_cast<unsigned long long const &>(val);
  raw = __shfl_xor_sync(mask, raw, laneMask);
  return reinterpret_cast<float2 const &>(raw);
}

template <>
TL_DEVICE float2 shfl_down_sync(unsigned mask, float2 val, int delta) {
  unsigned long long raw = reinterpret_cast<unsigned long long const &>(val);
  raw = __shfl_down_sync(mask, raw, delta);
  return reinterpret_cast<float2 const &>(raw);
}

template <>
TL_DEVICE float2 shfl_up_sync(unsigned mask, float2 val, int delta) {
  unsigned long long raw = reinterpret_cast<unsigned long long const &>(val);
  raw = __shfl_up_sync(mask, raw, delta);
  return reinterpret_cast<float2 const &>(raw);
}

template <> TL_DEVICE float2 shfl_sync(unsigned mask, float2 val, int srcLane) {
  unsigned long long raw = reinterpret_cast<unsigned long long const &>(val);
  raw = __shfl_sync(mask, raw, srcLane);
  return reinterpret_cast<float2 const &>(raw);
}

}  
