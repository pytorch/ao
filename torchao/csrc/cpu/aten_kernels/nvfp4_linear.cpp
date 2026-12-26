// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD 3-Clause license found in the
// LICENSE file in the root directory of this source tree.

#include <ATen/Parallel.h>
#include <c10/util/BFloat16.h>
#include <c10/util/Float8_e4m3fn.h>
#include <c10/util/Half.h>
#include <c10/util/Unroll.h>
#include <torch/all.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <type_traits>
#include <vector>

namespace torchao {

namespace {

constexpr int64_t kNvfp4BlockSize = 16;

alignas(64) constexpr float kE2M1ToF32[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

alignas(64) constexpr int8_t kE2M1Int2[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
};

struct Fp8E4M3Lut {
  alignas(64) uint8_t lo0[64];
  alignas(64) uint8_t lo1[64];
  alignas(64) uint8_t hi0[64];
  alignas(64) uint8_t hi1[64];
  alignas(64) uint32_t c80[16];
  alignas(64) uint16_t bf16[256];
};

constexpr Fp8E4M3Lut make_fp8_e4m3_lut() {
  Fp8E4M3Lut lut{};
  constexpr uint16_t kSubBf16[8] = {
      0x0000u, 0x3B00u, 0x3B80u, 0x3BC0u, 0x3C00u, 0x3C20u, 0x3C40u, 0x3C60u,
  };
  for (int i = 0; i < 16; ++i) {
    lut.c80[i] = 0x80808080u;
  }
  for (int a = 0; a < 128; ++a) {
    uint16_t bf =
        (a < 8) ? kSubBf16[a]
                : ((a == 0x7F) ? 0x7FC0u
                               : static_cast<uint16_t>((a << 4) + 0x3C00u));
    uint8_t lo = static_cast<uint8_t>(bf & 0xFFu);
    uint8_t hi = static_cast<uint8_t>(bf >> 8);
    if (a < 64) {
      lut.lo0[a] = lo;
      lut.hi0[a] = hi;
    } else {
      lut.lo1[a - 64] = lo;
      lut.hi1[a - 64] = hi;
    }
    lut.bf16[a] = bf;
    lut.bf16[a | 0x80] = static_cast<uint16_t>(bf | 0x8000u);
  }
  return lut;
}

alignas(64) constexpr Fp8E4M3Lut kFp8E4M3Lut = make_fp8_e4m3_lut();

#if (defined(__x86_64__) || defined(_M_X64)) &&                                \
    (defined(__GNUC__) || defined(__clang__))
#define TORCHAO_NOINLINE __attribute__((noinline))
#define TORCHAO_NO_AVX512 __attribute__((noinline, target("no-avx512f")))
#define TORCHAO_NO_AVX512_INLINE __attribute__((target("no-avx512f")))
#else
#define TORCHAO_NOINLINE
#define TORCHAO_NO_AVX512
#define TORCHAO_NO_AVX512_INLINE
#endif

template <typename To, typename From>
TORCHAO_NO_AVX512_INLINE inline To scalar_bit_cast(const From &src) {
  static_assert(sizeof(To) == sizeof(From), "size mismatch");
  To dst;
#if defined(__GNUC__) || defined(__clang__)
  __builtin_memcpy(&dst, &src, sizeof(To));
#else
  std::memcpy(&dst, &src, sizeof(To));
#endif
  return dst;
}

TORCHAO_NO_AVX512_INLINE inline float scalar_bf16_bits_to_f32(uint16_t bits16) {
  const uint32_t bits32 = static_cast<uint32_t>(bits16) << 16;
  return scalar_bit_cast<float>(bits32);
}

TORCHAO_NO_AVX512_INLINE inline uint16_t scalar_f32_to_bf16_bits(float val) {
  if (val != val) {
    return uint16_t{0x7FC0u};
  }
  const uint32_t u32 = scalar_bit_cast<uint32_t>(val);
  const uint32_t rounding_bias = ((u32 >> 16) & 1u) + 0x7FFFu;
  return static_cast<uint16_t>((u32 + rounding_bias) >> 16);
}

TORCHAO_NO_AVX512_INLINE inline float scalar_fp16_bits_to_f32(uint16_t h) {
  const uint32_t w = static_cast<uint32_t>(h) << 16;
  const uint32_t sign = w & 0x80000000u;
  const uint32_t two_w = w + w;

  constexpr uint32_t exp_offset = 0xE0u << 23;
  constexpr uint32_t scale_bits = 15u << 23;
  const float exp_scale = scalar_bit_cast<float>(scale_bits);
  const uint32_t norm_bits = (two_w >> 4) + exp_offset;
  const float normalized_value = scalar_bit_cast<float>(norm_bits) * exp_scale;

  constexpr uint32_t magic_mask = 126u << 23;
  const uint32_t denorm_bits = (two_w >> 17) | magic_mask;
  const float denormalized_value = scalar_bit_cast<float>(denorm_bits) - 0.5f;

  const uint32_t res_bits =
      sign | (two_w < (1u << 27) ? scalar_bit_cast<uint32_t>(denormalized_value)
                                 : scalar_bit_cast<uint32_t>(normalized_value));
  return scalar_bit_cast<float>(res_bits);
}

TORCHAO_NO_AVX512_INLINE inline uint16_t scalar_f32_to_fp16_bits(float f) {
  constexpr uint32_t scale_to_inf_bits = 239u << 23;
  constexpr uint32_t scale_to_zero_bits = 17u << 23;
  const float scale_to_inf = scalar_bit_cast<float>(scale_to_inf_bits);
  const float scale_to_zero = scalar_bit_cast<float>(scale_to_zero_bits);

  const uint32_t w = scalar_bit_cast<uint32_t>(f);
  const uint32_t sign = w & 0x80000000u;
  const float abs_f = scalar_bit_cast<float>(w & 0x7FFFFFFFu);
  float base = (abs_f * scale_to_inf) * scale_to_zero;

  const uint32_t shl1_w = w + w;
  uint32_t bias = shl1_w & 0xFF000000u;
  if (bias < 0x71000000u) {
    bias = 0x71000000u;
  }
  const uint32_t bias_bits = (bias >> 1) + 0x07800000u;
  base = scalar_bit_cast<float>(bias_bits) + base;

  const uint32_t bits = scalar_bit_cast<uint32_t>(base);
  const uint32_t exp_bits = (bits >> 13) & 0x00007C00u;
  const uint32_t mantissa_bits = bits & 0x00000FFFu;
  const uint32_t nonsign = exp_bits + mantissa_bits;
  return static_cast<uint16_t>((sign >> 16) |
                               (shl1_w > 0xFF000000u ? 0x7E00u : nonsign));
}

TORCHAO_NO_AVX512_INLINE inline float scalar_e4m3fn_to_f32(uint8_t b) {
  return scalar_bf16_bits_to_f32(kFp8E4M3Lut.bf16[b]);
}

TORCHAO_NO_AVX512_INLINE inline float
scalar_load_input_elem_f32(const void *base, at::ScalarType dtype,
                           int64_t idx) {
  if (dtype == at::kFloat) {
    return static_cast<const float *>(base)[idx];
  } else if (dtype == at::kBFloat16) {
    return scalar_bf16_bits_to_f32(static_cast<const uint16_t *>(base)[idx]);
  } else {
    return scalar_fp16_bits_to_f32(static_cast<const uint16_t *>(base)[idx]);
  }
}

template <typename OutT>
TORCHAO_NO_AVX512_INLINE inline void
scalar_store_output_elem(OutT *dst, float val, bool has_global_scale,
                         float global_scale, const float *bias_ptr, int64_t n) {
  if (has_global_scale) {
    val *= global_scale;
  }
  if (bias_ptr != nullptr) {
    val += bias_ptr[n];
  }
  if constexpr (std::is_same_v<OutT, float>) {
    *dst = val;
  } else if constexpr (std::is_same_v<OutT, at::BFloat16>) {
    const uint16_t bits = scalar_f32_to_bf16_bits(val);
#if defined(__GNUC__) || defined(__clang__)
    __builtin_memcpy(dst, &bits, sizeof(bits));
#else
    std::memcpy(dst, &bits, sizeof(bits));
#endif
  } else {
    static_assert(std::is_same_v<OutT, at::Half>, "Unsupported output type");
    const uint16_t bits = scalar_f32_to_fp16_bits(val);
#if defined(__GNUC__) || defined(__clang__)
    __builtin_memcpy(dst, &bits, sizeof(bits));
#else
    std::memcpy(dst, &bits, sizeof(bits));
#endif
  }
}

template <bool IsSwizzled>
TORCHAO_NO_AVX512_INLINE inline const uint8_t *
scalar_scale_row_base(const uint8_t *scale_ptr, int64_t row, int64_t nb,
                      int64_t n_col_blocks) {
  if constexpr (!IsSwizzled) {
    return scale_ptr + row * nb;
  } else {
    const int64_t rb = row >> 7;
    const int64_t g = (row >> 5) & 3;
    const int64_t r32 = row & 31;
    const int64_t offset = (rb * n_col_blocks * 32 + r32) * 16 + g * 4;
    return scale_ptr + offset;
  }
}

template <bool IsSwizzled>
TORCHAO_NO_AVX512_INLINE inline uint8_t
scalar_scale_row_load1(const uint8_t *base, int64_t b) {
  if constexpr (!IsSwizzled) {
    return base[b];
  } else {
    const int64_t cb = b >> 2;
    const int64_t c4 = b & 3;
    return base[cb * 512 + c4];
  }
}

TORCHAO_NO_AVX512 void convert_bf16_to_f32_no_avx512(const uint16_t *src,
                                                     float *dst, int64_t N) {
  for (int64_t i = 0; i < N; ++i) {
    dst[i] = scalar_bf16_bits_to_f32(src[i]);
  }
}

TORCHAO_NO_AVX512 void convert_fp16_to_f32_no_avx512(const uint16_t *src,
                                                     float *dst, int64_t N) {
  for (int64_t i = 0; i < N; ++i) {
    dst[i] = scalar_fp16_bits_to_f32(src[i]);
  }
}

template <typename OutT>
TORCHAO_NO_AVX512 void
fill_k0_output_no_avx512(OutT *out_ptr, int64_t M, int64_t N,
                         bool has_global_scale, float global_scale,
                         const float *bias_ptr) {
  for (int64_t m = 0; m < M; ++m) {
    OutT *row_ptr = out_ptr + m * N;
    for (int64_t n = 0; n < N; ++n) {
      scalar_store_output_elem(row_ptr + n, 0.0f, has_global_scale,
                               global_scale, bias_ptr, n);
    }
  }
}

inline void fill_k0_output(at::Tensor &output, int64_t M, int64_t N,
                           bool has_global_scale, float global_scale,
                           const float *bias_ptr) {
  const auto out_dtype = output.scalar_type();
  if (out_dtype == at::kFloat) {
    fill_k0_output_no_avx512(output.data_ptr<float>(), M, N, has_global_scale,
                             global_scale, bias_ptr);
  } else if (out_dtype == at::kBFloat16) {
    fill_k0_output_no_avx512(output.data_ptr<at::BFloat16>(), M, N,
                             has_global_scale, global_scale, bias_ptr);
  } else {
    fill_k0_output_no_avx512(output.data_ptr<at::Half>(), M, N,
                             has_global_scale, global_scale, bias_ptr);
  }
}

inline void extract_bias_f32(const std::optional<at::Tensor> &bias, int64_t N,
                             std::vector<float> &bias_f32) {
  if (!bias.has_value()) {
    return;
  }
  const at::Tensor &b = *bias;
  TORCH_CHECK(b.device().is_cpu(), "nvfp4: bias must be on CPU");
  TORCH_CHECK(b.dim() == 1 && b.size(0) == N,
              "nvfp4: bias must be 1D with length N=", N, ", got shape ",
              b.sizes());
  auto b_contig = b.contiguous();
  bias_f32.resize(static_cast<size_t>(N));
  if (b_contig.scalar_type() == at::kFloat) {
    std::memcpy(bias_f32.data(), b_contig.data_ptr<float>(),
                static_cast<size_t>(N) * sizeof(float));
  } else if (b_contig.scalar_type() == at::kBFloat16) {
    convert_bf16_to_f32_no_avx512(
        reinterpret_cast<const uint16_t *>(b_contig.data_ptr<at::BFloat16>()),
        bias_f32.data(), N);
  } else if (b_contig.scalar_type() == at::kHalf) {
    convert_fp16_to_f32_no_avx512(
        reinterpret_cast<const uint16_t *>(b_contig.data_ptr<at::Half>()),
        bias_f32.data(), N);
  } else {
    TORCH_CHECK(false,
                "nvfp4: bias must be float32, bfloat16, or float16, got ",
                b_contig.scalar_type());
  }
}

inline void check_qdata_dtype(const at::Tensor &t, const char *name) {
  const auto st = t.scalar_type();
  const bool ok =
      (st == at::kByte) || (st == c10::ScalarType::Float4_e2m1fn_x2);
  TORCH_CHECK(ok, "nvfp4: ", name, " must be uint8 or float4_e2m1fn_x2, got ",
              st);
}

inline void check_scale_tensor(const at::Tensor &scale, int64_t rows,
                               int64_t nb, bool is_swizzled, const char *name) {
  TORCH_CHECK(scale.device().is_cpu(), "nvfp4: ", name, " must be on CPU");
  TORCH_CHECK(scale.is_contiguous(), "nvfp4: ", name, " must be contiguous");
  const auto st = scale.scalar_type();
  TORCH_CHECK(st == at::kFloat8_e4m3fn || st == at::kByte, "nvfp4: ", name,
              " must be float8_e4m3fn or uint8, got ", st);
  if (!is_swizzled) {
    TORCH_CHECK(scale.dim() == 2 && scale.size(0) == rows &&
                    scale.size(1) == nb,
                "nvfp4: unswizzled ", name, " must have shape [", rows, ", ",
                nb, "], got ", scale.sizes());
  } else {
    const int64_t n_row_blocks = (rows + 127) / 128;
    const int64_t n_col_blocks = (nb + 3) / 4;
    const int64_t expected = n_row_blocks * n_col_blocks * 512;
    TORCH_CHECK(scale.numel() == expected, "nvfp4: swizzled ", name,
                " must have ", expected, " elements, got ", scale.numel());
  }
}

// ============================================================================
// Portable Scalar Fallbacks (Any CPU)
// ============================================================================

template <typename OutT, bool IsSwizzled>
TORCHAO_NO_AVX512 void nvfp4_linear_scalar_range(
    int64_t begin, int64_t end, const void *x_ptr, at::ScalarType x_dtype,
    const uint8_t *w_ptr, const uint8_t *s_ptr, OutT *out_ptr, int64_t N,
    int64_t K, int64_t nb, int64_t w_stride, int64_t n_col_blocks,
    bool has_global_scale, float global_scale, const float *bias_ptr) {
  for (int64_t idx = begin; idx < end; ++idx) {
    const int64_t m = idx / N;
    const int64_t n = idx % N;
    const uint8_t *wp = w_ptr + n * w_stride;
    const uint8_t *sbase =
        scalar_scale_row_base<IsSwizzled>(s_ptr, n, nb, n_col_blocks);
    float acc = 0.0f;
    for (int64_t b = 0; b < nb; ++b) {
      const float sc =
          scalar_e4m3fn_to_f32(scalar_scale_row_load1<IsSwizzled>(sbase, b));
      const uint8_t *wb = wp + b * 8;
      const int64_t x_base = m * K + b * 16;
      float blk = 0.0f;
      for (int j = 0; j < 8; ++j) {
        const uint8_t byte = wb[j];
        const float w0 = kE2M1ToF32[byte & 0x0Fu];
        const float w1 = kE2M1ToF32[(byte >> 4) & 0x0Fu];
        const float x0 =
            scalar_load_input_elem_f32(x_ptr, x_dtype, x_base + 2 * j);
        const float x1 =
            scalar_load_input_elem_f32(x_ptr, x_dtype, x_base + 2 * j + 1);
        blk += w0 * x0 + w1 * x1;
      }
      acc += blk * sc;
    }
    scalar_store_output_elem(out_ptr + idx, acc, has_global_scale, global_scale,
                             bias_ptr, n);
  }
}

template <typename OutT, bool IsSwizzled>
TORCHAO_NO_AVX512 void nvfp4_linear_scalar_impl(
    const void *x_ptr, at::ScalarType x_dtype, const uint8_t *w_ptr,
    const uint8_t *s_ptr, OutT *out_ptr, int64_t M, int64_t N, int64_t K,
    bool has_global_scale, float global_scale, const float *bias_ptr) {
  struct Ctx {
    const void *x_ptr;
    at::ScalarType x_dtype;
    const uint8_t *w_ptr;
    const uint8_t *s_ptr;
    OutT *out_ptr;
    int64_t N;
    int64_t K;
    int64_t nb;
    int64_t w_stride;
    int64_t n_col_blocks;
    bool has_global_scale;
    float global_scale;
    const float *bias_ptr;
  };
  const int64_t nb = K / kNvfp4BlockSize;
  const Ctx ctx{
      x_ptr,   x_dtype, w_ptr, s_ptr,        out_ptr,          N,
      K,       nb,      K / 2, (nb + 3) / 4, has_global_scale, global_scale,
      bias_ptr};
  at::parallel_for(0, M * N, 64, [&ctx](int64_t begin, int64_t end) {
    nvfp4_linear_scalar_range<OutT, IsSwizzled>(
        begin, end, ctx.x_ptr, ctx.x_dtype, ctx.w_ptr, ctx.s_ptr, ctx.out_ptr,
        ctx.N, ctx.K, ctx.nb, ctx.w_stride, ctx.n_col_blocks,
        ctx.has_global_scale, ctx.global_scale, ctx.bias_ptr);
  });
}

template <typename OutT, bool ActSwizzled, bool WeightSwizzled>
TORCHAO_NO_AVX512 void nvfp4_scaled_mm_scalar_range(
    int64_t begin, int64_t end, const uint8_t *a_ptr, const uint8_t *as_ptr,
    const uint8_t *w_ptr, const uint8_t *ws_ptr, OutT *out_ptr, int64_t N,
    int64_t nb, int64_t stride, int64_t n_col_blocks, bool has_global_scale,
    float global_scale, const float *bias_ptr) {
  for (int64_t idx = begin; idx < end; ++idx) {
    const int64_t m = idx / N;
    const int64_t n = idx % N;
    const uint8_t *ap = a_ptr + m * stride;
    const uint8_t *wp = w_ptr + n * stride;
    const uint8_t *abase =
        scalar_scale_row_base<ActSwizzled>(as_ptr, m, nb, n_col_blocks);
    const uint8_t *wbase =
        scalar_scale_row_base<WeightSwizzled>(ws_ptr, n, nb, n_col_blocks);
    float acc = 0.0f;
    for (int64_t b = 0; b < nb; ++b) {
      const float sa =
          scalar_e4m3fn_to_f32(scalar_scale_row_load1<ActSwizzled>(abase, b));
      const float sw = scalar_e4m3fn_to_f32(
          scalar_scale_row_load1<WeightSwizzled>(wbase, b));
      const uint8_t *ab = ap + b * 8;
      const uint8_t *wb = wp + b * 8;
      int32_t dot4 = 0;
      for (int j = 0; j < 8; ++j) {
        const uint8_t abyte = ab[j];
        const uint8_t wbyte = wb[j];
        dot4 += static_cast<int32_t>(kE2M1Int2[abyte & 0x0Fu]) *
                static_cast<int32_t>(kE2M1Int2[wbyte & 0x0Fu]);
        dot4 += static_cast<int32_t>(kE2M1Int2[(abyte >> 4) & 0x0Fu]) *
                static_cast<int32_t>(kE2M1Int2[(wbyte >> 4) & 0x0Fu]);
      }
      acc += static_cast<float>(dot4) * (0.25f * sa * sw);
    }
    scalar_store_output_elem(out_ptr + idx, acc, has_global_scale, global_scale,
                             bias_ptr, n);
  }
}

template <typename OutT, bool ActSwizzled, bool WeightSwizzled>
TORCHAO_NO_AVX512 void nvfp4_scaled_mm_scalar_impl(
    const uint8_t *a_ptr, const uint8_t *as_ptr, const uint8_t *w_ptr,
    const uint8_t *ws_ptr, OutT *out_ptr, int64_t M, int64_t N, int64_t K,
    bool has_global_scale, float global_scale, const float *bias_ptr) {
  struct Ctx {
    const uint8_t *a_ptr;
    const uint8_t *as_ptr;
    const uint8_t *w_ptr;
    const uint8_t *ws_ptr;
    OutT *out_ptr;
    int64_t N;
    int64_t nb;
    int64_t stride;
    int64_t n_col_blocks;
    bool has_global_scale;
    float global_scale;
    const float *bias_ptr;
  };
  const int64_t nb = K / kNvfp4BlockSize;
  const Ctx ctx{
      a_ptr, as_ptr, w_ptr,        ws_ptr,           out_ptr,      N,
      nb,    K / 2,  (nb + 3) / 4, has_global_scale, global_scale, bias_ptr};
  at::parallel_for(0, M * N, 64, [&ctx](int64_t begin, int64_t end) {
    nvfp4_scaled_mm_scalar_range<OutT, ActSwizzled, WeightSwizzled>(
        begin, end, ctx.a_ptr, ctx.as_ptr, ctx.w_ptr, ctx.ws_ptr, ctx.out_ptr,
        ctx.N, ctx.nb, ctx.stride, ctx.n_col_blocks, ctx.has_global_scale,
        ctx.global_scale, ctx.bias_ptr);
  });
}

// ============================================================================
// x86 AVX-512 Kernels (BW + optional VBMI / VNNI / BF16)
// ============================================================================

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX512F__) &&        \
    defined(__AVX512BW__) && defined(__AVX512VL__)

alignas(64) constexpr uint8_t kE2M1Bias12[16] = {
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
};

alignas(64) constexpr uint8_t kE2M1Bf16Lo[16] = {
    0x00u, 0x00u, 0x80u, 0xC0u, 0x00u, 0x40u, 0x80u, 0xC0u,
    0x00u, 0x00u, 0x80u, 0xC0u, 0x00u, 0x40u, 0x80u, 0xC0u,
};

alignas(64) constexpr uint8_t kE2M1Bf16Hi[16] = {
    0x00u, 0x3Fu, 0x3Fu, 0x3Fu, 0x40u, 0x40u, 0x40u, 0x40u,
    0x80u, 0xBFu, 0xBFu, 0xBFu, 0xC0u, 0xC0u, 0xC0u, 0xC0u,
};

inline float bf16_bits_to_f32(uint16_t bits16) {
  uint32_t bits32 = static_cast<uint32_t>(bits16) << 16;
  float v = 0.0f;
  std::memcpy(&v, &bits32, sizeof(v));
  return v;
}

inline float e4m3fn_to_f32_scalar(uint8_t b) {
  return bf16_bits_to_f32(kFp8E4M3Lut.bf16[b]);
}

template <bool IsSwizzled> struct ScaleRow {
  const uint8_t *base;

  static inline ScaleRow make(const uint8_t *scale_ptr, int64_t row, int64_t nb,
                              int64_t n_col_blocks) {
    if constexpr (!IsSwizzled) {
      return ScaleRow{scale_ptr + row * nb};
    } else {
      const int64_t rb = row >> 7;
      const int64_t g = (row >> 5) & 3;
      const int64_t r32 = row & 31;
      const int64_t offset = (rb * n_col_blocks * 32 + r32) * 16 + g * 4;
      return ScaleRow{scale_ptr + offset};
    }
  }

  inline uint64_t load8(int64_t b) const {
    if constexpr (!IsSwizzled) {
      uint64_t u = 0;
      std::memcpy(&u, base + b, 8);
      return u;
    } else {
      const int64_t cb = b >> 2;
      uint32_t lo = 0;
      uint32_t hi = 0;
      std::memcpy(&lo, base + cb * 512, 4);
      std::memcpy(&hi, base + (cb + 1) * 512, 4);
      return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
    }
  }

  inline uint8_t load1(int64_t b) const {
    if constexpr (!IsSwizzled) {
      return base[b];
    } else {
      const int64_t cb = b >> 2;
      const int64_t c4 = b & 3;
      return base[cb * 512 + c4];
    }
  }
};

struct AlignedDeleter {
  void operator()(void *ptr) const { std::free(ptr); }
};

template <typename T>
std::unique_ptr<T[], AlignedDeleter> alloc_aligned64(size_t count) {
  if (count == 0) {
    return std::unique_ptr<T[], AlignedDeleter>(nullptr);
  }
  size_t bytes = count * sizeof(T);
  size_t padded = (bytes + 63u) & ~size_t(63u);
  void *raw = nullptr;
  if (posix_memalign(&raw, 64, padded) != 0) {
    TORCH_CHECK(false,
                "nvfp4_linear_cpu: failed to allocate aligned workspace");
  }
  return std::unique_ptr<T[], AlignedDeleter>(static_cast<T *>(raw));
}

template <typename OutT>
inline void store_output_elem(OutT *dst, float val, bool has_global_scale,
                              float global_scale, const float *bias_ptr,
                              int64_t n) {
  if (has_global_scale) {
    val *= global_scale;
  }
  if (bias_ptr != nullptr) {
    val += bias_ptr[n];
  }
  *dst = static_cast<OutT>(val);
}

TORCHAO_NO_AVX512_INLINE inline bool cpu_has_avx512bw() {
#if defined(__GNUC__) || defined(__clang__)
  static const bool supported = __builtin_cpu_supports("avx512f") &&
                                __builtin_cpu_supports("avx512bw") &&
                                __builtin_cpu_supports("avx512vl");
  return supported;
#else
  return true;
#endif
}

TORCHAO_NO_AVX512_INLINE inline bool cpu_has_avx512vbmi() {
#if defined(__AVX512VBMI__) && (defined(__GNUC__) || defined(__clang__))
  static const bool supported = __builtin_cpu_supports("avx512vbmi");
  return supported;
#else
  return false;
#endif
}

TORCHAO_NO_AVX512_INLINE inline bool cpu_has_avx512vnni() {
#if defined(__AVX512VNNI__) && (defined(__GNUC__) || defined(__clang__))
  static const bool supported = __builtin_cpu_supports("avx512vnni");
  return supported;
#else
  return false;
#endif
}

#if defined(__AVX512BF16__)
TORCHAO_NO_AVX512_INLINE inline bool cpu_has_avx512bf16() {
#if defined(__GNUC__) || defined(__clang__)
  static const bool supported = __builtin_cpu_supports("avx512bf16");
  return supported;
#else
  return false;
#endif
}
#endif

alignas(64) constexpr int16_t kPermScale8Row[32] = {
    0, 4, 8,  12, 16, 20, 24, 28, 1, 5, 9,  13, 17, 21, 25, 29,
    2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15, 19, 23, 27, 31,
};

alignas(64) constexpr int32_t kIdxScaleA[16] = {
    0, 0, 0, 0, 2, 2, 2, 2, 4, 4, 4, 4, 6, 6, 6, 6,
};

alignas(64) constexpr int32_t kIdxScaleB[16] = {
    1, 1, 1, 1, 3, 3, 3, 3, 5, 5, 5, 5, 7, 7, 7, 7,
};

alignas(64) constexpr int32_t kIdxScaleDup16[16] = {
    0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7,
};

struct Fp8VbmiRegs {
  __m512i lo0;
  __m512i lo1;
  __m512i hi0;
  __m512i hi1;
};

inline Fp8VbmiRegs load_fp8_vbmi_regs() {
  return Fp8VbmiRegs{
      _mm512_load_si512(reinterpret_cast<const __m512i *>(kFp8E4M3Lut.lo0)),
      _mm512_load_si512(reinterpret_cast<const __m512i *>(kFp8E4M3Lut.lo1)),
      _mm512_load_si512(reinterpret_cast<const __m512i *>(kFp8E4M3Lut.hi0)),
      _mm512_load_si512(reinterpret_cast<const __m512i *>(kFp8E4M3Lut.hi1)),
  };
}

// Decode 8 rows x 8 blocks (64 scale bytes) into two BF16 ZMM vectors:
//   bf_0123 lane L: [s(0,2L), s(0,2L+1), s(1,2L), s(1,2L+1),
//                    s(2,2L), s(2,2L+1), s(3,2L), s(3,2L+1)]
//   bf_4567 lane L: rows 4..7 in the identical layout.
template <bool UseVbmi>
inline void decode_e4m3_8row_bf16(uint64_t u0, uint64_t u1, uint64_t u2,
                                  uint64_t u3, uint64_t u4, uint64_t u5,
                                  uint64_t u6, uint64_t u7,
                                  const Fp8VbmiRegs &vbmi, __m512i perm_s64,
                                  __m512i &bf_0123, __m512i &bf_4567) {
#if defined(__AVX512VBMI__)
  if constexpr (UseVbmi) {
    __m512i raw =
        _mm512_setr_epi64(static_cast<int64_t>(u0), static_cast<int64_t>(u1),
                          static_cast<int64_t>(u2), static_cast<int64_t>(u3),
                          static_cast<int64_t>(u4), static_cast<int64_t>(u5),
                          static_cast<int64_t>(u6), static_cast<int64_t>(u7));
    __m512i s64 = _mm512_permutexvar_epi16(perm_s64, raw);
    __m512i lo64 = _mm512_permutex2var_epi8(vbmi.lo0, s64, vbmi.lo1);
    __m512i hi_m = _mm512_permutex2var_epi8(vbmi.hi0, s64, vbmi.hi1);
    __m512i hi64 = _mm512_ternarylogic_epi32(
        hi_m, s64,
        _mm512_load_si512(reinterpret_cast<const __m512i *>(kFp8E4M3Lut.c80)),
        0xF8);
    bf_0123 = _mm512_unpacklo_epi8(lo64, hi64);
    bf_4567 = _mm512_unpackhi_epi8(lo64, hi64);
  } else
#endif
  {
    (void)vbmi;
    (void)perm_s64;
    const uint64_t u[8] = {u0, u1, u2, u3, u4, u5, u6, u7};
    alignas(64) uint16_t lo_buf[32];
    alignas(64) uint16_t hi_buf[32];
    for (int lane = 0; lane < 4; ++lane) {
      const int sh0 = (2 * lane) * 8;
      const int sh1 = (2 * lane + 1) * 8;
      for (int r = 0; r < 4; ++r) {
        lo_buf[lane * 8 + r * 2 + 0] = kFp8E4M3Lut.bf16[(u[r] >> sh0) & 0xFFu];
        lo_buf[lane * 8 + r * 2 + 1] = kFp8E4M3Lut.bf16[(u[r] >> sh1) & 0xFFu];
        hi_buf[lane * 8 + r * 2 + 0] =
            kFp8E4M3Lut.bf16[(u[r + 4] >> sh0) & 0xFFu];
        hi_buf[lane * 8 + r * 2 + 1] =
            kFp8E4M3Lut.bf16[(u[r + 4] >> sh1) & 0xFFu];
      }
    }
    bf_0123 = _mm512_load_si512(reinterpret_cast<const __m512i *>(lo_buf));
    bf_4567 = _mm512_load_si512(reinterpret_cast<const __m512i *>(hi_buf));
  }
}

// Decode 1 row x 8 blocks (8 scale bytes) into 8 exact FP32 values.
template <bool UseVbmi> inline __m256 decode_e4m3_1row_f8(uint64_t u0) {
#if defined(__AVX512VBMI__)
  if constexpr (UseVbmi) {
    __m512i lo0 =
        _mm512_load_si512(reinterpret_cast<const __m512i *>(kFp8E4M3Lut.lo0));
    __m512i lo1 =
        _mm512_load_si512(reinterpret_cast<const __m512i *>(kFp8E4M3Lut.lo1));
    __m512i hi0 =
        _mm512_load_si512(reinterpret_cast<const __m512i *>(kFp8E4M3Lut.hi0));
    __m512i hi1 =
        _mm512_load_si512(reinterpret_cast<const __m512i *>(kFp8E4M3Lut.hi1));
    __m512i s64 =
        _mm512_zextsi128_si512(_mm_cvtsi64_si128(static_cast<int64_t>(u0)));
    __m512i lo = _mm512_permutex2var_epi8(lo0, s64, lo1);
    __m512i hi_m = _mm512_permutex2var_epi8(hi0, s64, hi1);
    __m512i hi = _mm512_ternarylogic_epi32(
        hi_m, s64,
        _mm512_load_si512(reinterpret_cast<const __m512i *>(kFp8E4M3Lut.c80)),
        0xF8);
    __m128i bf8 = _mm_unpacklo_epi8(_mm512_castsi512_si128(lo),
                                    _mm512_castsi512_si128(hi));
    return _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_cvtepu16_epi32(bf8), 16));
  } else
#endif
  {
    alignas(16) uint16_t bf[8];
    for (int i = 0; i < 8; ++i) {
      bf[i] = kFp8E4M3Lut.bf16[(u0 >> (i * 8)) & 0xFFu];
    }
    __m128i bf8 = _mm_load_si128(reinterpret_cast<const __m128i *>(bf));
    return _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_cvtepu16_epi32(bf8), 16));
  }
}

template <bool UseVnni>
inline __m512i dpbusd_epi32_compat(__m512i acc, __m512i a_u8, __m512i b_s8) {
#if defined(__AVX512VNNI__)
  if constexpr (UseVnni) {
    return _mm512_dpbusd_epi32(acc, a_u8, b_s8);
  } else
#endif
  {
    __m512i prod16 = _mm512_maddubs_epi16(a_u8, b_s8);
    __m512i ones = _mm512_set1_epi16(1);
#if defined(__GNUC__) || defined(__clang__)
    __asm__("" : "+v"(ones));
#endif
    __m512i sum32 = _mm512_madd_epi16(prod16, ones);
#if defined(__GNUC__) || defined(__clang__)
    __asm__("" : "+v"(sum32));
#endif
    return _mm512_add_epi32(acc, sum32);
  }
}

// ----------------------------------------------------------------------------
// Weight-Only NVFP4 Linear: BF16 VDPBF16PS Path (AVX-512BF16)
// ----------------------------------------------------------------------------

#if defined(__AVX512BF16__)

// Pre-permute one BF16 activation row (nb_main blocks, multiple of 8) into
// EO super-blocks of 128 BF16 elements (256 bytes):
//   [x_ev_A (32 bf16), x_od_A (32 bf16), x_ev_B (32 bf16), x_od_B (32 bf16)]
// where lane L in {0..3} of A holds block 2*L, and lane L of B holds block
// 2*L+1.
inline void prepermute_act_bf16_row(const uint16_t *src, uint16_t *dst,
                                    int64_t nb_main) {
  const __m256i perm_eo16 =
      _mm256_setr_epi16(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
  for (int64_t b = 0; b < nb_main; b += 8) {
    uint16_t *sb_dst = dst + b * 16;
    for (int lane = 0; lane < 4; ++lane) {
      __m256i v0 = _mm256_loadu_si256(
          reinterpret_cast<const __m256i *>(src + (b + 2 * lane) * 16));
      __m256i eo0 = _mm256_permutexvar_epi16(perm_eo16, v0);
      _mm_store_si128(reinterpret_cast<__m128i *>(sb_dst + 0 + lane * 8),
                      _mm256_castsi256_si128(eo0));
      _mm_store_si128(reinterpret_cast<__m128i *>(sb_dst + 32 + lane * 8),
                      _mm256_extracti128_si256(eo0, 1));

      __m256i v1 = _mm256_loadu_si256(
          reinterpret_cast<const __m256i *>(src + (b + 2 * lane + 1) * 16));
      __m256i eo1 = _mm256_permutexvar_epi16(perm_eo16, v1);
      _mm_store_si128(reinterpret_cast<__m128i *>(sb_dst + 64 + lane * 8),
                      _mm256_castsi256_si128(eo1));
      _mm_store_si128(reinterpret_cast<__m128i *>(sb_dst + 96 + lane * 8),
                      _mm256_extracti128_si256(eo1, 1));
    }
  }
}

inline float bf16_tail_dot_1row(const uint16_t *x_row, const uint8_t *wp,
                                const uint8_t *s_ptr, int64_t row,
                                int64_t nb_main, int64_t nb,
                                int64_t n_col_blocks, bool is_swizzled) {
  float sum = 0.0f;
  for (int64_t b = nb_main; b < nb; ++b) {
    const uint8_t sb_byte =
        is_swizzled
            ? ScaleRow<true>::make(s_ptr, row, nb, n_col_blocks).load1(b)
            : ScaleRow<false>::make(s_ptr, row, nb, n_col_blocks).load1(b);
    const float sc = e4m3fn_to_f32_scalar(sb_byte);
    const uint8_t *wb = wp + b * 8;
    const uint16_t *xb = x_row + b * 16;
    float blk = 0.0f;
    for (int j = 0; j < 8; ++j) {
      const uint8_t byte = wb[j];
      blk += kE2M1ToF32[byte & 0x0Fu] * bf16_bits_to_f32(xb[2 * j]) +
             kE2M1ToF32[(byte >> 4) & 0x0Fu] * bf16_bits_to_f32(xb[2 * j + 1]);
    }
    sum += blk * sc;
  }
  return sum;
}

template <bool UseVbmi, bool IsSwizzled>
inline void nvfp4_bf16_8row_mt1_avx512(const uint16_t *x_eo,
                                       const uint16_t *x_raw,
                                       const uint8_t *w_base, int64_t w_stride,
                                       const uint8_t *s_base, int64_t n0,
                                       int64_t nb, float out8[8]) {
  const int64_t nb_main = nb & ~int64_t(7);
  const int64_t n_col_blocks = (nb + 3) / 4;

  const __m512i mask0f = _mm512_set1_epi8(0x0F);
  const __m512i lut_lo = _mm512_broadcast_i32x4(
      _mm_load_si128(reinterpret_cast<const __m128i *>(kE2M1Bf16Lo)));
  const __m512i lut_hi = _mm512_broadcast_i32x4(
      _mm_load_si128(reinterpret_cast<const __m128i *>(kE2M1Bf16Hi)));
  const __m512i perm_s64 =
      _mm512_load_si512(reinterpret_cast<const __m512i *>(kPermScale8Row));
  const Fp8VbmiRegs vbmi = load_fp8_vbmi_regs();

  const uint8_t *wp0 = w_base + (n0 + 0) * w_stride;
  const uint8_t *wp1 = wp0 + w_stride;
  const uint8_t *wp2 = wp1 + w_stride;
  const uint8_t *wp3 = wp2 + w_stride;
  const uint8_t *wp4 = wp3 + w_stride;
  const uint8_t *wp5 = wp4 + w_stride;
  const uint8_t *wp6 = wp5 + w_stride;
  const uint8_t *wp7 = wp6 + w_stride;

  const auto sr0 = ScaleRow<IsSwizzled>::make(s_base, n0 + 0, nb, n_col_blocks);
  const auto sr1 = ScaleRow<IsSwizzled>::make(s_base, n0 + 1, nb, n_col_blocks);
  const auto sr2 = ScaleRow<IsSwizzled>::make(s_base, n0 + 2, nb, n_col_blocks);
  const auto sr3 = ScaleRow<IsSwizzled>::make(s_base, n0 + 3, nb, n_col_blocks);
  const auto sr4 = ScaleRow<IsSwizzled>::make(s_base, n0 + 4, nb, n_col_blocks);
  const auto sr5 = ScaleRow<IsSwizzled>::make(s_base, n0 + 5, nb, n_col_blocks);
  const auto sr6 = ScaleRow<IsSwizzled>::make(s_base, n0 + 6, nb, n_col_blocks);
  const auto sr7 = ScaleRow<IsSwizzled>::make(s_base, n0 + 7, nb, n_col_blocks);

  __m512 acc0 = _mm512_setzero_ps();
  __m512 acc1 = _mm512_setzero_ps();
  __m512 acc2 = _mm512_setzero_ps();
  __m512 acc3 = _mm512_setzero_ps();
  __m512 acc4 = _mm512_setzero_ps();
  __m512 acc5 = _mm512_setzero_ps();
  __m512 acc6 = _mm512_setzero_ps();
  __m512 acc7 = _mm512_setzero_ps();

  for (int64_t b = 0; b < nb_main; b += 8) {
    if (8 * b + 256 < w_stride) {
      _mm_prefetch(reinterpret_cast<const char *>(wp0 + 8 * b + 256),
                   _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char *>(wp2 + 8 * b + 256),
                   _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char *>(wp4 + 8 * b + 256),
                   _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char *>(wp6 + 8 * b + 256),
                   _MM_HINT_T0);
    }

    const uint16_t *xb = x_eo + b * 16;
    const __m512bh x_ev_A =
        (__m512bh)_mm512_load_si512(reinterpret_cast<const __m512i *>(xb + 0));
    const __m512bh x_od_A =
        (__m512bh)_mm512_load_si512(reinterpret_cast<const __m512i *>(xb + 32));
    const __m512bh x_ev_B =
        (__m512bh)_mm512_load_si512(reinterpret_cast<const __m512i *>(xb + 64));
    const __m512bh x_od_B =
        (__m512bh)_mm512_load_si512(reinterpret_cast<const __m512i *>(xb + 96));

    __m512i bf_0123, bf_4567;
    decode_e4m3_8row_bf16<UseVbmi>(sr0.load8(b), sr1.load8(b), sr2.load8(b),
                                   sr3.load8(b), sr4.load8(b), sr5.load8(b),
                                   sr6.load8(b), sr7.load8(b), vbmi, perm_s64,
                                   bf_0123, bf_4567);

    const __m512i zero_i = _mm512_setzero_si512();

    auto step_row = [&](const uint8_t *wp, __m512 &acc, __m512 sc_a,
                        __m512 sc_b) {
      __m512i raw =
          _mm512_loadu_si512(reinterpret_cast<const __m512i *>(wp + 8 * b));
      __m512i lo_nib = _mm512_and_si512(raw, mask0f);
      __m512i ev_lo = _mm512_shuffle_epi8(lut_lo, lo_nib);
      __m512i ev_hi = _mm512_shuffle_epi8(lut_hi, lo_nib);
      __m512 dot_a = _mm512_dpbf16_ps(
          _mm512_setzero_ps(), (__m512bh)_mm512_unpacklo_epi8(ev_lo, ev_hi),
          x_ev_A);
      __m512 dot_b = _mm512_dpbf16_ps(
          _mm512_setzero_ps(), (__m512bh)_mm512_unpackhi_epi8(ev_lo, ev_hi),
          x_ev_B);

      __m512i hi_nib = _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask0f);
      __m512i od_lo = _mm512_shuffle_epi8(lut_lo, hi_nib);
      __m512i od_hi = _mm512_shuffle_epi8(lut_hi, hi_nib);
      dot_a = _mm512_dpbf16_ps(
          dot_a, (__m512bh)_mm512_unpacklo_epi8(od_lo, od_hi), x_od_A);
      dot_b = _mm512_dpbf16_ps(
          dot_b, (__m512bh)_mm512_unpackhi_epi8(od_lo, od_hi), x_od_B);

      acc = _mm512_fmadd_ps(dot_a, sc_a, acc);
      acc = _mm512_fmadd_ps(dot_b, sc_b, acc);
    };

    __m512 f01 = _mm512_castsi512_ps(_mm512_unpacklo_epi16(zero_i, bf_0123));
    step_row(wp0, acc0, _mm512_permute_ps(f01, 0x00),
             _mm512_permute_ps(f01, 0x55));
    step_row(wp1, acc1, _mm512_permute_ps(f01, 0xAA),
             _mm512_permute_ps(f01, 0xFF));

    __m512 f23 = _mm512_castsi512_ps(_mm512_unpackhi_epi16(zero_i, bf_0123));
    step_row(wp2, acc2, _mm512_permute_ps(f23, 0x00),
             _mm512_permute_ps(f23, 0x55));
    step_row(wp3, acc3, _mm512_permute_ps(f23, 0xAA),
             _mm512_permute_ps(f23, 0xFF));

    __m512 f45 = _mm512_castsi512_ps(_mm512_unpacklo_epi16(zero_i, bf_4567));
    step_row(wp4, acc4, _mm512_permute_ps(f45, 0x00),
             _mm512_permute_ps(f45, 0x55));
    step_row(wp5, acc5, _mm512_permute_ps(f45, 0xAA),
             _mm512_permute_ps(f45, 0xFF));

    __m512 f67 = _mm512_castsi512_ps(_mm512_unpackhi_epi16(zero_i, bf_4567));
    step_row(wp6, acc6, _mm512_permute_ps(f67, 0x00),
             _mm512_permute_ps(f67, 0x55));
    step_row(wp7, acc7, _mm512_permute_ps(f67, 0xAA),
             _mm512_permute_ps(f67, 0xFF));
  }

  out8[0] = _mm512_reduce_add_ps(acc0);
  out8[1] = _mm512_reduce_add_ps(acc1);
  out8[2] = _mm512_reduce_add_ps(acc2);
  out8[3] = _mm512_reduce_add_ps(acc3);
  out8[4] = _mm512_reduce_add_ps(acc4);
  out8[5] = _mm512_reduce_add_ps(acc5);
  out8[6] = _mm512_reduce_add_ps(acc6);
  out8[7] = _mm512_reduce_add_ps(acc7);

  if (nb_main < nb) {
    const uint8_t *wps[8] = {wp0, wp1, wp2, wp3, wp4, wp5, wp6, wp7};
    for (int r = 0; r < 8; ++r) {
      out8[r] += bf16_tail_dot_1row(x_raw, wps[r], s_base, n0 + r, nb_main, nb,
                                    n_col_blocks, IsSwizzled);
    }
  }
}

template <int MT, bool UseVbmi, bool IsSwizzled>
inline void nvfp4_bf16_1row_mt_avx512(const uint16_t *x_eo_base,
                                      int64_t x_eo_stride,
                                      const uint16_t *x_raw_base, int64_t K,
                                      const uint8_t *wp, const uint8_t *s_base,
                                      int64_t row, int64_t nb, float out[MT]) {
  const int64_t nb_main = nb & ~int64_t(7);
  const int64_t n_col_blocks = (nb + 3) / 4;
  const auto sr = ScaleRow<IsSwizzled>::make(s_base, row, nb, n_col_blocks);

  const __m512i mask0f = _mm512_set1_epi8(0x0F);
  const __m512i lut_lo = _mm512_broadcast_i32x4(
      _mm_load_si128(reinterpret_cast<const __m128i *>(kE2M1Bf16Lo)));
  const __m512i lut_hi = _mm512_broadcast_i32x4(
      _mm_load_si128(reinterpret_cast<const __m128i *>(kE2M1Bf16Hi)));

  __m512 acc[MT];
  c10::ForcedUnroll<MT>{}(
      [&](auto t_idx) { acc[t_idx] = _mm512_setzero_ps(); });

  for (int64_t b = 0; b < nb_main; b += 8) {
    __m512i raw =
        _mm512_loadu_si512(reinterpret_cast<const __m512i *>(wp + 8 * b));
    __m512i lo_nib = _mm512_and_si512(raw, mask0f);
    __m512i hi_nib = _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask0f);

    __m512i ev_lo = _mm512_shuffle_epi8(lut_lo, lo_nib);
    __m512i ev_hi = _mm512_shuffle_epi8(lut_hi, lo_nib);
    __m512bh w_ev_A = (__m512bh)_mm512_unpacklo_epi8(ev_lo, ev_hi);
    __m512bh w_ev_B = (__m512bh)_mm512_unpackhi_epi8(ev_lo, ev_hi);

    __m512i od_lo = _mm512_shuffle_epi8(lut_lo, hi_nib);
    __m512i od_hi = _mm512_shuffle_epi8(lut_hi, hi_nib);
    __m512bh w_od_A = (__m512bh)_mm512_unpacklo_epi8(od_lo, od_hi);
    __m512bh w_od_B = (__m512bh)_mm512_unpackhi_epi8(od_lo, od_hi);

    __m512 f8 =
        _mm512_castps256_ps512(decode_e4m3_1row_f8<UseVbmi>(sr.load8(b)));
    __m512 sc_a = _mm512_permutexvar_ps(
        _mm512_load_si512(reinterpret_cast<const __m512i *>(kIdxScaleA)), f8);
    __m512 sc_b = _mm512_permutexvar_ps(
        _mm512_load_si512(reinterpret_cast<const __m512i *>(kIdxScaleB)), f8);

    const int64_t x_off = b * 16;
    c10::ForcedUnroll<MT>{}([&](auto t_idx) {
      constexpr int t = decltype(t_idx)::value;
      const uint16_t *xb = x_eo_base + t * x_eo_stride + x_off;
      __m512 dot_a =
          _mm512_dpbf16_ps(_mm512_setzero_ps(), w_ev_A,
                           (__m512bh)_mm512_load_si512(
                               reinterpret_cast<const __m512i *>(xb + 0)));
      dot_a = _mm512_dpbf16_ps(dot_a, w_od_A,
                               (__m512bh)_mm512_load_si512(
                                   reinterpret_cast<const __m512i *>(xb + 32)));
      acc[t] = _mm512_fmadd_ps(dot_a, sc_a, acc[t]);

      __m512 dot_b =
          _mm512_dpbf16_ps(_mm512_setzero_ps(), w_ev_B,
                           (__m512bh)_mm512_load_si512(
                               reinterpret_cast<const __m512i *>(xb + 64)));
      dot_b = _mm512_dpbf16_ps(dot_b, w_od_B,
                               (__m512bh)_mm512_load_si512(
                                   reinterpret_cast<const __m512i *>(xb + 96)));
      acc[t] = _mm512_fmadd_ps(dot_b, sc_b, acc[t]);
    });
  }

  c10::ForcedUnroll<MT>{}([&](auto t_idx) {
    constexpr int t = decltype(t_idx)::value;
    float val = _mm512_reduce_add_ps(acc[t]);
    if (nb_main < nb) {
      val += bf16_tail_dot_1row(x_raw_base + t * K, wp, s_base, row, nb_main,
                                nb, n_col_blocks, IsSwizzled);
    }
    out[t] = val;
  });
}

template <typename OutT, bool UseVbmi, bool IsSwizzled>
TORCHAO_NOINLINE void
nvfp4_linear_bf16_avx512_impl(const uint16_t *x_ptr, const uint8_t *w_ptr,
                              const uint8_t *s_ptr, OutT *out_ptr, int64_t M,
                              int64_t N, int64_t K, bool has_global_scale,
                              float global_scale, const float *bias_ptr) {
  const int64_t nb = K / kNvfp4BlockSize;
  const int64_t nb_main = nb & ~int64_t(7);
  const int64_t w_stride = K / 2;
  const int64_t x_eo_stride = nb_main * 16;

  constexpr int64_t kMaxMChunk = 64;
  const int64_t m_chunk_cap = std::min(M, kMaxMChunk);

  alignas(64) uint16_t stack_buf[16384];
  std::unique_ptr<uint16_t[], AlignedDeleter> heap_buf;
  uint16_t *x_eo_buf = nullptr;
  const size_t needed =
      static_cast<size_t>(m_chunk_cap) * static_cast<size_t>(x_eo_stride);
  if (needed > 0) {
    if (needed <= 16384) {
      x_eo_buf = stack_buf;
    } else {
      heap_buf = alloc_aligned64<uint16_t>(needed);
      x_eo_buf = heap_buf.get();
    }
  }

  for (int64_t m_blk = 0; m_blk < M; m_blk += kMaxMChunk) {
    const int64_t m_len = std::min(kMaxMChunk, M - m_blk);
    if (nb_main > 0) {
      if (m_len == 1 || m_len * K <= 65536) {
        for (int64_t m = 0; m < m_len; ++m) {
          prepermute_act_bf16_row(x_ptr + (m_blk + m) * K,
                                  x_eo_buf + m * x_eo_stride, nb_main);
        }
      } else {
        at::parallel_for(0, m_len, 1, [&](int64_t mb, int64_t me) {
          for (int64_t m = mb; m < me; ++m) {
            prepermute_act_bf16_row(x_ptr + (m_blk + m) * K,
                                    x_eo_buf + m * x_eo_stride, nb_main);
          }
        });
      }
    }

    const int64_t n_tile_size = (N >= 128) ? 32 : 8;
    const int64_t num_n_tiles = (N + n_tile_size - 1) / n_tile_size;
    at::parallel_for(0, num_n_tiles, 1, [&](int64_t tb, int64_t te) {
      for (int64_t tile = tb; tile < te; ++tile) {
        const int64_t n_start = tile * n_tile_size;
        const int64_t n_end = std::min(N, n_start + n_tile_size);

        if (m_len == 1) {
          int64_t n = n_start;
          for (; n + 8 <= n_end; n += 8) {
            float res8[8];
            nvfp4_bf16_8row_mt1_avx512<UseVbmi, IsSwizzled>(
                x_eo_buf, x_ptr + m_blk * K, w_ptr, w_stride, s_ptr, n, nb,
                res8);
            for (int r = 0; r < 8; ++r) {
              store_output_elem(out_ptr + m_blk * N + n + r, res8[r],
                                has_global_scale, global_scale, bias_ptr,
                                n + r);
            }
          }
          for (; n < n_end; ++n) {
            float res1[1];
            nvfp4_bf16_1row_mt_avx512<1, UseVbmi, IsSwizzled>(
                x_eo_buf, x_eo_stride, x_ptr + m_blk * K, K,
                w_ptr + n * w_stride, s_ptr, n, nb, res1);
            store_output_elem(out_ptr + m_blk * N + n, res1[0],
                              has_global_scale, global_scale, bias_ptr, n);
          }
        } else {
          for (int64_t n = n_start; n < n_end; ++n) {
            const uint8_t *wp = w_ptr + n * w_stride;
            int64_t m = 0;
            for (; m + 8 <= m_len; m += 8) {
              float res[8];
              nvfp4_bf16_1row_mt_avx512<8, UseVbmi, IsSwizzled>(
                  x_eo_buf + m * x_eo_stride, x_eo_stride,
                  x_ptr + (m_blk + m) * K, K, wp, s_ptr, n, nb, res);
              for (int t = 0; t < 8; ++t) {
                store_output_elem(out_ptr + (m_blk + m + t) * N + n, res[t],
                                  has_global_scale, global_scale, bias_ptr, n);
              }
            }
            if (m + 4 <= m_len) {
              float res[4];
              nvfp4_bf16_1row_mt_avx512<4, UseVbmi, IsSwizzled>(
                  x_eo_buf + m * x_eo_stride, x_eo_stride,
                  x_ptr + (m_blk + m) * K, K, wp, s_ptr, n, nb, res);
              for (int t = 0; t < 4; ++t) {
                store_output_elem(out_ptr + (m_blk + m + t) * N + n, res[t],
                                  has_global_scale, global_scale, bias_ptr, n);
              }
              m += 4;
            }
            if (m + 2 <= m_len) {
              float res[2];
              nvfp4_bf16_1row_mt_avx512<2, UseVbmi, IsSwizzled>(
                  x_eo_buf + m * x_eo_stride, x_eo_stride,
                  x_ptr + (m_blk + m) * K, K, wp, s_ptr, n, nb, res);
              for (int t = 0; t < 2; ++t) {
                store_output_elem(out_ptr + (m_blk + m + t) * N + n, res[t],
                                  has_global_scale, global_scale, bias_ptr, n);
              }
              m += 2;
            }
            if (m < m_len) {
              float res[1];
              nvfp4_bf16_1row_mt_avx512<1, UseVbmi, IsSwizzled>(
                  x_eo_buf + m * x_eo_stride, x_eo_stride,
                  x_ptr + (m_blk + m) * K, K, wp, s_ptr, n, nb, res);
              store_output_elem(out_ptr + (m_blk + m) * N + n, res[0],
                                has_global_scale, global_scale, bias_ptr, n);
            }
          }
        }
      }
    });
  }
}

#endif // defined(__AVX512BF16__)

// ----------------------------------------------------------------------------
// Weight-Only NVFP4 Linear: Exact FP32 FMA Path (FP32, FP16, or non-BF16 CPU)
// ----------------------------------------------------------------------------

// Pre-permute one activation row (nb_main blocks, multiple of 8) into exact
// FP32 EO super-blocks of 128 floats (512 bytes = 8 ZMM vectors):
//   +0:   x_ev_A_lo (lane L: block 2*L   elements 0, 2, 4, 6)
//   +16:  x_ev_A_hi (lane L: block 2*L   elements 8, 10, 12, 14)
//   +32:  x_od_A_lo (lane L: block 2*L   elements 1, 3, 5, 7)
//   +48:  x_od_A_hi (lane L: block 2*L   elements 9, 11, 13, 15)
//   +64:  x_ev_B_lo (lane L: block 2*L+1 elements 0, 2, 4, 6)
//   +80:  x_ev_B_hi (lane L: block 2*L+1 elements 8, 10, 12, 14)
//   +96:  x_od_B_lo (lane L: block 2*L+1 elements 1, 3, 5, 7)
//   +112: x_od_B_hi (lane L: block 2*L+1 elements 9, 11, 13, 15)
inline void load_16_as_f32(const void *src, at::ScalarType dtype,
                           int64_t offset, float tmp[16]) {
  if (dtype == at::kFloat) {
    std::memcpy(tmp, static_cast<const float *>(src) + offset,
                16 * sizeof(float));
  } else if (dtype == at::kBFloat16) {
    const auto *p = static_cast<const uint16_t *>(src) + offset;
    __m256i bf = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p));
    __m512 f =
        _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bf), 16));
    _mm512_storeu_ps(tmp, f);
  } else {
    const auto *p = static_cast<const at::Half *>(src) + offset;
#if defined(__F16C__)
    __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p));
    __m512 f = _mm512_cvtph_ps(h);
    _mm512_storeu_ps(tmp, f);
#else
    for (int i = 0; i < 16; ++i) {
      tmp[i] = static_cast<float>(p[i]);
    }
#endif
  }
}

inline void prepermute_act_f32_row(const void *src, at::ScalarType dtype,
                                   int64_t row_offset, float *dst,
                                   int64_t nb_main) {
  alignas(64) float tmp[16];
  for (int64_t b = 0; b < nb_main; b += 8) {
    float *sb_dst = dst + b * 16;
    for (int lane = 0; lane < 4; ++lane) {
      for (int p = 0; p < 2; ++p) {
        const int64_t off = row_offset + (b + 2 * lane + p) * 16;
        const float *blk = nullptr;
        if (dtype == at::kFloat) {
          blk = static_cast<const float *>(src) + off;
        } else {
          load_16_as_f32(src, dtype, off, tmp);
          blk = tmp;
        }
        __m128 q0 = _mm_loadu_ps(blk + 0);
        __m128 q1 = _mm_loadu_ps(blk + 4);
        __m128 q2 = _mm_loadu_ps(blk + 8);
        __m128 q3 = _mm_loadu_ps(blk + 12);
        __m128 ev_lo = _mm_shuffle_ps(q0, q1, _MM_SHUFFLE(2, 0, 2, 0));
        __m128 od_lo = _mm_shuffle_ps(q0, q1, _MM_SHUFFLE(3, 1, 3, 1));
        __m128 ev_hi = _mm_shuffle_ps(q2, q3, _MM_SHUFFLE(2, 0, 2, 0));
        __m128 od_hi = _mm_shuffle_ps(q2, q3, _MM_SHUFFLE(3, 1, 3, 1));
        const int base = p * 64 + lane * 4;
        _mm_store_ps(sb_dst + base + 0, ev_lo);
        _mm_store_ps(sb_dst + base + 16, ev_hi);
        _mm_store_ps(sb_dst + base + 32, od_lo);
        _mm_store_ps(sb_dst + base + 48, od_hi);
      }
    }
  }
}

inline float f32_tail_dot_1row(const void *x_base, at::ScalarType x_dtype,
                               int64_t x_row_offset, const uint8_t *wp,
                               const uint8_t *s_ptr, int64_t row,
                               int64_t nb_main, int64_t nb,
                               int64_t n_col_blocks, bool is_swizzled) {
  float sum = 0.0f;
  alignas(64) float xtmp[16];
  for (int64_t b = nb_main; b < nb; ++b) {
    const uint8_t sb_byte =
        is_swizzled
            ? ScaleRow<true>::make(s_ptr, row, nb, n_col_blocks).load1(b)
            : ScaleRow<false>::make(s_ptr, row, nb, n_col_blocks).load1(b);
    const float sc = e4m3fn_to_f32_scalar(sb_byte);
    const uint8_t *wb = wp + b * 8;
    load_16_as_f32(x_base, x_dtype, x_row_offset + b * 16, xtmp);
    float blk = 0.0f;
    for (int j = 0; j < 8; ++j) {
      const uint8_t byte = wb[j];
      blk += kE2M1ToF32[byte & 0x0Fu] * xtmp[2 * j] +
             kE2M1ToF32[(byte >> 4) & 0x0Fu] * xtmp[2 * j + 1];
    }
    sum += blk * sc;
  }
  return sum;
}

template <bool UseVbmi, bool IsSwizzled>
inline void nvfp4_f32_8row_mt1_avx512(const float *x_eo, const void *x_raw_base,
                                      at::ScalarType x_dtype,
                                      int64_t x_row_offset,
                                      const uint8_t *w_base, int64_t w_stride,
                                      const uint8_t *s_base, int64_t n0,
                                      int64_t nb, float out8[8]) {
  const int64_t nb_main = nb & ~int64_t(7);
  const int64_t n_col_blocks = (nb + 3) / 4;

  const __m512i mask0f = _mm512_set1_epi8(0x0F);
  const __m512i lut_lo = _mm512_broadcast_i32x4(
      _mm_load_si128(reinterpret_cast<const __m128i *>(kE2M1Bf16Lo)));
  const __m512i lut_hi = _mm512_broadcast_i32x4(
      _mm_load_si128(reinterpret_cast<const __m128i *>(kE2M1Bf16Hi)));
  const __m512i perm_s64 =
      _mm512_load_si512(reinterpret_cast<const __m512i *>(kPermScale8Row));
  const Fp8VbmiRegs vbmi = load_fp8_vbmi_regs();

  const uint8_t *wp0 = w_base + (n0 + 0) * w_stride;
  const uint8_t *wp1 = wp0 + w_stride;
  const uint8_t *wp2 = wp1 + w_stride;
  const uint8_t *wp3 = wp2 + w_stride;
  const uint8_t *wp4 = wp3 + w_stride;
  const uint8_t *wp5 = wp4 + w_stride;
  const uint8_t *wp6 = wp5 + w_stride;
  const uint8_t *wp7 = wp6 + w_stride;

  const auto sr0 = ScaleRow<IsSwizzled>::make(s_base, n0 + 0, nb, n_col_blocks);
  const auto sr1 = ScaleRow<IsSwizzled>::make(s_base, n0 + 1, nb, n_col_blocks);
  const auto sr2 = ScaleRow<IsSwizzled>::make(s_base, n0 + 2, nb, n_col_blocks);
  const auto sr3 = ScaleRow<IsSwizzled>::make(s_base, n0 + 3, nb, n_col_blocks);
  const auto sr4 = ScaleRow<IsSwizzled>::make(s_base, n0 + 4, nb, n_col_blocks);
  const auto sr5 = ScaleRow<IsSwizzled>::make(s_base, n0 + 5, nb, n_col_blocks);
  const auto sr6 = ScaleRow<IsSwizzled>::make(s_base, n0 + 6, nb, n_col_blocks);
  const auto sr7 = ScaleRow<IsSwizzled>::make(s_base, n0 + 7, nb, n_col_blocks);

  __m512 acc0 = _mm512_setzero_ps();
  __m512 acc1 = _mm512_setzero_ps();
  __m512 acc2 = _mm512_setzero_ps();
  __m512 acc3 = _mm512_setzero_ps();
  __m512 acc4 = _mm512_setzero_ps();
  __m512 acc5 = _mm512_setzero_ps();
  __m512 acc6 = _mm512_setzero_ps();
  __m512 acc7 = _mm512_setzero_ps();

  for (int64_t b = 0; b < nb_main; b += 8) {
    if (8 * b + 256 < w_stride) {
      _mm_prefetch(reinterpret_cast<const char *>(wp0 + 8 * b + 256),
                   _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char *>(wp2 + 8 * b + 256),
                   _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char *>(wp4 + 8 * b + 256),
                   _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char *>(wp6 + 8 * b + 256),
                   _MM_HINT_T0);
    }

    const float *xb = x_eo + b * 16;
    __m512i bf_0123, bf_4567;
    decode_e4m3_8row_bf16<UseVbmi>(sr0.load8(b), sr1.load8(b), sr2.load8(b),
                                   sr3.load8(b), sr4.load8(b), sr5.load8(b),
                                   sr6.load8(b), sr7.load8(b), vbmi, perm_s64,
                                   bf_0123, bf_4567);

    const __m512i zero_i = _mm512_setzero_si512();

    auto step_row = [&](const uint8_t *wp, __m512 &acc, __m512 sc_a,
                        __m512 sc_b) {
      __m512i raw =
          _mm512_loadu_si512(reinterpret_cast<const __m512i *>(wp + 8 * b));
      __m512i lo_nib = _mm512_and_si512(raw, mask0f);
      __m512i ev_lo = _mm512_shuffle_epi8(lut_lo, lo_nib);
      __m512i ev_hi = _mm512_shuffle_epi8(lut_hi, lo_nib);

      __m512i bf_ev_a = _mm512_unpacklo_epi8(ev_lo, ev_hi);
      __m512 dot_a = _mm512_mul_ps(
          _mm512_castsi512_ps(_mm512_unpacklo_epi16(zero_i, bf_ev_a)),
          _mm512_load_ps(xb + 0));
      dot_a = _mm512_fmadd_ps(
          _mm512_castsi512_ps(_mm512_unpackhi_epi16(zero_i, bf_ev_a)),
          _mm512_load_ps(xb + 16), dot_a);

      __m512i bf_ev_b = _mm512_unpackhi_epi8(ev_lo, ev_hi);
      __m512 dot_b = _mm512_mul_ps(
          _mm512_castsi512_ps(_mm512_unpacklo_epi16(zero_i, bf_ev_b)),
          _mm512_load_ps(xb + 64));
      dot_b = _mm512_fmadd_ps(
          _mm512_castsi512_ps(_mm512_unpackhi_epi16(zero_i, bf_ev_b)),
          _mm512_load_ps(xb + 80), dot_b);

      __m512i hi_nib = _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask0f);
      __m512i od_lo = _mm512_shuffle_epi8(lut_lo, hi_nib);
      __m512i od_hi = _mm512_shuffle_epi8(lut_hi, hi_nib);

      __m512i bf_od_a = _mm512_unpacklo_epi8(od_lo, od_hi);
      dot_a = _mm512_fmadd_ps(
          _mm512_castsi512_ps(_mm512_unpacklo_epi16(zero_i, bf_od_a)),
          _mm512_load_ps(xb + 32), dot_a);
      dot_a = _mm512_fmadd_ps(
          _mm512_castsi512_ps(_mm512_unpackhi_epi16(zero_i, bf_od_a)),
          _mm512_load_ps(xb + 48), dot_a);

      __m512i bf_od_b = _mm512_unpackhi_epi8(od_lo, od_hi);
      dot_b = _mm512_fmadd_ps(
          _mm512_castsi512_ps(_mm512_unpacklo_epi16(zero_i, bf_od_b)),
          _mm512_load_ps(xb + 96), dot_b);
      dot_b = _mm512_fmadd_ps(
          _mm512_castsi512_ps(_mm512_unpackhi_epi16(zero_i, bf_od_b)),
          _mm512_load_ps(xb + 112), dot_b);

      acc = _mm512_fmadd_ps(dot_a, sc_a, acc);
      acc = _mm512_fmadd_ps(dot_b, sc_b, acc);
    };

    __m512 f01 = _mm512_castsi512_ps(_mm512_unpacklo_epi16(zero_i, bf_0123));
    step_row(wp0, acc0, _mm512_permute_ps(f01, 0x00),
             _mm512_permute_ps(f01, 0x55));
    step_row(wp1, acc1, _mm512_permute_ps(f01, 0xAA),
             _mm512_permute_ps(f01, 0xFF));

    __m512 f23 = _mm512_castsi512_ps(_mm512_unpackhi_epi16(zero_i, bf_0123));
    step_row(wp2, acc2, _mm512_permute_ps(f23, 0x00),
             _mm512_permute_ps(f23, 0x55));
    step_row(wp3, acc3, _mm512_permute_ps(f23, 0xAA),
             _mm512_permute_ps(f23, 0xFF));

    __m512 f45 = _mm512_castsi512_ps(_mm512_unpacklo_epi16(zero_i, bf_4567));
    step_row(wp4, acc4, _mm512_permute_ps(f45, 0x00),
             _mm512_permute_ps(f45, 0x55));
    step_row(wp5, acc5, _mm512_permute_ps(f45, 0xAA),
             _mm512_permute_ps(f45, 0xFF));

    __m512 f67 = _mm512_castsi512_ps(_mm512_unpackhi_epi16(zero_i, bf_4567));
    step_row(wp6, acc6, _mm512_permute_ps(f67, 0x00),
             _mm512_permute_ps(f67, 0x55));
    step_row(wp7, acc7, _mm512_permute_ps(f67, 0xAA),
             _mm512_permute_ps(f67, 0xFF));
  }

  out8[0] = _mm512_reduce_add_ps(acc0);
  out8[1] = _mm512_reduce_add_ps(acc1);
  out8[2] = _mm512_reduce_add_ps(acc2);
  out8[3] = _mm512_reduce_add_ps(acc3);
  out8[4] = _mm512_reduce_add_ps(acc4);
  out8[5] = _mm512_reduce_add_ps(acc5);
  out8[6] = _mm512_reduce_add_ps(acc6);
  out8[7] = _mm512_reduce_add_ps(acc7);

  if (nb_main < nb) {
    const uint8_t *wps[8] = {wp0, wp1, wp2, wp3, wp4, wp5, wp6, wp7};
    for (int r = 0; r < 8; ++r) {
      out8[r] +=
          f32_tail_dot_1row(x_raw_base, x_dtype, x_row_offset, wps[r], s_base,
                            n0 + r, nb_main, nb, n_col_blocks, IsSwizzled);
    }
  }
}

template <int MT, bool UseVbmi, bool IsSwizzled>
inline void nvfp4_f32_1row_mt_avx512(
    const float *x_eo_base, int64_t x_eo_stride, const void *x_raw_base,
    at::ScalarType x_dtype, int64_t m_start, int64_t K, const uint8_t *wp,
    const uint8_t *s_base, int64_t row, int64_t nb, float out[MT]) {
  const int64_t nb_main = nb & ~int64_t(7);
  const int64_t n_col_blocks = (nb + 3) / 4;
  const auto sr = ScaleRow<IsSwizzled>::make(s_base, row, nb, n_col_blocks);

  const __m512i mask0f = _mm512_set1_epi8(0x0F);
  const __m512i lut_lo = _mm512_broadcast_i32x4(
      _mm_load_si128(reinterpret_cast<const __m128i *>(kE2M1Bf16Lo)));
  const __m512i lut_hi = _mm512_broadcast_i32x4(
      _mm_load_si128(reinterpret_cast<const __m128i *>(kE2M1Bf16Hi)));

  __m512 acc[MT];
  c10::ForcedUnroll<MT>{}(
      [&](auto t_idx) { acc[t_idx] = _mm512_setzero_ps(); });

  for (int64_t b = 0; b < nb_main; b += 8) {
    const __m512i zero_i = _mm512_setzero_si512();
    __m512i raw =
        _mm512_loadu_si512(reinterpret_cast<const __m512i *>(wp + 8 * b));
    __m512i lo_nib = _mm512_and_si512(raw, mask0f);
    __m512i hi_nib = _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask0f);

    __m512i ev_lo = _mm512_shuffle_epi8(lut_lo, lo_nib);
    __m512i ev_hi = _mm512_shuffle_epi8(lut_hi, lo_nib);
    __m512i bf_ev_a = _mm512_unpacklo_epi8(ev_lo, ev_hi);
    __m512i bf_ev_b = _mm512_unpackhi_epi8(ev_lo, ev_hi);

    __m512i od_lo = _mm512_shuffle_epi8(lut_lo, hi_nib);
    __m512i od_hi = _mm512_shuffle_epi8(lut_hi, hi_nib);
    __m512i bf_od_a = _mm512_unpacklo_epi8(od_lo, od_hi);
    __m512i bf_od_b = _mm512_unpackhi_epi8(od_lo, od_hi);

    __m512 f8 =
        _mm512_castps256_ps512(decode_e4m3_1row_f8<UseVbmi>(sr.load8(b)));
    __m512 sc_a = _mm512_permutexvar_ps(
        _mm512_load_si512(reinterpret_cast<const __m512i *>(kIdxScaleA)), f8);
    __m512 sc_b = _mm512_permutexvar_ps(
        _mm512_load_si512(reinterpret_cast<const __m512i *>(kIdxScaleB)), f8);

    const int64_t x_off = b * 16;

    // Pass A (blocks 0, 2, 4, 6): keeps peak live ZMMs <= 26 (0 spills).
    {
      __m512 w_ev_a_lo =
          _mm512_castsi512_ps(_mm512_unpacklo_epi16(zero_i, bf_ev_a));
      __m512 w_ev_a_hi =
          _mm512_castsi512_ps(_mm512_unpackhi_epi16(zero_i, bf_ev_a));
      __m512 w_od_a_lo =
          _mm512_castsi512_ps(_mm512_unpacklo_epi16(zero_i, bf_od_a));
      __m512 w_od_a_hi =
          _mm512_castsi512_ps(_mm512_unpackhi_epi16(zero_i, bf_od_a));
      c10::ForcedUnroll<MT>{}([&](auto t_idx) {
        constexpr int t = decltype(t_idx)::value;
        const float *xb = x_eo_base + t * x_eo_stride + x_off;
        __m512 dot = _mm512_mul_ps(w_ev_a_lo, _mm512_load_ps(xb + 0));
        dot = _mm512_fmadd_ps(w_ev_a_hi, _mm512_load_ps(xb + 16), dot);
        dot = _mm512_fmadd_ps(w_od_a_lo, _mm512_load_ps(xb + 32), dot);
        dot = _mm512_fmadd_ps(w_od_a_hi, _mm512_load_ps(xb + 48), dot);
        acc[t] = _mm512_fmadd_ps(dot, sc_a, acc[t]);
      });
    }

    // Pass B (blocks 1, 3, 5, 7).
    {
      __m512 w_ev_b_lo =
          _mm512_castsi512_ps(_mm512_unpacklo_epi16(zero_i, bf_ev_b));
      __m512 w_ev_b_hi =
          _mm512_castsi512_ps(_mm512_unpackhi_epi16(zero_i, bf_ev_b));
      __m512 w_od_b_lo =
          _mm512_castsi512_ps(_mm512_unpacklo_epi16(zero_i, bf_od_b));
      __m512 w_od_b_hi =
          _mm512_castsi512_ps(_mm512_unpackhi_epi16(zero_i, bf_od_b));
      c10::ForcedUnroll<MT>{}([&](auto t_idx) {
        constexpr int t = decltype(t_idx)::value;
        const float *xb = x_eo_base + t * x_eo_stride + x_off;
        __m512 dot = _mm512_mul_ps(w_ev_b_lo, _mm512_load_ps(xb + 64));
        dot = _mm512_fmadd_ps(w_ev_b_hi, _mm512_load_ps(xb + 80), dot);
        dot = _mm512_fmadd_ps(w_od_b_lo, _mm512_load_ps(xb + 96), dot);
        dot = _mm512_fmadd_ps(w_od_b_hi, _mm512_load_ps(xb + 112), dot);
        acc[t] = _mm512_fmadd_ps(dot, sc_b, acc[t]);
      });
    }
  }

  c10::ForcedUnroll<MT>{}([&](auto t_idx) {
    constexpr int t = decltype(t_idx)::value;
    float val = _mm512_reduce_add_ps(acc[t]);
    if (nb_main < nb) {
      val +=
          f32_tail_dot_1row(x_raw_base, x_dtype, (m_start + t) * K, wp, s_base,
                            row, nb_main, nb, n_col_blocks, IsSwizzled);
    }
    out[t] = val;
  });
}

template <typename OutT, bool UseVbmi, bool IsSwizzled>
TORCHAO_NOINLINE void nvfp4_linear_f32_avx512_impl(
    const void *x_ptr, at::ScalarType x_dtype, const uint8_t *w_ptr,
    const uint8_t *s_ptr, OutT *out_ptr, int64_t M, int64_t N, int64_t K,
    bool has_global_scale, float global_scale, const float *bias_ptr) {
  const int64_t nb = K / kNvfp4BlockSize;
  const int64_t nb_main = nb & ~int64_t(7);
  const int64_t w_stride = K / 2;
  const int64_t x_eo_stride = nb_main * 16;

  constexpr int64_t kMaxMChunk = 64;
  const int64_t m_chunk_cap = std::min(M, kMaxMChunk);

  alignas(64) float stack_buf[8192];
  std::unique_ptr<float[], AlignedDeleter> heap_buf;
  float *x_eo_buf = nullptr;
  const size_t needed =
      static_cast<size_t>(m_chunk_cap) * static_cast<size_t>(x_eo_stride);
  if (needed > 0) {
    if (needed <= 8192) {
      x_eo_buf = stack_buf;
    } else {
      heap_buf = alloc_aligned64<float>(needed);
      x_eo_buf = heap_buf.get();
    }
  }

  for (int64_t m_blk = 0; m_blk < M; m_blk += kMaxMChunk) {
    const int64_t m_len = std::min(kMaxMChunk, M - m_blk);
    if (nb_main > 0) {
      if (m_len == 1 || m_len * K <= 32768) {
        for (int64_t m = 0; m < m_len; ++m) {
          prepermute_act_f32_row(x_ptr, x_dtype, (m_blk + m) * K,
                                 x_eo_buf + m * x_eo_stride, nb_main);
        }
      } else {
        at::parallel_for(0, m_len, 1, [&](int64_t mb, int64_t me) {
          for (int64_t m = mb; m < me; ++m) {
            prepermute_act_f32_row(x_ptr, x_dtype, (m_blk + m) * K,
                                   x_eo_buf + m * x_eo_stride, nb_main);
          }
        });
      }
    }

    const int64_t n_tile_size = (N >= 128) ? 32 : 8;
    const int64_t num_n_tiles = (N + n_tile_size - 1) / n_tile_size;
    at::parallel_for(0, num_n_tiles, 1, [&](int64_t tb, int64_t te) {
      for (int64_t tile = tb; tile < te; ++tile) {
        const int64_t n_start = tile * n_tile_size;
        const int64_t n_end = std::min(N, n_start + n_tile_size);

        if (m_len == 1) {
          int64_t n = n_start;
          for (; n + 8 <= n_end; n += 8) {
            float res8[8];
            nvfp4_f32_8row_mt1_avx512<UseVbmi, IsSwizzled>(
                x_eo_buf, x_ptr, x_dtype, m_blk * K, w_ptr, w_stride, s_ptr, n,
                nb, res8);
            for (int r = 0; r < 8; ++r) {
              store_output_elem(out_ptr + m_blk * N + n + r, res8[r],
                                has_global_scale, global_scale, bias_ptr,
                                n + r);
            }
          }
          for (; n < n_end; ++n) {
            float res1[1];
            nvfp4_f32_1row_mt_avx512<1, UseVbmi, IsSwizzled>(
                x_eo_buf, x_eo_stride, x_ptr, x_dtype, m_blk, K,
                w_ptr + n * w_stride, s_ptr, n, nb, res1);
            store_output_elem(out_ptr + m_blk * N + n, res1[0],
                              has_global_scale, global_scale, bias_ptr, n);
          }
        } else {
          for (int64_t n = n_start; n < n_end; ++n) {
            const uint8_t *wp = w_ptr + n * w_stride;
            int64_t m = 0;
            for (; m + 8 <= m_len; m += 8) {
              float res[8];
              nvfp4_f32_1row_mt_avx512<8, UseVbmi, IsSwizzled>(
                  x_eo_buf + m * x_eo_stride, x_eo_stride, x_ptr, x_dtype,
                  m_blk + m, K, wp, s_ptr, n, nb, res);
              for (int t = 0; t < 8; ++t) {
                store_output_elem(out_ptr + (m_blk + m + t) * N + n, res[t],
                                  has_global_scale, global_scale, bias_ptr, n);
              }
            }
            if (m + 4 <= m_len) {
              float res[4];
              nvfp4_f32_1row_mt_avx512<4, UseVbmi, IsSwizzled>(
                  x_eo_buf + m * x_eo_stride, x_eo_stride, x_ptr, x_dtype,
                  m_blk + m, K, wp, s_ptr, n, nb, res);
              for (int t = 0; t < 4; ++t) {
                store_output_elem(out_ptr + (m_blk + m + t) * N + n, res[t],
                                  has_global_scale, global_scale, bias_ptr, n);
              }
              m += 4;
            }
            if (m + 2 <= m_len) {
              float res[2];
              nvfp4_f32_1row_mt_avx512<2, UseVbmi, IsSwizzled>(
                  x_eo_buf + m * x_eo_stride, x_eo_stride, x_ptr, x_dtype,
                  m_blk + m, K, wp, s_ptr, n, nb, res);
              for (int t = 0; t < 2; ++t) {
                store_output_elem(out_ptr + (m_blk + m + t) * N + n, res[t],
                                  has_global_scale, global_scale, bias_ptr, n);
              }
              m += 2;
            }
            if (m < m_len) {
              float res[1];
              nvfp4_f32_1row_mt_avx512<1, UseVbmi, IsSwizzled>(
                  x_eo_buf + m * x_eo_stride, x_eo_stride, x_ptr, x_dtype,
                  m_blk + m, K, wp, s_ptr, n, nb, res);
              store_output_elem(out_ptr + (m_blk + m) * N + n, res[0],
                                has_global_scale, global_scale, bias_ptr, n);
            }
          }
        }
      }
    });
  }
}

// ----------------------------------------------------------------------------
// Dynamic NVFP4 x NVFP4 Scaled MM: Exact +12 Biased VPDPBUSD Path
// ----------------------------------------------------------------------------

inline void unpack128_nvfp4_eo(const uint8_t *wp, __m512i lut, __m512i mask0f,
                               __m512i &c_even, __m512i &c_odd) {
  __m512i raw = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(wp));
  __m512i lo = _mm512_and_si512(raw, mask0f);
  __m512i hi = _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask0f);
  c_even = _mm512_shuffle_epi8(lut, lo);
  c_odd = _mm512_shuffle_epi8(lut, hi);
}

// Unpack one activation row (nb_main blocks, multiple of 8) into:
//   q_eo:     nb_main * 16 int8 bytes ([even64 | odd64] per 8 blocks, exact
//   2*a) neg_bias: nb_main * 2 int32s (-12 * sum_{sub8}(2*a)) d_a16:    nb_main
//   * 2 floats ([d0,d0, d1,d1, ..., d7,d7], where d=0.25*sa)
template <bool UseVbmi, bool UseVnni, bool ActSwizzled>
inline void unpack_act_nvfp4_row(const uint8_t *a_row, const uint8_t *as_ptr,
                                 int64_t row, int64_t nb, int64_t nb_main,
                                 int8_t *q_eo, int32_t *neg_bias,
                                 float *d_a16) {
  const int64_t n_col_blocks = (nb + 3) / 4;
  const auto sr = ScaleRow<ActSwizzled>::make(as_ptr, row, nb, n_col_blocks);
  const __m512i lut_s8 = _mm512_broadcast_i32x4(
      _mm_load_si128(reinterpret_cast<const __m128i *>(kE2M1Int2)));
  const __m512i mask0f = _mm512_set1_epi8(0x0F);
  const __m512i c12 = _mm512_set1_epi8(12);
  const __m512i zero = _mm512_setzero_si512();
  const __m256 v_quarter = _mm256_set1_ps(0.25f);
  const __m512i idx_dup16 =
      _mm512_load_si512(reinterpret_cast<const __m512i *>(kIdxScaleDup16));

  for (int64_t b = 0; b < nb_main; b += 8) {
    __m512i q_even, q_odd;
    unpack128_nvfp4_eo(a_row + 8 * b, lut_s8, mask0f, q_even, q_odd);
    _mm512_store_si512(reinterpret_cast<__m512i *>(q_eo + 16 * b), q_even);
    _mm512_store_si512(reinterpret_cast<__m512i *>(q_eo + 16 * b + 64), q_odd);

    __m512i pos = dpbusd_epi32_compat<UseVnni>(
        dpbusd_epi32_compat<UseVnni>(zero, c12, q_even), c12, q_odd);
    __m512i nb16 = _mm512_sub_epi32(zero, pos);
    _mm512_store_si512(reinterpret_cast<__m512i *>(neg_bias + 2 * b), nb16);

    __m256 sa8 =
        _mm256_mul_ps(decode_e4m3_1row_f8<UseVbmi>(sr.load8(b)), v_quarter);
    __m512 da16 = _mm512_permutexvar_ps(idx_dup16, _mm512_castps256_ps512(sa8));
    _mm512_store_ps(d_a16 + 2 * b, da16);
  }
}

template <bool ActSwizzled, bool WeightSwizzled>
inline float nvfp4_scaled_mm_tail_dot_1row(const uint8_t *a_row,
                                           const uint8_t *as_ptr, int64_t m_row,
                                           const uint8_t *w_row,
                                           const uint8_t *ws_ptr, int64_t n_row,
                                           int64_t nb_main, int64_t nb) {
  const int64_t n_col_blocks = (nb + 3) / 4;
  const auto arow =
      ScaleRow<ActSwizzled>::make(as_ptr, m_row, nb, n_col_blocks);
  const auto wrow =
      ScaleRow<WeightSwizzled>::make(ws_ptr, n_row, nb, n_col_blocks);
  float sum = 0.0f;
  for (int64_t b = nb_main; b < nb; ++b) {
    const float sa = e4m3fn_to_f32_scalar(arow.load1(b));
    const float sw = e4m3fn_to_f32_scalar(wrow.load1(b));
    const uint8_t *ab = a_row + 8 * b;
    const uint8_t *wb = w_row + 8 * b;
    int32_t dot4 = 0;
    for (int j = 0; j < 8; ++j) {
      const uint8_t abyte = ab[j];
      const uint8_t wbyte = wb[j];
      dot4 += static_cast<int32_t>(kE2M1Int2[abyte & 0x0Fu]) *
              static_cast<int32_t>(kE2M1Int2[wbyte & 0x0Fu]);
      dot4 += static_cast<int32_t>(kE2M1Int2[(abyte >> 4) & 0x0Fu]) *
              static_cast<int32_t>(kE2M1Int2[(wbyte >> 4) & 0x0Fu]);
    }
    sum += static_cast<float>(dot4) * (0.25f * sa * sw);
  }
  return sum;
}

template <bool UseVbmi, bool UseVnni, bool ActSwizzled, bool WeightSwizzled>
inline void nvfp4_scaled_mm_8row_mt1_avx512(
    const int8_t *q_a_eo, const int32_t *nb_a, const float *d_a,
    const uint8_t *a_raw, const uint8_t *as_base, int64_t m_row,
    const uint8_t *w_base, int64_t w_stride, const uint8_t *ws_base, int64_t n0,
    int64_t nb, float out8[8]) {
  const int64_t nb_main = nb & ~int64_t(7);
  const int64_t n_col_blocks = (nb + 3) / 4;

  const __m512i lut_u8 = _mm512_broadcast_i32x4(
      _mm_load_si128(reinterpret_cast<const __m128i *>(kE2M1Bias12)));
  const __m512i mask0f = _mm512_set1_epi8(0x0F);
  const __m512i perm_s64 =
      _mm512_load_si512(reinterpret_cast<const __m512i *>(kPermScale8Row));
  const Fp8VbmiRegs vbmi = load_fp8_vbmi_regs();

  const uint8_t *wp0 = w_base + (n0 + 0) * w_stride;
  const uint8_t *wp1 = wp0 + w_stride;
  const uint8_t *wp2 = wp1 + w_stride;
  const uint8_t *wp3 = wp2 + w_stride;
  const uint8_t *wp4 = wp3 + w_stride;
  const uint8_t *wp5 = wp4 + w_stride;
  const uint8_t *wp6 = wp5 + w_stride;
  const uint8_t *wp7 = wp6 + w_stride;

  const auto sr0 =
      ScaleRow<WeightSwizzled>::make(ws_base, n0 + 0, nb, n_col_blocks);
  const auto sr1 =
      ScaleRow<WeightSwizzled>::make(ws_base, n0 + 1, nb, n_col_blocks);
  const auto sr2 =
      ScaleRow<WeightSwizzled>::make(ws_base, n0 + 2, nb, n_col_blocks);
  const auto sr3 =
      ScaleRow<WeightSwizzled>::make(ws_base, n0 + 3, nb, n_col_blocks);
  const auto sr4 =
      ScaleRow<WeightSwizzled>::make(ws_base, n0 + 4, nb, n_col_blocks);
  const auto sr5 =
      ScaleRow<WeightSwizzled>::make(ws_base, n0 + 5, nb, n_col_blocks);
  const auto sr6 =
      ScaleRow<WeightSwizzled>::make(ws_base, n0 + 6, nb, n_col_blocks);
  const auto sr7 =
      ScaleRow<WeightSwizzled>::make(ws_base, n0 + 7, nb, n_col_blocks);

  __m512 acc0 = _mm512_setzero_ps();
  __m512 acc1 = _mm512_setzero_ps();
  __m512 acc2 = _mm512_setzero_ps();
  __m512 acc3 = _mm512_setzero_ps();
  __m512 acc4 = _mm512_setzero_ps();
  __m512 acc5 = _mm512_setzero_ps();
  __m512 acc6 = _mm512_setzero_ps();
  __m512 acc7 = _mm512_setzero_ps();

  for (int64_t b = 0; b < nb_main; b += 8) {
    if (8 * b + 256 < w_stride) {
      _mm_prefetch(reinterpret_cast<const char *>(wp0 + 8 * b + 256),
                   _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char *>(wp2 + 8 * b + 256),
                   _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char *>(wp4 + 8 * b + 256),
                   _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char *>(wp6 + 8 * b + 256),
                   _MM_HINT_T0);
    }

    __m512i q_even =
        _mm512_load_si512(reinterpret_cast<const __m512i *>(q_a_eo + 16 * b));
    __m512i q_odd = _mm512_load_si512(
        reinterpret_cast<const __m512i *>(q_a_eo + 16 * b + 64));
    __m512i nb16 =
        _mm512_load_si512(reinterpret_cast<const __m512i *>(nb_a + 2 * b));
    __m512 da_pair = _mm512_permute_ps(_mm512_load_ps(d_a + 2 * b), 0x88);

    __m512i bf_0123, bf_4567;
    decode_e4m3_8row_bf16<UseVbmi>(sr0.load8(b), sr1.load8(b), sr2.load8(b),
                                   sr3.load8(b), sr4.load8(b), sr5.load8(b),
                                   sr6.load8(b), sr7.load8(b), vbmi, perm_s64,
                                   bf_0123, bf_4567);

    const __m512i zero_i = _mm512_setzero_si512();

    auto step_pair = [&](const uint8_t *wpa, __m512 &acca, const uint8_t *wpb,
                         __m512 &accb, __m512 sc16) {
      __m512i ce_a, co_a, ce_b, co_b;
      unpack128_nvfp4_eo(wpa + 8 * b, lut_u8, mask0f, ce_a, co_a);
      unpack128_nvfp4_eo(wpb + 8 * b, lut_u8, mask0f, ce_b, co_b);
      __m512i ra = dpbusd_epi32_compat<UseVnni>(
          dpbusd_epi32_compat<UseVnni>(nb16, ce_a, q_even), co_a, q_odd);
      acca = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ra),
                             _mm512_permute_ps(sc16, 0x50), acca);
      __m512i rb = dpbusd_epi32_compat<UseVnni>(
          dpbusd_epi32_compat<UseVnni>(nb16, ce_b, q_even), co_b, q_odd);
      accb = _mm512_fmadd_ps(_mm512_cvtepi32_ps(rb),
                             _mm512_permute_ps(sc16, 0xFA), accb);
    };

    __m512 sc01 = _mm512_mul_ps(
        _mm512_castsi512_ps(_mm512_unpacklo_epi16(zero_i, bf_0123)), da_pair);
    step_pair(wp0, acc0, wp1, acc1, sc01);

    __m512 sc23 = _mm512_mul_ps(
        _mm512_castsi512_ps(_mm512_unpackhi_epi16(zero_i, bf_0123)), da_pair);
    step_pair(wp2, acc2, wp3, acc3, sc23);

    __m512 sc45 = _mm512_mul_ps(
        _mm512_castsi512_ps(_mm512_unpacklo_epi16(zero_i, bf_4567)), da_pair);
    step_pair(wp4, acc4, wp5, acc5, sc45);

    __m512 sc67 = _mm512_mul_ps(
        _mm512_castsi512_ps(_mm512_unpackhi_epi16(zero_i, bf_4567)), da_pair);
    step_pair(wp6, acc6, wp7, acc7, sc67);
  }

  out8[0] = _mm512_reduce_add_ps(acc0);
  out8[1] = _mm512_reduce_add_ps(acc1);
  out8[2] = _mm512_reduce_add_ps(acc2);
  out8[3] = _mm512_reduce_add_ps(acc3);
  out8[4] = _mm512_reduce_add_ps(acc4);
  out8[5] = _mm512_reduce_add_ps(acc5);
  out8[6] = _mm512_reduce_add_ps(acc6);
  out8[7] = _mm512_reduce_add_ps(acc7);

  if (nb_main < nb) {
    const uint8_t *wps[8] = {wp0, wp1, wp2, wp3, wp4, wp5, wp6, wp7};
    for (int r = 0; r < 8; ++r) {
      out8[r] += nvfp4_scaled_mm_tail_dot_1row<ActSwizzled, WeightSwizzled>(
          a_raw, as_base, m_row, wps[r], ws_base, n0 + r, nb_main, nb);
    }
  }
}

template <int MT, bool UseVbmi, bool UseVnni, bool ActSwizzled,
          bool WeightSwizzled>
inline void nvfp4_scaled_mm_1row_mt_avx512(
    const int8_t *q_a_eo_base, int64_t q_eo_stride, const int32_t *nb_a_base,
    int64_t nb_a_stride, const float *d_a_base, int64_t d_a_stride,
    const uint8_t *a_raw_base, const uint8_t *as_base, int64_t m_start,
    int64_t w_stride, const uint8_t *wp, const uint8_t *ws_base, int64_t n_row,
    int64_t nb, float out[MT]) {
  const int64_t nb_main = nb & ~int64_t(7);
  const int64_t n_col_blocks = (nb + 3) / 4;
  const auto sr =
      ScaleRow<WeightSwizzled>::make(ws_base, n_row, nb, n_col_blocks);

  const __m512i lut_u8 = _mm512_broadcast_i32x4(
      _mm_load_si128(reinterpret_cast<const __m128i *>(kE2M1Bias12)));
  const __m512i mask0f = _mm512_set1_epi8(0x0F);

  __m512 acc[MT];
  c10::ForcedUnroll<MT>{}(
      [&](auto t_idx) { acc[t_idx] = _mm512_setzero_ps(); });

  for (int64_t b = 0; b < nb_main; b += 8) {
    __m512i ce, co;
    unpack128_nvfp4_eo(wp + 8 * b, lut_u8, mask0f, ce, co);
    __m512 ws8 =
        _mm512_castps256_ps512(decode_e4m3_1row_f8<UseVbmi>(sr.load8(b)));
    __m512 ws16 = _mm512_permutexvar_ps(
        _mm512_load_si512(reinterpret_cast<const __m512i *>(kIdxScaleDup16)),
        ws8);

    c10::ForcedUnroll<MT>{}([&](auto t_idx) {
      constexpr int t = decltype(t_idx)::value;
      const int8_t *qa = q_a_eo_base + t * q_eo_stride + 16 * b;
      const int32_t *nbp = nb_a_base + t * nb_a_stride + 2 * b;
      const float *dap = d_a_base + t * d_a_stride + 2 * b;

      __m512i q_even = _mm512_load_si512(reinterpret_cast<const __m512i *>(qa));
      __m512i q_odd =
          _mm512_load_si512(reinterpret_cast<const __m512i *>(qa + 64));
      __m512i nb16 = _mm512_load_si512(reinterpret_cast<const __m512i *>(nbp));
      __m512i r = dpbusd_epi32_compat<UseVnni>(
          dpbusd_epi32_compat<UseVnni>(nb16, ce, q_even), co, q_odd);

      __m512 da16 = _mm512_load_ps(dap);
      acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(r), _mm512_mul_ps(ws16, da16),
                               acc[t]);
    });
  }

  c10::ForcedUnroll<MT>{}([&](auto t_idx) {
    constexpr int t = decltype(t_idx)::value;
    float val = _mm512_reduce_add_ps(acc[t]);
    if (nb_main < nb) {
      val += nvfp4_scaled_mm_tail_dot_1row<ActSwizzled, WeightSwizzled>(
          a_raw_base + (m_start + t) * w_stride, as_base, m_start + t, wp,
          ws_base, n_row, nb_main, nb);
    }
    out[t] = val;
  });
}

template <typename OutT, bool UseVbmi, bool UseVnni, bool ActSwizzled,
          bool WeightSwizzled>
TORCHAO_NOINLINE void nvfp4_scaled_mm_avx512_impl(
    const uint8_t *a_ptr, const uint8_t *as_ptr, const uint8_t *w_ptr,
    const uint8_t *ws_ptr, OutT *out_ptr, int64_t M, int64_t N, int64_t K,
    bool has_global_scale, float global_scale, const float *bias_ptr) {
  const int64_t nb = K / kNvfp4BlockSize;
  const int64_t nb_main = nb & ~int64_t(7);
  const int64_t stride = K / 2;
  const int64_t q_eo_stride = nb_main * 16;
  const int64_t nb_a_stride = nb_main * 2;
  const int64_t d_a_stride = nb_main * 2;

  constexpr int64_t kMaxMChunk = 64;
  const int64_t m_chunk_cap = std::min(M, kMaxMChunk);

  alignas(64) int8_t stack_q[16384];
  alignas(64) int32_t stack_nb[2048];
  alignas(64) float stack_da[2048];

  std::unique_ptr<int8_t[], AlignedDeleter> heap_q;
  std::unique_ptr<int32_t[], AlignedDeleter> heap_nb;
  std::unique_ptr<float[], AlignedDeleter> heap_da;

  int8_t *q_buf = nullptr;
  int32_t *nb_buf = nullptr;
  float *da_buf = nullptr;

  const size_t q_need =
      static_cast<size_t>(m_chunk_cap) * static_cast<size_t>(q_eo_stride);
  const size_t nb_need =
      static_cast<size_t>(m_chunk_cap) * static_cast<size_t>(nb_a_stride);
  const size_t da_need =
      static_cast<size_t>(m_chunk_cap) * static_cast<size_t>(d_a_stride);

  if (q_need > 0) {
    if (q_need <= 16384 && nb_need <= 2048 && da_need <= 2048) {
      q_buf = stack_q;
      nb_buf = stack_nb;
      da_buf = stack_da;
    } else {
      heap_q = alloc_aligned64<int8_t>(q_need);
      heap_nb = alloc_aligned64<int32_t>(nb_need);
      heap_da = alloc_aligned64<float>(da_need);
      q_buf = heap_q.get();
      nb_buf = heap_nb.get();
      da_buf = heap_da.get();
    }
  }

  for (int64_t m_blk = 0; m_blk < M; m_blk += kMaxMChunk) {
    const int64_t m_len = std::min(kMaxMChunk, M - m_blk);
    if (nb_main > 0) {
      if (m_len == 1 || m_len * K <= 65536) {
        for (int64_t m = 0; m < m_len; ++m) {
          unpack_act_nvfp4_row<UseVbmi, UseVnni, ActSwizzled>(
              a_ptr + (m_blk + m) * stride, as_ptr, m_blk + m, nb, nb_main,
              q_buf + m * q_eo_stride, nb_buf + m * nb_a_stride,
              da_buf + m * d_a_stride);
        }
      } else {
        at::parallel_for(0, m_len, 1, [&](int64_t mb, int64_t me) {
          for (int64_t m = mb; m < me; ++m) {
            unpack_act_nvfp4_row<UseVbmi, UseVnni, ActSwizzled>(
                a_ptr + (m_blk + m) * stride, as_ptr, m_blk + m, nb, nb_main,
                q_buf + m * q_eo_stride, nb_buf + m * nb_a_stride,
                da_buf + m * d_a_stride);
          }
        });
      }
    }

    const int64_t n_tile_size = (N >= 128) ? 32 : 8;
    const int64_t num_n_tiles = (N + n_tile_size - 1) / n_tile_size;
    at::parallel_for(0, num_n_tiles, 1, [&](int64_t tb, int64_t te) {
      for (int64_t tile = tb; tile < te; ++tile) {
        const int64_t n_start = tile * n_tile_size;
        const int64_t n_end = std::min(N, n_start + n_tile_size);

        if (m_len == 1) {
          int64_t n = n_start;
          for (; n + 8 <= n_end; n += 8) {
            float res8[8];
            nvfp4_scaled_mm_8row_mt1_avx512<UseVbmi, UseVnni, ActSwizzled,
                                            WeightSwizzled>(
                q_buf, nb_buf, da_buf, a_ptr + m_blk * stride, as_ptr, m_blk,
                w_ptr, stride, ws_ptr, n, nb, res8);
            for (int r = 0; r < 8; ++r) {
              store_output_elem(out_ptr + m_blk * N + n + r, res8[r],
                                has_global_scale, global_scale, bias_ptr,
                                n + r);
            }
          }
          for (; n < n_end; ++n) {
            float res1[1];
            nvfp4_scaled_mm_1row_mt_avx512<1, UseVbmi, UseVnni, ActSwizzled,
                                           WeightSwizzled>(
                q_buf, q_eo_stride, nb_buf, nb_a_stride, da_buf, d_a_stride,
                a_ptr, as_ptr, m_blk, stride, w_ptr + n * stride, ws_ptr, n, nb,
                res1);
            store_output_elem(out_ptr + m_blk * N + n, res1[0],
                              has_global_scale, global_scale, bias_ptr, n);
          }
        } else {
          for (int64_t n = n_start; n < n_end; ++n) {
            const uint8_t *wp = w_ptr + n * stride;
            int64_t m = 0;
            for (; m + 8 <= m_len; m += 8) {
              float res[8];
              nvfp4_scaled_mm_1row_mt_avx512<8, UseVbmi, UseVnni, ActSwizzled,
                                             WeightSwizzled>(
                  q_buf + m * q_eo_stride, q_eo_stride,
                  nb_buf + m * nb_a_stride, nb_a_stride,
                  da_buf + m * d_a_stride, d_a_stride, a_ptr, as_ptr, m_blk + m,
                  stride, wp, ws_ptr, n, nb, res);
              for (int t = 0; t < 8; ++t) {
                store_output_elem(out_ptr + (m_blk + m + t) * N + n, res[t],
                                  has_global_scale, global_scale, bias_ptr, n);
              }
            }
            if (m + 4 <= m_len) {
              float res[4];
              nvfp4_scaled_mm_1row_mt_avx512<4, UseVbmi, UseVnni, ActSwizzled,
                                             WeightSwizzled>(
                  q_buf + m * q_eo_stride, q_eo_stride,
                  nb_buf + m * nb_a_stride, nb_a_stride,
                  da_buf + m * d_a_stride, d_a_stride, a_ptr, as_ptr, m_blk + m,
                  stride, wp, ws_ptr, n, nb, res);
              for (int t = 0; t < 4; ++t) {
                store_output_elem(out_ptr + (m_blk + m + t) * N + n, res[t],
                                  has_global_scale, global_scale, bias_ptr, n);
              }
              m += 4;
            }
            if (m + 2 <= m_len) {
              float res[2];
              nvfp4_scaled_mm_1row_mt_avx512<2, UseVbmi, UseVnni, ActSwizzled,
                                             WeightSwizzled>(
                  q_buf + m * q_eo_stride, q_eo_stride,
                  nb_buf + m * nb_a_stride, nb_a_stride,
                  da_buf + m * d_a_stride, d_a_stride, a_ptr, as_ptr, m_blk + m,
                  stride, wp, ws_ptr, n, nb, res);
              for (int t = 0; t < 2; ++t) {
                store_output_elem(out_ptr + (m_blk + m + t) * N + n, res[t],
                                  has_global_scale, global_scale, bias_ptr, n);
              }
              m += 2;
            }
            if (m < m_len) {
              float res[1];
              nvfp4_scaled_mm_1row_mt_avx512<1, UseVbmi, UseVnni, ActSwizzled,
                                             WeightSwizzled>(
                  q_buf + m * q_eo_stride, q_eo_stride,
                  nb_buf + m * nb_a_stride, nb_a_stride,
                  da_buf + m * d_a_stride, d_a_stride, a_ptr, as_ptr, m_blk + m,
                  stride, wp, ws_ptr, n, nb, res);
              store_output_elem(out_ptr + (m_blk + m) * N + n, res[0],
                                has_global_scale, global_scale, bias_ptr, n);
            }
          }
        }
      }
    });
  }
}

#endif // x86_64 AVX-512BW

// ============================================================================
// Top-Level ATen Op Entrypoints
// ============================================================================

template <typename OutT>
TORCHAO_NO_AVX512 void
dispatch_nvfp4_linear(const void *x_ptr, at::ScalarType x_dtype,
                      const uint8_t *w_ptr, const uint8_t *s_ptr, OutT *out_ptr,
                      int64_t M, int64_t N, int64_t K, bool is_swizzled_scales,
                      bool has_global_scale, float global_scale,
                      const float *bias_ptr) {

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX512F__) &&        \
    defined(__AVX512BW__) && defined(__AVX512VL__)
  if (cpu_has_avx512bw()) {
    const bool use_vbmi = cpu_has_avx512vbmi();
#if defined(__AVX512BF16__)
    if (x_dtype == at::kBFloat16 && cpu_has_avx512bf16()) {
      const auto *x_bf16 = static_cast<const uint16_t *>(x_ptr);
      if (use_vbmi) {
        if (is_swizzled_scales) {
          nvfp4_linear_bf16_avx512_impl<OutT, true, true>(
              x_bf16, w_ptr, s_ptr, out_ptr, M, N, K, has_global_scale,
              global_scale, bias_ptr);
        } else {
          nvfp4_linear_bf16_avx512_impl<OutT, true, false>(
              x_bf16, w_ptr, s_ptr, out_ptr, M, N, K, has_global_scale,
              global_scale, bias_ptr);
        }
      } else {
        if (is_swizzled_scales) {
          nvfp4_linear_bf16_avx512_impl<OutT, false, true>(
              x_bf16, w_ptr, s_ptr, out_ptr, M, N, K, has_global_scale,
              global_scale, bias_ptr);
        } else {
          nvfp4_linear_bf16_avx512_impl<OutT, false, false>(
              x_bf16, w_ptr, s_ptr, out_ptr, M, N, K, has_global_scale,
              global_scale, bias_ptr);
        }
      }
      return;
    }
#endif
    if (use_vbmi) {
      if (is_swizzled_scales) {
        nvfp4_linear_f32_avx512_impl<OutT, true, true>(
            x_ptr, x_dtype, w_ptr, s_ptr, out_ptr, M, N, K, has_global_scale,
            global_scale, bias_ptr);
      } else {
        nvfp4_linear_f32_avx512_impl<OutT, true, false>(
            x_ptr, x_dtype, w_ptr, s_ptr, out_ptr, M, N, K, has_global_scale,
            global_scale, bias_ptr);
      }
    } else {
      if (is_swizzled_scales) {
        nvfp4_linear_f32_avx512_impl<OutT, false, true>(
            x_ptr, x_dtype, w_ptr, s_ptr, out_ptr, M, N, K, has_global_scale,
            global_scale, bias_ptr);
      } else {
        nvfp4_linear_f32_avx512_impl<OutT, false, false>(
            x_ptr, x_dtype, w_ptr, s_ptr, out_ptr, M, N, K, has_global_scale,
            global_scale, bias_ptr);
      }
    }
    return;
  }
#endif

  if (is_swizzled_scales) {
    nvfp4_linear_scalar_impl<OutT, true>(x_ptr, x_dtype, w_ptr, s_ptr, out_ptr,
                                         M, N, K, has_global_scale,
                                         global_scale, bias_ptr);
  } else {
    nvfp4_linear_scalar_impl<OutT, false>(x_ptr, x_dtype, w_ptr, s_ptr, out_ptr,
                                          M, N, K, has_global_scale,
                                          global_scale, bias_ptr);
  }
}

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX512F__) &&        \
    defined(__AVX512BW__) && defined(__AVX512VL__)
template <typename OutT, bool UseVbmi, bool UseVnni>
TORCHAO_NO_AVX512_INLINE inline void dispatch_nvfp4_scaled_mm_swiz(
    const uint8_t *a_ptr, const uint8_t *as_ptr, const uint8_t *w_ptr,
    const uint8_t *ws_ptr, OutT *out_ptr, int64_t M, int64_t N, int64_t K,
    bool act_swizzled, bool weight_swizzled, bool has_global_scale,
    float global_scale, const float *bias_ptr) {
  if (act_swizzled && weight_swizzled) {
    nvfp4_scaled_mm_avx512_impl<OutT, UseVbmi, UseVnni, true, true>(
        a_ptr, as_ptr, w_ptr, ws_ptr, out_ptr, M, N, K, has_global_scale,
        global_scale, bias_ptr);
  } else if (act_swizzled && !weight_swizzled) {
    nvfp4_scaled_mm_avx512_impl<OutT, UseVbmi, UseVnni, true, false>(
        a_ptr, as_ptr, w_ptr, ws_ptr, out_ptr, M, N, K, has_global_scale,
        global_scale, bias_ptr);
  } else if (!act_swizzled && weight_swizzled) {
    nvfp4_scaled_mm_avx512_impl<OutT, UseVbmi, UseVnni, false, true>(
        a_ptr, as_ptr, w_ptr, ws_ptr, out_ptr, M, N, K, has_global_scale,
        global_scale, bias_ptr);
  } else {
    nvfp4_scaled_mm_avx512_impl<OutT, UseVbmi, UseVnni, false, false>(
        a_ptr, as_ptr, w_ptr, ws_ptr, out_ptr, M, N, K, has_global_scale,
        global_scale, bias_ptr);
  }
}
#endif

template <typename OutT>
TORCHAO_NO_AVX512 void dispatch_nvfp4_scaled_mm(
    const uint8_t *a_ptr, const uint8_t *as_ptr, const uint8_t *w_ptr,
    const uint8_t *ws_ptr, OutT *out_ptr, int64_t M, int64_t N, int64_t K,
    bool act_swizzled, bool weight_swizzled, bool has_global_scale,
    float global_scale, const float *bias_ptr) {
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX512F__) &&        \
    defined(__AVX512BW__) && defined(__AVX512VL__)
  if (cpu_has_avx512bw()) {
    const bool use_vbmi = cpu_has_avx512vbmi();
    const bool use_vnni = cpu_has_avx512vnni();
    if (use_vbmi && use_vnni) {
      dispatch_nvfp4_scaled_mm_swiz<OutT, true, true>(
          a_ptr, as_ptr, w_ptr, ws_ptr, out_ptr, M, N, K, act_swizzled,
          weight_swizzled, has_global_scale, global_scale, bias_ptr);
    } else if (use_vbmi && !use_vnni) {
      dispatch_nvfp4_scaled_mm_swiz<OutT, true, false>(
          a_ptr, as_ptr, w_ptr, ws_ptr, out_ptr, M, N, K, act_swizzled,
          weight_swizzled, has_global_scale, global_scale, bias_ptr);
    } else if (!use_vbmi && use_vnni) {
      dispatch_nvfp4_scaled_mm_swiz<OutT, false, true>(
          a_ptr, as_ptr, w_ptr, ws_ptr, out_ptr, M, N, K, act_swizzled,
          weight_swizzled, has_global_scale, global_scale, bias_ptr);
    } else {
      dispatch_nvfp4_scaled_mm_swiz<OutT, false, false>(
          a_ptr, as_ptr, w_ptr, ws_ptr, out_ptr, M, N, K, act_swizzled,
          weight_swizzled, has_global_scale, global_scale, bias_ptr);
    }
    return;
  }
#endif

  if (act_swizzled && weight_swizzled) {
    nvfp4_scaled_mm_scalar_impl<OutT, true, true>(
        a_ptr, as_ptr, w_ptr, ws_ptr, out_ptr, M, N, K, has_global_scale,
        global_scale, bias_ptr);
  } else if (act_swizzled && !weight_swizzled) {
    nvfp4_scaled_mm_scalar_impl<OutT, true, false>(
        a_ptr, as_ptr, w_ptr, ws_ptr, out_ptr, M, N, K, has_global_scale,
        global_scale, bias_ptr);
  } else if (!act_swizzled && weight_swizzled) {
    nvfp4_scaled_mm_scalar_impl<OutT, false, true>(
        a_ptr, as_ptr, w_ptr, ws_ptr, out_ptr, M, N, K, has_global_scale,
        global_scale, bias_ptr);
  } else {
    nvfp4_scaled_mm_scalar_impl<OutT, false, false>(
        a_ptr, as_ptr, w_ptr, ws_ptr, out_ptr, M, N, K, has_global_scale,
        global_scale, bias_ptr);
  }
}

at::Tensor nvfp4_linear_cpu_impl(
    const at::Tensor &input, const at::Tensor &weight_qdata,
    const at::Tensor &weight_scale,
    const std::optional<at::Tensor> &per_tensor_scale, bool is_swizzled_scales,
    const std::optional<at::Tensor> &bias, at::ScalarType out_dtype) {
  TORCH_CHECK(input.device().is_cpu(),
              "nvfp4_linear_cpu: input must be on CPU");
  TORCH_CHECK(weight_qdata.device().is_cpu(),
              "nvfp4_linear_cpu: weight_qdata must be on CPU");
  TORCH_CHECK(input.dim() >= 1, "nvfp4_linear_cpu: input must be at least 1D");
  TORCH_CHECK(weight_qdata.dim() == 2,
              "nvfp4_linear_cpu: weight_qdata must be 2D [N, K/2]");
  TORCH_CHECK(weight_qdata.is_contiguous(),
              "nvfp4_linear_cpu: weight_qdata must be contiguous");
  check_qdata_dtype(weight_qdata, "weight_qdata");

  const auto in_dtype = input.scalar_type();
  TORCH_CHECK(
      in_dtype == at::kFloat || in_dtype == at::kBFloat16 ||
          in_dtype == at::kHalf,
      "nvfp4_linear_cpu: input must be float32, bfloat16, or float16, got ",
      in_dtype);
  TORCH_CHECK(
      out_dtype == at::kFloat || out_dtype == at::kBFloat16 ||
          out_dtype == at::kHalf,
      "nvfp4_linear_cpu: out_dtype must be float32, bfloat16, or float16, got ",
      out_dtype);

  const int64_t N = weight_qdata.size(0);
  const int64_t K = weight_qdata.size(1) * 2;
  TORCH_CHECK(input.size(-1) == K, "nvfp4_linear_cpu: input last dim ",
              input.size(-1), " does not match weight K=", K);
  TORCH_CHECK(K % kNvfp4BlockSize == 0,
              "nvfp4_linear_cpu: K must be divisible by 16, got ", K);
  const int64_t nb = K / kNvfp4BlockSize;
  check_scale_tensor(weight_scale, N, nb, is_swizzled_scales, "weight_scale");

  bool has_global_scale = false;
  float global_scale = 1.0f;
  if (per_tensor_scale.has_value()) {
    const at::Tensor &pts = *per_tensor_scale;
    TORCH_CHECK(pts.device().is_cpu(),
                "nvfp4_linear_cpu: per_tensor_scale must be on CPU");
    TORCH_CHECK(pts.numel() == 1,
                "nvfp4_linear_cpu: per_tensor_scale must have 1 element, got ",
                pts.numel());
    has_global_scale = true;
    global_scale = pts.item<float>();
  }

  std::vector<float> bias_f32;
  extract_bias_f32(bias, N, bias_f32);
  const float *bias_ptr = bias.has_value() ? bias_f32.data() : nullptr;

  auto out_sizes = input.sizes().vec();
  out_sizes.back() = N;
  at::Tensor output = at::empty(out_sizes, input.options().dtype(out_dtype));

  if (output.numel() == 0) {
    return output;
  }
  if (K == 0) {
    const int64_t M = output.numel() / N;
    fill_k0_output(output, M, N, has_global_scale, global_scale, bias_ptr);
    return output;
  }
  const int64_t M = input.numel() / K;

  auto input_contig = input.contiguous();
  const void *x_ptr = input_contig.data_ptr();
  const auto x_dtype = input_contig.scalar_type();
  const auto *w_ptr = static_cast<const uint8_t *>(weight_qdata.data_ptr());
  const auto *s_ptr = static_cast<const uint8_t *>(weight_scale.data_ptr());

  if (out_dtype == at::kFloat) {
    dispatch_nvfp4_linear<float>(
        x_ptr, x_dtype, w_ptr, s_ptr, output.data_ptr<float>(), M, N, K,
        is_swizzled_scales, has_global_scale, global_scale, bias_ptr);
  } else if (out_dtype == at::kBFloat16) {
    dispatch_nvfp4_linear<at::BFloat16>(
        x_ptr, x_dtype, w_ptr, s_ptr, output.data_ptr<at::BFloat16>(), M, N, K,
        is_swizzled_scales, has_global_scale, global_scale, bias_ptr);
  } else {
    dispatch_nvfp4_linear<at::Half>(
        x_ptr, x_dtype, w_ptr, s_ptr, output.data_ptr<at::Half>(), M, N, K,
        is_swizzled_scales, has_global_scale, global_scale, bias_ptr);
  }
  return output;
}

at::Tensor nvfp4_scaled_mm_cpu_impl(
    const at::Tensor &act_qdata, const at::Tensor &act_scale,
    const at::Tensor &weight_qdata, const at::Tensor &weight_scale,
    const std::optional<at::Tensor> &scale_result, bool act_swizzled,
    bool weight_swizzled, const std::optional<at::Tensor> &bias,
    at::ScalarType out_dtype) {
  TORCH_CHECK(act_qdata.device().is_cpu(),
              "nvfp4_scaled_mm_cpu: act_qdata must be on CPU");
  TORCH_CHECK(weight_qdata.device().is_cpu(),
              "nvfp4_scaled_mm_cpu: weight_qdata must be on CPU");
  TORCH_CHECK(act_qdata.dim() == 2,
              "nvfp4_scaled_mm_cpu: act_qdata must be 2D [M, K/2]");
  TORCH_CHECK(weight_qdata.dim() == 2,
              "nvfp4_scaled_mm_cpu: weight_qdata must be 2D [N, K/2]");
  TORCH_CHECK(act_qdata.is_contiguous(),
              "nvfp4_scaled_mm_cpu: act_qdata must be contiguous");
  TORCH_CHECK(weight_qdata.is_contiguous(),
              "nvfp4_scaled_mm_cpu: weight_qdata must be contiguous");
  check_qdata_dtype(act_qdata, "act_qdata");
  check_qdata_dtype(weight_qdata, "weight_qdata");
  TORCH_CHECK(out_dtype == at::kFloat || out_dtype == at::kBFloat16 ||
                  out_dtype == at::kHalf,
              "nvfp4_scaled_mm_cpu: out_dtype must be float32, bfloat16, or "
              "float16, got ",
              out_dtype);

  const int64_t M = act_qdata.size(0);
  const int64_t N = weight_qdata.size(0);
  const int64_t K = act_qdata.size(1) * 2;
  TORCH_CHECK(weight_qdata.size(1) == act_qdata.size(1),
              "nvfp4_scaled_mm_cpu: K mismatch between act_qdata (", K,
              ") and weight_qdata (", weight_qdata.size(1) * 2, ")");
  TORCH_CHECK(K % kNvfp4BlockSize == 0,
              "nvfp4_scaled_mm_cpu: K must be divisible by 16, got ", K);
  const int64_t nb = K / kNvfp4BlockSize;
  check_scale_tensor(act_scale, M, nb, act_swizzled, "act_scale");
  check_scale_tensor(weight_scale, N, nb, weight_swizzled, "weight_scale");

  bool has_global_scale = false;
  float global_scale = 1.0f;
  if (scale_result.has_value()) {
    const at::Tensor &sr = *scale_result;
    TORCH_CHECK(sr.device().is_cpu(),
                "nvfp4_scaled_mm_cpu: scale_result must be on CPU");
    TORCH_CHECK(sr.numel() == 1,
                "nvfp4_scaled_mm_cpu: scale_result must have 1 element, got ",
                sr.numel());
    has_global_scale = true;
    global_scale = sr.item<float>();
  }

  std::vector<float> bias_f32;
  extract_bias_f32(bias, N, bias_f32);
  const float *bias_ptr = bias.has_value() ? bias_f32.data() : nullptr;

  at::Tensor output = at::empty({M, N}, act_qdata.options().dtype(out_dtype));
  if (output.numel() == 0) {
    return output;
  }
  if (K == 0) {
    const int64_t m_rows = output.numel() / N;
    fill_k0_output(output, m_rows, N, has_global_scale, global_scale, bias_ptr);
    return output;
  }

  const auto *a_ptr = static_cast<const uint8_t *>(act_qdata.data_ptr());
  const auto *as_ptr = static_cast<const uint8_t *>(act_scale.data_ptr());
  const auto *w_ptr = static_cast<const uint8_t *>(weight_qdata.data_ptr());
  const auto *ws_ptr = static_cast<const uint8_t *>(weight_scale.data_ptr());

  if (out_dtype == at::kFloat) {
    dispatch_nvfp4_scaled_mm<float>(a_ptr, as_ptr, w_ptr, ws_ptr,
                                    output.data_ptr<float>(), M, N, K,
                                    act_swizzled, weight_swizzled,
                                    has_global_scale, global_scale, bias_ptr);
  } else if (out_dtype == at::kBFloat16) {
    dispatch_nvfp4_scaled_mm<at::BFloat16>(
        a_ptr, as_ptr, w_ptr, ws_ptr, output.data_ptr<at::BFloat16>(), M, N, K,
        act_swizzled, weight_swizzled, has_global_scale, global_scale,
        bias_ptr);
  } else {
    dispatch_nvfp4_scaled_mm<at::Half>(
        a_ptr, as_ptr, w_ptr, ws_ptr, output.data_ptr<at::Half>(), M, N, K,
        act_swizzled, weight_swizzled, has_global_scale, global_scale,
        bias_ptr);
  }
  return output;
}

} // namespace

TORCH_LIBRARY_IMPL(torchao, CPU, m) {
  m.impl("torchao::nvfp4_linear_cpu", &nvfp4_linear_cpu_impl);
  m.impl("torchao::nvfp4_scaled_mm_cpu", &nvfp4_scaled_mm_cpu_impl);
}

} // namespace torchao
