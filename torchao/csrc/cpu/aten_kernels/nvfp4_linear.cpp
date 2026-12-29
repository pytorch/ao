// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD 3-Clause license found in the
// LICENSE file in the root directory of this source tree.

// Compile and register these AVX-512 kernels only on x86-64 toolchains with
// AVX-512 enabled (not MSVC/MinGW/AArch64/non-AVX-512 builds) so non-AVX-512
// wheels keep PyTorch's vectorized NEON/OpenBLAS/AVX2 dequantize+linear path.
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_MSC_VER) &&          \
    !defined(__MINGW32__) && defined(__AVX512F__) && defined(__AVX512BW__) &&  \
    defined(__AVX512VL__)
#define TORCHAO_NVFP4_ENABLE_AVX512 1
#if (!defined(__GNUC__) && !defined(__clang__)) ||                             \
    (defined(__clang__) && __clang_major__ >= 10) ||                           \
    (defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 10)
#define TORCHAO_NVFP4_ENABLE_AVX512_BF16 1
#endif
#endif

#if defined(TORCHAO_NVFP4_ENABLE_AVX512)

// Under -march=native on AVX-512 build hosts, pin GCC's translation-unit
// baseline to Skylake-X AVX-512 before <immintrin.h> so sub-ISAs (VNNI, VBMI,
// BF16, VBMI2, IFMA) never leak into baseline or lambda instantiations.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC target(                                                            \
    "avx512f,avx512bw,avx512vl,avx512dq,fma,f16c,no-avx512vnni,no-avx512vbmi,no-avx512vbmi2,no-avx512bf16,no-avx512bitalg,no-avx512vpopcntdq,no-avx512ifma")
#endif

#include <ATen/Parallel.h>
#include <c10/util/BFloat16.h>
#include <c10/util/Float8_e4m3fn.h>
#include <c10/util/Half.h>
#include <c10/util/Unroll.h>
#include <torch/all.h>

#include <immintrin.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <type_traits>

#define TORCHAO_NOINLINE __attribute__((noinline))
#define TORCHAO_NO_AVX512                                                      \
  __attribute__((noinline, target("no-avx,no-fma,no-f16c")))
#define TORCHAO_NO_AVX512_INLINE                                               \
  __attribute__((target("no-avx,no-fma,no-f16c")))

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
  alignas(64) uint16_t bf16[256];
};

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-avx,no-fma,no-f16c"))), \
                             apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("no-avx,no-fma,no-f16c")
#endif

// Unified scale row accessor for row-major (group_stride=4) and cuBLAS 128x4
// swizzled (group_stride=512) float8_e4m3fn layouts. Defined inside the
// no-avx,no-fma,no-f16c region so its target features are a subset of scalar
// and Tier 1-3 callers alike, allowing full inlining into every caller.
struct ScaleRow {
  const uint8_t *base;
  int64_t group_stride;

  static inline ScaleRow make(const uint8_t *scale_ptr, int64_t row, int64_t nb,
                              int64_t n_col_blocks, bool is_swizzled) {
    if (!is_swizzled) {
      return ScaleRow{scale_ptr + row * nb, 4};
    }
    const int64_t offset = ((row >> 7) * n_col_blocks * 32 + (row & 31)) * 16 +
                           ((row >> 5) & 3) * 4;
    return ScaleRow{scale_ptr + offset, 512};
  }

  inline uint64_t load8(int64_t b) const {
    const uint8_t *p = base + (b >> 2) * group_stride;
    uint32_t lo = 0, hi = 0;
#if defined(__GNUC__) || defined(__clang__)
    __builtin_memcpy(&lo, p, 4);
    __builtin_memcpy(&hi, p + group_stride, 4);
#else
    std::memcpy(&lo, p, 4);
    std::memcpy(&hi, p + group_stride, 4);
#endif
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
  }

  inline uint8_t load1(int64_t b) const {
    return base[(b >> 2) * group_stride + (b & 3)];
  }
};

constexpr Fp8E4M3Lut make_fp8_e4m3_lut() {
  Fp8E4M3Lut lut{};
  constexpr uint16_t kSubBf16[8] = {
      0x0000u, 0x3B00u, 0x3B80u, 0x3BC0u, 0x3C00u, 0x3C20u, 0x3C40u, 0x3C60u,
  };
  for (int a = 0; a < 128; ++a) {
    uint16_t bf =
        (a < 8) ? kSubBf16[a]
                : ((a == 0x7F) ? 0x7FC0u
                               : static_cast<uint16_t>((a << 4) + 0x3C00u));
    (a < 64 ? lut.lo0[a] : lut.lo1[a - 64]) = static_cast<uint8_t>(bf & 0xFFu);
    (a < 64 ? lut.hi0[a] : lut.hi1[a - 64]) = static_cast<uint8_t>(bf >> 8);
    lut.bf16[a] = bf;
    lut.bf16[a | 0x80] = static_cast<uint16_t>(bf | 0x8000u);
  }
  return lut;
}

alignas(64) constexpr Fp8E4M3Lut kFp8E4M3Lut = make_fp8_e4m3_lut();

struct Epilogue {
  bool has_global_scale = false;
  float global_scale = 1.0f;
  const float *bias_ptr = nullptr;
};

struct LinearParams {
  const void *x_ptr;
  at::ScalarType x_dtype;
  const uint8_t *w_ptr;
  const uint8_t *s_ptr;
  void *out_ptr;
  at::ScalarType out_dtype;
  int64_t M, N, K;
  bool is_swizzled;
  Epilogue ep;
};

struct ScaledMmParams {
  const uint8_t *a_ptr;
  const uint8_t *as_ptr;
  const uint8_t *w_ptr;
  const uint8_t *ws_ptr;
  void *out_ptr;
  at::ScalarType out_dtype;
  int64_t M, N, K;
  bool act_swizzled;
  bool weight_swizzled;
  Epilogue ep;
};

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
  return scalar_bit_cast<float>(static_cast<uint32_t>(bits16) << 16);
}

TORCHAO_NO_AVX512_INLINE inline uint16_t scalar_f32_to_bf16_bits(float val) {
  if (val != val) {
    return uint16_t{0x7FC0u};
  }
  const uint32_t u32 = scalar_bit_cast<uint32_t>(val);
  return static_cast<uint16_t>((u32 + ((u32 >> 16) & 1u) + 0x7FFFu) >> 16);
}

TORCHAO_NO_AVX512_INLINE inline float scalar_fp16_bits_to_f32(uint16_t h) {
  const uint32_t w = static_cast<uint32_t>(h) << 16, two_w = w + w;
  const float norm = scalar_bit_cast<float>((two_w >> 4) + (0xE0u << 23)) *
                     scalar_bit_cast<float>(15u << 23);
  const float denorm =
      scalar_bit_cast<float>((two_w >> 17) | (126u << 23)) - 0.5f;
  const uint32_t mag = two_w < (1u << 27) ? scalar_bit_cast<uint32_t>(denorm)
                                          : scalar_bit_cast<uint32_t>(norm);
  return scalar_bit_cast<float>((w & 0x80000000u) | mag);
}

TORCHAO_NO_AVX512_INLINE inline uint16_t scalar_f32_to_fp16_bits(float f) {
  const uint32_t w = scalar_bit_cast<uint32_t>(f), shl1_w = w + w;
  const float base = (scalar_bit_cast<float>(w & 0x7FFFFFFFu) *
                      scalar_bit_cast<float>(239u << 23)) *
                     scalar_bit_cast<float>(17u << 23);
  const uint32_t bias = std::max(shl1_w & 0xFF000000u, 0x71000000u);
  const uint32_t bits = scalar_bit_cast<uint32_t>(
      scalar_bit_cast<float>((bias >> 1) + 0x07800000u) + base);
  const uint32_t nonsign = ((bits >> 13) & 0x00007C00u) + (bits & 0x00000FFFu);
  return static_cast<uint16_t>(((w & 0x80000000u) >> 16) |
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
  }
  const uint16_t raw = static_cast<const uint16_t *>(base)[idx];
  return (dtype == at::kBFloat16) ? scalar_bf16_bits_to_f32(raw)
                                  : scalar_fp16_bits_to_f32(raw);
}

TORCHAO_NO_AVX512_INLINE inline void
scalar_store_output_elem(void *out_ptr, at::ScalarType out_dtype, int64_t idx,
                         float val, const Epilogue &ep, int64_t n) {
  if (ep.has_global_scale) {
    val *= ep.global_scale;
  }
  if (ep.bias_ptr != nullptr) {
    val += ep.bias_ptr[n];
  }
  if (out_dtype == at::kFloat) {
    static_cast<float *>(out_ptr)[idx] = val;
  } else {
    const uint16_t bits = (out_dtype == at::kBFloat16)
                              ? scalar_f32_to_bf16_bits(val)
                              : scalar_f32_to_fp16_bits(val);
    auto *dst = static_cast<uint16_t *>(out_ptr) + idx;
#if defined(__GNUC__) || defined(__clang__)
    __builtin_memcpy(dst, &bits, sizeof(bits));
#else
    std::memcpy(dst, &bits, sizeof(bits));
#endif
  }
}

TORCHAO_NO_AVX512 void copy_to_f32_no_avx512(const void *src,
                                             at::ScalarType dtype, float *dst,
                                             int64_t N) {
  for (int64_t i = 0; i < N; ++i) {
    dst[i] = scalar_load_input_elem_f32(src, dtype, i);
  }
}

TORCHAO_NO_AVX512 void fill_k0_output(at::Tensor &output, int64_t M, int64_t N,
                                      const Epilogue &ep) {
  void *out_ptr = output.data_ptr();
  const at::ScalarType dt = output.scalar_type();
  for (int64_t m = 0; m < M; ++m) {
    for (int64_t n = 0; n < N; ++n) {
      scalar_store_output_elem(out_ptr, dt, m * N + n, 0.0f, ep, n);
    }
  }
}

TORCHAO_NO_AVX512_INLINE inline void
check_fp_dtype(at::ScalarType st, const char *op, const char *name) {
  TORCH_CHECK(st == at::kFloat || st == at::kBFloat16 || st == at::kHalf, op,
              ": ", name, " must be float32, bfloat16, or float16, got ", st);
}

TORCHAO_NO_AVX512 void check_qdata_tensor(const at::Tensor &t, const char *op,
                                          const char *name,
                                          const char *shape_hint) {
  TORCH_CHECK(t.device().is_cpu(), op, ": ", name, " must be on CPU");
  TORCH_CHECK(t.dim() == 2, op, ": ", name, " must be 2D ", shape_hint);
  TORCH_CHECK(t.is_contiguous(), op, ": ", name, " must be contiguous");
  const auto st = t.scalar_type();
  TORCH_CHECK(st == at::kByte || st == c10::ScalarType::Float4_e2m1fn_x2, op,
              ": ", name, " must be uint8 or float4_e2m1fn_x2, got ", st);
}

TORCHAO_NO_AVX512 void check_scale_tensor(const at::Tensor &scale, int64_t rows,
                                          int64_t nb, bool is_swizzled,
                                          const char *name) {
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
    const int64_t expected = ((rows + 127) / 128) * ((nb + 3) / 4) * 512;
    TORCH_CHECK(scale.numel() == expected, "nvfp4: swizzled ", name,
                " must have ", expected, " elements, got ", scale.numel());
  }
}

TORCHAO_NO_AVX512 Epilogue
extract_epilogue(const std::optional<at::Tensor> &global_scale,
                 const std::optional<at::Tensor> &bias, int64_t N,
                 std::unique_ptr<float[]> &bias_f32, const char *op,
                 const char *scale_name) {
  Epilogue ep;
  if (global_scale.has_value()) {
    const at::Tensor &gs = *global_scale;
    TORCH_CHECK(gs.device().is_cpu(), op, ": ", scale_name, " must be on CPU");
    TORCH_CHECK(gs.numel() == 1, op, ": ", scale_name,
                " must have 1 element, got ", gs.numel());
    ep.has_global_scale = true;
    ep.global_scale = gs.item<float>();
  }
  if (bias.has_value()) {
    const at::Tensor &b = *bias;
    TORCH_CHECK(b.device().is_cpu(), op, ": bias must be on CPU");
    TORCH_CHECK(b.dim() == 1 && b.size(0) == N, op,
                ": bias must be 1D with length N=", N, ", got shape ",
                b.sizes());
    auto b_contig = b.contiguous();
    check_fp_dtype(b_contig.scalar_type(), op, "bias");
    if (N > 0) {
      bias_f32.reset(new float[static_cast<size_t>(N)]);
      copy_to_f32_no_avx512(b_contig.data_ptr(), b_contig.scalar_type(),
                            bias_f32.get(), N);
      ep.bias_ptr = bias_f32.get();
    }
  }
  return ep;
}

// ============================================================================
// Portable Scalar Fallbacks (Any CPU)
// ============================================================================

TORCHAO_NO_AVX512 float linear_blocks_scalar(const void *x_ptr,
                                             at::ScalarType x_dtype,
                                             int64_t x_row_off,
                                             const uint8_t *wp, ScaleRow sr,
                                             int64_t b_start, int64_t b_end) {
  float acc = 0.0f;
  for (int64_t b = b_start; b < b_end; ++b) {
    const float sc = scalar_e4m3fn_to_f32(sr.load1(b));
    const uint8_t *wb = wp + 8 * b;
    const int64_t x_base = x_row_off + 16 * b;
    float blk = 0.0f;
    for (int j = 0; j < 8; ++j) {
      const uint8_t byte = wb[j];
      blk += kE2M1ToF32[byte & 0x0Fu] *
                 scalar_load_input_elem_f32(x_ptr, x_dtype, x_base + 2 * j) +
             kE2M1ToF32[(byte >> 4) & 0x0Fu] *
                 scalar_load_input_elem_f32(x_ptr, x_dtype, x_base + 2 * j + 1);
    }
    acc += blk * sc;
  }
  return acc;
}

TORCHAO_NO_AVX512 float scaled_mm_blocks_scalar(const uint8_t *ap, ScaleRow asr,
                                                const uint8_t *wp, ScaleRow wsr,
                                                int64_t b_start,
                                                int64_t b_end) {
  float acc = 0.0f;
  for (int64_t b = b_start; b < b_end; ++b) {
    const float sa = scalar_e4m3fn_to_f32(asr.load1(b));
    const float sw = scalar_e4m3fn_to_f32(wsr.load1(b));
    const uint8_t *ab = ap + 8 * b, *wb = wp + 8 * b;
    int32_t dot4 = 0;
    for (int j = 0; j < 8; ++j) {
      const uint8_t abyte = ab[j], wbyte = wb[j];
      dot4 += static_cast<int32_t>(kE2M1Int2[abyte & 0x0Fu]) *
                  static_cast<int32_t>(kE2M1Int2[wbyte & 0x0Fu]) +
              static_cast<int32_t>(kE2M1Int2[(abyte >> 4) & 0x0Fu]) *
                  static_cast<int32_t>(kE2M1Int2[(wbyte >> 4) & 0x0Fu]);
    }
    acc += static_cast<float>(dot4) * (0.25f * sa * sw);
  }
  return acc;
}

TORCHAO_NO_AVX512 void nvfp4_linear_scalar_range(const LinearParams &p,
                                                 int64_t begin, int64_t end) {
  const int64_t nb = p.K / kNvfp4BlockSize, n_col_blocks = (nb + 3) / 4;
  for (int64_t idx = begin; idx < end; ++idx) {
    const int64_t m = idx / p.N, n = idx % p.N;
    const ScaleRow sr =
        ScaleRow::make(p.s_ptr, n, nb, n_col_blocks, p.is_swizzled);
    const float acc = linear_blocks_scalar(p.x_ptr, p.x_dtype, m * p.K,
                                           p.w_ptr + n * (p.K / 2), sr, 0, nb);
    scalar_store_output_elem(p.out_ptr, p.out_dtype, idx, acc, p.ep, n);
  }
}

TORCHAO_NO_AVX512 void nvfp4_linear_scalar_impl(const LinearParams &p) {
  at::parallel_for(0, p.M * p.N, 64, [&p](int64_t begin, int64_t end) {
    nvfp4_linear_scalar_range(p, begin, end);
  });
}

TORCHAO_NO_AVX512 void nvfp4_scaled_mm_scalar_range(const ScaledMmParams &p,
                                                    int64_t begin,
                                                    int64_t end) {
  const int64_t nb = p.K / kNvfp4BlockSize, stride = p.K / 2,
                n_col_blocks = (nb + 3) / 4;
  for (int64_t idx = begin; idx < end; ++idx) {
    const int64_t m = idx / p.N, n = idx % p.N;
    const ScaleRow asr =
        ScaleRow::make(p.as_ptr, m, nb, n_col_blocks, p.act_swizzled);
    const ScaleRow wsr =
        ScaleRow::make(p.ws_ptr, n, nb, n_col_blocks, p.weight_swizzled);
    const float acc = scaled_mm_blocks_scalar(p.a_ptr + m * stride, asr,
                                              p.w_ptr + n * stride, wsr, 0, nb);
    scalar_store_output_elem(p.out_ptr, p.out_dtype, idx, acc, p.ep, n);
  }
}

TORCHAO_NO_AVX512 void nvfp4_scaled_mm_scalar_impl(const ScaledMmParams &p) {
  at::parallel_for(0, p.M * p.N, 64, [&p](int64_t begin, int64_t end) {
    nvfp4_scaled_mm_scalar_range(p, begin, end);
  });
}

// ============================================================================
// x86 AVX-512 Kernels (3 Target-Isolated Tiers: Base / VNNI+VBMI / BF16+VBMI)
// ============================================================================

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

constexpr size_t kMaxTlsWorkspaceBytes = 2u * 1024u * 1024u;

enum : int {
  kSlotLinearAct = 0,
  kSlotScaledActQ = 1,
  kSlotScaledNegBias = 2,
  kSlotScaledActScale = 3,
};

struct ThreadLocalAlignedBuf {
  void *ptr = nullptr;
  size_t cap = 0;

  TORCHAO_NO_AVX512_INLINE ~ThreadLocalAlignedBuf() { std::free(ptr); }

  TORCHAO_NO_AVX512_INLINE void *acquire(size_t bytes) {
    if (bytes > cap) {
      void *raw = nullptr;
      TORCH_CHECK(posix_memalign(&raw, 64, bytes) == 0,
                  "nvfp4_cpu: failed to allocate aligned workspace");
      std::free(ptr);
      ptr = raw;
      cap = bytes;
    }
    return ptr;
  }
};

template <typename T, size_t StackN, int Slot> struct AlignedWorkspace {
  alignas(64) T stack[StackN];
  void *heap_raw = nullptr;
  T *data = nullptr;

  TORCHAO_NO_AVX512_INLINE explicit AlignedWorkspace(size_t count) {
    if (count <= StackN) {
      data = stack;
      return;
    }
    const size_t bytes = (count * sizeof(T) + 63u) & ~size_t(63u);
    if (bytes <= kMaxTlsWorkspaceBytes) {
      thread_local ThreadLocalAlignedBuf tls;
      data = static_cast<T *>(tls.acquire(bytes));
      return;
    }
    TORCH_CHECK(posix_memalign(&heap_raw, 64, bytes) == 0,
                "nvfp4_cpu: failed to allocate aligned workspace");
    data = static_cast<T *>(heap_raw);
  }

  TORCHAO_NO_AVX512_INLINE ~AlignedWorkspace() { std::free(heap_raw); }
  AlignedWorkspace(const AlignedWorkspace &) = delete;
  AlignedWorkspace &operator=(const AlignedWorkspace &) = delete;
};

struct PackedActView {
  int8_t *q_eo;
  int32_t *neg_bias;
  float *d_a;
  int64_t q_stride, s_stride;
};

enum class LinearSimdMode { kF32Base, kF32Vbmi, kBf16Vbmi };

TORCHAO_NO_AVX512_INLINE inline bool cpu_has_avx512bw() {
#if defined(__GNUC__) || defined(__clang__)
  static const bool s =
      __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
      __builtin_cpu_supports("avx512vl") &&
      __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("fma") &&
      __builtin_cpu_supports("f16c");
  return s;
#else
  return true;
#endif
}

TORCHAO_NO_AVX512_INLINE inline bool cpu_has_avx512_vnni_vbmi() {
#if defined(__GNUC__) || defined(__clang__)
  static const bool s = __builtin_cpu_supports("avx512vnni") &&
                        __builtin_cpu_supports("avx512vbmi");
  return s;
#else
  return false;
#endif
}

TORCHAO_NO_AVX512_INLINE inline bool cpu_has_avx512bf16() {
#if defined(TORCHAO_NVFP4_ENABLE_AVX512_BF16) &&                               \
    (defined(__GNUC__) || defined(__clang__))
  static const bool s = __builtin_cpu_supports("avx512bf16");
  return s;
#else
  return false;
#endif
}

// ----------------------------------------------------------------------------
// Tier 1: Skylake-X Baseline AVX-512 (F + BW + VL + DQ + FMA + F16C)
// ----------------------------------------------------------------------------

// Note on Clang -march=native: Clang's <avx512fintrin.h> stamps all
// always_inline _mm512_* intrinsics with the full command-line feature set, so
// Clang rejects negative no-avx512* attributes on functions calling _mm512_*.
// Because Tiers 1-2 use explicit baseline/VNNI+VBMI intrinsics and output
// stores live in no-avx,no-fma,no-f16c, objdump -d confirms 0 sub-ISA leaks on
// Clang too.
#if defined(__clang__)
#pragma clang attribute pop
#pragma clang attribute push(                                                  \
    __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,fma,f16c"))),    \
    apply_to = function)
#elif defined(__GNUC__)
#pragma GCC pop_options
#pragma GCC push_options
#pragma GCC target(                                                            \
    "avx512f,avx512bw,avx512vl,avx512dq,fma,f16c,no-avx512vnni,no-avx512vbmi,no-avx512vbmi2,no-avx512bf16,no-avx512bitalg,no-avx512vpopcntdq,no-avx512ifma")
#endif

inline __m512i load512(const void *p) {
  return _mm512_load_si512(reinterpret_cast<const __m512i *>(p));
}
inline __m512i loadu512(const void *p) {
  return _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p));
}
inline void store512(void *p, __m512i v) {
  _mm512_store_si512(reinterpret_cast<__m512i *>(p), v);
}
inline __m512i broadcast_lut16(const void *p) {
  return _mm512_broadcast_i32x4(
      _mm_load_si128(reinterpret_cast<const __m128i *>(p)));
}
inline __m512 bf16_lo_f32(__m512i zero_i, __m512i bf) {
  return _mm512_castsi512_ps(_mm512_unpacklo_epi16(zero_i, bf));
}
inline __m512 bf16_hi_f32(__m512i zero_i, __m512i bf) {
  return _mm512_castsi512_ps(_mm512_unpackhi_epi16(zero_i, bf));
}
inline void prefetch_even_rows(const uint8_t *const wp[8], int64_t off,
                               int64_t stride) {
  if (off < stride) {
    for (int r = 0; r < 8; r += 2) {
      _mm_prefetch(reinterpret_cast<const char *>(wp[r] + off), _MM_HINT_T0);
    }
  }
}

inline void unpack_e2m1_bf16_eo(const uint8_t *wp, __m512i mask0f,
                                __m512i lut_lo, __m512i lut_hi, __m512i &ev_a,
                                __m512i &ev_b, __m512i &od_a, __m512i &od_b) {
  __m512i raw = loadu512(wp);
  __m512i lo = _mm512_and_si512(raw, mask0f);
  __m512i hi = _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask0f);
  __m512i ev_lo = _mm512_shuffle_epi8(lut_lo, lo);
  __m512i ev_hi = _mm512_shuffle_epi8(lut_hi, lo);
  ev_a = _mm512_unpacklo_epi8(ev_lo, ev_hi);
  ev_b = _mm512_unpackhi_epi8(ev_lo, ev_hi);
  __m512i od_lo = _mm512_shuffle_epi8(lut_lo, hi);
  __m512i od_hi = _mm512_shuffle_epi8(lut_hi, hi);
  od_a = _mm512_unpacklo_epi8(od_lo, od_hi);
  od_b = _mm512_unpackhi_epi8(od_lo, od_hi);
}

inline void unpack128_nvfp4_eo(const uint8_t *wp, __m512i lut, __m512i mask0f,
                               __m512i &c_even, __m512i &c_odd) {
  __m512i raw = loadu512(wp);
  c_even = _mm512_shuffle_epi8(lut, _mm512_and_si512(raw, mask0f));
  c_odd = _mm512_shuffle_epi8(
      lut, _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask0f));
}

inline __m512i dpbusd_epi32_base(__m512i acc, __m512i a_u8, __m512i b_s8) {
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

inline __m256 decode_e4m3_1row_f8_base(uint64_t u0) {
  __m128i bf8 =
      _mm_setr_epi16(static_cast<short>(kFp8E4M3Lut.bf16[(u0 >> 0) & 0xFFu]),
                     static_cast<short>(kFp8E4M3Lut.bf16[(u0 >> 8) & 0xFFu]),
                     static_cast<short>(kFp8E4M3Lut.bf16[(u0 >> 16) & 0xFFu]),
                     static_cast<short>(kFp8E4M3Lut.bf16[(u0 >> 24) & 0xFFu]),
                     static_cast<short>(kFp8E4M3Lut.bf16[(u0 >> 32) & 0xFFu]),
                     static_cast<short>(kFp8E4M3Lut.bf16[(u0 >> 40) & 0xFFu]),
                     static_cast<short>(kFp8E4M3Lut.bf16[(u0 >> 48) & 0xFFu]),
                     static_cast<short>(kFp8E4M3Lut.bf16[(u0 >> 56) & 0xFFu]));
  return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bf8), 16));
}

inline void load_16_as_f32(const void *src, at::ScalarType dtype,
                           int64_t offset, float tmp[16]) {
  const auto *p = static_cast<const uint16_t *>(src) + offset;
  __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p));
  __m512 f = (dtype == at::kBFloat16) ? _mm512_castsi512_ps(_mm512_slli_epi32(
                                            _mm512_cvtepu16_epi32(raw), 16))
                                      : _mm512_cvtph_ps(raw);
  _mm512_storeu_ps(tmp, f);
}

// Pre-permute activation rows into exact FP32 EO super-blocks (128 floats).
TORCHAO_NOINLINE void
prepermute_act_f32_range(const void *src, at::ScalarType dtype, float *dst,
                         int64_t m_blk, int64_t mb, int64_t me, int64_t K,
                         int64_t nb_main, int64_t x_eo_stride) {
  alignas(64) float tmp[16];
  for (int64_t m = mb; m < me; ++m) {
    float *row_dst = dst + m * x_eo_stride;
    const int64_t row_offset = (m_blk + m) * K;
    for (int64_t b = 0; b < nb_main; b += 8) {
      float *sb_dst = row_dst + b * 16;
      for (int lane = 0; lane < 4; ++lane) {
        for (int p = 0; p < 2; ++p) {
          const int64_t off = row_offset + (b + 2 * lane + p) * 16;
          const float *blk = (dtype == at::kFloat)
                                 ? static_cast<const float *>(src) + off
                                 : (load_16_as_f32(src, dtype, off, tmp), tmp);
          __m128 q0 = _mm_loadu_ps(blk + 0), q1 = _mm_loadu_ps(blk + 4);
          __m128 q2 = _mm_loadu_ps(blk + 8), q3 = _mm_loadu_ps(blk + 12);
          const int base = p * 64 + lane * 4;
          _mm_store_ps(sb_dst + base + 0,
                       _mm_shuffle_ps(q0, q1, _MM_SHUFFLE(2, 0, 2, 0)));
          _mm_store_ps(sb_dst + base + 16,
                       _mm_shuffle_ps(q2, q3, _MM_SHUFFLE(2, 0, 2, 0)));
          _mm_store_ps(sb_dst + base + 32,
                       _mm_shuffle_ps(q0, q1, _MM_SHUFFLE(3, 1, 3, 1)));
          _mm_store_ps(sb_dst + base + 48,
                       _mm_shuffle_ps(q2, q3, _MM_SHUFFLE(3, 1, 3, 1)));
        }
      }
    }
  }
}

template <int MT>
inline void linear_f32_1row_mt_step(const float *x_eo_base, int64_t x_eo_stride,
                                    int64_t x_off, __m512i ev_a, __m512i ev_b,
                                    __m512i od_a, __m512i od_b, __m512 f8,
                                    __m512 acc[MT]) {
  __m512 sc_a = _mm512_permutexvar_ps(load512(kIdxScaleA), f8);
  __m512 sc_b = _mm512_permutexvar_ps(load512(kIdxScaleB), f8);
  const __m512i zero_i = _mm512_setzero_si512();
  // Split Pass A (blocks 0,2,4,6) and Pass B (1,3,5,7): peak ZMMs <= 26.
  auto run_pass = [&](__m512i bf_ev, __m512i bf_od, __m512 sc, int64_t off) {
    __m512 w_ev_lo = bf16_lo_f32(zero_i, bf_ev);
    __m512 w_ev_hi = bf16_hi_f32(zero_i, bf_ev);
    __m512 w_od_lo = bf16_lo_f32(zero_i, bf_od);
    __m512 w_od_hi = bf16_hi_f32(zero_i, bf_od);
    c10::ForcedUnroll<MT>{}([&](auto t_idx) {
      constexpr int t = decltype(t_idx)::value;
      const float *xb = x_eo_base + t * x_eo_stride + x_off + off;
      __m512 dot = _mm512_mul_ps(w_ev_lo, _mm512_load_ps(xb + 0));
      dot = _mm512_fmadd_ps(w_ev_hi, _mm512_load_ps(xb + 16), dot);
      dot = _mm512_fmadd_ps(w_od_lo, _mm512_load_ps(xb + 32), dot);
      dot = _mm512_fmadd_ps(w_od_hi, _mm512_load_ps(xb + 48), dot);
      acc[t] = _mm512_fmadd_ps(dot, sc, acc[t]);
    });
  };
  run_pass(ev_a, od_a, sc_a, 0);
  run_pass(ev_b, od_b, sc_b, 64);
}

template <int MT>
TORCHAO_NOINLINE void
nvfp4_linear_1row_mt_f32_base(const LinearParams &p, const float *x_eo_base,
                              int64_t x_eo_stride, int64_t m_start, int64_t row,
                              float out[MT]) {
  const int64_t nb = p.K / kNvfp4BlockSize, nb_main = nb & ~int64_t(7);
  const uint8_t *wp = p.w_ptr + row * (p.K / 2);
  const ScaleRow sr =
      ScaleRow::make(p.s_ptr, row, nb, (nb + 3) / 4, p.is_swizzled);
  const __m512i mask0f = _mm512_set1_epi8(0x0F);
  const __m512i lut_lo = broadcast_lut16(kE2M1Bf16Lo);
  const __m512i lut_hi = broadcast_lut16(kE2M1Bf16Hi);

  __m512 acc[MT];
  c10::ForcedUnroll<MT>{}([&](auto t) { acc[t] = _mm512_setzero_ps(); });
  for (int64_t b = 0; b < nb_main; b += 8) {
    __m512i ev_a, ev_b, od_a, od_b;
    unpack_e2m1_bf16_eo(wp + 8 * b, mask0f, lut_lo, lut_hi, ev_a, ev_b, od_a,
                        od_b);
    __m512 f8 = _mm512_castps256_ps512(decode_e4m3_1row_f8_base(sr.load8(b)));
    linear_f32_1row_mt_step<MT>(x_eo_base, x_eo_stride, b * 16, ev_a, ev_b,
                                od_a, od_b, f8, acc);
  }
  c10::ForcedUnroll<MT>{}(
      [&](auto t) { out[t] = _mm512_reduce_add_ps(acc[t]); });
  if (nb_main < nb) {
    for (int t = 0; t < MT; ++t) {
      out[t] += linear_blocks_scalar(p.x_ptr, p.x_dtype, (m_start + t) * p.K,
                                     wp, sr, nb_main, nb);
    }
  }
}

TORCHAO_NOINLINE void
unpack_act_nvfp4_range_base(const ScaledMmParams &p, const PackedActView &act,
                            int64_t m_blk, int64_t mb, int64_t me, int64_t nb,
                            int64_t nb_main, int64_t n_col_blocks) {
  const int64_t stride = p.K / 2;
  const __m512i lut_s8 = broadcast_lut16(kE2M1Int2);
  const __m512i mask0f = _mm512_set1_epi8(0x0F), c12 = _mm512_set1_epi8(12);
  const __m512i zero = _mm512_setzero_si512(),
                idx_dup16 = load512(kIdxScaleDup16);
  const __m256 v_quarter = _mm256_set1_ps(0.25f);
  for (int64_t m = mb; m < me; ++m) {
    const uint8_t *a_row = p.a_ptr + (m_blk + m) * stride;
    const ScaleRow asr =
        ScaleRow::make(p.as_ptr, m_blk + m, nb, n_col_blocks, p.act_swizzled);
    int8_t *q_eo = act.q_eo + m * act.q_stride;
    int32_t *neg_bias = act.neg_bias + m * act.s_stride;
    float *d_a16 = act.d_a + m * act.s_stride;
    for (int64_t b = 0; b < nb_main; b += 8) {
      __m512i q_even, q_odd;
      unpack128_nvfp4_eo(a_row + 8 * b, lut_s8, mask0f, q_even, q_odd);
      store512(q_eo + 16 * b, q_even);
      store512(q_eo + 16 * b + 64, q_odd);
      __m512i pos =
          dpbusd_epi32_base(dpbusd_epi32_base(zero, c12, q_even), c12, q_odd);
      store512(neg_bias + 2 * b, _mm512_sub_epi32(zero, pos));
      __m256 sa8 =
          _mm256_mul_ps(decode_e4m3_1row_f8_base(asr.load8(b)), v_quarter);
      _mm512_store_ps(
          d_a16 + 2 * b,
          _mm512_permutexvar_ps(idx_dup16, _mm512_castps256_ps512(sa8)));
    }
  }
}

template <int MT>
TORCHAO_NOINLINE void
nvfp4_scaled_mm_1row_mt_base(const ScaledMmParams &p, const PackedActView &act,
                             int64_t m_off, int64_t m_start, int64_t n_row,
                             float out[MT]) {
  const int64_t nb = p.K / kNvfp4BlockSize, nb_main = nb & ~int64_t(7);
  const int64_t w_stride = p.K / 2, n_col_blocks = (nb + 3) / 4;
  const uint8_t *wp = p.w_ptr + n_row * w_stride;
  const ScaleRow wsr =
      ScaleRow::make(p.ws_ptr, n_row, nb, n_col_blocks, p.weight_swizzled);
  const __m512i lut_u8 = broadcast_lut16(kE2M1Bias12);
  const __m512i mask0f = _mm512_set1_epi8(0x0F);

  __m512 acc[MT];
  c10::ForcedUnroll<MT>{}([&](auto t) { acc[t] = _mm512_setzero_ps(); });
  for (int64_t b = 0; b < nb_main; b += 8) {
    __m512i ce, co;
    unpack128_nvfp4_eo(wp + 8 * b, lut_u8, mask0f, ce, co);
    __m512 ws16 = _mm512_permutexvar_ps(
        load512(kIdxScaleDup16),
        _mm512_castps256_ps512(decode_e4m3_1row_f8_base(wsr.load8(b))));
    c10::ForcedUnroll<MT>{}([&](auto t_idx) {
      constexpr int t = decltype(t_idx)::value;
      const int8_t *qa = act.q_eo + (m_off + t) * act.q_stride + 16 * b;
      const int64_t s_off = (m_off + t) * act.s_stride + 2 * b;
      __m512i r = dpbusd_epi32_base(
          dpbusd_epi32_base(load512(act.neg_bias + s_off), ce, load512(qa)), co,
          load512(qa + 64));
      acc[t] = _mm512_fmadd_ps(
          _mm512_cvtepi32_ps(r),
          _mm512_mul_ps(ws16, _mm512_load_ps(act.d_a + s_off)), acc[t]);
    });
  }
  c10::ForcedUnroll<MT>{}(
      [&](auto t) { out[t] = _mm512_reduce_add_ps(acc[t]); });
  if (nb_main < nb) {
    for (int t = 0; t < MT; ++t) {
      const ScaleRow asr = ScaleRow::make(p.as_ptr, m_start + t, nb,
                                          n_col_blocks, p.act_swizzled);
      out[t] += scaled_mm_blocks_scalar(p.a_ptr + (m_start + t) * w_stride, asr,
                                        wp, wsr, nb_main, nb);
    }
  }
}

// ----------------------------------------------------------------------------
// Tier 2: Ice Lake+ AVX-512 VNNI + VBMI
// ----------------------------------------------------------------------------

#if defined(__clang__)
#pragma clang attribute pop
#pragma clang attribute push(                                                   \
    __attribute__((target(                                                      \
        "avx512f,avx512bw,avx512vl,avx512dq,fma,f16c,avx512vnni,avx512vbmi"))), \
    apply_to = function)
#elif defined(__GNUC__)
#pragma GCC pop_options
#pragma GCC push_options
#pragma GCC target(                                                            \
    "avx512f,avx512bw,avx512vl,avx512dq,fma,f16c,avx512vnni,avx512vbmi,no-avx512vbmi2,no-avx512bf16,no-avx512bitalg,no-avx512vpopcntdq,no-avx512ifma")
#endif

struct Fp8VbmiRegs {
  __m512i lo0, lo1, hi0, hi1;
};

inline Fp8VbmiRegs load_fp8_vbmi_regs() {
  return {load512(kFp8E4M3Lut.lo0), load512(kFp8E4M3Lut.lo1),
          load512(kFp8E4M3Lut.hi0), load512(kFp8E4M3Lut.hi1)};
}

inline void decode_e4m3_vbmi_lohi(__m512i s64, const Fp8VbmiRegs &vbmi,
                                  __m512i &lo, __m512i &hi) {
  lo = _mm512_permutex2var_epi8(vbmi.lo0, s64, vbmi.lo1);
  __m512i hi_m = _mm512_permutex2var_epi8(vbmi.hi0, s64, vbmi.hi1);
  hi = _mm512_ternarylogic_epi32(
      hi_m, s64, _mm512_set1_epi32(static_cast<int>(0x80808080u)), 0xF8);
}

inline void decode_e4m3_8row_bf16_vbmi(const ScaleRow sr[8], int64_t b,
                                       const Fp8VbmiRegs &vbmi,
                                       __m512i perm_s64, __m512i &bf_0123,
                                       __m512i &bf_4567) {
  __m512i raw = _mm512_setr_epi64(static_cast<int64_t>(sr[0].load8(b)),
                                  static_cast<int64_t>(sr[1].load8(b)),
                                  static_cast<int64_t>(sr[2].load8(b)),
                                  static_cast<int64_t>(sr[3].load8(b)),
                                  static_cast<int64_t>(sr[4].load8(b)),
                                  static_cast<int64_t>(sr[5].load8(b)),
                                  static_cast<int64_t>(sr[6].load8(b)),
                                  static_cast<int64_t>(sr[7].load8(b)));
  __m512i s64 = _mm512_permutexvar_epi16(perm_s64, raw);
  __m512i lo64, hi64;
  decode_e4m3_vbmi_lohi(s64, vbmi, lo64, hi64);
  bf_0123 = _mm512_unpacklo_epi8(lo64, hi64);
  bf_4567 = _mm512_unpackhi_epi8(lo64, hi64);
}

inline __m256 decode_e4m3_1row_f8_vbmi(uint64_t u0) {
  __m512i s64 =
      _mm512_zextsi128_si512(_mm_cvtsi64_si128(static_cast<int64_t>(u0)));
  __m512i lo, hi;
  decode_e4m3_vbmi_lohi(s64, load_fp8_vbmi_regs(), lo, hi);
  __m128i bf8 =
      _mm_unpacklo_epi8(_mm512_castsi512_si128(lo), _mm512_castsi512_si128(hi));
  return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bf8), 16));
}

TORCHAO_NOINLINE void nvfp4_linear_8row_mt1_f32_vbmi(const LinearParams &p,
                                                     const float *x_eo,
                                                     int64_t m_row, int64_t n0,
                                                     float out8[8]) {
  const int64_t nb = p.K / kNvfp4BlockSize, nb_main = nb & ~int64_t(7);
  const int64_t w_stride = p.K / 2, n_col_blocks = (nb + 3) / 4;
  const __m512i mask0f = _mm512_set1_epi8(0x0F);
  const __m512i lut_lo = broadcast_lut16(kE2M1Bf16Lo);
  const __m512i lut_hi = broadcast_lut16(kE2M1Bf16Hi);
  const __m512i perm_s64 = load512(kPermScale8Row);
  const Fp8VbmiRegs vbmi = load_fp8_vbmi_regs();

  const uint8_t *wp[8];
  ScaleRow sr[8];
  __m512 acc[8];
  c10::ForcedUnroll<8>{}([&](auto r) {
    wp[r] = p.w_ptr + (n0 + r) * w_stride;
    sr[r] = ScaleRow::make(p.s_ptr, n0 + r, nb, n_col_blocks, p.is_swizzled);
    acc[r] = _mm512_setzero_ps();
  });

  for (int64_t b = 0; b < nb_main; b += 8) {
    prefetch_even_rows(wp, 8 * b + 256, w_stride);
    const float *xb = x_eo + b * 16;
    __m512i bf_0123, bf_4567;
    decode_e4m3_8row_bf16_vbmi(sr, b, vbmi, perm_s64, bf_0123, bf_4567);
    const __m512i zero_i = _mm512_setzero_si512();
    auto dot_f32 = [&](__m512i ev, __m512i od, int64_t o_ev, int64_t o_od) {
      __m512 d =
          _mm512_mul_ps(bf16_lo_f32(zero_i, ev), _mm512_load_ps(xb + o_ev));
      d = _mm512_fmadd_ps(bf16_hi_f32(zero_i, ev),
                          _mm512_load_ps(xb + o_ev + 16), d);
      d = _mm512_fmadd_ps(bf16_lo_f32(zero_i, od), _mm512_load_ps(xb + o_od),
                          d);
      return _mm512_fmadd_ps(bf16_hi_f32(zero_i, od),
                             _mm512_load_ps(xb + o_od + 16), d);
    };
    auto step_row = [&](auto r_tag, __m512 sc_a, __m512 sc_b) {
      constexpr int r = decltype(r_tag)::value;
      __m512i ev_a, ev_b, od_a, od_b;
      unpack_e2m1_bf16_eo(wp[r] + 8 * b, mask0f, lut_lo, lut_hi, ev_a, ev_b,
                          od_a, od_b);
      acc[r] = _mm512_fmadd_ps(dot_f32(ev_a, od_a, 0, 32), sc_a, acc[r]);
      acc[r] = _mm512_fmadd_ps(dot_f32(ev_b, od_b, 64, 96), sc_b, acc[r]);
    };
    auto step_pair = [&](auto r_tag, __m512 f) {
      constexpr int r = decltype(r_tag)::value;
      step_row(std::integral_constant<int, r>{}, _mm512_permute_ps(f, 0x00),
               _mm512_permute_ps(f, 0x55));
      step_row(std::integral_constant<int, r + 1>{}, _mm512_permute_ps(f, 0xAA),
               _mm512_permute_ps(f, 0xFF));
    };
    step_pair(std::integral_constant<int, 0>{}, bf16_lo_f32(zero_i, bf_0123));
    step_pair(std::integral_constant<int, 2>{}, bf16_hi_f32(zero_i, bf_0123));
    step_pair(std::integral_constant<int, 4>{}, bf16_lo_f32(zero_i, bf_4567));
    step_pair(std::integral_constant<int, 6>{}, bf16_hi_f32(zero_i, bf_4567));
  }

  c10::ForcedUnroll<8>{}(
      [&](auto r) { out8[r] = _mm512_reduce_add_ps(acc[r]); });
  if (nb_main < nb) {
    for (int r = 0; r < 8; ++r) {
      out8[r] += linear_blocks_scalar(p.x_ptr, p.x_dtype, m_row * p.K, wp[r],
                                      sr[r], nb_main, nb);
    }
  }
}

TORCHAO_NOINLINE void unpack_act_nvfp4_range_vnni_vbmi(
    const ScaledMmParams &p, const PackedActView &act, int64_t m_blk,
    int64_t mb, int64_t me, int64_t nb, int64_t nb_main, int64_t n_col_blocks) {
  const int64_t stride = p.K / 2;
  const __m512i lut_s8 = broadcast_lut16(kE2M1Int2);
  const __m512i mask0f = _mm512_set1_epi8(0x0F), c12 = _mm512_set1_epi8(12);
  const __m512i zero = _mm512_setzero_si512(),
                idx_dup16 = load512(kIdxScaleDup16);
  const __m256 v_quarter = _mm256_set1_ps(0.25f);
  for (int64_t m = mb; m < me; ++m) {
    const uint8_t *a_row = p.a_ptr + (m_blk + m) * stride;
    const ScaleRow asr =
        ScaleRow::make(p.as_ptr, m_blk + m, nb, n_col_blocks, p.act_swizzled);
    int8_t *q_eo = act.q_eo + m * act.q_stride;
    int32_t *neg_bias = act.neg_bias + m * act.s_stride;
    float *d_a16 = act.d_a + m * act.s_stride;
    for (int64_t b = 0; b < nb_main; b += 8) {
      __m512i q_even, q_odd;
      unpack128_nvfp4_eo(a_row + 8 * b, lut_s8, mask0f, q_even, q_odd);
      store512(q_eo + 16 * b, q_even);
      store512(q_eo + 16 * b + 64, q_odd);
      __m512i pos = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, c12, q_even),
                                        c12, q_odd);
      store512(neg_bias + 2 * b, _mm512_sub_epi32(zero, pos));
      __m256 sa8 =
          _mm256_mul_ps(decode_e4m3_1row_f8_vbmi(asr.load8(b)), v_quarter);
      _mm512_store_ps(
          d_a16 + 2 * b,
          _mm512_permutexvar_ps(idx_dup16, _mm512_castps256_ps512(sa8)));
    }
  }
}

inline void scaled_mm_pair_vnni(const uint8_t *wp0, const uint8_t *wp1,
                                __m512i lut_u8, __m512i mask0f, __m512i nb16,
                                __m512i q_even, __m512i q_odd, __m512 sc16,
                                __m512 &acc0, __m512 &acc1) {
  __m512i ce_a, co_a, ce_b, co_b;
  unpack128_nvfp4_eo(wp0, lut_u8, mask0f, ce_a, co_a);
  unpack128_nvfp4_eo(wp1, lut_u8, mask0f, ce_b, co_b);
  __m512i ra =
      _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb16, ce_a, q_even), co_a, q_odd);
  acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ra), _mm512_permute_ps(sc16, 0x50),
                         acc0);
  __m512i rb =
      _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb16, ce_b, q_even), co_b, q_odd);
  acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(rb), _mm512_permute_ps(sc16, 0xFA),
                         acc1);
}

TORCHAO_NOINLINE void
nvfp4_scaled_mm_8row_mt1_vnni_vbmi(const ScaledMmParams &p,
                                   const PackedActView &act, int64_t m_row,
                                   int64_t n0, float out8[8]) {
  const int64_t nb = p.K / kNvfp4BlockSize, nb_main = nb & ~int64_t(7);
  const int64_t w_stride = p.K / 2, n_col_blocks = (nb + 3) / 4;
  const __m512i lut_u8 = broadcast_lut16(kE2M1Bias12);
  const __m512i mask0f = _mm512_set1_epi8(0x0F);
  const __m512i perm_s64 = load512(kPermScale8Row);
  const Fp8VbmiRegs vbmi = load_fp8_vbmi_regs();

  const uint8_t *wp[8];
  ScaleRow wsr[8];
  for (int r = 0; r < 8; ++r) {
    wp[r] = p.w_ptr + (n0 + r) * w_stride;
    wsr[r] =
        ScaleRow::make(p.ws_ptr, n0 + r, nb, n_col_blocks, p.weight_swizzled);
  }
  __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps(),
         acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps(),
         acc4 = _mm512_setzero_ps(), acc5 = _mm512_setzero_ps(),
         acc6 = _mm512_setzero_ps(), acc7 = _mm512_setzero_ps();

  for (int64_t b = 0; b < nb_main; b += 8) {
    prefetch_even_rows(wp, 8 * b + 256, w_stride);
    __m512i q_even = load512(act.q_eo + 16 * b);
    __m512i q_odd = load512(act.q_eo + 16 * b + 64);
    __m512i nb16 = load512(act.neg_bias + 2 * b);
    __m512 da_pair = _mm512_permute_ps(_mm512_load_ps(act.d_a + 2 * b), 0x88);
    __m512i bf_0123, bf_4567;
    decode_e4m3_8row_bf16_vbmi(wsr, b, vbmi, perm_s64, bf_0123, bf_4567);
    const __m512i zero_i = _mm512_setzero_si512();
    scaled_mm_pair_vnni(
        wp[0] + 8 * b, wp[1] + 8 * b, lut_u8, mask0f, nb16, q_even, q_odd,
        _mm512_mul_ps(bf16_lo_f32(zero_i, bf_0123), da_pair), acc0, acc1);
    scaled_mm_pair_vnni(
        wp[2] + 8 * b, wp[3] + 8 * b, lut_u8, mask0f, nb16, q_even, q_odd,
        _mm512_mul_ps(bf16_hi_f32(zero_i, bf_0123), da_pair), acc2, acc3);
    scaled_mm_pair_vnni(
        wp[4] + 8 * b, wp[5] + 8 * b, lut_u8, mask0f, nb16, q_even, q_odd,
        _mm512_mul_ps(bf16_lo_f32(zero_i, bf_4567), da_pair), acc4, acc5);
    scaled_mm_pair_vnni(
        wp[6] + 8 * b, wp[7] + 8 * b, lut_u8, mask0f, nb16, q_even, q_odd,
        _mm512_mul_ps(bf16_hi_f32(zero_i, bf_4567), da_pair), acc6, acc7);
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
    const uint8_t *a_raw = p.a_ptr + m_row * w_stride;
    const ScaleRow asr =
        ScaleRow::make(p.as_ptr, m_row, nb, n_col_blocks, p.act_swizzled);
    for (int r = 0; r < 8; ++r) {
      out8[r] +=
          scaled_mm_blocks_scalar(a_raw, asr, wp[r], wsr[r], nb_main, nb);
    }
  }
}

inline void scaled_mm_1row_step_vnni(const PackedActView &act, int64_t m_idx,
                                     int64_t b, __m512i ce, __m512i co,
                                     __m512 ws16, __m512 &acc) {
  const int8_t *qa = act.q_eo + m_idx * act.q_stride + 16 * b;
  const int64_t s_off = m_idx * act.s_stride + 2 * b;
  __m512i r = _mm512_dpbusd_epi32(
      _mm512_dpbusd_epi32(load512(act.neg_bias + s_off), ce, load512(qa)), co,
      load512(qa + 64));
  acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(r),
                        _mm512_mul_ps(ws16, _mm512_load_ps(act.d_a + s_off)),
                        acc);
}

template <int MT>
TORCHAO_NOINLINE void nvfp4_scaled_mm_1row_mt_vnni_vbmi(
    const ScaledMmParams &p, const PackedActView &act, int64_t m_off,
    int64_t m_start, int64_t n_row, float out[MT]) {
  const int64_t nb = p.K / kNvfp4BlockSize, nb_main = nb & ~int64_t(7);
  const int64_t w_stride = p.K / 2, n_col_blocks = (nb + 3) / 4;
  const uint8_t *wp = p.w_ptr + n_row * w_stride;
  const ScaleRow wsr =
      ScaleRow::make(p.ws_ptr, n_row, nb, n_col_blocks, p.weight_swizzled);
  const __m512i lut_u8 = broadcast_lut16(kE2M1Bias12);
  const __m512i mask0f = _mm512_set1_epi8(0x0F);

  __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps(),
         acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps(),
         acc4 = _mm512_setzero_ps(), acc5 = _mm512_setzero_ps(),
         acc6 = _mm512_setzero_ps(), acc7 = _mm512_setzero_ps();
  for (int64_t b = 0; b < nb_main; b += 8) {
    __m512i ce, co;
    unpack128_nvfp4_eo(wp + 8 * b, lut_u8, mask0f, ce, co);
    __m512 ws16 = _mm512_permutexvar_ps(
        load512(kIdxScaleDup16),
        _mm512_castps256_ps512(decode_e4m3_1row_f8_vbmi(wsr.load8(b))));
    scaled_mm_1row_step_vnni(act, m_off + 0, b, ce, co, ws16, acc0);
    if constexpr (MT >= 2) {
      scaled_mm_1row_step_vnni(act, m_off + 1, b, ce, co, ws16, acc1);
    }
    if constexpr (MT >= 4) {
      scaled_mm_1row_step_vnni(act, m_off + 2, b, ce, co, ws16, acc2);
      scaled_mm_1row_step_vnni(act, m_off + 3, b, ce, co, ws16, acc3);
    }
    if constexpr (MT >= 8) {
      scaled_mm_1row_step_vnni(act, m_off + 4, b, ce, co, ws16, acc4);
      scaled_mm_1row_step_vnni(act, m_off + 5, b, ce, co, ws16, acc5);
      scaled_mm_1row_step_vnni(act, m_off + 6, b, ce, co, ws16, acc6);
      scaled_mm_1row_step_vnni(act, m_off + 7, b, ce, co, ws16, acc7);
    }
  }
  out[0] = _mm512_reduce_add_ps(acc0);
  if constexpr (MT >= 2) {
    out[1] = _mm512_reduce_add_ps(acc1);
  }
  if constexpr (MT >= 4) {
    out[2] = _mm512_reduce_add_ps(acc2);
    out[3] = _mm512_reduce_add_ps(acc3);
  }
  if constexpr (MT >= 8) {
    out[4] = _mm512_reduce_add_ps(acc4);
    out[5] = _mm512_reduce_add_ps(acc5);
    out[6] = _mm512_reduce_add_ps(acc6);
    out[7] = _mm512_reduce_add_ps(acc7);
  }
  if (nb_main < nb) {
    for (int t = 0; t < MT; ++t) {
      const ScaleRow asr = ScaleRow::make(p.as_ptr, m_start + t, nb,
                                          n_col_blocks, p.act_swizzled);
      out[t] += scaled_mm_blocks_scalar(p.a_ptr + (m_start + t) * w_stride, asr,
                                        wp, wsr, nb_main, nb);
    }
  }
}

// ----------------------------------------------------------------------------
// Tier 3: Zen 4/5 & Sapphire Rapids+ AVX-512 BF16 + VNNI + VBMI
// ----------------------------------------------------------------------------

#if defined(TORCHAO_NVFP4_ENABLE_AVX512_BF16)

#if defined(__clang__)
#pragma clang attribute pop
#pragma clang attribute push(                                                              \
    __attribute__((target(                                                                 \
        "avx512f,avx512bw,avx512vl,avx512dq,fma,f16c,avx512vnni,avx512vbmi,avx512bf16"))), \
    apply_to = function)
#elif defined(__GNUC__)
#pragma GCC pop_options
#pragma GCC push_options
#pragma GCC target(                                                            \
    "avx512f,avx512bw,avx512vl,avx512dq,fma,f16c,avx512vnni,avx512vbmi,avx512bf16,no-avx512vbmi2,no-avx512bitalg,no-avx512vpopcntdq,no-avx512ifma")
#endif

TORCHAO_NOINLINE void prepermute_act_bf16_range(const uint16_t *src,
                                                uint16_t *dst, int64_t m_blk,
                                                int64_t mb, int64_t me,
                                                int64_t K, int64_t nb_main,
                                                int64_t x_eo_stride) {
  const __m256i perm_eo16 =
      _mm256_setr_epi16(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
  for (int64_t m = mb; m < me; ++m) {
    const uint16_t *row_src = src + (m_blk + m) * K;
    uint16_t *row_dst = dst + m * x_eo_stride;
    for (int64_t b = 0; b < nb_main; b += 8) {
      uint16_t *sb_dst = row_dst + b * 16;
      for (int lane = 0; lane < 4; ++lane) {
        for (int p = 0; p < 2; ++p) {
          __m256i eo = _mm256_permutexvar_epi16(
              perm_eo16, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(
                             row_src + (b + 2 * lane + p) * 16)));
          _mm_store_si128(
              reinterpret_cast<__m128i *>(sb_dst + p * 64 + lane * 8),
              _mm256_castsi256_si128(eo));
          _mm_store_si128(
              reinterpret_cast<__m128i *>(sb_dst + p * 64 + 32 + lane * 8),
              _mm256_extracti128_si256(eo, 1));
        }
      }
    }
  }
}

inline void linear_bf16_row_step(const uint8_t *wp, __m512i mask0f,
                                 __m512i lut_lo, __m512i lut_hi,
                                 __m512bh x_ev_A, __m512bh x_od_A,
                                 __m512bh x_ev_B, __m512bh x_od_B, __m512 sc_a,
                                 __m512 sc_b, __m512 &acc) {
  __m512i ev_a, ev_b, od_a, od_b;
  unpack_e2m1_bf16_eo(wp, mask0f, lut_lo, lut_hi, ev_a, ev_b, od_a, od_b);
  __m512 dot_a = _mm512_dpbf16_ps(_mm512_setzero_ps(), (__m512bh)ev_a, x_ev_A);
  __m512 dot_b = _mm512_dpbf16_ps(_mm512_setzero_ps(), (__m512bh)ev_b, x_ev_B);
  dot_a = _mm512_dpbf16_ps(dot_a, (__m512bh)od_a, x_od_A);
  dot_b = _mm512_dpbf16_ps(dot_b, (__m512bh)od_b, x_od_B);
  acc = _mm512_fmadd_ps(dot_a, sc_a, acc);
  acc = _mm512_fmadd_ps(dot_b, sc_b, acc);
}

inline void linear_bf16_pair_step(const uint8_t *wp0, const uint8_t *wp1,
                                  __m512i mask0f, __m512i lut_lo,
                                  __m512i lut_hi, __m512bh x_ev_A,
                                  __m512bh x_od_A, __m512bh x_ev_B,
                                  __m512bh x_od_B, __m512 f, __m512 &acc0,
                                  __m512 &acc1) {
  linear_bf16_row_step(wp0, mask0f, lut_lo, lut_hi, x_ev_A, x_od_A, x_ev_B,
                       x_od_B, _mm512_permute_ps(f, 0x00),
                       _mm512_permute_ps(f, 0x55), acc0);
  linear_bf16_row_step(wp1, mask0f, lut_lo, lut_hi, x_ev_A, x_od_A, x_ev_B,
                       x_od_B, _mm512_permute_ps(f, 0xAA),
                       _mm512_permute_ps(f, 0xFF), acc1);
}

TORCHAO_NOINLINE void nvfp4_linear_8row_mt1_bf16_vbmi(const LinearParams &p,
                                                      const uint16_t *x_eo,
                                                      int64_t m_row, int64_t n0,
                                                      float out8[8]) {
  const int64_t nb = p.K / kNvfp4BlockSize, nb_main = nb & ~int64_t(7);
  const int64_t w_stride = p.K / 2, n_col_blocks = (nb + 3) / 4;
  const __m512i mask0f = _mm512_set1_epi8(0x0F);
  const __m512i lut_lo = broadcast_lut16(kE2M1Bf16Lo);
  const __m512i lut_hi = broadcast_lut16(kE2M1Bf16Hi);
  const __m512i perm_s64 = load512(kPermScale8Row);
  const Fp8VbmiRegs vbmi = load_fp8_vbmi_regs();

  const uint8_t *wp[8];
  ScaleRow sr[8];
  for (int r = 0; r < 8; ++r) {
    wp[r] = p.w_ptr + (n0 + r) * w_stride;
    sr[r] = ScaleRow::make(p.s_ptr, n0 + r, nb, n_col_blocks, p.is_swizzled);
  }
  __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps(),
         acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps(),
         acc4 = _mm512_setzero_ps(), acc5 = _mm512_setzero_ps(),
         acc6 = _mm512_setzero_ps(), acc7 = _mm512_setzero_ps();

  for (int64_t b = 0; b < nb_main; b += 8) {
    prefetch_even_rows(wp, 8 * b + 256, w_stride);
    const uint16_t *xb = x_eo + b * 16;
    __m512i bf_0123, bf_4567;
    decode_e4m3_8row_bf16_vbmi(sr, b, vbmi, perm_s64, bf_0123, bf_4567);
    const __m512i zero_i = _mm512_setzero_si512();
    __m512bh x_ev_A = (__m512bh)load512(xb + 0),
             x_od_A = (__m512bh)load512(xb + 32),
             x_ev_B = (__m512bh)load512(xb + 64),
             x_od_B = (__m512bh)load512(xb + 96);
    linear_bf16_pair_step(wp[0] + 8 * b, wp[1] + 8 * b, mask0f, lut_lo, lut_hi,
                          x_ev_A, x_od_A, x_ev_B, x_od_B,
                          bf16_lo_f32(zero_i, bf_0123), acc0, acc1);
    linear_bf16_pair_step(wp[2] + 8 * b, wp[3] + 8 * b, mask0f, lut_lo, lut_hi,
                          x_ev_A, x_od_A, x_ev_B, x_od_B,
                          bf16_hi_f32(zero_i, bf_0123), acc2, acc3);
    linear_bf16_pair_step(wp[4] + 8 * b, wp[5] + 8 * b, mask0f, lut_lo, lut_hi,
                          x_ev_A, x_od_A, x_ev_B, x_od_B,
                          bf16_lo_f32(zero_i, bf_4567), acc4, acc5);
    linear_bf16_pair_step(wp[6] + 8 * b, wp[7] + 8 * b, mask0f, lut_lo, lut_hi,
                          x_ev_A, x_od_A, x_ev_B, x_od_B,
                          bf16_hi_f32(zero_i, bf_4567), acc6, acc7);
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
    for (int r = 0; r < 8; ++r) {
      out8[r] += linear_blocks_scalar(p.x_ptr, p.x_dtype, m_row * p.K, wp[r],
                                      sr[r], nb_main, nb);
    }
  }
}

inline void linear_bf16_1row_step(const uint16_t *xb, __m512i ev_a,
                                  __m512i od_a, __m512i ev_b, __m512i od_b,
                                  __m512 sc_a, __m512 sc_b, __m512 &acc) {
  __m512 dot_a = _mm512_dpbf16_ps(_mm512_setzero_ps(), (__m512bh)ev_a,
                                  (__m512bh)load512(xb + 0));
  dot_a = _mm512_dpbf16_ps(dot_a, (__m512bh)od_a, (__m512bh)load512(xb + 32));
  acc = _mm512_fmadd_ps(dot_a, sc_a, acc);
  __m512 dot_b = _mm512_dpbf16_ps(_mm512_setzero_ps(), (__m512bh)ev_b,
                                  (__m512bh)load512(xb + 64));
  dot_b = _mm512_dpbf16_ps(dot_b, (__m512bh)od_b, (__m512bh)load512(xb + 96));
  acc = _mm512_fmadd_ps(dot_b, sc_b, acc);
}

template <int MT>
TORCHAO_NOINLINE void
nvfp4_linear_1row_mt_bf16_vbmi(const LinearParams &p, const uint16_t *x_eo_base,
                               int64_t x_eo_stride, int64_t m_start,
                               int64_t row, float out[MT]) {
  const int64_t nb = p.K / kNvfp4BlockSize, nb_main = nb & ~int64_t(7);
  const uint8_t *wp = p.w_ptr + row * (p.K / 2);
  const ScaleRow sr =
      ScaleRow::make(p.s_ptr, row, nb, (nb + 3) / 4, p.is_swizzled);
  const __m512i mask0f = _mm512_set1_epi8(0x0F);
  const __m512i lut_lo = broadcast_lut16(kE2M1Bf16Lo);
  const __m512i lut_hi = broadcast_lut16(kE2M1Bf16Hi);

  __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps(),
         acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps(),
         acc4 = _mm512_setzero_ps(), acc5 = _mm512_setzero_ps(),
         acc6 = _mm512_setzero_ps(), acc7 = _mm512_setzero_ps();
  for (int64_t b = 0; b < nb_main; b += 8) {
    __m512i ev_a, ev_b, od_a, od_b;
    unpack_e2m1_bf16_eo(wp + 8 * b, mask0f, lut_lo, lut_hi, ev_a, ev_b, od_a,
                        od_b);
    __m512 f8 = _mm512_castps256_ps512(decode_e4m3_1row_f8_vbmi(sr.load8(b)));
    __m512 sc_a = _mm512_permutexvar_ps(load512(kIdxScaleA), f8);
    __m512 sc_b = _mm512_permutexvar_ps(load512(kIdxScaleB), f8);
    const uint16_t *xb0 = x_eo_base + b * 16;
    linear_bf16_1row_step(xb0, ev_a, od_a, ev_b, od_b, sc_a, sc_b, acc0);
    if constexpr (MT >= 2) {
      linear_bf16_1row_step(xb0 + x_eo_stride, ev_a, od_a, ev_b, od_b, sc_a,
                            sc_b, acc1);
    }
    if constexpr (MT >= 4) {
      linear_bf16_1row_step(xb0 + 2 * x_eo_stride, ev_a, od_a, ev_b, od_b, sc_a,
                            sc_b, acc2);
      linear_bf16_1row_step(xb0 + 3 * x_eo_stride, ev_a, od_a, ev_b, od_b, sc_a,
                            sc_b, acc3);
    }
    if constexpr (MT >= 8) {
      linear_bf16_1row_step(xb0 + 4 * x_eo_stride, ev_a, od_a, ev_b, od_b, sc_a,
                            sc_b, acc4);
      linear_bf16_1row_step(xb0 + 5 * x_eo_stride, ev_a, od_a, ev_b, od_b, sc_a,
                            sc_b, acc5);
      linear_bf16_1row_step(xb0 + 6 * x_eo_stride, ev_a, od_a, ev_b, od_b, sc_a,
                            sc_b, acc6);
      linear_bf16_1row_step(xb0 + 7 * x_eo_stride, ev_a, od_a, ev_b, od_b, sc_a,
                            sc_b, acc7);
    }
  }
  out[0] = _mm512_reduce_add_ps(acc0);
  if constexpr (MT >= 2) {
    out[1] = _mm512_reduce_add_ps(acc1);
  }
  if constexpr (MT >= 4) {
    out[2] = _mm512_reduce_add_ps(acc2);
    out[3] = _mm512_reduce_add_ps(acc3);
  }
  if constexpr (MT >= 8) {
    out[4] = _mm512_reduce_add_ps(acc4);
    out[5] = _mm512_reduce_add_ps(acc5);
    out[6] = _mm512_reduce_add_ps(acc6);
    out[7] = _mm512_reduce_add_ps(acc7);
  }
  if (nb_main < nb) {
    for (int t = 0; t < MT; ++t) {
      out[t] += linear_blocks_scalar(p.x_ptr, p.x_dtype, (m_start + t) * p.K,
                                     wp, sr, nb_main, nb);
    }
  }
}

#endif // TORCHAO_NVFP4_ENABLE_AVX512_BF16

// ----------------------------------------------------------------------------
// Shared Outer Tile Drivers (no-avx, runtime dispatch to leaf tiers)
// ----------------------------------------------------------------------------

#if defined(__clang__)
#pragma clang attribute pop
#pragma clang attribute push(__attribute__((target("no-avx,no-fma,no-f16c"))), \
                             apply_to = function)
#elif defined(__GNUC__)
#pragma GCC pop_options
#pragma GCC push_options
#pragma GCC target("no-avx,no-fma,no-f16c")
#endif

template <typename RangeFn>
TORCHAO_NO_AVX512 void run_m_rows(int64_t m_len, int64_t K, int64_t par_thresh,
                                  const RangeFn &fn) {
  if (m_len == 1 || m_len * K <= par_thresh) {
    fn(0, m_len);
  } else {
    at::parallel_for(0, m_len, 1, [&](int64_t m_begin, int64_t m_end) {
      fn(m_begin, m_end);
    });
  }
}

template <typename Run8Fn, typename Run1MtFn>
TORCHAO_NO_AVX512 void
run_avx512_ntile_range(void *out_ptr, at::ScalarType out_dtype, int64_t N,
                       int64_t m_blk, int64_t m_len, int64_t n_tile,
                       const Epilogue &ep, bool has_8row, int64_t tile_begin,
                       int64_t tile_end, const Run8Fn &run_8row_mt1,
                       const Run1MtFn &run_1row_mt) {
  for (int64_t tile = tile_begin; tile < tile_end; ++tile) {
    const int64_t n0 = tile * n_tile, n1 = std::min(N, n0 + n_tile);
    if (has_8row && m_len == 1) {
      int64_t n = n0;
      for (; n + 8 <= n1; n += 8) {
        float res8[8];
        run_8row_mt1(n, res8);
        for (int r = 0; r < 8; ++r) {
          scalar_store_output_elem(out_ptr, out_dtype, m_blk * N + n + r,
                                   res8[r], ep, n + r);
        }
      }
      for (; n < n1; ++n) {
        float res1[1];
        run_1row_mt(std::integral_constant<int, 1>{}, int64_t{0}, n, res1);
        scalar_store_output_elem(out_ptr, out_dtype, m_blk * N + n, res1[0], ep,
                                 n);
      }
      continue;
    }
    for (int64_t n = n0; n < n1; ++n) {
      int64_t m = 0;
      auto step_mt = [&](auto tag) {
        constexpr int MT = decltype(tag)::value;
        while (m + MT <= m_len) {
          float res[MT];
          run_1row_mt(tag, m, n, res);
          for (int t = 0; t < MT; ++t) {
            scalar_store_output_elem(out_ptr, out_dtype,
                                     (m_blk + m + t) * N + n, res[t], ep, n);
          }
          m += MT;
        }
      };
      step_mt(std::integral_constant<int, 8>{});
      step_mt(std::integral_constant<int, 4>{});
      step_mt(std::integral_constant<int, 2>{});
      step_mt(std::integral_constant<int, 1>{});
    }
  }
}

TORCHAO_NO_AVX512_INLINE inline int64_t select_n_tile(int64_t N,
                                                      int64_t n_threads) {
  return (N >= 32 * std::max<int64_t>(1, n_threads)) ? 32 : 8;
}

template <typename Run8Fn, typename Run1MtFn>
TORCHAO_NO_AVX512 void
run_avx512_ntiles(void *out_ptr, at::ScalarType out_dtype, int64_t N,
                  int64_t m_blk, int64_t m_len, int64_t n_tile,
                  const Epilogue &ep, bool has_8row, const Run8Fn &run_8row_mt1,
                  const Run1MtFn &run_1row_mt) {
  const int64_t num_tiles = (N + n_tile - 1) / n_tile;
  at::parallel_for(0, num_tiles, 1, [&](int64_t tile_begin, int64_t tile_end) {
    run_avx512_ntile_range(out_ptr, out_dtype, N, m_blk, m_len, n_tile, ep,
                           has_8row, tile_begin, tile_end, run_8row_mt1,
                           run_1row_mt);
  });
}

constexpr int64_t kParallelMChunk = 8;

TORCHAO_NO_AVX512_INLINE inline bool should_use_m_parallel(int64_t M, int64_t K,
                                                           int64_t num_n_tiles,
                                                           int64_t n_threads) {
  const int64_t num_m_chunks = (M + kParallelMChunk - 1) / kParallelMChunk;
  return !at::in_parallel_region() && n_threads > 1 &&
         num_n_tiles < n_threads && num_m_chunks > num_n_tiles &&
         M * K >= 16384;
}

TORCHAO_NO_AVX512 void nvfp4_linear_avx512_impl(const LinearParams &p,
                                                LinearSimdMode mode) {
  const bool use_bf16 = (mode == LinearSimdMode::kBf16Vbmi);
  const bool has_8row = (mode != LinearSimdMode::kF32Base);
  const int64_t num_blocks = p.K / kNvfp4BlockSize;
  const int64_t num_main_blocks = num_blocks & ~int64_t(7);
  const int64_t x_eo_stride = num_main_blocks * 16;
  const size_t elem_bytes = use_bf16 ? sizeof(uint16_t) : sizeof(float);

  const int64_t n_threads = at::get_num_threads();
  const int64_t n_tile = select_n_tile(p.N, n_threads);
  const int64_t num_n_tiles = (p.N + n_tile - 1) / n_tile;

  auto pack_activations = [&](uint8_t *ws_data, int64_t m_blk, int64_t m_begin,
                              int64_t m_end) {
#if defined(TORCHAO_NVFP4_ENABLE_AVX512_BF16)
    if (use_bf16) {
      prepermute_act_bf16_range(static_cast<const uint16_t *>(p.x_ptr),
                                reinterpret_cast<uint16_t *>(ws_data), m_blk,
                                m_begin, m_end, p.K, num_main_blocks,
                                x_eo_stride);
      return;
    }
#endif
    prepermute_act_f32_range(p.x_ptr, p.x_dtype,
                             reinterpret_cast<float *>(ws_data), m_blk, m_begin,
                             m_end, p.K, num_main_blocks, x_eo_stride);
  };
  auto run_chunk = [&](const uint8_t *ws_data, int64_t m_blk, int64_t m_len,
                       bool parallel_n) {
    auto run_8row = [&](int64_t n, float out8[8]) {
#if defined(TORCHAO_NVFP4_ENABLE_AVX512_BF16)
      if (use_bf16) {
        nvfp4_linear_8row_mt1_bf16_vbmi(
            p, reinterpret_cast<const uint16_t *>(ws_data), m_blk, n, out8);
        return;
      }
#endif
      nvfp4_linear_8row_mt1_f32_vbmi(
          p, reinterpret_cast<const float *>(ws_data), m_blk, n, out8);
    };
    auto run_1row = [&](auto tag, int64_t m, int64_t n, float *res) {
      constexpr int MT = decltype(tag)::value;
#if defined(TORCHAO_NVFP4_ENABLE_AVX512_BF16)
      if (use_bf16) {
        nvfp4_linear_1row_mt_bf16_vbmi<MT>(
            p, reinterpret_cast<const uint16_t *>(ws_data) + m * x_eo_stride,
            x_eo_stride, m_blk + m, n, res);
        return;
      }
#endif
      nvfp4_linear_1row_mt_f32_base<MT>(
          p, reinterpret_cast<const float *>(ws_data) + m * x_eo_stride,
          x_eo_stride, m_blk + m, n, res);
    };
    if (parallel_n) {
      run_avx512_ntiles(p.out_ptr, p.out_dtype, p.N, m_blk, m_len, n_tile, p.ep,
                        has_8row, run_8row, run_1row);
    } else {
      run_avx512_ntile_range(p.out_ptr, p.out_dtype, p.N, m_blk, m_len, n_tile,
                             p.ep, has_8row, 0, num_n_tiles, run_8row,
                             run_1row);
    }
  };

  if (should_use_m_parallel(p.M, p.K, num_n_tiles, n_threads)) {
    const int64_t num_m_chunks = (p.M + kParallelMChunk - 1) / kParallelMChunk;
    at::parallel_for(
        0, num_m_chunks, 1, [&](int64_t chunk_begin, int64_t chunk_end) {
          AlignedWorkspace<uint8_t, 32768, kSlotLinearAct> act_workspace(
              static_cast<size_t>(kParallelMChunk) *
              static_cast<size_t>(x_eo_stride) * elem_bytes);
          for (int64_t chunk = chunk_begin; chunk < chunk_end; ++chunk) {
            const int64_t m_blk = chunk * kParallelMChunk;
            const int64_t m_len = std::min(kParallelMChunk, p.M - m_blk);
            if (num_main_blocks > 0) {
              pack_activations(act_workspace.data, m_blk, 0, m_len);
            }
            run_chunk(act_workspace.data, m_blk, m_len, /*parallel_n=*/false);
          }
        });
    return;
  }

  constexpr int64_t kMaxMChunk = 64;
  AlignedWorkspace<uint8_t, 32768, kSlotLinearAct> act_workspace(
      static_cast<size_t>(std::min(p.M, kMaxMChunk)) *
      static_cast<size_t>(x_eo_stride) * elem_bytes);

  for (int64_t m_blk = 0; m_blk < p.M; m_blk += kMaxMChunk) {
    const int64_t m_len = std::min(kMaxMChunk, p.M - m_blk);
    if (num_main_blocks > 0) {
      run_m_rows(m_len, p.K, use_bf16 ? 65536 : 32768,
                 [&](int64_t m_begin, int64_t m_end) {
                   pack_activations(act_workspace.data, m_blk, m_begin, m_end);
                 });
    }
    run_chunk(act_workspace.data, m_blk, m_len, /*parallel_n=*/true);
  }
}

TORCHAO_NO_AVX512 void nvfp4_scaled_mm_avx512_impl(const ScaledMmParams &p,
                                                   bool use_vnni_vbmi) {
  const int64_t num_blocks = p.K / kNvfp4BlockSize;
  const int64_t num_main_blocks = num_blocks & ~int64_t(7);
  const int64_t num_col_blocks = (num_blocks + 3) / 4;
  const int64_t q_stride = num_main_blocks * 16;
  const int64_t scale_stride = num_main_blocks * 2;

  const int64_t n_threads = at::get_num_threads();
  const int64_t n_tile = select_n_tile(p.N, n_threads);
  const int64_t num_n_tiles = (p.N + n_tile - 1) / n_tile;

  auto pack_activations = [&](const PackedActView &act, int64_t m_blk,
                              int64_t m_begin, int64_t m_end) {
    if (use_vnni_vbmi) {
      unpack_act_nvfp4_range_vnni_vbmi(p, act, m_blk, m_begin, m_end,
                                       num_blocks, num_main_blocks,
                                       num_col_blocks);
    } else {
      unpack_act_nvfp4_range_base(p, act, m_blk, m_begin, m_end, num_blocks,
                                  num_main_blocks, num_col_blocks);
    }
  };
  auto run_chunk = [&](const PackedActView &act, int64_t m_blk, int64_t m_len,
                       bool parallel_n) {
    auto run_8row = [&](int64_t n, float out8[8]) {
      nvfp4_scaled_mm_8row_mt1_vnni_vbmi(p, act, m_blk, n, out8);
    };
    auto run_1row = [&](auto tag, int64_t m, int64_t n, float *res) {
      constexpr int MT = decltype(tag)::value;
      if (use_vnni_vbmi) {
        nvfp4_scaled_mm_1row_mt_vnni_vbmi<MT>(p, act, m, m_blk + m, n, res);
      } else {
        nvfp4_scaled_mm_1row_mt_base<MT>(p, act, m, m_blk + m, n, res);
      }
    };
    if (parallel_n) {
      run_avx512_ntiles(p.out_ptr, p.out_dtype, p.N, m_blk, m_len, n_tile, p.ep,
                        use_vnni_vbmi, run_8row, run_1row);
    } else {
      run_avx512_ntile_range(p.out_ptr, p.out_dtype, p.N, m_blk, m_len, n_tile,
                             p.ep, use_vnni_vbmi, 0, num_n_tiles, run_8row,
                             run_1row);
    }
  };

  if (should_use_m_parallel(p.M, p.K, num_n_tiles, n_threads)) {
    const int64_t num_m_chunks = (p.M + kParallelMChunk - 1) / kParallelMChunk;
    at::parallel_for(
        0, num_m_chunks, 1, [&](int64_t chunk_begin, int64_t chunk_end) {
          const size_t row_cap = static_cast<size_t>(kParallelMChunk);
          AlignedWorkspace<int8_t, 16384, kSlotScaledActQ> act_q_ws(
              row_cap * static_cast<size_t>(q_stride));
          AlignedWorkspace<int32_t, 2048, kSlotScaledNegBias> neg_bias_ws(
              row_cap * static_cast<size_t>(scale_stride));
          AlignedWorkspace<float, 2048, kSlotScaledActScale> act_scale_ws(
              row_cap * static_cast<size_t>(scale_stride));
          const PackedActView act{act_q_ws.data, neg_bias_ws.data,
                                  act_scale_ws.data, q_stride, scale_stride};
          for (int64_t chunk = chunk_begin; chunk < chunk_end; ++chunk) {
            const int64_t m_blk = chunk * kParallelMChunk;
            const int64_t m_len = std::min(kParallelMChunk, p.M - m_blk);
            if (num_main_blocks > 0) {
              pack_activations(act, m_blk, 0, m_len);
            }
            run_chunk(act, m_blk, m_len, /*parallel_n=*/false);
          }
        });
    return;
  }

  constexpr int64_t kMaxMChunk = 64;
  const size_t row_cap = static_cast<size_t>(std::min(p.M, kMaxMChunk));
  AlignedWorkspace<int8_t, 16384, kSlotScaledActQ> act_q_ws(
      row_cap * static_cast<size_t>(q_stride));
  AlignedWorkspace<int32_t, 2048, kSlotScaledNegBias> neg_bias_ws(
      row_cap * static_cast<size_t>(scale_stride));
  AlignedWorkspace<float, 2048, kSlotScaledActScale> act_scale_ws(
      row_cap * static_cast<size_t>(scale_stride));
  const PackedActView act{act_q_ws.data, neg_bias_ws.data, act_scale_ws.data,
                          q_stride, scale_stride};

  for (int64_t m_blk = 0; m_blk < p.M; m_blk += kMaxMChunk) {
    const int64_t m_len = std::min(kMaxMChunk, p.M - m_blk);
    if (num_main_blocks > 0) {
      run_m_rows(m_len, p.K, 65536, [&](int64_t m_begin, int64_t m_end) {
        pack_activations(act, m_blk, m_begin, m_end);
      });
    }
    run_chunk(act, m_blk, m_len, /*parallel_n=*/true);
  }
}

// ============================================================================
// Top-Level ATen Op Entrypoints
// ============================================================================

enum class ForcedTier { kAuto, kScalar, kBase, kVbmi, kBf16 };

TORCHAO_NO_AVX512 ForcedTier parse_forced_tier() {
  const char *env = std::getenv("TORCHAO_NVFP4_FORCE_TIER");
  if (env == nullptr || env[0] == '\0' || std::strcmp(env, "auto") == 0) {
    return ForcedTier::kAuto;
  }
  if (std::strcmp(env, "scalar") == 0) {
    return ForcedTier::kScalar;
  }
  ForcedTier tier = ForcedTier::kAuto;
  if (std::strcmp(env, "base") == 0) {
    tier = ForcedTier::kBase;
  } else if (std::strcmp(env, "vbmi") == 0) {
    tier = ForcedTier::kVbmi;
  } else if (std::strcmp(env, "bf16") == 0) {
    tier = ForcedTier::kBf16;
  } else {
    TORCH_CHECK(false, "TORCHAO_NVFP4_FORCE_TIER: unknown tier '", env,
                "' (expected auto, scalar, base, vbmi, or bf16)");
  }
  const bool ok = cpu_has_avx512bw() &&
                  (tier == ForcedTier::kBase || cpu_has_avx512_vnni_vbmi()) &&
                  (tier != ForcedTier::kBf16 || cpu_has_avx512bf16());
  TORCH_CHECK(ok, "TORCHAO_NVFP4_FORCE_TIER: tier '", env,
              "' is not supported on this CPU");
  return tier;
}

TORCHAO_NO_AVX512 void dispatch_nvfp4_linear(const LinearParams &p) {
  const ForcedTier forced = parse_forced_tier();
  if (forced != ForcedTier::kScalar && cpu_has_avx512bw()) {
    const bool vnni_vbmi = (forced == ForcedTier::kAuto)
                               ? cpu_has_avx512_vnni_vbmi()
                               : (forced != ForcedTier::kBase);
    const bool use_bf16 =
        p.x_dtype == at::kBFloat16 && vnni_vbmi &&
        ((forced == ForcedTier::kAuto && cpu_has_avx512bf16()) ||
         forced == ForcedTier::kBf16);
    const LinearSimdMode mode = use_bf16    ? LinearSimdMode::kBf16Vbmi
                                : vnni_vbmi ? LinearSimdMode::kF32Vbmi
                                            : LinearSimdMode::kF32Base;
    nvfp4_linear_avx512_impl(p, mode);
    return;
  }
  nvfp4_linear_scalar_impl(p);
}

TORCHAO_NO_AVX512 void dispatch_nvfp4_scaled_mm(const ScaledMmParams &p) {
  const ForcedTier forced = parse_forced_tier();
  if (forced != ForcedTier::kScalar && cpu_has_avx512bw()) {
    const bool vnni_vbmi = (forced == ForcedTier::kAuto)
                               ? cpu_has_avx512_vnni_vbmi()
                               : (forced != ForcedTier::kBase);
    nvfp4_scaled_mm_avx512_impl(p, vnni_vbmi);
    return;
  }
  nvfp4_scaled_mm_scalar_impl(p);
}

TORCHAO_NO_AVX512 at::Tensor nvfp4_linear_cpu_impl(
    const at::Tensor &input, const at::Tensor &weight_qdata,
    const at::Tensor &weight_scale,
    const std::optional<at::Tensor> &per_tensor_scale, bool is_swizzled_scales,
    const std::optional<at::Tensor> &bias, at::ScalarType out_dtype) {
  constexpr const char *kOp = "nvfp4_linear_cpu";
  TORCH_CHECK(input.device().is_cpu(), kOp, ": input must be on CPU");
  TORCH_CHECK(input.dim() >= 1, kOp, ": input must be at least 1D");
  check_qdata_tensor(weight_qdata, kOp, "weight_qdata", "[N, K/2]");
  check_fp_dtype(input.scalar_type(), kOp, "input");
  check_fp_dtype(out_dtype, kOp, "out_dtype");

  const int64_t N = weight_qdata.size(0), K = weight_qdata.size(1) * 2;
  TORCH_CHECK(input.size(-1) == K, kOp, ": input last dim ", input.size(-1),
              " does not match weight K=", K);
  TORCH_CHECK(K % kNvfp4BlockSize == 0, kOp,
              ": K must be divisible by 16, got ", K);
  check_scale_tensor(weight_scale, N, K / kNvfp4BlockSize, is_swizzled_scales,
                     "weight_scale");

  std::unique_ptr<float[]> bias_f32;
  const Epilogue ep = extract_epilogue(per_tensor_scale, bias, N, bias_f32, kOp,
                                       "per_tensor_scale");
  auto out_sizes = input.sizes().vec();
  out_sizes.back() = N;
  at::Tensor output = at::empty(out_sizes, input.options().dtype(out_dtype));
  if (output.numel() == 0) {
    return output;
  }
  if (K == 0) {
    fill_k0_output(output, output.numel() / N, N, ep);
    return output;
  }

  auto input_contig = input.contiguous();
  dispatch_nvfp4_linear({input_contig.data_ptr(), input_contig.scalar_type(),
                         static_cast<const uint8_t *>(weight_qdata.data_ptr()),
                         static_cast<const uint8_t *>(weight_scale.data_ptr()),
                         output.data_ptr(), out_dtype, input.numel() / K, N, K,
                         is_swizzled_scales, ep});
  return output;
}

TORCHAO_NO_AVX512 at::Tensor nvfp4_scaled_mm_cpu_impl(
    const at::Tensor &act_qdata, const at::Tensor &act_scale,
    const at::Tensor &weight_qdata, const at::Tensor &weight_scale,
    const std::optional<at::Tensor> &scale_result, bool act_swizzled,
    bool weight_swizzled, const std::optional<at::Tensor> &bias,
    at::ScalarType out_dtype) {
  constexpr const char *kOp = "nvfp4_scaled_mm_cpu";
  check_qdata_tensor(act_qdata, kOp, "act_qdata", "[M, K/2]");
  check_qdata_tensor(weight_qdata, kOp, "weight_qdata", "[N, K/2]");
  check_fp_dtype(out_dtype, kOp, "out_dtype");

  const int64_t M = act_qdata.size(0), N = weight_qdata.size(0);
  const int64_t K = act_qdata.size(1) * 2;
  TORCH_CHECK(weight_qdata.size(1) == act_qdata.size(1), kOp,
              ": K mismatch between act_qdata (", K, ") and weight_qdata (",
              weight_qdata.size(1) * 2, ")");
  TORCH_CHECK(K % kNvfp4BlockSize == 0, kOp,
              ": K must be divisible by 16, got ", K);
  const int64_t nb = K / kNvfp4BlockSize;
  check_scale_tensor(act_scale, M, nb, act_swizzled, "act_scale");
  check_scale_tensor(weight_scale, N, nb, weight_swizzled, "weight_scale");

  std::unique_ptr<float[]> bias_f32;
  const Epilogue ep =
      extract_epilogue(scale_result, bias, N, bias_f32, kOp, "scale_result");
  at::Tensor output = at::empty({M, N}, act_qdata.options().dtype(out_dtype));
  if (output.numel() == 0) {
    return output;
  }
  if (K == 0) {
    fill_k0_output(output, M, N, ep);
    return output;
  }

  dispatch_nvfp4_scaled_mm(
      {static_cast<const uint8_t *>(act_qdata.data_ptr()),
       static_cast<const uint8_t *>(act_scale.data_ptr()),
       static_cast<const uint8_t *>(weight_qdata.data_ptr()),
       static_cast<const uint8_t *>(weight_scale.data_ptr()), output.data_ptr(),
       out_dtype, M, N, K, act_swizzled, weight_swizzled, ep});
  return output;
}

} // namespace

TORCH_LIBRARY_IMPL(torchao, CPU, m) {
  m.impl("torchao::nvfp4_linear_cpu", &nvfp4_linear_cpu_impl);
  m.impl("torchao::nvfp4_scaled_mm_cpu", &nvfp4_scaled_mm_cpu_impl);
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

} // namespace torchao

#endif // TORCHAO_NVFP4_ENABLE_AVX512
