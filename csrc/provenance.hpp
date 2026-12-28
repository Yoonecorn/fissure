#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "base.hpp"

namespace fissure {

static inline u64 splitmix64_mix(u64 x) noexcept {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

static inline u64 canonical_f32_bits(float v) noexcept {
  u32 bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  if (bits == 0x80000000U) return 0ULL;             // -0.0 -> +0.0
  if ((bits & 0x7f800000U) == 0x7f800000U && (bits & 0x007fffffU) != 0U) {
    return 0x7fc00000ULL;                           // canonical quiet NaN
  }
  return static_cast<u64>(bits);
}

static inline u64 canonical_f64_bits(double v) noexcept {
  u64 bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  if (bits == 0x8000000000000000ULL) return 0ULL;   // -0.0 -> +0.0
  if ((bits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL &&
      (bits & 0x000fffffffffffffULL) != 0ULL) {
    return 0x7ff8000000000000ULL;                   // canonical quiet NaN
  }
  return bits;
}

// Compute exact per-row SplitMix64 hashes and a 192-bit commutative (row-permutation-invariant)
// multiset aggregate [sum(h1), sum(h2), xor(h1)] over a contiguous (n, d) matrix.
// dtype_code: 0 = float32, 1 = float64. Fixed band reduction guarantees 1t == 4t == 8t bit parity.
inline void row_multiset_hash(const void* data, i64 n, i64 d, int dtype_code,
                              u64* out_row, u64 out_agg[3], int threads) {
  out_agg[0] = 0ULL;
  out_agg[1] = 0ULL;
  out_agg[2] = 0ULL;
  if (n <= 0) return;

  constexpr i64 kBand = 1024;
  constexpr u64 kSeed = 0x243f6a8885a308d3ULL;
  constexpr u64 kGamma = 0x9e3779b97f4a7c15ULL;
  const i64 n_bands = (n + kBand - 1) / kBand;
  std::vector<u64> b_s1(static_cast<std::size_t>(n_bands), 0ULL);
  std::vector<u64> b_s2(static_cast<std::size_t>(n_bands), 0ULL);
  std::vector<u64> b_x1(static_cast<std::size_t>(n_bands), 0ULL);

  parallel_for(n_bands, 1, threads, [&](i64 b0, i64 b1, int) {
    for (i64 bi = b0; bi < b1; ++bi) {
      const i64 r0 = bi * kBand;
      const i64 r1 = std::min(n, r0 + kBand);
      u64 s1 = 0ULL, s2 = 0ULL, x1 = 0ULL;
      if (dtype_code == 0) {
        const auto* xf = static_cast<const float*>(data);
        for (i64 i = r0; i < r1; ++i) {
          const float* row = xf + static_cast<std::size_t>(i) * static_cast<std::size_t>(d);
          u64 h1 = kSeed;
          for (i64 j = 0; j < d; ++j) {
            const u64 salt = static_cast<u64>(j + 1) * kGamma;
            h1 = splitmix64_mix(h1 ^ (canonical_f32_bits(row[j]) + salt));
          }
          const u64 h2 = splitmix64_mix(h1 + kGamma);
          if (out_row) out_row[i] = h1;
          s1 += h1;
          s2 += h2;
          x1 ^= h1;
        }
      } else {
        const auto* xd = static_cast<const double*>(data);
        for (i64 i = r0; i < r1; ++i) {
          const double* row = xd + static_cast<std::size_t>(i) * static_cast<std::size_t>(d);
          u64 h1 = kSeed;
          for (i64 j = 0; j < d; ++j) {
            const u64 salt = static_cast<u64>(j + 1) * kGamma;
            h1 = splitmix64_mix(h1 ^ (canonical_f64_bits(row[j]) + salt));
          }
          const u64 h2 = splitmix64_mix(h1 + kGamma);
          if (out_row) out_row[i] = h1;
          s1 += h1;
          s2 += h2;
          x1 ^= h1;
        }
      }
      b_s1[static_cast<std::size_t>(bi)] = s1;
      b_s2[static_cast<std::size_t>(bi)] = s2;
      b_x1[static_cast<std::size_t>(bi)] = x1;
    }
  });

  u64 s1 = 0ULL, s2 = 0ULL, x1 = 0ULL;
  for (i64 bi = 0; bi < n_bands; ++bi) {
    s1 += b_s1[static_cast<std::size_t>(bi)];
    s2 += b_s2[static_cast<std::size_t>(bi)];
    x1 ^= b_x1[static_cast<std::size_t>(bi)];
  }
  out_agg[0] = s1;
  out_agg[1] = s2;
  out_agg[2] = x1;
}

}  // namespace fissure
