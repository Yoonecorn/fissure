#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include "base.hpp"
#include "dense.hpp"

namespace fissure {

// Exact weighted Ward/Hartigan-Wong batch Lloyd refinement matching Group._settled().
// Uses tiled AVX2/AVX-512 RightFactor GEMM (256-row L2-resident tiles -> O(256 * k) scratch,
// zero n x k allocation!) and deterministic fixed-band reductions so 1 thread and T threads
// produce bit-identical labels.
inline i64 settle_labels(
    const double* place,
    const double* weight,
    i64 n,
    i64 d,
    const i64* label_in,
    i64* label_out,
    int threads) {
  if (n <= 0 || d <= 0) return 0;
  std::vector<i64> cur(static_cast<std::size_t>(n));
  i64 max_lab = 0;
  for (i64 i = 0; i < n; ++i) {
    cur[static_cast<std::size_t>(i)] = label_in[i];
    if (label_in[i] > max_lab) max_lab = label_in[i];
  }
  if (max_lab <= 0) {
    for (i64 i = 0; i < n; ++i) label_out[i] = 0;
    return 1;
  }

  const std::size_t sd = static_cast<std::size_t>(d);
  std::vector<double> size_sq(static_cast<std::size_t>(n));
  parallel_for(n, std::max<i64>(256, n / std::max(1, threads * 4)), threads, [&](i64 a, i64 e, int) {
    for (i64 i = a; i < e; ++i) {
      const double* xi = place + static_cast<std::size_t>(i) * sd;
      double s = 0.0;
      for (i64 h = 0; h < d; ++h) s += xi[h] * xi[h];
      size_sq[static_cast<std::size_t>(i)] = s;
    }
  });

  std::vector<i64> former = cur;
  std::vector<i64> nxt(static_cast<std::size_t>(n));
  double best = std::numeric_limits<double>::infinity();

  for (;;) {
    i64 k = 0;
    for (i64 i = 0; i < n; ++i) {
      if (cur[static_cast<std::size_t>(i)] >= k) k = cur[static_cast<std::size_t>(i)] + 1;
    }
    const std::size_t sk = static_cast<std::size_t>(k);

    // Deterministic band accumulation of count[k] and centre[k * d]
    constexpr i64 kMaxBands = 16;
    const i64 n_bands = (sk * sd <= std::size_t{1} << 18) ? std::min<i64>(kMaxBands, std::max<i64>(1, (n + 1023) / 1024)) : 1;
    const i64 band_w = (n + n_bands - 1) / n_bands;
    std::vector<double> count(sk, 0.0);
    std::vector<double> centre(sk * sd, 0.0);

    if (n_bands > 1) {
      std::vector<double> b_cnt(static_cast<std::size_t>(n_bands) * sk, 0.0);
      std::vector<double> b_sum(static_cast<std::size_t>(n_bands) * sk * sd, 0.0);
      Pool::instance().run(n_bands, threads, [&](i64 bi, int) {
        const i64 a = bi * band_w;
        const i64 e = std::min(n, a + band_w);
        double* bc = b_cnt.data() + static_cast<std::size_t>(bi) * sk;
        double* bs = b_sum.data() + static_cast<std::size_t>(bi) * sk * sd;
        for (i64 i = a; i < e; ++i) {
          const std::size_t g = static_cast<std::size_t>(cur[static_cast<std::size_t>(i)]);
          const double wi = weight[i];
          bc[g] += wi;
          const double* xi = place + static_cast<std::size_t>(i) * sd;
          double* sg = bs + g * sd;
          for (i64 h = 0; h < d; ++h) sg[h] += wi * xi[h];
        }
      });
      for (i64 bi = 0; bi < n_bands; ++bi) {
        const double* bc = b_cnt.data() + static_cast<std::size_t>(bi) * sk;
        const double* bs = b_sum.data() + static_cast<std::size_t>(bi) * sk * sd;
        for (std::size_t g = 0; g < sk; ++g) {
          count[g] += bc[g];
          double* cg = centre.data() + g * sd;
          const double* sg = bs + g * sd;
          for (i64 h = 0; h < d; ++h) cg[h] += sg[h];
        }
      }
    } else {
      for (i64 i = 0; i < n; ++i) {
        const std::size_t g = static_cast<std::size_t>(cur[static_cast<std::size_t>(i)]);
        const double wi = weight[i];
        count[g] += wi;
        const double* xi = place + static_cast<std::size_t>(i) * sd;
        double* cg = centre.data() + g * sd;
        for (i64 h = 0; h < d; ++h) cg[h] += wi * xi[h];
      }
    }

    std::vector<double> c_sq(sk, 0.0);
    std::vector<double> w_t(sd * sk, 0.0);
    for (std::size_t g = 0; g < sk; ++g) {
      if (count[g] > 0.0) {
        const double inv = 1.0 / count[g];
        double* cg = centre.data() + g * sd;
        double s = 0.0;
        for (i64 h = 0; h < d; ++h) {
          cg[h] *= inv;
          s += cg[h] * cg[h];
          w_t[static_cast<std::size_t>(h) * sk + g] = cg[h];
        }
        c_sq[g] = s;
      }
    }

    // Pack centre^T (d x k) once per iteration for AVX2/AVX-512 FMA GEMM!
    const RightFactor right(w_t.data(), d, k, threads);

    // Parallel tiled GEMM + exact Ward-cost argmin per site (256-row tiles -> zero n x k allocation!)
    const i64 s_bands = std::min<i64>(64, std::max<i64>(1, (n + 511) / 512));
    const i64 s_bw = (n + s_bands - 1) / s_bands;
    std::vector<double> b_scat(static_cast<std::size_t>(s_bands), 0.0);
    Pool::instance().run(s_bands, threads, [&](i64 bi, int) {
      const i64 a = bi * s_bw;
      const i64 e = std::min(n, a + s_bw);
      constexpr i64 kTile = 256;
      std::vector<double> dots(static_cast<std::size_t>(std::min<i64>(kTile, e - a)) * sk);
      double scat = 0.0;
      for (i64 t0 = a; t0 < e; t0 += kTile) {
        const i64 m = std::min<i64>(kTile, e - t0);
        right.multiply(place + static_cast<std::size_t>(t0) * sd, m, dots.data());
        for (i64 r = 0; r < m; ++r) {
          const i64 i = t0 + r;
          const double wi = weight[i];
          const double si = size_sq[static_cast<std::size_t>(i)];
          const i64 lg = cur[static_cast<std::size_t>(i)];
          const double* dr = dots.data() + static_cast<std::size_t>(r) * sk;
          double best_cost = std::numeric_limits<double>::infinity();
          i64 best_g = 0;
          for (i64 g = 0; g < k; ++g) {
            const double cg_cnt = count[static_cast<std::size_t>(g)];
            if (!(cg_cnt > 0.0)) continue;
            const double d2 = std::max(0.0, si - 2.0 * dr[static_cast<std::size_t>(g)] + c_sq[static_cast<std::size_t>(g)]);
            double cost;
            if (g == lg) {
              scat += wi * d2;
              const double rest = cg_cnt - wi;
              cost = (rest > 0.0) ? (d2 * cg_cnt / rest) : 0.0;
            } else {
              cost = d2 * cg_cnt / (cg_cnt + wi);
            }
            if (cost < best_cost) {
              best_cost = cost;
              best_g = g;
            }
          }
          nxt[static_cast<std::size_t>(i)] = best_g;
        }
      }
      b_scat[static_cast<std::size_t>(bi)] = scat;
    });
    double scatter = 0.0;
    for (i64 bi = 0; bi < s_bands; ++bi) scatter += b_scat[static_cast<std::size_t>(bi)];
    if (!(scatter < best)) break;
    best = scatter;
    former = cur;

    std::vector<i64> remap(sk, -1);
    i64 k_new = 0;
    for (i64 i = 0; i < n; ++i) remap[static_cast<std::size_t>(nxt[static_cast<std::size_t>(i)])] = 1;
    for (std::size_t g = 0; g < sk; ++g) {
      if (remap[g] > 0) remap[g] = k_new++;
    }
    for (i64 i = 0; i < n; ++i) cur[static_cast<std::size_t>(i)] = remap[static_cast<std::size_t>(nxt[static_cast<std::size_t>(i)])];
  }

  i64 k_out = 0;
  for (i64 i = 0; i < n; ++i) {
    label_out[i] = former[static_cast<std::size_t>(i)];
    if (label_out[i] >= k_out) k_out = label_out[i] + 1;
  }
  return k_out;
}

}  // namespace fissure
