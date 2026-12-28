#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

#include "base.hpp"

namespace fissure {

inline double log_span(double small, double large) {
  if (small == large) return 0.0;
  if (!(small > 0.0)) return std::numeric_limits<double>::infinity();
  const double ratio = (large - small) / small;
  const double s = std::log1p(ratio);
  return std::isinf(s) ? (std::log(large) - std::log(small)) : s;
}

// Resolution lifetimes from empty intervals in sorted nearest-to-outer pilot step measurements.
// Matches _interval_weights(lower, upper) in pure binary64 with zero magic constants.
inline bool interval_clock_weights(const double* lower_in, const double* upper_in, i64 m,
                                   std::vector<double>& weights, std::vector<double>& levels, double& root_unresolved) {
  weights.assign(static_cast<std::size_t>(std::max<i64>(0, m - 1)), 0.0);
  levels.clear();
  levels.push_back(1.0);
  root_unresolved = 1.0;
  if (m < 4) return false;

  std::vector<double> lower(lower_in, lower_in + m);
  std::sort(lower.begin(), lower.end());
  // upper_in is already sorted ascending (outer radii in order).
  std::vector<i64> gaps;
  std::vector<double> span;
  for (i64 j = 1; j < m; ++j) {
    if (upper_in[j - 1] < lower[static_cast<std::size_t>(j)]) {
      gaps.push_back(j);
      span.push_back(log_span(upper_in[j - 1], lower[static_cast<std::size_t>(j)]));
    }
  }
  if (gaps.empty()) return false;

  struct Frame { i64 a; i64 b; double parent; };
  std::vector<Frame> pending;
  pending.push_back({0, m, 1.0});
  bool any_pos = false;

  while (!pending.empty()) {
    const Frame f = pending.back();
    pending.pop_back();
    const auto it_first = std::lower_bound(gaps.begin(), gaps.end(), f.a + 2);
    const auto it_last = std::lower_bound(gaps.begin(), gaps.end(), f.b - 1);
    if (it_first >= it_last) continue;

    const std::size_t first = static_cast<std::size_t>(it_first - gaps.begin());
    const std::size_t last = static_cast<std::size_t>(it_last - gaps.begin());
    double best = -1.0;
    i64 best_cut = -1;
    const double lo_end = lower[static_cast<std::size_t>(f.a)];
    const double hi_end = upper_in[f.b - 1];
    for (std::size_t idx = first; idx < last; ++idx) {
      const i64 j = gaps[idx];
      const double length = span[idx];
      const double left = log_span(lo_end, upper_in[j - 1]);
      const double right = log_span(lower[static_cast<std::size_t>(j)], hi_end);
      auto side_ev = [&](i64 deg, double ext) -> double {
        if (ext == 0.0) return length > 0.0 ? std::numeric_limits<double>::infinity() : 0.0;
        if (std::isinf(ext)) return 0.0;
        return static_cast<double>(deg) * std::log1p(length / ext);
      };
      const double ev = std::min(side_ev(j - f.a - 1, left), side_ev(f.b - j - 1, right));
      if (ev > best) {
        best = ev;
        best_cut = j;
      }
    }
    if (!(best > 0.0) || best_cut < 0) continue;
    const double tail = std::exp(-best);
    const double log_cdf = (tail <= 0.5) ? std::log1p(-tail) : std::log(-std::expm1(-best));
    const double log_chance = static_cast<double>(f.b - f.a - 3) * log_cdf;
    if (f.a == 0 && f.b == m) root_unresolved = -std::expm1(log_chance);
    const double chance = f.parent * std::exp(log_chance);
    if (chance > 0.0) {
      weights[static_cast<std::size_t>(best_cut - 1)] = chance;
      levels.push_back(chance);
      any_pos = true;
      pending.push_back({f.a, best_cut, chance});
      pending.push_back({best_cut, f.b, chance});
    }
  }
  return any_pos;
}

inline void project_interval_times(const std::vector<double>& s2, const std::vector<double>& weights,
                                   std::vector<double>& levels, std::vector<double>& out_sorted) {
  const i64 m = static_cast<i64>(s2.size());
  out_sorted.assign(static_cast<std::size_t>(m), 0.0);
  std::sort(levels.begin(), levels.end());
  levels.erase(std::unique(levels.begin(), levels.end()), levels.end());
  double prev = 0.0;
  for (double u : levels) {
    const double du = u - prev;
    if (du > 0.0) {
      i64 start = 0;
      while (start < m) {
        i64 stop = start + 1;
        while (stop < m && weights[static_cast<std::size_t>(stop - 1)] < u) ++stop;
        double sum = 0.0;
        for (i64 k = start; k < stop; ++k) sum += s2[static_cast<std::size_t>(k)];
        const double mean = sum / static_cast<double>(stop - start);
        for (i64 k = start; k < stop; ++k) out_sorted[static_cast<std::size_t>(k)] += du * mean;
        start = stop;
      }
    }
    prev = u;
  }
}

// Compute projected diffusion clock tau[0..n-1] on connected components of the pilot k-NN graph.
// Returns 1 if any component has a non-constant clock (max > min), 0 otherwise (zero-overhead fast path).
inline i64 projected_clock(const u16* idx, const double* radii, i64 n, i64 stride, i64 pilot, double* tau) {
  std::fill(tau, tau + n, 0.0);
  if (n < 4 || pilot < 1) return 0;

  // Union-find connected components of the undirected pilot graph.
  std::vector<i64> parent(static_cast<std::size_t>(n));
  std::iota(parent.begin(), parent.end(), i64{0});
  auto find = [&](i64 a) {
    while (parent[static_cast<std::size_t>(a)] != a) {
      parent[static_cast<std::size_t>(a)] = parent[static_cast<std::size_t>(parent[static_cast<std::size_t>(a)])];
      a = parent[static_cast<std::size_t>(a)];
    }
    return a;
  };
  for (i64 i = 0; i < n; ++i) {
    const u16* row = idx + i * stride;
    for (i64 t = 0; t < pilot; ++t) {
      i64 a = find(i), b = find(static_cast<i64>(row[t]));
      if (a != b) parent[static_cast<std::size_t>(b)] = a;
    }
  }

  std::vector<i64> head(static_cast<std::size_t>(n), -1);
  std::vector<i64> next(static_cast<std::size_t>(n), -1);
  for (i64 i = n - 1; i >= 0; --i) {
    const i64 r = find(i);
    next[static_cast<std::size_t>(i)] = head[static_cast<std::size_t>(r)];
    head[static_cast<std::size_t>(r)] = i;
  }

  std::vector<i64> members;
  std::vector<double> r_lo, r_hi, s2, weights, levels, vals;
  i64 active = 0;

  for (i64 r = 0; r < n; ++r) {
    if (head[static_cast<std::size_t>(r)] < 0) continue;
    members.clear();
    for (i64 i = head[static_cast<std::size_t>(r)]; i >= 0; i = next[static_cast<std::size_t>(i)]) {
      members.push_back(i);
    }
    const i64 m = static_cast<i64>(members.size());
    if (m < 4) continue;

    std::stable_sort(members.begin(), members.end(), [&](i64 a, i64 b) {
      return radii[a * pilot + (pilot - 1)] < radii[b * pilot + (pilot - 1)];
    });
    r_lo.resize(static_cast<std::size_t>(m));
    r_hi.resize(static_cast<std::size_t>(m));
    s2.resize(static_cast<std::size_t>(m));
    for (i64 t = 0; t < m; ++t) {
      const i64 id = members[static_cast<std::size_t>(t)];
      r_lo[static_cast<std::size_t>(t)] = radii[id * pilot];
      const double rv = radii[id * pilot + (pilot - 1)];
      r_hi[static_cast<std::size_t>(t)] = rv;
      s2[static_cast<std::size_t>(t)] = rv * rv;
    }

    double root_unres = 1.0;
    if (!interval_clock_weights(r_lo.data(), r_hi.data(), m, weights, levels, root_unres)) continue;
    project_interval_times(s2, weights, levels, vals);

    const double base_v = vals[0];
    bool varied = false;
    for (i64 t = 0; t < m; ++t) {
      const double shifted = vals[static_cast<std::size_t>(t)] - base_v;
      tau[members[static_cast<std::size_t>(t)]] = shifted;
      if (shifted != 0.0) varied = true;
    }
    if (varied) active = 1;
  }
  return active;
}

// Landmark-level projected diffusion clock from nearest & outer pilot radii (m x 2 or m x pilot).
// Uses absolute projected times (preserving the unresolved root common term!) for D16 streaming landmark assignment.
inline i64 landmark_clock(const double* r_first, const double* r_outer, i64 m, double* tau) {
  std::fill(tau, tau + m, 0.0);
  if (m < 4) return 0;
  std::vector<i64> order(static_cast<std::size_t>(m));
  std::iota(order.begin(), order.end(), i64{0});
  std::stable_sort(order.begin(), order.end(), [&](i64 a, i64 b) { return r_outer[a] < r_outer[b]; });
  std::vector<double> r_lo(static_cast<std::size_t>(m)), r_hi(static_cast<std::size_t>(m)), s2(static_cast<std::size_t>(m));
  for (i64 t = 0; t < m; ++t) {
    const i64 id = order[static_cast<std::size_t>(t)];
    r_lo[static_cast<std::size_t>(t)] = r_first[id];
    const double rv = r_outer[id];
    r_hi[static_cast<std::size_t>(t)] = rv;
    s2[static_cast<std::size_t>(t)] = rv * rv;
  }
  std::vector<double> weights, levels, vals;
  double root_unres = 1.0;
  if (!interval_clock_weights(r_lo.data(), r_hi.data(), m, weights, levels, root_unres)) return 0;
  project_interval_times(s2, weights, levels, vals);
  bool varied = false;
  for (i64 t = 0; t < m; ++t) {
    tau[order[static_cast<std::size_t>(t)]] = vals[static_cast<std::size_t>(t)];
    if (vals[static_cast<std::size_t>(t)] != vals[0]) varied = true;
  }
  return varied ? 1 : 0;
}

}  // namespace fissure
