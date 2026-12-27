// The site that speaks for every row, where one site stands for many.
#pragma once
#include "gpu.hpp"
#include "moving.hpp"

namespace fissure {

// What a site tells the rows that ask it.
struct Voters {
  const i64* count;     // rows that it stands for
  const double* near;   // squared distance to its nearest neighbour
  const double* width;  // how much farther, squared, its neighbours lie
  const i32* label;
};

// A site is the mean of its rows. Where two populations meet it may hold rows
// of both, and the nearest site is often one of the wrong side, while most
// sites nearby are of the right one. So a row asks the k nearest sites, each
// with the weight that it has for a new row, and adopts the nearest one with
// the label that most of the weight is for. A row has no voice of its own: its
// site speaks as the mean of its other m - 1 rows, from which the row is
// m / (m - 1) times as far. A row alone is its site, and where all contacts of
// a site have its label, its rows have nothing to ask.
inline void ballot(const Csr& g, const Source& sites, const Source& rows, const Voters& v, i64 k, u16* owner, int threads) {
  std::vector<char> mixed(static_cast<std::size_t>(g.n));
  parallel_for(g.n, 1024, threads, [&](i64 a, i64 b, int) {
    for (i64 s = a; s < b; ++s)
      mixed[static_cast<std::size_t>(s)] = v.count[s] > 1 && std::any_of(g.col + g.ptr[s], g.col + g.ptr[s + 1], [&](u16 t) { return v.label[t] != v.label[s]; });
  });
  std::vector<u32> asks, index;
  for (i64 i = 0; i < rows.n; ++i) {
    if (!mixed[owner[i]]) continue;
    asks.push_back(static_cast<u32>(i));
    index.push_back(rows.index ? rows.index[i] : static_cast<u32>(i));
  }
  if (asks.empty()) return;
  Source some = rows;
  some.n = static_cast<i64>(asks.size());
  some.index = index.data();
  Ranking want;
  want.k = std::min(g.n, k + 1);
  nearest(sites, some, &want, 1, threads, [&](int, i64 q, const u32* id, const double* d2, i64 count) {
    thread_local std::vector<std::pair<double, i64>> found;
    thread_local std::vector<double> weight;
    const i64 i = asks[static_cast<std::size_t>(q)], own = owner[i];
    found.clear();
    for (i64 c = 0; c < count; ++c) {
      const double m = static_cast<double>(v.count[id[c]]), farther = id[c] == own ? m / (m - 1.0) : 1.0;
      found.emplace_back(d2[c] * farther * farther, id[c]);
    }
    std::sort(found.begin(), found.end());
    const std::size_t n = std::min(static_cast<std::size_t>(k), found.size());
    const double first = found[0].first, half = 0.5 * (found[(n - 1) / 2].first + found[n / 2].first) - first;
    const double scale = std::max(half, kEps * (first + kEps));
    weight.resize(n);
    double top = -kInf;
    for (std::size_t t = 0; t < n; ++t) {
      const auto [square, j] = found[t];
      const double w = std::log(static_cast<double>(v.count[j] - (j == own))) -
                       0.5 * ((square - first) / scale + std::max(0.0, square - v.near[j]) / v.width[j]);
      weight[t] = w;
      top = std::max(top, w);
    }
    for (std::size_t t = 0; t < n; ++t) weight[t] = std::exp(weight[t] - top) * (found[t].first > 0.0 ? first / found[t].first : 1.0);
    double best = -1.0;
    for (std::size_t t = 0; t < n; ++t) {
      if (weight[t] < 0.0) continue;  // its label has been counted
      const i32 label = v.label[found[t].second];
      double sum = 0.0;
      for (std::size_t u = t; u < n; ++u) {
        if (v.label[found[u].second] != label) continue;
        sum += weight[u];
        weight[u] = -1.0;
      }
      if (sum > best) {
        best = sum;
        owner[i] = static_cast<u16>(found[t].second);
      }
    }
  });
}

}  // namespace fissure
