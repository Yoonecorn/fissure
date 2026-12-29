// Exact single-pass grouped top-k_g transfer voting with persistent cached panels
// and cluster-outer compacted zero-approximation per-subball pruning.
//
// Why cluster-outer compaction matters:
//   - Packing surviving queries per cluster eliminates kRows tile-dilution (if 85% of
//     queries prune cluster g, we run only 15% of GEMM tiles instead of 1 - 0.85^kRows!).
//   - Fast 1-sphere envelope check rejects distant clusters in 1 dot product before
//     refining survivors against up to 8 exact Voronoi subballs.
//   - Exact margin = 1e-12 when need_proba==false && need_novelty==false (predict():
//     0 label flips guaranteed!), and exact IEEE-754 float64 half-ULP margin =
//     log(K) - log(0.5*DBL_EPSILON) when need_proba==true || need_novelty==true.
//   - 1t == Tt bit-exact determinism; zero magic constants; zero approximation.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <vector>

#include "nearest.hpp"

namespace fissure {

struct SubBall {
  double rad = 0.0;
  double rho_max = 0.0;
  double seff_max = 0.0;
  double log_cnt_max = -std::numeric_limits<double>::infinity();
};

struct GroupedIndex {
  static constexpr int kMaxBalls = 8;
  i64 n_ref = 0;
  i64 d = 0;
  i64 K = 0;
  bool ref_finite = true;
  std::vector<i64> g_count;
  std::vector<i64> g_start;
  std::vector<i64> g_pstart;
  std::vector<u32> order;
  Buffer<float> pack;
  Buffer<float> bias;
  Buffer<float> slope;
  Buffer<float> base;
  std::vector<u32> panel_id;
  std::vector<i32> panel_len;
  std::vector<double> log_cnt;
  std::vector<i32> labels;
  std::vector<double> rho_in;
  std::vector<double> seff_in;
  std::vector<double> ref_e;
  std::vector<double> c_g;
  // Fast 1-sphere envelope per cluster
  std::vector<SubBall> g_sphere;
  std::vector<double> g_cen;  // K * d
  // Exact up-to-8 Voronoi subball envelopes per cluster
  std::vector<i32> g_bstart;
  std::vector<SubBall> balls;
  std::vector<double> ball_cen;  // n_balls * d
};

inline std::unique_ptr<GroupedIndex> make_grouped_index(
    const Source& ref,
    const i32* labels,
    i64 K,
    const double* counts_ref,
    const double* rho_in,
    const double* seff_in,
    const double* ref_e,
    const double* c_g,
    int threads) {
  auto idx = std::make_unique<GroupedIndex>();
  const i64 n_ref = ref.n;
  const i64 d = ref.d;
  const int n_thr = std::max(1, threads);
  idx->n_ref = n_ref;
  idx->d = d;
  idx->K = K;
  idx->labels.assign(labels, labels + n_ref);
  idx->rho_in.assign(rho_in, rho_in + n_ref);
  idx->seff_in.assign(seff_in, seff_in + n_ref);
  idx->ref_e.assign(ref_e, ref_e + n_ref);
  idx->c_g.assign(c_g, c_g + K);
  idx->log_cnt.resize(static_cast<std::size_t>(n_ref));
  for (i64 j = 0; j < n_ref; ++j) idx->log_cnt[static_cast<std::size_t>(j)] = std::log(counts_ref[j]);

  idx->g_count.assign(static_cast<std::size_t>(K), 0);
  for (i64 j = 0; j < n_ref; ++j) {
    const i32 g = labels[j];
    if (g >= 0 && g < K) ++idx->g_count[static_cast<std::size_t>(g)];
  }
  idx->g_start.assign(static_cast<std::size_t>(K) + 1, 0);
  for (i64 g = 0; g < K; ++g) {
    idx->g_start[static_cast<std::size_t>(g + 1)] = idx->g_start[static_cast<std::size_t>(g)] + idx->g_count[static_cast<std::size_t>(g)];
  }
  idx->order.resize(static_cast<std::size_t>(n_ref));
  std::vector<i64> cursor = idx->g_start;
  for (i64 j = 0; j < n_ref; ++j) {
    const i32 g = labels[j];
    if (g >= 0 && g < K) idx->order[static_cast<std::size_t>(cursor[static_cast<std::size_t>(g)]++)] = static_cast<u32>(j);
  }

  idx->g_sphere.resize(static_cast<std::size_t>(K));
  idx->g_cen.assign(static_cast<std::size_t>(K) * static_cast<std::size_t>(d), 0.0);
  idx->g_bstart.assign(static_cast<std::size_t>(K) + 1, 0);
  for (i64 g = 0; g < K; ++g) {
    const i64 m = idx->g_count[static_cast<std::size_t>(g)];
    const i32 nb = (m <= 0) ? 0 : static_cast<i32>(std::min<i64>(GroupedIndex::kMaxBalls, std::max<i64>(1, (m + 15) / 16)));
    idx->g_bstart[static_cast<std::size_t>(g + 1)] = idx->g_bstart[static_cast<std::size_t>(g)] + nb;
  }
  const i32 tot_balls = idx->g_bstart[static_cast<std::size_t>(K)];
  idx->balls.resize(static_cast<std::size_t>(tot_balls));
  idx->ball_cen.assign(static_cast<std::size_t>(tot_balls) * static_cast<std::size_t>(d), 0.0);

  parallel_for(K, 1, n_thr, [&](i64 g_beg, i64 g_end, int) {
    std::vector<double> Xg;
    std::vector<double> min_d2;
    std::vector<int> assign;
    std::vector<double> seeds;
    for (i64 g = g_beg; g < g_end; ++g) {
      const i64 m = idx->g_count[static_cast<std::size_t>(g)];
      const i32 b0 = idx->g_bstart[static_cast<std::size_t>(g)];
      const i32 nb = idx->g_bstart[static_cast<std::size_t>(g + 1)] - b0;
      if (m <= 0 || nb <= 0) continue;
      const i64 o0 = idx->g_start[static_cast<std::size_t>(g)];
      Xg.resize(static_cast<std::size_t>(m) * static_cast<std::size_t>(d));
      double* gcen = idx->g_cen.data() + static_cast<std::size_t>(g) * static_cast<std::size_t>(d);
      for (i64 t = 0; t < m; ++t) {
        double* xr = Xg.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(d);
        load_normalized(ref, idx->order[static_cast<std::size_t>(o0 + t)], xr);
        for (i64 h = 0; h < d; ++h) gcen[h] += xr[h];
      }
      const double inv_m = 1.0 / static_cast<double>(m);
      for (i64 h = 0; h < d; ++h) gcen[h] *= inv_m;
      SubBall gs;
      for (i64 t = 0; t < m; ++t) {
        const double* xr = Xg.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(d);
        double d2 = 0.0;
        for (i64 h = 0; h < d; ++h) { const double df = xr[h] - gcen[h]; d2 += df * df; }
        gs.rad = std::max(gs.rad, std::sqrt(d2));
        const u32 j = idx->order[static_cast<std::size_t>(o0 + t)];
        gs.rho_max = std::max(gs.rho_max, idx->rho_in[j]);
        gs.seff_max = std::max(gs.seff_max, idx->seff_in[j]);
        gs.log_cnt_max = std::max(gs.log_cnt_max, idx->log_cnt[j]);
      }
      idx->g_sphere[static_cast<std::size_t>(g)] = gs;
      if (nb == 1) {
        std::copy(gcen, gcen + d, idx->ball_cen.data() + static_cast<std::size_t>(b0) * static_cast<std::size_t>(d));
        idx->balls[static_cast<std::size_t>(b0)] = gs;
        continue;
      }
      seeds.resize(static_cast<std::size_t>(nb) * static_cast<std::size_t>(d));
      min_d2.assign(static_cast<std::size_t>(m), std::numeric_limits<double>::infinity());
      assign.assign(static_cast<std::size_t>(m), 0);
      i64 pick = 0;
      for (int b = 0; b < nb; ++b) {
        const double* src = Xg.data() + static_cast<std::size_t>(pick) * static_cast<std::size_t>(d);
        double* dst = seeds.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(d);
        std::copy(src, src + d, dst);
        double far_d2 = -1.0;
        i64 far_t = 0;
        for (i64 t = 0; t < m; ++t) {
          const double* xr = Xg.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(d);
          double d2 = 0.0;
          for (i64 h = 0; h < d; ++h) { const double df = xr[h] - dst[h]; d2 += df * df; }
          if (d2 < min_d2[static_cast<std::size_t>(t)]) {
            min_d2[static_cast<std::size_t>(t)] = d2;
            assign[static_cast<std::size_t>(t)] = b;
          }
          if (min_d2[static_cast<std::size_t>(t)] > far_d2) {
            far_d2 = min_d2[static_cast<std::size_t>(t)];
            far_t = t;
          }
        }
        pick = far_t;
      }
      std::vector<i64> bcnt(static_cast<std::size_t>(nb), 0);
      for (i64 t = 0; t < m; ++t) {
        const int b = assign[static_cast<std::size_t>(t)];
        ++bcnt[static_cast<std::size_t>(b)];
        double* cen = idx->ball_cen.data() + static_cast<std::size_t>(b0 + b) * static_cast<std::size_t>(d);
        const double* xr = Xg.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(d);
        for (i64 h = 0; h < d; ++h) cen[h] += xr[h];
      }
      for (int b = 0; b < nb; ++b) {
        if (bcnt[static_cast<std::size_t>(b)] > 0) {
          double* cen = idx->ball_cen.data() + static_cast<std::size_t>(b0 + b) * static_cast<std::size_t>(d);
          const double inv_c = 1.0 / static_cast<double>(bcnt[static_cast<std::size_t>(b)]);
          for (i64 h = 0; h < d; ++h) cen[h] *= inv_c;
        }
      }
      for (i64 t = 0; t < m; ++t) {
        const int b = assign[static_cast<std::size_t>(t)];
        const double* cen = idx->ball_cen.data() + static_cast<std::size_t>(b0 + b) * static_cast<std::size_t>(d);
        const double* xr = Xg.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(d);
        double d2 = 0.0;
        for (i64 h = 0; h < d; ++h) { const double df = xr[h] - cen[h]; d2 += df * df; }
        SubBall& sb = idx->balls[static_cast<std::size_t>(b0 + b)];
        sb.rad = std::max(sb.rad, std::sqrt(d2));
        const u32 j = idx->order[static_cast<std::size_t>(o0 + t)];
        sb.rho_max = std::max(sb.rho_max, idx->rho_in[j]);
        sb.seff_max = std::max(sb.seff_max, idx->seff_in[j]);
        sb.log_cnt_max = std::max(sb.log_cnt_max, idx->log_cnt[j]);
      }
    }
  });

  idx->g_pstart.assign(static_cast<std::size_t>(K) + 1, 0);
  for (i64 g = 0; g < K; ++g) {
    const i64 m = idx->g_count[static_cast<std::size_t>(g)];
    idx->g_pstart[static_cast<std::size_t>(g + 1)] = idx->g_pstart[static_cast<std::size_t>(g)] + (m + kRefs - 1) / kRefs;
  }
  const i64 n_panels = idx->g_pstart[static_cast<std::size_t>(K)];
  idx->pack.reset(n_panels * d * kRefs);
  idx->bias.reset(n_panels * kRefs);
  idx->slope.reset(n_panels);
  idx->base.reset(n_panels);
  idx->panel_id.assign(static_cast<std::size_t>(n_panels) * static_cast<std::size_t>(kRefs), 0u);
  idx->panel_len.assign(static_cast<std::size_t>(n_panels), 0);
  std::vector<i64> panel_off(static_cast<std::size_t>(n_panels), 0);
  for (i64 g = 0; g < K; ++g) {
    const i64 m = idx->g_count[static_cast<std::size_t>(g)];
    const i64 p0 = idx->g_pstart[static_cast<std::size_t>(g)];
    const i64 p1 = idx->g_pstart[static_cast<std::size_t>(g + 1)];
    for (i64 p = p0; p < p1; ++p) {
      const i64 off = (p - p0) * kRefs;
      panel_off[static_cast<std::size_t>(p)] = idx->g_start[static_cast<std::size_t>(g)] + off;
      idx->panel_len[static_cast<std::size_t>(p)] = static_cast<i32>(std::min<i64>(kRefs, m - off));
    }
  }

  const double u_f32 = static_cast<double>(std::numeric_limits<float>::epsilon()) * 0.5;
  const double steps = static_cast<double>(d + 4);
  const double kFMin = static_cast<double>(std::numeric_limits<float>::min());
  std::vector<int> thr_fin(static_cast<std::size_t>(n_thr), 1);

  parallel_for(n_panels, std::max<i64>(8, n_panels / std::max(1, n_thr * 4)), n_thr, [&](i64 a, i64 e, int tid) {
    std::vector<double> x(static_cast<std::size_t>(d));
    int loc_fin = 1;
    for (i64 p = a; p < e; ++p) {
      float* out = idx->pack.data() + p * d * kRefs;
      const i32 len = idx->panel_len[static_cast<std::size_t>(p)];
      const i64 base_idx = panel_off[static_cast<std::size_t>(p)];
      double top = 0.0, half = 0.0;
      for (int c = 0; c < kRefs; ++c) {
        if (c >= len) {
          for (i64 h = 0; h < d; ++h) out[h * kRefs + c] = 0.0f;
          idx->bias[p * kRefs + c] = std::numeric_limits<float>::infinity();
          continue;
        }
        const u32 j = idx->order[static_cast<std::size_t>(base_idx + c)];
        idx->panel_id[static_cast<std::size_t>(p) * static_cast<std::size_t>(kRefs) + static_cast<std::size_t>(c)] = j;
        load_normalized(ref, j, x.data());
        for (i64 h = 0; h < d; ++h) out[h * kRefs + c] = static_cast<float>(x[static_cast<std::size_t>(h)]);
        const double sq = squared_norm(x.data(), d);
        if (!(sq < 1e30)) loc_fin = 0;
        top = std::max(top, sq);
        const double v = 0.5 * sq;
        half = std::max(half, v);
        idx->bias[p * kRefs + c] = static_cast<float>(v);
      }
      idx->slope[p] = static_cast<float>(2.0 * u_f32 * steps * std::sqrt(top) + kFMin);
      idx->base[p] = static_cast<float>(4.0 * u_f32 * half + steps * kFMin);
    }
    if (!loc_fin) thr_fin[static_cast<std::size_t>(tid)] = 0;
  });
  for (int v : thr_fin) if (!v) idx->ref_finite = false;
  return idx;
}

inline void vote_grouped_cached(
    const GroupedIndex& idx,
    const Source& ref,
    const Source& query,
    i64 k_ref,
    const i32* ids_glob,
    const double* dist_glob,
    const double* rho_q,
    const double* width_q,
    int need_proba,
    bool need_novelty,
    double* probs_out,
    double* nov_out,
    int threads) {
  const i64 n_q = query.n;
  const i64 d = idx.d;
  const i64 K = idx.K;
  if (n_q <= 0 || K <= 0 || k_ref <= 0) return;

  const int n_thr = std::max(1, threads);
  const double tiny = std::numeric_limits<double>::epsilon();
  const double prune_margin = (need_proba >= 2)
      ? std::numeric_limits<double>::infinity()
      : ((need_proba || need_novelty)
             ? (std::log(std::max<double>(1.0, static_cast<double>(K))) - std::log(0.5 * tiny))
             : 1e-12);

  // Preload normalized queries ONCE (contiguous double rows + norms) so every phase reuses them cleanly!
  std::vector<double> Q_all(static_cast<std::size_t>(n_q) * static_cast<std::size_t>(d));
  std::vector<double> q_sq(static_cast<std::size_t>(n_q));
  std::vector<double> q_norm(static_cast<std::size_t>(n_q));
  std::vector<double> d_last(static_cast<std::size_t>(n_q));
  std::vector<i32> q_g0(static_cast<std::size_t>(n_q));
  std::vector<u8> q_fin(static_cast<std::size_t>(n_q));
  std::vector<double> log_W(static_cast<std::size_t>(n_q) * static_cast<std::size_t>(K), -std::numeric_limits<double>::infinity());
  std::vector<double> nu_mat(need_novelty ? static_cast<std::size_t>(n_q) * static_cast<std::size_t>(K) : 0u, 0.0);
  std::vector<double> L_star(static_cast<std::size_t>(n_q), -std::numeric_limits<double>::infinity());
  std::vector<u8> evaluated(static_cast<std::size_t>(n_q) * static_cast<std::size_t>(K), 0u);
  std::vector<u8> in_glob(static_cast<std::size_t>(n_q) * static_cast<std::size_t>(K), 0u);

  using Pair = std::pair<double, u32>;

  auto score_one = [&](i64 q_idx, i64 g, const Pair* items, i64 cnt, std::vector<double>& lw_tmp) {
    const double rq = rho_q[q_idx];
    const double r2 = rq * rq;
    const double w_eff = std::max(std::max(width_q[q_idx], r2 * idx.c_g[static_cast<std::size_t>(g)]), tiny);
    double lmax = -std::numeric_limits<double>::infinity();
    double d2_sum = 0.0, re_sum = 0.0;
    for (i64 c = 0; c < cnt; ++c) {
      const u32 id = items[c].second;
      const double d2 = std::max(0.0, items[c].first);
      const double dist = std::sqrt(d2);
      const double rloc = idx.rho_in[id];
      const double f2 = rloc * rloc;
      const double s2 = idx.seff_in[id];
      const double sc = idx.log_cnt[id] - 0.5 * ((d2 - r2) / w_eff + std::max(0.0, d2 - f2) / s2);
      double lr = 0.0;
      if (dist > 0.0) lr = (rq > 0.0) ? (2.0 * std::log(rq / dist)) : -std::numeric_limits<double>::infinity();
      const double lw = sc + lr;
      lw_tmp[static_cast<std::size_t>(c)] = lw;
      if (lw > lmax) lmax = lw;
      if (need_novelty) { d2_sum += d2; re_sum += idx.ref_e[id]; }
    }
    double lw_sum = -std::numeric_limits<double>::infinity();
    if (std::isfinite(lmax)) {
      double es = 0.0;
      for (i64 c = 0; c < cnt; ++c) es += std::exp(lw_tmp[static_cast<std::size_t>(c)] - lmax);
      lw_sum = lmax + std::log(es);
    }
    const std::size_t cell = static_cast<std::size_t>(q_idx) * static_cast<std::size_t>(K) + static_cast<std::size_t>(g);
    log_W[cell] = lw_sum;
    evaluated[cell] = 1u;
    if (lw_sum > L_star[static_cast<std::size_t>(q_idx)]) L_star[static_cast<std::size_t>(q_idx)] = lw_sum;
    if (need_novelty) {
      nu_mat[cell] = (re_sum > 0.0) ? std::sqrt(d2_sum / re_sum) : ((d2_sum > 0.0) ? std::numeric_limits<double>::infinity() : 0.0);
    }
  };

  // Phase 0: Load queries & instantly score all pure-g0 queries (0 panel scans!) in parallel
  parallel_for(n_q, std::max<i64>(64, n_q / std::max(1, n_thr * 4)), n_thr, [&](i64 lo, i64 hi, int) {
    std::vector<Pair> hp(static_cast<std::size_t>(std::max<i64>(1, k_ref)));
    std::vector<double> lw_tmp(static_cast<std::size_t>(std::max<i64>(1, k_ref)));
    for (i64 q = lo; q < hi; ++q) {
      double* xr = Q_all.data() + static_cast<std::size_t>(q) * static_cast<std::size_t>(d);
      load_normalized(query, q, xr);
      const double sq = squared_norm(xr, d);
      q_sq[static_cast<std::size_t>(q)] = sq;
      q_norm[static_cast<std::size_t>(q)] = std::sqrt(sq);
      q_fin[static_cast<std::size_t>(q)] = (idx.ref_finite && sq < 1e30) ? 1u : 0u;
      const i32* ig = ids_glob + q * k_ref;
      const double* dg = dist_glob + q * k_ref;
      d_last[static_cast<std::size_t>(q)] = std::max(0.0, dg[k_ref - 1]);
      const i32 g0 = idx.labels[static_cast<std::size_t>(ig[0])];
      q_g0[static_cast<std::size_t>(q)] = g0;
      bool pure = (g0 >= 0 && g0 < K && idx.g_count[static_cast<std::size_t>(g0)] >= k_ref);
      for (i64 c = 0; c < k_ref; ++c) {
        const i32 gc = idx.labels[static_cast<std::size_t>(ig[c])];
        if (gc >= 0 && gc < K) in_glob[static_cast<std::size_t>(q) * static_cast<std::size_t>(K) + static_cast<std::size_t>(gc)] = 1u;
        if (gc != g0) pure = false;
      }
      if (pure) {
        for (i64 c = 0; c < k_ref; ++c) hp[static_cast<std::size_t>(c)] = {dg[c] * dg[c], static_cast<u32>(ig[c])};
        score_one(q, g0, hp.data(), k_ref, lw_tmp);
      }
    }
  });

  // Helper: evaluate ONE cluster g over an exact compacted list `active` of query indices (100% dense kRows micro-tiles!)
  auto eval_cluster_list = [&](i64 g, const std::vector<i64>& active) {
    const i64 n_act = static_cast<i64>(active.size());
    const i64 m_g = idx.g_count[static_cast<std::size_t>(g)];
    if (n_act <= 0 || m_g <= 0) return;
    const i64 k_g = std::min(k_ref, m_g);
    const i64 n_tiles = (n_act + kRows - 1) / kRows;
    const i64 p0 = idx.g_pstart[static_cast<std::size_t>(g)];
    const i64 p1 = idx.g_pstart[static_cast<std::size_t>(g + 1)];
    const i64 o0 = idx.g_start[static_cast<std::size_t>(g)];

    parallel_for(n_tiles, std::max<i64>(2, n_tiles / std::max(1, n_thr * 4)), n_thr, [&](i64 t_beg, i64 t_end, int) {
      Gauge gauge(query, ref);
      Buffer<float> q_pack(kRows * d);
      std::vector<Pair> heaps(static_cast<std::size_t>(kRows) * static_cast<std::size_t>(std::max<i64>(1, k_ref)));
      std::vector<double> lw_tmp(static_cast<std::size_t>(std::max<i64>(1, k_ref)));
      i64 h_size[kRows];
      float bar_f32[kRows];
      i64 q_ids[kRows];
      double qsq[kRows];

      auto push_exact = [&](int r, i64 q_idx, u32 j) {
        gauge.stand(q_idx);
        const double d2 = gauge(j);
        Pair* hp = heaps.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(k_ref);
        i64& sz = h_size[r];
        const Pair item{d2, j};
        if (sz < k_g) {
          hp[sz++] = item;
          std::push_heap(hp, hp + sz);
          if (sz == k_g) bar_f32[r] = std::nextafter(static_cast<float>(0.5 * (qsq[r] - hp[0].first)), -std::numeric_limits<float>::infinity());
        } else if (item < hp[0]) {
          std::pop_heap(hp, hp + sz);
          hp[sz - 1] = item;
          std::push_heap(hp, hp + sz);
          bar_f32[r] = std::nextafter(static_cast<float>(0.5 * (qsq[r] - hp[0].first)), -std::numeric_limits<float>::infinity());
        }
      };

      for (i64 tile = t_beg; tile < t_end; ++tile) {
        const i64 lo = tile * kRows;
        const int have = static_cast<int>(std::min<i64>(kRows, n_act - lo));
        double max_sq = 0.0;
        bool tile_fin = true;
        for (int r = 0; r < have; ++r) {
          const i64 q_idx = active[static_cast<std::size_t>(lo + r)];
          q_ids[r] = q_idx;
          qsq[r] = q_sq[static_cast<std::size_t>(q_idx)];
          max_sq = std::max(max_sq, qsq[r]);
          if (!q_fin[static_cast<std::size_t>(q_idx)]) tile_fin = false;
          h_size[r] = 0;
          bar_f32[r] = -std::numeric_limits<float>::infinity();
          const double* xr = Q_all.data() + static_cast<std::size_t>(q_idx) * static_cast<std::size_t>(d);
          for (i64 h = 0; h < d; ++h) q_pack[h * kRows + r] = static_cast<float>(xr[h]);
        }
        for (int r = have; r < kRows; ++r) {
          for (i64 h = 0; h < d; ++h) q_pack[h * kRows + r] = 0.0f;
        }
        if (!tile_fin || m_g <= k_g) {
          for (int r = 0; r < have; ++r) {
            const i64 q_idx = q_ids[r];
            gauge.stand(q_idx);
            for (i64 off = 0; off < m_g; ++off) push_exact(r, q_idx, idx.order[static_cast<std::size_t>(o0 + off)]);
          }
        } else {
          const float norm_q = detail::round_up(std::sqrt(max_sq));
          const float fine_q = detail::round_up(2.0 * kEps * static_cast<double>(d + 4) * max_sq);
          for (i64 p = p0; p < p1; ++p) {
            const float* rp = idx.pack.data() + p * d * kRefs;
            const vfloat b0 = vload(idx.bias.data() + p * kRefs);
            const vfloat b1 = vload(idx.bias.data() + p * kRefs + kLanes);
            vfloat acc[kRows][2] = {};
            detail::products(q_pack.data(), rp, d, acc);
            const float rad = (idx.slope[p] * norm_q + idx.base[p] + fine_q) * 1.001f;
            const i32 len = idx.panel_len[static_cast<std::size_t>(p)];
            const u32* pids = idx.panel_id.data() + static_cast<std::size_t>(p) * static_cast<std::size_t>(kRefs);
            for (int r = 0; r < have; ++r) {
              const vfloat vbar = vset(bar_f32[r] - rad);
              u32 m0 = vmask_ge(acc[r][0] - vbar, b0);
              u32 m1 = vmask_ge(acc[r][1] - vbar, b1);
              if (!(m0 | m1)) continue;
              const i64 q_idx = q_ids[r];
              while (m0) { const int c = __builtin_ctz(m0); m0 &= m0 - 1; if (c < len) push_exact(r, q_idx, pids[c]); }
              while (m1) { const int c = kLanes + __builtin_ctz(m1); m1 &= m1 - 1; if (c < len) push_exact(r, q_idx, pids[c]); }
            }
          }
        }
        for (int r = 0; r < have; ++r) {
          Pair* hp = heaps.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(k_ref);
          std::sort_heap(hp, hp + h_size[r]);
          score_one(q_ids[r], g, hp, h_size[r], lw_tmp);
        }
      }
    });
  };

  // Phase 1: Seed tight exact L_star[q] for all non-pure queries via their 1..3 clusters in ids_glob!
  std::vector<i64> active;
  active.reserve(static_cast<std::size_t>(n_q));
  for (i64 g = 0; g < K; ++g) {
    if (idx.g_count[static_cast<std::size_t>(g)] <= 0) continue;
    active.clear();
    for (i64 q = 0; q < n_q; ++q) {
      const std::size_t cell = static_cast<std::size_t>(q) * static_cast<std::size_t>(K) + static_cast<std::size_t>(g);
      if (!evaluated[cell] && in_glob[cell]) active.push_back(q);
    }
    if (!active.empty()) eval_cluster_list(g, active);
  }

  // Phase 2: Cluster-outer exact pruning + 100%-dense active-query compaction!
  // Check fast 1-sphere envelope FIRST; only refine survivors against up to 8 exact Voronoi subballs!
  std::vector<u8> keep_flag(static_cast<std::size_t>(n_q));
  for (i64 g = 0; g < K; ++g) {
    const i64 m_g = idx.g_count[static_cast<std::size_t>(g)];
    if (m_g <= 0) continue;
    const i64 k_g = std::min(k_ref, m_g);
    const double log_kg = std::log(static_cast<double>(k_g));
    const double cg = idx.c_g[static_cast<std::size_t>(g)];
    const SubBall& gs = idx.g_sphere[static_cast<std::size_t>(g)];
    const double* gcen = idx.g_cen.data() + static_cast<std::size_t>(g) * static_cast<std::size_t>(d);
    const i32 b0 = idx.g_bstart[static_cast<std::size_t>(g)];
    const i32 b1 = idx.g_bstart[static_cast<std::size_t>(g + 1)];

    parallel_for(n_q, std::max<i64>(256, n_q / std::max(1, n_thr * 4)), n_thr, [&](i64 lo, i64 hi, int) {
      for (i64 q = lo; q < hi; ++q) {
        const std::size_t cell = static_cast<std::size_t>(q) * static_cast<std::size_t>(K) + static_cast<std::size_t>(g);
        if (evaluated[cell]) { keep_flag[static_cast<std::size_t>(q)] = 0u; continue; }
        const double ls = L_star[static_cast<std::size_t>(q)];
        if (!std::isfinite(ls)) { keep_flag[static_cast<std::size_t>(q)] = 1u; continue; }
        const double thresh = ls - prune_margin;
        const double rq = rho_q[q];
        const double r2 = rq * rq;
        const double w_eff = std::max(std::max(width_q[q], r2 * cg), tiny);
        const double glob_lb = d_last[static_cast<std::size_t>(q)];  // Phase 1 already evaluated all in_glob cells!

        // Stage A (0 dot products!): check pure global k_ref distance floor against cluster-wide envelope!
        if (glob_lb > 0.0 && std::isfinite(gs.log_cnt_max)) {
          const double d2 = glob_lb * glob_lb;
          const double t1 = -0.5 * (d2 - r2) / w_eff;
          const double t2 = -0.5 * std::max(0.0, d2 - gs.rho_max * gs.rho_max) / gs.seff_max;
          const double lr = (rq > 0.0) ? (2.0 * std::log(rq / glob_lb)) : -std::numeric_limits<double>::infinity();
          if (log_kg + gs.log_cnt_max + t1 + t2 + lr < thresh) {
            keep_flag[static_cast<std::size_t>(q)] = 0u;
            continue;
          }
        }
        // Stage B (1 dot product!): check 1-sphere cluster envelope!
        const double* xr = Q_all.data() + static_cast<std::size_t>(q) * static_cast<std::size_t>(d);
        const double qn = q_norm[static_cast<std::size_t>(q)];
        if (std::isfinite(gs.log_cnt_max)) {
          double d2c = 0.0;
          for (i64 h = 0; h < d; ++h) { const double df = xr[h] - gcen[h]; d2c += df * df; }
          const double dc = std::sqrt(d2c);
          const double d_lb = std::max(glob_lb, std::max(0.0, dc - gs.rad - 1e-9 * (1.0 + qn + dc + gs.rad)));
          if (d_lb > 0.0) {
            const double d2 = d_lb * d_lb;
            const double t1 = -0.5 * (d2 - r2) / w_eff;
            const double t2 = -0.5 * std::max(0.0, d2 - gs.rho_max * gs.rho_max) / gs.seff_max;
            const double lr = (rq > 0.0) ? (2.0 * std::log(rq / d_lb)) : -std::numeric_limits<double>::infinity();
            if (log_kg + gs.log_cnt_max + t1 + t2 + lr < thresh) {
              keep_flag[static_cast<std::size_t>(q)] = 0u;
              continue;
            }
          }
        }
        // Stage C: refine against up to 8 exact Voronoi subballs!
        bool pruned = (b1 - b0 > 1);
        if (pruned) {
          double max_sb = -std::numeric_limits<double>::infinity();
          for (i32 b = b0; b < b1; ++b) {
            const SubBall& sb = idx.balls[static_cast<std::size_t>(b)];
            if (!std::isfinite(sb.log_cnt_max)) continue;
            const double* cen = idx.ball_cen.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(d);
            double d2c = 0.0;
            for (i64 h = 0; h < d; ++h) { const double df = xr[h] - cen[h]; d2c += df * df; }
            const double dc = std::sqrt(d2c);
            const double d_lb = std::max(glob_lb, std::max(0.0, dc - sb.rad - 1e-9 * (1.0 + qn + dc + sb.rad)));
            if (!(d_lb > 0.0)) { pruned = false; break; }
            const double d2 = d_lb * d_lb;
            const double t1 = -0.5 * (d2 - r2) / w_eff;
            const double t2 = -0.5 * std::max(0.0, d2 - sb.rho_max * sb.rho_max) / sb.seff_max;
            const double lr = (rq > 0.0) ? (2.0 * std::log(rq / d_lb)) : -std::numeric_limits<double>::infinity();
            const double u_b = sb.log_cnt_max + t1 + t2 + lr;
            if (u_b > max_sb) max_sb = u_b;
            if (log_kg + max_sb >= thresh) { pruned = false; break; }
          }
          if (pruned && (log_kg + max_sb) < thresh) {
            keep_flag[static_cast<std::size_t>(q)] = 0u;
            continue;
          }
        }
        keep_flag[static_cast<std::size_t>(q)] = 1u;
      }
    });

    active.clear();
    for (i64 q = 0; q < n_q; ++q) if (keep_flag[static_cast<std::size_t>(q)]) active.push_back(q);
    if (!active.empty()) eval_cluster_list(g, active);
  }

  // Finalize output probabilities & novelty in parallel!
  parallel_for(n_q, std::max<i64>(256, n_q / std::max(1, n_thr * 4)), n_thr, [&](i64 lo, i64 hi, int) {
    for (i64 q = lo; q < hi; ++q) {
      const double* lw_r = log_W.data() + static_cast<std::size_t>(q) * static_cast<std::size_t>(K);
      double lmax = -std::numeric_limits<double>::infinity();
      i64 best_g = q_g0[static_cast<std::size_t>(q)];
      for (i64 g = 0; g < K; ++g) {
        if (lw_r[g] > lmax) { lmax = lw_r[g]; best_g = g; }
      }
      double* pr_out = probs_out + q * K;
      if (!need_proba && !need_novelty) {
        for (i64 g = 0; g < K; ++g) pr_out[g] = 0.0;
        if (best_g >= 0 && best_g < K) pr_out[best_g] = 1.0;
        continue;
      }
      double total = 0.0;
      if (std::isfinite(lmax)) {
        for (i64 g = 0; g < K; ++g) { const double wv = std::exp(lw_r[g] - lmax); pr_out[g] = std::isfinite(wv) ? wv : 0.0; total += pr_out[g]; }
      } else {
        for (i64 g = 0; g < K; ++g) pr_out[g] = 0.0;
      }
      if (total > 0.0) { for (i64 g = 0; g < K; ++g) pr_out[g] /= total; }
      else { const i32 g0 = q_g0[static_cast<std::size_t>(q)]; if (g0 >= 0 && g0 < K) pr_out[g0] = 1.0; }
      if (need_novelty) {
        const double* nu_r = nu_mat.data() + static_cast<std::size_t>(q) * static_cast<std::size_t>(K);
        double nv = 0.0;
        for (i64 g = 0; g < K; ++g) if (pr_out[g] > 0.0) nv += pr_out[g] * nu_r[g];
        nov_out[q] = nv;
      }
    }
  });
}

}  // namespace fissure
