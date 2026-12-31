
// --------------------------------------------------------------------- graph
// Neighbour prefixes for one ranking, or for the spread-corrected and the
// plain ranking together. dist keeps the first `columns` radii of the first
// ranking; dilation returns the mean log radius ratio of the last one.
extern "C" int fissure_ranked(const Source* sites, const double* spread, i64 k, i64 columns, u16* idx, double* dist, u16* plain, double* dilation,
                              double* saved, int threads) {
  return guard([&] {
    const i64 n = sites->n;
    Ranking want[2];
    want[0].k = want[1].k = k;
    want[0].ref_spread = want[0].query_spread = spread;
    const int wants = (spread && plain) ? 2 : 1;
    std::vector<double> logs(dilation ? static_cast<std::size_t>(n) : std::size_t{0}, 0.0);
    nearest(*sites, *sites, want, wants, threads, [&](int w, i64 i, const u32* id, const double* d2, i64) {
      u16* out = (w ? plain : idx) + i * k;
      for (i64 c = 0; c < k; ++c) out[c] = static_cast<u16>(id[c]);
      if (!w) {
        if (saved) std::copy_n(d2, k, saved + i * k);
        for (i64 c = 0; c < columns; ++c) dist[i * columns + c] = std::sqrt(d2[c]);
      }
      if (dilation && w + 1 == wants && columns > 1) {
        const double outer = std::sqrt(d2[columns - 1]);
        double s = 0.0;
        if (outer > 0.0) {
          for (i64 c = 0; c + 1 < columns; ++c) s += std::log(outer / std::sqrt(d2[c]));
        }
        logs[static_cast<std::size_t>(i)] = s;
      }
    });
    if (dilation) {
      double total = 0.0;
      for (double v : logs) total += v;
      *dilation = columns > 1 ? total / (static_cast<double>(n) * static_cast<double>(columns - 1)) : -1.0;
    }
  });
}

// The same for some rows, id[0] < id[1] < ..., of a table whose own rankings are known, in the same
// frame and with the same spreads. A row's ranking holds that of the subset wherever it has k of them.
extern "C" int fissure_ranked_among(const Source* sites, const double* spread, i64 k, i64 columns, const u16* known, i64 all, i64 stride, const i64* id,
                                    u16* idx, double* dist, double* saved, int threads) {
  return guard([&] {
    const i64 n = sites->n;
    std::vector<i32> place(static_cast<std::size_t>(all), -1);
    for (i64 i = 0; i < n; ++i) place[static_cast<std::size_t>(id[i])] = static_cast<i32>(i);
    std::vector<u8> whole(static_cast<std::size_t>(n), 0);
    parallel_for(n, 256, threads, [&](i64 a, i64 b, int) {
      Gauge gauge(*sites, *sites);
      for (i64 i = a; i < b; ++i) {
        const u16* from = known + id[i] * stride;
        u16* to = idx + i * k;
        i64 have = 0;
        for (i64 c = 0; c < stride && have < k; ++c) {
          const i32 j = place[from[c]];
          if (j >= 0) to[have++] = static_cast<u16>(j);
        }
        if (have < k) continue;
        whole[static_cast<std::size_t>(i)] = 1;
        gauge.stand(i);
        for (i64 c = 0; c < (saved ? k : columns); ++c) {
          const double d2 = gauge(to[c]) + (spread ? spread[i] + spread[to[c]] : 0.0);
          if (saved) saved[i * k + c] = d2;
          if (c < columns) dist[i * columns + c] = std::sqrt(d2);
        }
      }
    });
    std::vector<i64> rest;
    for (i64 i = 0; i < n; ++i) {
      if (!whole[static_cast<std::size_t>(i)]) rest.push_back(i);
    }
    if (rest.empty()) return;
    std::vector<u32> held;
    const Source asked = select(*sites, static_cast<i64>(rest.size()), [&](i64 i) { return rest[static_cast<std::size_t>(i)]; }, held);
    std::vector<double> own;
    if (spread) {
      for (i64 i : rest) own.push_back(spread[i]);
    }
    Ranking want;
    want.k = k + 1;  // a row finds itself among the others
    want.ref_spread = spread;
    want.query_spread = spread ? own.data() : nullptr;
    nearest(*sites, asked, &want, 1, threads, [&](int, i64 q, const u32* near, const double* d2, i64 found) {
      const i64 i = rest[static_cast<std::size_t>(q)];
      for (i64 c = 0, t = 0; c < found && t < k; ++c) {
        if (static_cast<i64>(near[c]) == i) continue;
        idx[i * k + t] = static_cast<u16>(near[c]);
        if (saved) saved[i * k + t] = d2[c];
        if (t < columns) dist[i * columns + t] = std::sqrt(d2[c]);
        ++t;
      }
    });
  });
}

extern "C" int fissure_neighbours(const Source* sites, const double* spread, i64 k, i64 columns, u16* idx, double* dist, u16* plain, double* dilation,
                                  int threads) {
  return fissure_ranked(sites, spread, k, columns, idx, dist, plain, dilation, nullptr, threads);
}

extern "C" int fissure_balance(const u16* idx, const double* dist, i64 n, i64 stride, i64 columns, double dimension, double* width,
                               i64* population, double* inverse, i64* state, int threads) {
  return guard([&] { balance(idx, dist, n, stride, columns, dimension, width, population, inverse, state, threads); });
}

// Frozen prediction scale from the first m plain radii of each site.
extern "C" int fissure_shell(const Source* sites, const u16* idx, i64 stride, i64 m, double* rho, double* tau, int threads) {
  return guard([&] {
    parallel_for(sites->n, 1024, threads, [&](i64 a, i64 b, int) {
      Gauge gauge(*sites, *sites);
      for (i64 i = a; i < b; ++i) {
        gauge.stand(i);
        const double nearest = gauge(idx[i * stride]);
        auto level = [&](i64 t) { return gauge(idx[i * stride + t]) - nearest; };
        const double shell = m % 2 ? level(m / 2) : (level(m / 2 - 1) + level(m / 2)) / 2.0;
        rho[i] = std::sqrt(nearest);
        tau[i] = std::max(shell, kEps * (nearest + kEps));
      }
    });
  });
}

extern "C" void* fissure_connections(const Source* sites, const double* spread, const i64* count, const u16* idx, i64 stride, i64 columns,
                                     const double* width, const i64* population, const double* inverse, const i64* state, const double* saved,
                                     int threads) {
  auto g = std::make_unique<Contacts>();
  const int status = guard([&] {
    build_contacts(*sites, spread, idx, stride, columns, Support{count, width, population, inverse, state}, *g, threads, saved);
  });
  return status ? nullptr : g.release();
}

extern "C" int fissure_clock(const u16* idx, const double* radii, i64 n, i64 stride, i64 pilot, double* tau, i64* active) {
  return guard([&] { *active = projected_clock(idx, radii, n, stride, pilot, tau); });
}

// Certified incremental prefix reordering under nonnegative additive |tau_i - tau_j|.
extern "C" int fissure_reorder(const Source* sites, const double* spread, i64 room, i64 pilot, u16* ids, double* radii, double* saved,
                               const double* tau, i64 need, i64* valid, i64 initial, int threads) {
  return guard([&] {
    const i64 n = sites->n;
    parallel_for(n, 128, threads, [&](i64 begin, i64 end, int) {
      Gauge gauge(*sites, *sites);
      using Item = std::pair<double, u16>;
      std::vector<Item> row;
      for (i64 i = begin; i < end; ++i) {
        if (!initial && valid[i] >= need) continue;
        double* square = saved ? saved + i * room : nullptr;
        u16* index = ids + i * room;
        const double ti = tau[i];
        const double si = spread ? spread[i] : 0.0;
        if (initial) {
          if (!square) gauge.stand(i);
          row.resize(static_cast<std::size_t>(room));
          Item last{0.0, index[room - 1]};
          for (i64 t = 0; t < room; ++t) {
            const u16 j = index[t];
            const double base = square ? square[t] : gauge(j) + (spread ? si + spread[j] : 0.0);
            last.first = base;
            row[static_cast<std::size_t>(t)] = {base + std::abs(ti - tau[j]), j};
          }
          std::sort(row.begin(), row.end());
          valid[i] = (n == room + 1) ? room : static_cast<i64>(std::upper_bound(row.begin(), row.end(), last) - row.begin());
        }
        if (valid[i] < need) {
          gauge.stand(i);
          row.clear();
          row.reserve(static_cast<std::size_t>(n - 1));
          for (i64 j = 0; j < n; ++j) {
            if (j == i) continue;
            const double base = gauge(j) + (spread ? si + spread[j] : 0.0);
            row.emplace_back(base + std::abs(ti - tau[j]), static_cast<u16>(j));
          }
          if (static_cast<i64>(row.size()) > room) std::nth_element(row.begin(), row.begin() + room, row.end());
          std::sort(row.begin(), row.begin() + room);
          valid[i] = room;
        }
        for (i64 t = 0; t < room; ++t) {
          const double d2v = row[static_cast<std::size_t>(t)].first;
          if (square) square[t] = d2v;
          index[t] = row[static_cast<std::size_t>(t)].second;
          if (t < pilot) radii[i * pilot + t] = std::sqrt(std::max(0.0, d2v));
        }
      }
    });
  });
}

extern "C" void* fissure_connections_clock(const Source* sites, const double* spread, const i64* count, const u16* idx, i64 stride, i64 columns,
                                           const double* width, const i64* population, const double* inverse, const i64* state,
                                           const double* saved, const double* tau, int threads) {
  auto g = std::make_unique<Contacts>();
  const int status = guard([&] {
    build_contacts(*sites, spread, idx, stride, columns, Support{count, width, population, inverse, state}, *g, threads, saved, tau);
  });
  return status ? nullptr : g.release();
}

extern "C" void* fissure_contacts(const Source* sites, const double* spread, const i64* count, const u16* idx, i64 stride, i64 columns,
                                  const double* width, const i64* population, const double* inverse, const i64* state, int threads) {
  return fissure_connections(sites, spread, count, idx, stride, columns, width, population, inverse, state, nullptr, threads);
}
extern "C" void fissure_contacts_view(void* handle, i64* nnz, const i64** ptr, const u16** col, const double** w, const double** v, double* clock) {
  const auto* g = static_cast<const Contacts*>(handle);
  *nnz = g->ptr[g->n];
  *ptr = g->ptr.data();
  *col = g->col.data();
  *w = g->w.data();
  *v = g->v.data();
  *clock = g->clock;
}
extern "C" void fissure_contacts_free(void* handle) { delete static_cast<Contacts*>(handle); }

// The part of the contact measure among some sites, listed in ascending order, with squared lengths times `scale`.
extern "C" void* fissure_restrict(void* handle, i64 m, const i64* site, double scale, int threads) {
  auto part = std::make_unique<Contacts>();
  const int status = guard([&] {
    const Contacts& g = *static_cast<const Contacts*>(handle);
    std::vector<i32> rank(static_cast<std::size_t>(g.n), -1);
    for (i64 t = 0; t < m; ++t) rank[static_cast<std::size_t>(site[t])] = static_cast<i32>(t);
    part->n = m;
    part->clock = g.clock;
    part->ptr.reset(m + 1);
    part->v.reset(m);
    parallel_for(m, 1024, threads, [&](i64 a, i64 b, int) {
      for (i64 t = a; t < b; ++t) {
        i64 kept = 0;
        for (i64 p = g.ptr[site[t]]; p < g.ptr[site[t] + 1]; ++p) kept += rank[g.col[p]] >= 0;
        part->ptr[t + 1] = kept;
        part->v[t] = g.v[site[t]] * scale;
      }
    });
    for (i64 t = 0; t < m; ++t) part->ptr[t + 1] += part->ptr[t];
    part->col.reset(std::max<i64>(1, part->ptr[m]));
    part->w.reset(std::max<i64>(1, part->ptr[m]));
    parallel_for(m, 1024, threads, [&](i64 a, i64 b, int) {
      for (i64 t = a; t < b; ++t) {
        i64 at = part->ptr[t];
        for (i64 p = g.ptr[site[t]]; p < g.ptr[site[t] + 1]; ++p) {
          const i32 other = rank[g.col[p]];
          if (other < 0) continue;
          part->col[at] = static_cast<u16>(other);
          part->w[at++] = g.w[p];
        }
      }
    });
  });
  return status ? nullptr : part.release();
}

// Connected components, numbered by smallest site.
extern "C" i64 fissure_components(i64 n, const i64* ptr, const u16* col, i32* labels, int threads) {
  i64 count = -1;
  guard([&] {
    const Labels z = components(Csr{n, ptr, col, nullptr}, Labels(static_cast<std::size_t>(n), 0), threads);
    std::copy(z.begin(), z.end(), labels);
    count = label_count(z);
  });
  return count;
}

// ------------------------------------------------------------------- strides
extern "C" int fissure_surroundings(i64 n, const i64* ptr, const u16* col, const double* w, const double* place, i64 d, double* mean, double* mass,
                                    double* noise, int threads) {
  return guard([&] { surroundings(Csr{n, ptr, col, w}, place, d, mean, mass, noise, threads); });
}

extern "C" int fissure_strides(i64 n, const i64* ptr, const u16* col, const double* w, const double* place, i64 d, const double* mean,
                               const double* mass, const i32* label, i64 k, double* sums, int threads) {
  return guard([&] { strides(Csr{n, ptr, col, w}, place, d, mean, mass, label, k, sums, threads); });
}

extern "C" int fissure_leads(i64 n, const i64* ptr, const u16* col, const double* w, const i32* label, i64 k, double* sums, int threads) {
  return guard([&] { leads(Csr{n, ptr, col, w}, label, k, sums, threads); });
}

extern "C" int fissure_ballot(i64 n, const i64* ptr, const u16* col, const Source* sites, const Source* rows, const i64* count, const double* near,
                              const double* width, i64 k, const i32* label, u16* owner, int threads) {
  return guard([&] { ballot(Csr{n, ptr, col, nullptr}, *sites, *rows, Voters{count, near, width, label}, k, owner, threads); });
}

extern "C" int fissure_settle(const double* place, const double* weight, i64 n, i64 d, const i64* label_in, i64* label_out, int threads) {
  return guard([&] { settle_labels(place, weight, n, d, label_in, label_out, threads); });
}
