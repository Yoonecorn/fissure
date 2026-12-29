
// ---------------------------------------------------------------- neighbours
// The k nearest references of every query. Both sources share a location and a
// unit; one table searched against itself leaves every row out of its own list.
extern "C" int fissure_nearest(const Source* ref, const Source* query, const double* spread, i64 k, i32* idx, double* d2, int threads) {
  return guard([&] {
    Ranking want;
    want.k = k;
    want.ref_spread = spread;
    if (ref == query) want.query_spread = spread;
    nearest(*ref, *query, &want, 1, threads, [&](int, i64 i, const u32* id, const double* dist, i64 found) {
      for (i64 c = 0; c < found; ++c) {
        idx[i * k + c] = static_cast<i32>(id[c]);
        d2[i * k + c] = dist[c];
      }
    });
  });
}
// Whether the machine has a CUDA driver, and whether a device can be used; the
// second call opens it.
extern "C" int fissure_driver() { return detail::Driver().open(); }
extern "C" int fissure_gpu() { return Gpu::get() != nullptr; }
extern "C" void fissure_gpu_always(int always) {
  gpu_price = always ? 0.0 : 1e11;
  gpu_trip = always ? 0.0 : 1e10;
}
extern "C" void fissure_gpu_tally(i64* out) {
  for (int i = 0; i < 4; ++i) out[i] = gpu_tally[i].exchange(0);
}

// Persistent single-pass grouped top-k_g transfer voting index with exact per-subball pruning.
extern "C" void* fissure_grouped_create(
    const Source* ref, const i32* labels, i64 K,
    const double* counts_ref, const double* rho_in, const double* seff_in, const double* ref_e, const double* c_g,
    int threads) {
  std::unique_ptr<GroupedIndex> h;
  const int st = guard([&] { h = make_grouped_index(*ref, labels, K, counts_ref, rho_in, seff_in, ref_e, c_g, threads); });
  return st ? nullptr : h.release();
}
extern "C" void fissure_grouped_free(void* handle) { delete static_cast<GroupedIndex*>(handle); }
extern "C" int fissure_grouped_vote(
    const void* handle, const Source* ref, const Source* query, i64 k_ref,
    const i32* ids_glob, const double* dist_glob, const double* rho_q, const double* width_q,
    i64 need_proba, i64 need_novelty, double* probs_out, double* nov_out, int threads) {
  return guard([&] {
    vote_grouped_cached(*static_cast<const GroupedIndex*>(handle), *ref, *query, k_ref,
                        ids_glob, dist_glob, rho_q, width_q, static_cast<int>(need_proba), need_novelty != 0, probs_out, nov_out, threads);
  });
}
