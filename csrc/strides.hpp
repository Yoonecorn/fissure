// How far the surroundings of the two ends of a contact lie apart.
#pragma once
#include "moving.hpp"

namespace fissure {

// Mean place of the contacts of every site and their weight, the site itself
// left out, and the expected squared error of that mean.
inline void surroundings(const Csr& g, const double* place, i64 d, double* mean, double* mass, double* noise, int threads) {
  parallel_for(g.n, 256, threads, [&](i64 a, i64 b, int) {
    for (i64 i = a; i < b; ++i) {
      double* u = mean + i * d;
      std::fill_n(u, d, 0.0);
      double total = 0.0, error = 0.0;
      for (i64 p = g.ptr[i]; p < g.ptr[i + 1]; ++p) {
        if (g.col[p] == i) continue;
        const double w = g.w[p];
        const double* x = place + i64{g.col[p]} * d;
        for (i64 h = 0; h < d; ++h) u[h] += w * x[h];
        total += w;
      }
      if (total > 0.0) {
        for (i64 h = 0; h < d; ++h) u[h] /= total;
        for (i64 p = g.ptr[i]; p < g.ptr[i + 1]; ++p) {
          if (g.col[p] == i) continue;
          const double* x = place + i64{g.col[p]} * d;
          double square = 0.0;
          for (i64 h = 0; h < d; ++h) square += (x[h] - u[h]) * (x[h] - u[h]);
          error += g.w[p] / total * (g.w[p] / total) * square;
        }
      }
      mass[i] = total;
      noise[i] = error;
    }
  });
}

// Sums over the contacts between every two labels, four tables of k x k: their
// weight, and with it the squared difference between the surroundings of both
// ends, the part along the contact and the part across it, and the squared
// length of the contact. Both surroundings are made of the same few places,
// whose scatter about the middle of them is taken off either part. A pair is
// measured once and counts for both directions.
inline void strides(const Csr& g, const double* place, i64 d, const double* mean, const double* mass, const i32* label, i64 k, double* sums,
                    int threads) {
  constexpr i64 kChunk = 4096;  // sites whose contacts are measured before their sums are taken, in order
  std::fill_n(sums, 4 * k * k, 0.0);
  double *weight = sums, *along = weight + k * k, *across = along + k * k, *length = across + k * k;
  std::vector<double> part;
  for (i64 first = 0; first < g.n; first += kChunk) {
    const i64 last = std::min(g.n, first + kChunk), base = g.ptr[first];
    part.resize(static_cast<std::size_t>(3 * (g.ptr[last] - base)));
    parallel_for(last - first, 16, threads, [&](i64 a, i64 b, int) {
      std::vector<double> scratch(static_cast<std::size_t>(4 * d));
      double *step = scratch.data(), *turn = step + d, *middle = turn + d, *gap = middle + d;
      for (i64 i = first + a; i < first + b; ++i) {
        for (i64 p = g.ptr[i]; p < g.ptr[i + 1]; ++p) {
          const i64 j = g.col[p];
          if (j <= i) continue;
          const double *x = place + i * d, *y = place + j * d, *u = mean + i * d, *v = mean + j * d;
          for (i64 h = 0; h < d; ++h) {
            step[h] = x[h] - y[h];
            turn[h] = u[h] - v[h];
            middle[h] = 0.5 * (u[h] + v[h]);
          }
          double noise = 0.0, aligned = 0.0;
          for (i64 q = g.ptr[i], r = g.ptr[j]; q < g.ptr[i + 1] || r < g.ptr[j + 1];) {
            const i64 left = q < g.ptr[i + 1] ? i64{g.col[q]} : g.n, right = r < g.ptr[j + 1] ? i64{g.col[r]} : g.n;
            const i64 l = std::min(left, right);
            double share = 0.0;
            if (left == l) share += l != i ? g.w[q] / mass[i] : 0.0, ++q;
            if (right == l) share -= l != j ? g.w[r] / mass[j] : 0.0, ++r;
            if (share == 0.0) continue;
            for (i64 h = 0; h < d; ++h) gap[h] = place[l * d + h] - middle[h];
            const double lean = dot(gap, step, d);
            noise += share * share * squared_norm(gap, d);
            aligned += share * share * lean * lean;
          }
          const double square = squared_norm(step, d), lean = dot(turn, step, d);
          double* out = part.data() + 3 * (p - base);
          out[0] = square > 0.0 ? (lean * lean - aligned) / square : 0.0;
          out[1] = squared_norm(turn, d) - noise - out[0];
          out[2] = square;
        }
      }
    });
    for (i64 i = first; i < last; ++i) {
      for (i64 p = g.ptr[i]; p < g.ptr[i + 1]; ++p) {
        const i64 j = g.col[p];
        if (j <= i) continue;
        const double* in = part.data() + 3 * (p - base);
        for (const i64 at : {label[i] * k + label[j], label[j] * k + label[i]}) {
          weight[at] += g.w[p];
          along[at] += g.w[p] * in[0];
          across[at] += g.w[p] * in[1];
          length[at] += g.w[p] * in[2];
        }
      }
    }
  }
}

// Sums over the contacts between every two labels, two tables of k x k: with
// their weight, how far both ends lead across, that is the shares that they
// have of their contacts with the label of the other, added; and its square.
inline void leads(const Csr& g, const i32* label, i64 k, double* sums, int threads) {
  constexpr i64 kChunk = 4096;
  std::fill_n(sums, 2 * k * k, 0.0);
  double *once = sums, *twice = once + k * k;
  // The labels among the contacts of every site and their shares, from the place where its contacts begin.
  Buffer<i32> with(g.ptr[g.n]);
  Buffer<double> share(g.ptr[g.n]);
  Buffer<i64> found(g.n);
  parallel_for(g.n, 256, threads, [&](i64 a, i64 b, int) {
    std::vector<double> tally(static_cast<std::size_t>(k), 0.0);
    for (i64 i = a; i < b; ++i) {
      double mass = 0.0;
      i64 end = g.ptr[i];
      for (i64 p = g.ptr[i]; p < g.ptr[i + 1]; ++p) {
        if (g.col[p] == i || !(g.w[p] > 0.0)) continue;
        double& t = tally[static_cast<std::size_t>(label[g.col[p]])];
        if (t == 0.0) with[end++] = label[g.col[p]];
        t += g.w[p];
        mass += g.w[p];
      }
      for (i64 q = g.ptr[i]; q < end; ++q) {
        share[q] = tally[static_cast<std::size_t>(with[q])] / mass;
        tally[static_cast<std::size_t>(with[q])] = 0.0;
      }
      found[i] = end;
    }
  });
  const auto lead = [&](i64 i, i32 other) {
    i64 q = g.ptr[i];
    while (q < found[i] && with[q] != other) ++q;
    return q < found[i] ? share[q] : 0.0;
  };
  std::vector<double> part;
  for (i64 first = 0; first < g.n; first += kChunk) {
    const i64 last = std::min(g.n, first + kChunk), base = g.ptr[first];
    part.resize(static_cast<std::size_t>(g.ptr[last] - base));
    parallel_for(last - first, 64, threads, [&](i64 a, i64 b, int) {
      for (i64 i = first + a; i < first + b; ++i) {
        for (i64 p = g.ptr[i]; p < g.ptr[i + 1]; ++p) {
          const i64 j = g.col[p];
          if (j > i && label[i] != label[j]) part[static_cast<std::size_t>(p - base)] = lead(i, label[j]) + lead(j, label[i]);
        }
      }
    });
    for (i64 i = first; i < last; ++i) {
      for (i64 p = g.ptr[i]; p < g.ptr[i + 1]; ++p) {
        const i64 j = g.col[p];
        if (j <= i || label[i] == label[j]) continue;
        const double s = part[static_cast<std::size_t>(p - base)];
        for (const i64 at : {label[i] * k + label[j], label[j] * k + label[i]}) {
          once[at] += g.w[p] * s;
          twice[at] += g.w[p] * s * s;
        }
      }
    }
  }
}

}  // namespace fissure
