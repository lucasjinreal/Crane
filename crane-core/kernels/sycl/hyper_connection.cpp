// Hyper-connection mixer kernels (Qwen4-Exp) for the Intel SYCL backend,
// driven by `ops/hyper_connection.rs`. Built into `libcrane_gdn_sycl.so` by
// `crane-core/build.rs` (icpx, `--features sycl` only).
//
// The residual is `groups` parallel streams of `group` values per row
// (`[rows, groups * group]`). Each entry point replaces a chain of small
// candle ops that decode runs 97 times per token; all accumulate in f32.
#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>

namespace {

enum { OUT_F32 = 0, OUT_F16 = 1 };

inline float sigmoidf(float x) { return 1.f / (1.f + sycl::exp(-x)); }

// out = x / rms(x over each group) * alpha[g], one work-group per (row, group).
// `alpha` is f32, rounded through T as the op chain's cast to T did. With
// `block` set, x is first the combine of the previous block's output into the
// streams (see `combine_launch`), written to `streams_out`.
template <typename T>
void norm_launch(sycl::queue &q, const T *x, const float *alpha, T *out, int rows, int groups,
                 int group, float eps, const T *block, const T *logits, float scale,
                 T *streams_out) {
  constexpr int WG = 256;
  q.parallel_for(sycl::nd_range<1>(size_t(rows) * groups * WG, WG), [=](sycl::nd_item<1> it) {
    const size_t rg = it.get_group_linear_id();
    const int g = int(rg % size_t(groups));
    const T *xr = x + rg * group;
    if (block != nullptr) {
      const size_t r = rg / size_t(groups);
      const float w = 2.f * sigmoidf(static_cast<float>(logits[rg]) * scale);
      T *so = streams_out + rg * group;
      for (int j = int(it.get_local_linear_id()); j < group; j += WG) {
        so[j] = static_cast<T>(static_cast<float>(xr[j]) +
                               static_cast<float>(block[r * group + j]) * w);
      }
      // Each work-item reads back only the values it wrote.
      xr = so;
    }
    float ss = 0.f;
    for (int j = int(it.get_local_linear_id()); j < group; j += WG) {
      const float v = static_cast<float>(xr[j]);
      ss += v * v;
    }
    ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
    const float inv = sycl::rsqrt(ss / float(group) + eps);
    const float *a = alpha + size_t(g) * group;
    T *o = out + rg * group;
    for (int j = int(it.get_local_linear_id()); j < group; j += WG) {
      o[j] = static_cast<T>(static_cast<float>(xr[j]) * inv *
                            static_cast<float>(static_cast<T>(a[j])));
    }
  });
}

// out[r, j] = silu(low[r, j] * scale).
template <typename T>
void low_launch(sycl::queue &q, const T *low, T *out, size_t n, float scale) {
  q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
    const float v = static_cast<float>(low[i]) * scale;
    out[i] = static_cast<T>(v * sigmoidf(v));
  });
}

// out[r, j] = mean over g of sigmoid(gate[r, g, j]) * normed[r, g, j].
template <typename T>
void mix_launch(sycl::queue &q, const T *gate, const T *normed, T *out, int rows, int groups,
                int group) {
  q.parallel_for(sycl::range<2>(size_t(rows), size_t(group)), [=](sycl::id<2> idx) {
    const size_t r = idx[0];
    const size_t j = idx[1];
    const size_t base = r * size_t(groups) * group + j;
    float acc = 0.f;
    for (int g = 0; g < groups; ++g) {
      const size_t k = base + size_t(g) * group;
      acc += sigmoidf(static_cast<float>(gate[k])) * static_cast<float>(normed[k]);
    }
    out[r * group + j] = static_cast<T>(acc / float(groups));
  });
}

// out[r, g, j] = streams[r, g, j] + block[r, j] * 2 * sigmoid(logits[r, g] * scale).
template <typename T>
void combine_launch(sycl::queue &q, const T *streams, const T *block, const T *logits, T *out,
                    int rows, int groups, int group, float scale) {
  q.parallel_for(sycl::range<3>(size_t(rows), size_t(groups), size_t(group)),
                 [=](sycl::id<3> idx) {
                   const size_t r = idx[0], g = idx[1], j = idx[2];
                   const float w =
                       2.f * sigmoidf(static_cast<float>(logits[r * groups + g]) * scale);
                   const size_t k = (r * groups + g) * group + j;
                   out[k] = static_cast<T>(static_cast<float>(streams[k]) +
                                           static_cast<float>(block[r * group + j]) * w);
                 });
}

// ---- Q8_0 mat-vec, as the candle fork's `candle_sycl_mmvq_q8_one` -----------
// The mixer's projections are Q8_0 in released GGUFs. These copy the fork's
// arithmetic operation for operation (activation quantized per 32 with an f32
// scale, integer block dots, each row's block partials summed in order, one
// rounding to T), so the fused mixer matches the op chain bit for bit.

constexpr int QK = 32;
#pragma pack(push, 1)
struct BQ8_0 {
  sycl::half d;
  int8_t qs[QK];
};
#pragma pack(pop)

// Quantize activation block `i` of `act` into `y` and its scale `*d`
// (`quantize_block<QK>` in the fork's mmvq.cpp).
template <typename T> inline void q8_block(const T *act, size_t i, int8_t *y, float *d) {
  float x[QK];
  for (int j = 0; j < QK; ++j) x[j] = static_cast<float>(act[i * QK + j]);
  float amax = 0.f;
  for (int j = 0; j < QK; ++j) amax = sycl::fmax(amax, sycl::fabs(x[j]));
  float dq = amax / 127.f;
  float id_ = dq != 0.f ? 1.f / dq : 0.f;
  for (int j = 0; j < QK; ++j) y[j] = (int8_t)sycl::round(x[j] * id_);
  *d = dq;
}

// One Q8_0 weight block against one quantized activation block (`dot_blk`).
inline float q8_dot(const BQ8_0 &x, const int8_t *y, float d) {
  const uint16_t *q = reinterpret_cast<const uint16_t *>(x.qs); // 16 x u16 = 32 B
  int32_t sum = 0;
  for (int w = 0; w < 16; ++w) {
    uint32_t v = q[w];
    sum += (int)(int8_t)(v & 0xFF) * (int)y[2 * w];
    sum += (int)(int8_t)((v >> 8) & 0xFF) * (int)y[2 * w + 1];
  }
  return (float)x.d * d * (float)sum;
}

constexpr int MV_WG = 256;

// Quantize `k` values of `act` into the work-group's `q8` / `d8`.
template <typename T>
inline void q8_quantize_wg(sycl::nd_item<1> it, const T *act, size_t nblk, int8_t *q8, float *d8) {
  for (size_t i = it.get_local_linear_id(); i < nblk; i += MV_WG) {
    q8_block(act, i, q8 + i * QK, d8 + i);
  }
  sycl::group_barrier(it.get_group());
}

// The mixer's down projection, its injection logits and the scaled SiLU, for
// one row: `low[i] = silu(scale * (T)(down_i . normed))` for the `n_down`
// rows of `w_down`, then `logits[i] = (T)(inject_i . normed)` for the
// `n_inj` rows of `w_inj` (none when null). Replaces two mat-vecs (three
// launches each before the fork's single-launch kernel) and `low_launch`.
template <typename T>
void down_low_launch(sycl::queue &q, const T *normed, const BQ8_0 *w_down, int n_down,
                     const BQ8_0 *w_inj, int n_inj, int k, float scale, T *low, T *logits) {
  const size_t nblk = size_t(k) / QK;
  const size_t rows = std::clamp<size_t>(2048 / nblk, 1, 64);
  const size_t total = size_t(n_down) + size_t(w_inj != nullptr ? n_inj : 0);
  const size_t groups = (total + rows - 1) / rows;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<int8_t, 1> sq(sycl::range<1>(k), h);
    sycl::local_accessor<float, 1> sd(sycl::range<1>(nblk), h);
    sycl::local_accessor<float, 1> part(sycl::range<1>(rows * nblk), h);
    h.parallel_for(sycl::nd_range<1>(groups * MV_WG, MV_WG), [=](sycl::nd_item<1> it) {
      q8_quantize_wg(it, normed, nblk, &sq[0], &sd[0]);
      const size_t row0 = it.get_group_linear_id() * rows;
      const size_t nr = sycl::min(rows, total - row0);
      // A work-group's rows may straddle the two matrices: index each row
      // in its own one through `part`'s per-row layout.
      const size_t lid = it.get_local_linear_id();
      for (size_t p = lid; p < nr * nblk; p += MV_WG) {
        const size_t r = p / nblk, b = p - r * nblk;
        const size_t row = row0 + r;
        const BQ8_0 &blk = row < size_t(n_down) ? w_down[row * nblk + b]
                                                : w_inj[(row - n_down) * nblk + b];
        part[p] = q8_dot(blk, &sq[0] + b * QK, sd[b]);
      }
      sycl::group_barrier(it.get_group());
      if (lid < nr) {
        float acc = 0.f;
        for (size_t b = 0; b < nblk; ++b) acc += part[lid * nblk + b];
        const size_t row = row0 + lid;
        const T rounded = static_cast<T>(acc);
        if (row < size_t(n_down)) {
          const float v = static_cast<float>(rounded) * scale;
          low[row] = static_cast<T>(v * sigmoidf(v));
        } else {
          logits[row - n_down] = rounded;
        }
      }
    });
  });
}

// The mixer's up projection and gated stream mean, for one row:
// `out[j] = mean_g sigmoid((T)(up_{g*group+j} . low)) * normed[g*group+j]`.
// Each work-group owns `cols` columns across all groups. Replaces a mat-vec
// and `mix_launch`.
template <typename T>
void up_mix_launch(sycl::queue &q, const T *low, const BQ8_0 *w_up, int k, const T *normed,
                   int groups, int group, T *out) {
  const size_t nblk = size_t(k) / QK;
  const size_t cols = std::clamp<size_t>(2048 / (size_t(groups) * nblk), 1, 256);
  const size_t wgs = (size_t(group) + cols - 1) / cols;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<int8_t, 1> sq(sycl::range<1>(k), h);
    sycl::local_accessor<float, 1> sd(sycl::range<1>(nblk), h);
    sycl::local_accessor<float, 1> part(sycl::range<1>(size_t(groups) * cols * nblk), h);
    sycl::local_accessor<float, 1> gate(sycl::range<1>(size_t(groups) * cols), h);
    h.parallel_for(sycl::nd_range<1>(wgs * MV_WG, MV_WG), [=](sycl::nd_item<1> it) {
      q8_quantize_wg(it, low, nblk, &sq[0], &sd[0]);
      const size_t lid = it.get_local_linear_id();
      const size_t j0 = it.get_group_linear_id() * cols;
      const size_t nc = sycl::min(cols, size_t(group) - j0);
      // Local row `gc = g * nc + c` is weight row `g * group + j0 + c`.
      const size_t nrows = size_t(groups) * nc;
      for (size_t p = lid; p < nrows * nblk; p += MV_WG) {
        const size_t gc = p / nblk, b = p - gc * nblk;
        const size_t g = gc / nc, c = gc - g * nc;
        part[p] = q8_dot(w_up[(g * group + j0 + c) * nblk + b], &sq[0] + b * QK, sd[b]);
      }
      sycl::group_barrier(it.get_group());
      for (size_t gc = lid; gc < nrows; gc += MV_WG) {
        float acc = 0.f;
        for (size_t b = 0; b < nblk; ++b) acc += part[gc * nblk + b];
        gate[gc] = static_cast<float>(static_cast<T>(acc));
      }
      sycl::group_barrier(it.get_group());
      for (size_t c = lid; c < nc; c += MV_WG) {
        float acc = 0.f;
        for (int g = 0; g < groups; ++g) {
          acc += sigmoidf(gate[size_t(g) * nc + c]) *
                 static_cast<float>(normed[size_t(g) * group + j0 + c]);
        }
        out[j0 + c] = static_cast<T>(acc / float(groups));
      }
    });
  });
}

template <typename F> int run(int dtype, F &&f) {
  try {
    if (dtype == OUT_F32) {
      f(float{});
    } else if (dtype == OUT_F16) {
      f(sycl::half{});
    } else {
      return 2;
    }
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "[crane sycl] %s: %s\n", __func__, e.what());
    return 1;
  } catch (...) {
    return 1;
  }
}

} // namespace

// `alpha` is f32 (`[groups, group]`). With `block` non-null, `x` is first
// combined with it (`crane_hc_combine_sycl`'s math) into `streams_out`.
extern "C" int crane_hc_norm_sycl(void *queue, int dtype, const void *x, const float *alpha,
                                  void *out, int rows, int groups, int group, float eps,
                                  const void *block, const void *logits, float scale,
                                  void *streams_out) {
  auto &q = *static_cast<sycl::queue *>(queue);
  return run(dtype, [&](auto t) {
    using T = decltype(t);
    norm_launch<T>(q, static_cast<const T *>(x), alpha, static_cast<T *>(out), rows, groups,
                   group, eps, static_cast<const T *>(block), static_cast<const T *>(logits),
                   scale, static_cast<T *>(streams_out));
  });
}

// One row: `low` (`n_down`) and `logits` (`n_inj`, unused when `w_inj` is
// null) from `normed` (`k`, a multiple of 32) and Q8_0 weights. Returns 2
// for a `k` it does not cover.
extern "C" int crane_hc_down_low_sycl(void *queue, int dtype, const void *normed,
                                      const void *w_down, int n_down, const void *w_inj,
                                      int n_inj, int k, float scale, void *low, void *logits) {
  if (k <= 0 || k % QK != 0 || k > 16384) {
    return 2;
  }
  auto &q = *static_cast<sycl::queue *>(queue);
  return run(dtype, [&](auto t) {
    using T = decltype(t);
    down_low_launch<T>(q, static_cast<const T *>(normed), static_cast<const BQ8_0 *>(w_down),
                       n_down, static_cast<const BQ8_0 *>(w_inj), n_inj, k, scale,
                       static_cast<T *>(low), static_cast<T *>(logits));
  });
}

// One row: `out` (`group`) from `low` (`k`, a multiple of 32), the Q8_0 up
// projection (`groups * group` rows) and `normed`. Returns 2 for a `k` it
// does not cover.
extern "C" int crane_hc_up_mix_sycl(void *queue, int dtype, const void *low, const void *w_up,
                                    int k, const void *normed, int groups, int group,
                                    void *out) {
  if (k <= 0 || k % QK != 0 || k > 2048 || groups <= 0) {
    return 2;
  }
  auto &q = *static_cast<sycl::queue *>(queue);
  return run(dtype, [&](auto t) {
    using T = decltype(t);
    up_mix_launch<T>(q, static_cast<const T *>(low), static_cast<const BQ8_0 *>(w_up), k,
                     static_cast<const T *>(normed), groups, group, static_cast<T *>(out));
  });
}

extern "C" int crane_hc_low_sycl(void *queue, int dtype, const void *low, void *out, size_t n,
                                 float scale) {
  auto &q = *static_cast<sycl::queue *>(queue);
  return run(dtype, [&](auto t) {
    using T = decltype(t);
    low_launch<T>(q, static_cast<const T *>(low), static_cast<T *>(out), n, scale);
  });
}

extern "C" int crane_hc_mix_sycl(void *queue, int dtype, const void *gate, const void *normed,
                                 void *out, int rows, int groups, int group) {
  auto &q = *static_cast<sycl::queue *>(queue);
  return run(dtype, [&](auto t) {
    using T = decltype(t);
    mix_launch<T>(q, static_cast<const T *>(gate), static_cast<const T *>(normed),
                  static_cast<T *>(out), rows, groups, group);
  });
}

extern "C" int crane_hc_combine_sycl(void *queue, int dtype, const void *streams,
                                     const void *block, const void *logits, void *out, int rows,
                                     int groups, int group, float scale) {
  auto &q = *static_cast<sycl::queue *>(queue);
  return run(dtype, [&](auto t) {
    using T = decltype(t);
    combine_launch<T>(q, static_cast<const T *>(streams), static_cast<const T *>(block),
                      static_cast<const T *>(logits), static_cast<T *>(out), rows, groups, group,
                      scale);
  });
}
