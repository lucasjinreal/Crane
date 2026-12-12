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
#include <stdexcept>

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

// ---- Q8_0 mat-vecs fused with the ops around them (one row) -----------------
// The mixer's projections are Q8_0 in released GGUFs, in the candle fork's
// device layout: a tensor's `32 * n_blocks` quants, then its `n_blocks` f16
// scales. Both kernels dot them against float activations; `MV_LPB` threads
// share a 32-wide block, each taking 8 consecutive values (one 8-byte load).

constexpr int QK = 32;
constexpr size_t MV_SG = 16;
constexpr size_t MV_LPB = 4;

// A Q8_0 tensor of `n_blocks` blocks in the device layout.
struct Q8W {
  const uint8_t *qs;
  const sycl::half *d;
  Q8W(const void *w, size_t n_blocks)
      : qs(static_cast<const uint8_t *>(w)),
        d(reinterpret_cast<const sycl::half *>(static_cast<const uint8_t *>(w) + n_blocks * QK)) {}
  // Quants `8p..8p+7` of block `g`.
  sycl::uint2 quants(size_t g, size_t p) const {
    return *reinterpret_cast<const sycl::uint2 *>(qs + g * QK + 8 * p);
  }
  // Those quants, of a block with scale `dg`, dotted with `y[0..8]`.
  static float dot(sycl::uint2 wv, float dg, const float *y) {
    float s = 0.f;
    for (int e = 0; e < 4; ++e) s += float(int8_t(wv.x() >> (8 * e))) * y[e];
    for (int e = 0; e < 4; ++e) s += float(int8_t(wv.y() >> (8 * e))) * y[4 + e];
    return dg * s;
  }
  float part(size_t g, const float *y, size_t p) const {
    return dot(quants(g, p), static_cast<float>(d[g]), y);
  }
};

// Sums `acc` over the `T` threads (a power of two) of each local row (`r`,
// thread `t`) of the work-group. Rows narrower than a sub-group reduce by
// butterfly among their own lanes; wider ones by sub-group, then the row's
// sub-groups in order through `part` (`rows * T / MV_SG` floats). The sum
// lands in thread `t == 0`. Every thread of the work-group must call it.
inline float row_sum(sycl::nd_item<1> it, float acc, size_t r, size_t t, size_t T, float *part) {
  const auto sg = it.get_sub_group();
  if (T < MV_SG) {
    for (size_t m = T / 2; m > 0; m /= 2) acc += sycl::permute_group_by_xor(sg, acc, m);
    return acc;
  }
  acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
  const size_t S = T / MV_SG;
  if (S > 1) {
    if (t % MV_SG == 0) part[r * S + t / MV_SG] = acc;
    sycl::group_barrier(it.get_group());
    if (t == 0) {
      acc = 0.f;
      for (size_t s = 0; s < S; ++s) acc += part[r * S + s];
    }
  }
  return acc;
}

// `norm_down_launch`: threads per work-group, weight rows per work-group,
// and the most streams.
constexpr size_t ND_WG = 256;
constexpr int ND_ROWS = 4;
constexpr int ND_MAXG = 8;

// One row of a mixer up to its block input's low-rank activation:
//  1. with `block` set, combine the previous block's output into the streams
//     (`combine_launch`'s math), else take `x` as they are;
//  2. the grouped RMS norm (`norm_launch`'s math);
//  3. `low[i] = silu(scale * (T)(down_i . normed))` for the `n_down` rows of
//     `w_down`, then `logits[i] = (T)(inject_i . normed)` for the `n_inj`
//     rows of `w_inj` (none when null).
// Each work-group takes `ND_ROWS` weight rows, and combines and normalizes
// the whole activation row for itself, in registers: thread `t` owns the
// 8-value chunks `c = s * ND_WG + t` (`NS` of them), so its loads of the
// activations and of each weight row are coalesced across the work-group, the
// norm needs one barrier for the per-stream sums of squares, and the dots one
// more. Work-group 0 also writes the combined streams (when combining) and
// `normed_out`, which the up projection reads. Replaces `norm_launch` and two
// mat-vecs.
template <typename T, int NS>
void norm_down_launch(sycl::queue &q, const T *x, const T *block, const T *blk_logits,
                      float blk_scale, T *streams_out, const T *alpha, int groups, int group,
                      float eps, T *normed_out, const void *w_down, int n_down, const void *w_inj,
                      int n_inj, float scale, T *low, T *logits) {
  constexpr size_t NSG = ND_WG / MV_SG;
  const size_t k = size_t(groups) * size_t(group);
  const size_t nblk = k / QK;
  const size_t nd = size_t(n_down), ni = w_inj != nullptr ? size_t(n_inj) : 0;
  const size_t total = nd + ni;
  const size_t wgs = (total + ND_ROWS - 1) / ND_ROWS;
  const Q8W wd(w_down, nd * nblk), wi(w_inj, ni * nblk);
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> ssp(sycl::range<1>(NSG * ND_MAXG), h);
    sycl::local_accessor<float, 1> part(sycl::range<1>(NSG * ND_ROWS), h);
    h.parallel_for(
        sycl::nd_range<1>(wgs * ND_WG, ND_WG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
          const size_t lid = it.get_local_linear_id();
          const size_t wg = it.get_group_linear_id();
          const bool writer = wg == 0;
          const auto sg = it.get_sub_group();
          const size_t sgi = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
          // This thread's quants of its rows, loaded first so they arrive
          // while the activations are combined and normed.
          sycl::uint2 wv[ND_ROWS][NS];
          float wsc[ND_ROWS][NS];
#pragma unroll
          for (int r = 0; r < ND_ROWS; ++r) {
            const size_t row = wg * ND_ROWS + r;
            const bool down = row < nd;
            const Q8W &wq = down ? wd : wi;
            const size_t wrow = down ? row : row - nd;
#pragma unroll
            for (int s = 0; s < NS; ++s) {
              const size_t c = s * ND_WG + lid;
              wv[r][s] = sycl::uint2(0, 0);
              wsc[r][s] = 0.f;
              if (row < total && 8 * c < k) {
                const size_t g = wrow * nblk + c / 4;
                wv[r][s] = wq.quants(g, c % 4);
                wsc[r][s] = static_cast<float>(wq.d[g]);
              }
            }
          }
          // Combine, and sum squares per stream (a chunk lies in one stream).
          // The values are kept as `T`, which holds them exactly (loaded as
          // `T`, or rounded through it by the combine): half the registers of
          // floats for f16, where the kernel otherwise spills.
          using V8 = sycl::vec<T, 8>;
          V8 v[NS];
          float ss[ND_MAXG];
#pragma unroll
          for (int g = 0; g < ND_MAXG; ++g) ss[g] = 0.f;
#pragma unroll
          for (int s = 0; s < NS; ++s) {
            const size_t e0 = 8 * (s * ND_WG + lid);
            v[s] = V8(T(0));
            if (e0 >= k) continue;
            const uint32_t g = uint32_t(e0) / uint32_t(group);
            const size_t j0 = e0 - size_t(g) * size_t(group);
            const float w = block != nullptr
                                ? 2.f * sigmoidf(static_cast<float>(blk_logits[g]) * blk_scale)
                                : 0.f;
            // 8 values a chunk: one 16- or 32-byte vector each way.
            v[s] = *reinterpret_cast<const V8 *>(x + e0);
            if (block != nullptr) {
              const V8 bv = *reinterpret_cast<const V8 *>(block + j0);
#pragma unroll
              for (int e = 0; e < 8; ++e) {
                v[s][e] = static_cast<T>(static_cast<float>(v[s][e]) + static_cast<float>(bv[e]) * w);
              }
              if (writer) *reinterpret_cast<V8 *>(streams_out + e0) = v[s];
            }
            float sq = 0.f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              const float val = static_cast<float>(v[s][e]);
              sq += val * val;
            }
#pragma unroll
            for (int gg = 0; gg < ND_MAXG; ++gg) ss[gg] += uint32_t(gg) == g ? sq : 0.f;
          }
#pragma unroll
          for (int g = 0; g < ND_MAXG; ++g) {
            if (g >= groups) break;
            const float t = sycl::reduce_over_group(sg, ss[g], sycl::plus<float>());
            if (lane == 0) ssp[sgi * ND_MAXG + g] = t;
          }
          sycl::group_barrier(it.get_group());
          // Lane `i` takes sub-group `i`'s partials (`NSG` is the sub-group
          // width): one local read per stream, then a sub-group sum, rather
          // than every work-item reading all `NSG` in turn.
          static_assert(NSG == MV_SG, "one partial per lane");
          float inv[ND_MAXG];
#pragma unroll
          for (int g = 0; g < ND_MAXG; ++g) {
            float tot = 0.f;
            if (g < groups) {
              tot = sycl::reduce_over_group(sg, ssp[lane * ND_MAXG + g], sycl::plus<float>());
            }
            inv[g] = sycl::rsqrt(tot / float(group) + eps);
          }
          // Normed values, rounded through T as the op chain stores them,
          // dotted with each row's quants.
          float acc[ND_ROWS];
#pragma unroll
          for (int r = 0; r < ND_ROWS; ++r) acc[r] = 0.f;
#pragma unroll
          for (int s = 0; s < NS; ++s) {
            const size_t e0 = 8 * (s * ND_WG + lid);
            if (e0 >= k) continue;
            const uint32_t g = uint32_t(e0) / uint32_t(group);
            float ig = 0.f;
#pragma unroll
            for (int gg = 0; gg < ND_MAXG; ++gg) ig = uint32_t(gg) == g ? inv[gg] : ig;
            const V8 av = *reinterpret_cast<const V8 *>(alpha + e0);
            float y[8];
            V8 yv;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              yv[e] = static_cast<T>(static_cast<float>(v[s][e]) * ig *
                                     static_cast<float>(av[e]));
              y[e] = static_cast<float>(yv[e]);
            }
            if (writer) *reinterpret_cast<V8 *>(normed_out + e0) = yv;
#pragma unroll
            for (int r = 0; r < ND_ROWS; ++r) acc[r] += Q8W::dot(wv[r][s], wsc[r][s], y);
          }
#pragma unroll
          for (int r = 0; r < ND_ROWS; ++r) {
            const float t = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
            if (lane == 0) part[r * NSG + sgi] = t;
          }
          sycl::group_barrier(it.get_group());
          // Sub-group 0 sums each row's partials the same way; lane `r`
          // writes row `r`.
          float tot = 0.f;
          if (sgi == 0) {
#pragma unroll
            for (int r = 0; r < ND_ROWS; ++r) {
              const float t = sycl::reduce_over_group(sg, part[r * NSG + lane], sycl::plus<float>());
              tot = lane == size_t(r) ? t : tot;
            }
          }
          const size_t row = wg * ND_ROWS + lid;
          if (lid < size_t(ND_ROWS) && row < total) {
            const T rounded = static_cast<T>(tot);
            if (row < nd) {
              const float sc = static_cast<float>(rounded) * scale;
              low[row] = static_cast<T>(sc * sigmoidf(sc));
            } else {
              logits[row - nd] = rounded;
            }
          }
        });
  });
}

// `up_mix_launch`: threads per weight row and work-group size.
constexpr size_t UM_RT = 4;
constexpr size_t UM_WG = 128;

// The mixer's up projection and gated stream mean, for one row:
// `out[j] = mean_g sigmoid((T)(up_{g*group+j} . low)) * normed[g*group+j]`.
// Each work-group owns `cols` columns across all groups, `UM_RT` threads to a
// weight row. Replaces a mat-vec and `mix_launch`.
template <typename T>
void up_mix_launch(sycl::queue &q, const T *low, const void *w_up, int k, const T *normed,
                   int groups, int group, T *out) {
  const size_t nblk = size_t(k) / QK;
  const size_t ng = size_t(groups);
  const size_t cols = UM_WG / (ng * UM_RT);
  const size_t WG = ng * cols * UM_RT;
  const size_t wgs = (size_t(group) + cols - 1) / cols;
  const Q8W wu(w_up, ng * size_t(group) * nblk);
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> part(sycl::range<1>(std::max<size_t>(1, ng * cols * UM_RT / MV_SG)), h);
    sycl::local_accessor<float, 1> gate(sycl::range<1>(ng * cols), h);
    h.parallel_for(sycl::nd_range<1>(wgs * WG, WG),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const size_t lid = it.get_local_linear_id();
      const size_t j0 = it.get_group_linear_id() * cols;
      // Local row `gc = g * cols + c` is weight row `g * group + j0 + c`.
      const size_t gc = lid / UM_RT, t = lid - gc * UM_RT;
      const size_t g = gc / cols, c = gc - g * cols;
      const size_t p = t % MV_LPB;
      float acc = 0.f;
      if (j0 + c < size_t(group)) {
        const size_t wrow = g * size_t(group) + j0 + c;
        for (size_t b = t / MV_LPB; b < nblk; b += UM_RT / MV_LPB) {
          float y[8];
          for (int e = 0; e < 8; ++e) y[e] = static_cast<float>(low[b * QK + 8 * p + e]);
          acc += wu.part(wrow * nblk + b, y, p);
        }
      }
      acc = row_sum(it, acc, gc, t, UM_RT, &part[0]);
      if (t == 0) gate[gc] = static_cast<float>(static_cast<T>(acc));
      sycl::group_barrier(it.get_group());
      if (lid < cols && j0 + lid < size_t(group)) {
        float m = 0.f;
        for (size_t gg = 0; gg < ng; ++gg) {
          m += sigmoidf(gate[gg * cols + lid]) *
               static_cast<float>(normed[gg * size_t(group) + j0 + lid]);
        }
        out[j0 + lid] = static_cast<T>(m / float(groups));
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

// One row: the mixer from its streams to `low` (`n_down`), `logits`
// (`n_inj`, unused when `w_inj` is null) and `normed_out` (`groups * group`,
// what the up projection reads), with Q8_0 weights; see `norm_down_launch`.
// With `block` non-null the previous block is first combined in, as
// `crane_hc_combine_sycl`, into `streams_out`. Returns 2 for a shape it does
// not cover: `groups * group` above 16384, `group` not a multiple of 32, or
// more than 8 streams.
extern "C" int crane_hc_norm_down_sycl(void *queue, int dtype, const void *x, const void *block,
                                       const void *blk_logits, float blk_scale,
                                       void *streams_out, const void *alpha, int groups,
                                       int group, float eps, void *normed_out,
                                       const void *w_down, int n_down, const void *w_inj,
                                       int n_inj, float scale, void *low, void *logits) {
  const long k = long(groups) * group;
  // Activations, `alpha` and the outputs move in vectors of 8 values.
  auto aligned = [](const void *p, size_t a) { return reinterpret_cast<uintptr_t>(p) % a == 0; };
  const size_t ts = dtype == 0 ? 4 : 2;
  if (groups <= 0 || groups > ND_MAXG || group <= 0 || group % QK != 0 ||
      k > long(8 * ND_WG * 8) || !aligned(x, 8 * ts) || !aligned(normed_out, 8 * ts) ||
      !aligned(alpha, 8 * ts) ||
      (block != nullptr && (!aligned(block, 8 * ts) || !aligned(streams_out, 8 * ts)))) {
    return 2;
  }
  auto &q = *static_cast<sycl::queue *>(queue);
  return run(dtype, [&](auto t) {
    using T = decltype(t);
    auto go = [&]<int NS>() {
      norm_down_launch<T, NS>(q, static_cast<const T *>(x), static_cast<const T *>(block),
                              static_cast<const T *>(blk_logits), blk_scale,
                              static_cast<T *>(streams_out), static_cast<const T *>(alpha),
                              groups, group, eps,
                              static_cast<T *>(normed_out), w_down, n_down, w_inj, n_inj,
                              scale, static_cast<T *>(low), static_cast<T *>(logits));
    };
    // 8-value chunks per thread.
    const long ns = (k + long(8 * ND_WG) - 1) / long(8 * ND_WG);
    switch (ns <= 1 ? 1 : ns <= 2 ? 2 : ns <= 4 ? 4 : 8) {
    case 1: go.template operator()<1>(); break;
    case 2: go.template operator()<2>(); break;
    case 4: go.template operator()<4>(); break;
    default: go.template operator()<8>(); break;
    }
  });
}

// One row: `out` (`group`) from `low` (`k`, a multiple of 32), the Q8_0 up
// projection (`groups * group` rows) and `normed`. Returns 2 for a `k` it
// does not cover.
extern "C" int crane_hc_up_mix_sycl(void *queue, int dtype, const void *low, const void *w_up,
                                    int k, const void *normed, int groups, int group,
                                    void *out) {
  if (k <= 0 || k % QK != 0 || groups <= 0 || size_t(groups) * UM_RT > UM_WG) {
    return 2;
  }
  auto &q = *static_cast<sycl::queue *>(queue);
  return run(dtype, [&](auto t) {
    using T = decltype(t);
    up_mix_launch<T>(q, static_cast<const T *>(low), w_up, k,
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
