// Inkling 2 kernels for the Intel SYCL backend, driven by
// `models/inkling2/fused.rs`. Built into `libcrane_gdn_sycl.so` by
// `crane-core/build.rs` (icpx, `--features sycl` only).
//
// Each entry point replaces a chain of small candle ops that decode runs on
// every one of the model's 48 layer visits: the short convolutions, the block
// attention-residual mix, the loop controllers' norm and blend, and
// single-token attention (relative bias, window mask, sinks, output gate).
// Everything accumulates in f32; `T` is the model dtype (f32 or f16).
#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdio>

namespace {

enum { DT_F32 = 0, DT_F16 = 1 };

inline float sigmoidf(float x) { return 1.f / (1.f + sycl::exp(-x)); }

// Causal short conv over `seq` new rows after the `W - 1` rows in `past`
// (null = zeros). Rows `0..seq` of the range write `y`, rows `seq..` the new
// state: the `W - 1` inputs before input `keep` (`keep = seq` continues after
// the whole chunk; less keeps only the first `keep` inputs as consumed).
//   y[t, c] = (x[t, c] + sum_k w[k, c] win[t + k, c]
//              + sum_lag taps[t, head(c), lag] win[t + W - 1 - lag, c]) * scale
template <typename T>
void sconv_launch(sycl::queue &q, const T *x, const float *past, const float *w, const T *taps,
                  float *y, float *state, int seq, int keep, int channels, int width,
                  int heads, float scale) {
  q.parallel_for(sycl::range<2>(size_t(seq + width - 1), size_t(channels)), [=](sycl::id<2> id) {
    const int r = int(id[0]);
    const int c = int(id[1]);
    auto win = [&](int i) -> float {
      return i < width - 1 ? (past ? past[size_t(i) * channels + c] : 0.f)
                           : static_cast<float>(x[size_t(i - (width - 1)) * channels + c]);
    };
    if (r >= seq) {
      const int i = r - seq;
      state[size_t(i) * channels + c] = win(keep + i);
      return;
    }
    float acc = static_cast<float>(x[size_t(r) * channels + c]);
    for (int k = 0; k < width; ++k) {
      acc += w[size_t(k) * channels + c] * win(r + k);
    }
    if (taps) {
      const int h = c / (channels / heads);
      const T *tp = taps + (size_t(r) * heads + h) * width;
      for (int lag = 0; lag < width; ++lag) {
        acc += static_cast<float>(tp[lag]) * win(r + width - 1 - lag);
      }
    }
    y[size_t(r) * channels + c] = acc * scale;
  });
}

constexpr int MIX_MAX_SOURCES = 16;

// Block attention residual, one work-group per (token, query): softmax over
// the `n_src` stacked (already RMS-normed) sources and rms(cur) of
// `q . state / sqrt(hidden)`, mixing the normed states.
// stack: source s of token t at `stack + t * tok_stride + s * hidden`.
// qt: [hidden, nq]. out: [nq, seq, hidden].
void mix_launch(sycl::queue &q, const float *stack, size_t tok_stride, int n_src,
                const float *cur, const float *qt, float *out, int seq, int hidden, int nq,
                float eps) {
  constexpr int WG = 256;
  q.parallel_for(sycl::nd_range<1>(size_t(seq) * nq * WG, WG), [=](sycl::nd_item<1> it) {
    const size_t g = it.get_group_linear_id();
    const size_t t = g / size_t(nq);
    const int j = int(g % size_t(nq));
    const int lid = int(it.get_local_linear_id());
    const float *cr = cur + t * hidden;
    const float *st = stack + t * tok_stride;

    float ss = 0.f;
    for (int d = lid; d < hidden; d += WG) {
      ss += cr[d] * cr[d];
    }
    ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
    const float inv = sycl::rsqrt(ss / float(hidden) + eps);

    float logit[MIX_MAX_SOURCES];
    float best = -INFINITY;
    const float scale = sycl::rsqrt(float(hidden));
    for (int s = 0; s <= n_src; ++s) {
      const float *src = s < n_src ? st + size_t(s) * hidden : cr;
      const float mul = s < n_src ? 1.f : inv;
      float dot = 0.f;
      for (int d = lid; d < hidden; d += WG) {
        dot += qt[size_t(d) * nq + j] * src[d];
      }
      dot = sycl::reduce_over_group(it.get_group(), dot, sycl::plus<float>());
      logit[s] = dot * mul * scale;
      best = sycl::fmax(best, logit[s]);
    }
    float total = 0.f;
    for (int s = 0; s <= n_src; ++s) {
      logit[s] = sycl::exp(logit[s] - best);
      total += logit[s];
    }
    float *o = out + (size_t(j) * seq + t) * hidden;
    for (int d = lid; d < hidden; d += WG) {
      float acc = 0.f;
      for (int s = 0; s < n_src; ++s) {
        acc += logit[s] * st[size_t(s) * hidden + d];
      }
      acc += logit[n_src] * cr[d] * inv;
      o[d] = acc / total;
    }
  });
}

// [rms(dest), rms(msg)] per token (no gain): out [seq, 2 hidden].
void pair_rms_launch(sycl::queue &q, const float *dest, const float *msg, float *out, int seq,
                     int hidden, float eps) {
  constexpr int WG = 256;
  q.parallel_for(sycl::nd_range<1>(size_t(seq) * 2 * WG, WG), [=](sycl::nd_item<1> it) {
    const size_t g = it.get_group_linear_id();
    const size_t t = g / 2;
    const int which = int(g % 2);
    const float *x = (which == 0 ? dest : msg) + t * hidden;
    float ss = 0.f;
    for (int d = int(it.get_local_linear_id()); d < hidden; d += WG) {
      ss += x[d] * x[d];
    }
    ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
    const float inv = sycl::rsqrt(ss / float(hidden) + eps);
    float *o = out + t * 2 * hidden + size_t(which) * hidden;
    for (int d = int(it.get_local_linear_id()); d < hidden; d += WG) {
      o[d] = x[d] * inv;
    }
  });
}

// (1 - tanh(forget)) dest + tanh(gain) msg, with gf = [gain, forget] per token.
void blend_launch(sycl::queue &q, const float *dest, const float *msg, const float *gf,
                  float *out, int seq, int hidden) {
  q.parallel_for(sycl::range<2>(size_t(seq), size_t(hidden)), [=](sycl::id<2> id) {
    const size_t t = id[0], d = id[1];
    const float gain = sycl::tanh(gf[t * 2 * hidden + d]);
    const float forget = sycl::tanh(gf[t * 2 * hidden + hidden + d]);
    const size_t k = t * hidden + d;
    out[k] = (1.f - forget) * dest[k] + gain * msg[k];
  });
}

// Attention prologue for `seq` tokens, one work-group per row (rows are
// token-major: row `t * heads + h`):
//   q (seq * H rows of d): scale per channel, L2-clip to qk_clip, times tau[t]
//   r (seq * H rows of dr): scale per channel, L2-clip to rel_clip, times tau[t]
//   k (seq * Hkv rows of d): L2-clip to qk_clip -> T
//   v (seq * Hkv rows of d): RMS norm without gain -> T
// q and r come out f32, k and v in T; `tau` (per token) may be null (= 1).
template <typename T>
void prep_launch(sycl::queue &q, const T *q_in, const T *r_in, const float *k_in,
                 const float *v_in, const float *q_scale, const float *r_scale,
                 const float *tau, float *q_out, float *r_out, T *k_out, T *v_out, int seq,
                 int heads, int kv_heads, int d, int dr, float qk_clip, float rel_clip,
                 float eps) {
  constexpr int WG = 128;
  const int qrows = seq * heads, krows = seq * kv_heads;
  const int groups = 2 * qrows + 2 * krows;
  q.parallel_for(sycl::nd_range<1>(size_t(groups) * WG, WG), [=](sycl::nd_item<1> it) {
    const int g = int(it.get_group_linear_id());
    const int lid = int(it.get_local_linear_id());
    // 0 = q, 1 = r, 2 = k, 3 = v
    const int kind = g < qrows ? 0 : g < 2 * qrows ? 1 : g < 2 * qrows + krows ? 2 : 3;
    const int row = kind == 0 ? g : kind == 1 ? g - qrows : kind == 2 ? g - 2 * qrows
                                                                      : g - 2 * qrows - krows;
    const int width = kind == 1 ? dr : d;
    // Per-channel scales are per head: row `t * heads + h` uses head h.
    const int head = kind < 2 ? row % heads : 0;
    auto load = [&](int i) -> float {
      const size_t k = size_t(row) * width + i;
      switch (kind) {
      case 0:
        return static_cast<float>(q_in[k]) * q_scale[size_t(head) * width + i];
      case 1:
        return static_cast<float>(r_in[k]) * r_scale[size_t(head) * width + i];
      case 2:
        return k_in[k];
      default:
        return v_in[k];
      }
    };
    float ss = 0.f;
    for (int i = lid; i < width; i += WG) {
      const float v = load(i);
      ss += v * v;
    }
    ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
    float mul;
    if (kind == 3) {
      mul = sycl::rsqrt(ss / float(width) + eps);
    } else {
      const float t = kind == 1 ? rel_clip : qk_clip;
      mul = t / sycl::fmax(sycl::sqrt(ss), t);
      if (kind < 2 && tau) {
        mul *= tau[row / heads];
      }
    }
    for (int i = lid; i < width; i += WG) {
      const size_t k = size_t(row) * width + i;
      const float v = load(i) * mul;
      switch (kind) {
      case 0:
        q_out[k] = v;
        break;
      case 1:
        r_out[k] = v;
        break;
      case 2:
        k_out[k] = static_cast<T>(v);
        break;
      default:
        v_out[k] = static_cast<T>(v);
      }
    }
  });
}

// scores[h, i, j] for the `nq` newest cached positions (query i sits at key
// index `len - nq + i`) over the `len` cached keys: q.k / sqrt(d) + r .
// table[:, dist] (dist < extent), 0 past the extent, -inf past the window
// (window > 0) or after the query (dist < 0). q, r: [nq, heads, d | dr].
template <typename T>
void scores_launch(sycl::queue &q, const float *qv, const float *rv, const T *kc,
                   size_t k_head_stride, const float *table, float *scores, int heads,
                   int kv_heads, int nq, int len, int d, int dr, int extent, int window,
                   float scale) {
  q.parallel_for(sycl::range<3>(size_t(heads), size_t(nq), size_t(len)), [=](sycl::id<3> id) {
    const int h = int(id[0]);
    const int i = int(id[1]);
    const int j = int(id[2]);
    const int dist = len - nq + i - j;
    float s;
    if (dist < 0 || (window > 0 && dist >= window)) {
      s = -INFINITY;
    } else {
      const int kvh = h / (heads / kv_heads);
      const T *kr = kc + size_t(kvh) * k_head_stride + size_t(j) * d;
      const float *qr = qv + (size_t(i) * heads + h) * d;
      float dot = 0.f;
      for (int e = 0; e < d; ++e) {
        dot += qr[e] * static_cast<float>(kr[e]);
      }
      s = dot * scale;
      if (dist < extent) {
        const float *rr = rv + (size_t(i) * heads + h) * dr;
        float bias = 0.f;
        for (int e = 0; e < dr; ++e) {
          bias += rr[e] * table[size_t(e) * extent + dist];
        }
        s += bias;
      }
    }
    scores[(size_t(h) * nq + i) * len + j] = s;
  });
}

// Softmax with the per-(token, head) sink logit, times V, times
// sigmoid(gate): one work-group of `d` items per (head, query); sinks [nq,
// heads], gate and out [nq, heads * d] in T.
template <typename T>
void pv_launch(sycl::queue &q, const float *scores, const T *sinks, const T *vc,
               size_t v_head_stride, const T *gate, T *out, int heads, int kv_heads, int nq,
               int len, int d) {
  q.parallel_for(sycl::nd_range<1>(size_t(heads) * nq * d, size_t(d)), [=](sycl::nd_item<1> it) {
    const int g = int(it.get_group_linear_id());
    const int h = g / nq;
    const int qi = g % nq;
    const int e = int(it.get_local_linear_id());
    const float *sr = scores + (size_t(h) * nq + qi) * len;
    const float sink = static_cast<float>(sinks[size_t(qi) * heads + h]);
    float m = sink;
    for (int j = e; j < len; j += d) {
      m = sycl::fmax(m, sr[j]);
    }
    m = sycl::reduce_over_group(it.get_group(), m, sycl::maximum<float>());
    float z = 0.f;
    for (int j = e; j < len; j += d) {
      z += sycl::exp(sr[j] - m);
    }
    z = sycl::reduce_over_group(it.get_group(), z, sycl::plus<float>()) + sycl::exp(sink - m);
    const int kvh = h / (heads / kv_heads);
    const T *vr = vc + size_t(kvh) * v_head_stride + e;
    float acc = 0.f;
    for (int j = 0; j < len; ++j) {
      acc += sycl::exp(sr[j] - m) * static_cast<float>(vr[size_t(j) * d]);
    }
    const size_t k = (size_t(qi) * heads + h) * d + e;
    out[k] = static_cast<T>(acc / z * sigmoidf(static_cast<float>(gate[k])));
  });
}

template <typename F> int run(const char *what, int dtype, F &&f) {
  try {
    if (dtype == DT_F32) {
      f(float{});
    } else if (dtype == DT_F16) {
      f(sycl::half{});
    } else {
      return 2;
    }
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "[crane sycl] %s: %s\n", what, e.what());
    return 1;
  } catch (...) {
    return 1;
  }
}

} // namespace

extern "C" int crane_ink_sconv_sycl(void *queue, int dtype, const void *x, const float *past,
                                    const float *w, const void *taps, float *y, float *state,
                                    int seq, int keep, int channels, int width, int heads,
                                    float scale) {
  auto &q = *static_cast<sycl::queue *>(queue);
  return run(__func__, dtype, [&](auto t) {
    using T = decltype(t);
    sconv_launch<T>(q, static_cast<const T *>(x), past, w, static_cast<const T *>(taps), y,
                    state, seq, keep, channels, width, heads, scale);
  });
}

extern "C" int crane_ink_mix_sycl(void *queue, const float *stack, size_t tok_stride, int n_src,
                                  const float *cur, const float *qt, float *out, int seq,
                                  int hidden, int nq, float eps) {
  if (n_src + 1 > MIX_MAX_SOURCES) {
    return 3;
  }
  auto &q = *static_cast<sycl::queue *>(queue);
  return run(__func__, DT_F32, [&](auto) {
    mix_launch(q, stack, tok_stride, n_src, cur, qt, out, seq, hidden, nq, eps);
  });
}

extern "C" int crane_ink_pair_rms_sycl(void *queue, const float *dest, const float *msg,
                                       float *out, int seq, int hidden, float eps) {
  auto &q = *static_cast<sycl::queue *>(queue);
  return run(__func__, DT_F32,
             [&](auto) { pair_rms_launch(q, dest, msg, out, seq, hidden, eps); });
}

extern "C" int crane_ink_blend_sycl(void *queue, const float *dest, const float *msg,
                                    const float *gf, float *out, int seq, int hidden) {
  auto &q = *static_cast<sycl::queue *>(queue);
  return run(__func__, DT_F32, [&](auto) { blend_launch(q, dest, msg, gf, out, seq, hidden); });
}

extern "C" int crane_ink_attn_prep_sycl(void *queue, int dtype, const void *q_in,
                                        const void *r_in, const float *k_in, const float *v_in,
                                        const float *q_scale, const float *r_scale,
                                        const float *tau, float *q_out, float *r_out,
                                        void *k_out, void *v_out, int seq, int heads,
                                        int kv_heads, int d, int dr, float qk_clip,
                                        float rel_clip, float eps) {
  auto &q = *static_cast<sycl::queue *>(queue);
  return run(__func__, dtype, [&](auto t) {
    using T = decltype(t);
    prep_launch<T>(q, static_cast<const T *>(q_in), static_cast<const T *>(r_in), k_in, v_in,
                   q_scale, r_scale, tau, q_out, r_out, static_cast<T *>(k_out),
                   static_cast<T *>(v_out), seq, heads, kv_heads, d, dr, qk_clip, rel_clip, eps);
  });
}

extern "C" int crane_ink_attn_decode_sycl(void *queue, int dtype, const float *qv,
                                          const float *rv, const void *kc, size_t k_head_stride,
                                          const void *vc, size_t v_head_stride,
                                          const float *table, const void *sinks,
                                          const void *gate, float *scores, void *out, int heads,
                                          int kv_heads, int nq, int len, int d, int dr,
                                          int extent, int window, float scale) {
  auto &q = *static_cast<sycl::queue *>(queue);
  return run(__func__, dtype, [&](auto t) {
    using T = decltype(t);
    scores_launch<T>(q, qv, rv, static_cast<const T *>(kc), k_head_stride, table, scores, heads,
                     kv_heads, nq, len, d, dr, extent, window, scale);
    pv_launch<T>(q, scores, static_cast<const T *>(sinks), static_cast<const T *>(vc),
                 v_head_stride, static_cast<const T *>(gate), static_cast<T *>(out), heads,
                 kv_heads, nq, len, d);
  });
}
