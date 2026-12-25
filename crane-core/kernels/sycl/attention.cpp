// Single-token (decode) softmax attention for the Intel SYCL backend, as two
// launches instead of the ~30 candle ops of `FullAttention::forward` between
// its projections and `o_proj`. Driven by `ops/attn_sycl.rs`; built into
// `libcrane_gdn_sycl.so` by `crane-core/build.rs`.
//
// `crane_attn_decode_prep_sycl`: per-head RMS norm of q and k, partial RoPE,
// and the cache write of this token's k and v. Rounds where the op chain does
// (`rms_norm_low_precision` then the half-precision `apply_mrope`), so the
// cached keys and the queries are bit-identical to it.
//
// `crane_attn_decode_sycl`: the cells split in fixed spans of `SPAN`, one
// work-group per (query head, span), each sub-group an online softmax over a
// strided share of its span's cells, merged through local memory; with more
// than one span a second kernel merges the spans' partial sums in order.
// Then the output gate `y * sigmoid(gate)`. Accumulates in f32 and rounds
// once, as `grouped_sdpa` does, but in another summation order: the result
// agrees with it to f32 rounding, not bit for bit.
//
// Both take `n` tokens at consecutive positions (a speculative verify's
// block), token `t` seeing `cells + t` cells: each K/V row is read once for
// all of them, and since the spans are fixed by cell index, each token's
// output is bit-identical to its own one-token launch.
#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdio>

namespace {

constexpr int NORM_WG = 256; // candle's `rms_norm` work-group (its sum order)
constexpr int SG = 16;
constexpr int ATTN_SGS = 16; // sub-groups per attention work-group
constexpr int SPAN = 256;    // cells per attention work-group
constexpr int MAX_TOK = 8;   // tokens per call
constexpr int TOK_GROUP = 4; // tokens per attention launch (their registers)

// Per-token additive masks (null: every cell visible).
struct Masks {
  const float *p[MAX_TOK];
};

template <typename T>
void prep_launch(sycl::queue &q, const T *q_proj, const T *k_proj, const T *v_proj,
                 const float *q_alpha, const float *k_alpha, const float *cos_row,
                 const float *sin_row, float eps, T *q_out, T *k_store, T *v_store, int H,
                 int KVH, int D, int rot, int cap, int pos0, int n) {
  const int rows = H + 2 * KVH;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> red(sycl::range<1>(NORM_WG), h);
    sycl::local_accessor<T, 1> xs(sycl::range<1>(D), h);
    h.parallel_for(sycl::nd_range<1>(size_t(rows) * n * NORM_WG, NORM_WG), [=](sycl::nd_item<1> it) {
      const int tok = int(it.get_group_linear_id()) / rows;
      const int row = int(it.get_group_linear_id()) % rows;
      const int lid = int(it.get_local_linear_id());
      // Token `tok`'s operands: each its own one-token call's.
      const int pos = pos0 + tok;
      const T *q_proj_t = q_proj + size_t(tok) * H * 2 * D;
      const T *k_proj_t = k_proj + size_t(tok) * KVH * D;
      const T *v_proj_t = v_proj + size_t(tok) * KVH * D;
      const float *cos_t = cos_row + size_t(tok) * (rot / 2);
      const float *sin_t = sin_row + size_t(tok) * (rot / 2);
      T *q_out_t = q_out + size_t(tok) * H * D;
      // Rows: H query heads, KVH key heads, KVH value heads.
      if (row >= H + KVH) {
        const int kv = row - H - KVH;
        const T *src = v_proj_t + size_t(kv) * D;
        T *dst = v_store + (size_t(kv) * cap + pos) * D;
        for (int d = lid; d < D; d += NORM_WG) {
          dst[d] = src[d];
        }
        return;
      }
      const bool is_q = row < H;
      // The query of head h is the first half of q_proj's [query | gate] row.
      const T *src = is_q ? q_proj_t + size_t(row) * 2 * D : k_proj_t + size_t(row - H) * D;
      const float *alpha = is_q ? q_alpha : k_alpha;
      T *dst = is_q ? q_out_t + size_t(row) * D : k_store + (size_t(row - H) * cap + pos) * D;

      float s2 = 0.f;
      for (int d = lid; d < D; d += NORM_WG) {
        const float v = static_cast<float>(src[d]);
        s2 += v * v;
      }
      red[lid] = s2;
      sycl::group_barrier(it.get_group());
      for (int s = NORM_WG / 2; s > 0; s >>= 1) {
        if (lid < s) {
          red[lid] += red[lid + s];
        }
        sycl::group_barrier(it.get_group());
      }
      const float m = sycl::sqrt(red[0] / float(D) + eps);
      for (int d = lid; d < D; d += NORM_WG) {
        xs[d] = static_cast<T>((static_cast<float>(src[d]) / m) * alpha[d]);
      }
      sycl::group_barrier(it.get_group());
      // RoPE on the first `rot` dims, each product and the sum rounded to T.
      const int half = rot / 2;
      for (int d = lid; d < D; d += NORM_WG) {
        T out = xs[d];
        if (d < rot) {
          const int j = d < half ? d : d - half;
          const T c = static_cast<T>(cos_t[j]);
          const T s = static_cast<T>(sin_t[j]);
          const T rotated = d < half ? static_cast<T>(-static_cast<float>(xs[d + half])) : xs[d - half];
          const T a = static_cast<T>(static_cast<float>(xs[d]) * static_cast<float>(c));
          const T b = static_cast<T>(static_cast<float>(rotated) * static_cast<float>(s));
          out = static_cast<T>(static_cast<float>(a) + static_cast<float>(b));
        }
        dst[d] = out;
      }
    });
  });
}

// Tokens `t0 .. t0 + NT` (`nt` of them live) against the cells of span
// `blockIdx % spans`, for every query head. Token `t` sees `cells + t` cells
// (`mask.p[t]` over them, or all). With `direct` (one span) it writes the
// gated output `y`; otherwise its span's partial: the max `pm`, the sum of
// exponentials `pl` and the weighted values `pa` (`[span][token][head]`,
// `pa` by `D`).
template <int D, int NT, typename T>
void attn_launch(sycl::queue &q, const T *qv, const T *gate, const T *k_store, const T *v_store,
                 Masks mask, T *y, int H, int KVH, int cap, int cells, int n, int t0, int nt,
                 int spans, bool direct, float *pm, float *pl, float *pa, float scale) {
  constexpr int R = D / SG; // elements per lane
  constexpr int WG = ATTN_SGS * SG;
  const int n_rep = H / KVH;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> s_acc(sycl::range<1>(ATTN_SGS * D), h);
    sycl::local_accessor<float, 1> s_m(sycl::range<1>(ATTN_SGS), h);
    sycl::local_accessor<float, 1> s_l(sycl::range<1>(ATTN_SGS), h);
    h.parallel_for(
        sycl::nd_range<1>(size_t(H) * spans * WG, WG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
          const auto sg = it.get_sub_group();
          const int head = int(it.get_group_linear_id()) / spans;
          const int span = int(it.get_group_linear_id()) % spans;
          const int sgi = int(sg.get_group_linear_id());
          const int lane = int(sg.get_local_linear_id());
          const int kvh = head / n_rep;
          const T *kb = k_store + size_t(kvh) * cap * D;
          const T *vb = v_store + size_t(kvh) * cap * D;

          float qr[NT][R];
          float m[NT], l[NT], acc[NT][R];
#pragma unroll
          for (int t = 0; t < NT; ++t) {
            const int tok = t0 + (t < nt ? t : 0);
            for (int r = 0; r < R; ++r) {
              qr[t][r] = static_cast<float>(qv[(size_t(tok) * H + head) * D + r * SG + lane]) * scale;
              acc[t][r] = 0.f;
            }
            m[t] = -INFINITY;
            l[t] = 0.f;
          }
          const int lo = span * SPAN;
          const int hi = sycl::min(lo + SPAN, cells + t0 + nt - 1);
          for (int c = lo + sgi; c < hi; c += ATTN_SGS) {
            // Which tokens see cell `c` (uniform across the sub-group).
            bool vis[NT];
            bool any = false;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
              const float *mk = mask.p[t0 + t];
              vis[t] = t < nt && c < cells + t0 + t && (mk == nullptr || mk[c] != -INFINITY);
              any = any || vis[t];
            }
            if (!any) {
              continue;
            }
            const T *kc = kb + size_t(c) * D;
            const T *vc = vb + size_t(c) * D;
            float kr[R], vr[R];
            for (int r = 0; r < R; ++r) {
              kr[r] = static_cast<float>(kc[r * SG + lane]);
              vr[r] = static_cast<float>(vc[r * SG + lane]);
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
              if (!vis[t]) {
                continue;
              }
              float part = 0.f;
              for (int r = 0; r < R; ++r) {
                part += qr[t][r] * kr[r];
              }
              float s = sycl::reduce_over_group(sg, part, sycl::plus<float>());
              const float *mk = mask.p[t0 + t];
              if (mk != nullptr) {
                s += mk[c];
              }
              const float m_new = sycl::fmax(m[t], s);
              const float corr = sycl::exp(m[t] - m_new);
              const float p = sycl::exp(s - m_new);
              l[t] = l[t] * corr + p;
              for (int r = 0; r < R; ++r) {
                acc[t][r] = acc[t][r] * corr + p * vr[r];
              }
              m[t] = m_new;
            }
          }
          // Each token's sub-group partials merged through local memory.
#pragma unroll
          for (int t = 0; t < NT; ++t) {
            if (t >= nt) {
              break;
            }
            const int tok = t0 + t;
            for (int r = 0; r < R; ++r) {
              s_acc[sgi * D + r * SG + lane] = acc[t][r];
            }
            if (lane == 0) {
              s_m[sgi] = m[t];
              s_l[sgi] = l[t];
            }
            sycl::group_barrier(it.get_group());

            float mx = -INFINITY;
            for (int i = 0; i < ATTN_SGS; ++i) {
              mx = sycl::fmax(mx, s_m[i]);
            }
            float den = 0.f;
            for (int i = 0; i < ATTN_SGS; ++i) {
              if (s_m[i] != -INFINITY) {
                den += s_l[i] * sycl::exp(s_m[i] - mx);
              }
            }
            const size_t slot = (size_t(span) * n + tok) * H + head;
            if (!direct && it.get_local_linear_id() == 0) {
              pm[slot] = mx;
              pl[slot] = den;
            }
            for (int d = int(it.get_local_linear_id()); d < D; d += WG) {
              float num = 0.f;
              for (int i = 0; i < ATTN_SGS; ++i) {
                if (s_m[i] != -INFINITY) {
                  num += s_acc[i * D + d] * sycl::exp(s_m[i] - mx);
                }
              }
              if (!direct) {
                pa[slot * D + d] = num;
                continue;
              }
              // As the op chain: round the attention output, the f32 sigmoid
              // of the gate, and their product.
              const float o = static_cast<float>(static_cast<T>(num / den));
              const float gf = static_cast<float>(gate[(size_t(tok) * H + head) * 2 * D + d]);
              const float g = static_cast<float>(static_cast<T>(1.f / (1.f + sycl::exp(-gf))));
              y[(size_t(tok) * H + head) * D + d] = static_cast<T>(o * g);
            }
            // The next token's writes wait for these reads.
            sycl::group_barrier(it.get_group());
          }
        });
  });
}

// The spans' partials of every (token, head) merged in span order, then the
// gate. A single non-empty span gives `attn_launch`'s direct output exactly
// (`exp(0) == 1`).
template <int D, typename T>
void combine_launch(sycl::queue &q, const T *gate, T *y, int H, int n, int spans, const float *pm,
                    const float *pl, const float *pa) {
  constexpr int CWG = D < 256 ? D : 256;
  q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(size_t(n) * H * CWG, CWG), [=](sycl::nd_item<1> it) {
      const int th = int(it.get_group_linear_id()); // token * H + head
      float mx = -INFINITY;
      for (int s = 0; s < spans; ++s) {
        mx = sycl::fmax(mx, pm[size_t(s) * n * H + th]);
      }
      float den = 0.f;
      for (int s = 0; s < spans; ++s) {
        const float ms = pm[size_t(s) * n * H + th];
        if (ms != -INFINITY) {
          den += pl[size_t(s) * n * H + th] * sycl::exp(ms - mx);
        }
      }
      for (int d = int(it.get_local_linear_id()); d < D; d += CWG) {
        float num = 0.f;
        for (int s = 0; s < spans; ++s) {
          const float ms = pm[size_t(s) * n * H + th];
          if (ms != -INFINITY) {
            num += pa[(size_t(s) * n * H + th) * D + d] * sycl::exp(ms - mx);
          }
        }
        const float o = static_cast<float>(static_cast<T>(num / den));
        const float gf = static_cast<float>(gate[size_t(th) * 2 * D + d]);
        const float g = static_cast<float>(static_cast<T>(1.f / (1.f + sycl::exp(-gf))));
        y[size_t(th) * D + d] = static_cast<T>(o * g);
      }
    });
  });
}

} // namespace

// q_proj: [H, 2, D] (query | gate per head); k_proj / v_proj: [KVH, D];
// q_alpha / k_alpha: [D] f32; cos_row / sin_row: [rot / 2] f32 for this
// position; q_out: [H, D]; k_store / v_store: [KVH, cap, D], written at `pos`.
// dtype: 1 = f16 (the only one covered). Returns 2 when the shapes or dtype
// are not covered.
extern "C" int crane_attn_decode_prep_sycl(void *queue, int dtype, const void *q_proj,
                                           const void *k_proj, const void *v_proj,
                                           const float *q_alpha, const float *k_alpha,
                                           const float *cos_row, const float *sin_row, float eps,
                                           void *q_out, void *k_store, void *v_store, int H,
                                           int KVH, int D, int rot, int cap, int pos, int n) {
  if (H <= 0 || KVH <= 0 || D <= 0 || rot % 2 != 0 || rot > D || n <= 0 || n > MAX_TOK ||
      pos + n > cap) {
    return 2;
  }
  try {
    auto &q = *static_cast<sycl::queue *>(queue);
    if (dtype == 1) {
      using T = sycl::half;
      prep_launch<T>(q, static_cast<const T *>(q_proj), static_cast<const T *>(k_proj),
                     static_cast<const T *>(v_proj), q_alpha, k_alpha, cos_row, sin_row, eps,
                     static_cast<T *>(q_out), static_cast<T *>(k_store), static_cast<T *>(v_store),
                     H, KVH, D, rot, cap, pos, n);
    } else {
      return 2;
    }
    return 0;
  } catch (const sycl::exception &e) {
    std::fprintf(stderr, "crane_attn_decode_prep_sycl: %s\n", e.what());
    return 1;
  }
}

// q: [n, H, D]; gate: the q_proj rows [n, H, 2, D] (the second half per
// head); k_store / v_store: [KVH, cap, D], token `t` seeing `cells + t`
// positions; masks: `n` pointers, each `cells + t` additive f32 or null
// (every cell visible); scratch: `attn_scratch_floats` floats (unused with
// one span); y: [n, H, D].
extern "C" long crane_attn_scratch_floats(int n, int H, int D, int cells) {
  const long spans = (long(cells) + n - 1 + SPAN - 1) / SPAN;
  return spans <= 1 ? 0 : spans * n * H * (2 + long(D));
}

extern "C" int crane_attn_decode_sycl(void *queue, int dtype, const void *qv, const void *gate,
                                      const void *k_store, const void *v_store,
                                      const float *const *masks, void *y, int H, int KVH, int D,
                                      int cap, int cells, int n, float *scratch, float scale) {
  if (H <= 0 || KVH <= 0 || H % KVH != 0 || cells <= 0 || n <= 0 || n > MAX_TOK ||
      cells + n - 1 > cap) {
    return 2;
  }
  try {
    auto &q = *static_cast<sycl::queue *>(queue);
    Masks mk{};
    for (int t = 0; t < n; ++t) {
      mk.p[t] = masks[t];
    }
    const int spans = (cells + n - 1 + SPAN - 1) / SPAN;
    const bool direct = spans == 1;
    if (!direct && scratch == nullptr) {
      return 2;
    }
    float *pm = scratch;
    float *pl = direct ? nullptr : scratch + size_t(spans) * n * H;
    float *pa = direct ? nullptr : scratch + 2 * size_t(spans) * n * H;
    auto run = [&]<typename T>() -> int {
      const T *qp = static_cast<const T *>(qv);
      const T *gp = static_cast<const T *>(gate);
      const T *kp = static_cast<const T *>(k_store);
      const T *vp = static_cast<const T *>(v_store);
      T *yp = static_cast<T *>(y);
      auto by_d = [&]<int Dc>() {
        for (int t0 = 0; t0 < n; t0 += TOK_GROUP) {
          const int nt = n - t0 < TOK_GROUP ? n - t0 : TOK_GROUP;
          auto go = [&]<int NT>() {
            attn_launch<Dc, NT, T>(q, qp, gp, kp, vp, mk, yp, H, KVH, cap, cells, n, t0, nt,
                                   spans, direct, pm, pl, pa, scale);
          };
          switch (nt) {
          case 1: go.template operator()<1>(); break;
          case 2: go.template operator()<2>(); break;
          default: go.template operator()<4>(); break;
          }
        }
        if (!direct) {
          combine_launch<Dc, T>(q, gp, yp, H, n, spans, pm, pl, pa);
        }
      };
      switch (D) {
      case 64: by_d.template operator()<64>(); break;
      case 128: by_d.template operator()<128>(); break;
      case 256: by_d.template operator()<256>(); break;
      default: return 2;
      }
      return 0;
    };
    if (dtype == 1) {
      return run.template operator()<sycl::half>();
    }
    return 2;
  } catch (const sycl::exception &e) {
    std::fprintf(stderr, "crane_attn_decode_sycl: %s\n", e.what());
    return 1;
  }
}
