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
// `crane_attn_decode_sycl`: one work-group per query head, each sub-group an
// online softmax over a strided share of the cells, merged through local
// memory; then the output gate `y * sigmoid(gate)`. Accumulates in f32 and
// rounds once, as `grouped_sdpa` does, but in another summation order: the
// result agrees with it to f32 rounding, not bit for bit.
#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdio>

namespace {

constexpr int NORM_WG = 256; // candle's `rms_norm` work-group (its sum order)
constexpr int SG = 16;
constexpr int ATTN_SGS = 16; // sub-groups per attention work-group

template <typename T>
void prep_launch(sycl::queue &q, const T *q_proj, const T *k_proj, const T *v_proj,
                 const float *q_alpha, const float *k_alpha, const float *cos_row,
                 const float *sin_row, float eps, T *q_out, T *k_store, T *v_store, int H,
                 int KVH, int D, int rot, int cap, int pos) {
  const int rows = H + 2 * KVH;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> red(sycl::range<1>(NORM_WG), h);
    sycl::local_accessor<T, 1> xs(sycl::range<1>(D), h);
    h.parallel_for(sycl::nd_range<1>(size_t(rows) * NORM_WG, NORM_WG), [=](sycl::nd_item<1> it) {
      const int row = int(it.get_group_linear_id());
      const int lid = int(it.get_local_linear_id());
      // Rows: H query heads, KVH key heads, KVH value heads.
      if (row >= H + KVH) {
        const int kv = row - H - KVH;
        const T *src = v_proj + size_t(kv) * D;
        T *dst = v_store + (size_t(kv) * cap + pos) * D;
        for (int d = lid; d < D; d += NORM_WG) {
          dst[d] = src[d];
        }
        return;
      }
      const bool is_q = row < H;
      // The query of head h is the first half of q_proj's [query | gate] row.
      const T *src = is_q ? q_proj + size_t(row) * 2 * D : k_proj + size_t(row - H) * D;
      const float *alpha = is_q ? q_alpha : k_alpha;
      T *dst = is_q ? q_out + size_t(row) * D : k_store + (size_t(row - H) * cap + pos) * D;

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
          const T c = static_cast<T>(cos_row[j]);
          const T s = static_cast<T>(sin_row[j]);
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

template <int D, typename T>
void attn_launch(sycl::queue &q, const T *qv, const T *gate, const T *k_store, const T *v_store,
                 const float *mask, T *y, int H, int KVH, int cap, int cells, float scale) {
  constexpr int R = D / SG; // elements per lane
  constexpr int WG = ATTN_SGS * SG;
  const int n_rep = H / KVH;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> s_acc(sycl::range<1>(ATTN_SGS * D), h);
    sycl::local_accessor<float, 1> s_m(sycl::range<1>(ATTN_SGS), h);
    sycl::local_accessor<float, 1> s_l(sycl::range<1>(ATTN_SGS), h);
    h.parallel_for(
        sycl::nd_range<1>(size_t(H) * WG, WG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
          const auto sg = it.get_sub_group();
          const int head = int(it.get_group_linear_id());
          const int sgi = int(sg.get_group_linear_id());
          const int lane = int(sg.get_local_linear_id());
          const int kvh = head / n_rep;
          const T *kb = k_store + size_t(kvh) * cap * D;
          const T *vb = v_store + size_t(kvh) * cap * D;

          float qr[R];
          for (int r = 0; r < R; ++r) {
            qr[r] = static_cast<float>(qv[size_t(head) * D + r * SG + lane]) * scale;
          }
          float m = -INFINITY;
          float l = 0.f;
          float acc[R];
          for (int r = 0; r < R; ++r) {
            acc[r] = 0.f;
          }
          for (int c = sgi; c < cells; c += ATTN_SGS) {
            if (mask != nullptr && mask[c] == -INFINITY) {
              continue; // uniform across the sub-group
            }
            const T *kc = kb + size_t(c) * D;
            float part = 0.f;
            for (int r = 0; r < R; ++r) {
              part += qr[r] * static_cast<float>(kc[r * SG + lane]);
            }
            float s = sycl::reduce_over_group(sg, part, sycl::plus<float>());
            if (mask != nullptr) {
              s += mask[c];
            }
            const float m_new = sycl::fmax(m, s);
            const float corr = sycl::exp(m - m_new);
            const float p = sycl::exp(s - m_new);
            l = l * corr + p;
            const T *vc = vb + size_t(c) * D;
            for (int r = 0; r < R; ++r) {
              acc[r] = acc[r] * corr + p * static_cast<float>(vc[r * SG + lane]);
            }
            m = m_new;
          }
          for (int r = 0; r < R; ++r) {
            s_acc[sgi * D + r * SG + lane] = acc[r];
          }
          if (lane == 0) {
            s_m[sgi] = m;
            s_l[sgi] = l;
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
          for (int d = int(it.get_local_linear_id()); d < D; d += WG) {
            float num = 0.f;
            for (int i = 0; i < ATTN_SGS; ++i) {
              if (s_m[i] != -INFINITY) {
                num += s_acc[i * D + d] * sycl::exp(s_m[i] - mx);
              }
            }
            // As the op chain: round the attention output, the f32 sigmoid of
            // the gate, and their product.
            const float o = static_cast<float>(static_cast<T>(num / den));
            const float gf = static_cast<float>(gate[size_t(head) * 2 * D + d]);
            const float g = static_cast<float>(static_cast<T>(1.f / (1.f + sycl::exp(-gf))));
            y[size_t(head) * D + d] = static_cast<T>(o * g);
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
                                           int KVH, int D, int rot, int cap, int pos) {
  if (H <= 0 || KVH <= 0 || D <= 0 || rot % 2 != 0 || rot > D || pos >= cap) {
    return 2;
  }
  try {
    auto &q = *static_cast<sycl::queue *>(queue);
    if (dtype == 1) {
      using T = sycl::half;
      prep_launch<T>(q, static_cast<const T *>(q_proj), static_cast<const T *>(k_proj),
                     static_cast<const T *>(v_proj), q_alpha, k_alpha, cos_row, sin_row, eps,
                     static_cast<T *>(q_out), static_cast<T *>(k_store), static_cast<T *>(v_store),
                     H, KVH, D, rot, cap, pos);
    } else {
      return 2;
    }
    return 0;
  } catch (const sycl::exception &e) {
    std::fprintf(stderr, "crane_attn_decode_prep_sycl: %s\n", e.what());
    return 1;
  }
}

// q: [H, D]; gate: the q_proj row [H, 2, D] (its second half per head);
// k_store / v_store: [KVH, cap, D] holding `cells` positions; mask: `cells`
// additive f32 or null (every cell visible); y: [H, D].
extern "C" int crane_attn_decode_sycl(void *queue, int dtype, const void *qv, const void *gate,
                                      const void *k_store, const void *v_store, const float *mask,
                                      void *y, int H, int KVH, int D, int cap, int cells,
                                      float scale) {
  if (H <= 0 || KVH <= 0 || H % KVH != 0 || cells <= 0 || cells > cap) {
    return 2;
  }
  try {
    auto &q = *static_cast<sycl::queue *>(queue);
    auto run = [&]<typename T>() -> int {
      const T *qp = static_cast<const T *>(qv);
      const T *gp = static_cast<const T *>(gate);
      const T *kp = static_cast<const T *>(k_store);
      const T *vp = static_cast<const T *>(v_store);
      T *yp = static_cast<T *>(y);
      switch (D) {
      case 64: attn_launch<64, T>(q, qp, gp, kp, vp, mask, yp, H, KVH, cap, cells, scale); break;
      case 128: attn_launch<128, T>(q, qp, gp, kp, vp, mask, yp, H, KVH, cap, cells, scale); break;
      case 256: attn_launch<256, T>(q, qp, gp, kp, vp, mask, yp, H, KVH, cap, cells, scale); break;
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
