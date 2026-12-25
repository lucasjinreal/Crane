// Fused Gated Delta Net recurrence for the Intel SYCL backend — the counterpart
// of `kernels/cuda/gdn.cu`. Same math, same contiguous-f32 `[BH, S, *]` layouts.
// Built into `libcrane_gdn_sycl.so` by `crane-core/build.rs` (icpx, `--features
// sycl` only) and driven by `ops/gdn/sycl_backend.rs`.
//
// Each value column of each (batch*head) is an independent sequential
// recurrence, so one launch steps through the whole sequence, collapsing the
// per-timestep candle op graph into one submission per GDN layer per pass.
//
// For K = 64 / 128 / 256 a 16-lane sub-group owns four columns and splits
// their K rows across its lanes (`gdn_sg_launch`): the state stays in
// registers and there are 16x more work-items than columns. On an Arc Pro B70
// at 32 heads of 128 x 128 that is 0.9 us per token against 18 us for the
// per-column kernel (`gdn_launch`), where each work-item held a whole
// 128-float column — every register a lane has, so it spilled — and only
// 4096 work-items ran. Other K keep the per-column kernel.
//
// Layouts (all contiguous f32):
//   q, k     : [BH, S, K]   (q already pre-scaled by 1/sqrt(K) by the caller)
//   v, y     : [BH, S, V]
//   g, beta  : [BH, S]      (g is the log-decay; decay = exp(g))
//   state    : [BH, K, V]
//
// Recurrence per timestep t (matches the CPU reference exactly):
//   S      *= exp(g_t)
//   kv_mem  = sum_k S[k,:] * k_t[k]
//   delta   = (v_t - kv_mem) * beta_t
//   S[k,:] += k_t[k] * delta
//   y_t     = sum_k S[k,:] * q_t[k]
#include <sycl/sycl.hpp>

#include <cstdio>
#include <cstdlib>

#define GDN_MAX_K 256

namespace {

constexpr int SG = 16;        // sub-group width
constexpr int SG_PER_WG = 4;  // sub-groups per work-group

// Sub-group kernel: one 16-lane sub-group owns `C` state columns of one
// (batch*head), and lane `l` holds rows `l, l + 16, ...` (`R = K / 16` of
// them) of each, so the state stays in registers and `BH * V / C` sub-groups
// run in parallel. The two dot products per step (`S^T k`, `S^T q`) are
// sub-group reductions.
template <int R, int C>
void gdn_sg_launch(sycl::queue &q, const float *qp, const float *kp, const float *vp,
                   const float *gp, const float *bp, const float *st_in, float *st_out,
                   float *yp, int BH, int S, int V) {
  constexpr int K = R * SG;
  const int tiles = V / C;
  const size_t sgs = size_t(BH) * size_t(tiles);
  const size_t wgs = (sgs + SG_PER_WG - 1) / SG_PER_WG;
  q.parallel_for(
      sycl::nd_range<1>(wgs * SG_PER_WG * SG, SG_PER_WG * SG),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const size_t id = it.get_group(0) * SG_PER_WG + sg.get_group_linear_id();
        // Uniform across the sub-group, so the reductions below stay legal.
        if (id >= sgs) {
          return;
        }
        const int lane = int(sg.get_local_linear_id());
        const size_t bh = id / size_t(tiles);
        const int col0 = int(id % size_t(tiles)) * C;

        float st[C][R];
        const float *sti = st_in + bh * K * V;
        for (int r = 0; r < R; ++r) {
          for (int c = 0; c < C; ++c) {
            st[c][r] = sti[size_t(lane + SG * r) * V + col0 + c];
          }
        }
        const float *qb = qp + bh * S * K;
        const float *kb = kp + bh * S * K;
        const float *vb = vp + bh * S * V;
        const float *gb = gp + bh * S;
        const float *bb = bp + bh * S;
        float *yb = yp + bh * S * V;

        for (int t = 0; t < S; ++t) {
          const float decay = sycl::exp(gb[t]);
          const float beta_t = bb[t];
          float kt[R], qt[R];
          for (int r = 0; r < R; ++r) {
            kt[r] = kb[size_t(t) * K + lane + SG * r];
            qt[r] = qb[size_t(t) * K + lane + SG * r];
          }
          float kv[C];
          for (int c = 0; c < C; ++c) {
            float acc = 0.f;
            for (int r = 0; r < R; ++r) {
              st[c][r] *= decay;
              acc += st[c][r] * kt[r];
            }
            kv[c] = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
          }
          float y[C];
          for (int c = 0; c < C; ++c) {
            const float delta = (vb[size_t(t) * V + col0 + c] - kv[c]) * beta_t;
            float acc = 0.f;
            for (int r = 0; r < R; ++r) {
              st[c][r] += kt[r] * delta;
              acc += st[c][r] * qt[r];
            }
            y[c] = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
          }
          for (int c = 0; c < C; ++c) {
            if (lane == c) {
              yb[size_t(t) * V + col0 + c] = y[c];
            }
          }
        }

        float *sto = st_out + bh * K * V;
        for (int r = 0; r < R; ++r) {
          for (int c = 0; c < C; ++c) {
            sto[size_t(lane + SG * r) * V + col0 + c] = st[c][r];
          }
        }
      });
}

// Columns per sub-group: on the B70, 4 beats 1, 2 and 8 (0.9 vs 1.5, 1.0
// and 2.2 us per token at 128 x 128): fewer leaves the reductions' latency
// exposed, more spills.
constexpr int SG_COLS = 4;

// The fused form of `gdn_sg_launch` for the model's own tensors: it reads Q,
// K and V straight from the conv output and computes everything the caller
// would otherwise launch one candle op each for (~20 per GDN layer per
// token, which bounds decode on SYCL): the key-head to value-head mapping,
// the L2 norms of Q and K, the `1/sqrt(K)` query scale, `beta = sigmoid(b)`
// and `g = -exp(A_log) * softplus(a + dt_bias)`. Activations and `y` are `T`
// (the model dtype); the state and all arithmetic are f32.
//
//   qkv     : [B, S, conv_dim]  Q (Hk heads), then K (Hk heads), then V
//   a, b    : [B, S, Hv]
//   neg_a, dt_bias : [Hv] f32 (`-exp(A_log)`, `dt_bias`)
//   y       : [B, S, Hv, V]
//   state   : [B, Hv, K, V] f32
//
// Value head `h` reads key head `h % Hk` when `chunked` (llama.cpp GGUF
// order), `h / (Hv / Hk)` otherwise (HF order).
template <int R, int C, typename T>
void gdn_fused_launch(sycl::queue &q, const T *qkv, const T *ap, const T *bp, const float *neg_a,
                      const float *dt_bias, const float *st_in, float *st_out, T *yp, int B,
                      int S, int Hk, int Hv, int V, int conv_dim, int key_dim, bool chunked) {
  constexpr int K = R * SG;
  const int tiles = V / C;
  const size_t sgs = size_t(B) * Hv * tiles;
  const size_t wgs = (sgs + SG_PER_WG - 1) / SG_PER_WG;
  const int per_group = Hv / Hk;
  q.parallel_for(
      sycl::nd_range<1>(wgs * SG_PER_WG * SG, SG_PER_WG * SG),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const size_t id = it.get_group(0) * SG_PER_WG + sg.get_group_linear_id();
        if (id >= sgs) {
          return;
        }
        const int lane = int(sg.get_local_linear_id());
        const size_t bh = id / size_t(tiles);
        const int col0 = int(id % size_t(tiles)) * C;
        const int b = int(bh / size_t(Hv));
        const int h = int(bh % size_t(Hv));
        const int kh = chunked ? h % Hk : h / per_group;
        const float q_scale = sycl::rsqrt(float(K));
        const float na = neg_a[h];
        const float dtb = dt_bias[h];

        float st[C][R];
        const float *sti = st_in + bh * K * V;
        for (int r = 0; r < R; ++r) {
          for (int c = 0; c < C; ++c) {
            st[c][r] = sti[size_t(lane + SG * r) * V + col0 + c];
          }
        }

        for (int t = 0; t < S; ++t) {
          const size_t row = size_t(b) * S + t;
          const T *xr = qkv + row * conv_dim;
          float kt[R], qt[R];
          float ssk = 0.f, ssq = 0.f;
          for (int r = 0; r < R; ++r) {
            kt[r] = static_cast<float>(xr[key_dim + kh * K + lane + SG * r]);
            qt[r] = static_cast<float>(xr[kh * K + lane + SG * r]);
            ssk += kt[r] * kt[r];
            ssq += qt[r] * qt[r];
          }
          const float k_inv = sycl::rsqrt(sycl::reduce_over_group(sg, ssk, sycl::plus<float>()) + 1e-6f);
          const float q_inv =
              q_scale * sycl::rsqrt(sycl::reduce_over_group(sg, ssq, sycl::plus<float>()) + 1e-6f);
          for (int r = 0; r < R; ++r) {
            kt[r] *= k_inv;
            qt[r] *= q_inv;
          }
          const float beta_t = 1.f / (1.f + sycl::exp(-static_cast<float>(bp[row * Hv + h])));
          const float x = static_cast<float>(ap[row * Hv + h]) + dtb;
          // softplus, without the overflow of a literal log(1 + exp(x)).
          const float softplus = x > 20.f ? x : sycl::log1p(sycl::exp(x));
          const float decay = sycl::exp(na * softplus);

          const T *vr = xr + 2 * key_dim + size_t(h) * V + col0;
          float kv[C];
          for (int c = 0; c < C; ++c) {
            float acc = 0.f;
            for (int r = 0; r < R; ++r) {
              st[c][r] *= decay;
              acc += st[c][r] * kt[r];
            }
            kv[c] = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
          }
          float y[C];
          for (int c = 0; c < C; ++c) {
            const float delta = (static_cast<float>(vr[c]) - kv[c]) * beta_t;
            float acc = 0.f;
            for (int r = 0; r < R; ++r) {
              st[c][r] += kt[r] * delta;
              acc += st[c][r] * qt[r];
            }
            y[c] = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
          }
          T *yr = yp + (row * Hv + h) * V + col0;
          for (int c = 0; c < C; ++c) {
            if (lane == c) {
              yr[c] = static_cast<T>(y[c]);
            }
          }
        }

        float *sto = st_out + bh * K * V;
        for (int r = 0; r < R; ++r) {
          for (int c = 0; c < C; ++c) {
            sto[size_t(lane + SG * r) * V + col0 + c] = st[c][r];
          }
        }
      });
}


// One decode step (B = 1, S = 1) of a GDN layer, from its raw projections to
// the input of the output projection, in a single launch. On top of
// `gdn_fused_launch` it runs the 4-tap causal conv + SiLU (writing the next
// conv state) and the gated RMSNorm, which were ~25 more candle ops per layer
// per token. One work-group per value head, `V / C` sub-groups of `C`
// columns each, so the head's whole output is in one group for the norm.
//
// Rounding follows the op chain it replaces, in the model dtype `T`: the conv
// sum is rounded to `T`, SiLU runs in f32 and rounds to `T`; the norm runs in
// f32 on the `T`-rounded output, rounds to `T`, multiplies by the weight in
// `T`, then multiplies by act(z) in f32 and rounds to `T`.
//
//   qkv      : [conv_dim]      raw projection (before the conv), T
//   conv_in  : [conv_dim, 4]   conv state, T; conv_out the next one
//   conv_w   : [conv_dim, 4]   f32 (already rounded through T)
//   a, b     : [Hv] T;  z, y : [Hv, V] T
//   norm_w   : [V] f32 (already rounded through T)
//   state    : [Hv, K, V] f32
template <int R, int C, typename T>
void gdn_decode_launch(sycl::queue &q, const T *qkv, const T *conv_in, const float *conv_w,
                       T *conv_out, const T *ap, const T *bp, const T *zp, const float *neg_a,
                       const float *dt_bias, const float *norm_w, float eps, bool sigmoid_gate,
                       const float *st_in, float *st_out, T *yp, int Hk, int Hv, int V,
                       int key_dim, bool chunked) {
  constexpr int K = R * SG;
  constexpr int TAPS = 4;
  // candle's `rms_norm` work-group width; V <= NORM_WG (checked by the caller).
  constexpr int NORM_WG = 256;
  const int sgs = V / C;
  const int per_group = Hv / Hk;
  q.submit([&](sycl::handler &cgh) {
    sycl::local_accessor<float, 1> s_y(sycl::range<1>(size_t(V)), cgh);
    sycl::local_accessor<float, 1> s_red(sycl::range<1>(NORM_WG), cgh);
    cgh.parallel_for(
        sycl::nd_range<1>(size_t(Hv) * sgs * SG, size_t(sgs) * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
          const auto sg = it.get_sub_group();
          const int lane = int(sg.get_local_linear_id());
          const int sgi = int(sg.get_group_linear_id());
          const int h = int(it.get_group(0));
          const int col0 = sgi * C;
          const int kh = chunked ? h % Hk : h / per_group;
          // The first value head of each key head writes its Q/K conv state.
          const bool owns_qk = sgi == 0 && (chunked ? h < Hk : h % per_group == 0);

          // Causal conv + SiLU of channel `ch`, optionally storing its next
          // state (the window shifted by one, ending in this token).
          auto conv = [&](int ch, bool store) {
            const T *st = conv_in + size_t(ch) * TAPS;
            const float *w = conv_w + size_t(ch) * TAPS;
            const T x = qkv[ch];
            float acc = 0.f;
            for (int j = 1; j < TAPS; ++j) {
              acc += static_cast<float>(st[j]) * w[j - 1];
            }
            acc += static_cast<float>(x) * w[TAPS - 1];
            if (store) {
              T *dst = conv_out + size_t(ch) * TAPS;
              for (int j = 1; j < TAPS; ++j) {
                dst[j - 1] = st[j];
              }
              dst[TAPS - 1] = x;
            }
            const float r = static_cast<float>(static_cast<T>(acc));
            return static_cast<float>(static_cast<T>(r / (1.f + sycl::exp(-r))));
          };

          float kt[R], qt[R];
          float ssk = 0.f, ssq = 0.f;
          for (int r = 0; r < R; ++r) {
            const int d = kh * K + lane + SG * r;
            qt[r] = conv(d, owns_qk);
            kt[r] = conv(key_dim + d, owns_qk);
            ssk += kt[r] * kt[r];
            ssq += qt[r] * qt[r];
          }
          const float k_inv =
              sycl::rsqrt(sycl::reduce_over_group(sg, ssk, sycl::plus<float>()) + 1e-6f);
          const float q_inv = sycl::rsqrt(float(K)) *
                              sycl::rsqrt(sycl::reduce_over_group(sg, ssq, sycl::plus<float>()) + 1e-6f);
          for (int r = 0; r < R; ++r) {
            kt[r] *= k_inv;
            qt[r] *= q_inv;
          }
          // Every lane needs the C value channels; lane c stores channel c's state.
          float vt[C];
          for (int c = 0; c < C; ++c) {
            vt[c] = conv(2 * key_dim + h * V + col0 + c, lane == c);
          }

          const float beta_t = 1.f / (1.f + sycl::exp(-static_cast<float>(bp[h])));
          const float xa = static_cast<float>(ap[h]) + dt_bias[h];
          const float softplus = xa > 20.f ? xa : sycl::log1p(sycl::exp(xa));
          const float decay = sycl::exp(neg_a[h] * softplus);

          const float *sti = st_in + size_t(h) * K * V;
          float *sto = st_out + size_t(h) * K * V;
          float st[C][R];
          for (int r = 0; r < R; ++r) {
            for (int c = 0; c < C; ++c) {
              st[c][r] = sti[size_t(lane + SG * r) * V + col0 + c];
            }
          }
          float y[C];
          for (int c = 0; c < C; ++c) {
            float acc = 0.f;
            for (int r = 0; r < R; ++r) {
              st[c][r] *= decay;
              acc += st[c][r] * kt[r];
            }
            const float delta =
                (vt[c] - sycl::reduce_over_group(sg, acc, sycl::plus<float>())) * beta_t;
            acc = 0.f;
            for (int r = 0; r < R; ++r) {
              st[c][r] += kt[r] * delta;
              acc += st[c][r] * qt[r];
            }
            y[c] = static_cast<float>(static_cast<T>(sycl::reduce_over_group(sg, acc, sycl::plus<float>())));
          }
          for (int r = 0; r < R; ++r) {
            for (int c = 0; c < C; ++c) {
              sto[size_t(lane + SG * r) * V + col0 + c] = st[c][r];
            }
          }
          // Sum of squares in the order of candle's SYCL `rms_norm` (a
          // 256-wide pairwise tree), so the norm matches the op chain bit for bit.
          const int lid = int(it.get_local_linear_id());
          if (lane < C) {
            s_y[col0 + lane] = y[lane];
          }
          if (lid < NORM_WG) {
            s_red[lid] = 0.f;
          }
          sycl::group_barrier(it.get_group());
          if (lid < V) {
            s_red[lid] = s_y[lid] * s_y[lid];
          }
          sycl::group_barrier(it.get_group());
          for (int stride = NORM_WG / 2; stride > 0; stride >>= 1) {
            if (lid < stride) {
              s_red[lid] += s_red[lid + stride];
            }
            sycl::group_barrier(it.get_group());
          }
          const float m = sycl::sqrt(s_red[0] / float(V) + eps);
          if (lane < C) {
            const int col = col0 + lane;
            const float n = static_cast<float>(static_cast<T>(y[lane] / m));
            const float nw = static_cast<float>(static_cast<T>(n * norm_w[col]));
            const float zf = static_cast<float>(zp[size_t(h) * V + col]);
            const float g = sigmoid_gate ? 1.f / (1.f + sycl::exp(-zf)) : zf / (1.f + sycl::exp(-zf));
            yp[size_t(h) * V + col] = static_cast<T>(nw * g);
          }
        });
  });
}

// `gdn_decode_launch` for compile-time `K` (key) and `V` (value) head sizes,
// laid out for the `[K, V]` state: lanes run along the columns, so a
// sub-group reads 16 consecutive columns of a row (one coalesced load), and a
// head's rows are split over `G` row groups. One work-group of
// `(V / 16) * G` sub-groups (1024 work-items) per value head:
//  1. one work-item per conv channel (`2K + V` of them) runs the conv and
//     SiLU into local memory and writes the next conv state;
//  2. sub-groups 0 and 1 take the L2 norms of k and q, sub-group 2 their dot;
//  3. each lane reads its `K / G` state rows of one column once and forms both
//     dot products from the old state, `a = S^T k` and `b = S^T q`; one
//     local-memory reduction over the row groups gives `delta = (v - decay a)
//     beta` and the output `o = decay b + delta (k . q)` (the delta rule's
//     `S'^T q`, without a second pass); the lane then writes `decay S + k
//     delta`;
//  4. the gated RMS norm over the head's `V` outputs, by sub-group sums.
// Rounding as `gdn_decode_launch` (conv and SiLU through `T`, the norm on the
// `T`-rounded output); the sums are ordered differently.
//
// `S` tokens (1: decode, more: a speculative verify's block) run steps 1-4
// once each, in order, the state staying in registers: each token's output
// and the final conv and recurrent states are exactly those of `S` one-token
// launches. `qkv`, `a`, `b`, `z` and `y` hold `S` rows. With `hist`,
// `conv_out` and `st_out` hold `S` rows too, row `t` the states after token
// `t` (a speculative verify rewinds to any of them).
template <int K, int V, typename T>
void gdn_decode_cols_launch(sycl::queue &q, int S, const T *qkv0, const T *conv_in,
                            const float *conv_w, T *conv_out, const T *ap0, const T *bp0,
                            const T *zp0, const float *neg_a, const float *dt_bias,
                            const float *norm_w, float eps, bool sigmoid_gate, const float *st_in,
                            float *st_out, T *yp0, int Hk, int Hv, int key_dim, bool chunked,
                            bool hist) {
  constexpr int TAPS = 4;
  constexpr int WG = 1024;
  constexpr int NCG = V / SG;          // column groups (sub-groups per row group)
  constexpr int G = WG / (NCG * SG);   // row groups
  constexpr int RPL = K / G;           // state rows per lane
  static_assert(NCG * SG == V && G * NCG * SG == WG && RPL * G == K, "shape");
  static_assert(2 * K + V <= WG, "conv channels per work-group");
  const int per_group = Hv / Hk;
  q.submit([&](sycl::handler &cgh) {
    sycl::local_accessor<float, 1> s_q(sycl::range<1>(K), cgh);
    sycl::local_accessor<float, 1> s_k(sycl::range<1>(K), cgh);
    sycl::local_accessor<float, 1> s_v(sycl::range<1>(V), cgh);
    sycl::local_accessor<float, 1> s_a(sycl::range<1>(G * V), cgh);
    sycl::local_accessor<float, 1> s_b(sycl::range<1>(G * V), cgh);
    sycl::local_accessor<float, 1> s_sc(sycl::range<1>(4 + NCG), cgh);
    cgh.parallel_for(
        sycl::nd_range<1>(size_t(Hv) * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
          const auto sg = it.get_sub_group();
          const int lane = int(sg.get_local_linear_id());
          const int sgi = int(sg.get_group_linear_id());
          const int lid = int(it.get_local_linear_id());
          const int h = int(it.get_group(0));
          const int kh = chunked ? h % Hk : h / per_group;
          const bool owns_qk = chunked ? h < Hk : h % per_group == 0;
          const size_t conv_dim = size_t(2 * key_dim) + size_t(Hv) * V;
          // 3.'s lane: column `c`, rows `rg * RPL ..`, its state in registers.
          const int rg = sgi / NCG;
          const int c = (sgi % NCG) * SG + lane;
          const int r0 = rg * RPL;
          const float *sti = st_in + size_t(h) * K * V;
          const size_t st_row = size_t(Hv) * K * V;
          float *sto = st_out + size_t(h) * K * V + (hist ? size_t(S - 1) * st_row : 0);
          float st[RPL];
#pragma unroll
          for (int i = 0; i < RPL; ++i) {
            st[i] = sti[size_t(r0 + i) * V + c];
          }

          for (int t = 0; t < S; ++t) {
          const T *ap = ap0 + size_t(t) * Hv;
          const T *bp = bp0 + size_t(t) * Hv;
          const T *zp = zp0 + size_t(t) * Hv * V;
          T *yp = yp0 + size_t(t) * Hv * V;
          // 1. Conv + SiLU, one channel per work-item: q, k of key head `kh`,
          //    then v of value head `h`.
          if (lid < 2 * K + V) {
            int ch;
            bool store;
            if (lid < K) {
              ch = kh * K + lid;
              store = owns_qk;
            } else if (lid < 2 * K) {
              ch = key_dim + kh * K + (lid - K);
              store = owns_qk;
            } else {
              ch = 2 * key_dim + h * V + (lid - 2 * K);
              store = true;
            }
            // Element `i` of the channel's sequence: the state's 4 taps,
            // then the `S` tokens' inputs.
            const T *cs = conv_in + size_t(ch) * TAPS;
            auto seq = [&](int i) { return i < TAPS ? cs[i] : qkv0[size_t(i - TAPS) * conv_dim + ch]; };
            const float *w = conv_w + size_t(ch) * TAPS;
            float acc = 0.f;
            for (int j = 1; j < TAPS; ++j) acc += static_cast<float>(seq(t + j)) * w[j - 1];
            acc += static_cast<float>(seq(t + TAPS)) * w[TAPS - 1];
            if (store && (hist || t == S - 1)) {
              T *dst = conv_out + (hist ? size_t(t) * conv_dim * TAPS : 0) + size_t(ch) * TAPS;
              for (int j = 0; j < TAPS; ++j) dst[j] = seq(t + 1 + j);
            }
            const float r = static_cast<float>(static_cast<T>(acc));
            const float y = static_cast<float>(static_cast<T>(r / (1.f + sycl::exp(-r))));
            if (lid < K) {
              s_q[lid] = y;
            } else if (lid < 2 * K) {
              s_k[lid - K] = y;
            } else {
              s_v[lid - 2 * K] = y;
            }
          }
          sycl::group_barrier(it.get_group());

          // 2. Norm factors of k and q, and their raw dot.
          if (sgi < 3) {
            float acc = 0.f;
            for (int i = lane; i < K; i += SG) {
              acc += sgi == 0 ? s_k[i] * s_k[i] : sgi == 1 ? s_q[i] * s_q[i] : s_k[i] * s_q[i];
            }
            acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0) s_sc[sgi] = acc;
          }
          sycl::group_barrier(it.get_group());
          const float k_inv = sycl::rsqrt(s_sc[0] + 1e-6f);
          const float q_inv = sycl::rsqrt(float(K)) * sycl::rsqrt(s_sc[1] + 1e-6f);
          const float kq = s_sc[2] * k_inv * q_inv;

          const float beta_t = 1.f / (1.f + sycl::exp(-static_cast<float>(bp[h])));
          const float xa = static_cast<float>(ap[h]) + dt_bias[h];
          const float softplus = xa > 20.f ? xa : sycl::log1p(sycl::exp(xa));
          const float decay = sycl::exp(neg_a[h] * softplus);

          // 3. This lane's column of the state.
          float a = 0.f, b = 0.f;
#pragma unroll
          for (int i = 0; i < RPL; ++i) {
            a += st[i] * s_k[r0 + i];
            b += st[i] * s_q[r0 + i];
          }
          s_a[rg * V + c] = a * k_inv;
          s_b[rg * V + c] = b * q_inv;
          sycl::group_barrier(it.get_group());
          float sa = 0.f, sb = 0.f;
#pragma unroll
          for (int g = 0; g < G; ++g) {
            sa += s_a[g * V + c];
            sb += s_b[g * V + c];
          }
          const float delta = (s_v[c] - decay * sa) * beta_t;
          const float o = static_cast<float>(static_cast<T>(decay * sb + delta * kq));
          const float kd = delta * k_inv;
#pragma unroll
          for (int i = 0; i < RPL; ++i) {
            st[i] = decay * st[i] + s_k[r0 + i] * kd;
          }
          if (hist && t < S - 1) {
            float *row = sto - size_t(S - 1 - t) * st_row;
#pragma unroll
            for (int i = 0; i < RPL; ++i) row[size_t(r0 + i) * V + c] = st[i];
          }

          // 4. Gated RMS norm over the head's outputs (row group 0 holds them).
          if (rg == 0) {
            const float ss = sycl::reduce_over_group(sg, o * o, sycl::plus<float>());
            if (lane == 0) s_sc[4 + sgi] = ss;
          }
          sycl::group_barrier(it.get_group());
          if (rg == 0) {
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < NCG; ++i) ss += s_sc[4 + i];
            const float m = sycl::sqrt(ss / float(V) + eps);
            const float n = static_cast<float>(static_cast<T>(o / m));
            const float nw = static_cast<float>(static_cast<T>(n * norm_w[c]));
            const float zf = static_cast<float>(zp[size_t(h) * V + c]);
            const float gt =
                sigmoid_gate ? 1.f / (1.f + sycl::exp(-zf)) : zf / (1.f + sycl::exp(-zf));
            yp[size_t(h) * V + c] = static_cast<T>(nw * gt);
          }
          // The next token's writes to local memory wait for this one's reads.
          sycl::group_barrier(it.get_group());
          }
#pragma unroll
          for (int i = 0; i < RPL; ++i) {
            sto[size_t(r0 + i) * V + c] = st[i];
          }
        });
  });
}
} // namespace

template <int KT>
static void gdn_launch(sycl::queue &q, const float *qp, const float *kp,
                       const float *vp, const float *gp, const float *bp,
                       const float *st_in, float *st_out, float *yp, int BH,
                       int S, int Kr, int V, int V_TILE) {
  const int K = (KT > 0) ? KT : Kr;
  const int tiles = (V + V_TILE - 1) / V_TILE;
  const std::size_t local = static_cast<std::size_t>(V_TILE);
  const std::size_t groups = static_cast<std::size_t>(BH) * tiles;

  q.submit([&](sycl::handler &h) {
    h.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(groups * local),
                          sycl::range<1>(local)),
        [=](sycl::nd_item<1> it) {
          const int gid = static_cast<int>(it.get_global_id(0));
          const int bh = gid / V_TILE / tiles;
          const int rem = gid / V_TILE % tiles;
          const int lid = gid % V_TILE;
          const int vcol = rem * V_TILE + lid;
          if (bh >= BH || vcol >= V)
            return;

          float Scol[(KT > 0) ? KT : GDN_MAX_K];
          const float *sti = st_in + static_cast<long long>(bh) * K * V;
          for (int kk = 0; kk < K; ++kk)
            Scol[kk] = sti[kk * V + vcol];

          const float *qb = qp + static_cast<long long>(bh) * S * K;
          const float *kb = kp + static_cast<long long>(bh) * S * K;
          const float *vb = vp + static_cast<long long>(bh) * S * V;
          const float *gb = gp + static_cast<long long>(bh) * S;
          const float *bb = bp + static_cast<long long>(bh) * S;
          float *yb = yp + static_cast<long long>(bh) * S * V;

          for (int t = 0; t < S; ++t) {
            const float decay = sycl::exp(gb[t]);
            const float beta_t = bb[t];
            const float v_t = vb[t * V + vcol];
            const float *kt = kb + static_cast<long long>(t) * K;
            const float *qt = qb + static_cast<long long>(t) * K;

            float kv = 0.f;
            for (int kk = 0; kk < K; ++kk) {
              Scol[kk] *= decay;
              kv += Scol[kk] * kt[kk];
            }
            const float delta = (v_t - kv) * beta_t;

            float y = 0.f;
            for (int kk = 0; kk < K; ++kk) {
              Scol[kk] += kt[kk] * delta;
              y += Scol[kk] * qt[kk];
            }
            yb[t * V + vcol] = y;
          }

          float *sto = st_out + static_cast<long long>(bh) * K * V;
          for (int kk = 0; kk < K; ++kk)
            sto[kk * V + vcol] = Scol[kk];
        });
  });
}

extern "C" int crane_gdn_recurrence_sycl(void *queue, const float *q,
                                        const float *k, const float *v,
                                        const float *g, const float *beta,
                                        const float *state_in, float *state_out,
                                        float *y, int BH, int S, int K, int V,
                                        int V_TILE) {
  try {
    auto &sq = *static_cast<sycl::queue *>(queue);
    if (V_TILE <= 0 || V_TILE > V)
      V_TILE = V;
    if (V % SG_COLS == 0 && (K == 64 || K == 128 || K == 256)) {
      if (K == 64)
        gdn_sg_launch<4, SG_COLS>(sq, q, k, v, g, beta, state_in, state_out, y, BH, S, V);
      else if (K == 128)
        gdn_sg_launch<8, SG_COLS>(sq, q, k, v, g, beta, state_in, state_out, y, BH, S, V);
      else
        gdn_sg_launch<16, SG_COLS>(sq, q, k, v, g, beta, state_in, state_out, y, BH, S, V);
      return 0;
    }
    if (K == 128)
      gdn_launch<128>(sq, q, k, v, g, beta, state_in, state_out, y, BH, S, 128, V,
                      V_TILE);
    else if (K > 0 && K <= GDN_MAX_K)
      gdn_launch<0>(sq, q, k, v, g, beta, state_in, state_out, y, BH, S, K, V,
                    V_TILE);
    else
      return 2; // unsupported head_k_dim
    // No wait: candle's SYCL queue is in-order, so the result buffers are
    // correctly ordered against every later op the launcher queues on it.
    return 0;
  } catch (const sycl::exception &) {
    return 1;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "[crane sycl] %s: %s\n", __func__, e.what());
    return 1;
  } catch (...) {
    return 1;
  }
}

// The fused step (`gdn_fused_launch`). `dtype` tags `qkv`, `a`, `b` and `y`:
// 0 = f32, 1 = f16. Returns 0 on success, 1 on a SYCL error, 2 for an
// unsupported head dim, value width or dtype (the caller then takes the
// unfused path).
extern "C" int crane_gdn_fused_sycl(void *queue, int dtype, const void *qkv, const void *a,
                                    const void *b, const float *neg_a, const float *dt_bias,
                                    const float *state_in, float *state_out, void *y, int B,
                                    int S, int Hk, int Hv, int K, int V, int conv_dim,
                                    int key_dim, int chunked) {
  try {
    auto &sq = *static_cast<sycl::queue *>(queue);
    if (V % SG_COLS != 0 || Hk <= 0 || Hv % Hk != 0 || (dtype != 0 && dtype != 1)) {
      return 2;
    }
    auto run = [&]<int R, typename T>() {
      gdn_fused_launch<R, SG_COLS, T>(sq, static_cast<const T *>(qkv), static_cast<const T *>(a),
                                      static_cast<const T *>(b), neg_a, dt_bias, state_in,
                                      state_out, static_cast<T *>(y), B, S, Hk, Hv, V, conv_dim,
                                      key_dim, chunked != 0);
    };
    auto by_dtype = [&]<int R>() {
      if (dtype == 0) {
        run.template operator()<R, float>();
      } else {
        run.template operator()<R, sycl::half>();
      }
    };
    switch (K) {
    case 64: by_dtype.template operator()<4>(); return 0;
    case 128: by_dtype.template operator()<8>(); return 0;
    case 256: by_dtype.template operator()<16>(); return 0;
    default: return 2;
    }
  } catch (const std::exception &e) {
    std::fprintf(stderr, "[crane sycl] %s: %s\n", __func__, e.what());
    return 1;
  } catch (...) {
    return 1;
  }
}

// The decode step (`gdn_decode_launch`), or `n_tok` of them in one launch
// (`gdn_decode_cols_launch` only). `dtype`: 0 = f32, 1 = f16; `act`: 0 =
// silu, 1 = sigmoid. Returns 0 on success, 1 on a SYCL error, 2 when the
// shapes or dtype are outside what the kernel covers.
extern "C" int crane_gdn_decode_sycl(void *queue, int dtype, int n_tok, const void *qkv,
                                     const void *conv_in,
                                     const float *conv_w, void *conv_out, const void *a,
                                     const void *b, const void *z, const float *neg_a,
                                     const float *dt_bias, const float *norm_w, float eps, int act,
                                     const float *state_in, float *state_out, void *y, int Hk,
                                     int Hv, int K, int V, int key_dim, int chunked,
                                     int hist) {
  try {
    auto &sq = *static_cast<sycl::queue *>(queue);
    if (n_tok <= 0 || V % SG_COLS != 0 || V < 64 || V > 256 || Hk <= 0 || Hv % Hk != 0 ||
        (dtype != 0 && dtype != 1)) {
      return 2;
    }
    // The column-major kernel where its shapes apply (`CRANE_GDN_DECODE_ROWS=1`
    // keeps the older one, for A/B).
    if (K == 128 && V == 128 && 2 * K + V <= 1024 && std::getenv("CRANE_GDN_DECODE_ROWS") == nullptr) {
      auto cols = [&]<typename T>() {
        gdn_decode_cols_launch<128, 128, T>(
            sq, n_tok, static_cast<const T *>(qkv), static_cast<const T *>(conv_in), conv_w,
            static_cast<T *>(conv_out), static_cast<const T *>(a), static_cast<const T *>(b),
            static_cast<const T *>(z), neg_a, dt_bias, norm_w, eps, act == 1, state_in, state_out,
            static_cast<T *>(y), Hk, Hv, key_dim, chunked != 0, hist != 0);
      };
      if (dtype == 0) {
        cols.template operator()<float>();
      } else {
        cols.template operator()<sycl::half>();
      }
      return 0;
    }
    if (n_tok != 1 || hist != 0) {
      return 2;
    }
    auto run = [&]<int R, typename T>() {
      gdn_decode_launch<R, SG_COLS, T>(
          sq, static_cast<const T *>(qkv), static_cast<const T *>(conv_in), conv_w,
          static_cast<T *>(conv_out), static_cast<const T *>(a), static_cast<const T *>(b),
          static_cast<const T *>(z), neg_a, dt_bias, norm_w, eps, act == 1, state_in, state_out,
          static_cast<T *>(y), Hk, Hv, V, key_dim, chunked != 0);
    };
    auto by_dtype = [&]<int R>() {
      if (dtype == 0) {
        run.template operator()<R, float>();
      } else {
        run.template operator()<R, sycl::half>();
      }
    };
    switch (K) {
    case 64: by_dtype.template operator()<4>(); return 0;
    case 128: by_dtype.template operator()<8>(); return 0;
    case 256: by_dtype.template operator()<16>(); return 0;
    default: return 2;
    }
  } catch (const std::exception &e) {
    std::fprintf(stderr, "[crane sycl] %s: %s\n", __func__, e.what());
    return 1;
  } catch (...) {
    return 1;
  }
}
