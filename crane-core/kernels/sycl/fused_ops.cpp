// Fused elementwise kernels for the Intel SYCL backend — the counterpart of
// `kernels/cuda/fused_ops.cu`. Built into `libcrane_gdn_sycl.so` by
// `crane-core/build.rs` (icpx, `--features sycl` only) and driven by
// `ops/fused_ops/sycl_impl.rs`.
//
// `fused_silu_mul` collapses the `narrow(gate) + narrow(up) + silu + mul` op
// chain (candle: 2 real kernel launches after narrow's free views — SiLU then
// multiply) into one submission, mirroring the CUDA/ROCm `fused_silu_mul_*`
// kernels.
//
// `swiglu`/`snake` are the SYCL counterparts of `kernels/cuda/swiglu.cu` /
// `kernels/cuda/snake.cu` — flat one-work-item-per-element kernels, driven by
// `ops/fused_ops/swiglu.rs` / `ops/fused_ops/snake.rs` directly (not through
// `sycl_impl.rs`, since those ops aren't part of the shared fused-op registry
// `sycl_impl.rs` wraps).
#include <sycl/sycl.hpp>
#include <cstdlib>

#include <cstdio>

#include <cfloat>
#include <cmath>
#include <cstdint>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace {

using bf16 = sycl::ext::oneapi::bfloat16;

// dtype tags match `ops/fused_ops/sycl_impl.rs`, `swiglu.rs`, `snake.rs`.
enum { CRANE_FSM_F32 = 0, CRANE_FSM_F16 = 1, CRANE_FSM_BF16 = 2 };

template <typename T>
void fused_silu_mul_launch(sycl::queue &q, const T *gu, T *out,
                           long long n_rows, int isz) {
  const long long total = n_rows * static_cast<long long>(isz);
  q.parallel_for(sycl::range<1>(static_cast<size_t>(total)),
                 [=](sycl::id<1> idx) {
                   long long i = idx[0];
                   long long row = i / isz;
                   long long col = i % isz;
                   const T *base = gu + row * (2LL * isz);
                   float g = static_cast<float>(base[col]);
                   float u = static_cast<float>(base[isz + col]);
                   float silu = g / (1.0f + sycl::exp(-g));
                   out[i] = static_cast<T>(silu * u);
                 });
}

// swiglu(gate, up) = silu(gate) * up, flat over n elements.
template <typename T>
void swiglu_launch(sycl::queue &q, const T *gate, const T *up, T *out,
                   long long n) {
  q.parallel_for(sycl::range<1>(static_cast<size_t>(n)),
                 [=](sycl::id<1> idx) {
                   long long i = idx[0];
                   float g = static_cast<float>(gate[i]);
                   float u = static_cast<float>(up[i]);
                   float silu = g / (1.0f + sycl::exp(-g));
                   out[i] = static_cast<T>(silu * u);
                 });
}

// snake(x, alpha) = x + sin(alpha * x)^2 / alpha, flat over n elements.
template <typename T>
void snake_launch(sycl::queue &q, const T *x, const T *alpha, T *out,
                  long long n) {
  q.parallel_for(sycl::range<1>(static_cast<size_t>(n)),
                 [=](sycl::id<1> idx) {
                   long long i = idx[0];
                   float xv = static_cast<float>(x[i]);
                   float av = static_cast<float>(alpha[i]);
                   float s = sycl::sin(av * xv);
                   out[i] = static_cast<T>(xv + (s * s) / av);
                 });
}

} // namespace

extern "C" int crane_swiglu_sycl(void *queue, int dtype, const void *gate,
                                const void *up, void *out, long long n) {
  try {
    auto &sq = *static_cast<sycl::queue *>(queue);
    switch (dtype) {
    case CRANE_FSM_F32:
      swiglu_launch<float>(sq, static_cast<const float *>(gate),
                           static_cast<const float *>(up),
                           static_cast<float *>(out), n);
      return 0;
    case CRANE_FSM_F16:
      swiglu_launch<sycl::half>(sq, static_cast<const sycl::half *>(gate),
                                static_cast<const sycl::half *>(up),
                                static_cast<sycl::half *>(out), n);
      return 0;
    case CRANE_FSM_BF16:
      swiglu_launch<bf16>(sq, static_cast<const bf16 *>(gate),
                          static_cast<const bf16 *>(up),
                          static_cast<bf16 *>(out), n);
      return 0;
    default:
      return 2; // unsupported dtype
    }
  } catch (const sycl::exception &) {
    return 1;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "[crane sycl] %s: %s\n", __func__, e.what());
    return 1;
  } catch (...) {
    return 1;
  }
}

extern "C" int crane_snake_sycl(void *queue, int dtype, const void *x,
                               const void *alpha, void *out, long long n) {
  try {
    auto &sq = *static_cast<sycl::queue *>(queue);
    switch (dtype) {
    case CRANE_FSM_F32:
      snake_launch<float>(sq, static_cast<const float *>(x),
                          static_cast<const float *>(alpha),
                          static_cast<float *>(out), n);
      return 0;
    case CRANE_FSM_F16:
      snake_launch<sycl::half>(sq, static_cast<const sycl::half *>(x),
                               static_cast<const sycl::half *>(alpha),
                               static_cast<sycl::half *>(out), n);
      return 0;
    case CRANE_FSM_BF16:
      snake_launch<bf16>(sq, static_cast<const bf16 *>(x),
                         static_cast<const bf16 *>(alpha),
                         static_cast<bf16 *>(out), n);
      return 0;
    default:
      return 2; // unsupported dtype
    }
  } catch (const sycl::exception &) {
    return 1;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "[crane sycl] %s: %s\n", __func__, e.what());
    return 1;
  } catch (...) {
    return 1;
  }
}

extern "C" int crane_fused_silu_mul_sycl(void *queue, int dtype,
                                        const void *gate_up, void *out,
                                        long long n_rows, int intermediate_size) {
  try {
    auto &sq = *static_cast<sycl::queue *>(queue);
    switch (dtype) {
    case CRANE_FSM_F32:
      fused_silu_mul_launch<float>(sq, static_cast<const float *>(gate_up),
                                   static_cast<float *>(out), n_rows,
                                   intermediate_size);
      return 0;
    case CRANE_FSM_F16:
      fused_silu_mul_launch<sycl::half>(
          sq, static_cast<const sycl::half *>(gate_up),
          static_cast<sycl::half *>(out), n_rows, intermediate_size);
      return 0;
    default:
      return 2; // unsupported dtype
    }
  } catch (const sycl::exception &) {
    return 1;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "[crane sycl] %s: %s\n", __func__, e.what());
    return 1;
  } catch (...) {
    return 1;
  }
}

namespace {
constexpr int TOPK_SG = 16;
constexpr int TOPK_MAX_EPT = 32;

// One token's routing by one 16-lane sub-group: softmax over `row`'s
// `n_experts` logits, `top_k` rounds of sub-group argmax (ties to the smaller
// expert id), optional renormalization; lane 0 writes `ids` / `ws`.
inline void route_token(sycl::sub_group sg, const float *row, int n_experts, int top_k,
                        int norm_topk, uint32_t *ids, float *ws) {
  const int lane = int(sg.get_local_linear_id());
  const int ept = (n_experts + TOPK_SG - 1) / TOPK_SG;
  float wt[TOPK_MAX_EPT];
  for (int i = 0; i < TOPK_MAX_EPT; ++i) {
    const int e = lane + i * TOPK_SG;
    wt[i] = (i < ept && e < n_experts) ? row[e] : -INFINITY;
  }
  float mx = -INFINITY;
  for (int i = 0; i < ept; ++i) {
    mx = sycl::fmax(mx, wt[i]);
  }
  mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
  float sum = 0.f;
  for (int i = 0; i < ept; ++i) {
    const int e = lane + i * TOPK_SG;
    wt[i] = e < n_experts ? sycl::exp(wt[i] - mx) : 0.f;
    sum += wt[i];
  }
  sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
  for (int i = 0; i < ept; ++i) {
    wt[i] /= sum;
    // NaN never wins a comparison, so it would be re-selected forever.
    if (sycl::isnan(wt[i])) {
      wt[i] = -FLT_MAX;
    }
  }
  float picked = 0.f;
  for (int k = 0; k < top_k; ++k) {
    float best = -INFINITY;
    int best_e = n_experts;
    for (int i = 0; i < ept; ++i) {
      const int e = lane + i * TOPK_SG;
      if (e < n_experts && (wt[i] > best || (wt[i] == best && e < best_e))) {
        best = wt[i];
        best_e = e;
      }
    }
    for (int mask = TOPK_SG / 2; mask > 0; mask /= 2) {
      const float ov = sycl::permute_group_by_xor(sg, best, mask);
      const int oe = sycl::permute_group_by_xor(sg, best_e, mask);
      if (ov > best || (ov == best && oe < best_e)) {
        best = ov;
        best_e = oe;
      }
    }
    if (lane == 0) {
      ids[k] = uint32_t(best_e);
      ws[k] = best;
    }
    picked += best;
    if (best_e % TOPK_SG == lane) {
      wt[best_e / TOPK_SG] = -INFINITY;
    }
  }
  if (norm_topk && lane == 0) {
    const float inv = 1.f / (picked > 0.f ? picked : 1.f);
    for (int k = 0; k < top_k; ++k) {
      ws[k] *= inv;
    }
  }
}

// `route_token` for at most `16 * EPT` experts, with each lane's experts in
// registers indexed only at compile time: `route_token` indexes its array by
// expert at run time, which puts it in memory, and that cost the decode
// router ~20 us of its ~28 on an Arc Pro B70. Each lane keeps its best
// remaining expert; a round takes the sub-group's best (the lower id on a
// tie) and only the winning lane rescans its own. Same softmax and order as
// `route_token`.
template <int EPT>
inline void route_token_regs(sycl::sub_group sg, const float *row, int n_experts, int top_k,
                             int norm_topk, uint32_t *ids, float *ws) {
  const int lane = int(sg.get_local_linear_id());
  float wt[EPT];
  float mx = -INFINITY;
#pragma unroll
  for (int i = 0; i < EPT; ++i) {
    const int e = lane + i * TOPK_SG;
    wt[i] = e < n_experts ? row[e] : -INFINITY;
    mx = sycl::fmax(mx, wt[i]);
  }
  mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < EPT; ++i) {
    const int e = lane + i * TOPK_SG;
    wt[i] = e < n_experts ? sycl::exp(wt[i] - mx) : 0.f;
    sum += wt[i];
  }
  sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
  // This lane's best: experts past `n_experts` never compete.
  auto best_of = [&](float &bv, int &be) {
    bv = -INFINITY;
    be = n_experts;
#pragma unroll
    for (int i = 0; i < EPT; ++i) {
      const int e = lane + i * TOPK_SG;
      if (e < n_experts && (wt[i] > bv || be == n_experts)) {
        bv = wt[i];
        be = e;
      }
    }
  };
#pragma unroll
  for (int i = 0; i < EPT; ++i) {
    wt[i] /= sum;
    // NaN never wins a comparison, so it would be re-selected forever.
    if (sycl::isnan(wt[i])) {
      wt[i] = -FLT_MAX;
    }
  }
  float bv;
  int be;
  best_of(bv, be);
  float picked = 0.f;
  for (int k = 0; k < top_k; ++k) {
    const float win = sycl::reduce_over_group(sg, bv, sycl::maximum<float>());
    const int win_e =
        sycl::reduce_over_group(sg, bv == win ? be : n_experts, sycl::minimum<int>());
    if (lane == 0) {
      ids[k] = uint32_t(win_e);
      ws[k] = win;
    }
    picked += win;
    if (be == win_e) {
#pragma unroll
      for (int i = 0; i < EPT; ++i) {
        if (lane + i * TOPK_SG == win_e) {
          wt[i] = -INFINITY;
        }
      }
      best_of(bv, be);
    }
  }
  if (norm_topk && lane == 0) {
    const float inv = 1.f / (picked > 0.f ? picked : 1.f);
    for (int k = 0; k < top_k; ++k) {
      ws[k] *= inv;
    }
  }
}

// The decode router (`crane_moe_route_sycl`): work-groups of `RT_ROWS` rows,
// each split over `RT_SPLIT` sub-groups.
constexpr int RT_ROWS = 4;
constexpr int RT_SPLIT = 8;
constexpr int RT_WG = RT_ROWS * RT_SPLIT * TOPK_SG;
// Most tokens one launch routes (a speculative verify's block); each needs
// one of the work-group's `RT_ROWS * RT_SPLIT` sub-groups for its routing.
constexpr int RT_MAX_TOK = 8;
static_assert(RT_MAX_TOK <= RT_ROWS * RT_SPLIT, "a sub-group per token");

// A router weight as float: F32, or BF16 stored as its upper 16 bits.
inline float router_w(float w) { return w; }
inline float router_w(uint16_t w) { return sycl::bit_cast<float>(uint32_t(w) << 16); }

template <int M, typename X, typename W>
void moe_route_launch(sycl::queue &q, const X *x, const W *w, int n_rows, int hidden,
                      float *logits, uint32_t *done, int n_experts, int top_k, int norm_topk,
                      uint32_t *ids, float *ws) {
  // Values per lane per step: one 16-byte load of weights.
  constexpr int V = 16 / int(sizeof(W));
  const size_t groups = size_t((n_rows + RT_ROWS - 1) / RT_ROWS);
  const int part_cols = hidden / RT_SPLIT;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> part(sycl::range<1>(M * RT_ROWS * RT_SPLIT), h);
    sycl::local_accessor<int, 1> last(sycl::range<1>(1), h);
    h.parallel_for(
        sycl::nd_range<1>(groups * RT_WG, RT_WG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(TOPK_SG)]] {
          const auto sg = it.get_sub_group();
          const int s = int(sg.get_group_linear_id());
          const int lane = int(sg.get_local_linear_id());
          const int r = s / RT_SPLIT, k = s % RT_SPLIT;
          const int row = int(it.get_group_linear_id()) * RT_ROWS + r;
          // `M` tokens: each weight vector is read once and dotted with
          // every token's activations, each token's sum in the same order as
          // alone (`M == 1`), so its logits are bit-identical.
          float acc[M];
#pragma unroll
          for (int t = 0; t < M; ++t) acc[t] = 0.f;
          if (row < n_rows) {
            const W *wr = w + size_t(row) * hidden + size_t(k) * part_cols;
            for (int c = lane * V; c < part_cols; c += TOPK_SG * V) {
              const auto wv = *reinterpret_cast<const sycl::vec<W, V> *>(wr + c);
#pragma unroll
              for (int t = 0; t < M; ++t) {
                const X *xs = x + size_t(t) * hidden + size_t(k) * part_cols;
                const auto xv = *reinterpret_cast<const sycl::vec<X, V> *>(xs + c);
#pragma unroll
                for (int e = 0; e < V; ++e) {
                  acc[t] += router_w(wv[e]) * static_cast<float>(xv[e]);
                }
              }
            }
          }
#pragma unroll
          for (int t = 0; t < M; ++t) {
            acc[t] = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
            if (lane == 0) {
              part[t * RT_ROWS * RT_SPLIT + s] = acc[t];
            }
          }
          sycl::group_barrier(it.get_group());
          if (k == 0 && lane == 0 && row < n_rows) {
#pragma unroll
            for (int t = 0; t < M; ++t) {
              float sum = 0.f;
              for (int j = 0; j < RT_SPLIT; ++j) {
                sum += part[t * RT_ROWS * RT_SPLIT + r * RT_SPLIT + j];
              }
              logits[size_t(t) * n_rows + row] = sum;
            }
          }
          // The last work-group to finish routes the token: once the
          // barrier has ordered this group's logits, one work-item publishes
          // them at device scope and counts the group in. (A device-scope
          // fence in every work-item cost the launch ~20 us on an Arc Pro
          // B70.)
          sycl::group_barrier(it.get_group());
          if (it.get_local_linear_id() == 0) {
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
            sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>
                counter(*done);
            last[0] = counter.fetch_add(1u) == uint32_t(groups - 1);
          }
          sycl::group_barrier(it.get_group());
          if (last[0]) {
            sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
            // Sub-group `t` routes token `t`.
            if (s < M) {
              const float *lt = logits + size_t(s) * n_rows;
              uint32_t *it_ids = ids + size_t(s) * top_k;
              float *it_ws = ws + size_t(s) * top_k;
              if (n_experts <= 16 * TOPK_SG) {
                route_token_regs<16>(sg, lt, n_experts, top_k, norm_topk, it_ids, it_ws);
              } else {
                route_token_regs<TOPK_MAX_EPT>(sg, lt, n_experts, top_k, norm_topk, it_ids,
                                               it_ws);
              }
            }
            if (it.get_local_linear_id() == 0) {
              // Ready for the next launch (and for a recorded graph's replay).
              *done = 0;
            }
          }
        });
  });
}
} // namespace

// Fused top-K MoE routing, the SYCL port of `kernels/cuda/topk_moe.cu`
// (`route_token` per token). One 16-lane sub-group per token; up to
// 32 * 16 = 512 experts (see `topk_moe.rs`'s `MAX_FUSED_EXPERTS`). `logits`
// [n_tokens, n_experts] F32 in, `out_ids` [n_tokens, top_k] U32 and
// `out_weights` [n_tokens, top_k] F32 out.
extern "C" int crane_topk_moe_sycl(void *queue, const float *logits, uint32_t *out_ids,
                                   float *out_weights, int n_tokens, int n_experts, int top_k,
                                   int norm_topk) {
  try {
    auto &q = *static_cast<sycl::queue *>(queue);
    q.parallel_for(
        sycl::nd_range<1>(size_t(n_tokens) * TOPK_SG, TOPK_SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(TOPK_SG)]] {
          const size_t token = it.get_group_linear_id();
          route_token(it.get_sub_group(), logits + token * n_experts, n_experts, top_k,
                      norm_topk, out_ids + token * top_k, out_weights + token * top_k);
        });
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "[crane sycl] %s: %s\n", __func__, e.what());
    return 1;
  } catch (...) {
    return 1;
  }
}

// The router and routing of `n_tok` tokens (1..8: decode, or a speculative
// verify's block) in one launch: `logits[t, i] = w[i] . x[t]` for the
// `n_rows` rows of `w` (`[n_rows, hidden]`; rows past `n_experts`, such as a
// folded shared-expert gate, are computed but not routed), then
// `crane_topk_moe_sycl`'s routing of each token over the first `n_experts`,
// run by the last work-group to finish (`route_token_regs`). Each token's
// logits and routing are bit-identical to routing it alone. `x` is `[n_tok,
// hidden]`, `logits` `[n_tok, n_rows]`, `out_ids` / `out_weights` `[n_tok,
// top_k]`. `done` is a zeroed counter the kernel leaves
// zeroed. `x` is f32 (`x_dtype` 0) or f16 (1), `w` F32 (`w_dtype` 0) or BF16
// (1). Returns 2 for a shape it does not cover (`hidden` a multiple of 32
// for F32, 64 for BF16; at most 512 experts; 1..8 tokens) or for `x` not
// 32-byte or `w` not 16-byte aligned (both are read in vectors).
extern "C" int crane_moe_route_sycl(void *queue, int x_dtype, const void *x, int n_tok,
                                    int w_dtype, const void *w, int n_rows, int hidden,
                                    float *logits, uint32_t *done, int n_experts, int top_k,
                                    int norm_topk, uint32_t *out_ids, float *out_weights) {
  // Each split's columns are read in vectors of 4 F32 or 8 BF16 weights.
  const int step = RT_SPLIT * (w_dtype == 1 ? 8 : 4);
  if (hidden <= 0 || hidden % step != 0 || n_experts > n_rows || (w_dtype != 0 && w_dtype != 1) ||
      (x_dtype != 0 && x_dtype != 1) || n_experts > TOPK_SG * TOPK_MAX_EPT || top_k <= 0 ||
      top_k > n_experts || n_tok < 1 || n_tok > RT_MAX_TOK ||
      reinterpret_cast<uintptr_t>(x) % 32 != 0 ||
      reinterpret_cast<uintptr_t>(w) % 16 != 0) {
    return 2;
  }
  try {
    auto &q = *static_cast<sycl::queue *>(queue);
    auto go = [&](auto xt, auto wt) {
      using X = decltype(xt);
      using W = decltype(wt);
      auto launch = [&]<int M>() {
        moe_route_launch<M>(q, static_cast<const X *>(x), static_cast<const W *>(w), n_rows,
                            hidden, logits, done, n_experts, top_k, norm_topk, out_ids,
                            out_weights);
      };
      switch (n_tok) {
      case 1: launch.template operator()<1>(); break;
      case 2: launch.template operator()<2>(); break;
      case 3: launch.template operator()<3>(); break;
      case 4: launch.template operator()<4>(); break;
      case 5: launch.template operator()<5>(); break;
      case 6: launch.template operator()<6>(); break;
      case 7: launch.template operator()<7>(); break;
      default: launch.template operator()<8>(); break;
      }
    };
    if (x_dtype == 0) {
      w_dtype == 0 ? go(float{}, float{}) : go(float{}, uint16_t{});
    } else {
      w_dtype == 0 ? go(sycl::half{}, float{}) : go(sycl::half{}, uint16_t{});
    }
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "[crane sycl] %s: %s\n", __func__, e.what());
    return 1;
  } catch (...) {
    return 1;
  }
}

// Element-wise `atan2(y, x)`, the SYCL counterpart of
// `kernels/cuda/atan2.cu` / `kernels/metal/atan2.metal`, computed in f32
// (`sycl::atan2` keeps IEEE quadrants and signed zeros; `atan2(0, 0) = 0`).
// dtype tags: 0 = f32, 1 = f16.
extern "C" int crane_atan2_sycl(void *queue, int dtype, const void *y, const void *x, void *out,
                                size_t n) {
  try {
    auto &q = *static_cast<sycl::queue *>(queue);
    auto run = [&](auto t) {
      using T = decltype(t);
      const T *yp = static_cast<const T *>(y);
      const T *xp = static_cast<const T *>(x);
      T *op = static_cast<T *>(out);
      q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        op[i] = static_cast<T>(sycl::atan2(static_cast<float>(yp[i]), static_cast<float>(xp[i])));
      });
    };
    if (dtype == 0) {
      run(float{});
    } else if (dtype == 1) {
      run(sycl::half{});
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

// `MoE` combine (`ops/fused_ops/moe_combine.rs`): `out[t, h] = sum_k w[t, k] *
// y[row(t, k), h]`, with `row(t, k) = rows[t * K + k]`, or `t * K + k` when
// `rows` is null. `y` is f32 (`y_f16 == 0`) or f16; `out` likewise by
// `out_f16`. The sum runs over `k` in order, in f32, as the op chain it
// replaces does. With `shared` non-null (`[tokens, H]` in the out dtype),
// the gated shared expert is added too: `out + shared * sigmoid(logit[t *
// logit_stride])`, rounding to the out dtype after each step as the separate
// cast, sigmoid, multiply and add did. Returns 0 on success, 1 on a SYCL
// error.
extern "C" int crane_moe_combine_sycl(void *queue, const void *y, int y_f16, const uint32_t *rows,
                                      const float *w, void *out, int out_f16, int tokens, int K,
                                      int H, const void *shared, const float *logit,
                                      int logit_stride) {
  try {
    auto &q = *static_cast<sycl::queue *>(queue);
    auto run = [&]<typename Y, typename O>(const Y *yp, O *op) {
      const O *sp = static_cast<const O *>(shared);
      q.parallel_for(sycl::range<2>(size_t(tokens), size_t(H)), [=](sycl::id<2> id) {
        const size_t t = id[0], h = id[1];
        float acc = 0.f;
        for (int k = 0; k < K; ++k) {
          const size_t p = t * size_t(K) + size_t(k);
          const size_t r = rows ? size_t(rows[p]) : p;
          acc += w[p] * static_cast<float>(yp[r * size_t(H) + h]);
        }
        O routed = static_cast<O>(acc);
        if (sp != nullptr) {
          const O l = static_cast<O>(logit[t * size_t(logit_stride)]);
          const O g = static_cast<O>(1.f / (1.f + sycl::exp(-static_cast<float>(l))));
          const O m = static_cast<O>(static_cast<float>(sp[t * size_t(H) + h]) *
                                     static_cast<float>(g));
          routed = static_cast<O>(static_cast<float>(routed) + static_cast<float>(m));
        }
        op[t * size_t(H) + h] = routed;
      });
    };
    using half = sycl::half;
    if (y_f16) {
      const auto *yp = static_cast<const half *>(y);
      out_f16 ? run(yp, static_cast<half *>(out)) : run(yp, static_cast<float *>(out));
    } else {
      const auto *yp = static_cast<const float *>(y);
      out_f16 ? run(yp, static_cast<half *>(out)) : run(yp, static_cast<float *>(out));
    }
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "[crane sycl] %s: %s\n", __func__, e.what());
    return 1;
  } catch (...) {
    return 1;
  }
}
