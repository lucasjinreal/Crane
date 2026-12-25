// llama.cpp i-quant weight kernels for the Intel SYCL backend: IQ4_NL,
// IQ4_XS, IQ2_S, IQ3_XXS, IQ3_S and Q2_0, plus the k-quants Q4_K, Q5_K and
// Q6_K for packed MoE experts (see `crane-core/src/quantized/iquant.rs` for
// the block layouts). Built into
// `libcrane_gdn_sycl.so` by `crane-core/build.rs` (icpx, `--features sycl`
// only) and driven by `ops/quant_iq/sycl.rs`.
//
// Every format here splits a row into 32-value chunks that decode on their
// own (an IQ4_NL block, a Q2_0 half-block, or one 32-value group of a
// 256-value super-block), so both entry points are written against one per-type
// `decode32`:
//
// - `matvec`: one 16-lane sub-group per output row; lanes stride over the
//   row's chunks, decode, dot against the f32 activations, and reduce. With
//   an expert-id array it is the `MoE` "matmul by id": input row `p` uses
//   expert `ids[p]`'s slice of a packed `[experts, rows, cols]` tensor and
//   activation row `p / x_div`, so routing never leaves the device.
// - `dequant`: one work-item per chunk, optionally over a list of experts,
//   feeding prefill-sized matmuls (oneMKL GEMMs on the XMX engines).
//
// Activations are not quantized to int8 (no portable `dp4a` across Intel GPU
// generations); the dot product is plain f32. Decoders follow the CPU
// reference's float operation order, so `dequant` is bit-identical to it.
#include <sycl/sycl.hpp>

#include <cstdio>
#include <cstring>

#include "iq_grids.h"

namespace {

using namespace crane_iq;

constexpr int QK_K = 256;
constexpr int SG = 16;          // sub-group width
constexpr int ROWS_PER_WG = 4;  // output rows (sub-groups) per work-group

// Type tags match `IQuantType::sycl_tag` in `ops/quant_iq/sycl.rs`.
enum Ty { IQ4_NL = 0, IQ4_XS = 1, IQ2_S = 2, IQ3_XXS = 3, IQ3_S = 4, Q2_0 = 5, Q4_K = 6, Q5_K = 7, Q6_K = 8 };
// dtype tags match `dtype_tag` there.
enum { OUT_F32 = 0, OUT_F16 = 1 };

template <int TY> constexpr int block_values() {
  return TY == IQ4_NL ? 32 : TY == Q2_0 ? 64 : QK_K;
}
template <int TY> constexpr int block_bytes() {
  switch (TY) {
  case IQ4_NL: return 2 + 16;
  case IQ4_XS: return 2 + 2 + QK_K / 64 + QK_K / 2;
  case IQ2_S: return 2 + QK_K / 4 + QK_K / 16;
  case IQ3_XXS: return 2 + 3 * QK_K / 8;
  case IQ3_S: return 2 + 13 * QK_K / 32 + QK_K / 64;
  case Q4_K: return 2 + 2 + 12 + QK_K / 2;
  case Q5_K: return 2 + 2 + 12 + QK_K / 8 + QK_K / 2;
  case Q6_K: return QK_K / 2 + QK_K / 4 + QK_K / 16 + 2;
  default: return 2 + 64 / 4; // Q2_0
  }
}

inline constexpr float kvalues_iq4nl[16] = {-127.f, -104.f, -83.f, -65.f, -49.f, -35.f,
                                            -22.f,  -10.f,  1.f,   13.f,  25.f,  38.f,
                                            53.f,   69.f,   89.f,  113.f};

// `p` points at a little-endian f16; no alignment assumed.
inline float load_half(const uint8_t *p) {
  sycl::half h;
  auto *hp = reinterpret_cast<uint8_t *>(&h);
  hp[0] = p[0];
  hp[1] = p[1];
  return static_cast<float>(h);
}

inline float grid_byte(uint64_t entry, int j) { return float((entry >> (8 * j)) & 0xff); }
inline float signed_val(float v, uint8_t signs, int j) { return (signs >> j) & 1 ? -v : v; }
// ggml `ksigns_iq2xs`: seven sign bits plus one keeping the negatives even.
inline uint8_t ksigns(uint32_t bits7) {
  const uint32_t b = bits7 & 127;
  return uint8_t(b | ((sycl::popcount(b) & 1) << 7));
}

// The 32 bytes at `p` (2-byte aligned) as 8 little-endian words, read with
// aligned 4-byte loads.
inline void load32(const uint8_t *p, uint32_t out[8]) {
  const size_t mis = reinterpret_cast<uintptr_t>(p) & 3;
  const auto *a = reinterpret_cast<const uint32_t *>(p - mis);
  if (mis == 0) {
    for (int i = 0; i < 8; ++i) {
      out[i] = a[i];
    }
  } else {
    // 2 bytes past a boundary: each word straddles two aligned ones.
    uint32_t prev = a[0];
    for (int i = 0; i < 8; ++i) {
      const uint32_t next = a[i + 1];
      out[i] = (prev >> 16) | (next << 16);
      prev = next;
    }
  }
}

// Decodes chunk `c` (values 32c..32c+31) of `row` into `w`.
template <int TY> inline void decode32(const uint8_t *row, int c, float *w) {
  if constexpr (TY == IQ4_NL) {
    const uint8_t *blk = row + size_t(c) * block_bytes<TY>();
    const float d = load_half(blk);
    for (int j = 0; j < 16; ++j) {
      w[j] = d * kvalues_iq4nl[blk[2 + j] & 0xf];
      w[j + 16] = d * kvalues_iq4nl[blk[2 + j] >> 4];
    }
  } else if constexpr (TY == Q2_0) {
    const uint8_t *blk = row + size_t(c / 2) * block_bytes<TY>();
    const float d = load_half(blk);
    const uint8_t *qs = blk + 2 + 8 * (c % 2);
    for (int j = 0; j < 32; ++j) {
      w[j] = d * (float((qs[j / 4] >> (2 * (j % 4))) & 3) - 1.f);
    }
  } else {
    const uint8_t *blk = row + size_t(c / 8) * block_bytes<TY>();
    const int ib = c % 8;
    // Q6_K keeps its scale after the values.
    const float d = load_half(blk + (TY == Q6_K ? block_bytes<TY>() - 2 : 0));
    if constexpr (TY == IQ4_XS) {
      const int scales_h = int(blk[2]) | (int(blk[3]) << 8);
      const int lo = (blk[4 + ib / 2] >> (4 * (ib % 2))) & 0xf;
      const int hi = (scales_h >> (2 * ib)) & 3;
      const float dl = d * float((lo | (hi << 4)) - 32);
      const uint8_t *q = blk + 4 + QK_K / 64 + 16 * ib;
      for (int j = 0; j < 16; ++j) {
        w[j] = dl * kvalues_iq4nl[q[j] & 0xf];
        w[j + 16] = dl * kvalues_iq4nl[q[j] >> 4];
      }
    } else if constexpr (TY == IQ2_S) {
      const uint8_t *qs = blk + 2;
      const uint8_t *signs = qs + QK_K / 8;
      const uint8_t *qh = blk + 2 + QK_K / 4;
      const uint8_t sc = blk[2 + QK_K / 4 + QK_K / 32 + ib];
      const float db[2] = {d * (0.5f + float(sc & 0xf)) * 0.25f,
                           d * (0.5f + float(sc >> 4)) * 0.25f};
      for (int l = 0; l < 4; ++l) {
        const int idx = qs[4 * ib + l] | ((int(qh[ib]) << (8 - 2 * l)) & 0x300);
        const uint64_t g = iq2s_grid[idx];
        const uint8_t s = signs[4 * ib + l];
        for (int j = 0; j < 8; ++j) {
          w[8 * l + j] = signed_val(db[l / 2] * grid_byte(g, j), s, j);
        }
      }
    } else if constexpr (TY == IQ3_XXS) {
      const uint8_t *qs = blk + 2 + 8 * ib;
      const uint8_t *sas = blk + 2 + QK_K / 4 + 4 * ib;
      const uint32_t aux =
          uint32_t(sas[0]) | (uint32_t(sas[1]) << 8) | (uint32_t(sas[2]) << 16) | (uint32_t(sas[3]) << 24);
      const float db = d * (0.5f + float(aux >> 28)) * 0.5f;
      for (int l = 0; l < 4; ++l) {
        const uint8_t s = ksigns(aux >> (7 * l));
        const uint64_t g1 = iq3xxs_grid[qs[2 * l]];
        const uint64_t g2 = iq3xxs_grid[qs[2 * l + 1]];
        for (int j = 0; j < 4; ++j) {
          w[8 * l + j] = signed_val(db * grid_byte(g1, j), s, j);
          w[8 * l + 4 + j] = signed_val(db * grid_byte(g2, j), s, j + 4);
        }
      }
    } else if constexpr (TY == Q4_K || TY == Q5_K) {
      // ggml `get_scale_min_k4`: eight 6-bit scale/min pairs in 12 bytes.
      const uint8_t *sc = blk + 4;
      int s, m;
      if (ib < 4) {
        s = sc[ib] & 63;
        m = sc[ib + 4] & 63;
      } else {
        s = (sc[ib + 4] & 0xf) | ((sc[ib - 4] >> 6) << 4);
        m = (sc[ib + 4] >> 4) | ((sc[ib] >> 6) << 4);
      }
      const float dl = d * float(s);
      const float ml = load_half(blk + 2) * float(m);
      // Sub-blocks 2k and 2k+1 share 32 bytes: low nibbles, then high. The
      // blocks (144 / 176 bytes) keep these 4-byte aligned, so they are read
      // a word at a time: per-byte loads halve the kernels' throughput.
      const auto *q = reinterpret_cast<const uint32_t *>(
          blk + (TY == Q5_K ? 16 + QK_K / 8 : 16) + 32 * (ib / 2));
      const int shift = 4 * (ib % 2);
      for (int i = 0; i < 8; ++i) {
        const uint32_t qw = q[i];
        uint32_t hw = 0;
        if constexpr (TY == Q5_K) {
          hw = reinterpret_cast<const uint32_t *>(blk + 16)[i];
        }
        for (int b = 0; b < 4; ++b) {
          int v = int((qw >> (8 * b + shift)) & 0xf);
          if constexpr (TY == Q5_K) {
            v |= int((hw >> (8 * b + ib)) & 1) << 4;
          }
          w[4 * i + b] = dl * float(v) - ml;
        }
      }
    } else if constexpr (TY == Q6_K) {
      // Each half of the block covers 128 values in four groups of 32: group
      // k takes the low (k < 2) or high nibbles of 32 `ql` bytes and bits
      // 2k..2k+1 of 32 `qh` bytes, with one i8 scale per 16 values.
      const int half = ib / 4;
      const int k = ib % 4;
      // The 210-byte blocks are only 2-byte aligned, so the 32 `ql` / `qh`
      // bytes are read as words from the 4-byte boundary at or below them
      // (`load32`); byte or halfword loads cut the throughput several-fold.
      const uint8_t *ql = blk + 64 * half + 32 * (k & 1);
      const uint8_t *qh = blk + QK_K / 2 + 32 * half;
      const auto *sc = reinterpret_cast<const int8_t *>(blk + QK_K / 2 + QK_K / 4) + 8 * half + 2 * k;
      // One i8 scale per 16 values, read once up front.
      const float scale[2] = {float(sc[0]), float(sc[1])};
      uint32_t lw[8], hw[8];
      load32(ql, lw);
      load32(qh, hw);
      for (int i = 0; i < 8; ++i) {
        for (int b = 0; b < 4; ++b) {
          const int j = 4 * i + b;
          const int v = int((lw[i] >> (8 * b + 4 * (k >> 1))) & 0xf) |
                        (int((hw[i] >> (8 * b + 2 * k)) & 3) << 4);
          w[j] = d * scale[j / 16] * float(v - 32);
        }
      }
    } else { // IQ3_S
      const uint8_t *qs = blk + 2 + 8 * ib;
      const int qh = blk[2 + QK_K / 4 + ib];
      const uint8_t *signs = blk + 2 + QK_K / 4 + QK_K / 32 + 4 * ib;
      const int sc = (blk[2 + QK_K / 4 + QK_K / 32 + QK_K / 8 + ib / 2] >> (4 * (ib % 2))) & 0xf;
      const float db = d * float(1 + 2 * sc);
      for (int l = 0; l < 4; ++l) {
        const uint64_t g1 = iq3s_grid[qs[2 * l] | ((qh << (8 - 2 * l)) & 256)];
        const uint64_t g2 = iq3s_grid[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)];
        for (int j = 0; j < 4; ++j) {
          w[8 * l + j] = signed_val(db * grid_byte(g1, j), signs[l], j);
          w[8 * l + 4 + j] = signed_val(db * grid_byte(g2, j), signs[l], j + 4);
        }
      }
    }
  }
}

template <int TY> inline size_t row_bytes(int cols) {
  return size_t(cols / block_values<TY>()) * block_bytes<TY>();
}

template <int TY, typename T, typename X>
void matvec_launch(sycl::queue &q, const uint8_t *packed, size_t expert_stride,
                   const uint32_t *ids, int x_div, const X *input, T *output,
                   int pairs, int out_rows, int cols) {
  const size_t rb = row_bytes<TY>(cols);
  const int chunks = cols / 32;
  const size_t row_groups = size_t((out_rows + ROWS_PER_WG - 1) / ROWS_PER_WG);
  q.parallel_for(
      sycl::nd_range<2>({size_t(pairs), row_groups * ROWS_PER_WG * SG}, {1, ROWS_PER_WG * SG}),
      [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int p = int(it.get_global_id(0));
        const int row = int(it.get_group(1)) * ROWS_PER_WG + int(sg.get_group_linear_id());
        // Uniform across the sub-group, so the reduction below stays legal.
        if (row >= out_rows) {
          return;
        }
        const int lane = int(sg.get_local_linear_id());
        const size_t expert = ids ? size_t(ids[p]) : 0;
        const uint8_t *r = packed + expert * expert_stride + size_t(row) * rb;
        const X *x = input + size_t(p / x_div) * cols;
        float acc = 0.f;
        float w[32];
        for (int c = lane; c < chunks; c += SG) {
          decode32<TY>(r, c, w);
          const X *xc = x + 32 * c;
          for (int j = 0; j < 32; ++j) {
            acc += w[j] * static_cast<float>(xc[j]);
          }
        }
        acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) {
          output[size_t(p) * out_rows + row] = static_cast<T>(acc);
        }
      });
}

// Decodes `n_mats` matrices of `n_rows` x `cols`: matrix `m` is expert
// `ids[m]` of `packed` (`expert_stride` bytes apart), or the only one when
// `ids` is null. Output is `[n_mats, n_rows, cols]`.
//
// Each lane decodes one 32-value chunk; consecutive chunks are contiguous in
// the output, so a sub-group's 16 chunks are one 512-value span. They are
// staged in local memory and written back with each store instruction
// covering a contiguous run across the lanes; writing straight from each
// lane's own chunk spreads every store instruction over the whole span.
template <int TY, typename T>
void dequant_launch(sycl::queue &q, const uint8_t *packed, size_t expert_stride,
                    const uint32_t *ids, T *output, int n_mats, int n_rows, int cols) {
  constexpr int WG = 4 * SG;
  constexpr int V = 16 / sizeof(T); // values per 16-byte store
  const size_t rb = row_bytes<TY>(cols);
  const size_t chunks = size_t(cols / 32);
  const size_t total = size_t(n_mats) * size_t(n_rows) * chunks;
  const size_t groups = (total + WG - 1) / WG;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<T, 1> stage(sycl::range<1>(WG * 32), h);
    h.parallel_for(
        sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
          const auto sg = it.get_sub_group();
          const size_t g = it.get_global_id(0);
          const int lid = int(it.get_local_id(0));
          const int lane = int(sg.get_local_linear_id());
          const int sg_base = lid - lane; // first lane of this sub-group in the group
          if (g < total) {
            const size_t mat_row = g / chunks;
            const int c = int(g % chunks);
            const size_t m = mat_row / size_t(n_rows);
            const size_t row = mat_row % size_t(n_rows);
            const size_t expert = ids ? size_t(ids[m]) : 0;
            float w[32];
            decode32<TY>(packed + expert * expert_stride + row * rb, c, w);
            for (int j = 0; j < 32; ++j) {
              stage[size_t(lid) * 32 + j] = static_cast<T>(w[j]);
            }
          }
          sycl::group_barrier(sg);
          // The sub-group's span starts at chunk `g - lane`; store `i` of lane
          // `l` covers values `(i * SG + l) * V` onwards within it.
          const size_t first = g - size_t(lane);
          for (int i = 0; i < 32 / V; ++i) {
            const int off = (i * SG + lane) * V;
            if (first + size_t(off / 32) < total) {
              sycl::vec<T, V> v;
              for (int e = 0; e < V; ++e) {
                v[e] = stage[size_t(sg_base) * 32 + off + e];
              }
              *reinterpret_cast<sycl::vec<T, V> *>(output + first * 32 + off) = v;
            }
          }
        });
  });
}

// ---- Decode MoE (one token, or a verify block), routed and shared fused ---
// `moe_up_launch` and `moe_down_launch` replace the routed gate / up / down
// `matvec_launch`es, their SwiGLU and the combine, and the shared expert's
// two mat-vecs and SwiGLU. Routed experts keep `matvec_launch`'s arithmetic
// (lane-strided chunks, a sub-group reduction, f32 throughout) and the
// SwiGLU / combine formulas of `fused_ops.cpp`, so their part of the output
// is unchanged. The shared expert is Q8_0 in the candle fork's device layout
// (a tensor's `32 * n_blocks` quants, then its `n_blocks` f16 scales),
// dotted against float activations.

// Q8_0 chunk `blk` (32 values) of a tensor in the fork's device layout.
inline void decode32_q8_0(const uint8_t *qs, const sycl::half *d, size_t blk, float *w) {
  const float scale = static_cast<float>(d[blk]);
  const auto *src = reinterpret_cast<const sycl::int4 *>(qs + blk * 32);
  int8_t q[32];
  const sycl::int4 lo = src[0], hi = src[1];
  std::memcpy(q, &lo, 16);
  std::memcpy(q + 16, &hi, 16);
  for (int j = 0; j < 32; ++j) {
    w[j] = scale * float(q[j]);
  }
}

inline float silu_mul(float g, float u) {
  const float silu = g / (1.0f + sycl::exp(-g));
  return silu * u;
}

// ---- int8 activations -----------------------------------------------------
// The K-quant experts and the Q8_0 shared expert can instead be dotted with
// int8 activations, as llama.cpp's mat-vecs are: the activation is rounded to
// int8 per 32 values (`d = amax / 127`, ggml's Q8_1), and each 32-value chunk
// is an exact integer sum of 4-way int8 products, scaled once. That replaces
// about four float operations per weight with one per four, at the cost of
// the activation's int8 rounding.

// Weight types with an int8 chunk dot.
template <int TY> constexpr bool has_q8_dot() { return TY == Q4_K || TY == Q5_K || TY == Q6_K; }

// `acc` plus the four int8 products of `a` and `b`, as packed bytes.
inline int dot4(uint32_t a, uint32_t b, int acc) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    acc += int(int8_t(a >> (8 * i))) * int(int8_t(b >> (8 * i)));
  }
  return acc;
}

// One token's activations rounded to int8 per 32 values: `xq` the quants,
// `xd` each chunk's scale, `xs` each chunk's sum of quants.
struct Q8X {
  const int8_t *xq;
  const float *xd;
  const int *xs;
};

// Rounds the `n_chunks` 32-value chunks of `x` (f32 or f16) to int8, one
// sub-group per chunk, two values per lane.
template <typename X>
void quantize_x_launch(sycl::queue &q, const X *x, size_t n_chunks, int8_t *xq, float *xd,
                       int *xs) {
  constexpr size_t WG = 8 * SG;
  const size_t wgs = (n_chunks * SG + WG - 1) / WG;
  q.parallel_for(sycl::nd_range<1>(wgs * WG, WG),
                 [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
    const auto sg = it.get_sub_group();
    const size_t chunk = it.get_group(0) * (WG / SG) + sg.get_group_linear_id();
    if (chunk >= n_chunks) {
      return;
    }
    const size_t lane = sg.get_local_linear_id();
    const float v0 = static_cast<float>(x[32 * chunk + 2 * lane]);
    const float v1 = static_cast<float>(x[32 * chunk + 2 * lane + 1]);
    const float amax = sycl::reduce_over_group(
        sg, sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)), sycl::maximum<float>());
    const float d = amax / 127.f;
    const float id = d != 0.f ? 1.f / d : 0.f;
    const int q0 = int(sycl::round(v0 * id)), q1 = int(sycl::round(v1 * id));
    xq[32 * chunk + 2 * lane] = int8_t(q0);
    xq[32 * chunk + 2 * lane + 1] = int8_t(q1);
    const int sum = sycl::reduce_over_group(sg, q0 + q1, sycl::plus<int>());
    if (lane == 0) {
      xd[chunk] = d;
      xs[chunk] = sum;
    }
  });
}

// The 32 int8 activations of chunk `c` as 8 little-endian words.
inline void load_x8(const int8_t *xq, int c, uint32_t xw[8]) {
  const auto *v = reinterpret_cast<const sycl::uint4 *>(xq + 32 * c);
  const sycl::uint4 lo = v[0], hi = v[1];
  for (int i = 0; i < 4; ++i) {
    xw[i] = lo[i];
    xw[4 + i] = hi[i];
  }
}

// Chunk `c` of a K-quant `row` dotted with the int8 activations `xw` (scale
// `xd`, quant sum `xs`); see `decode32` for the layouts.
template <int TY>
inline float dot32_q8(const uint8_t *row, int c, const uint32_t xw[8], float xd, int xs) {
  const uint8_t *blk = row + size_t(c / 8) * block_bytes<TY>();
  const int ib = c % 8;
  if constexpr (TY == Q4_K || TY == Q5_K) {
    const uint8_t *sc = blk + 4;
    int s, m;
    if (ib < 4) {
      s = sc[ib] & 63;
      m = sc[ib + 4] & 63;
    } else {
      s = (sc[ib + 4] & 0xf) | ((sc[ib - 4] >> 6) << 4);
      m = (sc[ib + 4] >> 4) | ((sc[ib] >> 6) << 4);
    }
    const auto *q = reinterpret_cast<const uint32_t *>(
        blk + (TY == Q5_K ? 16 + QK_K / 8 : 16) + 32 * (ib / 2));
    const int shift = 4 * (ib % 2);
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      uint32_t v = (q[i] >> shift) & 0x0f0f0f0fu;
      if constexpr (TY == Q5_K) {
        v |= ((reinterpret_cast<const uint32_t *>(blk + 16)[i] >> ib) & 0x01010101u) << 4;
      }
      sumi = dot4(v, xw[i], sumi);
    }
    return xd * (load_half(blk) * float(s * sumi) - load_half(blk + 2) * float(m * xs));
  } else { // Q6_K
    const int half = ib / 4, k = ib % 4;
    const uint8_t *ql = blk + 64 * half + 32 * (k & 1);
    const uint8_t *qh = blk + QK_K / 2 + 32 * half;
    const auto *sc = reinterpret_cast<const int8_t *>(blk + QK_K / 2 + QK_K / 4) + 8 * half + 2 * k;
    uint32_t lw[8], hw[8];
    load32(ql, lw);
    load32(qh, hw);
    // Quants `u - 32` with `u` in 0..63: sum `u * x`, less 32 times the sum of
    // `x`, per 16 values (one scale each).
    int su[2] = {0, 0}, sx[2] = {0, 0};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t u = ((lw[i] >> (4 * (k >> 1))) & 0x0f0f0f0fu) |
                         (((hw[i] >> (2 * k)) & 0x03030303u) << 4);
      su[i / 4] = dot4(u, xw[i], su[i / 4]);
      sx[i / 4] = dot4(0x01010101u, xw[i], sx[i / 4]);
    }
    const int sumi = int(sc[0]) * (su[0] - 32 * sx[0]) + int(sc[1]) * (su[1] - 32 * sx[1]);
    return xd * load_half(blk + block_bytes<TY>() - 2) * float(sumi);
  }
}

// Q8_0 chunk `blk` (the fork's device layout) dotted with int8 activations.
inline float dot32_q8_0_q8(const uint8_t *qs, const sycl::half *d, size_t blk,
                           const uint32_t xw[8], float xd) {
  const auto *w = reinterpret_cast<const sycl::uint4 *>(qs + blk * 32);
  const sycl::uint4 lo = w[0], hi = w[1];
  int sumi = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    sumi = dot4(lo[i], xw[i], sumi);
    sumi = dot4(hi[i], xw[4 + i], sumi);
  }
  return xd * static_cast<float>(d[blk]) * float(sumi);
}

// `hidden[t, p, r] = silu(gate_e[r] . x[t]) * (up_e[r] . x[t])` for each of
// the `n_tok` tokens `t` (1: decode, more: a speculative verify's block) and
// its `top_k` routed pairs `p` (expert `e = ids[t, p]`, `rows` rows each),
// then the shared expert as pair `top_k`: rows `r` and `s_rows + r` of its
// `[2 * s_rows, cols]` Q8_0 gate-up matrix `sh` (none when null). `x` is
// `[n_tok, cols]`, `hidden` f32 `[n_tok, top_k * rows + s_rows]`. Each output
// is computed as for one token alone. Work-groups cover one row group of
// every (token, pair) before the next row group, so pairs that share an
// expert (or the shared expert) read its rows at about the same time and,
// beyond the first, mostly from cache. With `Q8` the activations are `xq`'s
// int8 ones (see `Q8X`) in place of `x`.
template <int TY, bool Q8, typename X>
void moe_up_launch(sycl::queue &q, const uint8_t *gate, const uint8_t *up, size_t expert_stride,
                   const uint32_t *ids, int n_tok, int top_k, int rows, int cols,
                   const uint8_t *sh, int s_rows, const X *x, Q8X xq, float *hidden) {
  const size_t rb = row_bytes<TY>(cols);
  const int chunks = cols / 32;
  const int pairs = top_k + (sh != nullptr ? 1 : 0);
  const size_t all_pairs = size_t(n_tok) * pairs;
  const int max_rows = sycl::max(rows, sh != nullptr ? s_rows : 0);
  const size_t row_groups = size_t((max_rows + ROWS_PER_WG - 1) / ROWS_PER_WG);
  const size_t sh_blocks = size_t(2) * s_rows * chunks;
  const auto *sh_d =
      sh != nullptr ? reinterpret_cast<const sycl::half *>(sh + sh_blocks * 32) : nullptr;
  q.parallel_for(
      sycl::nd_range<1>(row_groups * all_pairs * ROWS_PER_WG * SG, ROWS_PER_WG * SG),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const size_t grp = it.get_group(0);
        const size_t tp = grp % all_pairs;
        const int t = int(tp / pairs), p = int(tp % pairs);
        const int row = int(grp / all_pairs) * ROWS_PER_WG + int(sg.get_group_linear_id());
        const bool shared = p == top_k;
        // Uniform across the sub-group, so the reductions below stay legal.
        if (row >= (shared ? s_rows : rows)) {
          return;
        }
        const int lane = int(sg.get_local_linear_id());
        float acc_g = 0.f, acc_u = 0.f;
        float w[32];
        const X *xt = x + size_t(t) * cols;
        if constexpr (Q8) {
          const int8_t *qt = xq.xq + size_t(t) * cols;
          const float *dt = xq.xd + size_t(t) * chunks;
          const int *st = xq.xs + size_t(t) * chunks;
          uint32_t xw[8];
          if (!shared) {
            const size_t expert = size_t(ids[size_t(t) * top_k + p]);
            const uint8_t *gr = gate + expert * expert_stride + size_t(row) * rb;
            const uint8_t *ur = up + expert * expert_stride + size_t(row) * rb;
            for (int c = lane; c < chunks; c += SG) {
              load_x8(qt, c, xw);
              acc_g += dot32_q8<TY>(gr, c, xw, dt[c], st[c]);
              acc_u += dot32_q8<TY>(ur, c, xw, dt[c], st[c]);
            }
          } else {
            for (int c = lane; c < chunks; c += SG) {
              load_x8(qt, c, xw);
              acc_g += dot32_q8_0_q8(sh, sh_d, size_t(row) * chunks + c, xw, dt[c]);
              acc_u += dot32_q8_0_q8(sh, sh_d, size_t(s_rows + row) * chunks + c, xw, dt[c]);
            }
          }
        } else if (!shared) {
          const size_t expert = size_t(ids[size_t(t) * top_k + p]);
          const uint8_t *gr = gate + expert * expert_stride + size_t(row) * rb;
          const uint8_t *ur = up + expert * expert_stride + size_t(row) * rb;
          for (int c = lane; c < chunks; c += SG) {
            const X *xc = xt + 32 * c;
            decode32<TY>(gr, c, w);
            for (int j = 0; j < 32; ++j) {
              acc_g += w[j] * static_cast<float>(xc[j]);
            }
            decode32<TY>(ur, c, w);
            for (int j = 0; j < 32; ++j) {
              acc_u += w[j] * static_cast<float>(xc[j]);
            }
          }
        } else {
          for (int c = lane; c < chunks; c += SG) {
            const X *xc = xt + 32 * c;
            decode32_q8_0(sh, sh_d, size_t(row) * chunks + c, w);
            for (int j = 0; j < 32; ++j) {
              acc_g += w[j] * static_cast<float>(xc[j]);
            }
            decode32_q8_0(sh, sh_d, size_t(s_rows + row) * chunks + c, w);
            for (int j = 0; j < 32; ++j) {
              acc_u += w[j] * static_cast<float>(xc[j]);
            }
          }
        }
        acc_g = sycl::reduce_over_group(sg, acc_g, sycl::plus<float>());
        acc_u = sycl::reduce_over_group(sg, acc_u, sycl::plus<float>());
        if (lane == 0) {
          hidden[tp * rows + row] = silu_mul(acc_g, acc_u);
        }
      });
}

// `out[t, h] = sum_k wts[t, k] * (down_e[h] . hidden[t, k])` over each of
// the `n_tok` tokens' `top_k` routed pairs (expert `e = ids[t, k]`,
// `cols`-wide rows), rounded to `O`, plus `sigmoid(logit[t * logit_stride])
// * (sh[h] . hidden[t, top_k])` for the shared expert's `[out_rows, s_cols]`
// Q8_0 down projection `sh` (none when null), rounded as
// `crane_moe_combine_sycl` does. `hidden` is `moe_up_launch`'s output, `out`
// `[n_tok, out_rows]`; each token's output as for it alone. Work-groups
// cover one row group of every token before the next. With `Q8`, `hq` holds
// `hidden` rounded to int8 (see `Q8X`) and is read in its place.
template <int TY, bool Q8, typename O>
void moe_down_launch(sycl::queue &q, const uint8_t *down, size_t expert_stride,
                     const uint32_t *ids, const float *wts, int n_tok, int top_k, int out_rows,
                     int cols, const uint8_t *sh, int s_cols, const float *logit,
                     size_t logit_stride, const float *hidden, Q8X hq, O *out) {
  const size_t rb = row_bytes<TY>(cols);
  const int chunks = cols / 32;
  const int s_chunks = s_cols / 32;
  const size_t row_groups = size_t((out_rows + ROWS_PER_WG - 1) / ROWS_PER_WG);
  const size_t sh_blocks = size_t(out_rows) * s_chunks;
  const auto *sh_d =
      sh != nullptr ? reinterpret_cast<const sycl::half *>(sh + sh_blocks * 32) : nullptr;
  const size_t pairs = size_t(top_k) + (sh != nullptr ? 1 : 0);
  q.parallel_for(
      sycl::nd_range<1>(row_groups * n_tok * ROWS_PER_WG * SG, ROWS_PER_WG * SG),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const size_t grp = it.get_group(0);
        const int t = int(grp % size_t(n_tok));
        const int h = int(grp / size_t(n_tok)) * ROWS_PER_WG + int(sg.get_group_linear_id());
        if (h >= out_rows) {
          return;
        }
        const uint32_t *ids_t = ids + size_t(t) * top_k;
        const float *wts_t = wts + size_t(t) * top_k;
        const float *hid_t = hidden + size_t(t) * pairs * cols;
        const int lane = int(sg.get_local_linear_id());
        float w[32];
        uint32_t xw[8];
        // Chunk index of pair `k`'s first chunk in `hq`.
        const size_t q0 = size_t(t) * pairs * size_t(chunks);
        float acc = 0.f;
        for (int k = 0; k < top_k; ++k) {
          const uint8_t *r = down + size_t(ids_t[k]) * expert_stride + size_t(h) * rb;
          const float *xk = hid_t + size_t(k) * cols;
          float dot = 0.f;
          for (int c = lane; c < chunks; c += SG) {
            if constexpr (Q8) {
              const size_t qc = q0 + size_t(k) * chunks + c;
              load_x8(hq.xq + 32 * (qc - c), c, xw);
              dot += dot32_q8<TY>(r, c, xw, hq.xd[qc], hq.xs[qc]);
            } else {
              decode32<TY>(r, c, w);
              for (int j = 0; j < 32; ++j) {
                dot += w[j] * xk[32 * c + j];
              }
            }
          }
          dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
          acc += wts_t[k] * dot;
        }
        O routed = static_cast<O>(acc);
        if (sh != nullptr) {
          const float *xs = hid_t + size_t(top_k) * cols;
          float dot = 0.f;
          for (int c = lane; c < s_chunks; c += SG) {
            if constexpr (Q8) {
              const size_t qc = q0 + size_t(top_k) * chunks + c;
              load_x8(hq.xq + 32 * (qc - c), c, xw);
              dot += dot32_q8_0_q8(sh, sh_d, size_t(h) * s_chunks + c, xw, hq.xd[qc]);
            } else {
              decode32_q8_0(sh, sh_d, size_t(h) * s_chunks + c, w);
              for (int j = 0; j < 32; ++j) {
                dot += w[j] * xs[32 * c + j];
              }
            }
          }
          dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
          const O sv = static_cast<O>(dot);
          const O l = static_cast<O>(logit[size_t(t) * logit_stride]);
          const O g = static_cast<O>(1.f / (1.f + sycl::exp(-static_cast<float>(l))));
          const O m = static_cast<O>(static_cast<float>(sv) * static_cast<float>(g));
          routed = static_cast<O>(static_cast<float>(routed) + static_cast<float>(m));
        }
        if (lane == 0) {
          out[size_t(t) * out_rows + h] = routed;
        }
      });
}

// Calls `f.template operator()<TY>()` for the runtime type tag; false if unknown.
template <typename F> bool dispatch_ty(int ty, F &&f) {
  switch (ty) {
  case IQ4_NL: f.template operator()<IQ4_NL>(); return true;
  case IQ4_XS: f.template operator()<IQ4_XS>(); return true;
  case IQ2_S: f.template operator()<IQ2_S>(); return true;
  case IQ3_XXS: f.template operator()<IQ3_XXS>(); return true;
  case IQ3_S: f.template operator()<IQ3_S>(); return true;
  case Q2_0: f.template operator()<Q2_0>(); return true;
  case Q4_K: f.template operator()<Q4_K>(); return true;
  case Q5_K: f.template operator()<Q5_K>(); return true;
  case Q6_K: f.template operator()<Q6_K>(); return true;
  default: return false;
  }
}

} // namespace

// `output[p, r] = dot(W_e[r], input[p / x_div])` for `p < pairs`, where
// `W_e` is expert `e = ids[p]` of `packed` (`expert_stride` bytes apart), or
// the only matrix when `ids` is null. `in_dtype` / `dtype` tag the input and
// output (f32 or f16; the dot is f32 either way): taking the model's f16
// activations directly saves decode a cast launch per projection. Returns 0
// on success, 1 on a SYCL error, 2 for an unknown dtype or type tag.
extern "C" int crane_iq_matvec_sycl(void *queue, int ty, int dtype, int in_dtype,
                                    const void *packed, size_t expert_stride, const void *ids,
                                    int x_div, const void *input, void *output, int pairs,
                                    int out_rows, int cols) {
  try {
    auto &sq = *static_cast<sycl::queue *>(queue);
    const auto *p = static_cast<const uint8_t *>(packed);
    const auto *id = static_cast<const uint32_t *>(ids);
    bool ok = false;
    auto launch = [&]<typename T, typename X>(T *out, const X *x) {
      return dispatch_ty(ty, [&]<int TY>() {
        matvec_launch<TY, T, X>(sq, p, expert_stride, id, x_div, x, out, pairs, out_rows, cols);
      });
    };
    const bool in_f16 = in_dtype == OUT_F16;
    if (in_dtype != OUT_F32 && !in_f16) {
      return 2;
    }
    if (dtype == OUT_F32) {
      auto *out = static_cast<float *>(output);
      ok = in_f16 ? launch(out, static_cast<const sycl::half *>(input))
                  : launch(out, static_cast<const float *>(input));
    } else if (dtype == OUT_F16) {
      auto *out = static_cast<sycl::half *>(output);
      ok = in_f16 ? launch(out, static_cast<const sycl::half *>(input))
                  : launch(out, static_cast<const float *>(input));
    }
    return ok ? 0 : 2;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "[crane sycl] %s: %s\n", __func__, e.what());
    return 1;
  } catch (...) {
    return 1;
  }
}

// Decodes `n_mats` packed `[n_rows, cols]` matrices into `output`: expert
// `ids[m]` of `packed` for each `m`, or just `packed` when `ids` is null.
extern "C" int crane_iq_dequant_sycl(void *queue, int ty, int dtype, const void *packed,
                                     size_t expert_stride, const void *ids, int n_mats,
                                     void *output, int n_rows, int cols) {
  try {
    auto &sq = *static_cast<sycl::queue *>(queue);
    const auto *p = static_cast<const uint8_t *>(packed);
    const auto *id = static_cast<const uint32_t *>(ids);
    bool ok = false;
    if (dtype == OUT_F32) {
      ok = dispatch_ty(ty, [&]<int TY>() {
        dequant_launch<TY, float>(sq, p, expert_stride, id, static_cast<float *>(output),
                                  n_mats, n_rows, cols);
      });
    } else if (dtype == OUT_F16) {
      ok = dispatch_ty(ty, [&]<int TY>() {
        dequant_launch<TY, sycl::half>(sq, p, expert_stride, id,
                                       static_cast<sycl::half *>(output), n_mats, n_rows, cols);
      });
    }
    return ok ? 0 : 2;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "[crane sycl] %s: %s\n", __func__, e.what());
    return 1;
  } catch (...) {
    return 1;
  }
}

// `n_tok` tokens' routed experts plus a shared expert (see `moe_up_launch`):
// `gate` / `up` are packed `[experts, rows, cols]` tensors of type `ty`,
// `shared` the `[2 * s_rows, cols]` Q8_0 gate-up matrix or null, `ids`
// `[n_tok, top_k]`. `x` is f32 (`x_dtype` 0) or f16 (1) `[n_tok, cols]`;
// `hidden` f32 `[n_tok, top_k * rows + s_rows]`. With a shared expert
// `s_rows` must equal `rows` (the down kernel reads `hidden` in `rows`-wide
// slices). Returns 0, 1 on a SYCL error, 2 if not covered.
// With `x_scratch` set (40 bytes per 32 activations of `x`, 16-byte
// aligned) and an expert type that has one, the int8 path (see `Q8X`): `x`
// is first rounded to int8 there.
extern "C" int crane_moe_up_sycl(void *queue, int ty, int x_dtype, const void *gate,
                                 const void *up, size_t expert_stride, const uint32_t *ids,
                                 int n_tok, int top_k, int rows, int cols, const void *shared,
                                 int s_rows, const void *x, void *x_scratch, float *hidden) {
  if (cols <= 0 || cols % 32 != 0 || n_tok <= 0 || (shared != nullptr && s_rows != rows)) {
    return 2;
  }
  try {
    auto &sq = *static_cast<sycl::queue *>(queue);
    const auto *g = static_cast<const uint8_t *>(gate);
    const auto *u = static_cast<const uint8_t *>(up);
    const auto *sh = static_cast<const uint8_t *>(shared);
    const size_t n_chunks = size_t(n_tok) * size_t(cols / 32);
    auto *xq = static_cast<int8_t *>(x_scratch);
    const Q8X q8x{xq, reinterpret_cast<const float *>(xq + n_chunks * 32),
                  reinterpret_cast<const int *>(xq + n_chunks * 36)};
    auto go = [&]<typename X>(const X *xt) {
      return dispatch_ty(ty, [&]<int TY>() {
        if constexpr (has_q8_dot<TY>()) {
          if (x_scratch != nullptr) {
            quantize_x_launch(sq, xt, n_chunks, xq, const_cast<float *>(q8x.xd),
                              const_cast<int *>(q8x.xs));
            moe_up_launch<TY, true>(sq, g, u, expert_stride, ids, n_tok, top_k, rows, cols, sh,
                                    s_rows, xt, q8x, hidden);
            return;
          }
        }
        moe_up_launch<TY, false>(sq, g, u, expert_stride, ids, n_tok, top_k, rows, cols, sh,
                                 s_rows, xt, q8x, hidden);
      });
    };
    bool ok = false;
    if (x_dtype == OUT_F32) {
      ok = go(static_cast<const float *>(x));
    } else if (x_dtype == OUT_F16) {
      ok = go(static_cast<const sycl::half *>(x));
    }
    return ok ? 0 : 2;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "[crane sycl] %s: %s\n", __func__, e.what());
    return 1;
  } catch (...) {
    return 1;
  }
}

// `n_tok` tokens' routed down projections, combine and shared expert (see
// `moe_down_launch`): `down` is a packed `[experts, out_rows, cols]` tensor
// of type `ty`, `shared` the `[out_rows, cols]` Q8_0 down matrix or null,
// `logit` token 0's gate logit and token `t`'s `logit_stride` floats on.
// `out` is f32 (`dtype` 0) or f16 (1) `[n_tok, out_rows]`. With `h_scratch`
// set (40 bytes per 32 values of `hidden`, 16-byte aligned) and a down type
// that has one, the int8 path (see `Q8X`): `hidden` is first rounded to int8
// there. The shared expert's slice must then be `cols` wide too.
extern "C" int crane_moe_down_sycl(void *queue, int ty, int dtype, const void *down,
                                   size_t expert_stride, const uint32_t *ids, const float *wts,
                                   int n_tok, int top_k, int out_rows, int cols,
                                   const void *shared, const float *logit, size_t logit_stride,
                                   const float *hidden, void *h_scratch, void *out) {
  if (cols <= 0 || cols % 32 != 0 || n_tok <= 0) {
    return 2;
  }
  try {
    auto &sq = *static_cast<sycl::queue *>(queue);
    const auto *d = static_cast<const uint8_t *>(down);
    const auto *sh = static_cast<const uint8_t *>(shared);
    const size_t pairs = size_t(top_k) + (sh != nullptr ? 1 : 0);
    const size_t n_chunks = size_t(n_tok) * pairs * size_t(cols / 32);
    auto *hq = static_cast<int8_t *>(h_scratch);
    const Q8X q8h{hq, reinterpret_cast<const float *>(hq + n_chunks * 32),
                  reinterpret_cast<const int *>(hq + n_chunks * 36)};
    auto go = [&]<typename O>(O *o) {
      return dispatch_ty(ty, [&]<int TY>() {
        if constexpr (has_q8_dot<TY>()) {
          if (h_scratch != nullptr) {
            quantize_x_launch(sq, hidden, n_chunks, hq, const_cast<float *>(q8h.xd),
                              const_cast<int *>(q8h.xs));
            moe_down_launch<TY, true>(sq, d, expert_stride, ids, wts, n_tok, top_k, out_rows,
                                      cols, sh, cols, logit, logit_stride, hidden, q8h, o);
            return;
          }
        }
        moe_down_launch<TY, false>(sq, d, expert_stride, ids, wts, n_tok, top_k, out_rows, cols,
                                   sh, cols, logit, logit_stride, hidden, q8h, o);
      });
    };
    bool ok = false;
    if (dtype == OUT_F32) {
      ok = go(static_cast<float *>(out));
    } else if (dtype == OUT_F16) {
      ok = go(static_cast<sycl::half *>(out));
    }
    return ok ? 0 : 2;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "[crane sycl] %s: %s\n", __func__, e.what());
    return 1;
  } catch (...) {
    return 1;
  }
}
