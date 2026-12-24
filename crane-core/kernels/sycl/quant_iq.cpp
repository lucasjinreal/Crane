// llama.cpp i-quant weight kernels for the Intel SYCL backend: IQ4_NL,
// IQ4_XS, IQ2_S, IQ3_XXS, IQ3_S, Q2_0 and NVFP4, plus the k-quants Q4_K, Q5_K and
// Q6_K for packed MoE experts (see `crane-core/src/quantized/iquant.rs` for
// the block layouts). Built into
// `libcrane_gdn_sycl.so` by `crane-core/build.rs` (icpx, `--features sycl`
// only) and driven by `ops/quant_iq/sycl.rs`.
//
// Every format here splits a row into 32-value chunks that decode on their
// own (an IQ4_NL block, a Q2_0 or NVFP4 half-block, or one 32-value group of a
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

#include "iq_grids.h"

namespace {

using namespace crane_iq;

constexpr int QK_K = 256;
constexpr int SG = 16;          // sub-group width
constexpr int ROWS_PER_WG = 4;  // sub-groups per work-group
constexpr int ROWS_PER_SG = 4;  // output rows per sub-group (matvec)

// Type tags match `IQuantType::sycl_tag` in `ops/quant_iq/sycl.rs`.
enum Ty { IQ4_NL = 0, IQ4_XS = 1, IQ2_S = 2, IQ3_XXS = 3, IQ3_S = 4, Q2_0 = 5, Q4_K = 6, Q5_K = 7, Q6_K = 8, NVFP4 = 9, Q8_0 = 10 };
// dtype tags match `dtype_tag` there.
enum { OUT_F32 = 0, OUT_F16 = 1 };

template <int TY> constexpr int block_values() {
  return (TY == IQ4_NL || TY == Q8_0) ? 32 : (TY == Q2_0 || TY == NVFP4) ? 64 : QK_K;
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
  case NVFP4: return 4 + 64 / 2;
  case Q8_0: return 2 + 32;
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

// ggml `kvalues_mxfp4` (E2M1 values, doubled; the scale decode halves them)
// from registers: the doubled E2M1 magnitudes all fit in
// four bits, packed as nibbles of one word (a dynamically indexed array
// lands in memory on the GPU), and bit 3 is the sign.
inline float fp4_value(uint32_t code) {
  const float v = float((0xC8643210u >> (4 * (code & 7))) & 0xf);
  return (code & 8) ? -v : v;
}

// ggml `ggml_ue4m3_to_fp32`; the power of two is built from its exponent
// bits, which equals `ldexpf` exactly.
inline float ue4m3(uint8_t x) {
  if (x == 0 || x == 0x7F) {
    return 0.f;
  }
  const int exp = (x >> 3) & 0xF;
  const float man = float(x & 0x7);
  const float raw = exp == 0 ? man * sycl::bit_cast<float>(uint32_t(127 - 9) << 23)
                             : (1.f + man / 8.f) * sycl::bit_cast<float>(uint32_t(exp - 7 + 127) << 23);
  return raw * 0.5f;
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
  } else if constexpr (TY == Q8_0) {
    // 34-byte blocks: the values sit 2 bytes past a 4-byte boundary or on
    // one; `load32` reads them as 8 aligned words either way.
    const uint8_t *blk = row + size_t(c) * block_bytes<TY>();
    const float d = load_half(blk);
    uint32_t q[8];
    load32(blk + 2, q);
    for (int i = 0; i < 8; ++i) {
      for (int b = 0; b < 4; ++b) {
        w[4 * i + b] = float(int8_t(uint8_t(q[i] >> (8 * b)))) * d;
      }
    }
  } else if constexpr (TY == NVFP4) {
    // Chunk c is half h of block c / 2: sub-blocks 2h and 2h + 1. Blocks
    // are 36 bytes, so the scale word and the value words are 4-aligned.
    const uint8_t *blk = row + size_t(c / 2) * block_bytes<TY>();
    const int h = c % 2;
    const uint32_t scales = *reinterpret_cast<const uint32_t *>(blk);
    const auto *qw = reinterpret_cast<const uint32_t *>(blk + 4 + 16 * h);
    for (int t = 0; t < 2; ++t) {
      const float d = ue4m3(uint8_t(scales >> (8 * (2 * h + t))));
      for (int i = 0; i < 2; ++i) {
        const uint32_t word = qw[2 * t + i];
        for (int b = 0; b < 4; ++b) {
          const uint32_t byte = (word >> (8 * b)) & 0xff;
          w[16 * t + 4 * i + b] = fp4_value(byte & 0xf) * d;
          w[16 * t + 8 + 4 * i + b] = fp4_value(byte >> 4) * d;
        }
      }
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

// `dot(decode32(row, c), x)`; NVFP4 applies its two sub-block scales once
// each instead of per value (measured faster; for Q8_0 the plain decode and
// dot was faster). `x` is the chunk's 32 activations.
template <int TY> inline float dot32(const uint8_t *row, int c, const float *x) {
  if constexpr (TY == NVFP4) {
    const uint8_t *blk = row + size_t(c / 2) * block_bytes<TY>();
    const int h = c % 2;
    const uint32_t scales = *reinterpret_cast<const uint32_t *>(blk);
    const auto *qw = reinterpret_cast<const uint32_t *>(blk + 4 + 16 * h);
    float total = 0.f;
    for (int t = 0; t < 2; ++t) {
      float sum[4] = {0.f, 0.f, 0.f, 0.f};
      for (int i = 0; i < 2; ++i) {
        const uint32_t word = qw[2 * t + i];
        for (int b = 0; b < 4; ++b) {
          const uint32_t byte = (word >> (8 * b)) & 0xff;
          sum[b] += fp4_value(byte & 0xf) * x[16 * t + 4 * i + b];
          sum[b] += fp4_value(byte >> 4) * x[16 * t + 8 + 4 * i + b];
        }
      }
      total += ((sum[0] + sum[1]) + (sum[2] + sum[3])) *
               ue4m3(uint8_t(scales >> (8 * (2 * h + t))));
    }
    return total;
  } else {
    float w[32];
    decode32<TY>(row, c, w);
    float sum = 0.f;
    for (int j = 0; j < 32; ++j) {
      sum += w[j] * x[j];
    }
    return sum;
  }
}

template <int TY> inline size_t row_bytes(int cols) {
  return size_t(cols / block_values<TY>()) * block_bytes<TY>();
}

// Rows a single (non-expert) matvec shares each decoded weight chunk across.
constexpr int SHARED_ROWS = 16;

// `matvec` of one matrix for 2..=SHARED_ROWS input rows: each sub-group
// decodes a weight chunk once and accumulates it against every row, so a
// small batch (speculative verification) costs about one row's weight decode
// and traffic instead of one per row.
template <int TY, typename T, typename X>
void matvec_rows_launch(sycl::queue &q, const uint8_t *packed, const float *scales,
                        const X *input, T *output, int n, int out_rows, int cols) {
  const size_t rb = row_bytes<TY>(cols);
  const int chunks = cols / 32;
  const size_t row_groups = size_t((out_rows + ROWS_PER_WG - 1) / ROWS_PER_WG);
  q.parallel_for(
      sycl::nd_range<1>(row_groups * ROWS_PER_WG * SG, ROWS_PER_WG * SG),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int row = int(it.get_group(0)) * ROWS_PER_WG + int(sg.get_group_linear_id());
        if (row >= out_rows) {
          return;
        }
        const int lane = int(sg.get_local_linear_id());
        const uint8_t *r = packed + size_t(row) * rb;
        float acc[SHARED_ROWS];
        for (int p = 0; p < SHARED_ROWS; ++p) {
          acc[p] = 0.f;
        }
        float w[32];
        for (int c = lane; c < chunks; c += SG) {
          decode32<TY>(r, c, w);
          for (int p = 0; p < SHARED_ROWS; ++p) {
            if (p < n) {
              const X *xc = input + size_t(p) * cols + 32 * c;
              float dot = 0.f;
              for (int j = 0; j < 32; ++j) {
                dot += w[j] * static_cast<float>(xc[j]);
              }
              acc[p] += dot;
            }
          }
        }
        const float scale = scales ? scales[0] : 1.f;
        for (int p = 0; p < SHARED_ROWS; ++p) {
          if (p < n) {
            const float total = sycl::reduce_over_group(sg, acc[p], sycl::plus<float>());
            if (lane == 0) {
              output[size_t(p) * out_rows + row] = static_cast<T>(total * scale);
            }
          }
        }
      });
}

// `scales` (nullable, f32 per expert) multiplies expert `e`'s output: the
// second-level scale of NVFP4 checkpoints.
template <int TY, typename T, typename X>
void matvec_launch(sycl::queue &q, const uint8_t *packed, size_t expert_stride,
                   const uint32_t *ids, const float *scales, int x_div, const X *input,
                   T *output, int pairs, int out_rows, int cols) {
  if (!ids && x_div == 1 && pairs > 1 && pairs <= SHARED_ROWS) {
    matvec_rows_launch<TY, T, X>(q, packed, scales, input, output, pairs, out_rows, cols);
    return;
  }
  // Each sub-group takes RPS consecutive output rows, so an activation chunk
  // loaded into registers serves RPS rows instead of being re-read per row.
  constexpr int RPS = ROWS_PER_SG;
  const size_t rb = row_bytes<TY>(cols);
  const int chunks = cols / 32;
  const int rows_per_wg = ROWS_PER_WG * RPS;
  const size_t row_groups = size_t((out_rows + rows_per_wg - 1) / rows_per_wg);
  q.parallel_for(
      sycl::nd_range<2>({size_t(pairs), row_groups * ROWS_PER_WG * SG}, {1, ROWS_PER_WG * SG}),
      [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int p = int(it.get_global_id(0));
        const int row0 =
            (int(it.get_group(1)) * ROWS_PER_WG + int(sg.get_group_linear_id())) * RPS;
        // Uniform across the sub-group, so the reductions below stay legal.
        if (row0 >= out_rows) {
          return;
        }
        const int nr = sycl::min(RPS, out_rows - row0);
        const int lane = int(sg.get_local_linear_id());
        const size_t expert = ids ? size_t(ids[p]) : 0;
        const uint8_t *r0 = packed + expert * expert_stride + size_t(row0) * rb;
        const X *x = input + size_t(p / x_div) * cols;
        float acc[RPS];
        for (int k = 0; k < RPS; ++k) {
          acc[k] = 0.f;
        }
        float xv[32];
        for (int c = lane; c < chunks; c += SG) {
          const X *xc = x + 32 * c;
          for (int j = 0; j < 32; ++j) {
            xv[j] = static_cast<float>(xc[j]);
          }
          for (int k = 0; k < RPS; ++k) {
            if (k < nr) {
              acc[k] += dot32<TY>(r0 + size_t(k) * rb, c, xv);
            }
          }
        }
        const float scale = scales ? scales[expert] : 1.f;
        for (int k = 0; k < RPS; ++k) {
          if (k < nr) {
            const float total = sycl::reduce_over_group(sg, acc[k], sycl::plus<float>());
            if (lane == 0) {
              output[size_t(p) * out_rows + row0 + k] = static_cast<T>(total * scale);
            }
          }
        }
      });
}

// The by-id matvec grouped by expert. `plan` (ints) is built on the device
// by `group_pairs_launch`: [n_active, experts[n_experts],
// offsets[n_experts + 1], order[pairs], cursor[n_experts]] -- the active
// experts in ascending id, and for active expert `s` the pairs
// `order[offsets[s]..offsets[s + 1]]` (ascending). A counting sort on one
// work-item: pairs and experts are both small (< 2048 and <= 512).
void group_pairs_launch(sycl::queue &q, const uint32_t *ids, int *plan, int pairs,
                        int n_experts) {
  q.single_task([=]() {
    int *experts = plan + 1;
    int *offsets = experts + n_experts;
    int *order = offsets + n_experts + 1;
    int *cursor = order + pairs;
    for (int e = 0; e < n_experts; ++e) {
      cursor[e] = 0;
    }
    for (int p = 0; p < pairs; ++p) {
      cursor[ids[p]] += 1;
    }
    int n = 0, off = 0;
    for (int e = 0; e < n_experts; ++e) {
      const int count = cursor[e];
      if (count > 0) {
        experts[n] = e;
        offsets[n] = off;
        cursor[e] = off;
        off += count;
        ++n;
      }
    }
    offsets[n] = off;
    plan[0] = n;
    for (int p = 0; p < pairs; ++p) {
      order[cursor[ids[p]]++] = p;
    }
  });
}

// One slot per active expert (up to `slots`; the rest exit). Each sub-group
// takes RPS consecutive rows of that expert and walks its pairs in batches of
// up to GROUP_BATCH: a lone pair takes the decode matvec's path (activation
// chunk in registers, `dot32`); a batch decodes each row's chunk once and
// dots it against every pair's activation row `p / x_div`. Same output as
// `matvec_launch` with `ids`, with each expert decoded once per batch.
constexpr int GROUP_BATCH = 4;
template <int TY, typename T, typename X>
void matvec_grouped_launch(sycl::queue &q, const uint8_t *packed, size_t expert_stride,
                           const int *plan, const float *scales, int x_div, const X *input,
                           T *output, int slots, int pairs, int n_experts, int out_rows,
                           int cols) {
  constexpr int RPS = ROWS_PER_SG;
  const size_t rb = row_bytes<TY>(cols);
  const int chunks = cols / 32;
  const int rows_per_wg = ROWS_PER_WG * RPS;
  const size_t row_groups = size_t((out_rows + rows_per_wg - 1) / rows_per_wg);
  q.parallel_for(
      sycl::nd_range<2>({size_t(slots), row_groups * ROWS_PER_WG * SG}, {1, ROWS_PER_WG * SG}),
      [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(SG)]] {
        const int s = int(it.get_global_id(0));
        if (s >= plan[0]) {
          return;
        }
        const auto sg = it.get_sub_group();
        const int row0 =
            (int(it.get_group(1)) * ROWS_PER_WG + int(sg.get_group_linear_id())) * RPS;
        if (row0 >= out_rows) {
          return;
        }
        const int nr = sycl::min(RPS, out_rows - row0);
        const int *experts = plan + 1;
        const int *offsets = experts + n_experts;
        const int *order = offsets + n_experts + 1;
        const int e = experts[s];
        const int lane = int(sg.get_local_linear_id());
        const uint8_t *r0 = packed + size_t(e) * expert_stride + size_t(row0) * rb;
        const float scale = scales ? scales[e] : 1.f;
        for (int b = offsets[s]; b < offsets[s + 1]; b += GROUP_BATCH) {
          const int nb = sycl::min(GROUP_BATCH, offsets[s + 1] - b);
          float acc[RPS][GROUP_BATCH];
          for (int k = 0; k < RPS; ++k) {
            for (int m = 0; m < GROUP_BATCH; ++m) {
              acc[k][m] = 0.f;
            }
          }
          if (nb == 1) {
            const X *x = input + size_t(order[b] / x_div) * cols;
            float xv[32];
            for (int c = lane; c < chunks; c += SG) {
              for (int j = 0; j < 32; ++j) {
                xv[j] = static_cast<float>(x[32 * c + j]);
              }
              for (int k = 0; k < RPS; ++k) {
                if (k < nr) {
                  acc[k][0] += dot32<TY>(r0 + size_t(k) * rb, c, xv);
                }
              }
            }
          } else {
            float w[32];
            for (int c = lane; c < chunks; c += SG) {
              for (int k = 0; k < RPS; ++k) {
                if (k < nr) {
                  decode32<TY>(r0 + size_t(k) * rb, c, w);
                  for (int m = 0; m < GROUP_BATCH; ++m) {
                    if (m < nb) {
                      const X *xc = input + size_t(order[b + m] / x_div) * cols + 32 * c;
                      float dot = 0.f;
                      for (int j = 0; j < 32; ++j) {
                        dot += w[j] * static_cast<float>(xc[j]);
                      }
                      acc[k][m] += dot;
                    }
                  }
                }
              }
            }
          }
          for (int k = 0; k < RPS; ++k) {
            for (int m = 0; m < GROUP_BATCH; ++m) {
              if (k < nr && m < nb) {
                const float total = sycl::reduce_over_group(sg, acc[k][m], sycl::plus<float>());
                if (lane == 0) {
                  output[size_t(order[b + m]) * out_rows + row0 + k] =
                      static_cast<T>(total * scale);
                }
              }
            }
          }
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
// `scales` (nullable, f32 per expert) multiplies expert `e`'s values before
// the conversion to `T`, so f16 output stays in range.
template <int TY, typename T>
void dequant_launch(sycl::queue &q, const uint8_t *packed, size_t expert_stride,
                    const uint32_t *ids, const float *scales, T *output, int n_mats, int n_rows,
                    int cols) {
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
            if (scales) {
              const float s = scales[expert];
              for (int j = 0; j < 32; ++j) {
                w[j] *= s;
              }
            }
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
  case NVFP4: f.template operator()<NVFP4>(); return true;
  case Q8_0: f.template operator()<Q8_0>(); return true;
  default: return false;
  }
}

} // namespace

// `output[p, r] = dot(W_e[r], input[p / x_div])` for `p < pairs`, where
// `W_e` is expert `e = ids[p]` of `packed` (`expert_stride` bytes apart), or
// the only matrix when `ids` is null, times `scales[e]` when `scales` (f32 per
// expert) is not null. `in_dtype` / `dtype` tag the input and
// output (f32 or f16; the dot is f32 either way): taking the model's f16
// activations directly saves decode a cast launch per projection. Returns 0
// on success, 1 on a SYCL error, 2 for an unknown dtype or type tag.
extern "C" int crane_iq_matvec_sycl(void *queue, int ty, int dtype, int in_dtype,
                                    const void *packed, size_t expert_stride, const void *ids,
                                    const float *scales, int x_div, const void *input,
                                    void *output, int pairs, int out_rows, int cols) {
  try {
    auto &sq = *static_cast<sycl::queue *>(queue);
    const auto *p = static_cast<const uint8_t *>(packed);
    const auto *id = static_cast<const uint32_t *>(ids);
    bool ok = false;
    auto launch = [&]<typename T, typename X>(T *out, const X *x) {
      return dispatch_ty(ty, [&]<int TY>() {
        matvec_launch<TY, T, X>(sq, p, expert_stride, id, scales, x_div, x, out, pairs, out_rows,
                                cols);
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

// `crane_iq_matvec_sycl` with `ids`, grouped by expert (see
// `matvec_grouped_launch`): `plan` is int scratch of
// `2 + 3 * n_experts + pairs` entries. Returns as `crane_iq_matvec_sycl`.
extern "C" int crane_iq_matvec_grouped_sycl(void *queue, int ty, int dtype, int in_dtype,
                                            const void *packed, size_t expert_stride,
                                            int n_experts, const void *ids, const float *scales,
                                            int x_div, const void *input, void *output,
                                            int *plan, int pairs, int out_rows, int cols) {
  try {
    auto &sq = *static_cast<sycl::queue *>(queue);
    const auto *p = static_cast<const uint8_t *>(packed);
    group_pairs_launch(sq, static_cast<const uint32_t *>(ids), plan, pairs, n_experts);
    const int slots = pairs < n_experts ? pairs : n_experts;
    bool ok = false;
    auto launch = [&]<typename T, typename X>(T *out, const X *x) {
      return dispatch_ty(ty, [&]<int TY>() {
        matvec_grouped_launch<TY, T, X>(sq, p, expert_stride, plan, scales, x_div, x, out, slots,
                                        pairs, n_experts, out_rows, cols);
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
// `ids[m]` of `packed` for each `m`, or just `packed` when `ids` is null;
// values are multiplied by `scales[ids[m]]` when `scales` is not null.
extern "C" int crane_iq_dequant_sycl(void *queue, int ty, int dtype, const void *packed,
                                     size_t expert_stride, const void *ids, const float *scales,
                                     int n_mats, void *output, int n_rows, int cols) {
  try {
    auto &sq = *static_cast<sycl::queue *>(queue);
    const auto *p = static_cast<const uint8_t *>(packed);
    const auto *id = static_cast<const uint32_t *>(ids);
    bool ok = false;
    if (dtype == OUT_F32) {
      ok = dispatch_ty(ty, [&]<int TY>() {
        dequant_launch<TY, float>(sq, p, expert_stride, id, scales, static_cast<float *>(output),
                                  n_mats, n_rows, cols);
      });
    } else if (dtype == OUT_F16) {
      ok = dispatch_ty(ty, [&]<int TY>() {
        dequant_launch<TY, sycl::half>(sq, p, expert_stride, id, scales,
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
