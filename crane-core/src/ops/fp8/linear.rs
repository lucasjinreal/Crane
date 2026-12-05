// SPDX-License-Identifier: MIT

//! MXFP8 quantized linear layer (`Y = X @ W^T + b`).

use std::sync::Arc;

use candle_core::{DType, Device, Module, Result, Tensor, bail};

use crate::quantized::fp8::{MXFP8_BLOCK_SIZE, Mxfp8Matrix};

const SCALE_TILE_ROWS: usize = 128;
const SCALE_TILE_COLS: usize = 4;
const SCALE_TILE_BYTES: usize = SCALE_TILE_ROWS * SCALE_TILE_COLS;

/// Total padded byte length of a Blackwell `128x4` swizzled `E8M0` scale table
/// for a matrix with `rows` rows and `k_blocks` 32-element blocks per row.
#[must_use]
pub(crate) const fn swizzled_scales_len(rows: usize, k_blocks: usize) -> usize {
    let rows_pad = rows.div_ceil(SCALE_TILE_ROWS) * SCALE_TILE_ROWS;
    let k_blocks_pad = k_blocks.div_ceil(SCALE_TILE_COLS) * SCALE_TILE_COLS;
    rows_pad * k_blocks_pad
}

/// Linear byte index in the Blackwell `128x4` swizzled `E8M0` scale layout
/// expected by `cuBLASLt` `CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0`.
#[must_use]
pub(crate) const fn swizzled_scale_index(row: usize, kb: usize, k_blocks_pad: usize) -> usize {
    let tile_r = row / SCALE_TILE_ROWS;
    let in_r = row % SCALE_TILE_ROWS;
    let tile_c = kb / SCALE_TILE_COLS;
    let in_c = kb % SCALE_TILE_COLS;
    let tile_idx = tile_r * (k_blocks_pad / SCALE_TILE_COLS) + tile_c;
    tile_idx * SCALE_TILE_BYTES + (in_r % 32) * 16 + (in_r / 32) * 4 + in_c
}

/// Packs row-major `[rows, k_blocks]` `E8M0` scales into the zero-padded
/// Blackwell `128x4` swizzled layout.
#[must_use]
pub(crate) fn swizzle_scales_128x4(scales: &[u8], rows: usize, k_blocks: usize) -> Vec<u8> {
    let k_blocks_pad = k_blocks.div_ceil(SCALE_TILE_COLS) * SCALE_TILE_COLS;
    let mut out = vec![0u8; swizzled_scales_len(rows, k_blocks)];
    for row in 0..rows {
        let src_row = &scales[row * k_blocks..(row + 1) * k_blocks];
        for (kb, &scale) in src_row.iter().enumerate() {
            out[swizzled_scale_index(row, kb, k_blocks_pad)] = scale;
        }
    }
    out
}

/// Unpacks a Blackwell `128x4` swizzled `E8M0` scale buffer back into
/// row-major `[rows, k_blocks]` bytes.
#[must_use]
pub(crate) fn unswizzle_scales_128x4(swizzled: &[u8], rows: usize, k_blocks: usize) -> Vec<u8> {
    let k_blocks_pad = k_blocks.div_ceil(SCALE_TILE_COLS) * SCALE_TILE_COLS;
    let mut out = vec![0u8; rows * k_blocks];
    for row in 0..rows {
        let dst_row = &mut out[row * k_blocks..(row + 1) * k_blocks];
        for (kb, dst) in dst_row.iter_mut().enumerate() {
            *dst = swizzled[swizzled_scale_index(row, kb, k_blocks_pad)];
        }
    }
    out
}

#[derive(Debug, Clone)]
enum Mxfp8Storage {
    Cpu(Arc<Mxfp8Matrix>),
    Cuda {
        data: Tensor,
        /// `E8M0` scales packed in Blackwell `128x4` swizzled layout.
        scales: Tensor,
    },
}

#[derive(Debug, Clone)]
pub struct Mxfp8Linear {
    storage: Mxfp8Storage,
    rows: usize,
    cols: usize,
    bias: Option<Tensor>,
    device: Device,
}

impl Mxfp8Linear {
    /// Constructs a linear layer from a pre-quantized [`Mxfp8Matrix`] and an
    /// optional 1D bias tensor of length `weight.rows()`, placing weights and
    /// scales directly on `device`.
    ///
    /// # Errors
    ///
    /// Returns an error if `device` is neither CPU nor CUDA, if `bias` is not
    /// 1D with length `weight.rows()`, or if device upload fails.
    pub fn new(weight: Mxfp8Matrix, bias: Option<Tensor>, device: Device) -> Result<Self> {
        let (rows, cols) = (weight.rows(), weight.cols());

        let bias = match bias {
            Some(b) => {
                let bias_length = b.dims1()?;
                if bias_length != rows {
                    bail!(
                        "mxfp8 linear bias length ({bias_length}) does not match weight rows ({rows})"
                    );
                }
                Some(b.to_device(&device)?)
            },
            None => None,
        };

        let storage = if device.is_cpu() {
            Mxfp8Storage::Cpu(Arc::new(weight))
        } else if device.is_cuda() {
            let k_blocks = cols / MXFP8_BLOCK_SIZE;
            let swizzled = swizzle_scales_128x4(&weight.scales_bytes(), rows, k_blocks);
            let swizzled_len = swizzled.len();
            Mxfp8Storage::Cuda {
                data: Tensor::from_vec(weight.data_bytes(), (rows, cols), &device)?,
                scales: Tensor::from_vec(swizzled, swizzled_len, &device)?,
            }
        } else {
            bail!("Mxfp8Linear only supports CPU and CUDA devices, got {device:?}");
        };

        Ok(Self {
            storage,
            rows,
            cols,
            bias,
            device,
        })
    }

    /// Quantizes a 2D `[out_features, in_features]` weight tensor into MXFP8
    /// and stores it on `weight.device()`.
    ///
    /// On CUDA, quantization and `128x4` scale swizzling run directly on the
    /// GPU without copying weights back through host memory.
    ///
    /// # Errors
    ///
    /// Returns an error if `weight` is not 2D, if `in_features` is not a
    /// multiple of 32, if `weight.device()` is unsupported, or if `bias` is
    /// not 1D with length `out_features`.
    pub fn from_weight(weight: &Tensor, bias: Option<Tensor>) -> Result<Self> {
        let device = weight.device().clone();
        let (rows, cols) = weight.dims2()?;

        let bias = match bias {
            Some(b) => {
                let bias_length = b.dims1()?;
                if bias_length != rows {
                    bail!(
                        "mxfp8 linear bias length ({bias_length}) does not match weight rows ({rows})"
                    );
                }
                Some(b.to_device(&device)?)
            },
            None => None,
        };

        if device.is_cuda() {
            #[cfg(feature = "cuda")]
            {
                let (data, scales) = super::cuda::quantize_weight(weight)?;
                return Ok(Self {
                    storage: Mxfp8Storage::Cuda { data, scales },
                    rows,
                    cols,
                    bias,
                    device,
                });
            }
            #[cfg(not(feature = "cuda"))]
            {
                bail!("CUDA MXFP8 quantization requires building crane-core with `--features cuda`")
            }
        }

        if !device.is_cpu() {
            bail!("Mxfp8Linear only supports CPU and CUDA devices, got {device:?}");
        }

        let flat = weight
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let quantized_weight = Mxfp8Matrix::from_f32(&flat, rows, cols)?;
        Ok(Self {
            storage: Mxfp8Storage::Cpu(Arc::new(quantized_weight)),
            rows,
            cols,
            bias,
            device,
        })
    }

    /// Returns the host-resident [`Mxfp8Matrix`] when this layer lives on CPU,
    /// or `None` when weights are GPU-resident.
    #[must_use]
    pub fn weight(&self) -> Option<&Mxfp8Matrix> {
        match &self.storage {
            Mxfp8Storage::Cpu(w) => Some(w),
            Mxfp8Storage::Cuda { .. } => None,
        }
    }

    /// Returns the GPU-resident `(data, swizzled_scales)` `U8` tensors when
    /// this layer lives on CUDA, or `None` when it lives on CPU.
    #[must_use]
    pub fn cuda_tensors(&self) -> Option<(&Tensor, &Tensor)> {
        match &self.storage {
            Mxfp8Storage::Cuda { data, scales } => Some((data, scales)),
            Mxfp8Storage::Cpu(_) => None,
        }
    }

    #[must_use]
    pub fn bias(&self) -> Option<&Tensor> {
        self.bias.as_ref()
    }

    #[must_use]
    pub fn device(&self) -> &Device {
        &self.device
    }

    #[must_use]
    pub const fn in_features(&self) -> usize {
        self.cols
    }

    #[must_use]
    pub const fn out_features(&self) -> usize {
        self.rows
    }

    /// Moves weights, scales, and optional bias to `device`.
    ///
    /// # Errors
    ///
    /// Returns an error if `device` is neither CPU nor CUDA, or if transferring
    /// weights, scales, or bias fails.
    pub fn to_device(&self, device: &Device) -> Result<Self> {
        let k_blocks = self.cols / MXFP8_BLOCK_SIZE;
        let storage = match (&self.storage, device) {
            (Mxfp8Storage::Cpu(w), Device::Cpu) => Mxfp8Storage::Cpu(Arc::clone(w)),
            (Mxfp8Storage::Cpu(w), Device::Cuda(_)) => {
                let swizzled = swizzle_scales_128x4(&w.scales_bytes(), self.rows, k_blocks);
                let swizzled_len = swizzled.len();
                Mxfp8Storage::Cuda {
                    data: Tensor::from_vec(w.data_bytes(), (self.rows, self.cols), device)?,
                    scales: Tensor::from_vec(swizzled, swizzled_len, device)?,
                }
            },
            (Mxfp8Storage::Cuda { data, scales }, Device::Cuda(_)) => Mxfp8Storage::Cuda {
                data: data.to_device(device)?,
                scales: scales.to_device(device)?,
            },
            (Mxfp8Storage::Cuda { data, scales }, Device::Cpu) => {
                let data_bytes = data
                    .to_device(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<u8>()?;
                let swizzled_bytes = scales
                    .to_device(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<u8>()?;
                let scales_bytes = unswizzle_scales_128x4(&swizzled_bytes, self.rows, k_blocks);
                let mat = Mxfp8Matrix::from_parts(self.rows, self.cols, data_bytes, scales_bytes)?;
                Mxfp8Storage::Cpu(Arc::new(mat))
            },
            _ => bail!("Mxfp8Linear only supports CPU and CUDA devices, got {device:?}"),
        };

        let bias = self
            .bias
            .as_ref()
            .map(|b| b.to_device(device))
            .transpose()?;

        Ok(Self {
            storage,
            rows: self.rows,
            cols: self.cols,
            bias,
            device: device.clone(),
        })
    }

    fn validate_input(&self, xs: &Tensor) -> Result<(usize, Vec<usize>)> {
        let dims = xs.dims();
        let Some(&cols) = dims.last() else {
            bail!("mxfp8 linear expects input rank >= 1");
        };
        if cols != self.cols {
            bail!(
                "mxfp8 linear input width ({cols}) does not match weight cols ({})",
                self.cols
            );
        }
        if !xs.device().same_device(&self.device) {
            bail!(
                "mxfp8 linear input device ({:?}) does not match weight device ({:?})",
                xs.device(),
                self.device
            );
        }
        let m: usize = dims[..dims.len() - 1].iter().product();
        let mut out_dims = dims.to_vec();
        if let Some(last) = out_dims.last_mut() {
            *last = self.rows;
        }
        Ok((m, out_dims))
    }

    /// Runs the linear projection and returns outputs in `xs.dtype()`.
    ///
    /// On CUDA with `BF16` inputs, quantization, GEMM/decode, bias addition,
    /// and output writing stay natively in `BF16` with `F32` accumulation and
    /// no intermediate `F32` cast tensors.
    ///
    /// # Errors
    ///
    /// Returns an error if validation, the MXFP8 linear op, or an output dtype
    /// cast fails.
    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let dtype = xs.dtype();
        match &self.storage {
            Mxfp8Storage::Cpu(_) => {
                let out = self.forward_f32(xs)?;
                if dtype == DType::F32 {
                    Ok(out)
                } else {
                    out.to_dtype(dtype)
                }
            },
            Mxfp8Storage::Cuda { data, scales } => {
                let _ = self.validate_input(xs)?;
                #[cfg(feature = "cuda")]
                {
                    let native_out = if matches!(dtype, DType::BF16 | DType::F32) {
                        dtype
                    } else {
                        DType::F32
                    };
                    let out = super::cuda::linear(
                        xs,
                        data,
                        scales,
                        self.bias.as_ref(),
                        self.rows,
                        self.cols,
                        native_out,
                    )?;
                    if native_out == dtype {
                        Ok(out)
                    } else {
                        out.to_dtype(dtype)
                    }
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = (data, scales);
                    bail!(
                        "CUDA MXFP8 execution requires building crane-core with `--features cuda`"
                    )
                }
            },
        }
    }

    /// Runs the linear projection and returns `F32` outputs.
    ///
    /// Execution strictly stays on `self.device` and never silently falls back
    /// from GPU to CPU.
    ///
    /// # Errors
    ///
    /// Returns an error if `xs` has rank 0, its last dimension does not match
    /// `self.cols`, `xs.device()` does not match `self.device`, or the
    /// underlying MXFP8 matmul/bias add fails.
    pub fn forward_f32(&self, xs: &Tensor) -> Result<Tensor> {
        let (m, out_dims) = self.validate_input(xs)?;

        match &self.storage {
            Mxfp8Storage::Cpu(weight) => {
                let x_vals = xs.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
                let x_q = Mxfp8Matrix::from_f32(&x_vals, m, self.cols)?;
                let out_vals = x_q.matmul_t(weight)?;
                let out = Tensor::from_vec(out_vals, out_dims, &self.device)?;
                if let Some(ref bias) = self.bias {
                    out.broadcast_add(&bias.to_dtype(DType::F32)?)
                } else {
                    Ok(out)
                }
            },
            Mxfp8Storage::Cuda { data, scales } => {
                #[cfg(feature = "cuda")]
                {
                    super::cuda::linear(
                        xs,
                        data,
                        scales,
                        self.bias.as_ref(),
                        self.rows,
                        self.cols,
                        DType::F32,
                    )
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = (data, scales);
                    bail!(
                        "CUDA MXFP8 execution requires building crane-core with `--features cuda`"
                    )
                }
            },
        }
    }
}

impl Module for Mxfp8Linear {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        Self::forward(self, xs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swizzle_128x4_roundtrip_and_index_geometry() {
        // Test both exact-tile (256x8) and non-multiple (165x5, 3x2) shapes.
        for (rows, k_blocks) in [(256usize, 8usize), (166, 6), (3, 2), (128, 4)] {
            let src: Vec<u8> = (0..rows * k_blocks)
                .map(|i| u8::try_from((i * 37 + 11) % 251).expect("mod 251 fits u8"))
                .collect();
            let swizzled = swizzle_scales_128x4(&src, rows, k_blocks);
            assert_eq!(swizzled.len(), swizzled_scales_len(rows, k_blocks));
            let recovered = unswizzle_scales_128x4(&swizzled, rows, k_blocks);
            assert_eq!(recovered, src);
        }

        // Spot-check the NVIDIA Blackwell 128x4 formula on tile_r=1, in_r=37, tile_c=1, in_c=1.
        // k_blocks=64 -> k_blocks_pad=64 -> 16 K-tiles per row tile.
        // tile_idx = 1 * 16 + 1 = 17 -> 17 * 512 = 8704
        // (37 % 32) * 16 + (37 / 32) * 4 + 1 = 5 * 16 + 1 * 4 + 1 = 85 -> 8789.
        assert_eq!(swizzled_scale_index(165, 5, 64), 8789);
    }

    #[test]
    fn forward_1d_2d_3d_shapes_and_bias() -> Result<()> {
        let dev = Device::Cpu;
        // 3x64 weight with exact E4M3-representable entries.
        let mut w_vals = vec![0.0f32; 3 * 64];
        w_vals[0] = 2.0;
        w_vals[32] = 1.0;
        w_vals[64] = -1.5;
        w_vals[96] = 0.5;
        w_vals[128] = 4.0;
        let w = Tensor::from_vec(w_vals, (3, 64), &dev)?;
        let bias = Tensor::from_vec(vec![0.25f32, -0.5, 1.0], 3, &dev)?;

        let linear = Mxfp8Linear::from_weight(&w, Some(bias))?;
        assert_eq!(linear.in_features(), 64);
        assert_eq!(linear.out_features(), 3);
        assert!(linear.bias().is_some());
        assert!(linear.device().is_cpu());

        let mut x_row = vec![0.0f32; 64];
        x_row[0] = 3.0;
        x_row[32] = 2.0;
        // Expected before bias: [3*2 + 2*1, 3*(-1.5) + 2*0.5, 3*4] = [8.0, -3.5, 12.0]
        // Expected after bias:  [8.25, -4.0, 13.0]
        let expected = [8.25f32, -4.0, 13.0];

        // 1D: [64] -> [3]
        let x1 = Tensor::from_vec(x_row.clone(), 64, &dev)?;
        let y1 = linear.forward(&x1)?;
        assert_eq!(y1.dims(), &[3]);
        assert_eq!(y1.to_vec1::<f32>()?, expected);

        // 2D (decode): [1, 64] -> [1, 3]
        let x2 = Tensor::from_vec(x_row.clone(), (1, 64), &dev)?;
        let y2 = linear.forward(&x2)?;
        assert_eq!(y2.dims(), &[1, 3]);
        assert_eq!(y2.flatten_all()?.to_vec1::<f32>()?, expected);

        // 3D (prefill): [2, 2, 64] -> [2, 2, 3]
        let x3_vals: Vec<f32> = std::iter::repeat_n(&x_row, 4).flatten().copied().collect();
        let x3 = Tensor::from_vec(x3_vals, (2, 2, 64), &dev)?;
        let y3 = linear.forward(&x3)?;
        assert_eq!(y3.dims(), &[2, 2, 3]);
        let y3_flat = y3.flatten_all()?.to_vec1::<f32>()?;
        let expected_bits = expected.map(f32::to_bits);
        let (chunks, rem) = y3_flat.as_chunks::<3>();
        assert!(matches!(rem, []));
        for &chunk in chunks {
            assert_eq!(chunk.map(f32::to_bits), expected_bits);
        }
        Ok(())
    }

    #[test]
    fn forward_preserves_input_dtype_while_forward_f32_stays_f32() -> Result<()> {
        let dev = Device::Cpu;
        let w = Tensor::ones((4, 32), DType::BF16, &dev)?;
        let linear = Mxfp8Linear::from_weight(&w, None)?;

        let x_bf16 = Tensor::ones((1, 2, 32), DType::BF16, &dev)?;
        let y_bf16 = linear.forward(&x_bf16)?;
        assert_eq!(y_bf16.dtype(), DType::BF16);
        assert_eq!(y_bf16.dims(), &[1, 2, 4]);

        let y_f32 = linear.forward_f32(&x_bf16)?;
        assert_eq!(y_f32.dtype(), DType::F32);
        assert_eq!(y_f32.flatten_all()?.to_vec1::<f32>()?, vec![32.0f32; 8]);
        Ok(())
    }

    #[test]
    fn validation_errors_and_to_device() -> Result<()> {
        let dev = Device::Cpu;

        // 1D weight rejected.
        let w_1d = Tensor::zeros(32, DType::F32, &dev)?;
        assert!(Mxfp8Linear::from_weight(&w_1d, None).is_err());

        // cols not divisible by 32 rejected.
        let w_bad_cols = Tensor::zeros((4, 16), DType::F32, &dev)?;
        assert!(Mxfp8Linear::from_weight(&w_bad_cols, None).is_err());

        // Mismatched bias length rejected.
        let w = Tensor::zeros((4, 32), DType::F32, &dev)?;
        let bad_bias = Tensor::zeros(5, DType::F32, &dev)?;
        assert!(Mxfp8Linear::from_weight(&w, Some(bad_bias)).is_err());

        let linear = Mxfp8Linear::from_weight(&w, None)?;

        // Rank-0 scalar input rejected.
        let scalar = Tensor::new(1.0f32, &dev)?;
        assert!(linear.forward(&scalar).is_err());

        // Wrong input width rejected.
        let bad_x = Tensor::zeros((1, 64), DType::F32, &dev)?;
        assert!(linear.forward(&bad_x).is_err());

        // to_device on CPU clones cleanly and shares the Arc weight.
        assert!(linear.weight().is_some());
        assert!(linear.cuda_tensors().is_none());
        let moved = linear.to_device(&dev)?;
        if let (Mxfp8Storage::Cpu(a), Mxfp8Storage::Cpu(b)) = (&linear.storage, &moved.storage) {
            assert!(Arc::ptr_eq(a, b));
        } else {
            panic!("expected CPU storage on both layers");
        }
        assert_eq!(moved.out_features(), 4);
        Ok(())
    }
}
