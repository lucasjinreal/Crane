// SPDX-License-Identifier: MIT

//! MXFP8 quantized linear layer (`Y = X @ W^T + b`).

use std::sync::Arc;

use candle_core::{DType, Device, Module, Result, Tensor, bail};

use super::Mxfp8Matrix;

#[derive(Debug, Clone)]
pub struct Mxfp8Linear {
    weight: Arc<Mxfp8Matrix>,
    bias: Option<Tensor>,
    device: Device,
}

impl Mxfp8Linear {
    /// Constructs a linear layer from a pre-quantized [`Mxfp8Matrix`] and an
    /// optional 1D bias tensor of length `weight.rows()`.
    ///
    /// # Errors
    ///
    /// Returns an error if `bias` is not 1D with length `weight.rows()`, or if
    /// moving `bias` onto `device` fails.
    pub fn new(weight: Mxfp8Matrix, bias: Option<Tensor>, device: Device) -> Result<Self> {
        let bias = match bias {
            Some(b) => {
                let bias_length = b.dims1()?;
                if bias_length != weight.rows() {
                    bail!(
                        "mxfp8 linear bias length ({bias_length}) does not match weight rows ({})",
                        weight.rows()
                    );
                }
                Some(b.to_device(&device)?)
            },
            None => None,
        };
        Ok(Self {
            weight: Arc::new(weight),
            bias,
            device,
        })
    }

    /// Quantizes a 2D `[out_features, in_features]` weight tensor into MXFP8.
    ///
    /// # Errors
    ///
    /// Returns an error if `weight` is not 2D, if `in_features` is not a
    /// multiple of 32, or if `bias` is not 1D with length `out_features`.
    pub fn from_weight(weight: &Tensor, bias: Option<Tensor>) -> Result<Self> {
        let device = weight.device().clone();
        let (rows, cols) = weight.dims2()?;

        let flat = weight
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let quantized_weight = Mxfp8Matrix::from_f32(&flat, rows, cols)?;
        Self::new(quantized_weight, bias, device)
    }

    #[must_use]
    pub fn weight(&self) -> &Mxfp8Matrix {
        &self.weight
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
    pub fn in_features(&self) -> usize {
        self.weight.cols()
    }

    #[must_use]
    pub fn out_features(&self) -> usize {
        self.weight.rows()
    }

    /// Moves this layer to `device` (sharing the quantized host weight via `Arc`).
    ///
    /// # Errors
    ///
    /// Returns an error if moving `bias` to `device` fails.
    pub fn to_device(&self, device: &Device) -> Result<Self> {
        let bias = self
            .bias
            .as_ref()
            .map(|b| b.to_device(device))
            .transpose()?;
        Ok(Self {
            weight: Arc::clone(&self.weight),
            bias,
            device: device.clone(),
        })
    }

    /// Runs the linear projection and casts the result back to `xs.dtype()`.
    ///
    /// # Errors
    ///
    /// Returns an error if [`Self::forward_f32`] or the output dtype cast fails.
    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let dtype = xs.dtype();
        let out = self.forward_f32(xs)?;
        if dtype == DType::F32 {
            Ok(out)
        } else {
            out.to_dtype(dtype)
        }
    }

    /// Runs the linear projection and returns `F32` outputs.
    ///
    /// # Errors
    ///
    /// Returns an error if `xs` has rank 0, its last dimension does not match
    /// `self.weight.cols()`, or the underlying MXFP8 matmul/bias add fails.
    pub fn forward_f32(&self, xs: &Tensor) -> Result<Tensor> {
        let dims = xs.dims();
        let Some(&cols) = dims.last() else {
            bail!("mxfp8 linear expects input rank >= 1");
        };
        if cols != self.weight.cols() {
            bail!(
                "mxfp8 linear input width ({cols}) does not match weight cols ({})",
                self.weight.cols()
            );
        }

        let m: usize = dims[..dims.len() - 1].iter().product();

        let x_vals = xs
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let x_q = Mxfp8Matrix::from_f32(&x_vals, m, cols)?;
        let out_vals = x_q.matmul_t(&self.weight)?;

        let mut out_dims = dims.to_vec();
        if let Some(last) = out_dims.last_mut() {
            *last = self.weight.rows();
        }

        let out = Tensor::from_vec(out_vals, out_dims, xs.device())?;

        if let Some(ref bias) = self.bias {
            out.broadcast_add(&bias.to_device(xs.device())?.to_dtype(DType::F32)?)
        } else {
            Ok(out)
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
        for chunk in y3_flat.chunks_exact(3) {
            assert_eq!(chunk, expected);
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

        // to_device clones cleanly and shares the Arc weight.
        let moved = linear.to_device(&dev)?;
        assert!(Arc::ptr_eq(&linear.weight, &moved.weight));
        assert_eq!(moved.weight().rows(), 4);
        Ok(())
    }
}
