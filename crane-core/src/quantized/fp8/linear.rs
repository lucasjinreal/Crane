use candle_core::{Device, Result, Tensor};

use super::Mxfp8Matrix;

#[derive(Debug, Clone)]
pub struct Mxfp8Linear {
    weight: Mxfp8Matrix,
    bias: Option<Tensor>,
    device: Device,
}

impl Mxfp8Linear {
    pub fn from_weight(weight: &Tensor, bias: Option<Tensor>) -> Result<Self> {
        todo!()
    }

    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        todo!()
    }

    pub fn forward_f32(&self, xs: &Tensor) -> Result<Tensor> {
        todo!()
    }
}
