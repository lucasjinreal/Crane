// SPDX-License-Identifier: MIT

//! The FlowHead (`minitts::FlowHead`): event logits and the S-step denoiser
//! that turns each frame's noise `x0` into the 96-d latent the backbone sees.
//!
//! Structure (all weights from `head.*` in the backbone GGUF):
//! * `logits`: `ev.weight · z + ev.bias` over the event vocabulary.
//! * `flow`: adaLN MLP head over `steps` Euler steps, conditioned on the
//!   guide embedding `zg` and the precomputed time embeddings.

use anyhow::Result;
use candle_core::{D, Device, IndexOp, Module, Tensor};

use candle_nn::LayerNorm;
use crate::ops::linear::LinearLayer;

struct HeadBlock {
    ln: LayerNorm,
    mlp0: LinearLayer, // q8_0 [W, W]
    mlp0_b: Tensor,
    mlp2: LinearLayer, // q8_0 [W, W]
    mlp2_b: Tensor,
    ada: LinearLayer, // q8_0 [3W, W]
    ada_b: Tensor,    // [3W]
}

pub struct FlowHead {
    h_inp_w: Tensor, // [W, X]
    h_inp_b: Tensor,
    h_cond_w: Tensor, // [W, Z]
    h_cond_b: Tensor,
    h_fada: LinearLayer, // q8_0 [2W, W]
    h_fada_b: Tensor,
    h_out_w: Tensor, // [X, W]
    h_out_b: Tensor,
    hblocks: Vec<HeadBlock>,
    /// [S, W]
    time_emb: Tensor,
    pub steps: usize,
}

impl FlowHead {
    pub fn new(
        device: &Device,
        steps: usize,
        head_width: usize,
        load: &mut impl FnMut(&str) -> Result<Tensor>,
        q: &mut std::collections::HashMap<String, LinearLayer>,
    ) -> Result<Self> {
        let mut hblocks = Vec::new();
        for i in 0..4 {
            hblocks.push(HeadBlock {
                ln: LayerNorm::new(
                    load(&format!("head.blocks.{i}.ln.weight"))?,
                    load(&format!("head.blocks.{i}.ln.bias"))?,
                    1e-6,
                ),
                mlp0: q.remove(&format!("head.blocks.{i}.mlp.0.weight")).expect("preloaded"),
                mlp0_b: load(&format!("head.blocks.{i}.mlp.0.bias"))?,
                mlp2: q.remove(&format!("head.blocks.{i}.mlp.2.weight")).expect("preloaded"),
                mlp2_b: load(&format!("head.blocks.{i}.mlp.2.bias"))?,
                ada: q.remove(&format!("head.blocks.{i}.ada.1.weight")).expect("preloaded"),
                ada_b: load(&format!("head.blocks.{i}.ada.1.bias"))?,
            });
        }
        let _ = head_width;
        Ok(Self {
            h_inp_w: load("head.inp.weight")?,
            h_inp_b: load("head.inp.bias")?,
            h_cond_w: load("head.cond.weight")?,
            h_cond_b: load("head.cond.bias")?,
            h_fada: q.remove("head.fada.1.weight").expect("preloaded"),
            h_fada_b: load("head.fada.1.bias")?,
            h_out_w: load("head.out.weight")?,
            h_out_b: load("head.out.bias")?,
            hblocks,
            time_emb: super::backbone::compute_time_emb_table(device, steps, head_width, load)?,
            steps,
        })
    }

    /// One denoise: `x0` (noise · sqrt(temp), `[1, X]`) → latent `[1, X]`,
    /// integrating the velocity field for `steps` Euler steps.
    pub fn flow(&self, zg: &Tensor, x0: &Tensor) -> Result<Tensor> {
        let w = self.h_inp_b.dim(0)?;
        // sy = silu(time_emb + cond(zg)): [S, W]
        let cz = zg.matmul(&self.h_cond_w.t()?)?.broadcast_add(&self.h_cond_b)?; // [1, W]
        let sy = self.time_emb.broadcast_add(&cz)?.silu()?; // [S, W]
        let ada: Vec<Tensor> = self
            .hblocks
            .iter()
            .map(|b| -> Result<Tensor> { Ok(b.ada.forward(&sy)?.broadcast_add(&b.ada_b)?) })
            .collect::<Result<_>>()?;
        let f = self.h_fada.forward(&sy)?.broadcast_add(&self.h_fada_b)?; // [S, 2W]

        let mut x = x0.clone(); // [1, X]
        let inv_s = 1.0 / self.steps as f64;
        for i in 0..self.steps {
            let fi = f.i(i)?.unsqueeze(0)?; // [1, 2W]
            let sh_f = fi.narrow(1, 0, w)?;
            let sc_f = fi.narrow(1, w, w)?;
            let mut h = x.matmul(&self.h_inp_w.t()?)?.broadcast_add(&self.h_inp_b)?; // [1, W]
            for (bi, b) in self.hblocks.iter().enumerate() {
                let a = ada[bi].i(i)?.unsqueeze(0)?; // [1, 3W]
                let sh = a.narrow(1, 0, w)?;
                let sc = a.narrow(1, w, w)?;
                let g = a.narrow(1, 2 * w, w)?;
                let hn = crate::ops::float_math::layer_norm::forward(&b.ln, &h)?;
                // Reference: t = (norm(h)*ln_w + ln_b) * (sc + 1) + sh — the
                // adaLN scale carries a structural +1 (ggml_scale_bias(·,1,1))
                // and the shift term is added after scaling.
                let t1 = (&hn * &sc)?;
                let t2 = (t1 + &hn)?; // hn * (sc + 1)
                let mut t = (t2 + &sh)?;
                t = (b.mlp0.forward(&t)?.broadcast_add(&b.mlp0_b)?).silu()?;
                t = b.mlp2.forward(&t)?.broadcast_add(&b.mlp2_b)?;
                h = (h + (g * &t)?)?;
            }
            // Final block: unaffine norm, then o = norm(h) * (sc + 1) + sh.
            let mean = h.mean_keepdim(D::Minus1)?;
            let diff = h.broadcast_sub(&mean)?;
            let var = diff.broadcast_mul(&diff)?.mean_keepdim(D::Minus1)?;
            let hn = diff.broadcast_mul(&(var + 1e-6)?.powf(-0.5)?)?;
            let o1 = (&hn * &sc_f)?;
            let o2 = (o1 + &hn)?; // hn * (sc + 1)
            let o = (o2 + &sh_f)?;
            let v = o.matmul(&self.h_out_w.t()?)?.broadcast_add(&self.h_out_b)?;
            x = (x + (v * inv_s)?)?;
        }
        Ok(x)
    }
}