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
use super::q8::Q8Linear;

struct HeadBlock {
    ln: LayerNorm,
    mlp0: Q8Linear, // q8_0 [W, W]
    mlp0_b: Tensor,
    mlp2: Q8Linear, // q8_0 [W, W]
    mlp2_b: Tensor,
    ada: Q8Linear, // q8_0 [3W, W]
    ada_b: Tensor,    // [3W]
    // Flat host copies (CPU only; empty on accelerators).
    ln_w_f: Vec<f32>,
    ln_b_f: Vec<f32>,
    mlp0_b_f: Vec<f32>,
    mlp2_b_f: Vec<f32>,
    ada_b_f: Vec<f32>,
}

pub struct FlowHead {
    h_inp_w: Tensor, // [W, X]
    h_inp_b: Tensor,
    h_cond_w: Tensor, // [W, Z]
    h_cond_b: Tensor,
    h_fada: Q8Linear, // q8_0 [2W, W]
    h_fada_b: Tensor,
    h_out_w: Tensor, // [X, W]
    h_out_b: Tensor,
    hblocks: Vec<HeadBlock>,
    /// [S, W]
    time_emb: Tensor,
    pub steps: usize,
    // Flat host copies (CPU only).
    cpu: bool,
    h_inp_w_f: Vec<f32>,
    h_inp_b_f: Vec<f32>,
    h_cond_w_f: Vec<f32>,
    h_cond_b_f: Vec<f32>,
    h_fada_b_f: Vec<f32>,
    h_out_w_f: Vec<f32>,
    h_out_b_f: Vec<f32>,
    time_emb_f: Vec<f32>,
}

impl FlowHead {
    pub fn new(
        device: &Device,
        steps: usize,
        head_width: usize,
        load: &mut impl FnMut(&str) -> Result<Tensor>,
        q: &mut std::collections::HashMap<String, Q8Linear>,
    ) -> Result<Self> {
        let cpu = matches!(device, Device::Cpu);
        let mut hblocks = Vec::new();
        for i in 0..4 {
            let ln_w = load(&format!("head.blocks.{i}.ln.weight"))?;
            let ln_b = load(&format!("head.blocks.{i}.ln.bias"))?;
            let mlp0_b = load(&format!("head.blocks.{i}.mlp.0.bias"))?;
            let mlp2_b = load(&format!("head.blocks.{i}.mlp.2.bias"))?;
            let ada_b = load(&format!("head.blocks.{i}.ada.1.bias"))?;
            let ln_w_f = if cpu { ln_w.flatten_all()?.to_vec1::<f32>()? } else { Vec::new() };
            let ln_b_f = if cpu { ln_b.flatten_all()?.to_vec1::<f32>()? } else { Vec::new() };
            let mlp0_b_f = if cpu { mlp0_b.flatten_all()?.to_vec1::<f32>()? } else { Vec::new() };
            let mlp2_b_f = if cpu { mlp2_b.flatten_all()?.to_vec1::<f32>()? } else { Vec::new() };
            let ada_b_f = if cpu { ada_b.flatten_all()?.to_vec1::<f32>()? } else { Vec::new() };
            hblocks.push(HeadBlock {
                ln: LayerNorm::new(ln_w, ln_b, 1e-6),
                mlp0: q.remove(&format!("head.blocks.{i}.mlp.0.weight")).expect("preloaded"),
                mlp0_b,
                mlp2: q.remove(&format!("head.blocks.{i}.mlp.2.weight")).expect("preloaded"),
                mlp2_b,
                ada: q.remove(&format!("head.blocks.{i}.ada.1.weight")).expect("preloaded"),
                ada_b,
                ln_w_f,
                ln_b_f,
                mlp0_b_f,
                mlp2_b_f,
                ada_b_f,
            });
        }
        let _ = head_width;
        let h_inp_w = load("head.inp.weight")?;
        let h_inp_b = load("head.inp.bias")?;
        let h_cond_w = load("head.cond.weight")?;
        let h_cond_b = load("head.cond.bias")?;
        let h_fada_b = load("head.fada.1.bias")?;
        let h_out_w = load("head.out.weight")?;
        let h_out_b = load("head.out.bias")?;
        let time_emb = super::backbone::compute_time_emb_table(device, steps, head_width, load)?;
        let flat = |t: &Tensor| -> Result<Vec<f32>> {
            if cpu { Ok(t.flatten_all()?.to_vec1::<f32>()?) } else { Ok(Vec::new()) }
        };
        Ok(Self {
            h_inp_w_f: flat(&h_inp_w)?,
            h_inp_b_f: flat(&h_inp_b)?,
            h_cond_w_f: flat(&h_cond_w)?,
            h_cond_b_f: flat(&h_cond_b)?,
            h_fada_b_f: flat(&h_fada_b)?,
            h_out_w_f: flat(&h_out_w)?,
            h_out_b_f: flat(&h_out_b)?,
            time_emb_f: flat(&time_emb)?,
            h_inp_w,
            h_inp_b,
            h_cond_w,
            h_cond_b,
            h_fada: q.remove("head.fada.1.weight").expect("preloaded"),
            h_fada_b,
            h_out_w,
            h_out_b,
            hblocks,
            time_emb,
            steps,
            cpu,
        })
    }

    fn flow_cpu(&self, zg: &Tensor, x0: &Tensor) -> Result<Tensor> {
        use super::exec;
        let z = zg.flatten_all()?.to_vec1::<f32>()?;
        let mut x = x0.flatten_all()?.to_vec1::<f32>()?;
        let w = self.h_inp_b_f.len();
        let xdim = self.h_out_b_f.len();
        let z_dim = z.len();
        let s = self.steps;
        let inv_s = 1.0f64 / s as f64;
        let inv_s_f = inv_s as f32;
        let mut lhs = Vec::new();

        // cz = cond(zg), sy = silu(time_emb + cz): [S, W]
        let mut cz = vec![0f32; w];
        exec::gemm_f32_nt(&z, 1, z_dim, &self.h_cond_w_f, w, &mut cz, false);
        for j in 0..w {
            cz[j] += self.h_cond_b_f[j];
        }
        let mut sy = vec![0f32; s * w];
        for i in 0..s {
            for j in 0..w {
                let v = self.time_emb_f[i * w + j] + cz[j];
                sy[i * w + j] = v / (1.0 + (-v).exp());
            }
        }
        // ada per block + fada: [S, 3W] / [S, 2W]
        let mut ada_bufs: Vec<Vec<f32>> = Vec::with_capacity(self.hblocks.len());
        for b in &self.hblocks {
            let mut buf = vec![0f32; s * 3 * w];
            exec::q8_exec(&b.ada, &sy, s, w, &mut buf, &mut lhs)?;
            for i in 0..s {
                for j in 0..3 * w {
                    buf[i * 3 * w + j] += b.ada_b_f[j];
                }
            }
            ada_bufs.push(buf);
        }
        let mut fbuf = vec![0f32; s * 2 * w];
        exec::q8_exec(&self.h_fada, &sy, s, w, &mut fbuf, &mut lhs)?;
        for i in 0..s {
            for j in 0..2 * w {
                fbuf[i * 2 * w + j] += self.h_fada_b_f[j];
            }
        }

        let mut h = vec![0f32; w];
        let mut hn = vec![0f32; w];
        let mut t = vec![0f32; w];
        let mut tmp = vec![0f32; w];
        let mut tmp2 = vec![0f32; w];
        let mut o = vec![0f32; w];
        let mut vout = vec![0f32; xdim];
        let scale = 1.0f64 / w as f64;
        let scale_f = scale as f32;
        for i in 0..s {
            exec::gemm_f32_nt(&x, 1, xdim, &self.h_inp_w_f, w, &mut h, false);
            for j in 0..w {
                h[j] += self.h_inp_b_f[j];
            }
            for (bi, b) in self.hblocks.iter().enumerate() {
                let a = &ada_bufs[bi];
                let base = i * 3 * w;
                let sh = &a[base..base + w];
                let sc = &a[base + w..base + 2 * w];
                let g = &a[base + 2 * w..base + 3 * w];
                exec::ln_rows(&h, &mut hn, 1, w, &b.ln_w_f, &b.ln_b_f, 1e-6);
                for j in 0..w {
                    t[j] = ((hn[j] * sc[j]) + hn[j]) + sh[j];
                }
                exec::q8_exec(&b.mlp0, &t, 1, w, &mut tmp, &mut lhs)?;
                for j in 0..w {
                    let v = tmp[j] + b.mlp0_b_f[j];
                    tmp[j] = v / (1.0 + (-v).exp());
                }
                exec::q8_exec(&b.mlp2, &tmp, 1, w, &mut tmp2, &mut lhs)?;
                for j in 0..w {
                    let tv = tmp2[j] + b.mlp2_b_f[j];
                    h[j] = h[j] + g[j] * tv;
                }
            }
            // Final unaffine norm: sum_k orders match candle's
            // `Tensor::mean_keepdim` (32-lane vec_sum for contiguous rows).
            let mut sum = 0f32;
            let mut partial = [0f32; 32];
            let np = w & !31;
            for j in 0..np {
                partial[j & 31] += h[j];
            }
            #[inline(always)]
            fn red(l: usize, p: &[f32; 32]) -> f32 {
                let a = (p[l] + p[8 + l]) + (p[16 + l] + p[24 + l]);
                let b = (p[4 + l] + p[12 + l]) + (p[20 + l] + p[28 + l]);
                a + b
            }
            sum = (red(0, &partial) + red(1, &partial)) + (red(2, &partial) + red(3, &partial));
            for j in np..w {
                sum += h[j];
            }
            let mean = sum * scale_f;
            let mut partial2 = [0f32; 32];
            let mut diff = vec![0f32; w];
            for j in 0..w {
                diff[j] = h[j] - mean;
            }
            for j in 0..np {
                partial2[j & 31] += diff[j] * diff[j];
            }
            let mut sum2 = (red(0, &partial2) + red(1, &partial2)) + (red(2, &partial2) + red(3, &partial2));
            for j in np..w {
                sum2 += diff[j] * diff[j];
            }
            let var = sum2 * scale_f;
            let inv = (var + 1e-6f32).powf(-0.5);
            let basef = i * 2 * w;
            let sh_f = &fbuf[basef..basef + w];
            let sc_f = &fbuf[basef + w..basef + 2 * w];
            for j in 0..w {
                let hn = diff[j] * inv;
                o[j] = ((hn * sc_f[j]) + hn) + sh_f[j];
            }
            exec::gemm_f32_nt(&o, 1, w, &self.h_out_w_f, xdim, &mut vout, false);
            for j in 0..xdim {
                let v = vout[j] + self.h_out_b_f[j];
                x[j] = x[j] + v * inv_s_f;
            }
        }
        Ok(Tensor::from_vec(x, (1, xdim), x0.device())?)
    }

    /// One denoise: `x0` (noise · sqrt(temp), `[1, X]`) → latent `[1, X]`,
    /// integrating the velocity field for `steps` Euler steps.
    pub fn flow(&self, zg: &Tensor, x0: &Tensor) -> Result<Tensor> {
        if self.cpu {
            return self.flow_cpu(zg, x0);
        }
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