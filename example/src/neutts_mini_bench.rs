//! Temporary micro-benchmark for the NeuTTS Mini port (dev tool).
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use crane_core::models::neutts_mini::{Backbone, Decoder, NeuTtsMini};
use crane_core::candle_core::{DType, Device, Tensor};
use crane_core::candle_core::quantized::k_quants::{self, BlockQ8_0, GgmlType};

fn rnd2(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*seed >> 33) as f32 / 9223372036854775.808 - 1.0
}

fn main() -> Result<()> {
    let dir = std::path::Path::new("checkpoints/neutts-mini-1");
    let dev = Device::Cpu;
    let bb = Arc::new(Backbone::from_gguf(&dir.join("neutts-backbone-q8_0.gguf"), &dev)?);
    let dc = Arc::new(Decoder::from_gguf(&dir.join("neutts-decoder-q8_0.gguf"), &dev)?);
    let tts = NeuTtsMini::new(dir, Device::Cpu)?;
    let voice = &tts.voices.get("amelia").unwrap().voice;

    // 1. raw matmul overhead
    let w = Tensor::from_vec(vec![0f32; 512 * 1536], (1536, 512), &dev)?;
    let x = Tensor::from_vec(vec![0f32; 512], (1, 512), &dev)?;
    let t0 = Instant::now();
    for _ in 0..100 {
        let y = x.matmul(&w.t()?)?;
        std::hint::black_box(&y);
    }
    println!("matmul [1,512]x[512,1536] x100: {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);

    // 0c. panel vs k_quants at decode/prefill shapes
    {
        use crane_core::models::neutts_mini::q8panel;
        use crane_core::candle_core::quantized::k_quants::BlockQ8_0;
        use crane_core::candle_core::quantized::k_quants::GgmlType;
        fn mk_blocks(n: usize, k: usize, seed: u64) -> Vec<BlockQ8_0> {
            let kb = k / 32;
            let mut out = Vec::with_capacity(n * kb);
            let mut s = seed;
            for r in 0..n {
                let row: Vec<f32> = (0..k).map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((s >> 33) as f32 / 2147483648.0) * 2.0 - 1.0
                }).collect();
                // ggml-exact quantize (same scheme as production)
                for b in 0..kb {
                    let slice = &row[b * 32..(b + 1) * 32];
                    let mut amax = 0f32;
                    for &v in slice { amax = amax.max(v.abs()); }
                    let d = amax / 127.0f32;
                    let id = if d != 0f32 { 1.0f32 / d } else { 0.0f32 };
                    let d16 = crane_core::models::neutts_mini::q8panel::f16_from_f32(d);
                    let mut blk = [0u8; 34];
                    blk[0..2].copy_from_slice(&d16.to_bits().to_le_bytes());
                    for j in 0..32 { blk[2 + j] = f32::round(slice[j] * id) as i8 as u8; }
                    out.push(unsafe { std::ptr::read_unaligned(blk.as_ptr().cast::<BlockQ8_0>()) });
                }
            }
            out
        }
        let mut rng = 7u64;
        for &(m, n, k) in &[
            (1usize, 1536usize, 512usize),
            (2, 1536, 512),
            (43, 1536, 512),
            (1, 512, 2048),
            (43, 512, 2048),
            (126, 1536, 512),
            (126, 512, 512),
            (126, 2048, 512),
            (126, 512, 2048),
        ] {
            let kb = k / 32;
            let w = mk_blocks(n, k, 42);
            let panel = q8panel::build_panel(&w, n, kb);
            let x: Vec<f32> = (0..m * k)
                .map(|_| {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((rng >> 33) as f32 / 2147483648.0) * 4.0 - 2.0
                })
                .collect();
            let mut out_kq = vec![0f32; m * n];
            let mut out_panel = vec![0f32; m * n];
            crane_core::candle_core::quantized::k_quants::matmul((m, k, n), &x, &w, &mut out_kq).unwrap();
            if let Some(pd) = &panel {
                q8panel::forward_x(pd, &x, m, &mut out_panel).unwrap();
            }
            let mut best_kq = f64::MAX;
            for _ in 0..7 {
                let t = std::time::Instant::now();
                crane_core::candle_core::quantized::k_quants::matmul((m, k, n), &x, &w, &mut out_kq).unwrap();
                best_kq = best_kq.min(t.elapsed().as_secs_f64());
            }
            let mut best_panel = f64::MAX;
            if let Some(pd) = &panel {
                for _ in 0..7 {
                    let t = std::time::Instant::now();
                    q8panel::forward_x(pd, &x, m, &mut out_panel).unwrap();
                    best_panel = best_panel.min(t.elapsed().as_secs_f64());
                }
            }
            let diff = out_kq.iter().zip(out_panel.iter()).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            println!("panel[{m},{k}]x[{k},{n}]: k_quants {:.1} us | panel {:.1} us | diff {:.2e}",
                     best_kq * 1e6, best_panel * 1e6, diff);
        }
    }

    // 0b. raw k_quants q8_0 gemv/gemm: isolates candle's kernel + pool dispatch
    // from the Q8Linear wrappers, at decode (m=1,2) and prefill (m~107) shapes.
    {
        let mut seed = 0x12345678u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as f32 / 9223372036854775.808 - 1.0
        };
        for &(m, k, n) in &[
            (1usize, 512usize, 1536usize),
            (2, 512, 1536),
            (107, 512, 1536),
            (107, 512, 2048),
            (107, 2048, 512),
        ] {
            let kb = k / 32;
            let mut blocks = vec![BlockQ8_0::zeros(); n * kb];
            for c in 0..n {
                let row: Vec<f32> = (0..k).map(|_| rnd()).collect();
                <BlockQ8_0 as GgmlType>::from_float(&row, &mut blocks[c * kb..(c + 1) * kb]);
            }
            let lhs: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
            let mut dst = vec![0f32; m * n];
            let iters = if m == 1 { 200 } else { 20 };
            let t0 = Instant::now();
            for _ in 0..iters {
                k_quants::matmul((m, k, n), &lhs, &blocks, &mut dst).unwrap();
                std::hint::black_box(&dst);
            }
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            println!("k_quants q8_0 [{m},{k}]x[{k},{n}] x{iters}: {us:.1} us/call");
            // q8pool (VNNI kernel + candle barrier pool) on the same data.
            if m > 2 {
                use crane_core::models::neutts_mini::q8pool::matmul_packed_into;
                let mut dst2 = vec![0f32; m * n];
                let mut scratch = Vec::new();
                let t0 = Instant::now();
                for _ in 0..iters {
                    matmul_packed_into(m, k, n, &lhs, &blocks, &mut dst2, &mut scratch);
                    std::hint::black_box(&dst2);
                }
                let us2 = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                assert_eq!(dst, dst2, "q8pool vs k_quants mismatch [{m},{k},{n}]");
                println!("q8pool  q8_0 [{m},{k}]x[{k},{n}] x{iters}: {us2:.1} us/call");
            }
        }
    }

    // 0b2. q8pool (spin-pool driver) vs k_quants at decode/gemm shapes.
    {
        use crane_core::models::neutts_mini::q8pool::matmul_packed_into;
        let mut seed = 0xC0FFEEu64;
        for &(m, k, n) in &[
            (1usize, 512usize, 1536usize),
            (2, 512, 1536),
            (2, 2048, 512),
            (2, 512, 2048),
        ] {
            let kb = k / 32;
            let mut blocks = vec![BlockQ8_0::zeros(); n * kb];
            for c in 0..n {
                let row: Vec<f32> = (0..k).map(|_| rnd2(&mut seed)).collect();
                <BlockQ8_0 as GgmlType>::from_float(&row, &mut blocks[c * kb..(c + 1) * kb]);
            }
            let x: Vec<f32> = (0..m * k).map(|_| rnd2(&mut seed)).collect();
            let mut a = vec![0f32; m * n];
            let mut b = vec![0f32; m * n];
            let mut scratch = Vec::new();
            let iters = 300;
            let t0 = Instant::now();
            for _ in 0..iters {
                k_quants::matmul((m, k, n), &x, &blocks, &mut a).unwrap();
                std::hint::black_box(&a);
            }
            let kq = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let t0 = Instant::now();
            for _ in 0..iters {
                matmul_packed_into(m, k, n, &x, &blocks, &mut b, &mut scratch);
                std::hint::black_box(&b);
            }
            let qp = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            assert_eq!(a, b, "q8pool vs k_quants mismatch");
            println!("gemv [{m},{k}]x[{k},{n}]: k_quants {kq:.1} us | q8pool {qp:.1} us");
        }
    }

    // 0d. fused_attn kernel on realistic decode shapes (n=1, n_kv=150/250).
    {
        let dev = Device::Cpu;
        for &(n_kv, iters) in &[(150usize, 400usize), (250, 400), (150usize, 400usize)] {
            let h = 8usize;
            let dh = 64usize;
            let cap = 512usize;
            let mut seed = 55u64;
            let n = 1usize;
            let mut q_vec = vec![0.0f32; h * dh];
            for i in 0..h * dh { q_vec[i] = rnd2(&mut seed); }
            let mut k_vec = vec![0.0f32; h * dh * cap];
            let mut v_vec = vec![0.0f32; h * cap * dh];
            for i in 0..k_vec.len() { k_vec[i] = rnd2(&mut seed); }
            for i in 0..v_vec.len() { v_vec[i] = rnd2(&mut seed); }
            let mut out = vec![0.0f32; h * dh];
            // warmup
            crane_core::models::neutts_mini::attn::fused_attn(
                &q_vec, 0, n, &k_vec, &v_vec, h, dh, cap, n_kv, n_kv - 1, 0.125, &mut out,
            );
            let t0 = Instant::now();
            for _ in 0..iters {
                crane_core::models::neutts_mini::attn::fused_attn(
                    &q_vec, 0, n, &k_vec, &v_vec, h, dh, cap, n_kv, n_kv - 1, 0.125, &mut out,
                );
                std::hint::black_box(&out);
            }
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            println!("fused_attn decode n=1 n_kv={n_kv}: {us:.1} us/call");
        }
    }

    // 0c. attention component costs at prefill (m~107, n_kv~107) and decode
    // (m=2 stacked, n_kv~150) shapes: f32 bmm (contiguous + strided narrow
    // view), the softmax op chain, AV, and scatter_set.
    {
        let softmax_last = |x: &Tensor| -> Result<Tensor> {
            let max = x.max_keepdim(crane_core::candle_core::D::Minus1)?;
            let e = x.broadcast_sub(&max)?.exp()?;
            let sum = e.sum_keepdim(crane_core::candle_core::D::Minus1)?;
            Ok(e.broadcast_div(&sum)?)
        };
        for &(h, m, dh, nkv, cap, iters) in &[
            (8usize, 107usize, 64usize, 107usize, 512usize, 20usize),
            (8, 2, 64, 150, 512, 200),
            (8, 1, 64, 150, 512, 200),
        ] {
            let q = Tensor::randn(0f32, 1f32, (h, m, dh), &dev)?;
            let kc = Tensor::randn(0f32, 1f32, (h, dh, nkv), &dev)?;
            let kfull = Tensor::randn(0f32, 1f32, (h, dh, cap), &dev)?;
            let kv = kfull.narrow(2, 0, nkv)?;
            let t0 = Instant::now();
            for _ in 0..iters {
                let s = q.matmul(&kc)?;
                std::hint::black_box(&s);
            }
            println!(
                "bmm QK contig [{h},{m},{dh}]x[{h},{dh},{nkv}] x{iters}: {:.1} us/call",
                t0.elapsed().as_secs_f64() * 1e6 / iters as f64
            );
            let t0 = Instant::now();
            for _ in 0..iters {
                let s = q.matmul(&kv)?;
                std::hint::black_box(&s);
            }
            println!(
                "bmm QK strided-view x{iters}: {:.1} us/call",
                t0.elapsed().as_secs_f64() * 1e6 / iters as f64
            );
            let s = q.matmul(&kc)?;
            let t0 = Instant::now();
            for _ in 0..iters {
                let sm = softmax_last(&s)?;
                std::hint::black_box(&sm);
            }
            println!(
                "softmax chain [{h},{m},{nkv}] x{iters}: {:.1} us/call",
                t0.elapsed().as_secs_f64() * 1e6 / iters as f64
            );
            let v = Tensor::randn(0f32, 1f32, (h, nkv, dh), &dev)?;
            let p = softmax_last(&s)?;
            let t0 = Instant::now();
            for _ in 0..iters {
                let o = p.matmul(&v)?;
                std::hint::black_box(&o);
            }
            println!(
                "bmm AV [{h},{m},{nkv}]x[{h},{nkv},{dh}] x{iters}: {:.1} us/call",
                t0.elapsed().as_secs_f64() * 1e6 / iters as f64
            );
        }
    }

    // 2. one Branch::forward step
    let mut br = crane_core::models::neutts_mini::backbone::Branch::new(&dev, 512, 8, 512, bb.schedule.len())?;
    let ids = vec![100i32; 1];
    let frames = vec![0f32; 96];
    // warm the cache a bit
    for _ in 0..50 {
        br.forward(&bb, &ids, &frames)?;
    }
    let t0 = Instant::now();
    for _ in 0..100 {
        let z = br.forward(&bb, &ids, &frames)?;
        let v = z.flatten_all()?.to_vec1::<f32>()?;
        std::hint::black_box(v);
    }
    println!(
        "Branch::forward step x100: {:.1} ms (n_past={})",
        t0.elapsed().as_secs_f64() * 1e3,
        br.n_past
    );

    // 3. flow head
    let zg = Tensor::from_vec(vec![0f32; 128], (1, 128), &dev)?;
    let x0 = Tensor::from_vec(vec![0f32; 96], (1, 96), &dev)?;
    let t0 = Instant::now();
    for _ in 0..100 {
        let x = bb.head.flow(&zg, &x0)?;
        std::hint::black_box(&x);
    }
    println!("flow x100: {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);

    // 4. logits
    let t0 = Instant::now();
    for _ in 0..100 {
        let l = bb.event_logits(&zg)?;
        std::hint::black_box(l);
    }
    println!("logits x100: {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);

    // 5. decoder: 1-frame decode (warmup mode)
    let mut st = dc.reset_state()?;
    let y = vec![0f32; 512];
    let inp = dc.latent_in(&y, 1)?;
    let t0 = Instant::now();
    for _ in 0..20 {
        let a = dc.decode_frames(&mut st, &inp, 1)?;
        std::hint::black_box(a);
    }
    println!("decode 1-frame x20: {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);

    // 6. output_y + latent_in
    let fr = vec![0f32; 96];
    let t0 = Instant::now();
    for _ in 0..100 {
        let y = bb.output_y(&fr, 1)?;
        let i = dc.latent_in(&y, 1)?;
        std::hint::black_box(i);
    }
    println!("output_y+latent_in x100: {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);

    // 7. suspicious op micro-benchmarks
    let cap = 1024usize;
    let hc = 8usize;
    let dh = 64usize;
    let kcache = Tensor::from_vec(vec![0f32; cap * hc * dh], (hc, dh, cap), &dev)?;
    let vcache = Tensor::from_vec(vec![0f32; cap * hc * dh], (hc, cap, dh), &dev)?;
    let kn = Tensor::from_vec(vec![1f32; hc * dh], (hc, dh, 1), &dev)?;
    let idx_k = Tensor::from_vec(vec![500u32; hc * dh], (hc, dh, 1), &dev)?;
    let t0 = Instant::now();
    for _ in 0..200 {
        kcache.scatter_set(&idx_k, &kn, 2)?;
        std::hint::black_box(&kcache);
    }
    println!("scatter_set [H,dh,cap] x200: {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);

    let q = Tensor::from_vec(vec![0f32; hc * 1 * dh], (hc, 1, dh), &dev)?;
    let kc = Tensor::from_vec(vec![0f32; 500 * hc * dh], (500, hc, dh), &dev)?;
    let t0 = Instant::now();
    for _ in 0..200 {
        let kt = kc.permute((1, 2, 0))?;
        let s = q.matmul(&kt)?;
        std::hint::black_box(&s);
    }
    println!("matmul permuted-KV [H,1,dh]x[H,dh,500] x200: {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
    let kc_t = kc.permute((1, 2, 0))?.contiguous()?;
    let t0 = Instant::now();
    for _ in 0..200 {
        let s = q.matmul(&kc_t)?;
        std::hint::black_box(&s);
    }
    println!("matmul contiguous-KV x200: {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);

    let x512 = Tensor::from_vec(vec![0f32; 512], (1, 512), &dev)?;
    let lw = Tensor::from_vec(vec![1f32; 512], (512,), &dev)?;
    let t0 = Instant::now();
    for _ in 0..500 {
        let y = crane_core::models::neutts_mini::backbone::layernorm(&x512, &lw, &lw, 1e-5)?;
        std::hint::black_box(&y);
    }
    println!("layernorm [1,512] x500: {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);

    let table = Tensor::from_vec(vec![0f32; 4096 * 32], (4096, 32), &dev)?;
    let pos = Tensor::from_vec(vec![7u32], (1,), &dev)?;
    let t0 = Instant::now();
    for _ in 0..500 {
        let y = table.index_select(&pos, 0)?;
        std::hint::black_box(&y);
    }
    println!("index_select x500: {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);

    let _ = DType::F32;
    let _ = vcache;
    poolbench::run();
    Ok(())
}
// appended by dev session: pool + fused-attn micro-benchmarks
#[allow(dead_code)]
mod poolbench {
    use std::time::Instant;
    use crane_core::models::neutts_mini::pool::{self, Job};

    struct TrivJob;
    impl Job for TrivJob {
        fn run(&self, s: usize, e: usize) {
            std::hint::black_box((s, e));
        }
    }

    pub fn run() {
        // dispatch overhead: 8 items / chunk 1 (decode attn shape)
        for &(items, chunk, iters) in &[(8usize, 1usize, 2000usize), (384, 16, 500), (8, 8, 2000)] {
            let t0 = Instant::now();
            for _ in 0..iters {
                pool::pool().run(items, chunk, &TrivJob);
            }
            println!(
                "pool dispatch items={items} chunk={chunk}: {:.2} us/call",
                t0.elapsed().as_secs_f64() * 1e6 / iters as f64
            );
        }
        println!("pool threads: {}", pool::pool().threads());
    }
}
