//! Temporary micro-benchmark for the NeuTTS Mini port (dev tool).
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use crane_core::models::neutts_mini::{Backbone, Decoder, NeuTtsMini};
use crane_core::candle_core::{DType, Device, Tensor};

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
    Ok(())
}