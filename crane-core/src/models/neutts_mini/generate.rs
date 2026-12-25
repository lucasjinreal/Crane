// SPDX-License-Identifier: MIT

//! Prompt construction and the generation loop (`minitts::Generator::run`),
//! ported from `vendor/neutts/runtime/src/runtime/models/minitts/minitts.cpp`.
//!
//! Per output frame the loop:
//! 1. guides `zg = zc + voice·(zc − zv)` (the c branch sees the voice stream,
//!    the v branch doesn't — a CFG-style voice steer),
//! 2. draws noise `x0 = ε·√temp`,
//! 3. gets event logits `lg = ev·zg + ev_b`,
//! 4. asks the [`Grammar`] what's allowed / forced at this frame,
//! 5. samples via the exponential race ([`crate::models::neutts_mini::grammar::draw`]),
//! 6. for a FRAME class, denoises `x0` through the FlowHead into the latent,
//! 7. appends the element to both branches (KV-cached) and reads new `zc`/`zv`.
//!
//! Forced events (e.g. the START that ends a pause, or the final EOS) are
//! merged two-per-forward when the grammar forces them back-to-back.

use std::sync::Arc;

use anyhow::{Result, bail};
use candle_core::Tensor;

use super::backbone::{
    decode_step_exec, forward_pair, forward_pair_exec, stages_print, stages_reset, Branch, EOS, FRAME, FRAME_IN,
    BOS_IN, START0, END0, DUR0, NE, F, RES,
};
use super::exec::ExecWs;

/// `CRANE_NEUTTS_EXEC=1` routes decode steps through the ggml-style workspace
/// executor (bit-identical kernels; default off until verified in prod).
static EXEC_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
use super::grammar::{Grammar, Phase, draw};
use super::mt19937::Draws;
use super::voice::{Voice, is_nonspeech, pause_stand_in, quote_map, whitespace_units};

/// One element fed to a branch: an event id, or [`FRAME_IN`] carrying its
/// `xdim`-d latent (unrounded — rounding happens inside [`Branch::forward`]).
#[derive(Clone)]
struct Elem {
    id: i32,
    x: Option<Vec<f32>>,
}

fn build_seg(elems: &[Elem], xdim: usize) -> (Vec<i32>, Vec<f32>) {
    let n = elems.len();
    let ids: Vec<i32> = elems.iter().map(|e| e.id).collect();
    let mut frames = vec![0f32; n * xdim];
    for (i, e) in elems.iter().enumerate() {
        if let Some(x) = &e.x {
            frames[i * xdim..(i + 1) * xdim].copy_from_slice(x);
        }
    }
    (ids, frames)
}

pub struct Prompt {
    pub iso: String,
    pub prefix: Vec<i32>,
    pub text: Vec<i32>,
    pub voice_text: usize,
    pub units: Vec<String>,
    pub n_units: usize,
    pub max_frames: usize,
    pub typical_frames: f64,
}

/// `minitts::text_ids`: a [`text_unit`] head per speech unit, then each unit's
/// SPM ids (+1).
pub fn text_ids(bb: &super::backbone::Backbone, units: &[String]) -> Vec<i32> {
    let heads: Vec<usize> = {
        let mut speech = Vec::new();
        for (i, u) in units.iter().enumerate() {
            if !is_nonspeech(u) {
                speech.push(i);
            }
        }
        if speech.is_empty() {
            Vec::new()
        } else {
            let mut s = speech;
            s[0] = 0;
            s
        }
    };
    let mut out = Vec::new();
    let mut h = 0usize;
    for (i, u) in units.iter().enumerate() {
        if h < heads.len() && heads[h] == i {
            out.push(bb.hp.text_unit);
            h += 1;
        }
        let enc = if bb.spm.hangul_pua() {
            bb.spm.encode(&super::tokenizer::hangul_to_pua(u))
        } else {
            bb.spm.encode(u)
        };
        for p in enc {
            out.push(1 + p);
        }
    }
    out
}

/// `minitts::limit_tokens`: the qwen-BPE length of the chat-wrapped text
/// minus the wrapper's own 8 tokens.
fn limit_tokens(bb: &super::backbone::Backbone, norm: &str) -> i64 {
    let s = format!("<|im_start|>assistant\n{norm}<|im_end|>\n<|im_start|>assistant\n");
    let ids = bb.qwen.tokenize(&s, true);
    std::cmp::max(0i64, ids.len() as i64 - 8)
}

fn frame_limit(bb: &super::backbone::Backbone, li: usize, n: i64) -> usize {
    // The reference's text-adaptive cap: 3× the typical frame count + 50,
    // under the 30 s hard cap. The port multiplies that by 2 (`CRANE_NEUTTS_
    // FRAME_MULT` overrides): quantization-level numeric differences vs the
    // reference engine shift the sampled trajectory, which can pace slower —
    // at the reference-tuned cap a drifted trajectory truncates mid-sentence,
    // while ×2 lets it reach EOS in every language tested. The 30 s hard cap
    // still bounds the worst case.
    let mult: f64 = std::env::var("CRANE_NEUTTS_FRAME_MULT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3.0);
    let f = 3.0 * mult * bb.settings.r50[li] * n as f64;
    std::cmp::min(f.ceil() as usize + 50, bb.settings.max_frames_cap)
}

/// `minitts::make_prompt`.
pub fn make_prompt(
    bb: &super::backbone::Backbone,
    iso: &str,
    voice_units: &[String],
    target_norm: &str,
    target_units: &[String],
) -> Result<Prompt> {
    let li = bb.lang_index(iso);
    if li < 0 {
        bail!("language {iso} isn't one of the model's");
    }
    let li = li as usize;
    let mut p = Prompt {
        iso: iso.to_string(),
        prefix: vec![bb.hp.lang0 + li as i32, bb.hp.timestamps],
        text: Vec::new(),
        voice_text: 0,
        units: target_units.to_vec(),
        n_units: 0,
        max_frames: 0,
        typical_frames: 0.0,
    };
    let mut all: Vec<String> = voice_units.to_vec();
    if iso == "ja" && !all.is_empty() {
        let last = all.last().unwrap();
        let ends = last.ends_with('\u{3002}') || last.ends_with('\u{FF01}') || last.ends_with('\u{FF1F}');
        if !ends {
            all.push("\u{3002}".to_string());
        }
    }
    let nvu = all.len();
    all.extend_from_slice(target_units);
    p.text = text_ids(bb, &all);

    let vt = text_ids(bb, &all[..nvu]);
    if !vt.is_empty() && vt.len() < p.text.len() && p.text[..vt.len()] == vt[..] {
        p.voice_text = vt.len();
    }
    for u in target_units {
        if !is_nonspeech(u) {
            p.n_units += 1;
        }
    }
    let norm: String = if iso == "ja" {
        target_units.concat()
    } else {
        target_norm.to_string()
    };
    let n = limit_tokens(bb, &norm);
    p.max_frames = frame_limit(bb, li, n);
    p.typical_frames = bb.settings.r50[li] * n as f64;
    Ok(p)
}

/// `minitts::parse_stream`: recover (start, end) seconds per unit and report
/// grammar violations.
pub fn parse_stream(
    stream: &[i32],
) -> (Vec<(f64, f64)>, Vec<String>) {
    let mut units: Vec<(f64, f64)> = Vec::new();
    let mut viol: Vec<String> = Vec::new();
    let mut j = 0i32;
    let mut pending = false;
    let mut open = false;
    let mut after_end = false;
    let mut pend_t = 0.0f64;
    let mut open_t = 0.0f64;
    let mut open_d = 0i32;
    let mut durs: Vec<i32> = Vec::new();
    let mut gaps: Vec<i32> = Vec::new();
    let time = |frames: i32, o: i32| frames as f64 * F + o as f64 * RES;
    for &c in stream {
        let gap_slot = after_end;
        after_end = false;
        if c == -1 {
            j += 1;
            if pending {
                viol.push("START without DUR".into());
                pending = false;
            }
            continue;
        }
        if c >= START0 && c < END0 {
            if open {
                viol.push("START inside a unit".into());
            }
            pending = true;
            pend_t = time(j, c - START0);
            open = false;
        } else if gap_slot && c >= DUR0 && c < NE as i32 {
            if let Some(last) = gaps.last_mut() {
                *last = c - DUR0;
            }
        } else if c >= DUR0 && c < NE as i32 {
            if !pending {
                viol.push("DUR outside a START".into());
                continue;
            }
            open = true;
            open_t = pend_t;
            open_d = c - DUR0;
            pending = false;
        } else if c >= END0 && c < DUR0 {
            if !open {
                viol.push("END outside a unit".into());
                continue;
            }
            units.push((open_t, time(j, c - END0)));
            durs.push(open_d);
            open = false;
            gaps.push(0);
            after_end = true;
        }
    }
    if open || pending {
        viol.push("unit left open".into());
    }
    for i in 0..units.len() {
        if ((units[i].1 - units[i].0) - durs[i] as f64 * RES).abs() > 1e-6 {
            viol.push("stated DUR differs from END".into());
        }
    }
    for i in 0..units.len().saturating_sub(1) {
        if (units[i + 1].0 - (units[i].1 + gaps[i] as f64 * RES)).abs() > 1e-6 {
            viol.push("START differs from stated pause".into());
        }
    }
    if !units.is_empty() && (j as f64 * F - (units.last().unwrap().1 + *gaps.last().unwrap() as f64 * RES)).abs() > 1e-6 {
        viol.push("trailing silence differs from stated pause".into());
    }
    (units, viol)
}

/// `minitts::first_unit_start`: when the first spoken unit starts (seconds),
/// or -1 if not yet determined from `stream`.
pub fn first_unit_start(stream: &[i32], max_frames: usize) -> f64 {
    let time = |frames: i32, o: i32| frames as f64 * F + o as f64 * RES;
    let slot = |t: f64, frames: i32| -> bool {
        let j0 = frames as f64 * F;
        let o = ((t - j0) / RES).round_ties_even() as i32;
        (0..4).contains(&o) && (t - (j0 + o as f64 * RES)).abs() < 1e-6
    };
    let mut j = 0i32;
    let mut i = 0usize;
    while i < stream.len() && !(stream[i] >= START0 && stream[i] < END0) {
        if stream[i] == -1 {
            j += 1;
        }
        i += 1;
    }
    if i + 1 >= stream.len() {
        return -1.0;
    }
    let d = stream[i + 1];
    if d < DUR0 || d >= NE as i32 {
        return -1.0;
    }
    let start = time(j, stream[i] - START0);
    let mut n = j;
    for k in i + 2..stream.len() {
        if stream[k] >= END0 && stream[k] < DUR0 {
            return start;
        }
        if stream[k] != -1 {
            return -1.0;
        }
        n += 1;
    }
    let end = start + (d - DUR0) as f64 * RES;
    for e in n..max_frames as i32 {
        if slot(end, e) {
            return if (stream.len() + (e - n) as usize + 1) <= 4 * max_frames {
                start
            } else {
                -1.0
            };
        }
    }
    -1.0
}

/// `minitts::lead_cut`: leading-silence trim point in samples.
pub fn lead_cut(trim: bool, first_start: f64, samples: usize, sr: usize) -> usize {
    if !trim || !(first_start > 0.0) {
        return 0;
    }
    let s = (first_start * 1e4).round_ties_even() / 1e4;
    std::cmp::min(samples, (s * sr as f64).round_ties_even() as usize)
}

pub struct GenResult {
    /// Output latents (`[n * xdim]`), pause stand-ins included.
    pub frames: Vec<f32>,
    pub stream: Vec<i32>,
    /// (unit text, start_s, end_s) per spoken unit.
    pub units: Vec<(String, f64, f64)>,
    pub violations: Vec<String>,
    pub pause_frames: usize,
    pub eos: bool,
    /// Frame cap the request was generated under.
    pub max_frames: usize,
}

pub struct Generator {
    bb: Arc<super::backbone::Backbone>,
}

impl Generator {
    pub fn new(bb: Arc<super::backbone::Backbone>) -> Self {
        Self { bb }
    }

    /// Run one request. `voice_transcript` is the stock voice's transcript
    /// (its units prefix the prompt). `listener`, if given, is called after
    /// every generated element with the audio latents and stream so far;
    /// returning `false` stops generation.
    pub fn run(
        &mut self,
        norm: &str,
        iso: &str,
        voice: &Voice,
        voice_transcript: &str,
        seed: u64,
        mut listener: Option<&mut dyn FnMut(&[f32], &[i32]) -> bool>,
    ) -> Result<GenResult> {
        let bb = &self.bb;
        let hp = &bb.hp;
        let st = &bb.settings;
        let device = &bb.device;
        let x_dim = hp.xdim;
        if st.text != 1.0 {
            bail!("text CFG (settings.text != 1.0) isn't supported in this port");
        }
        let voice_units = whitespace_units(&quote_map(voice_transcript));
        let target_units = whitespace_units(norm);
        let pr = make_prompt(bb, iso, &voice_units, norm, &target_units)?;
        if pr.n_units == 0 {
            bail!("the text has no speech units");
        }
        let mf = pr.max_frames;

        let mut rs = voice.stream.clone();
        let rx = bb.x_of_y(&voice.y, voice.frames)?;
        let timed = rs.iter().any(|&c| c >= 0);
        // Debug timing probe: CRANE_NEUTTS_VOICE0=1 drops the voice branch
        // entirely (changes numerics — never use for real output).
        let voice_w = if std::env::var_os("CRANE_NEUTTS_VOICE0").is_some() {
            0.0
        } else {
            st.voice
        };
        let use_v = voice_w != 0.0;

        // heads: prefix + text + BOS
        let mut head_c: Vec<Elem> = Vec::with_capacity(pr.prefix.len() + pr.text.len() + 1);
        for &id in &pr.prefix {
            head_c.push(Elem { id, x: None });
        }
        for &id in &pr.text {
            head_c.push(Elem { id, x: None });
        }
        head_c.push(Elem {
            id: BOS_IN,
            x: None,
        });
        let head_v = head_c.clone();

        let cap = head_c.len() + rs.len() + 4 * mf + 8;
        let na = bb.schedule.len();
        let mut c_branch = Branch::new(device, hp.d, hp.heads, cap, na)?;
        let mut v_branch = if use_v {
            Some(Branch::new(device, hp.d, hp.heads, cap, na)?)
        } else {
            None
        };
        c_branch.reset();
        if let Some(v) = &mut v_branch {
            v.reset();
        }

        let mut fi_c = 0usize;
        // The reference takes the LAST end event of the voice stream (its loop
        // has no break): ref_gap skips the trailing silence after the voice's
        // final word.
        let e = if st.ref_gap && timed {
            rs.iter().rposition(|&c| c >= END0 && c < DUR0)
        } else {
            None
        };
        let nv = e.map(|i| i + 1).unwrap_or(rs.len());

        let mut ec: Vec<Elem> = head_c.clone();
        stream_elems(&rs, 0, nv, &mut fi_c, &rx, x_dim, bb.hp.ev0, &mut ec);

        let exec_on = *EXEC_ON.get_or_init(|| {
            std::env::var("CRANE_NEUTTS_EXEC").map(|v| v != "0").unwrap_or(true)
        });
        let mut ws_prefill = ExecWs::new(256, bb.hp.d, bb.hp.ffn);
        let dump_pre1 = std::env::var_os("CRANE_NEUTTS_DUMP").is_some();
        let (ids, frames) = build_seg(&ec, x_dim);
        let (vids, vframes) = build_seg(&head_v, x_dim);
        let t_prof = std::time::Instant::now();
        let t_pair = std::time::Instant::now();
        // c- and v-branch prefill share one stacked pass over the weights —
        // or, with CRANE_NEUTTS_EXEC=1 (default) + CPU, through the
        // ggml-style workspace executor (same kernels, no per-op candle ops).
        let (z_first, z_v_first) = match v_branch.as_mut() {
            Some(v) if exec_on && matches!(bb.device, candle_core::Device::Cpu) => {
                // The v-branch prompt head (`head_v`) is exactly the prefix of
                // the c-branch prefill segment (`ec`). Compute the c branch
                // once and read `zv` from the head's last row, then copy the
                // shared prefix K/V into the v branch — the reference engine's
                // `share_prompt` optimization. Cuts the prefill batch from
                // m_c+m_v to m_c and skips the whole separate v pass.
                let share_n = vids.len();
                let prefix_ok = share_n > 0
                    && share_n <= ids.len()
                    && ids[..share_n] == vids[..]
                    && frames[..share_n * x_dim] == vframes[..share_n * x_dim];
                if prefix_ok {
                    match forward_pair_exec(
                        bb,
                        &mut c_branch,
                        None,
                        &ids,
                        &frames,
                        None,
                        None,
                        Some(share_n - 1),
                        &mut ws_prefill,
                    ) {
                        Ok((z0, _, z_shared)) => {
                            let zs = z_shared.expect("shared prefill readout");
                            v.share_prefix_from(&c_branch, share_n)?;
                            (z0, Some(zs))
                        }
                        Err(_) => {
                            let (z0, z1) = forward_pair(
                                bb,
                                &mut c_branch,
                                Some(v),
                                &ids,
                                &frames,
                                Some(&vids),
                                Some(&vframes),
                            )?;
                            (z0, z1)
                        }
                    }
                } else {
                    match forward_pair_exec(
                        bb,
                        &mut c_branch,
                        Some(v),
                        &ids,
                        &frames,
                        Some(&vids),
                        Some(&vframes),
                        None,
                        &mut ws_prefill,
                    ) {
                        Ok((z0, z1, _)) => (z0, z1),
                        Err(_) => forward_pair(
                            bb,
                            &mut c_branch,
                            Some(v),
                            &ids,
                            &frames,
                            Some(&vids),
                            Some(&vframes),
                        )?,
                    }
                }
            }
            Some(v) => forward_pair(
                bb,
                &mut c_branch,
                Some(v),
                &ids,
                &frames,
                Some(&vids),
                Some(&vframes),
            )?,
            None => (c_branch.forward(bb, &ids, &frames)?, None),
        };
        let pair_ms = t_pair.elapsed().as_secs_f64() * 1e3;
        let mut zc = z_first;
        if dump_pre1 {
            let zv0 = zc.flatten_all()?.to_vec1::<f32>()?;
            eprint!("DUMP rs SNAP zc_first:");
            for x in zv0.iter().take(8) {
                eprint!(" {x:.6}");
            }
            eprintln!();
        }
        let mut zv = z_v_first.unwrap_or_else(|| zc.clone());

        if dump_pre1 {
            eprint!("DUMP rs prefill1 zc:");
            for v in zc.flatten_all()?.to_vec1::<f32>()?[..8].iter() {
                eprint!(" {v:.6}");
            }
            eprintln!();
            eprint!("DUMP rs prefill1 zv:");
            for v in zv.flatten_all()?.to_vec1::<f32>()?[..8].iter() {
                eprint!(" {v:.6}");
            }
            eprintln!();
        }
        let pause_frame = pause_stand_in(x_dim);
        let mut gram = Grammar::new(pr.n_units, timed);
        let mut pause_frames = 0usize;
        let mut draws = Draws::new(seed);
        let mut gap_info: Option<(i32, f64, usize)> = None;
        let mut refit_ms = 0f64;
        let mut pause_ms = 0f64;

        if let Some(e) = e {
            // ---- reference-gap: skip the voice's trailing silence ----
            let zg = guide(&zc, &zv, voice_w)?;
            let lg_t = bb.event_logits(&zg)?;
            let lg = lg_t.flatten_all()?.to_vec1::<f32>()?;
            let nd = DUR_MAX_LEN;
            let mut l = vec![0.0f32; nd];
            let mut q = vec![0.0f32; nd];
            let et = st.event_temp.max(1e-4) as f32;
            for i in 0..nd {
                l[i] = lg[(DUR0 + i as i32) as usize] / et;
            }
            draws.refgap_q(&mut q);
            let all = vec![1u8; nd];
            let g = draw(&l, &all, &q);

            let end_s = fi_c as f64 * F + (rs[e] - END0) as f64 * RES;
            let p_end = end_s + g as f64 * RES;
            let kept = std::cmp::min(voice.frames, (p_end / F + 1e-6).floor() as usize);
            let until = ((p_end - kept as f64 * F) / RES).round_ties_even() * RES;
            // How many stand-in pause frames before the forced START?
            let mut pause = 0usize;
            if !pause_frame.is_empty() {
                let mut gr = Grammar::new(pr.n_units, timed);
                gr.phase = Phase::Pause;
                gr.until = until;
                let mut al = [0u8; NE];
                let mut n = 0i32;
                let mut c;
                loop {
                    c = gr.allowed(n, &mut al);
                    if c >= 0 || n + 1 >= mf as i32 {
                        break;
                    }
                    n += 1;
                }
                if c >= START0 && c < END0 && n >= 2 {
                    pause = (n - 1) as usize;
                }
            }
            // Re-feed the voice tail up to `kept`, then the gap event, then pauses.
            let tail: Vec<i32> = {
                let mut tail = vec![DUR0 + g as i32];
                for _ in fi_c..kept {
                    tail.push(-1);
                }
                tail
            };
            rs.truncate(e + 1);
            rs.extend_from_slice(&tail);
            let mut more: Vec<Elem> = Vec::new();
            stream_elems(&rs, e + 1, rs.len(), &mut fi_c, &rx, x_dim, bb.hp.ev0, &mut more);
            let mut pause_el: Vec<Elem> = Vec::new();
            if pause > 0 {
                for _ in 0..pause {
                    pause_el.push(Elem {
                        id: FRAME_IN,
                        x: Some(pause_frame.clone()),
                    });
                }
                more.extend_from_slice(&pause_el);
            }
            let (mids, mframes) = build_seg(&more, x_dim);
            let t_ref = std::time::Instant::now();
            zc = c_branch.forward(bb, &mids, &mframes)?;
            refit_ms = t_ref.elapsed().as_secs_f64() * 1e3;
            if use_v && !pause_el.is_empty() {
                let (pids, pframes) = build_seg(&pause_el, x_dim);
                let t_pau = std::time::Instant::now();
                zv = v_branch.as_mut().unwrap().forward(bb, &pids, &pframes)?;
                pause_ms = t_pau.elapsed().as_secs_f64() * 1e3;
            }
            gram.phase = Phase::Pause;
            gram.until = until;
            pause_frames = pause;
            gap_info = Some((g, until, kept));
        }

        // ---- main loop ----
        let dump = std::env::var_os("CRANE_NEUTTS_DUMP").is_some();
        if dump {
            eprintln!(
                "DUMP prompt: text={} n_units={} max_frames={} typical={:.3} voice_text={} fi_c={} e={}",
                pr.text.len(),
                pr.n_units,
                pr.max_frames,
                pr.typical_frames,
                pr.voice_text,
                fi_c,
                e.map(|v| v as i32).unwrap_or(-1)
            );
            eprint!("DUMP text ids:");
            for &id in pr.text.iter().take(200) {
                eprint!(" {id}");
            }
            eprintln!();
            dump_head("zc", &zc, 8);
            dump_head("zv", &zv, 8);
            eprint!("DUMP rx:");
            for x in rx.iter().take(8) {
                eprint!(" {x:.6}");
            }
            eprintln!();
            eprintln!("DUMP pause_frames={}", pause_frames);
            if let Some((g, until, kept)) = gap_info {
                eprintln!("DUMP gap: g={g} until={until:.4} kept={kept}");
            }
        }
        let prof = std::env::var_os("CRANE_NEUTTS_PROF").is_some();
        if prof {
            stages_print("prefill");
            stages_reset();
        }
        let prefill_ms = t_prof.elapsed().as_secs_f64() * 1e3;
        let mut ws = ExecWs::new(2, bb.hp.d, bb.hp.ffn);
        let mut step_ms = 0f64;
        let mut flow_ms = 0f64;
        let mut n_steps = 0usize;
        let sq = (st.temp.sqrt()) as f32;
        let mut eps = vec![0.0f32; x_dim];
        let mut x0 = vec![0.0f32; x_dim];
        let mut q = vec![0.0f32; NE];
        let mut al = [0u8; NE];
        let mut res_x: Vec<f32> = Vec::new();
        let mut res_stream: Vec<i32> = Vec::new();
        let mut nfr = 0i32;
        let mut eos = false;
        let mut dump_step = 0usize;

        for _ in 0..pause_frames {
            draws.eps(&mut eps);
            draws.q(&mut q);
            res_x.extend_from_slice(&pause_frame);
            res_stream.push(-1);
            nfr += 1;
        }

        loop {
            let zg = guide(&zc, &zv, voice_w)?;
            draws.eps(&mut eps);
            for i in 0..x_dim {
                x0[i] = eps[i] * sq;
            }
            let lg_t = bb.event_logits(&zg)?;
            let mut lg = lg_t.flatten_all()?.to_vec1::<f32>()?;
            if st.event_temp != 1.0 {
                let et = st.event_temp.max(1e-4) as f32;
                for v in lg.iter_mut() {
                    *v /= et;
                }
            }
            let mut c = gram.allowed(nfr, &mut al);
            let forced = c;
            if c < 0 {
                if st.dur_floor != 0 && gram.phase == Phase::Stress && gram.done == 0 {
                    for i in 0..st.dur_floor {
                        al[(DUR0 + i) as usize] = 0;
                    }
                }
                draws.q(&mut q);
                c = draw(&lg, &al, &q);
            }
            if dump && dump_step < 3 {
                dump_step += 1;
                eprintln!("DUMP step{dump_step}: nfr={nfr} forced={forced} c={c}");
                dump_head("  zg", &zg, 4);
                dump_head("  zc", &zc, 4);
                dump_head("  zv", &zv, 4);
                eprint!("  lg:");
                for x in lg.iter().take(8) {
                    eprint!(" {x:.6}");
                }
                eprintln!();
                eprint!("  x0:");
                for x in x0.iter().take(4) {
                    eprint!(" {x:.6}");
                }
                eprintln!();
            }
            if c == EOS {
                eos = true;
                break;
            }
            let mut alive = true;
            let mut els: Vec<Elem> = Vec::with_capacity(2);
            if c == FRAME {
                let x0_t = Tensor::from_slice(&x0, (1, x_dim), device)?;
                let tf = std::time::Instant::now();
                let x_t = bb.head.flow(&zg, &x0_t)?;
                flow_ms += tf.elapsed().as_secs_f64() * 1e3;
                if dump {
                    dump_head("  flow x", &x_t, 4);
                }
                let xv = x_t.flatten_all()?.to_vec1::<f32>()?;
                res_x.extend_from_slice(&xv);
                res_stream.push(-1);
                nfr += 1;
                if nfr >= mf as i32 {
                    alive = false;
                }
                els.push(Elem {
                    id: FRAME_IN,
                    x: Some(res_x[res_x.len() - x_dim..].to_vec()),
                });
            } else {
                res_stream.push(c);
                gram.advance(c, nfr);
                els.push(Elem {
                    id: bb.hp.ev0 + c,
                    x: None,
                });
            }
            if res_stream.len() > 4 * mf {
                alive = false;
            }

            // Merge back-to-back forced events (up to 2 per forward).
            let mut ne = 1usize;
            let mut eos2 = false;
            while ne < 2 && use_v {
                let nx = gram.allowed(nfr, &mut al);
                if nx < 0 {
                    break;
                }
                draws.eps(&mut eps);
                if nx == EOS {
                    eos2 = true;
                    break;
                }
                res_stream.push(nx);
                gram.advance(nx, nfr);
                if res_stream.len() > 4 * mf {
                    alive = false;
                    break;
                }
                els.push(Elem {
                    id: bb.hp.ev0 + nx,
                    x: None,
                });
                ne += 1;
            }
            if eos2 {
                eos = true;
                break;
            }
            if !alive {
                break;
            }

            if let Some(l) = listener.as_deref_mut() {
                if !l(&res_x, &res_stream) {
                    break;
                }
            }

            let (ids, frames) = build_seg(&els, x_dim);
            let tb = std::time::Instant::now();
            // Both branches advance through one stacked weight pass — or,
            // with CRANE_NEUTTS_EXEC=1, through the ggml-style workspace
            // executor (bit-identical kernels, no per-op candle overhead).
            match v_branch.as_mut() {
                Some(v) if exec_on && ids.len() == 1 && matches!(bb.device, candle_core::Device::Cpu) => {
                    let (z1, z2) = decode_step_exec(bb, &mut c_branch, v, &ids, &frames, &mut ws)?;
                    zc = z1;
                    zv = z2;
                }
                Some(v) => {
                    let (z1, z2) = forward_pair(
                        bb,
                        &mut c_branch,
                        Some(v),
                        &ids,
                        &frames,
                        Some(&ids),
                        Some(&frames),
                    )?;
                    zc = z1;
                    if let Some(z) = z2 {
                        zv = z;
                    }
                }
                None => {
                    zc = c_branch.forward(bb, &ids, &frames)?;
                }
            }
            step_ms += tb.elapsed().as_secs_f64() * 1e3;
            n_steps += 1;
        }
        if prof {
            stages_print("decode");
            eprintln!(
                "neutts_mini prof: prefill {prefill_ms:.1} ms (pair {pair_ms:.1}, refit {refit_ms:.1}, pause {pause_ms:.1}), {n_steps} steps, steps {step_ms:.1} ms ({:.2} ms/step), flow {flow_ms:.1} ms",
                step_ms / n_steps.max(1) as f64
            );
        }

        let (timed_units, mut violations) = parse_stream(&res_stream);
        if timed_units.len() != pr.n_units {
            violations.push("unit count".into());
        }
        let texts: Vec<String> = target_units
            .iter()
            .filter(|u| !is_nonspeech(u))
            .cloned()
            .collect();
        let units: Vec<(String, f64, f64)> = timed_units
            .into_iter()
            .enumerate()
            .map(|(i, (a, b))| {
                (
                    texts.get(i).cloned().unwrap_or_default(),
                    a,
                    b,
                )
            })
            .collect();
        if std::env::var_os("CRANE_NEUTTS_DUMP").is_some() {
            // Same shape as the C++ reference dump tool (MTTS_DUMP=1) so the
            // two can be diffed directly.
            eprint!("STREAM");
            for c in res_stream.iter() {
                eprint!(" {c}");
            }
            eprintln!();
            eprintln!("NFRAMES {}", res_x.len() / x_dim);
            for i in 0..6.min(res_x.len() / x_dim) {
                eprint!("X{i}");
                for j in 0..6 {
                    eprint!(" {:>9.6}", res_x[i * x_dim + j]);
                }
                eprintln!();
            }
            for u in units.iter() {
                eprintln!("UNIT {:.4} {:.4}", u.1, u.2);
            }
            for v in violations.iter() {
                eprintln!("VIOL {v}");
            }
        }
        Ok(GenResult {
            frames: res_x,
            stream: res_stream,
            units,
            violations,
            pause_frames,
            eos,
            max_frames: mf,
        })
    }
}

const DUR_MAX_LEN: usize = 101; // DUR0..DUR0+DUR_MAX

fn dump_head(name: &str, t: &Tensor, n: usize) {
    if let Ok(v) = t.flatten_all().and_then(|v| v.to_vec1::<f32>()) {
        eprint!("DUMP {name}:");
        for x in v.iter().take(n) {
            eprint!(" {x:.6}");
        }
        eprintln!();
    }
}

fn guide(zc: &Tensor, zv: &Tensor, voice: f64) -> Result<Tensor> {
    Ok(zc.broadcast_add(&((zc.broadcast_sub(zv)? * voice)?))?)
}

/// Append voice-stream elements (frame latents from `rx`, else events).
fn stream_elems(
    rs: &[i32],
    from: usize,
    to: usize,
    fi_c: &mut usize,
    rx: &[f32],
    x_dim: usize,
    ev0: i32,
    out: &mut Vec<Elem>,
) {
    for i in from..to {
        if rs[i] == -1 {
            out.push(Elem {
                id: FRAME_IN,
                x: Some(rx[*fi_c * x_dim..(*fi_c + 1) * x_dim].to_vec()),
            });
            *fi_c += 1;
        } else {
            out.push(Elem {
                id: ev0 + rs[i],
                x: None,
            });
        }
    }
}