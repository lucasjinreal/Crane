// SPDX-License-Identifier: MIT

//! Stock-voice loading (`.mtv` files) and the pause stand-in frame, ported
//! from `minitts::load_voice` / `minitts::pause_stand_in`.

use anyhow::{Result, bail};

use super::backbone::{DUR0, END0, NE, START0};

/// A voice: `frames` 512-d latent frames (`y`) plus its event `stream`
/// (-1 = frame, else an event class id).
pub struct Voice {
    pub frames: usize,
    /// `[frames * 512]`, row-major.
    pub y: Vec<f32>,
    pub stream: Vec<i32>,
}

impl Voice {
    /// Parse an MTV1 voice file.
    pub fn from_mtv(path: &std::path::Path) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        if bytes.len() < 16 || &bytes[0..4] != b"MTV1" {
            bail!("{}: not an MTV1 voice file", path.display());
        }
        let rd_u32 = |o: usize| -> u32 {
            u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap())
        };
        let p = rd_u32(4) as usize;
        let dim = rd_u32(8) as usize;
        let s = rd_u32(12) as usize;
        if dim != 512 {
            bail!("{}: unexpected voice dim {dim}", path.display());
        }
        if bytes.len() < 16 + (p * dim + s) * 4 {
            bail!("{}: damaged voice file (shorter than its header says)", path.display());
        }
        let mut y = vec![0f32; p * dim];
        for i in 0..y.len() {
            y[i] = f32::from_le_bytes(bytes[16 + i * 4..20 + i * 4].try_into().unwrap());
        }
        let mut stream = vec![0i32; s];
        for i in 0..s {
            stream[i] = i32::from_le_bytes(
                bytes[16 + p * dim * 4 + i * 4..20 + p * dim * 4 + i * 4].try_into().unwrap(),
            );
        }
        for &v in &y {
            if !v.is_finite() || v.abs() > 10000.0 {
                bail!("{}: damaged voice file (bad values)", path.display());
            }
        }
        let mut nf = 0usize;
        for &c in &stream {
            if c == -1 {
                nf += 1;
            } else if c < START0 || c >= NE as i32 {
                bail!("{}: bad event in the voice's stream", path.display());
            }
        }
        if nf != p {
            bail!("{}: the voice's stream doesn't have one -1 per frame", path.display());
        }
        Ok(Self {
            frames: p,
            y,
            stream,
        })
    }
}

/// `minitts::pause_stand_in`: the fixed 96-d "silence" frame fed to the
/// branches (and the output) for grammar-forced pause frames. Empty when the
/// model's xdim isn't 96.
pub fn pause_stand_in(xdim: usize) -> Vec<f32> {
    const N: usize = 96;
    const FRAME: [f32; N] = [
        0.6112762, 0.24949366, 0.1665063, 0.4025403, 0.5646205, -0.4149166, 0.10755532, -0.038453653,
        0.3853294, 0.1757354, -0.550444, 0.10692329, 0.10014097, -0.23271012, 0.26907453, 0.61406296,
        -0.047926623, 0.5332284, -1.126599, -0.2731144, 0.3273891, 0.3373711, -0.9643106, 0.1506864,
        -0.35352263, -0.20590968, 0.1990969, -0.52834076, -0.06728998, -0.39207283, 0.41507992, 0.03517689,
        0.04766832, 0.43705487, 0.25113392, -0.8302005, 0.20948689, -0.48914346, -0.18777925, 1.1601789,
        -0.03142424, -0.18367578, 0.29389355, 0.030138498, -0.1018864, 0.31021658, -0.19949816, -0.11135071,
        0.49549243, -0.27706102, -0.16384463, 0.38984975, -0.22244768, -0.5266474, 0.11486789, -0.15722695,
        -0.39986977, -0.36638632, -0.52667964, -0.26790655, 0.19017392, 0.4445065, -0.11385598, 0.12889928,
        -0.27398425, 0.35831022, -0.3820128, -0.547522, -1.0243864, 0.65310645, 0.12512888, 0.74695355,
        -0.06483613, 0.02257923, 0.020700276, -0.6066596, -0.25877777, -0.30546424, 0.29634687, -0.0680371,
        0.17914379, -0.10488617, 0.29672763, -0.3475399, 0.18124538, 0.005471935, -0.41592774, 0.028068697,
        0.11583642, 0.38030186, 0.21914835, -0.11258179, -0.015433341, -0.40923777, 0.5304573, 0.0395652,
    ];
    if xdim != N {
        return Vec::new();
    }
    FRAME.to_vec()
}

/// `minitts::quote_map`: curly quotes → straight.
pub fn quote_map(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '\u{2018}' | '\u{2019}' => out.push('\''),
            '\u{201C}' | '\u{201D}' => out.push('"'),
            _ => out.push(ch),
        }
    }
    out
}

/// `minitts::whitespace_units`: split on Unicode whitespace, keeping the
/// separators out. (Used for transcripts and, v1, as the unitization for
/// pass-through languages.)
pub fn whitespace_units(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        let ws = ch == ' '
            || ('\t'..='\u{1F}').contains(&ch)
            || ch == '\u{85}'
            || ch == '\u{A0}'
            || ch == '\u{1680}'
            || ('\u{2000}'..='\u{200A}').contains(&ch)
            || ch == '\u{2028}'
            || ch == '\u{2029}'
            || ch == '\u{202F}'
            || ch == '\u{205F}'
            || ch == '\u{3000}';
        if ws {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// `minitts::is_nonspeech`: a unit with no letter/number code point.
pub fn is_nonspeech(unit: &str) -> bool {
    !unit.chars().any(|c| c.is_alphabetic() || c.is_numeric())
}

/// Keep `DUR0`/`END0` imported for callers that parse streams.
#[allow(dead_code)]
const _EVENT_BOUNDS: (i32, i32) = (DUR0, END0);