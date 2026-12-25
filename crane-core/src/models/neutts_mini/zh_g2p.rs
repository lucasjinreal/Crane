// SPDX-License-Identifier: MIT
#![allow(dead_code)]

//! Chinese G2P: jieba segmentation (DAG + HMM) and pinyin lookup, ported from
//! `vendor/neutts/runtime/src/runtime/text/src/frontend/zh_g2p.cpp` and fed by
//! the same `zh_g2p.bin` data file (shipped with the model as
//! `neutts-data/zh_g2p.bin`).
//!
//! Output matches the reference front-end: space-separated tone-numbered
//! pinyin syllables, ASCII punctuation attached to the preceding token.

use std::path::Path;
use std::sync::OnceLock;

use anyhow::{Context, Result, bail, ensure};

const K_FLAG_JIEBA_HAN: u8 = 1;
const K_FLAG_FINALSEG_HAN: u8 = 2;
const K_FLAG_HANS: u8 = 4;
const K_FLAG_SPACE: u8 = 8;

const NO_SYL: u16 = 0xFFFF;
const NO_PHRASE: u32 = 0xFFFF_FFFF;

// HMM states: B, E, M, S.
const KB: u8 = 0;
const KE: u8 = 1;
const KM: u8 = 2;
const KS: u8 = 3;
const KPREV: [[u8; 2]; 4] = [[KE, KS], [KB, KM], [KM, KB], [KS, KE]];

struct Trie {
    first_child: Vec<u32>,
    label: Vec<u32>,
}

impl Trie {
    /// Children of `node` live in `label[first_child[node]..first_child[node+1]]`,
    /// holding edge characters sorted by code point; the child's node id is the
    /// *label index* where `c` was found (0 = no child).
    fn child(&self, node: u32, c: u32) -> u32 {
        let b = self.first_child[node as usize] as usize;
        let e = self.first_child[node as usize + 1] as usize;
        let slice = &self.label[b..e];
        match slice.binary_search(&c) {
            Ok(i) => (b + i) as u32,
            Err(_) => 0,
        }
    }
}

pub struct Data {
    w_unknown: f64,
    start: [f64; 4],
    trans: [[f64; 4]; 4],
    emit_lo: u32,
    emit_hi: u32,
    emit: Vec<f64>,

    bmp_flags: Vec<u8>,
    astral_hans: Vec<u32>,

    syl_off: Vec<u32>,
    syl_bytes: Vec<u8>,

    char_bmp: Vec<u16>,
    char_astral_cp: Vec<u32>,
    char_astral_syl: Vec<u16>,

    jieba: Trie,
    jieba_widx: Vec<u16>,
    jieba_weights: Vec<f64>,

    phrase: Trie,
    phrase_syl_start: Vec<u32>,
    phrase_syls: Vec<u16>,
}

fn load_u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn load_u64(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

fn rotl(x: u64, r: u32) -> u64 {
    (x << r) | (x >> (64 - r))
}

/// The reference's 4-lane FNV-1a checksum.
fn checksum(p: &[u8]) -> u64 {
    const PRIME: u64 = 0x100_0000_01B3;
    const OFFSET: u64 = 0xCBF2_9CE4_8422_2325;
    let words = p.len() / 8;
    let mut l = [OFFSET ^ 0, OFFSET ^ 1, OFFSET ^ 2, OFFSET ^ 3];
    let mut i = 0;
    while i + 4 <= words {
        for k in 0..4 {
            l[k] = (l[k] ^ load_u64(p, 8 * i + 8 * k)).wrapping_mul(PRIME);
        }
        i += 4;
    }
    while i < words {
        l[i & 3] = (l[i & 3] ^ load_u64(p, 8 * i)).wrapping_mul(PRIME);
        i += 1;
    }
    l[0] ^ rotl(l[1], 16) ^ rotl(l[2], 32) ^ rotl(l[3], 48)
}

fn read_f64s(b: &[u8], off: usize, count: usize) -> Vec<f64> {
    (0..count)
        .map(|i| f64::from_le_bytes(b[off + i * 8..off + i * 8 + 8].try_into().unwrap()))
        .collect()
}
fn read_u32s(b: &[u8], off: usize, count: usize) -> Vec<u32> {
    (0..count)
        .map(|i| load_u32(b, off + i * 4))
        .collect()
}
fn read_u16s(b: &[u8], off: usize, count: usize) -> Vec<u16> {
    (0..count)
        .map(|i| u16::from_le_bytes(b[off + i * 2..off + i * 2 + 2].try_into().unwrap()))
        .collect()
}

fn parse(bytes: &[u8]) -> Result<Data> {
    const K_HEADER_SIZE: usize = 40;
    const NUM_SECTIONS: u32 = 19;
    if bytes.len() < K_HEADER_SIZE || &bytes[0..8] != b"ZHG2PDAT" {
        bail!("not a zh_g2p data file (bad magic)");
    }
    if load_u32(bytes, 8) != 1 {
        bail!("unsupported zh_g2p format version");
    }
    let nsec = load_u32(bytes, 12) as usize;
    if load_u64(bytes, 16) != bytes.len() as u64 {
        bail!("zh_g2p.bin truncated or padded");
    }
    if nsec != NUM_SECTIONS as usize {
        bail!("unexpected section count");
    }
    if bytes.len() % 8 != 0 || K_HEADER_SIZE + 24 * nsec > bytes.len() {
        bail!("malformed zh_g2p.bin");
    }
    if checksum(&bytes[K_HEADER_SIZE..]) != load_u64(bytes, 24) {
        bail!("zh_g2p.bin corrupt (checksum mismatch)");
    }
    // Section table: id, esize, off, count (24 bytes each).
    let want_esize = [0u32, 1, 8, 4, 1, 4, 4, 1, 2, 4, 2, 4, 4, 2, 8, 4, 4, 4, 2, 8];
    let mut secs: Vec<Option<(usize, usize)>> = vec![None; NUM_SECTIONS as usize + 1];
    for i in 0..nsec {
        let e = K_HEADER_SIZE + 24 * i;
        let id = load_u32(bytes, e) as usize;
        let esize = load_u32(bytes, e + 4) as usize;
        let off = load_u64(bytes, e + 8) as usize;
        let count = load_u64(bytes, e + 16) as usize;
        if id == 0 || id > NUM_SECTIONS as usize || secs[id].is_some() || esize != want_esize[id] as usize {
            bail!("malformed section table");
        }
        if off % 8 != 0 || off > bytes.len() || count > (bytes.len() - off) / esize.max(1) {
            bail!("malformed section table (section {id})");
        }
        secs[id] = Some((off, count));
    }
    let sec = |id: usize| -> Result<(usize, usize)> {
        secs[id].with_context(|| format!("missing section {id}"))
    };

    // 1: f64 constants (23)
    let (off, count) = sec(2)?;
    ensure!(count == 23, "f64 constants");
    let f64s = read_f64s(bytes, off, 23);
    // 2: u32 constants
    let (off, count) = sec(3)?;
    ensure!(count == 2, "u32 constants");
    let emit_lo = load_u32(bytes, off);
    let emit_hi = load_u32(bytes, off + 4);
    ensure!(emit_lo <= emit_hi && emit_hi < 0x10000, "emit range");
    // 19: HMM emit table
    let (off, count) = sec(19)?;
    ensure!(
        count == (emit_hi - emit_lo + 1) as usize * 4,
        "HMM emit table size"
    );
    let emit = read_f64s(bytes, off, count);
    // 4: bmp flags
    let (off, count) = sec(4)?;
    ensure!(count == 65536, "BMP flag table size");
    let bmp_flags = bytes[off..off + 65536].to_vec();
    for c in 0..0x10000u32 {
        ensure!(
            bmp_flags[c as usize] & K_FLAG_FINALSEG_HAN == 0
                || (c >= emit_lo && c <= emit_hi),
            "finalseg han char outside the HMM table"
        );
    }
    // 5: astral RE_HANS ranges
    let (off, count) = sec(5)?;
    ensure!(count % 2 == 0, "astral ranges");
    let astral_hans = read_u32s(bytes, off, count);
    // 6: syllable offsets, 7: syllable bytes
    let (off, count) = sec(6)?;
    ensure!(count >= 1 && (count - 1) < NO_SYL as usize, "syllable count");
    let syl_off = read_u32s(bytes, off, count);
    let nsyl = count - 1;
    let (off, count) = sec(7)?;
    let syl_bytes = bytes[off..off + count].to_vec();
    ensure!(syl_off[0] == 0 && syl_off[nsyl] as usize == count, "syllable offsets");
    // 8: per-char syllable ids (BMP)
    let (off, count) = sec(8)?;
    ensure!(count == 65536, "per-char table size");
    let char_bmp = read_u16s(bytes, off, count);
    // 9/10: astral per-char tables
    let (off, c1) = sec(9)?;
    let (off2, c2) = sec(10)?;
    ensure!(c1 == c2, "astral per-char tables");
    let char_astral_cp = read_u32s(bytes, off, c1);
    let char_astral_syl = read_u16s(bytes, off2, c2);
    // 11-14: jieba trie + weights
    let load_trie = |first: usize, label: usize| -> Result<Trie> {
        let (foff, fcount) = sec(first)?;
        let (loff, lcount) = sec(label)?;
        ensure!(lcount >= 1 && (lcount as u64) < NO_PHRASE as u64 && fcount == lcount + 1, "trie size");
        let first_child = read_u32s(bytes, foff, fcount);
        let label = read_u32s(bytes, loff, lcount);
        ensure!(first_child[0] == 1 && first_child[lcount] == lcount as u32, "trie root");
        Ok(Trie { first_child, label })
    };
    let jieba = load_trie(11, 12)?;
    let (off, count) = sec(13)?;
    ensure!(count == jieba.first_child.len() - 1, "jieba weight index size");
    let jieba_widx = read_u16s(bytes, off, count);
    let (off, count) = sec(14)?;
    let jieba_weights = read_f64s(bytes, off, count);
    // 15-18: phrase trie + syllables
    let phrase = load_trie(15, 16)?;
    let (off, count) = sec(17)?;
    ensure!(count == phrase.first_child.len() - 1, "phrase syllable start size");
    let phrase_syl_start = read_u32s(bytes, off, count);
    let (off, count) = sec(18)?;
    let phrase_syls = read_u16s(bytes, off, count);

    Ok(Data {
        w_unknown: f64s[1],
        start: [f64s[3], f64s[4], f64s[5], f64s[6]],
        trans: [
            [f64s[7], f64s[8], f64s[9], f64s[10]],
            [f64s[11], f64s[12], f64s[13], f64s[14]],
            [f64s[15], f64s[16], f64s[17], f64s[18]],
            [f64s[19], f64s[20], f64s[21], f64s[22]],
        ],
        emit_lo,
        emit_hi,
        emit,
        bmp_flags,
        astral_hans,
        syl_off,
        syl_bytes,
        char_bmp,
        char_astral_cp,
        char_astral_syl,
        jieba,
        jieba_widx,
        jieba_weights,
        phrase,
        phrase_syl_start,
        phrase_syls,
    })
}

impl Data {
    fn flags(&self, c: u32) -> u8 {
        if c < 0x10000 {
            self.bmp_flags[c as usize]
        } else {
            // Binary search the astral RE_HANS ranges.
            let mut lo = 0usize;
            let mut hi = self.astral_hans.len() / 2;
            while lo < hi {
                let mid = (lo + hi) / 2;
                if self.astral_hans[2 * mid] <= c {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            (lo > 0 && c <= self.astral_hans[2 * (lo - 1) + 1]) as u8 * K_FLAG_HANS
        }
    }

    fn char_syl(&self, c: u32) -> u16 {
        if c < 0x10000 {
            self.char_bmp[c as usize]
        } else {
            let e = self.char_astral_cp.len();
            match self.char_astral_cp.binary_search(&c) {
                Ok(i) => self.char_astral_syl[i],
                Err(_) => {
                    let _ = e;
                    NO_SYL
                }
            }
        }
    }

    fn syl(&self, id: u16) -> &str {
        let a = self.syl_off[id as usize] as usize;
        let b = self.syl_off[id as usize + 1] as usize;
        std::str::from_utf8(&self.syl_bytes[a..b]).unwrap_or_default()
    }

    fn emit(&self, state: u8, c: u32) -> f64 {
        self.emit[((c - self.emit_lo) * 4 + state as u32) as usize]
    }
}

static DATA: OnceLock<Result<Data>> = OnceLock::new();

/// Load (once) the `zh_g2p.bin` next to `data_dir` (or the model dir).
pub fn data(dir: &Path) -> Result<&'static Data> {
    let r = DATA.get_or_init(|| {
        let mut candidates = Vec::new();
        candidates.push(dir.join("neutts-data/zh_g2p.bin"));
        candidates.push(dir.join("zh_g2p.bin"));
        if let Ok(env) = std::env::var("NEUTTS_ZH_G2P") {
            candidates.insert(0, std::path::PathBuf::from(env));
        }
        for p in candidates {
            if p.is_file() {
                let bytes = std::fs::read(&p)
                    .with_context(|| format!("reading {}", p.display()))?;
                return parse(&bytes).with_context(|| format!("loading {}", p.display()));
            }
        }
        Err(anyhow::anyhow!(
            "zh_g2p.bin not found (looked in {} and {}); it ships with NeuTTS Mini 1 as neutts-data/zh_g2p.bin",
            dir.join("neutts-data").display(),
            dir.display()
        ))
    });
    match r {
        Ok(d) => Ok(d),
        Err(e) => Err(anyhow::anyhow!(e)),
    }
}

/// `zh::G2p`: han → space-separated tone-numbered pinyin; everything else
/// passes through with the reference's spacing rules.
pub fn g2p(text: &str, dir: &Path) -> Result<String> {
    let d = data(dir)?;
    let cps: Vec<u32> = text.chars().map(|c| c as u32).collect();
    let mut out = String::with_capacity(text.len() * 2);
    let eng = Engine { d, cps: &cps };
    eng.cut(cps.len(), |b, e| {
        eng.lazy_pinyin(b, e, &mut |dict_syl: Option<&str>, raw_b, raw_e| {
            match dict_syl {
                Some(syl) => {
                    if !out.is_empty() {
                        out.push(' ');
                    }
                    out.push_str(syl);
                }
                None => {
                    // JoinSink::Raw
                    let mut b = raw_b;
                    let mut e = raw_e;
                    while b < e && (d.flags(cps[b]) & K_FLAG_SPACE) != 0 {
                        b += 1;
                    }
                    while e > b && (d.flags(cps[e - 1]) & K_FLAG_SPACE) != 0 {
                        e -= 1;
                    }
                    if b == e {
                        return;
                    }
                    let c = cps[b];
                    const PUNCT: [u32; 6] = [
                        b',' as u32, b'.' as u32, b'!' as u32, b'?' as u32, b':' as u32, b';' as u32,
                    ];
                    let punct = e - b == 1 && PUNCT.contains(&c);
                    if !out.is_empty() && !punct {
                        out.push(' ');
                    }
                    for &cp in &cps[b..e] {
                        push_cp(cp, &mut out);
                    }
                }
            }
        });
    });
    Ok(out)
}

fn push_cp(c: u32, out: &mut String) {
    // SAFETY-free: valid code points (from chars()).
    out.push(char::from_u32(c).unwrap_or('\u{FFFD}'));
}

struct Engine<'a> {
    d: &'a Data,
    cps: &'a [u32],
}

impl<'a> Engine<'a> {
    /// `G2pEngine::Cut`: jieba-segment runs of han characters, pass the rest
    /// through per character.
    fn cut<Tok: FnMut(usize, usize)>(&self, n: usize, mut tok: Tok) {
        let mut i = 0;
        while i < n {
            let han = (self.d.flags(self.cps[i]) & K_FLAG_JIEBA_HAN) != 0;
            let mut j = i + 1;
            while j < n && ((self.d.flags(self.cps[j]) & K_FLAG_JIEBA_HAN) != 0) == han {
                j += 1;
            }
            if han {
                self.cut_dag(i, j, &mut tok);
            } else {
                let mut k = i;
                while k < j {
                    let w = if self.cps[k] == '\r' as u32 && k + 1 < j && self.cps[k + 1] == '\n' as u32 {
                        2
                    } else {
                        1
                    };
                    tok(k, k + w);
                    k += w;
                }
            }
            i = j;
        }
    }

    /// `G2pEngine::LazyPinyin`: pinyin-ize runs of simplified han.
    fn lazy_pinyin<Out>(&self, a: usize, b: usize, out: &mut Out)
    where
        Out: FnMut(Option<&str>, usize, usize),
    {
        let mut i = a;
        while i < b {
            let hans = (self.d.flags(self.cps[i]) & K_FLAG_HANS) != 0;
            let mut j = i + 1;
            while j < b && ((self.d.flags(self.cps[j]) & K_FLAG_HANS) != 0) == hans {
                j += 1;
            }
            if hans {
                self.mmseg(i, j, out);
            } else {
                out(None, i, j);
            }
            i = j;
        }
    }

    /// jieba DAG + maximum-weight path.
    fn cut_dag<Tok: FnMut(usize, usize)>(&self, a: usize, b: usize, tok: &mut Tok) {
        let n = b - a;
        let s = &self.cps[a..b];
        let mut ends: Vec<u32> = Vec::new();
        let mut ws: Vec<f64> = Vec::new();
        let mut off = vec![0u32; n + 1];
        for k in 0..n {
            off[k] = ends.len() as u32;
            let mut node = 0u32;
            for i in k..n {
                node = self.d.jieba.child(node, s[i]);
                if node == 0 {
                    break;
                }
                let wi = self.d.jieba_widx[node as usize];
                if wi != 0 {
                    ends.push(i as u32);
                    ws.push(self.d.jieba_weights[wi as usize]);
                }
            }
            if ends.len() == off[k] as usize {
                ends.push(k as u32);
                ws.push(self.d.w_unknown);
            }
        }
        off[n] = ends.len() as u32;

        let mut rp = vec![0.0f64; n + 1];
        let mut rx = vec![0u32; n + 1];
        let mut idx = n;
        while idx > 0 {
            idx -= 1;
            let mut best_p = 0.0f64;
            let mut best_x = 0u32;
            let mut first = true;
            for e in off[idx] as usize..off[idx + 1] as usize {
                let x = ends[e] as usize;
                let p = ws[e] + rp[x + 1];
                if first || p >= best_p {
                    best_p = p;
                    best_x = x as u32;
                    first = false;
                }
            }
            rp[idx] = best_p;
            rx[idx] = best_x;
        }

        let mut x = 0usize;
        let mut buf = usize::MAX;
        while x < n {
            let y = rx[x] as usize + 1;
            if y - x == 1 {
                if buf == usize::MAX {
                    buf = x;
                }
            } else {
                if buf != usize::MAX {
                    self.flush_buf(a + buf, a + x, tok);
                    buf = usize::MAX;
                }
                tok(a + x, a + y);
            }
            x = y;
        }
        if buf != usize::MAX {
            self.flush_buf(a + buf, a + n, tok);
        }
    }

    fn flush_buf<Tok: FnMut(usize, usize)>(&self, a: usize, b: usize, tok: &mut Tok) {
        if b - a == 1 {
            tok(a, b);
        } else if !self.freq_nonzero(a, b) {
            self.finalseg_cut(a, b, tok);
        } else {
            for k in a..b {
                tok(k, k + 1);
            }
        }
    }

    fn freq_nonzero(&self, a: usize, b: usize) -> bool {
        let mut node = 0u32;
        for k in a..b {
            node = self.d.jieba.child(node, self.cps[k]);
            if node == 0 {
                return false;
            }
        }
        self.d.jieba_widx[node as usize] != 0
    }

    /// Unknown-word HMM segmentation (B/E/M/S states).
    fn finalseg_cut<Tok: FnMut(usize, usize)>(&self, a: usize, b: usize, tok: &mut Tok) {
        let mut i = a;
        while i < b {
            let han = (self.d.flags(self.cps[i]) & K_FLAG_FINALSEG_HAN) != 0;
            let mut j = i + 1;
            while j < b && ((self.d.flags(self.cps[j]) & K_FLAG_FINALSEG_HAN) != 0) == han {
                j += 1;
            }
            if han {
                self.viterbi(i, j, tok);
            } else {
                self.re_skip(i, j, tok);
            }
            i = j;
        }
    }

    /// `ReSkip`: emit ASCII alnum runs (with decimals/percent attached) and
    /// the gaps between them.
    fn re_skip<Tok: FnMut(usize, usize)>(&self, a: usize, b: usize, tok: &mut Tok) {
        let alnum = |c: u32| matches!(c, 0x30..=0x39 | 0x61..=0x7A | 0x41..=0x5A);
        let digit = |c: u32| matches!(c, 0x30..=0x39);
        let mut piece = a;
        let mut p = a;
        while p < b {
            if !alnum(self.cps[p]) {
                p += 1;
                continue;
            }
            let mut m = p;
            while m < b && alnum(self.cps[m]) {
                m += 1;
            }
            if m + 1 < b && self.cps[m] == 0x2E && digit(self.cps[m + 1]) {
                m += 2;
                while m < b && digit(self.cps[m]) {
                    m += 1;
                }
            }
            if m < b && self.cps[m] == 0x25 {
                m += 1;
            }
            if piece < p {
                tok(piece, p);
            }
            tok(p, m);
            piece = m;
            p = m;
        }
        if piece < b {
            tok(piece, b);
        }
    }

    fn viterbi<Tok: FnMut(usize, usize)>(&self, a: usize, b: usize, tok: &mut Tok) {
        let n = b - a;
        let mut v = vec![[0.0f64; 4]; n];
        let mut back = vec![[0u8; 4]; n];
        for y in 0..4 {
            v[0][y] = self.d.start[y] + self.d.emit(y as u8, self.cps[a]);
        }
        for t in 1..n {
            let c = self.cps[a + t];
            for y in 0..4u8 {
                let em = self.d.emit(y, c);
                let (y0a, y0b) = (KPREV[y as usize][0], KPREV[y as usize][1]);
                let pa = v[t - 1][y0a as usize] + self.d.trans[y0a as usize][y as usize] + em;
                let pb = v[t - 1][y0b as usize] + self.d.trans[y0b as usize][y as usize] + em;
                let take_a = pa > pb || (pa == pb && y0a > y0b);
                v[t][y as usize] = if take_a { pa } else { pb };
                back[t][y as usize] = if take_a { y0a } else { y0b };
            }
        }
        let mut state = if v[n - 1][KE as usize] > v[n - 1][KS as usize] {
            KE
        } else {
            KS
        };
        let mut path = vec![0u8; n];
        let mut t = n;
        while t > 0 {
            t -= 1;
            path[t] = state;
            if t > 0 {
                state = back[t][state as usize];
            }
        }
        let mut begin = 0usize;
        let mut nexti = 0usize;
        for i in 0..n {
            match path[i] {
                KB => begin = i,
                KE => {
                    tok(a + begin, a + i + 1);
                    nexti = i + 1;
                }
                KS => {
                    tok(a + i, a + i + 1);
                    nexti = i + 1;
                }
                _ => {}
            }
        }
        if nexti < n {
            tok(a + nexti, b);
        }
    }

    /// Greedy longest-phrase pinyin lookup over a han run.
    fn mmseg<Out>(&self, a: usize, b: usize, out: &mut Out)
    where
        Out: FnMut(Option<&str>, usize, usize),
    {
        let mut pos = a;
        while pos < b {
            let mut node = 0u32;
            let mut last_node = 0u32;
            let mut last_len = 0usize;
            let mut missed = false;
            for k in pos..b {
                let next = self.d.phrase.child(node, self.cps[k]);
                if next == 0 {
                    if last_len != 0 {
                        self.phrase_out(last_node, last_len, out);
                        pos += last_len;
                    } else {
                        self.char_out(self.cps[pos], pos, out);
                        pos += 1;
                    }
                    missed = true;
                    break;
                }
                node = next;
                if self.d.phrase_syl_start[node as usize] != NO_PHRASE {
                    last_node = node;
                    last_len = k - pos + 1;
                }
            }
            if missed {
                continue;
            }
            if last_len != 0 {
                self.phrase_out(last_node, last_len, out);
                pos += last_len;
            } else {
                for k in pos..b {
                    self.char_out(self.cps[k], k, out);
                }
                pos = b;
            }
        }
    }

    fn phrase_out<Out>(&self, node: u32, len: usize, out: &mut Out)
    where
        Out: FnMut(Option<&str>, usize, usize),
    {
        let start = self.d.phrase_syl_start[node as usize];
        for i in 0..len {
            let id = self.d.phrase_syls[(start + i as u32) as usize];
            out(Some(self.d.syl(id)), usize::MAX, usize::MAX);
        }
    }

    fn char_out<Out>(&self, c: u32, at: usize, out: &mut Out)
    where
        Out: FnMut(Option<&str>, usize, usize),
    {
        let id = self.d.char_syl(c);
        if id != NO_SYL {
            out(Some(self.d.syl(id)), usize::MAX, usize::MAX);
        } else {
            out(None, at, at + 1);
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    fn model_dir() -> Option<std::path::PathBuf> {
        // cargo test runs from the crate root; checkpoints live one level up.
        for cand in [
            std::path::PathBuf::from("../../checkpoints/neutts-mini-1"),
            std::path::PathBuf::from("/home/lumos1/work/Crane/checkpoints/neutts-mini-1"),
        ] {
            if cand.join("neutts-data/zh_g2p.bin").is_file() {
                return Some(cand);
            }
        }
        None
    }

    #[test]
    fn parse_real_file() {
        let Some(dir) = model_dir() else {
            eprintln!("skip: no checkpoints/neutts-mini-1");
            return;
        };
        let bytes = std::fs::read(dir.join("neutts-data/zh_g2p.bin")).unwrap();
        let d = parse(&bytes).expect("zh_g2p.bin parse");
        assert!(d.syl_off.len() > 100);

        // Per-char syllable lookups (the trie fix regression guard: phrase
        // nodes must resolve to the right syllable strings).
        for (ch, want) in [('气', "qi4"), ('很', "hen3"), ('好', "hao3"), ('今', "jin1"), ('天', "tian1")] {
            let id = d.char_syl(ch as u32);
            assert_ne!(id, NO_SYL, "{ch} has no syllable");
            assert_eq!(d.syl(id), want, "char {ch}");
        }

        // Full sentences through the whole zh frontend (preprocess + g2p),
        // compared against the reference engine's output.
        let g = |t: &str| super::super::frontend::normalize(t, "zh", &dir).unwrap();
        assert_eq!(g("今天天气"), "jin1 tian1 tian1 qi4.");
        assert_eq!(g("天气很好"), "tian1 qi4 hen3 hao3.");
        assert_eq!(
            g("今天天气很好，我们去公园散步吧。明年我会来中国。"),
            "jin1 tian1 tian1 qi4 hen3 hao3, wo3 men qu4 gong1 yuan2 san4 bu4 ba. ming2 nian2 wo3 hui4 lai2 zhong1 guo2."
        );
    }
}
