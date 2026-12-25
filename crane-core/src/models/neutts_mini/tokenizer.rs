// SPDX-License-Identifier: MIT
#![allow(dead_code)]

//! The two tokenizers embedded in the NeuTTS Mini backbone GGUF:
//!
//! * [`Spm`] — a SentencePiece *unigram* model (`minitts.spm.*`), used to
//!   encode text units into model token ids. Byte-level Viterbi over piece
//!   scores with an unk/byte-fallback path, reproduced from the reference
//!   `neurun::UnigramTokenizer`.
//! * [`Bpe`] — a GPT-2/Qwen2 byte-level BPE (`minitts.qwen.*`), used only for
//!   the frame-limit estimate (`limit_tokens`). Approximate by design: the
//!   reference splits with a collapsed-byte regex engine, here we run the same
//!   pattern through `fancy-regex` on the original text — differences are at
//!   most a token or two, which only nudges the (clamped) frame cap.

use std::collections::{BinaryHeap, HashMap};

use anyhow::{Context, Result, bail};
use candle_core::quantized::gguf_file::Value;

/// SentencePiece piece types (model.proto).
const T_NORMAL: i32 = 1;
const T_UNKNOWN: i32 = 2;
const T_CONTROL: i32 = 3;
const T_USER_DEFINED: i32 = 4;
const T_UNUSED: i32 = 5;
const T_BYTE: i32 = 6;

const UNK_PENALTY: f32 = 10.0;
const WS_MARK: &str = "\u{2581}"; // ▁

fn as_str(v: &Value) -> Result<&str> {
    match v {
        Value::String(s) => Ok(s),
        other => bail!("expected string, got {other:?}"),
    }
}

fn as_u32(v: &Value) -> Result<u32> {
    match v {
        Value::U32(x) => Ok(*x),
        Value::I32(x) => Ok(*x as u32),
        Value::U64(x) => Ok(*x as u32),
        other => bail!("expected u32, got {other:?}"),
    }
}

fn as_i32(v: &Value) -> Result<i32> {
    match v {
        Value::I32(x) => Ok(*x),
        Value::U32(x) => Ok(*x as i32),
        Value::I64(x) => Ok(*x as i32),
        Value::U64(x) => Ok(*x as i32),
        other => bail!("expected i32, got {other:?}"),
    }
}

fn as_f32(v: &Value) -> Result<f32> {
    match v {
        Value::F32(x) => Ok(*x),
        Value::F64(x) => Ok(*x as f32),
        other => bail!("expected f32, got {other:?}"),
    }
}

fn as_f64(v: &Value) -> Result<f64> {
    match v {
        Value::F64(x) => Ok(*x),
        Value::F32(x) => Ok(*x as f64),
        other => bail!("expected f64, got {other:?}"),
    }
}

fn as_bool(v: &Value) -> Result<bool> {
    match v {
        Value::Bool(b) => Ok(*b),
        Value::U32(x) => Ok(*x != 0),
        other => bail!("expected bool, got {other:?}"),
    }
}

/// Read a string array from GGUF metadata.
pub fn meta_str_array(md: &HashMap<String, Value>, key: &str) -> Result<Vec<String>> {
    match md.get(key) {
        Some(Value::Array(items)) => items.iter().map(as_str).map(|s| s.map(|s| s.to_string())).collect(),
        other => bail!("metadata {key}: expected string array, got {:?}", other.map(|v| v.value_type())),
    }
}

/// Read an f32 array from GGUF metadata.
pub fn meta_f32_array(md: &HashMap<String, Value>, key: &str) -> Result<Vec<f32>> {
    match md.get(key) {
        Some(Value::Array(items)) => items.iter().map(as_f32).collect(),
        _other => bail!("metadata {key}: expected f32 array"),
    }
}

/// Read an f64 array from GGUF metadata.
pub fn meta_f64_array(md: &HashMap<String, Value>, key: &str) -> Result<Vec<f64>> {
    match md.get(key) {
        Some(Value::Array(items)) => items.iter().map(as_f64).collect(),
        _other => bail!("metadata {key}: expected f64 array"),
    }
}

/// Read an i32 array from GGUF metadata.
pub fn meta_i32_array(md: &HashMap<String, Value>, key: &str) -> Result<Vec<i32>> {
    match md.get(key) {
        Some(Value::Array(items)) => items.iter().map(as_i32).collect(),
        _other => bail!("metadata {key}: expected i32 array"),
    }
}

/// SentencePiece unigram tokenizer (identity normalizer, escape-whitespaces).
#[derive(Clone)]
pub struct Spm {
    pieces: Vec<Vec<u8>>,
    scores: Vec<f32>,
    types: Vec<i32>,
    matchable: HashMap<Vec<u8>, i32>,
    byte_id: [i32; 256],
    max_len: usize,
    min_score: f32,
    max_score: f32,
    unk_id: i32,
    byte_fallback: bool,
    add_dummy_prefix: bool,
    remove_extra_ws: bool,
    escape_ws: bool,
    hangul_pua: bool,
}

/// UTF-8 length from the leading byte (the reference's `one_char_len`).
#[inline]
fn one_char_len(b: u8) -> usize {
    match b >> 4 {
        0..=11 => 1,
        12..=13 => 2,
        14 => 3,
        _ => 4,
    }
}

impl Spm {
    pub fn load(md: &HashMap<String, Value>, prefix: &str) -> Result<Self> {
        let norm = md
            .get(&format!("{prefix}normalizer"))
            .map(as_str)
            .transpose()?
            .unwrap_or("identity");
        if norm != "identity" {
            bail!("SentencePiece normaliser {norm} isn't supported (identity only)");
        }
        let pieces: Vec<Vec<u8>> = meta_str_array(md, &format!("{prefix}pieces"))?
            .into_iter()
            .map(|s| s.into_bytes())
            .collect();
        let scores = meta_f32_array(md, &format!("{prefix}scores"))?;
        let types = meta_i32_array(md, &format!("{prefix}types"))?;
        if scores.len() != pieces.len() || types.len() != pieces.len() {
            bail!("{prefix}pieces, scores and types differ in length");
        }
        let unk_id = match md.get(&format!("{prefix}unk_id")) {
            Some(v) => as_i32(v)?,
            None => 0,
        };
        let byte_fallback = md
            .get(&format!("{prefix}byte_fallback"))
            .map(as_bool)
            .transpose()?
            .unwrap_or(false);
        let add_dummy_prefix = md
            .get(&format!("{prefix}add_dummy_prefix"))
            .map(as_bool)
            .transpose()?
            .unwrap_or(false);
        let remove_extra_ws = md
            .get(&format!("{prefix}remove_extra_whitespaces"))
            .map(as_bool)
            .transpose()?
            .unwrap_or(false);
        let escape_ws = md
            .get(&format!("{prefix}escape_whitespaces"))
            .map(as_bool)
            .transpose()?
            .unwrap_or(true);
        let hangul_pua = md
            .get(&format!("{prefix}hangul_pua"))
            .map(as_bool)
            .transpose()?
            .unwrap_or(false);

        let mut min_score = f32::MAX;
        let mut max_score = f32::MIN;
        let mut matchable = HashMap::new();
        let mut max_len = 0usize;
        let mut byte_id = [-1i32; 256];
        for (i, piece) in pieces.iter().enumerate() {
            let t = types[i];
            if t == T_NORMAL {
                min_score = min_score.min(scores[i]);
                max_score = max_score.max(scores[i]);
            }
            if t == T_NORMAL || t == T_USER_DEFINED || t == T_UNUSED {
                matchable.insert(piece.clone(), i as i32);
                max_len = max_len.max(piece.len());
            } else if t == T_BYTE {
                let s = std::str::from_utf8(piece).unwrap_or("");
                if let Some(rest) = s.strip_prefix("<0x")
                    && let Some(hex) = rest.strip_suffix('>')
                    && hex.len() == 2
                    && let Ok(v) = u32::from_str_radix(hex, 16)
                    && v < 256
                {
                    byte_id[v as usize] = i as i32;
                }
            }
        }
        if byte_fallback && byte_id.iter().any(|&b| b < 0) {
            bail!("byte fallback without a piece for every byte");
        }
        Ok(Self {
            pieces,
            scores,
            types,
            matchable,
            byte_id,
            max_len,
            min_score,
            max_score,
            unk_id,
            byte_fallback,
            add_dummy_prefix,
            remove_extra_ws,
            escape_ws,
            hangul_pua,
        })
    }

    pub fn hangul_pua(&self) -> bool {
        self.hangul_pua
    }

    fn normalize(&self, text: &str) -> String {
        let bytes = text.as_bytes();
        let mut out: Vec<u8> = Vec::with_capacity(text.len());
        let is_ws = |c: u8| matches!(c, b' ' | b'\t' | b'\n' | b'\r');
        let (mut i, mut n) = (0usize, bytes.len());
        if self.remove_extra_ws {
            while i < n && is_ws(bytes[i]) {
                i += 1;
            }
            while n > i && is_ws(bytes[n - 1]) {
                n -= 1;
            }
        }
        if i == n {
            return String::new();
        }
        if self.add_dummy_prefix {
            out.extend_from_slice(if self.escape_ws { WS_MARK.as_bytes() } else { b" " });
        }
        let mut prev_ws = false;
        for &c in &bytes[i..n] {
            if c == b' ' {
                if self.remove_extra_ws && prev_ws {
                    continue;
                }
                if self.escape_ws {
                    out.extend_from_slice(WS_MARK.as_bytes());
                } else {
                    out.push(b' ');
                }
                prev_ws = true;
            } else {
                out.push(c);
                prev_ws = false;
            }
        }
        // SAFETY-free: normalize only maps spaces; the rest is the input, which
        // is valid UTF-8, so the result is too.
        String::from_utf8(out).expect("normalized text is valid UTF-8")
    }

    /// Debug accessor: piece bytes.
    #[doc(hidden)]
    pub fn piece_bytes(&self, id: usize) -> Vec<u8> { self.pieces[id].clone() }
    /// Debug accessor: piece score.
    #[doc(hidden)]
    pub fn score_of(&self, id: usize) -> f32 { self.scores[id] }
    /// Debug accessor: piece type.
    #[doc(hidden)]
    pub fn type_of(&self, id: usize) -> i32 { self.types[id] }

    /// Encode one string into piece ids (with `1 + id` applied by callers, as
    /// in the reference).
    pub fn encode(&self, text: &str) -> Vec<i32> {
        let s = self.normalize(text);
        let b = s.as_bytes();
        let n = b.len();
        let mut out = Vec::new();
        if n == 0 {
            return out;
        }
        #[derive(Clone, Copy)]
        struct Node {
            id: i32,
            score: f32,
            start: i64,
        }
        let unk_score = self.min_score - UNK_PENALTY;
        let mut best = vec![
            Node {
                id: -1,
                score: 0.0,
                start: -1
            };
            n + 1
        ];
        for start in 0..n {
            let here = best[start].score;
            let mblen = one_char_len(b[start]).min(n - start);
            let mut single = false;
            let max_len = self.max_len.min(n - start);
            for len in 1..=max_len {
                if let Some(&id) = self.matchable.get(&b[start..start + len]) {
                    if self.types[id as usize] == T_UNUSED {
                        continue;
                    }
                    let score = if self.types[id as usize] == T_USER_DEFINED {
                        len as f32 * self.max_score - 0.1
                    } else {
                        self.scores[id as usize]
                    };
                    let cand = score + here;
                    let t = &mut best[start + len];
                    if t.start == -1 || cand > t.score {
                        t.score = cand;
                        t.start = start as i64;
                        t.id = id;
                    }
                    if len == mblen {
                        single = true;
                    }
                }
            }
            if !single {
                let cand = unk_score + here;
                let t = &mut best[start + mblen];
                if t.start == -1 || cand > t.score {
                    t.score = cand;
                    t.start = start as i64;
                    t.id = self.unk_id;
                }
            }
        }
        let mut path: Vec<(usize, i32)> = Vec::new();
        let mut end = n;
        while end > 0 {
            let node = best[end];
            path.push((node.start as usize, node.id));
            end = node.start as usize;
        }
        path.reverse();
        for (k, &(a, id)) in path.iter().enumerate() {
            let bb = if k + 1 < path.len() { path[k + 1].0 } else { n };
            if id == self.unk_id && self.byte_fallback {
                for &byte in &b[a..bb] {
                    out.push(self.byte_id[byte as usize]);
                }
            } else {
                out.push(id);
            }
        }
        out
    }
}

/// Hangul syllables → the SPM's private-use area (the reference's
/// `hangul_to_pua`; an identity for non-Korean text).
pub fn hangul_to_pua(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        let k = ch as i32 - 0xAC00;
        if (0..11172).contains(&k) {
            out.push(char::from_u32(0xE000 + (k as u32) / (21 * 28)).unwrap());
            out.push(char::from_u32(0xE100 + (k as u32) / 28 % 21).unwrap());
            if k % 28 != 0 {
                out.push(char::from_u32(0xE200 + (k as u32) % 28).unwrap());
            }
        } else {
            out.push(ch);
        }
    }
    out
}

/// GPT-2 byte-level BPE with the Qwen2 pre-tokenizer regex, used for the
/// frame-limit estimate.
pub struct Bpe {
    id_to_text: Vec<String>,
    text_to_id: HashMap<String, i32>,
    token_type: Vec<i32>,
    ranks: HashMap<String, i32>,
    added: Vec<i32>,
    regex: fancy_regex::Regex,
}

const QWEN2_REGEX: &str = concat!(
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|",
    r#"[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#
);

impl Bpe {
    pub fn load(md: &HashMap<String, Value>, prefix: &str) -> Result<Self> {
        let model = md
            .get(&format!("{prefix}model"))
            .map(as_str)
            .transpose()?
            .unwrap_or("gpt2");
        if model != "gpt2" {
            bail!("tokenizer {model} isn't supported (gpt2 only)");
        }
        let pre = md
            .get(&format!("{prefix}pre"))
            .map(as_str)
            .transpose()?
            .unwrap_or("default");
        if pre != "qwen2" {
            bail!("pre-tokenizer {pre} isn't supported yet (qwen2 only)");
        }
        let id_to_text = meta_str_array(md, &format!("{prefix}tokens"))?;
        let token_type = if md.contains_key(&format!("{prefix}token_type")) {
            meta_i32_array(md, &format!("{prefix}token_type"))?
        } else {
            vec![T_NORMAL; id_to_text.len()]
        };
        if token_type.len() != id_to_text.len() {
            bail!("token_type size mismatch");
        }
        let mut text_to_id = HashMap::with_capacity(id_to_text.len());
        for (i, t) in id_to_text.iter().enumerate() {
            text_to_id.insert(t.clone(), i as i32);
        }
        let merges = meta_str_array(md, &format!("{prefix}merges"))?;
        let mut ranks = HashMap::with_capacity(merges.len());
        for (i, m) in merges.iter().enumerate() {
            ranks.insert(m.clone(), i as i32);
        }
        let mut added: Vec<i32> = (0..token_type.len() as i32)
            .filter(|&i| {
                matches!(token_type[i as usize], T_CONTROL | T_USER_DEFINED | T_UNKNOWN)
            })
            .collect();
        added.sort_by(|&a, &b| {
            let (la, lb) = (id_to_text[a as usize].len(), id_to_text[b as usize].len());
            lb.cmp(&la).then(a.cmp(&b))
        });
        let regex = fancy_regex::Regex::new(QWEN2_REGEX).context("qwen2 pre-tokenizer regex")?;
        Ok(Self {
            id_to_text,
            text_to_id,
            token_type,
            ranks,
            added,
            regex,
        })
    }

    fn token_id(&self, text: &str) -> i32 {
        self.text_to_id.get(text).copied().unwrap_or(-1)
    }

    fn rank(&self, left: &str, right: &str) -> i32 {
        self.ranks
            .get(&format!("{left} {right}"))
            .copied()
            .unwrap_or(-1)
    }

    /// Tokenize; `parse_special` extracts added (control/user-defined) tokens
    /// from the text.
    pub fn tokenize(&self, text: &str, parse_special: bool) -> Vec<i32> {
        struct Fragment {
            is_token: bool,
            id: i32,
            off: usize,
            len: usize,
        }
        let bytes = text.as_bytes();
        let mut frags = vec![Fragment {
            is_token: false,
            id: -1,
            off: 0,
            len: bytes.len(),
        }];
        for &id in &self.added {
            if !parse_special && matches!(self.token_type[id as usize], T_CONTROL | T_UNKNOWN) {
                continue;
            }
            let tok = self.id_to_text[id as usize].as_bytes();
            if tok.is_empty() || find_sub(bytes, tok).is_none() {
                continue;
            }
            let mut next = Vec::new();
            for f in frags {
                if f.is_token {
                    next.push(f);
                    continue;
                }
                let mut off = f.off;
                let end = f.off + f.len;
                loop {
                    let hay = &bytes[off..end];
                    match find_sub(hay, tok) {
                        Some(m) => {
                            if m > 0 {
                                next.push(Fragment {
                                    is_token: false,
                                    id: -1,
                                    off,
                                    len: m,
                                });
                            }
                            next.push(Fragment {
                                is_token: true,
                                id,
                                off: 0,
                                len: 0,
                            });
                            off += m + tok.len();
                        }
                        None => break,
                    }
                }
                if off < end {
                    next.push(Fragment {
                        is_token: false,
                        id: -1,
                        off,
                        len: end - off,
                    });
                }
            }
            frags = next;
        }
        let mut out = Vec::new();
        for f in &frags {
            if f.is_token {
                out.push(f.id);
            } else if f.len > 0 {
                self.bpe_fragment(&text[f.off..f.off + f.len], &mut out);
            }
        }
        out
    }

    fn bpe_fragment(&self, text: &str, out: &mut Vec<i32>) {
        let words = self.split_words(text);
        for word in &words {
            let encoded = byte_encode(word);
            let eb = encoded.as_bytes();
            // Symbols: UTF-8 chars of the byte-encoded word, as (offset, len).
            let mut sym: Vec<(usize, usize)> = Vec::new();
            let mut off = 0;
            while off < eb.len() {
                let len = utf8_len(eb[off]);
                sym.push((off, len));
                off += len;
            }
            #[derive(Clone)]
            struct Bigram {
                left: usize,
                right: usize,
                text: String,
                rank: i32,
            }
            impl PartialEq for Bigram {
                fn eq(&self, other: &Self) -> bool {
                    self.rank == other.rank && self.left == other.left
                }
            }
            impl Eq for Bigram {}
            // Pop order: lowest rank, then lowest left index.
            impl Ord for Bigram {
                fn cmp(&self, other: &Self) -> std::cmp::Ordering {
                    other
                        .rank
                        .cmp(&self.rank)
                        .then_with(|| other.left.cmp(&self.left))
                }
            }
            impl PartialOrd for Bigram {
                fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                    Some(self.cmp(other))
                }
            }
            let mut prev: Vec<i64> = vec![-1; sym.len()];
            let mut next: Vec<i64> = vec![-1; sym.len()];
            for i in 0..sym.len() {
                prev[i] = if i == 0 { -1 } else { i as i64 - 1 };
                next[i] = if i + 1 == sym.len() { -1 } else { i as i64 + 1 };
            }
            let mut dead = vec![false; sym.len()];
            let mut queue: BinaryHeap<Bigram> = BinaryHeap::new();
            let add_bigram = |queue: &mut BinaryHeap<Bigram>,
                              left: i64,
                              right: i64,
                              eb: &[u8],
                              sym: &[(usize, usize)],
                              dead: &[bool],
                              ranks: &HashMap<String, i32>| {
                if left < 0 || right < 0 {
                    return;
                }
                let (left, right) = (left as usize, right as usize);
                if dead[left] || dead[right] || sym[left].1 == 0 || sym[right].1 == 0 {
                    return;
                }
                let l = &eb[sym[left].0..sym[left].0 + sym[left].1];
                let r = &eb[sym[right].0..sym[right].0 + sym[right].1];
                let key = format!("{} {}", String::from_utf8_lossy(l), String::from_utf8_lossy(r));
                if let Some(&rk) = ranks.get(&key) {
                    queue.push(Bigram {
                        left,
                        right,
                        text: format!("{}{}", String::from_utf8_lossy(l), String::from_utf8_lossy(r)),
                        rank: rk,
                    });
                }
            };
            for i in 1..sym.len() {
                add_bigram(
                    &mut queue,
                    i as i64 - 1,
                    i as i64,
                    eb,
                    &sym,
                    &dead,
                    &self.ranks,
                );
            }
            while let Some(b) = queue.pop() {
                let (l, r) = (b.left, b.right);
                if dead[l] || dead[r] || sym[l].1 == 0 || sym[r].1 == 0 {
                    continue;
                }
                let lt = if dead[l] || sym[l].1 == 0 {
                    String::new()
                } else {
                    String::from_utf8_lossy(&eb[sym[l].0..sym[l].0 + sym[l].1]).into_owned()
                };
                let rt = if dead[r] || sym[r].1 == 0 {
                    String::new()
                } else {
                    String::from_utf8_lossy(&eb[sym[r].0..sym[r].0 + sym[r].1]).into_owned()
                };
                if format!("{lt}{rt}") != b.text {
                    continue;
                }
                sym[l].1 += sym[r].1;
                dead[r] = true;
                sym[r].1 = 0;
                next[l] = next[r];
                if next[r] >= 0 {
                    prev[next[r] as usize] = l as i64;
                }
                add_bigram(&mut queue, prev[l], l as i64, eb, &sym, &dead, &self.ranks);
                add_bigram(&mut queue, l as i64, next[l], eb, &sym, &dead, &self.ranks);
            }
            for i in 0..sym.len() {
                if dead[i] || sym[i].1 == 0 {
                    continue;
                }
                let s = &eb[sym[i].0..sym[i].0 + sym[i].1];
                let str = String::from_utf8_lossy(s).into_owned();
                let id = self.token_id(&str);
                if id >= 0 {
                    out.push(id);
                    continue;
                }
                for &c in s {
                    if c < 0x80 {
                        let one = (c as char).to_string();
                        if let Some(bid) = self.text_to_id.get(&one).copied() {
                            out.push(bid);
                        }
                    }
                }
            }
        }
    }

    /// Qwen2 pre-tokenizer split (see module docs for the approximation).
    fn split_words(&self, text: &str) -> Vec<String> {
        let mut words = Vec::new();
        let caps = self.regex.captures_iter(text);
        for m in caps {
            match m {
                Ok(m) => {
                    if let Some(m) = m.get(0)
                        && !m.as_str().is_empty()
                    {
                        words.push(m.as_str().to_string());
                    }
                }
                Err(_) => break,
            }
        }
        words
    }
}

fn find_sub(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.len() > hay.len() {
        return None;
    }
    (0..=(hay.len() - needle.len())).find(|&i| &hay[i..i + needle.len()] == needle)
}

fn utf8_len(b: u8) -> usize {
    one_char_len(b).max(1)
}

/// GPT-2's byte→unicode table.
fn byte_encode(word: &str) -> String {
    let mut table = [0u16; 256];
    let mut bs: Vec<u8> = (33u8..127)
        .chain(161u8..173)
        .chain(174u8..181)
        .chain(182u8..=255)
        .collect();
    let mut cs: Vec<u16> = bs.iter().map(|&b| b as u16).collect();
    let mut n = 0u16;
    for b in 0u16..256 {
        if !bs.contains(&(b as u8)) {
            bs.push(b as u8);
            cs.push(256 + n);
            n += 1;
        }
    }
    for (i, &b) in bs.iter().enumerate() {
        table[b as usize] = cs[i];
    }
    let mut out = String::with_capacity(word.len() * 2);
    for &b in word.as_bytes() {
        // SAFETY: table values are valid code points (see construction).
        out.push(char::from_u32(table[b as usize] as u32).unwrap());
    }
    out
}