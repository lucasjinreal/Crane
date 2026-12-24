// SPDX-License-Identifier: MIT

//! Text front-ends, v1.
//!
//! The reference engine runs a per-language normaliser before synthesis
//! (numbers/dates spelled out; Chinese → pinyin via `zh_g2p`; Japanese →
//! MeCab + OpenJTalk word readings). This port implements:
//!
//! * **Chinese** — a faithful port of the reference `zh_g2p` (jieba + HMM +
//!   pinyin dictionary), see [`super::zh_g2p`]. Number/date expansion of the
//!   full Chinese normaliser is not ported yet.
//! * **Japanese** — a character-level heuristic (one unit per CJK character,
//!   ASCII alphanumeric runs grouped, punctuation as own units). The
//!   reference's MeCab + OpenJTalk front-end (word segmentation + kana
//!   readings) is not ported; quality with kanji-heavy text is unverified.
//! * **everything else** — pass-through with the reference's quote mapping.
//!
//! The front-end is a plain function of (text, language, model dir); swap in
//! fuller front-ends here without touching the engine.

use std::path::Path;

use anyhow::Result;

use super::voice::quote_map;
use super::zh_g2p;

/// `base_language`: lower-case, cut at the first `-`/`_`.
pub fn base_language(language: &str) -> String {
    let mut out = String::new();
    for c in language.chars() {
        match c {
            '-' | '_' => break,
            _ => out.extend(c.to_lowercase()),
        }
    }
    out
}

/// Normalize `text` for `language` (the reference's `neutts_model::normalise`
/// minus the language-support checks).
pub fn normalize(text: &str, language: &str, model_dir: &Path) -> Result<String> {
    if text.is_empty() {
        anyhow::bail!("empty text");
    }
    if text.contains("<phoneme") {
        anyhow::bail!("typed pronunciations (<phoneme:...>) aren't supported: write the word as it sounds");
    }
    let iso = base_language(language);
    match iso.as_str() {
        "zh" => {
            let pre = zh_preprocess(text);
            zh_g2p::g2p(&pre, model_dir)
        }
        "ja" => Ok(ja_units_v1(text)),
        _ => Ok(quote_map(text)),
    }
}

/// The punctuation/symbol part of the reference `ChineseNormaliser::operator()`
/// (the number/abbreviation/acronym expanders are not ported yet): quote
/// folding, NFKC-lite fullwidth ASCII, fullwidth punctuation → ASCII, symbol
/// literals, dash → pause comma, slash → space, disallowed-character removal
/// and the sentence-final spacing rules.
fn zh_preprocess(text: &str) -> String {
    // NormaliseQuotes: curly quotes → straight.
    let mut t = quote_map(text);

    // RepeatedPunct: collapse runs of the same punctuation to one.
    t = collapse_repeated_punct(&t);

    // NFKC-lite: fullwidth ASCII → halfwidth.
    let mut out = String::with_capacity(t.len());
    for c in t.chars() {
        let u = c as u32;
        if (0xFF01..=0xFF5E).contains(&u) {
            out.push(char::from_u32(u - 0xFF01 + 0x21).unwrap());
        } else if u == 0x3000 {
            out.push(' ');
        } else {
            out.push(c);
        }
    }
    t = out;

    // Fullwidth punctuation → ASCII (、。！？：；…).
    for (from, to) in [("、", ","), ("。", "."), ("！", "!"), ("？", "?"), ("：", ":"), ("；", ";"), ("…", ".")] {
        t = t.replace(from, to);
    }

    // ExpandSymbols literals.
    for (from, to) in [
        ("×", "乘以"),
        ("÷", "除以"),
        ("<", "小于"),
        (">", "大于"),
        ("±", "正负"),
        ("π", "圆周率"),
        ("∞", "无穷"),
        ("©", "版权"),
        ("®", "注册商标"),
        ("™", "商标"),
        ("°", "度"),
        ("&", "和"),
        ("+", "加"),
        ("=", "等于"),
        (";", ","),
        (":", ","),
    ] {
        t = t.replace(from, to);
    }
    // Interpuncts and ellipses → comma; collapse comma runs.
    if let Ok(re) = fancy_regex::Regex::new(r"[·・‧•]") {
        t = re.replace_all(&t, ",").to_string();
    }
    if let Ok(re) = fancy_regex::Regex::new(r"\.{2,}") {
        t = re.replace_all(&t, ",").to_string();
    }
    if let Ok(re) = fancy_regex::Regex::new(r",(\s*,)+") {
        t = re.replace_all(&t, ",").to_string();
    }

    // Dashes → pause comma.
    if let Ok(re) = fancy_regex::Regex::new(r"\s+-+\s+|\s*[—–‒―]\s*") {
        t = re.replace_all(&t, ", ").to_string();
    }

    // Slashes/backslashes → space.
    if let Ok(re) = fancy_regex::Regex::new(r"[\\/]+") {
        t = re.replace_all(&t, " ").to_string();
    }

    // RemoveSymbols: keep CJK, CJK punctuation, ASCII alnum/space and ,.!?"'- only.
    let mut kept = String::with_capacity(t.len());
    for c in t.chars() {
        let u = c as u32;
        let ok = (0x4E00..=0x9FFF).contains(&u)
            || (0x3400..=0x4DBF).contains(&u)
            || (0x3000..=0x303F).contains(&u)
            || c.is_ascii_alphanumeric()
            || c.is_whitespace()
            || matches!(c, ',' | '.' | '!' | '?' | '\'' | '"' | '-');
        if ok {
            kept.push(c);
        }
    }
    t = kept;

    // Collapse double spaces and strip.
    if let Ok(re) = fancy_regex::Regex::new(r" {2,}") {
        t = re.replace_all(&t, " ").to_string();
    }
    t = t.trim().to_string();

    // ApplySentenceFinal (the portable rules): no space before a comma, one
    // space after it, drop redundant dots after terminals.
    if let Ok(re) = fancy_regex::Regex::new(r"([,])(?=[^\s\d,])") {
        t = re.replace_all(&t, "$1 ").to_string();
    }
    if let Ok(re) = fancy_regex::Regex::new(r"\s+([,])") {
        t = re.replace_all(&t, "$1").to_string();
    }
    if let Ok(re) = fancy_regex::Regex::new(r"([!?])\.(?!\d)") {
        t = re.replace_all(&t, "$1").to_string();
    }
    t
}

/// Collapse runs of identical punctuation characters.
fn collapse_repeated_punct(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev: Option<char> = None;
    let punct = |c: char| {
        matches!(
            c,
            '.' | '!' | '?' | ',' | ';' | ':' | '\'' | '"' | '。' | '！' | '？' | '，' | '；' | '：'
        )
    };
    for c in text.chars() {
        if punct(c) && prev == Some(c) {
            continue;
        }
        out.push(c);
        prev = Some(c);
    }
    out
}

/// Japanese v1: space-joined units — one per CJK character, ASCII
/// alphanumeric runs grouped, other (punctuation/symbol) characters on their
/// own. Whitespace is a separator, not a unit.
fn ja_units_v1(text: &str) -> String {
    let mut units: Vec<String> = Vec::new();
    let mut ascii_run = String::new();
    let flush = |ascii_run: &mut String, units: &mut Vec<String>| {
        if !ascii_run.is_empty() {
            units.push(std::mem::take(ascii_run));
        }
    };
    for ch in text.chars() {
        let ws = ch.is_whitespace()
            || matches!(ch, '\u{85}' | '\u{A0}' | '\u{1680}' | '\u{2028}' | '\u{2029}' | '\u{202F}' | '\u{205F}' | '\u{3000}');
        if ws {
            flush(&mut ascii_run, &mut units);
            continue;
        }
        if ch.is_ascii_alphanumeric() {
            ascii_run.push(ch);
            continue;
        }
        flush(&mut ascii_run, &mut units);
        units.push(ch.to_string());
    }
    flush(&mut ascii_run, &mut units);
    units.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ja_units_split() {
        let out = ja_units_v1("今日はいい天気です ABC 123。");
        assert!(out.contains('今'));
        assert!(out.contains("ABC"));
        assert!(out.contains("123"));
        // punctuation is its own unit
        assert!(out.split(' ').any(|u| u == "。"));
    }

    #[test]
    fn base_lang() {
        assert_eq!(base_language("en-GB"), "en");
        assert_eq!(base_language("ZH"), "zh");
    }
}