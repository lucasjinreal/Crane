use ahash::AHashMap;
use anyhow::{Context, Result};
use candle_core::quantized::gguf_file::Content;
use ribo::utils::log;
use std::path::{Path, PathBuf};
use tokenizers::models::bpe::BPE;
use tokenizers::pre_tokenizers::PreTokenizerWrapper;
use tokenizers::pre_tokenizers::byte_level::ByteLevel as ByteLevelPreTokenizer;
use tokenizers::pre_tokenizers::sequence::Sequence as PreTokenizerSequence;
use tokenizers::pre_tokenizers::split::Split;
use tokenizers::{AddedToken, SplitDelimiterBehavior, Tokenizer};

/// Qwen's pre-tokenizer split pattern, as it appears in `HuggingFace`'s
/// `tokenizer.json` for every Qwen 2/2.5/3/3.5 checkpoint (and as llama.cpp's
/// `qwen2` pre-tokenizer implements it).
///
/// It differs from the GPT-2 default `ByteLevel` carries: one leading
/// non-letter, non-digit character attaches to the following run of letters,
/// and digits split one at a time. BPE merges cannot cross a pre-token
/// boundary, so the two produce different token sequences for paths,
/// identifiers and code (`/a_b` → `/a` + `_b` vs. `/` + `a` + `_` + `b`).
const QWEN_PRE_TOKENIZER_SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^
\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[
]*|\s*[
]+|\s+(?!\S)|\s+";

/// The `Sequence[Split, ByteLevel]` pre-tokenizer Qwen checkpoints ship.
/// `ByteLevel` here only maps bytes to its printable alphabet: the regex split
/// is done by the `Split` stage, so `use_regex` is off, and Qwen sets
/// `add_prefix_space: false`.
fn qwen_pre_tokenizer() -> Result<PreTokenizerWrapper> {
    let split = Split::new(
        tokenizers::pre_tokenizers::split::SplitPattern::Regex(
            QWEN_PRE_TOKENIZER_SPLIT.to_string(),
        ),
        SplitDelimiterBehavior::Isolated,
        false,
    )
    .map_err(anyhow::Error::msg)
    .context("failed to build Qwen pre-tokenizer regex")?;
    let byte_level = ByteLevelPreTokenizer::new(false, false, false);
    Ok(PreTokenizerWrapper::Sequence(PreTokenizerSequence::new(
        vec![split.into(), byte_level.into()],
    )))
}

/// Whether `tokenizer.ggml.pre` names a Qwen-family pre-tokenizer.
fn is_qwen_pre(pre: &str) -> bool {
    pre.starts_with("qwen")
}

#[derive(Debug, serde::Deserialize)]
struct TokenObj {
    content: String,
    #[serde(default)]
    lstrip: bool,
    #[serde(default)]
    rstrip: bool,
    #[serde(default)]
    normalized: bool,
    #[serde(default)]
    single_word: bool,
    #[serde(default)]
    special: bool,
}

#[derive(Debug, serde::Deserialize)]
#[serde(untagged)]
enum MaybeToken {
    Str(String),
    Obj(TokenObj),
}

#[derive(Debug, serde::Deserialize, Default)]
struct TokenizerConfigLike {
    #[serde(default)]
    added_tokens_decoder: std::collections::HashMap<String, TokenObj>,
    #[serde(default)]
    bos_token: Option<MaybeToken>,
    #[serde(default)]
    eos_token: Option<MaybeToken>,
    #[serde(default)]
    pad_token: Option<MaybeToken>,
    #[serde(default)]
    unk_token: Option<MaybeToken>,
}

fn as_added_token(tok: &TokenObj) -> AddedToken {
    AddedToken::from(tok.content.clone(), tok.special)
        .lstrip(tok.lstrip)
        .rstrip(tok.rstrip)
        .normalized(tok.normalized)
        .single_word(tok.single_word)
}

fn maybe_token_to_obj(tok: &MaybeToken) -> TokenObj {
    match tok {
        MaybeToken::Str(s) => TokenObj {
            content: s.clone(),
            lstrip: false,
            rstrip: false,
            normalized: true,
            single_word: false,
            special: true,
        },
        MaybeToken::Obj(o) => TokenObj {
            content: o.content.clone(),
            lstrip: o.lstrip,
            rstrip: o.rstrip,
            normalized: o.normalized,
            single_word: o.single_word,
            special: o.special,
        },
    }
}

fn load_hf_bpe_tokenizer(dir: &Path) -> Result<Tokenizer> {
    let vocab = dir.join("vocab.json");
    let merges = dir.join("merges.txt");
    if !vocab.exists() || !merges.exists() {
        anyhow::bail!(
            "No supported tokenizer files in {}. Need tokenizer.json or vocab.json + merges.txt",
            dir.display()
        );
    }

    let vocab_str = vocab
        .to_str()
        .ok_or_else(|| anyhow::anyhow!("Invalid UTF-8 path: {}", vocab.display()))?;
    let merges_str = merges
        .to_str()
        .ok_or_else(|| anyhow::anyhow!("Invalid UTF-8 path: {}", merges.display()))?;

    let mut bpe_builder = BPE::from_file(vocab_str, merges_str);

    let tok_cfg_path = dir.join("tokenizer_config.json");
    if tok_cfg_path.exists() {
        let cfg_data = std::fs::read_to_string(&tok_cfg_path)
            .with_context(|| format!("Failed to read {}", tok_cfg_path.display()))?;
        if let Ok(cfg) = serde_json::from_str::<TokenizerConfigLike>(&cfg_data) {
            if let Some(unk) = cfg.unk_token {
                let unk_obj = maybe_token_to_obj(&unk);
                bpe_builder = bpe_builder.unk_token(unk_obj.content);
            }
        }
    }

    let model = bpe_builder
        .build()
        .map_err(anyhow::Error::msg)
        .context("Failed to build BPE tokenizer from vocab.json/merges.txt")?;
    let mut tokenizer = Tokenizer::new(model);

    tokenizer.with_pre_tokenizer(Some(ByteLevelPreTokenizer::default()));
    tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));

    // Load special/added tokens when available.
    if tok_cfg_path.exists() {
        let cfg_data = std::fs::read_to_string(&tok_cfg_path)
            .with_context(|| format!("Failed to read {}", tok_cfg_path.display()))?;
        if let Ok(cfg) = serde_json::from_str::<TokenizerConfigLike>(&cfg_data) {
            let mut tokens: Vec<AddedToken> = cfg
                .added_tokens_decoder
                .values()
                .map(as_added_token)
                .collect();

            for maybe in [cfg.bos_token, cfg.eos_token, cfg.pad_token, cfg.unk_token]
                .into_iter()
                .flatten()
            {
                let t = maybe_token_to_obj(&maybe);
                tokens.push(as_added_token(&t));
            }

            if !tokens.is_empty() {
                tokenizer
                    .add_special_tokens(tokens)
                    .map_err(anyhow::Error::msg)?;
            }
        }
    }

    Ok(tokenizer)
}

/// # Errors
///
/// Returns an error if `model_dir/tokenizer.json` exists but fails to parse,
/// or if falling back to the HF BPE vocab/merges files fails.
pub fn load_tokenizer_from_model_dir<P: AsRef<Path>>(model_dir: P) -> Result<Tokenizer> {
    let model_dir = model_dir.as_ref();
    let tokenizer_json = model_dir.join("tokenizer.json");

    if tokenizer_json.exists() {
        return Tokenizer::from_file(&tokenizer_json)
            .map_err(anyhow::Error::msg)
            .with_context(|| format!("Failed to load {}", tokenizer_json.display()));
    }

    load_hf_bpe_tokenizer(model_dir)
}

// ─────────────────────────────────────────────────────────────
//  GGUF-embedded tokenizer
// ─────────────────────────────────────────────────────────────

/// True if `ct` carries enough metadata to build a tokenizer from the GGUF
/// itself (`tokenizer.ggml.tokens` + `tokenizer.ggml.merges`).
///
/// Newer llama.cpp quantizers always emit these; older / third-party ones may
/// not, in which case callers should fall back to a sibling `tokenizer.json`.
pub fn gguf_has_embedded_tokenizer(ct: &Content) -> bool {
    ct.metadata.contains_key("tokenizer.ggml.tokens")
        && ct.metadata.contains_key("tokenizer.ggml.merges")
}

/// Read `tokenizer.chat_template` (the Jinja string llama.cpp embeds alongside
/// the weights) if present.
pub fn extract_chat_template_from_gguf(ct: &Content) -> Option<String> {
    ct.metadata
        .get("tokenizer.chat_template")
        .and_then(|v| v.to_string().ok())
        .cloned()
}

/// Map llama.cpp `tokenizer.ggml.token_type` values to the categories the
/// `tokenizers` crate cares about.
///
/// ```text
/// 0 = UNDEFINED     -> normal vocab (no special handling)
/// 1 = NORMAL        -> normal vocab
/// 2 = UNKNOWN       -> normal vocab
/// 3 = CONTROL       -> special token (chat-template boundaries, etc.)
/// 4 = USER_DEFINED  -> added token (tool-calling, reasoning markers, …)
/// 5 = UNUSED        -> padding placeholders, ignore
/// 6 = BYTE          -> byte fallback (always present in GPT-2 byte-level BPE)
/// ```
fn is_gguf_added_token(token_type: i32) -> bool {
    matches!(token_type, 3 | 4)
}

/// Whether a GGUF token type means "special" in the `tokenizers` sense, i.e.
/// dropped by `decode(skip_special_tokens = true)`.
///
/// Only CONTROL (3) is. `USER_DEFINED` (4) tokens must be *added* (so they
/// tokenize as one unit) but NOT special, so they survive decoding — this
/// mirrors HF's `tokenizer.json`, where Qwen 3.5 declares `<|im_start|>` /
/// `<|im_end|>` with `"special": true` but `<think>` / `</think>` /
/// `<tool_call>` with `"special": false`.
///
/// Marking type 4 special makes the GGUF path silently swallow reasoning and
/// tool-call markers that the safetensors path emits, so the two disagree on
/// the same model and downstream `</think>` / `<tool_call>` parsing breaks.
///
/// Not every converter types those markers `USER_DEFINED`: the unsloth Qwen4
/// GGUFs mark `<think>` / `<tool_call>` CONTROL. They are protocol text that
/// crane-serve parses out of decoded output, so [`TEXT_MARKERS`] are never
/// special, whatever their type.
fn is_gguf_special_token(token_type: i32, content: &str) -> bool {
    token_type == 3 && !TEXT_MARKERS.contains(&content)
}

/// Reasoning and tool-call delimiters that must survive
/// `decode(skip_special_tokens = true)` (HF declares them `"special": false`).
const TEXT_MARKERS: &[&str] = &[
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
];

/// Build a HF-compatible `tokenizers::Tokenizer` directly from the BPE
/// vocab, merges, and added/special token metadata embedded in a GGUF file.
///
/// This reproduces what llama.cpp ships in its tokenizer (`qwen2`,
/// `qwen35`, etc.): a GPT-2 byte-level BPE with `Ġ`-prefixed space tokens,
/// wired up with `ByteLevel` for both pre-tokenization and decoding.
///
/// Special tokens are detected two ways, in order:
/// 1. The optional `tokenizer.ggml.added_tokens` array (used by recent
///    llama.cpp builds) gives an explicit list with `special: true`.
/// 2. The per-id `tokenizer.ggml.token_type` array — tokens with type 3
///    (CONTROL) or 4 (`USER_DEFINED`) are registered as special. Type 5
///    placeholders (`[PADxxx]`) and type 6 byte fallbacks are skipped.
///
/// # Errors
///
/// Returns an error if `ct` is missing `tokenizer.ggml.tokens` or
/// `tokenizer.ggml.merges`, if a merge entry is not in `<left> <right>`
/// form, or if building the BPE model or registering added/special tokens
/// fails.
pub fn build_tokenizer_from_gguf(ct: &Content) -> Result<Tokenizer> {
    let tokens_arr = ct
        .metadata
        .get("tokenizer.ggml.tokens")
        .ok_or_else(|| {
            anyhow::anyhow!(
                "GGUF is missing `tokenizer.ggml.tokens`; cannot reconstruct the tokenizer"
            )
        })?
        .to_vec()
        .map_err(anyhow::Error::msg)?;
    let merges_arr = ct
        .metadata
        .get("tokenizer.ggml.merges")
        .ok_or_else(|| {
            anyhow::anyhow!(
                "GGUF is missing `tokenizer.ggml.merges`; cannot reconstruct the tokenizer"
            )
        })?
        .to_vec()
        .map_err(anyhow::Error::msg)?;

    let tokens: Vec<String> = tokens_arr
        .iter()
        .map(|v| v.to_string().map(|s| s.clone()).map_err(anyhow::Error::msg))
        .collect::<Result<_>>()?;

    // GGUF merges are stored as `"Ġ a"` style strings; the BPE model wants
    // `("Ġ", "a")` pairs (split on the first space).
    let merges: Vec<(String, String)> = merges_arr
        .iter()
        .map(|v| {
            let s = v.to_string().map_err(anyhow::Error::msg)?;
            let (l, r) = s.split_once(' ').ok_or_else(|| {
                anyhow::anyhow!("GGUF merge entry {s:?} is not in `<left> <right>` form")
            })?;
            Ok((l.to_string(), r.to_string()))
        })
        .collect::<Result<_>>()?;

    // `BpeBuilder::vocab_and_merges` (and `BPE::new`) wants an `AHashMap`.
    let mut vocab: AHashMap<String, u32> = AHashMap::with_capacity(tokens.len());
    for (i, t) in tokens.iter().enumerate() {
        vocab.insert(t.clone(), i as u32);
    }

    let model = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .build()
        .map_err(anyhow::Error::msg)
        .context("Failed to build BPE tokenizer from GGUF metadata")?;
    let mut tokenizer = Tokenizer::new(model);
    // `tokenizer.ggml.pre` names the pre-tokenizer the checkpoint was trained
    // with. Always using the `ByteLevel` (GPT-2) default instead mis-tokenizes
    // anything that is not plain prose: a Qwen model asked to echo
    // `/a_b/c_d.txt` answers `/a_ b/c_ d.txt`, breaking tool calls that carry
    // file paths or snake_case identifiers.
    let pre = ct
        .metadata
        .get("tokenizer.ggml.pre")
        .and_then(|v| v.to_string().ok().cloned())
        .unwrap_or_default();
    if is_qwen_pre(&pre) {
        tokenizer.with_pre_tokenizer(Some(qwen_pre_tokenizer()?));
    } else {
        tokenizer.with_pre_tokenizer(Some(ByteLevelPreTokenizer::default()));
    }
    tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));

    // Register special / added tokens. The HF tokenizer.json uses
    // `AddedToken { content, special: true, normalized: true }` by default;
    // `normalized: true` is what allows e.g. `<tool_call>` to be matched even
    // when the user types `< tool_call >` with extra spaces (the byte-level
    // pre-tokenizer is whitespace-sensitive).
    //
    // We derive the list from `tokenizer.ggml.token_type`: tokens whose type
    // is 3 (CONTROL, e.g. `<|im_start|>`, `<|im_end|>`) or 4 (USER_DEFINED,
    // e.g. `<tool_call>`, `<think>`) are registered as added tokens; only
    // CONTROL is marked *special* (see [`is_gguf_special_token`]). Type 5
    // (`[PADxxx]` padding placeholders added by llama.cpp to align vocab
    // sizes) and type 6 (byte fallbacks) are skipped.
    let mut added: Vec<AddedToken> = Vec::new();
    if let Some(tt_val) = ct.metadata.get("tokenizer.ggml.token_type") {
        if let Ok(tt) = tt_val.to_vec() {
            for (i, v) in tt.iter().enumerate() {
                let n = v.to_i32().unwrap_or(1);
                if is_gguf_added_token(n)
                    && let Some(tok) = tokens.get(i)
                {
                    let mut at = AddedToken::from(tok.clone(), is_gguf_special_token(n, tok));
                    at.normalized = true;
                    if !added.iter().any(|a| a.content == tok.as_str()) {
                        added.push(at);
                    }
                }
            }
        }
    }

    if !added.is_empty() {
        tokenizer
            .add_special_tokens(added)
            .map_err(anyhow::Error::msg)
            .context("Failed to register added/special tokens from GGUF metadata")?;
    }

    Ok(tokenizer)
}

/// Convenience: open a `.gguf` file and build a tokenizer from its metadata.
///
/// Returns `Ok(None)` if the GGUF lacks `tokenizer.ggml.tokens` /
/// `tokenizer.ggml.merges` (caller should fall back to a sibling
/// `tokenizer.json`); errors out on real I/O / parse problems.
///
/// # Errors
///
/// Returns an error if `path` cannot be opened/memory-mapped, its GGUF
/// header fails to parse, or [`build_tokenizer_from_gguf`] fails.
pub fn build_tokenizer_from_gguf_path<P: AsRef<Path>>(path: P) -> Result<Option<Tokenizer>> {
    let path = path.as_ref();
    let mmap = crate::quantized::gguf_file::mmap_gguf_file(path)
        .with_context(|| format!("open GGUF file {}", path.display()))?;
    let (ct, _) = crate::quantized::extended_gguf::read_content(mmap.as_ref())
        .with_context(|| format!("parse GGUF header of {}", path.display()))?;
    if !gguf_has_embedded_tokenizer(&ct) {
        return Ok(None);
    }
    Ok(Some(build_tokenizer_from_gguf(&ct)?))
}

/// Find a sibling `tokenizer.json` for a GGUF file.
///
/// Checks `gguf_path`'s own directory first, then its parent directory
/// (e.g. `models/quant/model.gguf` next to `models/tokenizer.json`). All
/// GGUF-backed models share this same two-level search, including Qwen 3.5,
/// which previously only checked the immediate directory; the wider search
/// was adopted here for consistency across models.
///
/// # Errors
///
/// Returns an error if no `tokenizer.json` is found in either location.
fn find_sibling_tokenizer(gguf_path: &Path) -> Result<PathBuf> {
    let parent = gguf_path.parent().unwrap_or(gguf_path);
    let same_dir = parent.join("tokenizer.json");
    if same_dir.exists() {
        return Ok(same_dir);
    }
    let grandparent = parent.parent().unwrap_or(parent).join("tokenizer.json");
    if grandparent.exists() {
        return Ok(grandparent);
    }
    anyhow::bail!(
        "no tokenizer.json was found near {} (checked same directory and parent)",
        gguf_path.display()
    );
}

/// Resolve the tokenizer for a GGUF model.
///
/// Tries the embedded `tokenizer.ggml.*` metadata first. If the keys are
/// present but parsing fails, falls through to a sibling `tokenizer.json`
/// instead of erroring out. The file search checks the same directory as
/// `gguf_path`, then its parent directory (see [`find_sibling_tokenizer`]).
///
/// # Errors
///
/// Returns an error if the GGUF has no embedded tokenizer metadata (or it
/// failed to parse) and no sibling `tokenizer.json` is found, or if a
/// sibling `tokenizer.json` is found but fails to parse.
pub fn resolve_gguf_tokenizer(ct: &Content, gguf_path: &Path) -> Result<Tokenizer> {
    let mut embedded_parse_error = None;
    if gguf_has_embedded_tokenizer(ct) {
        match build_tokenizer_from_gguf(ct) {
            Ok(tokenizer) => return Ok(tokenizer),
            Err(e) => {
                log::warn!(
                    "GGUF has embedded tokenizer metadata but parsing failed ({e}); \
                     falling back to sibling tokenizer.json"
                );
                embedded_parse_error = Some(e);
            },
        }
    }

    let tokenizer_path = find_sibling_tokenizer(gguf_path).map_err(|e| match embedded_parse_error {
        Some(parse_err) => anyhow::anyhow!(
            "embedded tokenizer metadata was present but failed to parse ({parse_err}), and {e}. \
             Re-export the model with a current llama.cpp to embed a valid tokenizer, or place \
             a tokenizer.json next to the GGUF file."
        ),
        None => anyhow::anyhow!(
            "GGUF lacks a usable embedded tokenizer and {e}. Place tokenizer.json next to the \
             GGUF file, or re-export with a current llama.cpp to embed the tokenizer."
        ),
    })?;
    log::warn!(
        "GGUF has no embedded tokenizer; falling back to {}",
        tokenizer_path.display()
    );
    Tokenizer::from_file(&tokenizer_path).map_err(anyhow::Error::msg)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Qwen 3.5's GGUF marks `<|im_start|>`/`<|im_end|>` as CONTROL (3) and
    /// `<think>`/`</think>`/`<tool_call>` as USER_DEFINED (4). Both must be
    /// *added* tokens so they tokenize atomically, but only CONTROL may be
    /// *special* — otherwise `decode(skip_special_tokens = true)` swallows the
    /// reasoning and tool-call markers, and the GGUF path stops matching the
    /// safetensors path on the very same model.
    #[test]
    fn gguf_control_is_special_but_user_defined_is_not() {
        // CONTROL: added and special.
        assert!(is_gguf_added_token(3));
        assert!(is_gguf_special_token(3, "<|im_end|>"));

        // USER_DEFINED: added but NOT special.
        assert!(is_gguf_added_token(4));
        assert!(!is_gguf_special_token(4, "<think>"));
    }

    /// The unsloth Qwen4 GGUFs type `<think>` / `<tool_call>` CONTROL; they
    /// must still survive decoding, or crane-serve cannot split reasoning or
    /// parse tool calls.
    #[test]
    fn reasoning_and_tool_markers_are_never_special() {
        for marker in TEXT_MARKERS {
            assert!(!is_gguf_special_token(3, marker), "{marker}");
        }
        assert!(is_gguf_special_token(3, "<|im_start|>"));
    }

    /// Plain vocab, padding placeholders and byte fallbacks are not added
    /// tokens at all (and so never special).
    #[test]
    fn gguf_normal_and_unused_types_are_not_added() {
        for t in [0, 1, 2, 5, 6] {
            assert!(
                !is_gguf_added_token(t),
                "type {t} should not be an added token"
            );
            assert!(
                !is_gguf_special_token(t, "x"),
                "type {t} should not be special"
            );
        }
    }

    /// A `tokenizer.json` next to the GGUF file itself is found first.
    #[test]
    fn find_sibling_tokenizer_same_dir() {
        let dir = tempfile::tempdir().unwrap();
        let tokenizer_path = dir.path().join("tokenizer.json");
        std::fs::write(&tokenizer_path, "{}").unwrap();
        let gguf_path = dir.path().join("model.gguf");

        let found = find_sibling_tokenizer(&gguf_path).unwrap();
        assert_eq!(found, tokenizer_path);
    }

    /// A `tokenizer.json` one directory above the GGUF file (e.g.
    /// `models/quant/model.gguf` next to `models/tokenizer.json`) is found
    /// when the GGUF's own directory has none.
    #[test]
    fn find_sibling_tokenizer_parent_dir() {
        let dir = tempfile::tempdir().unwrap();
        let tokenizer_path = dir.path().join("tokenizer.json");
        std::fs::write(&tokenizer_path, "{}").unwrap();
        let quant_dir = dir.path().join("quant");
        std::fs::create_dir(&quant_dir).unwrap();
        let gguf_path = quant_dir.join("model.gguf");

        let found = find_sibling_tokenizer(&gguf_path).unwrap();
        assert_eq!(found, tokenizer_path);
    }

    /// No `tokenizer.json` anywhere near the GGUF file is a hard error.
    #[test]
    fn find_sibling_tokenizer_not_found() {
        let dir = tempfile::tempdir().unwrap();
        let gguf_path = dir.path().join("model.gguf");

        assert!(find_sibling_tokenizer(&gguf_path).is_err());
    }
}

#[cfg(test)]
mod pre_tokenizer_tests {
    use super::*;
    use tokenizers::PreTokenizedString;
    use tokenizers::tokenizer::PreTokenizer;

    fn pieces(pre: &PreTokenizerWrapper, text: &str) -> Vec<String> {
        let mut s = PreTokenizedString::from(text);
        pre.pre_tokenize(&mut s).unwrap();
        s.get_splits(
            tokenizers::OffsetReferential::Original,
            tokenizers::OffsetType::Char,
        )
        .into_iter()
        .map(|(t, _, _)| t.to_string())
        .collect()
    }

    /// With GPT-2's `ByteLevel` default `/a_b` splits to `/`, `a`, `_`, `b`,
    /// which is not how any Qwen checkpoint was trained.
    #[test]
    fn qwen_pre_tokenizer_keeps_paths_and_identifiers_together() {
        let qwen = qwen_pre_tokenizer().unwrap();
        assert_eq!(pieces(&qwen, "/a_b"), vec!["/a", "_b"]);
        assert_eq!(
            pieces(&qwen, "snake_case_name"),
            vec!["snake", "_case", "_name"]
        );

        // The GPT-2 default disagrees.
        let gpt2 = PreTokenizerWrapper::ByteLevel(ByteLevelPreTokenizer::default());
        assert_ne!(pieces(&gpt2, "/a_b"), pieces(&qwen, "/a_b"));
    }

    #[test]
    fn only_qwen_checkpoints_take_the_qwen_pre_tokenizer() {
        assert!(is_qwen_pre("qwen2"));
        assert!(is_qwen_pre("qwen35"));
        assert!(!is_qwen_pre("llama-bpe"));
        assert!(!is_qwen_pre(""));
    }
}
