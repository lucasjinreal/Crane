// `u64 as usize` below is lossless on every supported (64-bit) target.
#![allow(clippy::cast_possible_truncation)]

use hf_hub::{HFClientBuilder, split_id};
use minijinja_contrib::add_to_environment;
use minijinja_contrib::pycompat::unknown_method_callback;
use std::collections::HashMap;
use std::path::PathBuf;
use tokenizers::{EncodeInput, Tokenizer};

/// Defines the aditional parameters available for the `from_pretrained` function
#[derive(Debug, Clone)]
pub struct FromPretrainedParameters {
    pub revision: String,
    pub user_agent: HashMap<String, String>,
    pub token: Option<String>,
}

impl Default for FromPretrainedParameters {
    fn default() -> Self {
        Self {
            revision: "main".into(),
            user_agent: HashMap::new(),
            token: None,
        }
    }
}

/// Downloads and cache the identified tokenizer if it exists on
/// the Hugging Face Hub, and returns a local path to the file
///
/// # Errors
///
/// Returns an error if `identifier` or the revision contain characters
/// outside the allowed alphanumeric/`-_./` set, if the Hugging Face client
/// cannot be built, or if the file download fails (e.g. network error or
/// the repository/file does not exist).
pub fn from_pretrained<S: AsRef<str>>(
    identifier: S,
    params: Option<FromPretrainedParameters>,
) -> Result<PathBuf, Box<dyn std::error::Error + Send + Sync>> {
    let identifier: String = identifier.as_ref().to_string();

    let valid_chars = ['-', '_', '.', '/'];
    let is_valid_char = |x: char| x.is_alphanumeric() || valid_chars.contains(&x);

    let valid = identifier.chars().all(is_valid_char);
    let valid_chars_stringified = valid_chars
        .iter()
        .fold(vec![], |mut buf, x| {
            buf.push(format!("'{}'", x));
            buf
        })
        .join(", "); // "'/', '-', '_', '.'"
    if !valid {
        return Err(format!(
            "Model \"{}\" contains invalid characters, expected only alphanumeric or {valid_chars_stringified}",
            identifier
        )
        .into());
    }
    let params = params.unwrap_or_default();

    let revision = &params.revision;
    let valid_revision = revision.chars().all(is_valid_char);
    if !valid_revision {
        return Err(format!(
            "Revision \"{}\" contains invalid characters, expected only alphanumeric or {valid_chars_stringified}",
            revision
        )
        .into());
    }

    let mut builder = HFClientBuilder::new();
    if let Some(token) = params.token {
        builder = builder.token(token);
    }
    let client = builder.build_sync()?;
    let (owner, name) = split_id(&identifier);
    let repo = client.model(owner, name);
    Ok(repo
        .download_file()
        .filename("tokenizer_config.json")
        .revision(params.revision)
        .send()?)
}

use minijinja::context;

#[derive(serde::Deserialize, serde::Serialize, Debug, Clone)]
pub struct TokenObj {
    #[serde(rename = "__type")]
    pub token_type: String,
    pub content: String,
    pub lstrip: bool,
    pub normalized: bool,
    pub rstrip: bool,
    pub single_word: bool,
}

#[derive(serde::Deserialize, serde::Serialize, Debug, Clone)]
#[serde(untagged)]
pub enum Token {
    String(String),
    TokenObj(TokenObj),
}

/// HF `tokenizer_config.json` commonly sets `model_max_length` to a
/// `1e30`-scale "no limit" sentinel (e.g. `1000000000000000019884624838656`,
/// seen in MiniCPM5-1B's config) that overflows `usize` on deserialization.
/// Clamp instead of hard-failing.
fn deserialize_model_max_length<'de, D>(deserializer: D) -> Result<usize, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = <serde_json::Value as serde::Deserialize>::deserialize(deserializer)?;
    Ok(value.as_u64().map_or(usize::MAX, |v| v as usize))
}

#[derive(serde::Deserialize, serde::Serialize, Debug, Clone)]
pub struct AutoTokenizerConfig {
    pub add_bos_token: Option<bool>,
    pub add_eos_token: Option<bool>,
    pub clean_up_tokenization_spaces: bool,
    pub legacy: Option<bool>,
    pub tokenizer_class: String,
    #[serde(deserialize_with = "deserialize_model_max_length")]
    pub model_max_length: usize,
    pub bos_token: Option<Token>,
    pub eos_token: Option<Token>,
    pub pad_token: Option<Token>,
    pub unk_token: Option<Token>,
    pub chat_template: Option<String>,
}

#[derive(Debug, Clone)]
pub struct AutoTokenizer {
    pub config: AutoTokenizerConfig,
    pub tokenizer: Tokenizer,
}

impl AutoTokenizer {
    /// # Errors
    ///
    /// Returns an error if `file` cannot be read, its contents are not valid
    /// `AutoTokenizerConfig` JSON, or the sibling tokenizer files (consolidated
    /// `tokenizer.json`, or the `vocab.json` + `merges.txt` pair) cannot be
    /// loaded from the containing directory.
    pub fn from_file<P: AsRef<std::path::Path>>(
        file: P,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let file = file.as_ref();
        let content = std::fs::read_to_string(file)?;
        let mut config: AutoTokenizerConfig = serde_json::from_str(&content)?;

        // Fall back to a standalone chat_template.jinja if the field is absent.
        if config.chat_template.is_none() {
            let jinja_path = file
                .parent()
                .unwrap_or(std::path::Path::new("."))
                .join("chat_template.jinja");
            if jinja_path.exists() {
                config.chat_template = std::fs::read_to_string(&jinja_path).ok();
            }
        }

        // Prefer the consolidated HF tokenizer, but ModelScope checkpoints
        // commonly provide the equivalent `vocab.json` + `merges.txt` pair.
        let d = file.parent();
        let tokenizer = crate::utils::tokenizer_utils::load_tokenizer_from_model_dir(d.unwrap())?;
        Ok(Self { config, tokenizer })
    }

    pub fn get_token(&self, token_s: &str) -> Option<u32> {
        self.tokenizer.get_vocab(true).get(token_s).copied()
    }

    /// # Errors
    ///
    /// Returns an error if the underlying tokenizer fails to encode `text`.
    pub fn encode(
        &self,
        text: &str,
        add_special_tokens: bool,
    ) -> Result<Vec<u32>, tokenizers::Error> {
        let encoding = self
            .tokenizer
            .encode(EncodeInput::from(text), add_special_tokens)?;
        Ok(encoding.get_ids().to_vec())
    }

    /// # Errors
    ///
    /// Returns an error if the underlying tokenizer fails to decode `ids`.
    pub fn decode(
        &self,
        ids: &[u32],
        skip_special_tokens: bool,
    ) -> Result<String, tokenizers::Error> {
        self.tokenizer.decode(ids, skip_special_tokens)
    }

    /// Build an `AutoTokenizer` from a `.gguf` file using its embedded
    /// tokenizer and `chat_template` metadata. Returns an error if the GGUF
    /// lacks `tokenizer.ggml.tokens` (older / third-party quantizers).
    ///
    /// # Errors
    ///
    /// Returns an error if `path` cannot be memory-mapped, the GGUF content
    /// cannot be parsed, or the GGUF lacks the `tokenizer.ggml.tokens`
    /// metadata needed to build the tokenizer.
    pub fn from_gguf<P: AsRef<std::path::Path>>(
        path: P,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        use crate::utils::tokenizer_utils::{
            build_tokenizer_from_gguf, extract_chat_template_from_gguf,
        };

        let path = path.as_ref();
        let mmap = crate::quantized::gguf_file::mmap_gguf_file(path)?;
        let (ct, _) = crate::quantized::extended_gguf::read_content(mmap.as_ref())?;

        let tokenizer = build_tokenizer_from_gguf(&ct)?;

        // Populate the chat-template-relevant fields of AutoTokenizerConfig
        // from GGUF metadata. bos/eos/pad ids are read when available; the
        // other special-token strings are resolved through the tokenizer's
        // own vocabulary (added/special tokens registered by
        // `build_tokenizer_from_gguf`).
        let resolve_str = |id: u32| -> Option<String> {
            tokenizer
                .decode(&[id], /* skip_special_tokens */ false)
                .ok()
                .and_then(|s| {
                    let trimmed = s.trim().to_string();
                    if trimmed.is_empty() {
                        None
                    } else {
                        Some(trimmed)
                    }
                })
        };

        let bos_token = ct
            .metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.to_u32().ok())
            .and_then(resolve_str)
            .map(Token::String);
        let eos_token = ct
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.to_u32().ok())
            .and_then(resolve_str)
            .map(Token::String);
        let pad_token = ct
            .metadata
            .get("tokenizer.ggml.padding_token_id")
            .and_then(|v| v.to_u32().ok())
            .and_then(resolve_str)
            .map(Token::String);
        let chat_template = extract_chat_template_from_gguf(&ct);

        let config = AutoTokenizerConfig {
            add_bos_token: Some(false),
            add_eos_token: Some(false),
            clean_up_tokenization_spaces: true,
            legacy: Some(false),
            tokenizer_class: "PreTrainedTokenizerFast".to_string(),
            model_max_length: usize::MAX,
            bos_token,
            eos_token,
            pad_token,
            unk_token: None,
            chat_template,
        };
        Ok(Self { config, tokenizer })
    }

    /// # Errors
    ///
    /// Returns an error if `identifier` is a local GGUF/config path that
    /// fails to load (see [`Self::from_gguf`] / [`Self::from_file`]), or if
    /// it is a Hub identifier that fails to download or parse (see the
    /// free function [`from_pretrained`]).
    pub fn from_pretrained(
        identifier: &str,
        params: Option<FromPretrainedParameters>,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let try_path = std::path::Path::new(identifier);

        if try_path.exists() {
            if try_path.is_file() {
                // GGUF files embed their own tokenizer + chat template;
                // the HF layout (tokenizer_config.json + tokenizer.json)
                // does not exist next to a `.gguf`.
                if try_path
                    .extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                {
                    return AutoTokenizer::from_gguf(identifier);
                }
                AutoTokenizer::from_file(identifier)
            } else {
                let tokenizer_config_file = try_path.join("tokenizer_config.json");
                AutoTokenizer::from_file(tokenizer_config_file)
            }
        } else {
            let tokenizer_file = from_pretrained(identifier, params)?;
            AutoTokenizer::from_file(tokenizer_file)
        }
    }
}

/// Rewrite Python-style string method calls and indexing to minijinja filter syntax.
///
/// Handles:
/// - `s.startswith(x)` → `s | startswith(x)`
/// - `s.split(x)[-1]` → `s | split(x) | last`
/// - `s.split(x)[0]`  → `s | split(x) | first`
fn rewrite_python_str_methods(template: &str) -> String {
    // Step 1: rewrite `.split(...)[-1]` → ` | split(...) | last`
    //         and    `.split(...)[0]`  → ` | split(...) | first`
    // Use a simple char-by-char scan to find these patterns.
    let template = rewrite_split_index(template);

    // Step 2: rewrite remaining `.method(` → ` | method(`
    const METHODS: &[&str] = &[
        "startswith",
        "endswith",
        "split",
        "lstrip",
        "rstrip",
        "strip",
    ];
    let mut out = template;
    for method in METHODS {
        let pat = format!(".{}(", method);
        let repl = format!(" | {}(", method);
        out = out.replace(&pat, &repl);
    }
    out
}

/// Rewrite transformers' `{% generation %}` / `{% endgeneration %}` (a
/// Jinja extension marking assistant tokens for training masks, used e.g. by
/// the Qwen4 template) into an always-true `if`, which renders the body
/// unchanged as transformers does. The tag delimiters and their `-`
/// whitespace-control markers are kept, so trimming stays identical.
fn rewrite_generation_blocks(template: &str) -> String {
    static TAG: std::sync::LazyLock<fancy_regex::Regex> = std::sync::LazyLock::new(|| {
        fancy_regex::Regex::new(r"(\{%-?\s*)(end)?generation(\s*-?%\})").expect("valid regex")
    });
    TAG.replace_all(template, |c: &fancy_regex::Captures<'_, str>| {
        let keyword = if c.get(2).is_some() {
            "endif"
        } else {
            "if true"
        };
        format!("{}{keyword}{}", &c[1], &c[3])
    })
    .into_owned()
}

/// Rewrite `.split(SEP)[N]` to ` | split(SEP) | first/last`.
/// Handles `[0]` → `| first` and `[-1]` → `| last`.
fn rewrite_split_index(template: &str) -> String {
    let mut out = String::with_capacity(template.len());
    let bytes = template.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    while i < len {
        // Look for `.split(`
        if template[i..].starts_with(".split(") {
            // Find matching closing paren
            let start = i + 1; // points to 's' in 'split'
            let args_start = i + 7; // after `.split(`
            if let Some(close) = find_matching_paren(&template[args_start..]) {
                let after_close = args_start + close + 1; // index after ')'
                // Check for [0] or [-1]
                if template[after_close..].starts_with("[0]") {
                    out.push_str(" | ");
                    out.push_str(&template[start..args_start + close + 1]);
                    out.push_str(" | first");
                    i = after_close + 3;
                    continue;
                } else if template[after_close..].starts_with("[-1]") {
                    out.push_str(" | ");
                    out.push_str(&template[start..args_start + close + 1]);
                    out.push_str(" | last");
                    i = after_close + 4;
                    continue;
                }
            }
        }
        out.push(template[i..].chars().next().unwrap());
        i += template[i..].chars().next().unwrap().len_utf8();
    }
    out
}

/// Find the index of the closing `)` that matches the opening `(` assumed at position -1.
fn find_matching_paren(s: &str) -> Option<usize> {
    let mut depth = 1usize;
    let mut in_single = false;
    let mut in_double = false;
    for (i, c) in s.char_indices() {
        match c {
            '\'' if !in_double => in_single = !in_single,
            '"' if !in_single => in_double = !in_double,
            '(' if !in_single && !in_double => depth += 1,
            ')' if !in_single && !in_double => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            },
            _ => {},
        }
    }
    None
}

impl AutoTokenizer {
    /// Render the chat template for `messages` (no tools).
    ///
    /// # Errors
    ///
    /// Returns an error if the tokenizer has no `chat_template` configured,
    /// or if rendering fails (e.g. malformed template or `raise_exception`
    /// triggered by the template on invalid `messages`).
    pub fn apply_chat_template<S: serde::Serialize>(
        &self,
        ctx: S,
        add_generation_prompt: bool,
    ) -> Result<String, Box<dyn std::error::Error + Send + Sync>> {
        self.apply_chat_template_with_tools(
            ctx,
            Option::<&serde_json::Value>::None,
            add_generation_prompt,
        )
    }

    /// Render the chat template for `messages`, exposing `tools` to the template
    /// (OpenAI-style function specs). Needed for agentic models like Ornith
    /// whose template emits a `# Tools` system block and `<tool_call>` format.
    ///
    /// # Errors
    ///
    /// Returns an error if the tokenizer has no `chat_template` configured,
    /// or if rendering fails (e.g. malformed template or `raise_exception`
    /// triggered by the template on invalid `messages`/`tools`).
    pub fn apply_chat_template_with_tools<S: serde::Serialize, T: serde::Serialize>(
        &self,
        ctx: S,
        tools: Option<&T>,
        add_generation_prompt: bool,
    ) -> Result<String, Box<dyn std::error::Error + Send + Sync>> {
        self.apply_chat_template_with_options(ctx, tools, add_generation_prompt, None)
    }

    /// Like [`Self::apply_chat_template_with_tools`], but also controls the
    /// reasoning-mode switch that Qwen-family templates read.
    ///
    /// `enable_thinking: None` leaves the variable **undefined**, so the
    /// template's own default applies — and note that the default is not
    /// universal: the official Qwen 3.5 `chat_template.jinja` opens `<think>`
    /// (reasoning ON) when the flag is undefined, whereas the template unsloth
    /// embeds in its GGUFs emits a pre-closed `<think></think>` (reasoning
    /// OFF). Pass `Some(bool)` to pin the behaviour instead of inheriting it.
    ///
    /// # Errors
    ///
    /// Returns an error if the tokenizer has no `chat_template` configured,
    /// or if rendering fails (e.g. malformed template or `raise_exception`
    /// triggered by the template on invalid `messages`/`tools`).
    pub fn apply_chat_template_with_options<S: serde::Serialize, T: serde::Serialize>(
        &self,
        ctx: S,
        tools: Option<&T>,
        add_generation_prompt: bool,
        enable_thinking: Option<bool>,
    ) -> Result<String, Box<dyn std::error::Error + Send + Sync>> {
        self.apply_chat_template_full(ctx, tools, add_generation_prompt, enable_thinking, None)
    }

    /// Like [`Self::apply_chat_template_with_options`], plus the
    /// `reasoning_effort` knob that the Qwen 3.6/3.8 templates read.
    ///
    /// Those templates accept `'xhigh'`, `'medium'` or `'low'` and
    /// `raise_exception` on anything else — which surfaces here as a render
    /// error, so pass a validated value or `None`. `None` leaves the variable
    /// undefined and the template's own default applies; for Qwen 3.8 that
    /// default is **`xhigh`**, i.e. the longest reasoning budget, so callers
    /// that care about latency should pass `Some("low")` explicitly rather
    /// than relying on the default.
    ///
    /// Has no effect on templates that never mention `reasoning_effort`
    /// (Qwen 3.5 and earlier) — an unused context variable is inert.
    ///
    /// # Errors
    ///
    /// Returns an error if the tokenizer has no `chat_template` configured,
    /// or if rendering fails — including the template calling
    /// `raise_exception` on invalid `messages`/`tools`, or an unsupported
    /// `reasoning_effort` value.
    pub fn apply_chat_template_full<S: serde::Serialize, T: serde::Serialize>(
        &self,
        ctx: S,
        tools: Option<&T>,
        add_generation_prompt: bool,
        enable_thinking: Option<bool>,
        reasoning_effort: Option<&str>,
    ) -> Result<String, Box<dyn std::error::Error + Send + Sync>> {
        let template_str = self.config.chat_template.as_deref().ok_or_else(|| {
            Box::new(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "missing field `chat_template`",
            )) as Box<dyn std::error::Error + Send + Sync>
        })?;
        // Rewrite Python-style method calls to minijinja filter syntax.
        // e.g. `content.startswith('x')` → `content | startswith('x')`
        let template_str = rewrite_generation_blocks(&rewrite_python_str_methods(template_str));

        let mut env = minijinja::Environment::new();
        // Register Python-compatible builtins (tojson, namespace, etc.)
        add_to_environment(&mut env);
        // `add_to_environment` doesn't wire this in itself (per its own doc
        // comment). Without it, Python dict/list methods HF templates rely
        // on (e.g. Gemma 4's `message.get('reasoning')`) fail to render.
        env.set_unknown_method_callback(unknown_method_callback);

        // Additional Python-style string filters.
        env.add_filter("startswith", |s: &str, prefix: &str| s.starts_with(prefix));
        env.add_filter("endswith", |s: &str, suffix: &str| s.ends_with(suffix));
        env.add_filter("split", |s: String, sep: String| -> Vec<String> {
            s.split(sep.as_str()).map(|p| p.to_string()).collect()
        });
        env.add_filter("lstrip", |s: String, chars: Option<String>| -> String {
            match chars {
                None => s.trim_start().to_string(),
                Some(c) => s
                    .trim_start_matches(c.chars().collect::<Vec<_>>().as_slice())
                    .to_string(),
            }
        });
        env.add_filter("rstrip", |s: String, chars: Option<String>| -> String {
            match chars {
                None => s.trim_end().to_string(),
                Some(c) => s
                    .trim_end_matches(c.chars().collect::<Vec<_>>().as_slice())
                    .to_string(),
            }
        });
        env.add_filter("strip", |s: String, chars: Option<String>| -> String {
            match chars {
                None => s.trim().to_string(),
                Some(c) => {
                    let ch: Vec<char> = c.chars().collect();
                    s.trim_matches(ch.as_slice()).to_string()
                },
            }
        });

        // HF chat templates call `raise_exception(msg)` to abort rendering on
        // malformed input (e.g. Qwen/Ornith: "System message must be at the
        // beginning."). Surface it as a render error with the template's message.
        env.add_function(
            "raise_exception",
            |msg: String| -> Result<String, minijinja::Error> {
                Err(minijinja::Error::new(
                    minijinja::ErrorKind::InvalidOperation,
                    msg,
                ))
            },
        );

        // `tojson` (used by tool-calling templates, e.g. `tool | tojson`).
        // minijinja's built-in needs the `json` feature AND uses compact
        // separators; HF/Jinja2 emit Python `json.dumps` defaults — `", "` /
        // `": "` — plus HTML-safe escaping. Match that for byte-parity. The
        // `json.dumps` keyword arguments HF templates pass are honored too:
        // `sort_keys`, `separators=(item, key)` (Inkling 2's tool block uses
        // `tojson(sort_keys=true, separators=(",", ":"))`) and `ensure_ascii`
        // (accepted; output stays UTF-8 as HF's default). `indent` is refused
        // rather than ignored, so an unsupported layout fails loudly.
        env.add_filter(
            "tojson",
            |v: minijinja::Value,
             kwargs: minijinja::value::Kwargs|
             -> Result<minijinja::Value, minijinja::Error> {
                struct Py {
                    item: Vec<u8>,
                    key: Vec<u8>,
                }
                impl serde_json::ser::Formatter for Py {
                    fn begin_array_value<W: ?Sized + std::io::Write>(
                        &mut self,
                        w: &mut W,
                        first: bool,
                    ) -> std::io::Result<()> {
                        if first {
                            Ok(())
                        } else {
                            w.write_all(&self.item)
                        }
                    }
                    fn begin_object_key<W: ?Sized + std::io::Write>(
                        &mut self,
                        w: &mut W,
                        first: bool,
                    ) -> std::io::Result<()> {
                        if first {
                            Ok(())
                        } else {
                            w.write_all(&self.item)
                        }
                    }
                    fn begin_object_value<W: ?Sized + std::io::Write>(
                        &mut self,
                        w: &mut W,
                    ) -> std::io::Result<()> {
                        w.write_all(&self.key)
                    }
                }
                fn sorted(v: serde_json::Value) -> serde_json::Value {
                    match v {
                        serde_json::Value::Object(m) => {
                            let mut entries: Vec<_> = m.into_iter().collect();
                            entries.sort_by(|a, b| a.0.cmp(&b.0));
                            serde_json::Value::Object(
                                entries.into_iter().map(|(k, v)| (k, sorted(v))).collect(),
                            )
                        },
                        serde_json::Value::Array(a) => {
                            serde_json::Value::Array(a.into_iter().map(sorted).collect())
                        },
                        other => other,
                    }
                }

                let invalid = |msg: String| {
                    minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, msg)
                };
                let sort_keys: Option<bool> = kwargs.get("sort_keys")?;
                let separators: Option<minijinja::Value> = kwargs.get("separators")?;
                let indent: Option<minijinja::Value> = kwargs.get("indent")?;
                let _: Option<bool> = kwargs.get("ensure_ascii")?;
                kwargs.assert_all_used()?;
                if indent.as_ref().is_some_and(|i| !i.is_none()) {
                    return Err(invalid("tojson: indent is not supported".into()));
                }
                let (item_sep, key_sep) = match separators.filter(|s| !s.is_none()) {
                    Some(seps) => {
                        let parts: Vec<String> = seps
                            .try_iter()?
                            .map(|p| p.as_str().map(str::to_owned))
                            .collect::<Option<_>>()
                            .ok_or_else(|| invalid("tojson: separators must be strings".into()))?;
                        let [item, key]: [String; 2] = parts.try_into().map_err(|_| {
                            invalid("tojson: separators must be (item, key)".into())
                        })?;
                        (item, key)
                    },
                    None => (", ".to_string(), ": ".to_string()),
                };
                let mut out = Vec::new();
                let mut ser = serde_json::Serializer::with_formatter(
                    &mut out,
                    Py {
                        item: item_sep.into_bytes(),
                        key: key_sep.into_bytes(),
                    },
                );
                let result = if sort_keys == Some(true) {
                    let json =
                        serde_json::to_value(&v).map_err(|e| invalid(format!("tojson: {e}")))?;
                    serde::Serialize::serialize(&sorted(json), &mut ser)
                } else {
                    serde::Serialize::serialize(&v, &mut ser)
                };
                result.map_err(|e| invalid(format!("tojson: {e}")))?;
                let s = String::from_utf8(out).unwrap_or_default();
                let mut rv = String::with_capacity(s.len());
                for c in s.chars() {
                    match c {
                        '<' => rv.push_str("\\u003c"),
                        '>' => rv.push_str("\\u003e"),
                        '&' => rv.push_str("\\u0026"),
                        '\'' => rv.push_str("\\u0027"),
                        _ => rv.push(c),
                    }
                }
                Ok(minijinja::Value::from_safe_string(rv))
            },
        );

        // A template this engine cannot parse fails the request, not the process.
        env.add_template("default", &template_str)?;
        let tmpl = env.get_template("default")?;
        let eos = if let Some(eos) = &self.config.eos_token {
            match eos {
                Token::String(realeos) => realeos,
                Token::TokenObj(token_obj) => &token_obj.content,
            }
        } else {
            &String::new()
        };
        let bos = if let Some(bos) = &self.config.bos_token {
            match bos {
                Token::String(realbos) => realbos,
                Token::TokenObj(token_obj) => &token_obj.content,
            }
        } else {
            &String::new()
        };
        let pad = if let Some(pad) = &self.config.pad_token {
            match pad {
                Token::String(realpad) => realpad,
                Token::TokenObj(token_obj) => &token_obj.content,
            }
        } else {
            &String::new()
        };
        let unk: &String = if let Some(unk) = &self.config.unk_token {
            match unk {
                Token::String(realunk) => realunk,
                Token::TokenObj(token_obj) => &token_obj.content,
            }
        } else {
            &String::new()
        };

        // `None` must render as *undefined*, not as `none`: templates gate on
        // `enable_thinking is defined`, and Jinja considers an explicit `none`
        // to BE defined. `Value::UNDEFINED` reproduces "never passed".
        let enable_thinking = match enable_thinking {
            Some(v) => minijinja::Value::from(v),
            None => minijinja::Value::UNDEFINED,
        };
        // Same undefined-vs-none reasoning as above: Qwen 3.6/3.8 resolve this
        // with `reasoning_effort|default('xhigh')`, and an explicit `none`
        // would slip past `default()` and hit their `raise_exception`.
        let reasoning_effort = match reasoning_effort {
            Some(v) => minijinja::Value::from(v),
            None => minijinja::Value::UNDEFINED,
        };
        // Same undefined-vs-none reasoning as above: templates gate on
        // `tools is defined` (or `not tools is defined`) before falling back
        // to `[]`, so an explicit `none` skips that fallback and later fails
        // on `tools | length`.
        let tools = match tools {
            Some(t) => minijinja::Value::from_serialize(t),
            None => minijinja::Value::UNDEFINED,
        };

        match tmpl.render(context! {
            messages=> ctx,
            tools=> tools,
            unk_token=> *unk,
            pad_token=> *pad,
            bos_token=> *bos,
            eos_token=> *eos,
            add_generation_prompt=> add_generation_prompt,
            enable_thinking=> enable_thinking,
            reasoning_effort=> reasoning_effort
        }) {
            Ok(result) => Ok(result),
            Err(e) => Err(Box::new(std::io::Error::new(
                std::io::ErrorKind::Other,
                e.to_string(),
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── enable_thinking ──────────────────────────────────────────────────

    /// The two `enable_thinking` polarities seen in the wild for the SAME
    /// model. Official Qwen 3.5 (`chat_template.jinja`) reasons unless told
    /// not to; the template unsloth embeds in its GGUFs does the opposite.
    const OFFICIAL_TAIL: &str = "{%- if enable_thinking is defined and enable_thinking is false %}{{- 'OFF' }}{%- else %}{{- 'ON' }}{%- endif %}";
    const UNSLOTH_TAIL: &str = "{%- if enable_thinking is defined and enable_thinking is true %}{{- 'ON' }}{%- else %}{{- 'OFF' }}{%- endif %}";

    /// The Qwen 3.6/3.8 `reasoning_effort` gate, reduced to its essentials:
    /// `default()` on an undefined variable, then a hard failure on anything
    /// outside the supported set.
    const EFFORT_TAIL: &str = "{%- set e = reasoning_effort|default('xhigh') %}\
{%- if e not in ('xhigh', 'medium', 'low') %}{{- raise_exception('bad effort') }}{%- endif %}{{- e }}";

    fn render_with(template: &str, enable_thinking: Option<bool>) -> String {
        render_full(template, enable_thinking, None).expect("render")
    }

    fn render_full(
        template: &str,
        enable_thinking: Option<bool>,
        reasoning_effort: Option<&str>,
    ) -> Result<String, Box<dyn std::error::Error + Send + Sync>> {
        let config = AutoTokenizerConfig {
            add_bos_token: None,
            add_eos_token: None,
            clean_up_tokenization_spaces: false,
            legacy: None,
            tokenizer_class: "test".to_string(),
            model_max_length: 32,
            bos_token: None,
            eos_token: None,
            pad_token: None,
            unk_token: None,
            chat_template: Some(template.to_string()),
        };
        let tok = AutoTokenizer {
            config,
            tokenizer: Tokenizer::new(tokenizers::models::bpe::BPE::default()),
        };
        tok.apply_chat_template_full(
            Vec::<serde_json::Value>::new(),
            Option::<&serde_json::Value>::None,
            true,
            enable_thinking,
            reasoning_effort,
        )
    }

    /// The Qwen4 template wraps assistant turns in transformers'
    /// `{% generation %}` extension tag; it renders its body unchanged, with
    /// the `-` markers still trimming whitespace.
    #[test]
    fn generation_tag_renders_its_body() {
        let template = "a\n  {%- generation -%}\n  b\n  {%- endgeneration %}c{% generation %}d{% endgeneration %}";
        assert_eq!(render_with(template, None), "abcd");
    }

    /// A template the engine cannot parse is a request error, not a panic.
    #[test]
    fn unparsable_template_is_an_error() {
        assert!(render_full("{% frobnicate %}", None, None).is_err());
    }

    /// `None` must leave the variable UNDEFINED, not set it to `none` — Jinja
    /// treats an explicit `none` as *defined*, which would silently flip both
    /// templates onto their non-default branch.
    #[test]
    fn enable_thinking_none_leaves_template_default() {
        assert_eq!(render_with(OFFICIAL_TAIL, None), "ON");
        assert_eq!(render_with(UNSLOTH_TAIL, None), "OFF");
    }

    /// An explicit value must win over either template's default, so the same
    /// request behaves identically on safetensors and GGUF.
    #[test]
    fn enable_thinking_explicit_overrides_both_polarities() {
        assert_eq!(render_with(OFFICIAL_TAIL, Some(true)), "ON");
        assert_eq!(render_with(UNSLOTH_TAIL, Some(true)), "ON");
        assert_eq!(render_with(OFFICIAL_TAIL, Some(false)), "OFF");
        assert_eq!(render_with(UNSLOTH_TAIL, Some(false)), "OFF");
    }

    // ── reasoning_effort ─────────────────────────────────────────────────

    /// `None` must reach `default('xhigh')`, which an explicit `none` would
    /// slip past straight into `raise_exception`.
    #[test]
    fn reasoning_effort_none_falls_through_to_template_default() {
        assert_eq!(render_full(EFFORT_TAIL, None, None).unwrap(), "xhigh");
    }

    #[test]
    fn reasoning_effort_explicit_overrides_default() {
        for effort in ["low", "medium", "xhigh"] {
            assert_eq!(
                render_full(EFFORT_TAIL, None, Some(effort)).unwrap(),
                effort
            );
        }
    }

    /// The template validates the value itself; an unsupported one must
    /// surface as an error rather than a silently mis-prompted request.
    #[test]
    fn reasoning_effort_unsupported_value_errors() {
        let err = render_full(EFFORT_TAIL, None, Some("high"))
            .unwrap_err()
            .to_string();
        assert!(err.contains("bad effort"), "unexpected error: {err}");
    }

    /// Templates predating the knob (Qwen 3.5) must be unaffected by it.
    #[test]
    fn reasoning_effort_is_inert_for_templates_that_ignore_it() {
        assert_eq!(render_full(OFFICIAL_TAIL, None, Some("low")).unwrap(), "ON");
        assert_eq!(
            render_full(UNSLOTH_TAIL, Some(true), Some("low")).unwrap(),
            "ON"
        );
    }

    // ── tools ────────────────────────────────────────────────────────────

    /// The Qwen-family `tools` gate, reduced to its essentials: fall back to
    /// `[]` when undefined, then take `| length`.
    const TOOLS_TAIL: &str = "{%- if not tools is defined %}\
{%- set tools = [] %}\
{%- endif %}\
{%- if tools is iterable and tools | length > 0 %}{{- 'HAS_TOOLS' }}{%- else %}{{- 'NO_TOOLS' }}{%- endif %}";

    fn render_with_tools(
        template: &str,
        tools: Option<&serde_json::Value>,
    ) -> Result<String, Box<dyn std::error::Error + Send + Sync>> {
        let config = AutoTokenizerConfig {
            add_bos_token: None,
            add_eos_token: None,
            clean_up_tokenization_spaces: false,
            legacy: None,
            tokenizer_class: "test".to_string(),
            model_max_length: 32,
            bos_token: None,
            eos_token: None,
            pad_token: None,
            unk_token: None,
            chat_template: Some(template.to_string()),
        };
        let tok = AutoTokenizer {
            config,
            tokenizer: Tokenizer::new(tokenizers::models::bpe::BPE::default()),
        };
        tok.apply_chat_template_with_tools(Vec::<serde_json::Value>::new(), tools, true)
    }

    /// `None` must leave `tools` UNDEFINED, not set it to `none` — Jinja
    /// treats an explicit `none` as *defined*, so the template's own
    /// `{%- set tools = [] %}` fallback never fires and `tools | length`
    /// crashes with "cannot calculate length of value of type none".
    #[test]
    fn tools_none_leaves_template_default() {
        assert_eq!(render_with_tools(TOOLS_TAIL, None).unwrap(), "NO_TOOLS");
    }

    #[test]
    fn tools_explicit_empty_array_is_no_tools() {
        let empty = serde_json::json!([]);
        assert_eq!(
            render_with_tools(TOOLS_TAIL, Some(&empty)).unwrap(),
            "NO_TOOLS"
        );
    }

    #[test]
    fn tools_explicit_nonempty_array_is_has_tools() {
        let tools = serde_json::json!([{"name": "search"}]);
        assert_eq!(
            render_with_tools(TOOLS_TAIL, Some(&tools)).unwrap(),
            "HAS_TOOLS"
        );
    }

    // ── rewrite_split_index ──────────────────────────────────────────────

    #[test]
    fn split_index_first() {
        let input = r#"content.split('<tool_response>')[0]"#;
        let output = rewrite_split_index(input);
        assert_eq!(output, r#"content | split('<tool_response>') | first"#);
    }

    #[test]
    fn split_index_last() {
        let input = r#"content.split('<tool_response>')[-1]"#;
        let output = rewrite_split_index(input);
        assert_eq!(output, r#"content | split('<tool_response>') | last"#);
    }

    #[test]
    fn split_index_unchanged_middle() {
        // [1] is not handled — should be left as-is
        let input = r#"content.split('/')[1]"#;
        let output = rewrite_split_index(input);
        assert_eq!(output, r#"content.split('/')[1]"#);
    }

    #[test]
    fn split_index_no_match() {
        let input = "no split here";
        let output = rewrite_split_index(input);
        assert_eq!(output, input);
    }

    // ── rewrite_python_str_methods ───────────────────────────────────────

    #[test]
    fn method_startswith() {
        let input = r#"message.role.startswith('tool')"#;
        let output = rewrite_python_str_methods(input);
        assert_eq!(output, r#"message.role | startswith('tool')"#);
    }

    #[test]
    fn method_endswith() {
        let input = r#"filename.endswith('.json')"#;
        let output = rewrite_python_str_methods(input);
        assert_eq!(output, r#"filename | endswith('.json')"#);
    }

    #[test]
    fn method_strip() {
        let input = "s.strip()";
        let output = rewrite_python_str_methods(input);
        assert_eq!(output, "s | strip()");
    }

    #[test]
    fn method_lstrip_rstrip() {
        let input = "s.lstrip(' ').rstrip(' ')";
        let output = rewrite_python_str_methods(input);
        assert_eq!(output, "s | lstrip(' ') | rstrip(' ')");
    }

    #[test]
    fn method_split_and_index_combined() {
        // Full pipeline: .split(...)[0] AND .startswith(...)
        let input = r#"msg.content.split('<tool_response>')[0].strip()"#;
        let output = rewrite_python_str_methods(input);
        assert_eq!(
            output,
            r#"msg.content | split('<tool_response>') | first | strip()"#
        );
    }

    #[test]
    fn method_split_then_index_last() {
        let input = r#"text.split('\n')[-1]"#;
        let output = rewrite_python_str_methods(input);
        assert_eq!(output, r#"text | split('\n') | last"#);
    }

    #[test]
    fn no_false_positives() {
        // Variables that look like method names but aren't preceded by '.'
        let input = "startswith is not a method call here";
        let output = rewrite_python_str_methods(input);
        assert_eq!(output, input);
    }
}
