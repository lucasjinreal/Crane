//! Model factory for automatic model type detection and backend creation.
//!
//! Supports auto-detection from `config.json`'s `model_type` / `architectures`
//! fields, or explicit model type specification via CLI.

#[cfg(feature = "onnx")]
use anyhow::Context;
use anyhow::Result;
use crane_core::device::DeviceAssignment;
use crane_core::{DType, Device};
use serde::Deserialize;
use std::path::Path;

use super::backend::{
    ExpertPromotionPolicy, Gemma4Backend, HunyuanBackend, Inkling2Backend, Minicpm5Backend,
    ModelBackend, Qwen3_5Backend, Qwen3Backend, Qwen4ExpBackend, Qwen25Backend,
};
use crate::chat_template::{AutoChatTemplate, ChatTemplateProcessor, HunyuanChatTemplate};

// ─────────────────────────────────────────────────────────────
//  Enums
// ─────────────────────────────────────────────────────────────

/// Supported model architectures.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ModelType {
    Auto,
    Gemma4,
    Gemma4VL,
    HunyuanDense,
    Minicpm5,
    MinicpmV46,
    MiniCpmODuplex,
    Qwen25,
    Qwen3,
    Qwen3_5,
    Qwen3_5VL,
    /// Qwen4-Exp (e.g. Qwen3.8-Flash-Next); GGUF only.
    Qwen4Exp,
    /// Inkling 2 (`inkling2_loop`, Inkling-2-Mini); GGUF only.
    Inkling2,
    Qwen3TTS,
    VoxtralTTS,
    Kokoro,
    VoxCpm2,
    KugelAudio,
    PaddleOcrVl,
    Qwen3ASR,
}

impl ModelType {
    // Infallible convenience constructor, not the fallible std::str::FromStr
    // trait (unknown strings fall back to `Auto` instead of erroring).
    #[allow(clippy::should_implement_trait)]
    #[must_use]
    pub fn from_str(s: &str) -> Self {
        match s.to_lowercase().as_str() {
            "gemma4" | "gemma-4" | "gemma4_e2b" => Self::Gemma4,
            "gemma4_vl" | "gemma4-vl" | "gemma4vl" => Self::Gemma4VL,
            "hunyuan" | "hunyuan_dense" | "hunyuandense" => Self::HunyuanDense,
            // Bare "minicpm" is aliased to MiniCPM5 for now, since it's the
            // only OpenBMB family member Crane supports; re-scope this once
            // MiniCPM-o/MiniCPM-V land as their own `ModelType`s.
            // `MinicpmV46` is the type for the whole MiniCPM-V 4.x family: the 4.7
            // checkpoints load through the same VLM class (it switches on
            // `config.json`'s `mrope_mode`).
            "minicpmv46" | "minicpmv4.6" | "minicpmv4_6" | "minicpm-v4.6" | "minicpm-v-4.6"
            | "minicpmv47" | "minicpmv4.7" | "minicpmv4_7" | "minicpm-v4.7" | "minicpm-v-4.7"
            | "minicpmv" => Self::MinicpmV46,
            "minicpmo" | "minicpm-o" | "minicpm_o" | "minicpmoduplex" | "minicpm-o-duplex"
            | "minicpm_o_duplex" => Self::MiniCpmODuplex,
            "minicpm5" | "minicpm-5" | "minicpm_5" | "minicpm" => Self::Minicpm5,
            "qwen25" | "qwen2.5" | "qwen2" => Self::Qwen25,
            // Qwen3-Coder ships model_type "qwen3moe"; it uses the same Qwen3 architecture.
            "qwen3" | "qwen3moe" => Self::Qwen3,
            // Qwen 3.6 / 3.8 are the same architecture as 3.5 (they even
            // declare `model_type: "qwen3_5"`), so they alias onto it rather
            // than getting their own `ModelType`.
            "qwen3_5" | "qwen3.5" | "qwen35" | "qwen3_5_dense" | "qwen3_6" | "qwen3.6"
            | "qwen36" | "qwen3_8" | "qwen3.8" | "qwen38" => Self::Qwen3_5,
            "qwen3_5_vl" | "qwen3.5_vl" | "qwen3_5-vl" | "qwen3_5vl" | "qwen35_vl"
            | "qwen3_6_vl" | "qwen3.6_vl" | "qwen36_vl" | "qwen3_8_vl" | "qwen3.8_vl"
            | "qwen38_vl" => Self::Qwen3_5VL,
            "qwen4_exp" | "qwen4exp" | "qwen4-exp" | "qwen4" => Self::Qwen4Exp,
            "qwen3_tts" | "qwen3tts" | "qwen3-tts" | "tts" => Self::Qwen3TTS,
            "inkling2" | "inkling2_loop" | "inkling-2" | "inkling_2" => Self::Inkling2,
            "voxtral_tts" | "voxtral-tts" | "voxtral" | "voxtral_4b" => Self::VoxtralTTS,
            "kokoro" | "kokoro_tts" | "kokoro-tts" | "kokoro-82m" => Self::Kokoro,
            "voxcpm2" | "voxcpm-2" | "voxcpm_2" | "voxcpm" => Self::VoxCpm2,
            "kugelaudio" | "kugel_audio" | "kugel-audio" | "kugel" => Self::KugelAudio,
            "paddleocr_vl" | "paddleocrv" | "paddleocr" | "paddle_ocr_vl" | "paddleocrvl" => {
                Self::PaddleOcrVl
            },
            "qwen3_asr" | "qwen3asr" | "qwen3-asr" | "asr" => Self::Qwen3ASR,
            _ => Self::Auto,
        }
    }

    #[must_use]
    pub fn display_name(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Gemma4 => "gemma4",
            Self::Gemma4VL => "gemma4_vl",
            Self::HunyuanDense => "hunyuan",
            Self::Minicpm5 => "minicpm5",
            Self::MinicpmV46 => "minicpmv4_6",
            Self::MiniCpmODuplex => "minicpmo_duplex",
            Self::Qwen25 => "qwen25",
            Self::Qwen3 => "qwen3",
            Self::Qwen3_5 => "qwen3_5",
            Self::Qwen3_5VL => "qwen3_5_vl",
            Self::Qwen4Exp => "qwen4_exp",
            Self::Inkling2 => "inkling2",
            Self::Qwen3TTS => "qwen3_tts",
            Self::VoxtralTTS => "voxtral_tts",
            Self::Kokoro => "kokoro_tts",
            Self::VoxCpm2 => "voxcpm2",
            Self::KugelAudio => "kugelaudio",
            Self::PaddleOcrVl => "paddleocr_vl",
            Self::Qwen3ASR => "qwen3_asr",
        }
    }

    /// Whether this model type is a vision-language model.
    #[must_use]
    pub fn is_vlm(&self) -> bool {
        matches!(
            self,
            Self::PaddleOcrVl | Self::Gemma4VL | Self::Qwen3_5VL | Self::MinicpmV46
        )
    }

    /// Whether this model type is a TTS model.
    #[must_use]
    pub fn is_tts(&self) -> bool {
        matches!(
            self,
            Self::Qwen3TTS | Self::VoxtralTTS | Self::Kokoro | Self::VoxCpm2 | Self::KugelAudio
        )
    }

    /// Whether this model type is an ASR model.
    #[must_use]
    pub fn is_asr(&self) -> bool {
        matches!(self, Self::Qwen3ASR)
    }

    /// Whether this model type is a full-duplex live audio session
    /// (served over a WebSocket, not a one-shot HTTP request/response).
    #[must_use]
    pub fn is_duplex(&self) -> bool {
        matches!(self, Self::MiniCpmODuplex)
    }
}

/// Model weight format.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ModelFormat {
    Auto,
    Safetensors,
    Gguf,
}

impl ModelFormat {
    // Infallible convenience constructor, not the fallible std::str::FromStr
    // trait (unknown strings fall back to `Auto` instead of erroring).
    #[allow(clippy::should_implement_trait)]
    #[must_use]
    pub fn from_str(s: &str) -> Self {
        match s.to_lowercase().as_str() {
            "safetensors" => Self::Safetensors,
            "gguf" => Self::Gguf,
            _ => Self::Auto,
        }
    }
}

// ─────────────────────────────────────────────────────────────
//  Detection
// ─────────────────────────────────────────────────────────────

/// Minimal subset of `HuggingFace` `config.json` for architecture detection.
#[derive(Deserialize, Default)]
struct HfConfig {
    model_type: Option<String>,
    architectures: Option<Vec<String>>,
    vision_config: Option<serde_json::Value>,
    /// `VoxCPM2`'s `config.json` uses a **singular** `"architecture"` string
    /// field (not the plural HF-style `"architectures"` list) — genuinely
    /// distinctive, checked separately in `detect_model_type`.
    architecture: Option<String>,
}

/// Minimal subset of Mistral `params.json` for architecture detection.
#[derive(Deserialize, Default)]
struct MistralConfig {
    model_type: Option<String>,
}

/// Auto-detect the model type from `config.json` in the model directory.
pub fn detect_model_type(model_path: &str) -> ModelType {
    let path = Path::new(model_path);

    // A GGUF file records its architecture in its own header, which beats a
    // config.json that merely sits in the same directory: GGUFs often live
    // in a shared models folder whose config.json belongs to another
    // checkpoint (and a vision `config.json` would route the GGUF to a VLM
    // loader that only reads model directories).
    if let Some(mt) = detect_from_gguf_header(path) {
        return mt;
    }

    // Locate config.json (same dir for dir paths; parent dir for GGUF files).
    let config_path = if path.is_file() {
        path.parent().map(|p| p.join("config.json"))
    } else {
        Some(path.join("config.json"))
    };

    if let Some(config_path) = config_path
        && let Ok(data) = std::fs::read(&config_path)
        && let Ok(config) = serde_json::from_slice::<HfConfig>(&data)
    {
        // 0. Check the singular `architecture` field (VoxCPM2's schema —
        // no `model_type`, no plural `architectures`, so this must be
        // checked separately or it's silently invisible to the branches
        // below).
        if config
            .architecture
            .as_deref()
            .map(str::to_lowercase)
            .as_deref()
            == Some("voxcpm2")
        {
            return ModelType::VoxCpm2;
        }

        // 1. Check `model_type` field
        if let Some(ref mt) = config.model_type {
            match mt.to_lowercase().as_str() {
                "gemma4" => {
                    return if config.vision_config.is_some() {
                        ModelType::Gemma4VL
                    } else {
                        ModelType::Gemma4
                    };
                },
                "qwen2" | "qwen2.5" => return ModelType::Qwen25,
                // Qwen3-Coder ships model_type "qwen3moe"; it uses the same Qwen3 architecture.
                "qwen3" | "qwen3moe" => return ModelType::Qwen3,
                // Qwen 3.6 / 3.8 27B ship `model_type: "qwen3_5"`; the 3.6/3.8
                // spellings are only here for retagged third-party repacks.
                "qwen3_5" | "qwen3_5_moe" | "qwen3.5" | "qwen3_6" | "qwen3.6" | "qwen3_8"
                | "qwen3.8" => {
                    return if config.vision_config.is_some() {
                        ModelType::Qwen3_5VL
                    } else {
                        ModelType::Qwen3_5
                    };
                },
                "qwen4_exp" | "qwen4_exp_text" => return ModelType::Qwen4Exp,
                "minicpmv4_6" | "minicpmv4.6" | "minicpmv4_7" | "minicpmv4.7" => {
                    return ModelType::MinicpmV46;
                },
                "inkling2_loop" | "inkling2" => return ModelType::Inkling2,
                "minicpmo" => return ModelType::MiniCpmODuplex,
                "qwen3_tts" | "qwen3tts" => return ModelType::Qwen3TTS,
                "qwen3_asr" | "qwen3asr" => return ModelType::Qwen3ASR,
                "style_text_to_speech_2" => return ModelType::Kokoro,
                "kugelaudio" => return ModelType::KugelAudio,
                m if m.contains("hunyuan") => return ModelType::HunyuanDense,
                m if m.contains("paddleocr") => return ModelType::PaddleOcrVl,
                _ => {},
            }
        }

        // 2. Check `architectures` field
        if let Some(ref archs) = config.architectures {
            for arch in archs {
                let a = arch.to_lowercase();
                if a.contains("paddleocr") {
                    return ModelType::PaddleOcrVl;
                }
                if a.contains("hunyuan") {
                    return ModelType::HunyuanDense;
                }
                if a.contains("gemma4") {
                    return ModelType::Gemma4;
                }
                if a.contains("minicpmv4_6") || a.contains("minicpmv4_7") {
                    return ModelType::MinicpmV46;
                }
                // Checked before any bare "minicpm" fallback would exist —
                // "MiniCPMO" is architecturally distinctive (real HF
                // architectures value on the checkpoint).
                if a.contains("minicpmo") {
                    return ModelType::MiniCpmODuplex;
                }
                if a.contains("qwen4exp") || a.contains("qwen4_exp") {
                    return ModelType::Qwen4Exp;
                }
                if a.contains("qwen3ttsforconditional") || a.contains("qwen3_tts") {
                    return ModelType::Qwen3TTS;
                }
                if a.contains("qwen3asrforconditional") || a.contains("qwen3_asr") {
                    return ModelType::Qwen3ASR;
                }
                if a.contains("kugelaudioforconditional") {
                    return ModelType::KugelAudio;
                }
                // Qwen3_5ForConditionalGeneration is the multimodal class;
                // Qwen3_5ForCausalLM (or any other Qwen3_5*) is text-only.
                if a.contains("qwen3_5forconditional") || a.contains("qwen3.5forconditional") {
                    return ModelType::Qwen3_5VL;
                }
                if a.contains("qwen3_5") || a.contains("qwen3.5") {
                    return ModelType::Qwen3_5;
                }
                // Qwen 3.6 / 3.8 reuse the Qwen3_5 classes upstream, so these
                // only fire for repacks that renamed `architectures`.
                if a.contains("qwen3_6forconditional")
                    || a.contains("qwen3.6forconditional")
                    || a.contains("qwen3_8forconditional")
                    || a.contains("qwen3.8forconditional")
                {
                    return ModelType::Qwen3_5VL;
                }
                if a.contains("qwen3_6")
                    || a.contains("qwen3.6")
                    || a.contains("qwen3_8")
                    || a.contains("qwen3.8")
                {
                    return ModelType::Qwen3_5;
                }
                if a.contains("qwen3moeforcausallm") {
                    return ModelType::Qwen3;
                }
                if a.contains("qwen3") {
                    return ModelType::Qwen3;
                }
                if a.contains("qwen2") {
                    return ModelType::Qwen25;
                }
            }
        }
    }

    // 3. Check params.json (Mistral-style config, e.g. Voxtral)
    let params_path = if path.is_file() {
        path.parent().map(|p| p.join("params.json"))
    } else {
        Some(path.join("params.json"))
    };
    if let Some(params_path) = params_path
        && let Ok(data) = std::fs::read(&params_path)
        && let Ok(config) = serde_json::from_slice::<MistralConfig>(&data)
        && let Some(ref mt) = config.model_type
        && mt == "voxtral_tts"
    {
        return ModelType::VoxtralTTS;
    }

    // 4. Heuristic: check the model path name
    let path_lower = model_path.to_lowercase();
    if path_lower.contains("voxtral") {
        ModelType::VoxtralTTS
    } else if path_lower.contains("kokoro") {
        ModelType::Kokoro
    } else if path_lower.contains("voxcpm") {
        ModelType::VoxCpm2
    } else if path_lower.contains("kugelaudio") {
        ModelType::KugelAudio
    } else if path_lower.contains("paddleocr") {
        ModelType::PaddleOcrVl
    } else if path_lower.contains("gemma4") || path_lower.contains("gemma-4") {
        ModelType::Gemma4
    } else if path_lower.contains("hunyuan") {
        ModelType::HunyuanDense
    } else if path_lower.contains("minicpm-v") || path_lower.contains("minicpmv") {
        // Checked before the bare "minicpm" branch below — "MiniCPM-V-4.6"
        // contains "minicpm" too, and would otherwise be mis-claimed by the
        // Minicpm5 fallback.
        ModelType::MinicpmV46
    } else if path_lower.contains("minicpm-o") || path_lower.contains("minicpmo") {
        // Same reasoning as MiniCPM-V-4.6 above — checked before the bare
        // "minicpm" fallback.
        ModelType::MiniCpmODuplex
    } else if path_lower.contains("minicpm") {
        // MiniCPM5's config.json is a plain `LlamaForCausalLM`
        // (model_type/architectures give no distinctive signal), so this
        // path-name heuristic is the only auto-detect route; use
        // `--model-type minicpm5` explicitly for renamed directories.
        ModelType::Minicpm5
    } else if path_lower.contains("qwen3-tts")
        || path_lower.contains("qwen3_tts")
        || path_lower.contains("qwen3tts")
    {
        ModelType::Qwen3TTS
    } else if path_lower.contains("qwen3-asr")
        || path_lower.contains("qwen3_asr")
        || path_lower.contains("qwen3asr")
    {
        ModelType::Qwen3ASR
    } else if QWEN3_5_FAMILY_VL_MARKERS
        .iter()
        .any(|m| path_lower.contains(m))
    {
        // Checked before the text-only branch below: "Qwen3.5-VL" contains
        // "qwen3.5" too, and would otherwise be claimed as text-only.
        ModelType::Qwen3_5VL
    } else if QWEN3_5_FAMILY_MARKERS
        .iter()
        .any(|m| path_lower.contains(m))
    {
        ModelType::Qwen3_5
    } else if path_lower.contains("qwen3") {
        ModelType::Qwen3
    } else if path_lower.contains("qwen2") || path_lower.contains("qwen25") {
        ModelType::Qwen25
    } else {
        tracing::warn!(
            "Could not auto-detect model type from '{model_path}', defaulting to Qwen25"
        );
        ModelType::Qwen25
    }
}

/// Whether `model_path`'s checkpoint uses Qwen3-Coder's XML tool-call
/// skeleton (`<tool_call>\n<function=NAME>...`) rather than plain Qwen3's
/// JSON tool-call format (`<tool_call>\n{"name": ...}`). Both ship as
/// [`ModelType::Qwen3`] since they share architecture; only the raw
/// `model_type`/`general.architecture` string (`"qwen3moe"` vs `"qwen3"`)
/// tells them apart. Used to gate the tool-call skeleton grammar, since
/// applying it to a plain-Qwen3 checkpoint would corrupt its (already
/// well-formed) JSON tool calls.
#[must_use]
pub fn uses_xml_tool_format(model_path: &str) -> bool {
    let path = Path::new(model_path);

    let config_path = if path.is_file() {
        path.parent().map(|p| p.join("config.json"))
    } else {
        Some(path.join("config.json"))
    };
    if let Some(config_path) = config_path
        && let Ok(data) = std::fs::read(&config_path)
        && let Ok(config) = serde_json::from_slice::<HfConfig>(&data)
        && let Some(ref mt) = config.model_type
    {
        return mt.eq_ignore_ascii_case("qwen3moe");
    }

    // GGUF conversions carry the same "qwen3moe" architecture tag in place
    // of a `config.json` `model_type` field.
    if path.is_file()
        && path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        && let Ok(mmap) = crane_core::quantized::gguf_file::mmap_gguf_file(path)
        && let Ok(ct) = crane_core::quantized::extended_gguf::read_content_lenient(mmap.as_ref())
        && let Some(arch) = ct.metadata.get("general.architecture")
        && let Ok(arch) = arch.to_string()
    {
        return arch.eq_ignore_ascii_case("qwen3moe");
    }

    false
}

/// Path-name markers for the Qwen 3.5 family. Qwen 3.6 and 3.8 are the same
/// architecture (see `crane_core::models::qwen3_5`), so they route here too —
/// without these, `Qwen3.8-27B-GGUF/` falls through to the bare `qwen3` branch
/// and loads as a plain Qwen3.
const QWEN3_5_FAMILY_MARKERS: &[&str] = &[
    "qwen3.5", "qwen3_5", "qwen35", "qwen3.6", "qwen3_6", "qwen36", "qwen3.8", "qwen3_8", "qwen38",
];

/// VL spellings of [`QWEN3_5_FAMILY_MARKERS`], checked first since every one of
/// these also contains its text-only marker as a substring.
const QWEN3_5_FAMILY_VL_MARKERS: &[&str] = &[
    "qwen3.5-vl",
    "qwen3.5_vl",
    "qwen3_5_vl",
    "qwen35_vl",
    "qwen3.6-vl",
    "qwen3.6_vl",
    "qwen3_6_vl",
    "qwen36_vl",
    "qwen3.8-vl",
    "qwen3.8_vl",
    "qwen3_8_vl",
    "qwen38_vl",
];

/// Read `general.architecture` from a `.gguf` file's header.
fn detect_from_gguf_header(path: &Path) -> Option<ModelType> {
    let is_gguf = path.is_file()
        && path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    if !is_gguf {
        return None;
    }
    // Use Crane's extended parser here as well as in the model loader. A
    // direct Candle parse rejects Prism's PTQ1_0/PQ2_0 tensor ids before we
    // can read `general.architecture`, causing `--model-type auto` to route a
    // Bonsai GGUF to the fallback backend.
    let mmap = crane_core::quantized::gguf_file::mmap_gguf_file(path).ok()?;
    let (ct, _) = crane_core::quantized::extended_gguf::read_content(mmap.as_ref()).ok()?;
    let arch = ct
        .metadata
        .get("general.architecture")?
        .to_string()
        .ok()?
        .to_lowercase();
    match arch.as_str() {
        // llama.cpp writes "qwen35" for Qwen 3.5, 3.6 and 3.8 alike; the
        // 36/38 spellings guard against a future converter renaming it.
        // "qwen35moe" is the MoE variant (e.g. Ornith-1.5-35B-A3B), which the
        // same loader handles: experts are detected per layer.
        "qwen35" | "qwen35moe" | "qwen3_5" | "qwen3.5" | "qwen36" | "qwen3_6" | "qwen3.6"
        | "qwen38" | "qwen3_8" | "qwen3.8" => {
            // MiniCPM-V's LLM is a plain `qwen35` GGUF; only the sibling
            // mmproj says it is a vision model.
            if has_minicpmv_mmproj(path) {
                Some(ModelType::MinicpmV46)
            } else {
                Some(ModelType::Qwen3_5)
            }
        },
        "qwen3" | "qwen3moe" => Some(ModelType::Qwen3),
        "qwen4exp" => Some(ModelType::Qwen4Exp),
        "inkling2_loop" | "inkling2" => Some(ModelType::Inkling2),
        "qwen2" => Some(ModelType::Qwen25),
        a if a.starts_with("hunyuan") => Some(ModelType::HunyuanDense),
        // Deliberately specific (not bare "llama") — MiniCPM5 GGUF
        // conversions may use "llama" as `general.architecture` since the
        // checkpoint itself is architecturally plain Llama, in which case
        // this won't fire and `--model-type minicpm5` is required instead.
        a if a.starts_with("minicpm") => Some(ModelType::Minicpm5),
        a if a.starts_with("gemma") => Some(ModelType::Gemma4),
        other => {
            tracing::warn!("Unrecognized GGUF architecture '{other}'");
            None
        },
    }
}

/// Whether a `mmproj*.gguf` beside `llm_gguf` is a MiniCPM-V projector
/// (`clip.projector_type` starting with `minicpmv`).
fn has_minicpmv_mmproj(llm_gguf: &Path) -> bool {
    let Some(dir) = llm_gguf.parent() else {
        return false;
    };
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries.filter_map(Result::ok).any(|e| {
        let name = e.file_name().to_string_lossy().to_lowercase();
        if !(name.starts_with("mmproj") && name.ends_with(".gguf")) {
            return false;
        }
        let Ok(mmap) = crane_core::quantized::gguf_file::mmap_gguf_file(e.path()) else {
            return false;
        };
        crane_core::quantized::extended_gguf::read_content_lenient(mmap.as_ref())
            .ok()
            .and_then(|ct| {
                ct.metadata
                    .get("clip.projector_type")
                    .and_then(|v| v.to_string().ok().cloned())
            })
            .is_some_and(|t| t.starts_with("minicpmv"))
    })
}

// ─────────────────────────────────────────────────────────────
//  Factory
// ─────────────────────────────────────────────────────────────

/// Resolve `ModelType::Auto` to a concrete type.
fn resolve(model_type: ModelType, model_path: &str) -> ModelType {
    if model_type == ModelType::Auto {
        detect_model_type(model_path)
    } else {
        model_type
    }
}

/// Create a model backend.
///
/// `quant` requests in-situ quantization of a safetensors checkpoint (e.g.
/// `q4k`, `q8_0`); only backends that support it accept the flag.
/// `devices.expert` and `promotion` are Qwen3-specific `MoE` expert
/// placement inputs (see [`super::backend::Qwen3Backend::new`]); ignored by
/// every other backend, which uses `devices.main` for everything.
///
/// # Errors
///
/// Returns an error if `quant` is requested for a model other than
/// `qwen3_5`, if `quant` is not a recognized quantization type, if the
/// resolved model type is a VLM or TTS model (use the dedicated factory
/// function instead), if `qwen4_exp` is requested with a non-GGUF format, or
/// if the underlying backend fails to load the model from `model_path`.
pub fn create_backend(
    model_type: ModelType,
    model_path: &str,
    devices: &DeviceAssignment,
    dtype: &DType,
    format: ModelFormat,
    quant: Option<&str>,
    promotion: Option<&ExpertPromotionPolicy>,
    drafter: Option<&str>,
) -> Result<Box<dyn ModelBackend>> {
    let device = &devices.main;
    let model_type = resolve(model_type, model_path);
    tracing::info!("Creating backend: {:?}", model_type);

    if quant.is_some() && model_type != ModelType::Qwen3_5 {
        anyhow::bail!(
            "--quant (in-situ quantization) is currently only supported for qwen3_5 models; \
             for other models use a GGUF checkpoint with --format gguf"
        );
    }

    // Speculative decoding is opt-in (`--dspark`) and only some models have
    // a drafter; say so rather than silently decoding plainly.
    if drafter.is_some() && model_type != ModelType::Inkling2 {
        tracing::warn!(
            "--dspark is not supported for {} on this path; decoding without speculation",
            model_type.display_name()
        );
    }

    match model_type {
        ModelType::HunyuanDense => {
            let hy_fmt = match format {
                ModelFormat::Safetensors => {
                    crane_core::models::hunyuan_dense::ModelFormat::Safetensors
                },
                ModelFormat::Gguf => crane_core::models::hunyuan_dense::ModelFormat::Gguf,
                ModelFormat::Auto => crane_core::models::hunyuan_dense::ModelFormat::Auto,
            };
            Ok(Box::new(HunyuanBackend::new(
                model_path, device, dtype, hy_fmt,
            )?))
        },
        ModelType::Gemma4 => {
            let g4_fmt = match format {
                ModelFormat::Safetensors => crane_core::models::gemma4::ModelFormat::Safetensors,
                ModelFormat::Gguf => crane_core::models::gemma4::ModelFormat::Gguf,
                ModelFormat::Auto => crane_core::models::gemma4::ModelFormat::Auto,
            };
            Ok(Box::new(Gemma4Backend::new(
                model_path, device, dtype, g4_fmt,
            )?))
        },
        ModelType::Minicpm5 => {
            let mc_fmt = match format {
                ModelFormat::Safetensors => crane_core::models::minicpm5::ModelFormat::Safetensors,
                ModelFormat::Gguf => crane_core::models::minicpm5::ModelFormat::Gguf,
                ModelFormat::Auto => crane_core::models::minicpm5::ModelFormat::Auto,
            };
            Ok(Box::new(Minicpm5Backend::new(
                model_path, device, dtype, mc_fmt,
            )?))
        },
        ModelType::Qwen25 => Ok(Box::new(Qwen25Backend::new(model_path, device, dtype)?)),
        ModelType::Qwen3 => Ok(Box::new(Qwen3Backend::new(
            model_path, devices, dtype, promotion,
        )?)),
        ModelType::Qwen3_5 => {
            let quant = quant
                .map(crane_core::ops::linear::parse_quant_dtype)
                .transpose()?;
            let q35_fmt = match format {
                ModelFormat::Safetensors => crane_core::models::qwen3_5::ModelFormat::Safetensors,
                ModelFormat::Gguf => crane_core::models::qwen3_5::ModelFormat::Gguf,
                ModelFormat::Auto => crane_core::models::qwen3_5::ModelFormat::Auto,
            };
            Ok(Box::new(Qwen3_5Backend::new_with_options(
                model_path, device, dtype, q35_fmt, quant,
            )?))
        },
        ModelType::Qwen4Exp => {
            if format == ModelFormat::Safetensors {
                anyhow::bail!("qwen4_exp is only supported from GGUF (pass the first shard)");
            }
            Ok(Box::new(Qwen4ExpBackend::new(model_path, device)?))
        },
        ModelType::Inkling2 => {
            if format == ModelFormat::Safetensors {
                anyhow::bail!("inkling2 is only supported from GGUF");
            }
            Ok(Box::new(Inkling2Backend::new(model_path, device, drafter)?))
        },
        ModelType::PaddleOcrVl => {
            anyhow::bail!(
                "PaddleOCR-VL is a VLM model — use create_vlm_model() instead of create_backend()"
            )
        },
        ModelType::Gemma4VL => {
            anyhow::bail!(
                "Gemma4-VL is a VLM model — use the VLM endpoint instead of create_backend()"
            )
        },
        ModelType::Qwen3_5VL => {
            anyhow::bail!(
                "Qwen3_5-VL is a VLM model — use the Qwen3_5-VL endpoint instead of \
                 create_backend(), or pass --text-only (or --model-type qwen3_5) to load the \
                 same checkpoint text-only (skips the vision tower's weights entirely, also \
                 unlocks --quant)"
            )
        },
        ModelType::MinicpmV46 => {
            anyhow::bail!(
                "MiniCPM-V-4.6 is a VLM model — use the MiniCPM-V-4.6 endpoint instead of create_backend()"
            )
        },
        ModelType::Qwen3TTS => {
            anyhow::bail!("Qwen3-TTS is a TTS model — use create_tts() instead of create_backend()")
        },
        ModelType::VoxtralTTS => {
            anyhow::bail!(
                "Voxtral-TTS is a TTS model — use create_tts() instead of create_backend()"
            )
        },
        ModelType::Kokoro => {
            anyhow::bail!("Kokoro is a TTS model — use create_tts() instead of create_backend()")
        },
        ModelType::VoxCpm2 => {
            anyhow::bail!("VoxCPM2 is a TTS model — use create_tts() instead of create_backend()")
        },
        ModelType::KugelAudio => {
            anyhow::bail!(
                "KugelAudio is a TTS model — use create_tts() instead of create_backend()"
            )
        },
        ModelType::Qwen3ASR => {
            anyhow::bail!(
                "Qwen3-ASR is an ASR model — use create_asr() instead of create_backend()"
            )
        },
        ModelType::MiniCpmODuplex => {
            anyhow::bail!(
                "MiniCPM-o is a full-duplex model — use the duplex WebSocket endpoint instead of create_backend()"
            )
        },
        ModelType::Auto => unreachable!(),
    }
}

/// Create a chat template processor for the given model.
pub fn create_chat_template(
    model_type: ModelType,
    model_path: &str,
) -> Box<dyn ChatTemplateProcessor> {
    let model_type = resolve(model_type, model_path);

    // `.gguf` files embed their own chat_template; pass the file path itself
    // so AutoTokenizer::from_pretrained dispatches to its GGUF reader. For
    // directory-style HF layouts (and for non-GGUF single files like a
    // standalone `tokenizer_config.json`) pass the path as-is so the parent
    // resolution can locate the template.
    let path = Path::new(model_path);
    let is_gguf = path.is_file()
        && path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    let template_target = if path.is_file() && !is_gguf {
        // Non-GGUF file: assume it's a `tokenizer_config.json` (or sibling
        // templates are alongside — nothing to resolve).
        model_path.to_string()
    } else if is_gguf {
        model_path.to_string()
    } else {
        // Directory: tokenizer_config.json + tokenizer.json live inside.
        model_path.to_string()
    };
    let model_path = template_target.as_str();

    match model_type {
        ModelType::HunyuanDense => {
            // Prefer jinja template from tokenizer_config.json if available.
            match AutoChatTemplate::new(model_path) {
                Ok(t) => Box::new(t),
                Err(_) => Box::new(HunyuanChatTemplate),
            }
        },
        _ => match AutoChatTemplate::new(model_path) {
            Ok(t) => Box::new(t),
            Err(e) => {
                tracing::warn!("Failed to load chat template: {e}; using Hunyuan fallback");
                Box::new(HunyuanChatTemplate)
            },
        },
    }
}

/// Create a PaddleOCR-VL model for VLM inference.
///
/// # Errors
///
/// Returns an error if the model fails to load from `model_path`.
pub fn create_vlm_model(
    model_path: &str,
    use_cpu: bool,
    use_bf16: bool,
) -> Result<crane_core::models::paddleocr_vl::PaddleOcrVL> {
    tracing::info!("Creating PaddleOCR-VL model from: {}", model_path);
    crane_core::models::paddleocr_vl::PaddleOcrVL::from_local(model_path, use_cpu, use_bf16)
}

/// Create a TTS model as a trait object.
///
/// Unified entrypoint for all TTS model types; the returned `Box<dyn Tts + Send>`
/// can be moved into a dedicated thread without model-specific branching.
/// `quant` requests in-situ quantization of a safetensors checkpoint; only
/// `KugelAudio` currently supports it, every other TTS model warns and
/// ignores it rather than failing to load an otherwise-valid checkpoint.
///
/// # Errors
///
/// Returns an error if `model_type` does not resolve to a TTS variant or the
/// model fails to load from `model_path`.
pub fn create_tts(
    model_type: ModelType,
    model_path: &str,
    device: &Device,
    dtype: &DType,
    voice_dir: Option<&std::path::Path>,
    quant: Option<&str>,
) -> Result<Box<dyn crane::audio::Tts + Send>> {
    tracing::info!(
        "Creating {} model from: {}",
        model_type.display_name(),
        model_path
    );
    if quant.is_some() && model_type != ModelType::KugelAudio {
        tracing::warn!(
            "--quant is not supported for {}; ignoring",
            model_type.display_name()
        );
    }
    match model_type {
        ModelType::Qwen3TTS => {
            let model = crane_core::models::qwen3_tts::Model::new(model_path, device, dtype)?;
            Ok(Box::new(model))
        },
        ModelType::VoxtralTTS => {
            let model = crane_core::models::voxtral_tts::Model::new(model_path, device, dtype)?;
            Ok(Box::new(model))
        },
        #[cfg(feature = "onnx")]
        ModelType::Kokoro => create_kokoro_tts(model_path, device, dtype),
        #[cfg(not(feature = "onnx"))]
        ModelType::Kokoro => anyhow::bail!("Kokoro TTS requires the 'onnx' feature"),
        ModelType::VoxCpm2 => {
            let model = crane_core::models::voxcpm2::VoxCpm2Model::new(model_path, device, dtype)?;
            let tts = crane::audio::VoxCpm2Tts::new(
                model,
                std::path::Path::new(model_path),
                voice_dir,
                device,
            )?;
            Ok(Box::new(tts))
        },
        ModelType::KugelAudio => {
            let quant = quant
                .map(crane_core::ops::linear::parse_ggml_dtype)
                .transpose()?;
            let model =
                crane_core::models::kugelaudio::KugelAudioModel::from_pretrained_with_quant(
                    model_path, device, *dtype, quant,
                )?;
            Ok(Box::new(model))
        },
        other => anyhow::bail!("{other:?} is not a TTS model type"),
    }
}

/// Builds a [`crane::audio::KokoroTts`] from `model_path`.
///
/// `--model-path` points at the Kokoro model directory itself (`config.json`,
/// `tokenizer.json`, `onnx/`, `voices/`); G2P assets are located at
/// `{model_path}/g2p/`, following Moonshine's per-language directory layout
/// (see [`crane_core::models::g2p::MoonshineG2p::from_g2p_dir`]). A real
/// deployment symlinks or copies its G2P data there, e.g. after running
/// `crane-model-download`'s `g2p-lexicons` and `g2p-oov-en-us` targets:
///
/// ```text
/// ln -s /path/to/g2p/g2p-lexicons <model_path>/g2p
/// ```
///
/// # Errors
///
/// Returns an error if the Kokoro model fails to load, or if
/// `{model_path}/g2p/en_us/dict_filtered_heteronyms.tsv` is missing or
/// malformed.
#[cfg(feature = "onnx")]
fn create_kokoro_tts(
    model_path: &str,
    device: &Device,
    dtype: &DType,
) -> Result<Box<dyn crane::audio::Tts + Send>> {
    let model = crane_core::models::kokoro_tts::Model::new(model_path, device, dtype)?;

    let g2p_dir = Path::new(model_path).join("g2p");
    let phonemizer = crane_core::models::g2p::MoonshineG2p::from_g2p_dir(&g2p_dir)
        .with_context(|| format!("loading Kokoro G2P assets from {}", g2p_dir.display()))?;

    Ok(Box::new(crane::audio::KokoroTts::new(
        model,
        Box::new(phonemizer),
    )))
}

/// Create an ASR model as a trait object.
///
/// Unified entrypoint for all ASR model types; the returned `Box<dyn Asr + Send>`
/// can be moved into a dedicated thread without model-specific branching.
///
/// # Errors
///
/// Returns an error if `model_type` does not resolve to an ASR variant or the
/// model fails to load from `model_path`.
pub fn create_asr(
    model_type: ModelType,
    model_path: &str,
    device: &Device,
    dtype: &DType,
) -> Result<Box<dyn crane::audio::Asr + Send>> {
    tracing::info!(
        "Creating {} model from: {}",
        model_type.display_name(),
        model_path
    );
    match model_type {
        ModelType::Qwen3ASR => {
            let model = crane_core::models::qwen3_asr::Model::new(model_path, device, dtype)?;
            Ok(Box::new(model))
        },
        other => anyhow::bail!("{other:?} is not an ASR model type"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "needs a local Prism ternary GGUF (CRANE_TERNARY_GGUF)"]
    fn detect_prism_ternary_gguf_from_extended_header() {
        let path = std::env::var("CRANE_TERNARY_GGUF").expect("set CRANE_TERNARY_GGUF");
        assert_eq!(detect_model_type(&path), ModelType::Qwen3_5);
    }

    // ── ModelType::from_str ──

    #[test]
    fn model_type_from_str_hunyuan_variants() {
        assert_eq!(ModelType::from_str("hunyuan"), ModelType::HunyuanDense);
        assert_eq!(
            ModelType::from_str("hunyuan_dense"),
            ModelType::HunyuanDense
        );
        assert_eq!(ModelType::from_str("hunyuandense"), ModelType::HunyuanDense);
        assert_eq!(ModelType::from_str("HUNYUAN"), ModelType::HunyuanDense);
    }

    #[test]
    fn model_type_from_str_qwen_variants() {
        assert_eq!(ModelType::from_str("qwen25"), ModelType::Qwen25);
        assert_eq!(ModelType::from_str("qwen2.5"), ModelType::Qwen25);
        assert_eq!(ModelType::from_str("qwen2"), ModelType::Qwen25);
        assert_eq!(ModelType::from_str("QWEN2"), ModelType::Qwen25);
        assert_eq!(ModelType::from_str("qwen3"), ModelType::Qwen3);
        assert_eq!(ModelType::from_str("QWEN3"), ModelType::Qwen3);
        assert_eq!(ModelType::from_str("qwen3moe"), ModelType::Qwen3);
        assert_eq!(ModelType::from_str("QWEN3MOE"), ModelType::Qwen3);
    }

    #[test]
    fn detect_from_config_json_model_type_qwen3moe() {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("config.json");
        std::fs::write(&config, r#"{"model_type": "qwen3moe"}"#).unwrap();
        let result = detect_model_type(dir.path().to_str().unwrap());
        assert_eq!(result, ModelType::Qwen3);
    }

    // ── uses_xml_tool_format ──

    #[test]
    fn uses_xml_tool_format_true_for_qwen3moe() {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("config.json");
        std::fs::write(&config, r#"{"model_type": "qwen3moe"}"#).unwrap();
        assert!(uses_xml_tool_format(dir.path().to_str().unwrap()));
    }

    #[test]
    fn uses_xml_tool_format_false_for_plain_qwen3() {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("config.json");
        std::fs::write(&config, r#"{"model_type": "qwen3"}"#).unwrap();
        assert!(!uses_xml_tool_format(dir.path().to_str().unwrap()));
    }

    #[test]
    fn uses_xml_tool_format_false_when_no_config() {
        let dir = tempfile::tempdir().unwrap();
        assert!(!uses_xml_tool_format(dir.path().to_str().unwrap()));
    }

    #[test]
    fn model_type_from_str_minicpm5_variants() {
        assert_eq!(ModelType::from_str("minicpm5"), ModelType::Minicpm5);
        assert_eq!(ModelType::from_str("minicpm-5"), ModelType::Minicpm5);
        assert_eq!(ModelType::from_str("minicpm_5"), ModelType::Minicpm5);
        assert_eq!(ModelType::from_str("minicpm"), ModelType::Minicpm5);
        assert_eq!(ModelType::from_str("MINICPM5"), ModelType::Minicpm5);
    }

    #[test]
    fn model_type_from_str_minicpm_v46_variants() {
        assert_eq!(ModelType::from_str("minicpmv46"), ModelType::MinicpmV46);
        assert_eq!(ModelType::from_str("minicpmv4.6"), ModelType::MinicpmV46);
        assert_eq!(ModelType::from_str("minicpmv4_6"), ModelType::MinicpmV46);
        assert_eq!(ModelType::from_str("minicpm-v4.6"), ModelType::MinicpmV46);
        assert_eq!(ModelType::from_str("MINICPMV4_6"), ModelType::MinicpmV46);
    }

    #[test]
    fn model_type_from_str_minicpm_v47_variants() {
        for s in [
            "minicpmv47",
            "minicpmv4.7",
            "minicpmv4_7",
            "minicpm-v4.7",
            "MiniCPM-V-4.7",
        ] {
            assert_eq!(ModelType::from_str(s), ModelType::MinicpmV46, "{s}");
        }
    }

    #[test]
    fn detect_from_config_json_minicpmv4_7() {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("config.json");
        std::fs::write(&config, r#"{"model_type": "minicpmv4_7"}"#).unwrap();
        assert_eq!(
            detect_model_type(dir.path().to_str().unwrap()),
            ModelType::MinicpmV46
        );
        std::fs::write(
            &config,
            r#"{"architectures": ["MiniCPMV4_7ForConditionalGeneration"]}"#,
        )
        .unwrap();
        assert_eq!(
            detect_model_type(dir.path().to_str().unwrap()),
            ModelType::MinicpmV46
        );
    }

    #[test]
    fn model_type_is_vlm_includes_minicpm_v46() {
        assert!(ModelType::MinicpmV46.is_vlm());
        assert!(!ModelType::Minicpm5.is_vlm());
    }

    #[test]
    fn detect_from_config_json_model_type_minicpmv4_6() {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("config.json");
        std::fs::write(&config, r#"{"model_type": "minicpmv4_6"}"#).unwrap();
        let result = detect_model_type(dir.path().to_str().unwrap());
        assert_eq!(result, ModelType::MinicpmV46);
    }

    #[test]
    fn detect_from_config_json_architectures_minicpmv4_6() {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("config.json");
        std::fs::write(
            &config,
            r#"{"architectures": ["MiniCPMV4_6ForConditionalGeneration"]}"#,
        )
        .unwrap();
        let result = detect_model_type(dir.path().to_str().unwrap());
        assert_eq!(result, ModelType::MinicpmV46);
    }

    #[test]
    fn detect_path_heuristic_minicpm_v46_not_claimed_by_minicpm5() {
        let result = detect_model_type("/models/MiniCPM-V-4.6");
        assert_eq!(result, ModelType::MinicpmV46);
    }

    #[test]
    fn model_type_from_str_minicpmo_variants() {
        assert_eq!(ModelType::from_str("minicpmo"), ModelType::MiniCpmODuplex);
        assert_eq!(ModelType::from_str("minicpm-o"), ModelType::MiniCpmODuplex);
        assert_eq!(
            ModelType::from_str("minicpm_o_duplex"),
            ModelType::MiniCpmODuplex
        );
        assert_eq!(ModelType::from_str("MINICPMO"), ModelType::MiniCpmODuplex);
    }

    #[test]
    fn model_type_is_duplex_includes_minicpmo() {
        assert!(ModelType::MiniCpmODuplex.is_duplex());
        assert!(!ModelType::MinicpmV46.is_duplex());
        assert!(!ModelType::Minicpm5.is_duplex());
    }

    #[test]
    fn detect_from_config_json_model_type_minicpmo() {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("config.json");
        std::fs::write(&config, r#"{"model_type": "minicpmo"}"#).unwrap();
        let result = detect_model_type(dir.path().to_str().unwrap());
        assert_eq!(result, ModelType::MiniCpmODuplex);
    }

    #[test]
    fn detect_from_config_json_architectures_minicpmo() {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("config.json");
        std::fs::write(&config, r#"{"architectures": ["MiniCPMO"]}"#).unwrap();
        let result = detect_model_type(dir.path().to_str().unwrap());
        assert_eq!(result, ModelType::MiniCpmODuplex);
    }

    #[test]
    fn detect_path_heuristic_minicpmo_not_claimed_by_minicpm5() {
        let result = detect_model_type("/models/MiniCPM-o-4_5");
        assert_eq!(result, ModelType::MiniCpmODuplex);
    }

    #[test]
    fn model_type_from_str_voxtral_variants() {
        assert_eq!(ModelType::from_str("voxtral_tts"), ModelType::VoxtralTTS);
        assert_eq!(ModelType::from_str("voxtral-tts"), ModelType::VoxtralTTS);
        assert_eq!(ModelType::from_str("voxtral"), ModelType::VoxtralTTS);
        assert_eq!(ModelType::from_str("voxtral_4b"), ModelType::VoxtralTTS);
        assert_eq!(ModelType::from_str("VOXTRAL"), ModelType::VoxtralTTS);
    }

    #[test]
    fn model_type_from_str_kokoro_variants() {
        assert_eq!(ModelType::from_str("kokoro"), ModelType::Kokoro);
        assert_eq!(ModelType::from_str("kokoro_tts"), ModelType::Kokoro);
        assert_eq!(ModelType::from_str("kokoro-tts"), ModelType::Kokoro);
        assert_eq!(ModelType::from_str("kokoro-82m"), ModelType::Kokoro);
        assert_eq!(ModelType::from_str("KOKORO"), ModelType::Kokoro);
    }

    #[test]
    fn model_type_from_str_voxcpm2_variants() {
        assert_eq!(ModelType::from_str("voxcpm2"), ModelType::VoxCpm2);
        assert_eq!(ModelType::from_str("voxcpm-2"), ModelType::VoxCpm2);
        assert_eq!(ModelType::from_str("voxcpm_2"), ModelType::VoxCpm2);
        assert_eq!(ModelType::from_str("voxcpm"), ModelType::VoxCpm2);
        assert_eq!(ModelType::from_str("VOXCPM2"), ModelType::VoxCpm2);
    }

    #[test]
    fn model_type_is_tts_includes_voxcpm2() {
        assert!(ModelType::VoxCpm2.is_tts());
    }

    #[test]
    fn detect_from_config_json_singular_architecture_voxcpm2() {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("config.json");
        std::fs::write(&config, r#"{"architecture": "voxcpm2"}"#).unwrap();
        let result = detect_model_type(dir.path().to_str().unwrap());
        assert_eq!(result, ModelType::VoxCpm2);
    }

    #[test]
    fn detect_path_heuristic_voxcpm2() {
        let result = detect_model_type("/models/VoxCPM2");
        assert_eq!(result, ModelType::VoxCpm2);
    }

    #[test]
    fn model_type_from_str_kugelaudio_variants() {
        assert_eq!(ModelType::from_str("kugelaudio"), ModelType::KugelAudio);
        assert_eq!(ModelType::from_str("kugel_audio"), ModelType::KugelAudio);
        assert_eq!(ModelType::from_str("kugel-audio"), ModelType::KugelAudio);
        assert_eq!(ModelType::from_str("kugel"), ModelType::KugelAudio);
        assert_eq!(ModelType::from_str("KUGELAUDIO"), ModelType::KugelAudio);
    }

    #[test]
    fn model_type_is_tts_includes_kugelaudio() {
        assert!(ModelType::KugelAudio.is_tts());
    }

    #[test]
    fn detect_from_config_json_model_type_kugelaudio() {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("config.json");
        std::fs::write(&config, r#"{"model_type": "kugelaudio"}"#).unwrap();
        let result = detect_model_type(dir.path().to_str().unwrap());
        assert_eq!(result, ModelType::KugelAudio);
    }

    #[test]
    fn detect_from_config_json_architectures_kugelaudio() {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("config.json");
        std::fs::write(
            &config,
            r#"{"architectures": ["KugelAudioForConditionalGeneration"]}"#,
        )
        .unwrap();
        let result = detect_model_type(dir.path().to_str().unwrap());
        assert_eq!(result, ModelType::KugelAudio);
    }

    #[test]
    fn detect_path_heuristic_kugelaudio() {
        let result = detect_model_type("/models/kugelaudio-0-open");
        assert_eq!(result, ModelType::KugelAudio);
    }

    #[test]
    fn model_type_from_str_auto_fallback() {
        assert_eq!(ModelType::from_str("auto"), ModelType::Auto);
        assert_eq!(ModelType::from_str("unknown"), ModelType::Auto);
        assert_eq!(ModelType::from_str(""), ModelType::Auto);
    }

    #[test]
    fn model_type_is_tts() {
        assert!(ModelType::Qwen3TTS.is_tts());
        assert!(ModelType::VoxtralTTS.is_tts());
        assert!(ModelType::Kokoro.is_tts());
        assert!(ModelType::KugelAudio.is_tts());
        assert!(!ModelType::Qwen3.is_tts());
    }

    #[test]
    fn model_type_from_str_asr_variants() {
        assert_eq!(ModelType::from_str("qwen3_asr"), ModelType::Qwen3ASR);
        assert_eq!(ModelType::from_str("qwen3asr"), ModelType::Qwen3ASR);
        assert_eq!(ModelType::from_str("qwen3-asr"), ModelType::Qwen3ASR);
        assert_eq!(ModelType::from_str("asr"), ModelType::Qwen3ASR);
        assert_eq!(ModelType::from_str("ASR"), ModelType::Qwen3ASR);
    }

    #[test]
    fn model_type_is_asr() {
        assert!(ModelType::Qwen3ASR.is_asr());
        assert!(!ModelType::Qwen3.is_asr());
        assert!(!ModelType::Qwen3TTS.is_asr());
    }

    #[test]
    fn model_type_display_name() {
        assert_eq!(ModelType::Auto.display_name(), "auto");
        assert_eq!(ModelType::HunyuanDense.display_name(), "hunyuan");
        assert_eq!(ModelType::Minicpm5.display_name(), "minicpm5");
        assert_eq!(ModelType::MinicpmV46.display_name(), "minicpmv4_6");
        assert_eq!(ModelType::MiniCpmODuplex.display_name(), "minicpmo_duplex");
        assert_eq!(ModelType::Qwen25.display_name(), "qwen25");
        assert_eq!(ModelType::Qwen3.display_name(), "qwen3");
        assert_eq!(ModelType::Qwen3ASR.display_name(), "qwen3_asr");
    }

    // ── ModelFormat::from_str ──

    #[test]
    fn model_format_from_str() {
        assert_eq!(
            ModelFormat::from_str("safetensors"),
            ModelFormat::Safetensors
        );
        assert_eq!(
            ModelFormat::from_str("SAFETENSORS"),
            ModelFormat::Safetensors
        );
        assert_eq!(ModelFormat::from_str("gguf"), ModelFormat::Gguf);
        assert_eq!(ModelFormat::from_str("auto"), ModelFormat::Auto);
        assert_eq!(ModelFormat::from_str("unknown"), ModelFormat::Auto);
    }

    // ── detect_model_type with temp files ──

    #[test]
    fn detect_from_config_json_model_type_qwen2() {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("config.json");
        std::fs::write(&config, r#"{"model_type": "qwen2"}"#).unwrap();
        let result = detect_model_type(dir.path().to_str().unwrap());
        assert_eq!(result, ModelType::Qwen25);
    }

    #[test]
    fn detect_from_config_json_model_type_qwen4_exp() {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("config.json");
        std::fs::write(
            &config,
            r#"{"model_type": "qwen4_exp", "architectures": ["Qwen4ExpForConditionalGeneration"]}"#,
        )
        .unwrap();
        let result = detect_model_type(dir.path().to_str().unwrap());
        assert_eq!(result, ModelType::Qwen4Exp);
    }

    /// Build a minimal GGUF header: `(key, string value)` metadata pairs only.
    fn tiny_gguf(kv: &[(&str, &str)]) -> Vec<u8> {
        let mut file = b"GGUF".to_vec();
        file.extend(3u32.to_le_bytes());
        file.extend(0u64.to_le_bytes());
        file.extend((kv.len() as u64).to_le_bytes());
        for (k, v) in kv {
            file.extend((k.len() as u64).to_le_bytes());
            file.extend(k.as_bytes());
            file.extend(8u32.to_le_bytes());
            file.extend((v.len() as u64).to_le_bytes());
            file.extend(v.as_bytes());
        }
        file
    }

    /// MiniCPM-V's LLM GGUF is plain `qwen35`; a sibling MiniCPM-V mmproj is
    /// what routes it to the VLM loader. A text-only Qwen 3.5 GGUF, or one
    /// beside some other model's mmproj, stays `Qwen3_5`.
    #[test]
    fn detect_minicpm_v_gguf_via_sibling_mmproj() {
        let dir = tempfile::tempdir().unwrap();
        let llm = dir.path().join("MiniCPM-V-4_7-1B-Q8_0.gguf");
        std::fs::write(&llm, tiny_gguf(&[("general.architecture", "qwen35")])).unwrap();
        let path = llm.to_str().unwrap();
        assert_eq!(detect_model_type(path), ModelType::Qwen3_5);

        std::fs::write(
            dir.path().join("mmproj-other.gguf"),
            tiny_gguf(&[
                ("general.architecture", "clip"),
                ("clip.projector_type", "qwen3vl_merger"),
            ]),
        )
        .unwrap();
        assert_eq!(detect_model_type(path), ModelType::Qwen3_5);

        std::fs::write(
            dir.path().join("mmproj-model-f16.gguf"),
            tiny_gguf(&[
                ("general.architecture", "clip"),
                ("clip.projector_type", "minicpmv4_7"),
            ]),
        )
        .unwrap();
        assert_eq!(detect_model_type(path), ModelType::MinicpmV46);
    }

    /// Qwen 3.5 MoE (e.g. Ornith-1.5-35B-A3B): `qwen3_5_moe` in config.json,
    /// `qwen35moe` in a GGUF header; both load through the Qwen 3.5 backend.
    #[test]
    fn detect_qwen3_5_moe() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type": "qwen3_5_moe"}"#,
        )
        .unwrap();
        assert_eq!(
            detect_model_type(dir.path().to_str().unwrap()),
            ModelType::Qwen3_5
        );

        // The GGUF goes in a directory of its own so no config.json is consulted.
        let gguf_dir = tempfile::tempdir().unwrap();
        let gguf = gguf_dir.path().join("Ornith-1.5-35B-Q4_K_M.gguf");
        let mut file = b"GGUF".to_vec();
        file.extend(3u32.to_le_bytes());
        file.extend(0u64.to_le_bytes());
        file.extend(1u64.to_le_bytes());
        let key = b"general.architecture";
        file.extend((key.len() as u64).to_le_bytes());
        file.extend(key);
        file.extend(8u32.to_le_bytes());
        let value = b"qwen35moe";
        file.extend((value.len() as u64).to_le_bytes());
        file.extend(value);
        std::fs::write(&gguf, &file).unwrap();
        assert_eq!(
            detect_model_type(gguf.to_str().unwrap()),
            ModelType::Qwen3_5
        );

        // In a shared folder beside another checkpoint's vision config.json,
        // the GGUF's own header still decides (the VLM loader cannot read a
        // GGUF file).
        std::fs::write(
            gguf_dir.path().join("config.json"),
            r#"{"model_type": "qwen3_5_moe", "vision_config": {}}"#,
        )
        .unwrap();
        assert_eq!(
            detect_model_type(gguf.to_str().unwrap()),
            ModelType::Qwen3_5
        );
    }

    /// llama.cpp names the architecture `qwen4exp` in the GGUF header.
    #[test]
    fn detect_qwen4_exp_from_gguf_header() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("Model-00001-of-00002.gguf");
        let mut file = b"GGUF".to_vec();
        file.extend(3u32.to_le_bytes());
        file.extend(0u64.to_le_bytes()); // tensors
        file.extend(1u64.to_le_bytes()); // metadata
        let key = b"general.architecture";
        file.extend((key.len() as u64).to_le_bytes());
        file.extend(key);
        file.extend(8u32.to_le_bytes()); // string
        let value = b"qwen4exp";
        file.extend((value.len() as u64).to_le_bytes());
        file.extend(value);
        std::fs::write(&path, &file).unwrap();
        assert_eq!(
            detect_model_type(path.to_str().unwrap()),
            ModelType::Qwen4Exp
        );
        assert_eq!(ModelType::from_str("qwen4_exp"), ModelType::Qwen4Exp);
        assert_eq!(ModelType::Qwen4Exp.display_name(), "qwen4_exp");
    }

    /// llama.cpp names Inkling 2 Mini's architecture `inkling2_loop`.
    #[test]
    fn detect_inkling2_from_gguf_header() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("Inkling-2-Mini-UD-Q4_K_M.gguf");
        let mut file = b"GGUF".to_vec();
        file.extend(3u32.to_le_bytes());
        file.extend(0u64.to_le_bytes()); // tensors
        file.extend(1u64.to_le_bytes()); // metadata
        let key = b"general.architecture";
        file.extend((key.len() as u64).to_le_bytes());
        file.extend(key);
        file.extend(8u32.to_le_bytes()); // string
        let value = b"inkling2_loop";
        file.extend((value.len() as u64).to_le_bytes());
        file.extend(value);
        std::fs::write(&path, &file).unwrap();
        assert_eq!(
            detect_model_type(path.to_str().unwrap()),
            ModelType::Inkling2
        );
        assert_eq!(ModelType::from_str("inkling2"), ModelType::Inkling2);
        assert_eq!(ModelType::Inkling2.display_name(), "inkling2");
    }

    #[test]
    fn detect_from_config_json_model_type_qwen3() {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("config.json");
        std::fs::write(&config, r#"{"model_type": "qwen3"}"#).unwrap();
        let result = detect_model_type(dir.path().to_str().unwrap());
        assert_eq!(result, ModelType::Qwen3);
    }

    #[test]
    fn detect_from_config_json_model_type_qwen3_asr() {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("config.json");
        std::fs::write(&config, r#"{"model_type": "qwen3_asr"}"#).unwrap();
        let result = detect_model_type(dir.path().to_str().unwrap());
        assert_eq!(result, ModelType::Qwen3ASR);
    }

    #[test]
    fn detect_from_config_json_architectures_qwen3_asr() {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("config.json");
        std::fs::write(
            &config,
            r#"{"architectures": ["Qwen3ASRForConditionalGeneration"]}"#,
        )
        .unwrap();
        let result = detect_model_type(dir.path().to_str().unwrap());
        assert_eq!(result, ModelType::Qwen3ASR);
    }

    #[test]
    fn detect_path_heuristic_qwen3_asr() {
        let result = detect_model_type("/models/Qwen3-ASR-0.6B-hf");
        assert_eq!(result, ModelType::Qwen3ASR);
    }

    /// Qwen 3.6 / 3.8 are the Qwen 3.5 architecture and must not fall through
    /// to the bare `qwen3` branch of the path heuristic.
    #[test]
    fn detect_path_heuristic_qwen3_5_family() {
        for path in [
            "/models/Qwen3.5-4B-GGUF",
            "/models/Qwen3.6-27B",
            "/models/Qwen3.8-27B-GGUF",
            "/models/Qwen3_8-27B",
            "/models/qwen38-27b-q4_k_m",
        ] {
            assert_eq!(detect_model_type(path), ModelType::Qwen3_5, "path {path}");
        }
    }

    /// The VL markers are substrings-plus of the text-only ones, so ordering
    /// inside the heuristic decides these.
    #[test]
    fn detect_path_heuristic_qwen3_5_family_vl_beats_text() {
        for path in [
            "/models/Qwen3.5-VL-8B",
            "/models/Qwen3.8-VL-27B",
            "/models/qwen3_8_vl",
        ] {
            assert_eq!(detect_model_type(path), ModelType::Qwen3_5VL, "path {path}");
        }
    }

    /// The real Qwen 3.8-27B `config.json`: `model_type` is literally
    /// `qwen3_5`, and the vision block routes it to the VL backend.
    #[test]
    fn detect_from_config_json_qwen3_8_declares_qwen3_5() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type": "qwen3_5",
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "vision_config": {"depth": 27}}"#,
        )
        .unwrap();
        let result = detect_model_type(dir.path().to_str().unwrap());
        assert_eq!(result, ModelType::Qwen3_5VL);
    }

    #[test]
    fn model_type_from_str_qwen3_5_family_variants() {
        for s in [
            "qwen3.5", "qwen35", "qwen3.6", "qwen36", "qwen3.8", "qwen3_8", "QWEN3.8",
        ] {
            assert_eq!(ModelType::from_str(s), ModelType::Qwen3_5, "spelling {s}");
        }
        for s in ["qwen3_5_vl", "qwen3.8_vl", "qwen38_vl"] {
            assert_eq!(ModelType::from_str(s), ModelType::Qwen3_5VL, "spelling {s}");
        }
    }

    #[test]
    fn detect_from_config_json_architectures() {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("config.json");
        std::fs::write(&config, r#"{"architectures": ["HunyuanForCausalLM"]}"#).unwrap();
        let result = detect_model_type(dir.path().to_str().unwrap());
        assert_eq!(result, ModelType::HunyuanDense);
    }

    #[test]
    fn detect_from_config_json_architectures_qwen2() {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("config.json");
        std::fs::write(&config, r#"{"architectures": ["Qwen2ForCausalLM"]}"#).unwrap();
        let result = detect_model_type(dir.path().to_str().unwrap());
        assert_eq!(result, ModelType::Qwen25);
    }

    #[test]
    fn detect_from_config_json_architectures_qwen3() {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("config.json");
        std::fs::write(&config, r#"{"architectures": ["Qwen3ForCausalLM"]}"#).unwrap();
        let result = detect_model_type(dir.path().to_str().unwrap());
        assert_eq!(result, ModelType::Qwen3);
    }

    #[test]
    fn detect_from_config_json_architectures_qwen3moe() {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("config.json");
        std::fs::write(&config, r#"{"architectures": ["Qwen3MoeForCausalLM"]}"#).unwrap();
        let result = detect_model_type(dir.path().to_str().unwrap());
        assert_eq!(result, ModelType::Qwen3);
    }

    #[test]
    fn detect_path_heuristic_hunyuan() {
        let result = detect_model_type("/models/Hunyuan-Dense-7B");
        assert_eq!(result, ModelType::HunyuanDense);
    }

    #[test]
    fn detect_path_heuristic_minicpm5() {
        let result = detect_model_type("/models/MiniCPM5-1B");
        assert_eq!(result, ModelType::Minicpm5);
    }

    #[test]
    fn detect_from_config_json_llama_architecture_is_not_minicpm5() {
        // MiniCPM5's own config.json is a plain LlamaForCausalLM — verify
        // that alone does NOT get claimed by Minicpm5 (would misfire on
        // real Llama checkpoints). Falls through to the Qwen25 default
        // since there's no path-name signal in this temp dir.
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("config.json");
        std::fs::write(
            &config,
            r#"{"model_type": "llama", "architectures": ["LlamaForCausalLM"]}"#,
        )
        .unwrap();
        let result = detect_model_type(dir.path().to_str().unwrap());
        assert_ne!(result, ModelType::Minicpm5);
    }

    #[test]
    fn detect_path_heuristic_qwen3() {
        let result = detect_model_type("/models/Qwen3-8B");
        assert_eq!(result, ModelType::Qwen3);
    }

    #[test]
    fn detect_path_heuristic_qwen2() {
        let result = detect_model_type("/models/Qwen2.5-7B-Instruct");
        assert_eq!(result, ModelType::Qwen25);
    }

    #[test]
    fn detect_from_params_json_voxtral() {
        let dir = tempfile::tempdir().unwrap();
        let params = dir.path().join("params.json");
        std::fs::write(&params, r#"{"model_type": "voxtral_tts"}"#).unwrap();
        let result = detect_model_type(dir.path().to_str().unwrap());
        assert_eq!(result, ModelType::VoxtralTTS);
    }

    #[test]
    fn detect_path_heuristic_voxtral() {
        let result = detect_model_type("/models/Voxtral-4B-TTS-2603");
        assert_eq!(result, ModelType::VoxtralTTS);
    }

    #[test]
    fn detect_from_config_json_model_type_kokoro() {
        // Real onnx-community Kokoro exports carry only this one key — see
        // the "Local asset locations" note in the G2P design doc.
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("config.json");
        std::fs::write(&config, r#"{"model_type": "style_text_to_speech_2"}"#).unwrap();
        let result = detect_model_type(dir.path().to_str().unwrap());
        assert_eq!(result, ModelType::Kokoro);
    }

    #[test]
    fn detect_path_heuristic_kokoro() {
        let result = detect_model_type("/models/Kokoro-82M-v1.0-ONNX");
        assert_eq!(result, ModelType::Kokoro);
    }

    #[test]
    fn detect_fallback_unknown_defaults_to_qwen25() {
        // Temp dir with no config.json and no heuristic match.
        let dir = tempfile::tempdir().unwrap();
        let result = detect_model_type(dir.path().to_str().unwrap());
        assert_eq!(result, ModelType::Qwen25);
    }

    // ── resolve ──

    #[test]
    fn resolve_auto_delegates_to_detect() {
        let result = resolve(ModelType::Auto, "/models/Qwen3-8B");
        assert_eq!(result, ModelType::Qwen3);
    }

    #[test]
    fn resolve_explicit_type_is_passthrough() {
        let result = resolve(ModelType::HunyuanDense, "/models/whatever");
        assert_eq!(result, ModelType::HunyuanDense);
    }

    // ── text-only override for Qwen 3.5 / Ornith VL checkpoints ──

    #[test]
    fn detect_from_config_json_qwen3_5_with_vision_config_is_vl() {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("config.json");
        std::fs::write(&config, r#"{"model_type": "qwen3_5", "vision_config": {}}"#).unwrap();
        let result = detect_model_type(dir.path().to_str().unwrap());
        assert_eq!(result, ModelType::Qwen3_5VL);
    }

    /// `--model-type qwen3_5` is the "load text-only, skip the vision tower"
    /// switch for Qwen3.5-VL / Ornith checkpoints (same weights,
    /// `Qwen3_5TextModel::new` only ever reads `language_model.*` tensors).
    /// Unlike Gemma4 (`resolved_type` in crane-serve's `run()` auto-upgrades
    /// an explicit `gemma4` to `gemma4_vl` when the directory is VL), Qwen 3.5
    /// must NOT auto-upgrade an explicit `qwen3_5` — that would silently
    /// remove the only way to force the lighter, non-VLM load path.
    #[test]
    fn resolve_explicit_qwen3_5_is_not_upgraded_to_vl_even_with_vision_config() {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("config.json");
        std::fs::write(&config, r#"{"model_type": "qwen3_5", "vision_config": {}}"#).unwrap();
        let result = resolve(ModelType::Qwen3_5, dir.path().to_str().unwrap());
        assert_eq!(result, ModelType::Qwen3_5);
    }
}
