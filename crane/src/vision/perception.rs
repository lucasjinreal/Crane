//! Perception clients: SAM 3 (text-prompted instance segmentation) and
//! Depth Anything 3 (monocular depth + confidence).
//!
//! Both backends live behind a single [`PerceptionClient`] so they feel like
//! one crate:
//! - `PerceptionClient::sam3(config)` loads SAM 3 and exposes `.segment*()`
//!   (instance segmentation).
//! - `PerceptionClient::depth_anything3(config)` loads DA3 and exposes
//!   `.depth*()` (monocular depth + confidence).
//!
//! Thin SDK wrapper over the core model modules in `crane_core::models`,
//! following the same client pattern as the other `crane::vision` clients.

use crate::common::config::{CommonConfig, DataType, DeviceConfig};
use crate::common::{CraneError, CraneResult};
use crane_core::models::depthanything3::{DepthAnything3, DepthOutput};
use crane_core::models::sam3::{Instance, ImageFeatures, Sam3};
use crane_core::models::{DType, Device};
use image::RgbImage;
use std::path::{Path, PathBuf};

/// The vision backbone this client is loaded with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PerceptionModel {
    /// SAM 3 text-prompted instance segmentation.
    Sam3,
    /// Depth Anything 3 monocular depth + confidence.
    DepthAnything3,
}

enum PerceptionBackend {
    Sam3(Sam3),
    Depth(DepthAnything3),
}

/// Unified perception client (SAM 3 or Depth Anything 3).
pub struct PerceptionClient {
    model: PerceptionBackend,
    kind: PerceptionModel,
}

impl PerceptionClient {
    /// Loads either backend from `config.model_path`, dispatched on `kind`:
    /// `Sam3` → SAM 3 (text-prompted instance segmentation), `DepthAnything3` →
    /// DA3 (monocular depth + confidence).
    ///
    /// An empty/missing `config.model_path` downloads the checkpoint: `facebook/sam3`
    /// via ModelScope, `depth-anything/DA3-BASE` via hf-hub.
    pub fn new(kind: PerceptionModel, config: CommonConfig) -> CraneResult<Self> {
        let device = device_from_config(&config.device)?;
        let dtype = dtype_from_config(&config.device, &config.dtype);
        let raw = PathBuf::from(&config.model_path);
        match kind {
            PerceptionModel::Sam3 => {
                let model = if !raw.exists() {
                    Sam3::from_pretrained(&device, dtype).map_err(|e| CraneError::ModelError(e.to_string()))?
                } else if raw.is_dir() {
                    Sam3::from_dir(&raw, &device, dtype).map_err(|e| CraneError::ModelError(e.to_string()))?
                } else {
                    let tokenizer = raw
                        .parent()
                        .map(|p| p.join("tokenizer.json"))
                        .unwrap_or_else(|| PathBuf::from("tokenizer.json"));
                    Sam3::from_file(&raw, &tokenizer, &device, dtype).map_err(|e| CraneError::ModelError(e.to_string()))?
                };
                Ok(Self { model: PerceptionBackend::Sam3(model), kind: PerceptionModel::Sam3 })
            },
            PerceptionModel::DepthAnything3 => {
                let model = if !raw.exists() {
                    DepthAnything3::from_pretrained(&device, dtype).map_err(|e| CraneError::ModelError(e.to_string()))?
                } else if raw.is_dir() {
                    DepthAnything3::from_dir(&raw, &device, dtype).map_err(|e| CraneError::ModelError(e.to_string()))?
                } else {
                    let config_json = raw.parent().map(|p| p.join("config.json")).filter(|p| p.is_file());
                    DepthAnything3::from_file(&raw, config_json.as_deref(), &device, dtype)
                        .map_err(|e| CraneError::ModelError(e.to_string()))?
                };
                Ok(Self { model: PerceptionBackend::Depth(model), kind: PerceptionModel::DepthAnything3 })
            },
        }
    }

    /// Convenience: load SAM 3 (segmentation). Shorthand for `new(Sam3, config)`.
    pub fn sam3(config: CommonConfig) -> CraneResult<Self> {
        Self::new(PerceptionModel::Sam3, config)
    }

    /// Convenience: load Depth Anything 3 (depth + confidence). Shorthand for `new(DepthAnything3, config)`.
    pub fn depth_anything3(config: CommonConfig) -> CraneResult<Self> {
        Self::new(PerceptionModel::DepthAnything3, config)
    }

    /// Which backbone this client is loaded with.
    pub fn model_kind(&self) -> PerceptionModel {
        self.kind
    }

    // ------------------------------------------------------------------
    // SAM 3 (segmentation) APIs, valid on the SAM 3 backend only.
    // ------------------------------------------------------------------

    fn sam3_model(&self) -> CraneResult<&Sam3> {
        match &self.model {
            PerceptionBackend::Sam3(m) => Ok(m),
            _ => Err(CraneError::ConfigError(
                "this client was loaded with the Depth Anything 3 backend; ".to_string() +
                ".segment* is available on the SAM 3 backend",
            )),
        }
    }

    /// Download `facebook/sam3` through ModelScope and load it (SAM 3 only).
    pub fn from_pretrained(device: &Device, dtype: DType) -> CraneResult<Self> {
        let model = Sam3::from_pretrained(device, dtype).map_err(|e| CraneError::ModelError(e.to_string()))?;
        Ok(Self { model: PerceptionBackend::Sam3(model), kind: PerceptionModel::Sam3 })
    }

    /// Encode the image once; the features are then reusable across text prompts (SAM 3).
    pub fn encode_image(&self, img: &RgbImage) -> CraneResult<ImageFeatures> {
        self.sam3_model()?.encode_image(img).map_err(|e| CraneError::ModelError(e.to_string()))
    }

    /// Segment with a text prompt over an already-encoded image (SAM 3).
    pub fn segment_features(&self, features: &ImageFeatures, prompt: &str, threshold: f32) -> CraneResult<Vec<Instance>> {
        self.sam3_model()?.segment(features, prompt, threshold).map_err(|e| CraneError::ModelError(e.to_string()))
    }

    /// Segment with exemplar boxes ("find more things like this") (SAM 3).
    /// Boxes are `[x0, y0, x1, y1]` in original-image pixels; `positive=true` = keep.
    pub fn segment_with_features(
        &self,
        features: &ImageFeatures,
        prompt: &str,
        boxes: &[([f32; 4], bool)],
        threshold: f32,
    ) -> CraneResult<Vec<Instance>> {
        self.sam3_model()?
            .segment_with(features, prompt, boxes, threshold)
            .map_err(|e| CraneError::ModelError(e.to_string()))
    }

    /// Full pipeline for a single image: encode + segment + threshold filtering (SAM 3).
    pub fn segment(&self, img: &RgbImage, prompt: &str, threshold: f32) -> CraneResult<Vec<Instance>> {
        let features = self.encode_image(img)?;
        self.segment_features(&features, prompt, threshold)
    }

    /// Load an image file and segment it (SAM 3).
    pub fn segment_file(&self, image_path: impl AsRef<Path>, prompt: &str, threshold: f32) -> CraneResult<Vec<Instance>> {
        let img = load_rgb(image_path.as_ref())?;
        self.segment(&img, prompt, threshold)
    }

    // ------------------------------------------------------------------
    // Depth Anything 3 (depth) APIs, valid on the depth backend only.
    // ------------------------------------------------------------------

    fn depth_model(&self) -> CraneResult<&DepthAnything3> {
        match &self.model {
            PerceptionBackend::Depth(m) => Ok(m),
            _ => Err(CraneError::ConfigError(
                "this client was loaded with the SAM 3 backend; ".to_string() +
                ".depth* is available on the Depth Anything 3 backend",
            )),
        }
    }

    /// One image -> depth + confidence at the processed resolution (DA3).
    pub fn depth(&self, img: &RgbImage) -> CraneResult<DepthOutput> {
        self.depth_model()?.encode(img).map_err(|e| CraneError::ModelError(e.to_string()))
    }

    /// Load a file and compute depth (DA3).
    pub fn depth_file(&self, image_path: impl AsRef<Path>) -> CraneResult<DepthOutput> {
        let img = load_rgb(image_path.as_ref())?;
        self.depth(&img)
    }
}

fn load_rgb(path: &Path) -> CraneResult<RgbImage> {
    image::open(path)
        .map_err(|e| CraneError::IoError(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{e}"))))
        .map(|img| img.to_rgb8())
}

fn device_from_config(device: &DeviceConfig) -> CraneResult<Device> {
    match device {
        DeviceConfig::Cpu => Ok(Device::Cpu),
        DeviceConfig::Cuda(gpu_id) => {
            Device::cuda_if_available(*gpu_id as usize).map_err(|e| CraneError::ModelError(e.to_string()))
        },
        DeviceConfig::Rocm(gpu_id) => {
            #[cfg(feature = "rocm")]
            {
                Device::new_rocm(*gpu_id as usize).map_err(|e| CraneError::ModelError(e.to_string()))
            }
            #[cfg(not(feature = "rocm"))]
            {
                let _ = gpu_id;
                Err(CraneError::ConfigError("ROCm device requested but crane was built without --features rocm".into()))
            }
        },
        DeviceConfig::Sycl(gpu_id) => {
            #[cfg(feature = "sycl")]
            {
                Device::new_sycl(*gpu_id as usize).map_err(|e| CraneError::ModelError(e.to_string()))
            }
            #[cfg(not(feature = "sycl"))]
            {
                let _ = gpu_id;
                Err(CraneError::ConfigError("SYCL device requested but crane was built without --features sycl".into()))
            }
        },
        DeviceConfig::Metal => {
            #[cfg(target_os = "macos")]
            {
                Device::new_metal(0).map_err(|e| CraneError::ModelError(e.to_string()))
            }
            #[cfg(not(target_os = "macos"))]
            {
                Err(CraneError::ConfigError("Metal device not available on this platform".into()))
            }
        },
    }
}

fn dtype_from_config(device: &DeviceConfig, dtype: &DataType) -> DType {
    match (device, dtype) {
        (DeviceConfig::Cpu, _) => DType::F32,
        (_, DataType::F16) => DType::F16,
        (_, DataType::F32) => DType::F32,
        (_, DataType::BF16) => DType::BF16,
    }
}
