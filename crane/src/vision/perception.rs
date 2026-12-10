//! SAM 3 perception client: text-prompted instance segmentation (image path).
//!
//! Thin SDK wrapper over [`crane_core::models::sam3::Sam3`], following the same
//! client pattern as the other `crane::vision` clients.

use crate::common::config::{CommonConfig, DataType, DeviceConfig};
use crate::common::{CraneError, CraneResult};
use crane_core::models::sam3::{Instance, ImageFeatures, Sam3};
use crane_core::models::{DType, Device};
use image::RgbImage;
use std::path::{Path, PathBuf};

/// Text-prompted instance segmentation via SAM 3.
pub struct PerceptionClient {
    model: Sam3,
}

impl PerceptionClient {
    /// Load a SAM 3 checkpoint from a local directory (`model.safetensors` + `tokenizer.json`)
    /// or from a single `model.safetensors` file (tokenizer taken from its sibling `tokenizer.json`).
    ///
    /// An empty/missing `config.model_path` downloads `facebook/sam3` through ModelScope.
    ///
    /// # Errors
    ///
    /// Returns an error if the device is unavailable, the checkpoint can't be loaded, or
    /// the download fails (needs the `modelscope` CLI on `PATH`).
    pub fn new(config: CommonConfig) -> CraneResult<Self> {
        let device = device_from_config(&config.device)?;
        let dtype = dtype_from_config(&config.device, &config.dtype);

        let raw = PathBuf::from(&config.model_path);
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
        Ok(Self { model })
    }

    /// Download `facebook/sam3` through ModelScope and load it.
    pub fn from_pretrained(device: &Device, dtype: DType) -> CraneResult<Self> {
        let model = Sam3::from_pretrained(device, dtype).map_err(|e| CraneError::ModelError(e.to_string()))?;
        Ok(Self { model })
    }

    /// Encode the image once; the features are then reusable across text prompts.
    pub fn encode_image(&self, img: &RgbImage) -> CraneResult<ImageFeatures> {
        self.model.encode_image(img).map_err(|e| CraneError::ModelError(e.to_string()))
    }

    /// Instant segmentation for `prompt` over an already-encoded image.
    pub fn segment_features(&self, features: &ImageFeatures, prompt: &str, threshold: f32) -> CraneResult<Vec<Instance>> {
        self.model.segment(features, prompt, threshold).map_err(|e| CraneError::ModelError(e.to_string()))
    }

    /// Full pipeline for a single image: encode + segment + threshold filtering.
    pub fn segment(&self, img: &RgbImage, prompt: &str, threshold: f32) -> CraneResult<Vec<Instance>> {
        let features = self.encode_image(img)?;
        self.segment_features(&features, prompt, threshold)
    }

    /// Segment with exemplar boxes ("find more things like this"; `positive = true`) or
    /// negative exemplars — use the prompt `"visual"` for a purely visual query.
    /// Boxes are `[x0, y0, x1, y1]` in original-image pixels.
    pub fn segment_with_features(
        &self,
        features: &ImageFeatures,
        prompt: &str,
        boxes: &[([f32; 4], bool)],
        threshold: f32,
    ) -> CraneResult<Vec<Instance>> {
        self.model
            .segment_with(features, prompt, boxes, threshold)
            .map_err(|e| CraneError::ModelError(e.to_string()))
    }

    /// Load an image file and segment it.
    pub fn segment_file(&self, image_path: impl AsRef<Path>, prompt: &str, threshold: f32) -> CraneResult<Vec<Instance>> {
        let img = image::open(image_path.as_ref())
            .map_err(|e| CraneError::IoError(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{e}"))))?
            .to_rgb8();
        self.segment(&img, prompt, threshold)
    }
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
                return Err(CraneError::ConfigError("ROCm device requested but crane was built without --features rocm".into()));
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
                return Err(CraneError::ConfigError("SYCL device requested but crane was built without --features sycl".into()));
            }
        },
        DeviceConfig::Metal => {
            #[cfg(target_os = "macos")]
            {
                Device::new_metal(0).map_err(|e| CraneError::ModelError(e.to_string()))
            }
            #[cfg(not(target_os = "macos"))]
            {
                return Err(CraneError::ConfigError("Metal device not available on this platform".into()));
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
