/// oneAPI runtime library directories, baked into the built `.so` as an rpath
/// so the caller does not have to have sourced `setvars.sh`.
#[allow(dead_code)]
fn oneapi_runtime_dirs() -> Vec<String> {
    let root = std::env::var("ONEAPI_ROOT").ok().or_else(|| {
        std::path::Path::new("/opt/intel/oneapi")
            .exists()
            .then(|| "/opt/intel/oneapi".to_string())
    });
    let Some(root) = root else {
        return Vec::new();
    };
    [
        "compiler/latest/lib",
        "mkl/latest/lib",
        "mkl/latest/lib/intel64",
        "tcm/latest/lib",
        "umf/latest/lib",
    ]
    .iter()
    .map(|sub| format!("{root}/{sub}"))
    .filter(|p| std::path::Path::new(p).exists())
    .collect()
}

fn main() {
    #[cfg(any(feature = "flash-attn", feature = "flash-inference"))]
    {
        use std::path::PathBuf;
        let headers = std::env::var_os("CRANE_FLASH_ATTN_HEADERS").map(PathBuf::from).unwrap_or_else(|| {
            // Both the Rust dependency and the CUDA headers must use the same exact pin.
            let version = include_str!("Cargo.toml")
                .lines()
                .filter_map(|line| line.split_once('='))
                .find(|(key, _)| key.trim() == "candle-flash-attn")
                .and_then(|(_, dependency)| dependency.split_once("version"))
                .and_then(|(_, field)| field.trim_start().strip_prefix('='))
                .and_then(|value| value.trim_start().strip_prefix("\"="))
                .and_then(|value| value.split_once('"'))
                .map(|(version, _)| version)
                .expect("candle-flash-attn must have an exact version pin in Cargo.toml");
            let package = format!("candle-flash-attn-{version}");
            let cargo_cache = std::env::var_os("CARGO_HOME").map(PathBuf::from).unwrap_or_else(|| {
                PathBuf::from(std::env::var_os("HOME").expect("HOME or CARGO_HOME required")).join(".cargo")
            });
            std::fs::read_dir(cargo_cache.join("registry/src")).expect("Cargo registry source directory")
                .filter_map(|entry| entry.ok().map(|e| e.path().join(&package).join("kernels")))
                .find(|path|path.join("flash_fwd_launch_template.h").is_file())
                .unwrap_or_else(|| panic!("cannot find {package} headers; set CRANE_FLASH_ATTN_HEADERS to its kernels directory"))
        });
        println!("cargo::rerun-if-env-changed=CRANE_FLASH_ATTN_HEADERS");
        println!("cargo::rerun-if-changed=kernels/cuda/flash_attention/");
        let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR"));
        cudaforge::KernelBuilder::new()
            .source_files(["kernels/cuda/flash_attention/launch.cu"])
            .out_dir(&out)
            .with_cutlass(Some("7d49e6c7e2f8896c47f586706e67e1fb215529dc"))
            .arg(&format!("-I{}", headers.display()))
            .arg("-std=c++17")
            .arg("-O3")
            .arg("--fmad=true")
            .arg("--expt-relaxed-constexpr")
            .arg("--expt-extended-lambda")
            .arg("-U__CUDA_NO_HALF_OPERATORS__")
            .arg("-U__CUDA_NO_HALF_CONVERSIONS__")
            .arg("-U__CUDA_NO_HALF2_OPERATORS__")
            .arg("-U__CUDA_NO_BFLOAT16_CONVERSIONS__")
            .arg("-Xcompiler")
            .arg("-fPIC")
            .build_lib(out.join("libcrane_flash_split.a"))
            .expect("build Crane split-KV launcher");
        println!("cargo::rustc-link-search=native={}", out.display());
        println!("cargo::rustc-link-lib=static=crane_flash_split");
        println!("cargo::rustc-link-lib=dylib=cudart");
        println!("cargo::rustc-link-lib=dylib=stdc++");
    }

    println!("cargo::rerun-if-changed=kernels/cuda/");
    println!("cargo::rerun-if-changed=kernels/sycl/");
    // The Metal kernels in `kernels/metal/fused_ops.metal` are `include_str!`'d
    // at compile time and JIT-compiled at first dispatch through
    // `MetalDevice::new_library_with_source(...)`. This directive here only
    // re-runs `build.rs` if the file changes — `include_str!` itself invalidates
    // the cargo build cache when the file is modified, but listing the
    // directory explicitly also covers any future sibling .metal files that
    // might be added without being referenced.
    println!("cargo::rerun-if-changed=kernels/metal/");
    println!("cargo::rerun-if-changed=build.rs");

    #[cfg(feature = "onnx")]
    {
        println!("cargo::rerun-if-changed=src/onnx/onnx.proto3");
        prost_build::compile_protos(&["src/onnx/onnx.proto3"], &["src/onnx"])
            .expect("failed to generate Crane's vendored ONNX protobuf bindings");
    }

    println!("cargo::rustc-check-cfg=cfg(has_cublaslt_mxfp8)");

    // Only compile CUDA kernels when the cuda feature is enabled.
    #[cfg(feature = "cuda")]
    {
        use std::env;
        use std::path::PathBuf;
        use std::process::Command;

        println!("cargo::rerun-if-env-changed=CUDARC_CUDA_VERSION");
        let cuda_version: Option<(u32, u32)> = env::var("CUDARC_CUDA_VERSION")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .map(|v| (v / 1000, (v % 1000) / 10))
            .or_else(|| {
                let output = Command::new("nvcc").arg("--version").output().ok()?;
                if !output.status.success() {
                    return None;
                }
                let stdout = String::from_utf8_lossy(&output.stdout);
                stdout.lines().find_map(|line| {
                    let rest = line.split("release ").nth(1)?;
                    let ver = rest.split(',').next()?.trim();
                    let (maj, min) = ver.split_once('.')?;
                    Some((maj.parse().ok()?, min.parse().ok()?))
                })
            });
        if matches!(cuda_version, Some((major, minor)) if (major, minor) >= (12, 8)) {
            println!("cargo::rustc-cfg=has_cublaslt_mxfp8");
        }

        let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

        // Top-level CUDA sources are embedded PTX kernels. Subdirectories
        // contain separately built host launch adapters, such as FlashAttention,
        // which must not be compiled through the PTX-only pipeline.
        let builder = bindgen_cuda::Builder::default()
            .kernel_paths_glob("kernels/cuda/*.cu")
            .arg("--expt-relaxed-constexpr")
            .arg("-std=c++17")
            .arg("-O3");

        let bindings = builder.build_ptx().expect("Failed to compile CUDA kernels");
        bindings
            .write(out_dir.join("crane_kernels_ptx.rs"))
            .expect("Failed to write PTX bindings");
    }

    // Compile the fused SYCL kernels into `libcrane_gdn_sycl.so` with `icpx`.
    // Only when `--features sycl` — a plain build never needs oneAPI. The
    // candle fork's `candle-sycl-kernels` is already built the same way, so
    // `icpx` is guaranteed to be on `PATH` (or `CANDLE_SYCL_ICPX`) here.
    #[cfg(feature = "sycl")]
    {
        use std::path::{Path, PathBuf};
        use std::process::Command;

        let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
        // All out-of-tree SYCL kernels build into one shared object.
        let sources = [
            "kernels/sycl/gdn.cpp",
            "kernels/sycl/attention.cpp",
            "kernels/sycl/fused_ops.cpp",
            "kernels/sycl/quant_iq.cpp",
            "kernels/sycl/hyper_connection.cpp",
            "kernels/sycl/qsa_mask.cpp",
            "kernels/sycl/topk.cpp",
            "kernels/sycl/dspark.cpp",
        ];
        let lib = out_dir.join("libcrane_gdn_sycl.so");

        let icpx = std::env::var("CANDLE_SYCL_ICPX").unwrap_or_else(|_| {
            let root =
                std::env::var("ONEAPI_ROOT").unwrap_or_else(|_| "/opt/intel/oneapi".to_string());
            let cand = format!("{root}/compiler/latest/bin/icpx");
            if Path::new(&cand).exists() {
                cand
            } else {
                "icpx".to_string()
            }
        });

        let status = Command::new(&icpx)
            .args([
                "-fsycl",
                "-O2",
                "-fPIC",
                "-std=c++20",
                "-fno-fast-math",
                "-ffp-contract=off",
                // IEEE-rounded f32 `/` and `sqrt`, as the candle fork's kernels
                // build with, so fused kernels match its op chain bit for bit.
                "-foffload-fp32-prec-div",
                "-foffload-fp32-prec-sqrt",
                "-Wno-unknown-pragmas",
                "-shared",
            ])
            .args(sources)
            .arg("-o")
            .arg(&lib)
            .args(
                oneapi_runtime_dirs()
                    .iter()
                    .map(|d| format!("-Wl,-rpath,{d}")),
            )
            .arg("-lsycl")
            .status()
            .unwrap_or_else(|e| panic!("failed to spawn `{icpx}` for {sources:?}: {e}"));
        assert!(status.success(), "icpx failed to build {sources:?}");

        println!("cargo::rustc-link-search=native={}", out_dir.display());
        println!("cargo::rustc-link-lib=dylib=crane_gdn_sycl");
        // `rustc-link-arg` does not reach a *dependent* binary's link, so this
        // only covers `cargo test -p crane-core`. Binary crates bake the same
        // directory in themselves via `build_sycl_rpath.rs`.
        println!("cargo::rustc-link-arg=-Wl,-rpath,{}", out_dir.display());
        // And to dependents' build scripts, so a binary's rpath names this
        // directory rather than whichever `crane-core-*` build is newest.
        println!("cargo::metadata=lib_dir={}", out_dir.display());
        // The same for the candle fork's `libcandle_sycl.so`, from its own
        // `links` metadata: only direct dependents see that, and the binaries
        // depend on candle through this crate.
        println!("cargo::rerun-if-env-changed=DEP_CANDLE_SYCL_LIB_DIR");
        if let Ok(candle) = std::env::var("DEP_CANDLE_SYCL_LIB_DIR") {
            println!("cargo::metadata=candle_lib_dir={candle}");
        }
        // Baked in so `ensure_sycl_runtime_env` re-execs with exactly the
        // directories this build linked against.
        println!(
            "cargo::rustc-env=CRANE_SYCL_RUNTIME_DIRS={}",
            oneapi_runtime_dirs().join(":")
        );
    }
}
