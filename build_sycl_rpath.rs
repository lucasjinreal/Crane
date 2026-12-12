// Shared build-script helper, `include!`d by the binary crates.
//
// A dependency's `cargo::rustc-link-arg` does not reach the final binary's
// link, so the out-of-tree SYCL kernel libraries (`libcandle_sycl.so`,
// `libcrane_gdn_sycl.so`) built into other crates' `OUT_DIR`s would only be
// findable via `LD_LIBRARY_PATH`. `cargo::rustc-link-arg-bins` does apply to
// this package's binaries, so bake those directories in as an rpath and the
// binaries run straight from `target/release/`.
//
// Both directories come from crane-core's `links` metadata (it forwards the
// candle fork's). Without it, they are found as siblings of this crate's own
// `OUT_DIR` (`<target>/<profile>/build/<pkg>-<hash>/out`), newest first,
// since the dependencies' build scripts have already run by the time this one
// does.
#[allow(dead_code)]
fn emit_sycl_rpath() {
    let Ok(out_dir) = std::env::var("OUT_DIR") else {
        return;
    };
    let out = std::path::PathBuf::from(&out_dir);
    // .../build/<pkg>-<hash>/out -> .../build
    let Some(build_root) = out.parent().and_then(std::path::Path::parent) else {
        return;
    };
    let Ok(entries) = std::fs::read_dir(build_root) else {
        return;
    };

    // Newest first, so a stale OUT_DIR from an earlier build never shadows the
    // library this build just produced.
    let mut found: Vec<(std::time::SystemTime, String)> = Vec::new();
    for entry in entries.flatten() {
        let dir = entry.path().join("out");
        for lib in ["libcandle_sycl.so", "libcrane_gdn_sycl.so"] {
            let candidate = dir.join(lib);
            if let Ok(meta) = std::fs::metadata(&candidate) {
                let when = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
                let d = dir.display().to_string();
                if !found.iter().any(|(_, p)| *p == d) {
                    found.push((when, d));
                }
            }
        }
    }
    found.sort_by_key(|(when, _)| std::cmp::Reverse(*when));
    // crane-core says which of its build directories this build linked
    // (`links` metadata). Every other `crane-core-*` one is dropped: a test
    // build (`cargo test -p crane-core`, another feature set and so another
    // directory) holds its own copy of the library, and by modification time
    // it can outrank the one this binary was built against, kernels from
    // different sources included.
    //
    // The same for the candle fork's directory, which crane-core forwards. It
    // matters as much: this script reruns only when the directories it
    // watches change, so a new `candle-sycl-kernels-*` build (a candle
    // update) would otherwise never make it into the rpath.
    for (var, lib) in [
        ("DEP_CRANE_SYCL_LIB_DIR", "libcrane_gdn_sycl.so"),
        ("DEP_CRANE_SYCL_CANDLE_LIB_DIR", "libcandle_sycl.so"),
    ] {
        println!("cargo::rerun-if-env-changed={var}");
        if let Ok(exact) = std::env::var(var) {
            found.retain(|(_, d)| !std::path::Path::new(d).join(lib).exists());
            found.insert(0, (std::time::UNIX_EPOCH, exact));
        }
    }

    // `--disable-new-dtags` emits the old DT_RPATH rather than DT_RUNPATH:
    // RUNPATH applies only to the object carrying it, while RPATH is searched
    // for dependencies further down the chain, which the `dlopen`ed SYCL
    // adapter and its own dependencies need.
    println!("cargo::rustc-link-arg-bins=-Wl,--disable-new-dtags");
    for (_, dir) in found {
        println!("cargo::rustc-link-arg-bins=-Wl,-rpath,{dir}");
        println!("cargo::rerun-if-changed={dir}");
    }
    for dir in oneapi_runtime_dirs() {
        println!("cargo::rustc-link-arg-bins=-Wl,-rpath,{dir}");
    }
}

/// oneAPI runtime library directories present on this machine.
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
        "tbb/latest/lib/intel64/gcc4.8",
    ]
    .iter()
    .map(|sub| format!("{root}/{sub}"))
    .filter(|p| std::path::Path::new(p).exists())
    .collect()
}
