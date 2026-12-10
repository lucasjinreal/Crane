//! Downloads `facebook/sam3` from ModelScope.
//!
//! The reference repo contains `.pt` weights that are not needed for Crane — only the
//! `.safetensors` checkpoint and the `tokenizer.json` are fetched (the positional
//! `files` filter passed to the modelscope CLI).
//!
//! Invokes the `modelscope` CLI (`pip install modelscope`). The cache lives under
//! `$XDG_CACHE_HOME/crane/sam3/` (default `~/.cache/crane/sam3/`).

use anyhow::{Context, Result, bail};
use std::path::PathBuf;
use std::process::Command;

/// The ModelScope repo for SAM 3.
pub const REPO: &str = "facebook/sam3";

/// Files this crate needs from the repo (a strict filter: everything else, e.g. the `.pt`
/// weights, is skipped).
pub const FILES: [&str; 2] = ["model.safetensors", "tokenizer.json"];

/// `$XDG_CACHE_HOME/crane/sam3`, defaulting to `~/.cache/crane/sam3/`.
pub fn cache_dir() -> Result<PathBuf> {
    let base = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .context("no cache directory available (set $HOME or $XDG_CACHE_HOME)")?;
    Ok(base.join("crane").join("sam3"))
}

/// Directory for `repo` inside the Crane cache.
pub fn cache_dir_for(repo: &str) -> Result<PathBuf> {
    Ok(cache_dir()?.join(repo.replace('/', "--")))
}

/// Downloads `repo` into the cache (only the files in [`FILES`]). Returns the directory.
/// Idempotent: a complete cache (both files present) is returned as-is.
///
/// # Errors
///
/// Returns an error if `modelscope` is not on `PATH`, the download fails, or the
/// expected files are missing after the download.
pub fn ensure_pretrained(repo: &str) -> Result<PathBuf> {
    let dir = cache_dir_for(repo)?;
    let files: Vec<PathBuf> = FILES.iter().map(|f| dir.join(f)).collect();
    if files.iter().all(|f| f.is_file()) {
        return Ok(dir);
    }
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;

    let mut cmd = Command::new("modelscope");
    cmd.arg("download")
        .arg(repo)
        .arg("--local_dir")
        .arg(&dir)
        .args(FILES);
    eprintln!("downloading {repo} via modelscope (only {}): {}", FILES.join(", "), cmd_line(&cmd));

    let out = cmd.output().map_err(|e| {
        anyhow::anyhow!(
            "failed to run `modelscope`: {e}\n\\n  SAM 3 weights are downloaded from ModelScope: install the CLI first:\n  pip install modelscope\n\n  or pass `--model-path <model.safetensors|dir>` to use a local checkpoint"
        )
    })?;
    if !out.status.success() {
        bail!(
            "modelscope download failed ({}):\n{}\n\n  SAM 3 weights are downloaded from ModelScope: install the CLI first (`pip install modelscope`)\n  or pass `--model-path <model.safetensors|dir>` to use a local checkpoint",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
    }
    for f in &files {
        if !f.is_file() {
            bail!("expected {} not found after modelscope download", f.display());
        }
    }
    Ok(dir)
}

fn cmd_line(cmd: &Command) -> String {
    let mut s = String::from("modelscope");
    for arg in cmd.get_args() {
        s.push(' ');
        s.push_str(&arg.to_string_lossy());
    }
    s
}
