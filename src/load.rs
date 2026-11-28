//! Finding weights (local or on the Hugging Face Hub) and picking a device.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device};

/// The safetensors files of a model directory (sharded via the index, or single).
pub fn safetensor_files(dir: &Path) -> Result<Vec<PathBuf>> {
    let index = dir.join("model.safetensors.index.json");
    if index.exists() {
        return Ok(shards(&index)?.into_iter().map(|f| dir.join(f)).collect());
    }
    let single = dir.join("model.safetensors");
    if single.exists() {
        return Ok(vec![single]);
    }
    bail!("no model.safetensors or model.safetensors.index.json in {}", dir.display())
}

fn shards(index: &Path) -> Result<Vec<String>> {
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(index)?)?;
    let map = v["weight_map"].as_object().context("index has no weight_map")?;
    let mut files: Vec<String> = map.values().filter_map(|f| f.as_str().map(String::from)).collect();
    files.sort();
    files.dedup();
    Ok(files)
}

/// Download (or reuse from the HF cache) what a model needs and return its directory.
#[cfg(feature = "hub")]
pub fn fetch(repo_id: &str, revision: &str) -> Result<PathBuf> {
    use hf_hub::{Repo, RepoType, api::sync::ApiBuilder};
    let api = ApiBuilder::from_env().with_progress(true).build()?;
    let repo = api.repo(Repo::with_revision(repo_id.to_string(), RepoType::Model, revision.to_string()));
    let config = repo.get("config.json").with_context(|| format!("fetching {repo_id}/config.json"))?;
    repo.get("tokenizer.json")?;
    match repo.get("model.safetensors.index.json") {
        Ok(index) => {
            for f in shards(&index)? {
                repo.get(&f)?;
            }
        }
        Err(_) => {
            repo.get("model.safetensors")?;
        }
    }
    Ok(config.parent().context("config has no parent dir")?.to_path_buf())
}

/// Metal or CUDA when compiled in (`--features metal` / `cuda`) and present, else CPU.
pub fn device(cpu: bool) -> Result<Device> {
    if !cpu {
        if candle_core::utils::metal_is_available() {
            return Ok(Device::new_metal(0)?);
        }
        if candle_core::utils::cuda_is_available() {
            return Ok(Device::new_cuda(0)?);
        }
    }
    Ok(Device::Cpu)
}

pub fn parse_dtype(s: &str) -> Result<DType> {
    Ok(match s {
        "f32" => DType::F32,
        "f16" => DType::F16,
        "bf16" => DType::BF16,
        _ => bail!("dtype must be f32, f16 or bf16"),
    })
}
