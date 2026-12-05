//! Write CLIP ViT-B/32's image tower alone, in f16, for the browser build: about 175 MB
//! instead of the full model's 605 MB. Pictures need only that tower (the picture map
//! keeps the known subjects' names already embedded). wasm/site.sh runs this when it
//! bundles a canonical space with a picture map.
//!
//! Reads openai/clip-vit-base-patch32 from the Hugging Face cache; downloads nothing.
//!
//! cargo run --release --example clip_vision -- out/platos/canonical/256/clip_vision.safetensors

use anyhow::{Context, Result};
use model_exper::vision::{self, CLIP_REPO};

fn main() -> Result<()> {
    let dst = std::env::args().nth(1).context("usage: clip_vision OUT.safetensors")?;
    let src = vision::cached(CLIP_REPO, "model.safetensors")
        .with_context(|| format!("{CLIP_REPO} is not in the Hugging Face cache: hf download {CLIP_REPO} model.safetensors"))?;
    let n = vision::export_vision(&src, dst.as_ref())?;
    let mb = std::fs::metadata(&dst)?.len() as f64 / 1048576.0;
    println!("{n} tensors of CLIP's image tower in f16: {dst} ({mb:.0} MB)");
    Ok(())
}
