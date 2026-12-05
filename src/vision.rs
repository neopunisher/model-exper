//! Pictures into the canonical key space, through CLIP.
//!
//! The language models here read only text, so a picture needs a model that reads
//! images. CLIP (openai/clip-vit-base-patch32) puts images and text in one space. The
//! map from CLIP into the canonical key space is fitted on text alone: CLIP's
//! embedding of each known subject's name ("a photo of France") against that
//! subject's canonical point (ridge regression). A picture is embedded by CLIP's image
//! tower, moved by the gap between CLIP's mean image and mean text embedding (images
//! and text sit in separate cones of CLIP's space), and mapped the same way.
//!
//! A second route, [`PictureMap::kernel_point`], skips the linear map for pictures:
//! the point is the average of the known subjects' canonical points, weighted by
//! softmax(τ · CLIP cosine between the picture and each subject's name). That is
//! kernel regression on the same pairs; it can only land among the known subjects, but
//! it does not depend on images and text lining up in CLIP space.
//!
//! Either way a picture's point says which known subjects CLIP finds it most like,
//! re-expressed as a key the language models can read. It does not go through any
//! language model's own vision; they have none.
//!
//! Natively, CLIP's files are read from the Hugging Face cache and never downloaded
//! here: `hf download openai/clip-vit-base-patch32 model.safetensors tokenizer.json`.
//! Pictures need only the image tower ([`ClipVision`], 88M of CLIP's 151M parameters):
//! the kernel route compares a picture with the names' embeddings saved in the picture
//! map. [`export_vision`] writes that tower alone in f16 (about 175 MB) for the browser
//! build, which loads it with [`ClipVision::from_bytes`].

use std::collections::HashMap;
use std::path::Path;
#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;

use anyhow::{Context, Result, ensure};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::clip::div_l2_norm;
use candle_transformers::models::clip::vision_model::{ClipVisionConfig, ClipVisionTransformer};
#[cfg(not(target_arch = "wasm32"))]
use candle_transformers::models::clip::{ClipConfig, ClipModel};
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

use crate::align::{self, Map};

pub const CLIP_REPO: &str = "openai/clip-vit-base-patch32";
const MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
const STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];

/// A file of a model in the Hugging Face cache, from whichever snapshot has it.
#[cfg(not(target_arch = "wasm32"))]
pub fn cached(repo: &str, file: &str) -> Option<PathBuf> {
    let home = std::env::var("HF_HOME").map(PathBuf::from).unwrap_or_else(|_| {
        PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".cache/huggingface")
    });
    let snaps = home.join("hub").join(format!("models--{}", repo.replace('/', "--"))).join("snapshots");
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(snaps).ok()?.filter_map(|e| e.ok().map(|e| e.path())).collect();
    dirs.sort();
    dirs.into_iter().map(|d| d.join(file)).find(|p| p.exists())
}

/// CLIP with both towers, for text and pictures (native only: the fit needs text).
#[cfg(not(target_arch = "wasm32"))]
pub struct Clip {
    model: ClipModel,
    tok: tokenizers::Tokenizer,
    device: Device,
}

#[cfg(not(target_arch = "wasm32"))]
impl Clip {
    /// CLIP ViT-B/32 from the Hugging Face cache, in f32.
    pub fn open(device: &Device) -> Result<Clip> {
        let missing = || format!("{CLIP_REPO} is not in the Hugging Face cache: hf download {CLIP_REPO} model.safetensors tokenizer.json");
        let weights = cached(CLIP_REPO, "model.safetensors").with_context(missing)?;
        let tok = cached(CLIP_REPO, "tokenizer.json").with_context(missing)?;
        // SAFETY: the weights file is not modified while mapped.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[weights], DType::F32, device)? };
        let model = ClipModel::new(vb, &ClipConfig::vit_base_patch32())?;
        let tok = tokenizers::Tokenizer::from_file(tok).map_err(anyhow::Error::msg)?;
        Ok(Clip { model, tok, device: device.clone() })
    }

    /// Unit-length CLIP embeddings of `texts`, one forward each (no padding, so the
    /// end token is the last and highest id, where CLIP reads the sentence).
    pub fn text(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        texts
            .iter()
            .map(|t| {
                let ids = self.tok.encode(t.as_str(), true).map_err(anyhow::Error::msg)?.get_ids().to_vec();
                let ids = Tensor::new(&ids[..ids.len().min(77)], &self.device)?.unsqueeze(0)?;
                Ok(div_l2_norm(&self.model.get_text_features(&ids)?)?.squeeze(0)?.to_vec1::<f32>()?)
            })
            .collect()
    }

    /// The unit-length CLIP embedding of an image file's bytes (JPEG, PNG or WebP).
    pub fn image(&self, bytes: &[u8]) -> Result<Vec<f32>> {
        let px = pixels(bytes)?;
        let t = Tensor::from_vec(px, (1, 3, 224, 224), &self.device)?;
        Ok(div_l2_norm(&self.model.get_image_features(&t)?)?.squeeze(0)?.to_vec1::<f32>()?)
    }
}

/// CLIP's image tower and its projection: a picture's unit-length CLIP embedding.
pub struct ClipVision {
    vision: ClipVisionTransformer,
    projection: candle_nn::Linear,
    size: usize,
    device: Device,
}

impl ClipVision {
    /// From any weights holding `vision_model.*` and `visual_projection.weight`.
    pub fn new(vb: VarBuilder, c: &ClipVisionConfig) -> Result<ClipVision> {
        let vision = ClipVisionTransformer::new(vb.pp("vision_model"), c)?;
        let projection = candle_nn::linear_no_bias(c.embed_dim, c.projection_dim, vb.pp("visual_projection"))?;
        Ok(ClipVision { vision, projection, size: c.image_size, device: vb.device().clone() })
    }

    /// ViT-B/32's image tower from the Hugging Face cache, in f32.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open(device: &Device) -> Result<ClipVision> {
        let weights = cached(CLIP_REPO, "model.safetensors")
            .with_context(|| format!("{CLIP_REPO} is not in the Hugging Face cache: hf download {CLIP_REPO} model.safetensors"))?;
        // SAFETY: the weights file is not modified while mapped.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[weights], DType::F32, device)? };
        ClipVision::new(vb, &ClipVisionConfig::vit_base_patch32())
    }

    /// ViT-B/32's image tower from a safetensors file's bytes (any float type; run in f32).
    pub fn from_bytes(safetensors: Vec<u8>, device: &Device) -> Result<ClipVision> {
        let vb = VarBuilder::from_buffered_safetensors(safetensors, DType::F32, device)?;
        ClipVision::new(vb, &ClipVisionConfig::vit_base_patch32())
    }

    /// The unit-length CLIP embedding of an image file's bytes (JPEG, PNG or WebP).
    pub fn image(&self, bytes: &[u8]) -> Result<Vec<f32>> {
        let px = pixels_at(bytes, self.size)?;
        let t = Tensor::from_vec(px, (1, 3, self.size, self.size), &self.device)?;
        let e = t.apply(&self.vision)?.apply(&self.projection)?;
        Ok(div_l2_norm(&e)?.squeeze(0)?.to_vec1::<f32>()?)
    }
}

/// Write CLIP's image tower alone, in f16, from the full f32 weights at `src` to `dst`.
#[cfg(not(target_arch = "wasm32"))]
pub fn export_vision(src: &Path, dst: &Path) -> Result<usize> {
    let all = candle_core::safetensors::load(src, &Device::Cpu)?;
    let keep: HashMap<String, Tensor> = all
        .into_iter()
        .filter(|(k, _)| k.starts_with("vision_model.") || k.starts_with("visual_projection."))
        .filter(|(k, _)| !k.ends_with("position_ids"))
        .map(|(k, t)| Ok((k, if t.dtype().is_float() { t.to_dtype(DType::F16)? } else { t })))
        .collect::<Result<_>>()?;
    ensure!(keep.contains_key("visual_projection.weight"), "{} has no CLIP image tower", src.display());
    candle_core::safetensors::save(&keep, dst)?;
    Ok(keep.len())
}

/// CLIP's preprocessing: shorter side to 224 (bicubic), centre crop, normalise; (3, 224, 224).
pub fn pixels(bytes: &[u8]) -> Result<Vec<f32>> {
    pixels_at(bytes, 224)
}

/// [`pixels`] at another square size `n` (shorter side to n, centre crop).
pub fn pixels_at(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    let n32 = n as u32;
    let img = image::load_from_memory(bytes).context("not an image this build can read (JPEG, PNG or WebP)")?.to_rgb8();
    let (w, h) = img.dimensions();
    ensure!(w > 0 && h > 0, "empty image");
    let s = n as f32 / w.min(h) as f32;
    let (nw, nh) = (((w as f32 * s).round() as u32).max(n32), ((h as f32 * s).round() as u32).max(n32));
    let img = image::imageops::resize(&img, nw, nh, image::imageops::FilterType::CatmullRom);
    let (x0, y0) = ((nw - n32) / 2, (nh - n32) / 2);
    let mut out = vec![0f32; 3 * n * n];
    for y in 0..n32 {
        for x in 0..n32 {
            let p = img.get_pixel(x0 + x, y0 + y);
            for c in 0..3 {
                out[c * n * n + (y * n32 + x) as usize] = (p[c] as f32 / 255.0 - MEAN[c]) / STD[c];
            }
        }
    }
    Ok(out)
}

/// What a known subject's CLIP text is: its name, as a photo.
pub fn caption(subject: &str) -> String {
    format!("a photo of {subject}.")
}

/// CLIP space → canonical key space.
#[derive(Clone, Debug)]
pub struct PictureMap {
    /// Fitted on (CLIP text, canonical point) pairs.
    pub map: Map,
    /// CLIP's mean image embedding minus its mean text embedding (the modality gap).
    pub gap: DVector<f64>,
    pub alpha: f64,
    /// For the kernel route: each known subject's CLIP text embedding (512, n), its
    /// canonical point (dim, n), and the softmax sharpness τ.
    pub texts: DMatrix<f64>,
    pub points: DMatrix<f64>,
    pub tau: f64,
    /// Which route [`PictureMap::picture_point`] takes: the kernel (true) or the
    /// linear map across the gap.
    pub kernel: bool,
    /// How the fit did, for the record (see examples/canonical_pictures.rs).
    pub report: serde_json::Value,
}

#[derive(Serialize, Deserialize)]
struct Meta {
    alpha: f64,
    s: f64,
    tau: f64,
    kernel: bool,
    report: serde_json::Value,
}

fn unit(v: DVector<f64>) -> DVector<f64> {
    let n = v.norm().max(1e-12);
    v / n
}

impl PictureMap {
    /// Ridge from CLIP text embeddings `texts` (512, n) to canonical points (dim, n).
    pub fn fit(texts: &DMatrix<f64>, points: &DMatrix<f64>, alpha: f64) -> PictureMap {
        let map = align::ridge(texts, points, alpha, false);
        PictureMap { map, gap: DVector::zeros(texts.nrows()), alpha, texts: texts.clone(), points: points.clone(), tau: 100.0, kernel: true, report: serde_json::Value::Null }
    }

    /// Set the modality gap from samples of CLIP image and text embeddings (columns).
    pub fn set_gap(&mut self, images: &DMatrix<f64>, texts: &DMatrix<f64>) {
        let (mi, _) = align::center(images);
        let (mt, _) = align::center(texts);
        self.gap = mi - mt;
    }

    /// A CLIP text embedding's canonical point.
    pub fn text_point(&self, e: &[f32]) -> DVector<f64> {
        DVector::from_vec(self.map.apply(e).into_iter().map(f64::from).collect())
    }

    /// A CLIP image embedding's canonical point: moved across the gap to the text side,
    /// renormalised, then mapped. With `shift` false, mapped as it is.
    pub fn image_point(&self, e: &[f32], shift: bool) -> DVector<f64> {
        let v = DVector::from_iterator(e.len(), e.iter().map(|&x| x as f64));
        let v = if shift { unit(v - &self.gap) } else { v };
        let z: Vec<f32> = v.iter().map(|&x| x as f32).collect();
        self.text_point(&z)
    }

    /// Kernel route: the known subjects' points, weighted by softmax(τ · cosine) between
    /// the CLIP embedding `e` (unit length) and their names' embeddings.
    pub fn kernel_point(&self, e: &[f32]) -> DVector<f64> {
        let v = DVector::from_iterator(e.len(), e.iter().map(|&x| x as f64));
        let sims = self.texts.transpose() * v * self.tau;
        let m = sims.max();
        let w = sims.map(|x| (x - m).exp());
        &self.points * (&w / w.sum())
    }

    /// A picture's CLIP embedding into the space, by the chosen route.
    pub fn picture_point(&self, e: &[f32]) -> DVector<f64> {
        if self.kernel { self.kernel_point(e) } else { self.image_point(e, true) }
    }

    /// `pictures.json` and `pictures.safetensors` in `dir` (next to the canonical space).
    pub fn save(&self, dir: impl AsRef<Path>) -> Result<()> {
        let dir = dir.as_ref();
        let t = |v: Vec<f32>, shape: (usize, usize)| Tensor::from_vec(v, shape, &Device::Cpu);
        let r = &self.map.r;
        let mut m = HashMap::new();
        m.insert("r".to_string(), t(r.transpose().iter().map(|&x| x as f32).collect(), (r.nrows(), r.ncols()))?);
        m.insert("mu_in".to_string(), t(self.map.mu_a.iter().map(|&x| x as f32).collect(), (1, self.map.mu_a.len()))?);
        m.insert("mu_out".to_string(), t(self.map.mu_b.iter().map(|&x| x as f32).collect(), (1, self.map.mu_b.len()))?);
        m.insert("gap".to_string(), t(self.gap.iter().map(|&x| x as f32).collect(), (1, self.gap.len()))?);
        m.insert("texts".to_string(), t(self.texts.iter().map(|&x| x as f32).collect(), (self.texts.ncols(), self.texts.nrows()))?);
        m.insert("points".to_string(), t(self.points.iter().map(|&x| x as f32).collect(), (self.points.ncols(), self.points.nrows()))?);
        candle_core::safetensors::save(&m, dir.join("pictures.safetensors"))?;
        let meta = Meta { alpha: self.alpha, s: self.map.s, tau: self.tau, kernel: self.kernel, report: self.report.clone() };
        std::fs::write(dir.join("pictures.json"), serde_json::to_string_pretty(&meta)?)?;
        Ok(())
    }

    pub fn load(dir: impl AsRef<Path>) -> Result<PictureMap> {
        let dir = dir.as_ref();
        PictureMap::from_bytes(&std::fs::read_to_string(dir.join("pictures.json"))?, &std::fs::read(dir.join("pictures.safetensors"))?)
    }

    /// From `pictures.json`'s text and `pictures.safetensors`' bytes (hosts without files).
    pub fn from_bytes(json: &str, safetensors: &[u8]) -> Result<PictureMap> {
        let meta: Meta = serde_json::from_str(json)?;
        let t = candle_core::safetensors::load_buffer(safetensors, &Device::Cpu)?;
        let get = |k: &str| -> Result<Vec<Vec<f32>>> { Ok(t.get(k).with_context(|| format!("pictures: no {k}"))?.to_vec2::<f32>()?) };
        let r = get("r")?;
        let row = |k: &str| -> Result<DVector<f64>> { Ok(DVector::from_vec(get(k)?.remove(0).into_iter().map(f64::from).collect())) };
        let map = Map {
            mu_a: row("mu_in")?,
            mu_b: row("mu_out")?,
            r: DMatrix::from_fn(r.len(), r[0].len(), |i, j| r[i][j] as f64),
            s: meta.s,
        };
        // (n, d) row-major rows back to (d, n) columns.
        let cols = |k: &str| -> Result<DMatrix<f64>> {
            let m = get(k)?;
            Ok(DMatrix::from_fn(m[0].len(), m.len(), |i, j| m[j][i] as f64))
        };
        Ok(PictureMap { map, gap: row("gap")?, alpha: meta.alpha, texts: cols("texts")?, points: cols("points")?, tau: meta.tau, kernel: meta.kernel, report: meta.report })
    }
}
