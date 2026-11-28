//! Moving between tokens and the vectors inside the model.
//!
//! token -> vector: [`Model::embed`], or a blend of several tokens ([`mix`]).
//! vector -> tokens: nearest input embeddings ([`nearest_tokens`]), the logit lens
//! ([`lens`]), or what a direction writes towards ([`pushes_up`]).

use anyhow::Result;
use candle_core::{DType, Tensor};

use crate::model::Model;
use crate::sampling::{top_k, top_scores};

/// The vocabulary matrix to compare against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Vocab {
    /// Input embeddings (embed_tokens).
    Input,
    /// Output embeddings (lm_head).
    Output,
}

/// Tokens whose embedding is most cosine-similar to `v`, (hidden,).
pub fn nearest_tokens(model: &Model, v: &Tensor, k: usize, vocab: Vocab) -> Result<Vec<(u32, f32)>> {
    let e = match vocab {
        Vocab::Input => model.embedding_matrix(),
        Vocab::Output => model.unembedding_matrix(),
    };
    let v = v.to_dtype(e.dtype())?;
    let dots = e.matmul(&v.unsqueeze(1)?)?.squeeze(1)?.to_dtype(DType::F32)?;
    let norms = e.to_dtype(DType::F32)?.sqr()?.sum(1)?.sqrt()?;
    let vn = v.to_dtype(DType::F32)?.sqr()?.sum_all()?.sqrt()?;
    let cos = dots.broadcast_div(&(norms * vn)?.affine(1.0, 1e-8)?)?;
    Ok(top_scores(&cos.to_vec1::<f32>()?, k))
}

/// Logit lens: read a residual-stream vector (hidden,) through the final norm and lm_head.
pub fn lens(model: &Model, resid: &Tensor, k: usize) -> Result<Vec<(u32, f32)>> {
    Ok(top_k(&model.lens(resid)?, k))
}

/// Tokens a direction (hidden,) pushes up most when added to the residual stream:
/// lm_head @ direction, no norm. For an MLP neuron pass its write vector.
pub fn pushes_up(model: &Model, direction: &Tensor, k: usize) -> Result<Vec<(u32, f32)>> {
    let w = model.unembedding_matrix();
    let s = w.matmul(&direction.to_dtype(w.dtype())?.unsqueeze(1)?)?.squeeze(1)?;
    Ok(top_scores(&s.to_dtype(DType::F32)?.to_vec1::<f32>()?, k))
}

/// Weighted blend of token input embeddings, (hidden,): a "soft token".
pub fn mix(model: &Model, weighted: &[(u32, f32)]) -> Result<Tensor> {
    let ids: Vec<u32> = weighted.iter().map(|(t, _)| *t).collect();
    let w: Vec<f32> = weighted.iter().map(|(_, w)| *w).collect();
    let e = model.embed(&ids)?.to_dtype(DType::F32)?;
    let w = Tensor::from_vec(w, (1, ids.len()), e.device())?;
    Ok(w.matmul(&e)?.squeeze(0)?.to_dtype(model.dtype())?)
}

/// Cosine similarity of two vectors.
pub fn cosine(a: &Tensor, b: &Tensor) -> Result<f32> {
    let (a, b) = (a.to_dtype(DType::F32)?.flatten_all()?, b.to_dtype(DType::F32)?.flatten_all()?);
    let dot = (&a * &b)?.sum_all()?.to_scalar::<f32>()?;
    let na = a.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()?;
    let nb = b.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()?;
    Ok(dot / (na * nb).max(1e-12))
}
