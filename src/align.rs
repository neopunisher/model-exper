//! Cross-model key alignment, after "Plato's Key" (Hazy Research, 2026-11-25).
//!
//! Factual recall works like a lookup: early-to-middle layers build a *key* at the
//! last subject token ("France" in "The capital of France is") and later layers fetch
//! the answer from the weights. The post's claim is that one closed-form map, a
//! rotation plus one global scale, carries a donor model A's keys into a recipient
//! model B's space well enough that B answers from them:
//!
//! ```text
//! z_B = μ_B + s · R · (z_A − μ_A)
//! R   = U Vᵀ   where   Z̃_B Z̃_Aᵀ = U Σ Vᵀ     (orthogonal Procrustes, thin SVD)
//! s   = ‖Z̃_B‖_F / ‖Z̃_A‖_F                    (match B's overall spread)
//! ```
//!
//! Z̃ holds one centred key per column, from facts both models recall. When the two
//! widths differ, R is d_B × d_A with orthonormal rows or columns (semi-orthogonal).
//! The post prints the scale the other way up (‖Z̃_A‖/‖Z̃_B‖) while saying it matches
//! the recipient's spread; [`Scale::AsPrinted`] keeps that version for comparison.
//!
//! The pieces:
//! - [`read_facts`]: relations with a prompt template and subject | answer lines (data/facts).
//! - [`encode`]: prompt token ids and the position of the last subject token.
//! - [`judge`]: does a continuation start with one of the accepted answers?
//! - [`KeyCapture`] / [`Swap`]: hooks that read / replace the residual stream at one slot.
//! - [`greedy`] and [`answer`]: a short greedy continuation that stops once judged.
//! - [`Map`], [`procrustes`], [`haar`]: the fitted map and its random control.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use candle_core::{DType, IndexOp, Tensor};
use nalgebra::{DMatrix, DVector};
use rand::{Rng, SeedableRng, rngs::StdRng};

use crate::hooks::{Hook, HookCtx, Phase, Site};
use crate::kv::{KvCache, Origin, Slot};
use crate::model::Model;
use crate::sampling::argmax;
use crate::tokens::Tok;

/// One fact: a subject under a relation, with every answer that counts as right.
#[derive(Clone, Debug)]
pub struct Fact {
    pub relation: String,
    pub subject: String,
    /// Accepted answers; the first is the canonical one.
    pub answers: Vec<String>,
    /// The whole prompt, e.g. "The capital of France is".
    pub prompt: String,
    /// The prompt up to and including the subject, e.g. "The capital of France".
    pub prefix: String,
}

impl Fact {
    /// True if no accepted answer of one fact is an accepted answer of the other, so a
    /// swap between them has a clear right answer.
    pub fn differs(&self, other: &Fact) -> bool {
        let lower = |f: &Fact| f.answers.iter().map(|a| a.to_lowercase()).collect::<Vec<_>>();
        let (a, b) = (lower(self), lower(other));
        !a.iter().any(|x| b.contains(x))
    }
}

/// Read every `*.txt` in `dir`, in file-name order. Each file is one relation: a
/// `template:` line with `{}` where the subject goes, then `subject | answer | ...`
/// lines. `#` lines are comments.
pub fn read_facts(dir: impl AsRef<Path>) -> Result<Vec<Fact>> {
    let dir = dir.as_ref();
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .with_context(|| format!("reading {}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "txt"))
        .collect();
    files.sort();
    let mut facts = Vec::new();
    for path in files {
        let relation = path.file_stem().unwrap_or_default().to_string_lossy().to_string();
        let text = std::fs::read_to_string(&path)?;
        let mut template: Option<String> = None;
        for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
            if let Some(t) = line.strip_prefix("template:") {
                let t = t.trim().to_string();
                ensure!(t.matches("{}").count() == 1, "{}: the template needs exactly one {{}}", path.display());
                ensure!(!t.starts_with("{}"), "{}: put some text before the subject", path.display());
                template = Some(t);
                continue;
            }
            let Some(t) = &template else { bail!("{}: facts before the template line", path.display()) };
            let mut parts = line.split('|').map(str::trim).filter(|s| !s.is_empty());
            let subject = parts.next().context("empty fact")?.to_string();
            let answers: Vec<String> = parts.map(String::from).collect();
            ensure!(!answers.is_empty(), "{}: no answer for {subject}", path.display());
            let at = t.find("{}").unwrap();
            facts.push(Fact {
                relation: relation.clone(),
                prompt: t.replace("{}", &subject),
                prefix: format!("{}{}", &t[..at], subject),
                subject,
                answers,
            });
        }
    }
    Ok(facts)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Split {
    Train,
    Val,
    Test,
}

/// Split by subject (70 / 10 / 20), so a subject that appears under several relations
/// ("France" for its capital, language and currency) is always on the same side.
pub fn split_of(subject: &str) -> Split {
    // FNV-1a: stable across runs and platforms.
    let mut h: u64 = 0xcbf29ce484222325;
    for b in subject.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    match h % 10 {
        0..=6 => Split::Train,
        7 => Split::Val,
        _ => Split::Test,
    }
}

/// A prompt as one model's tokenizer sees it.
#[derive(Clone, Debug)]
pub struct Encoded {
    pub ids: Vec<u32>,
    /// Index of the last subject token.
    pub at: usize,
}

/// Token ids of `fact.prompt` (with BOS where the tokenizer adds one) and the index of
/// the last subject token. `None` if the prefix does not tokenize as a prefix of the
/// whole prompt, so there is no clean subject boundary.
pub fn encode(tok: &Tok, fact: &Fact) -> Result<Option<Encoded>> {
    let ids = tok.encode(&fact.prompt, true)?;
    let pre = tok.encode(&fact.prefix, true)?;
    if pre.is_empty() || pre.len() >= ids.len() || ids[..pre.len()] != pre[..] {
        return Ok(None);
    }
    Ok(Some(Encoded { ids, at: pre.len() - 1 }))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Yes,
    No,
    /// Could still go either way: the text so far is a prefix of an answer, or an
    /// answer with nothing after it yet.
    Open,
}

fn norm(s: &str) -> String {
    s.trim_start_matches(|c: char| c.is_whitespace() || "\"'“”‘’«»:*".contains(c)).to_lowercase()
}

/// Does `text` start with an accepted answer (or "the" + answer), ignoring case,
/// leading space and quotes, and ending at a word boundary? `done` says the
/// continuation is over, which settles an answer with nothing after it.
pub fn judge(text: &str, answers: &[String], done: bool) -> Verdict {
    let t = norm(text);
    let mut open = false;
    for a in answers {
        let a = a.to_lowercase();
        for cand in [a.clone(), format!("the {a}")] {
            if let Some(rest) = t.strip_prefix(cand.as_str()) {
                match rest.chars().next() {
                    None if done => return Verdict::Yes,
                    None => open = true,
                    Some(c) if c.is_alphanumeric() => {}
                    Some(_) => return Verdict::Yes,
                }
            } else if cand.starts_with(t.as_str()) {
                open = true;
            }
        }
    }
    if open && !done { Verdict::Open } else { Verdict::No }
}

/// Records the residual stream after every block at one slot, as f32 (hidden,).
pub struct KeyCapture {
    pub at: usize,
    pub keys: Vec<Option<Tensor>>,
}

impl KeyCapture {
    pub fn new(at: usize, n_layers: usize) -> Self {
        Self { at, keys: vec![None; n_layers] }
    }
}

impl Hook for KeyCapture {
    fn activation(&mut self, ctx: &HookCtx<'_>, x: Tensor) -> Result<Tensor> {
        if let Site::Resid(l) = ctx.site {
            let t = x.dim(1)?;
            if (ctx.first_slot..ctx.first_slot + t).contains(&self.at) {
                self.keys[l] = Some(x.i((0, self.at - ctx.first_slot))?.to_dtype(DType::F32)?);
            }
        }
        Ok(x)
    }
}

/// Replaces the residual stream after block `layer` at slot `at` with `key`. Later
/// blocks, and every later token, see the swapped key; earlier blocks at that slot
/// keep the original.
pub struct Swap {
    pub layer: usize,
    pub at: usize,
    key: Tensor,
}

impl Swap {
    pub fn new(model: &Model, layer: usize, at: usize, key: &[f32]) -> Result<Self> {
        ensure!(key.len() == model.hidden_size(), "key has {} dims, the model {}", key.len(), model.hidden_size());
        let key = Tensor::from_slice(key, (1, 1, key.len()), model.device())?.to_dtype(model.dtype())?;
        Ok(Self { layer, at, key })
    }
}

impl Hook for Swap {
    fn activation(&mut self, ctx: &HookCtx<'_>, x: Tensor) -> Result<Tensor> {
        if ctx.site != Site::Resid(self.layer) {
            return Ok(x);
        }
        let t = x.dim(1)?;
        if !(ctx.first_slot..ctx.first_slot + t).contains(&self.at) {
            return Ok(x);
        }
        let i = self.at - ctx.first_slot;
        let mut parts = Vec::with_capacity(3);
        if i > 0 {
            parts.push(x.narrow(1, 0, i)?);
        }
        parts.push(self.key.to_dtype(x.dtype())?);
        if i + 1 < t {
            parts.push(x.narrow(1, i + 1, t - i - 1)?);
        }
        Ok(Tensor::cat(&parts, 1)?)
    }
}

/// Greedy continuation of `ids` on a throwaway cache with `hooks` on every step. Stops
/// at an end token, after `max_new` tokens, or when `stop` says so.
pub fn greedy(
    model: &Model,
    ids: &[u32],
    hooks: &mut [&mut dyn Hook],
    max_new: usize,
    eos: &[u32],
    mut stop: impl FnMut(&[u32]) -> bool,
) -> Result<Vec<u32>> {
    ensure!(!ids.is_empty(), "nothing to continue");
    let mut cache = KvCache::new(model.n_layers());
    let mut rows: Vec<Slot> = ids
        .iter()
        .enumerate()
        .map(|(i, &t)| Slot { token: t, pos: i as i64, visible: true, origin: Origin::Prompt, embed: None })
        .collect();
    let mut emb = model.embed(ids)?;
    let mut out = Vec::new();
    while out.len() < max_new {
        let fwd = model.forward(&emb, &rows, &cache, Phase::Probe, hooks)?;
        let next = argmax(&model.logits(&fwd.hidden.i((0, rows.len() - 1))?)?);
        if eos.contains(&next) {
            break;
        }
        out.push(next);
        if out.len() >= max_new || stop(&out) {
            break;
        }
        let pos = rows.last().map_or(0, |s| s.pos + 1);
        cache.commit(fwd.kv, rows)?;
        rows = vec![Slot { token: next, pos, visible: true, origin: Origin::Generated, embed: None }];
        emb = model.embed(&[next])?;
    }
    Ok(out)
}

/// Continue `ids` greedily until the text is judged against `answers`. Returns the
/// text and whether it gave one of them.
pub fn answer(
    model: &Model,
    tok: &Tok,
    ids: &[u32],
    answers: &[String],
    hooks: &mut [&mut dyn Hook],
    eos: &[u32],
) -> Result<(String, bool)> {
    let longest = answers
        .iter()
        .map(|a| tok.encode(&format!(" the {a}"), false).map(|v| v.len()))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .max()
        .unwrap_or(1);
    // One more token than the longest answer, to see the word end; a little slack for
    // a leading newline or quote.
    let max_new = (longest + 2).min(16);
    let out = greedy(model, ids, hooks, max_new, eos, |o| {
        tok.decode_clean(o).map_or(true, |t| judge(&t, answers, false) != Verdict::Open)
    })?;
    let text = tok.decode_clean(&out)?;
    let ok = judge(&text, answers, true) == Verdict::Yes;
    Ok((text, ok))
}

/// Keys as columns: (d, n), in f64.
pub fn stack(keys: &[&[f32]]) -> DMatrix<f64> {
    let d = keys.first().map_or(0, |k| k.len());
    DMatrix::from_fn(d, keys.len(), |i, j| keys[j][i] as f64)
}

/// Column mean and the centred matrix.
pub fn center(z: &DMatrix<f64>) -> (DVector<f64>, DMatrix<f64>) {
    let mu = z.column_mean();
    let mut c = z.clone();
    for mut col in c.column_iter_mut() {
        col -= &mu;
    }
    (mu, c)
}

/// How the global scale is chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scale {
    /// ‖Z̃_B‖ / ‖Z̃_A‖: the mapped keys have B's overall spread.
    Spread,
    /// ‖Z̃_A‖ / ‖Z̃_B‖, as the post prints it.
    AsPrinted,
    /// The least-squares s for the fitted R: ⟨Z̃_B, R Z̃_A⟩ / ‖R Z̃_A‖².
    LeastSquares,
    One,
}

/// What R does to directions the training keys never span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fill {
    /// R = U Vᵀ from the full thin SVD, as numpy / scipy compute it: directions outside
    /// the training span are still rotated somewhere (an arbitrary completion).
    Full,
    /// Only the singular directions with σ > 0: outside the span, R is zero.
    Span,
}

/// z_B = μ_B + s · R · (z_A − μ_A).
#[derive(Clone, Debug)]
pub struct Map {
    pub mu_a: DVector<f64>,
    pub mu_b: DVector<f64>,
    /// (d_B, d_A).
    pub r: DMatrix<f64>,
    pub s: f64,
}

impl Map {
    pub fn apply(&self, z: &[f32]) -> Vec<f32> {
        let v = DVector::from_iterator(z.len(), z.iter().map(|&x| x as f64)) - &self.mu_a;
        let out = &self.mu_b + (&self.r * v) * self.s;
        out.iter().map(|&x| x as f32).collect()
    }

    /// This map followed by `next` (A -> B, then B -> C), as one affine map A -> C.
    pub fn then(&self, next: &Map) -> Map {
        Map {
            mu_a: self.mu_a.clone(),
            mu_b: &next.mu_b + (&next.r * (&self.mu_b - &next.mu_a)) * next.s,
            r: &next.r * &self.r,
            s: self.s * next.s,
        }
    }
}

/// The Procrustes rotation taking centred A keys onto centred B keys (columns paired).
pub fn rotation(za: &DMatrix<f64>, zb: &DMatrix<f64>, fill: Fill) -> DMatrix<f64> {
    let m = zb * za.transpose();
    let svd = m.svd(true, true);
    let u = svd.u.expect("u");
    let mut vt = svd.v_t.expect("v_t");
    if fill == Fill::Span {
        let tol = svd.singular_values.max() * 1e-9;
        for (i, &s) in svd.singular_values.iter().enumerate() {
            if s <= tol {
                vt.row_mut(i).fill(0.0);
            }
        }
    }
    u * vt
}

fn scale_for(kind: Scale, za: &DMatrix<f64>, zb: &DMatrix<f64>, r: &DMatrix<f64>) -> f64 {
    match kind {
        Scale::Spread => zb.norm() / za.norm(),
        Scale::AsPrinted => za.norm() / zb.norm(),
        Scale::LeastSquares => {
            let rz = r * za;
            zb.dot(&rz) / rz.norm_squared()
        }
        Scale::One => 1.0,
    }
}

/// Fit the map from paired keys (column j of `a` and of `b` are the same fact).
pub fn procrustes(a: &DMatrix<f64>, b: &DMatrix<f64>, scale: Scale, fill: Fill) -> Map {
    let (mu_a, za) = center(a);
    let (mu_b, zb) = center(b);
    let r = rotation(&za, &zb, fill);
    let s = scale_for(scale, &za, &zb, &r);
    Map { mu_a, mu_b, r, s }
}

/// A map with the same means and scale rule but a rotation you supply (the controls).
pub fn with_rotation(a: &DMatrix<f64>, b: &DMatrix<f64>, r: DMatrix<f64>, scale: Scale) -> Map {
    let (mu_a, za) = center(a);
    let (mu_b, zb) = center(b);
    let s = scale_for(scale, &za, &zb, &r);
    Map { mu_a, mu_b, r, s }
}

/// A uniformly random (Haar) semi-orthogonal (d_b, d_a) matrix.
pub fn haar(d_b: usize, d_a: usize, seed: u64) -> DMatrix<f64> {
    let mut rng = StdRng::seed_from_u64(seed);
    let g = DMatrix::from_fn(d_b, d_a, |_, _| {
        // Box-Muller.
        let (u1, u2): (f64, f64) = (rng.random::<f64>().max(1e-300), rng.random());
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    });
    let svd = g.svd(true, true);
    svd.u.expect("u") * svd.v_t.expect("v_t")
}

/// A deterministic shuffle of 0..n (for the shuffled-pairs control).
pub fn permutation(n: usize, seed: u64) -> Vec<usize> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut p: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        p.swap(i, rng.random_range(0..=i));
    }
    p
}

/// The top `k` principal directions of centred columns `z` (d, n), as orthonormal
/// columns (d, k'), largest first. k' = min(k, rank of `z`).
pub fn principal(z: &DMatrix<f64>, k: usize) -> DMatrix<f64> {
    let svd = z.clone().svd(true, false);
    let u = svd.u.expect("u");
    let sv = &svd.singular_values;
    let tol = sv.max() * 1e-9;
    let mut order: Vec<usize> = (0..sv.len()).filter(|&i| sv[i] > tol).collect();
    order.sort_by(|&i, &j| sv[j].total_cmp(&sv[i]));
    order.truncate(k);
    DMatrix::from_fn(z.nrows(), order.len(), |r, c| u[(r, order[c])])
}

/// The rotation fitted in each model's top-`k` principal subspace of its training keys
/// (the post's compression curve). A key is projected onto A's top k components,
/// rotated onto B's, and B's other components are left at their training mean.
/// The scale matches B's spread within its top k.
pub fn procrustes_top(a: &DMatrix<f64>, b: &DMatrix<f64>, k: usize) -> Map {
    let (mu_a, za) = center(a);
    let (mu_b, zb) = center(b);
    let (pa, pb) = (principal(&za, k), principal(&zb, k));
    let (ca, cb) = (pa.transpose() * &za, pb.transpose() * &zb);
    let rk = rotation(&ca, &cb, Fill::Full);
    let s = cb.norm() / ca.norm();
    Map { mu_a, mu_b, r: &pb * rk * pa.transpose(), s }
}

/// Ridge regression from centred A keys to centred B keys (a baseline for the
/// rotation): W = Z̃_B (Z̃_Aᵀ Z̃_A + λ I)⁻¹ Z̃_Aᵀ, the dual form, cheap when there are
/// fewer keys than dimensions. λ = `alpha` · ‖Z̃_A‖² / n, so `alpha` is relative to
/// the mean squared key length. With `rescale`, s makes the mapped training keys as
/// spread out as B's (ridge shrinks them); otherwise s = 1.
pub fn ridge(a: &DMatrix<f64>, b: &DMatrix<f64>, alpha: f64, rescale: bool) -> Map {
    let (mu_a, za) = center(a);
    let (mu_b, zb) = center(b);
    let n = za.ncols();
    let lambda = alpha * za.norm_squared() / n as f64;
    let gram = za.transpose() * &za + DMatrix::identity(n, n) * lambda;
    let x = gram.cholesky().expect("λ > 0 makes the Gram matrix positive definite").solve(&za.transpose());
    let r = &zb * x;
    let s = if rescale { zb.norm() / (&r * &za).norm() } else { 1.0 };
    Map { mu_a, mu_b, r, s }
}

/// Teacher-forced log-probability of each continuation `conts[i]` after `ids`, with
/// `hooks` on every run (a [`Swap`] in the prompt acts once, on the prompt run). The
/// prompt is run once and its cache shared.
pub fn continuation_logprobs(model: &Model, ids: &[u32], conts: &[Vec<u32>], hooks: &mut [&mut dyn Hook]) -> Result<Vec<f64>> {
    ensure!(!ids.is_empty(), "no prompt");
    let log_softmax = |l: Vec<f32>| {
        let m = l.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let z = l.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln() + m;
        l.into_iter().map(move |x| x as f64 - z).collect::<Vec<f64>>()
    };
    let slot = |t: u32, p: usize, origin| Slot { token: t, pos: p as i64, visible: true, origin, embed: None };
    let rows: Vec<Slot> = ids.iter().enumerate().map(|(i, &t)| slot(t, i, Origin::Prompt)).collect();
    let mut cache = KvCache::new(model.n_layers());
    let fwd = model.forward(&model.embed(ids)?, &rows, &cache, Phase::Probe, hooks)?;
    let first = log_softmax(model.logits(&fwd.hidden.i((0, ids.len() - 1))?)?);
    cache.commit(fwd.kv, rows)?;
    let mut out = Vec::with_capacity(conts.len());
    for c in conts {
        ensure!(!c.is_empty(), "empty continuation");
        let mut lp = first[c[0] as usize];
        if c.len() > 1 {
            let head = &c[..c.len() - 1];
            let rows: Vec<Slot> = head.iter().enumerate().map(|(j, &t)| slot(t, ids.len() + j, Origin::Generated)).collect();
            let fwd = model.forward(&model.embed(head)?, &rows, &cache, Phase::Probe, hooks)?;
            for j in 1..c.len() {
                lp += log_softmax(model.logits(&fwd.hidden.i((0, j - 1))?)?)[c[j] as usize];
            }
        }
        out.push(lp);
    }
    Ok(out)
}
