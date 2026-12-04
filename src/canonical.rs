//! One shared key space for many models, after Plato's Key.
//!
//! Plato's Key fits a rotation for every ordered pair of models. Chaining two of those
//! maps (A → M → C) transfers about as well as the direct one, which suggests the
//! pairs share one space. This module fits that space directly, by generalized
//! Procrustes analysis: every model ("view") gets one orthogonal map into a common
//! `dim`-dimensional space, and A → B is A → canonical → B. With n models that is n
//! maps instead of n(n − 1).
//!
//! ```text
//! x_i  = s_i (z_i − μ_i)            centre, then scale to unit RMS key length
//! c    ≈ R_i x_i + o_i              R_i: (dim, d_i), orthonormal rows
//! z_B  = μ_B + R_Bᵀ (R_A x_A + o_A − o_B) / s_B
//! ```
//!
//! The offset o_i is there because each view is centred on its own facts (the ones
//! its model recalls), and those means differ between views.
//!
//! Views need not share every fact: a fact counts for the views that have it (in
//! Plato's Key, the models that recall it), and the canonical point of a fact is the
//! mean of its views' rotated keys. The fit alternates: rotate each view onto the
//! current canonical points (orthogonal Procrustes), then re-average, until the
//! residual stops falling. It starts from the largest view's top `dim` principal
//! components, adding the other views one at a time.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use candle_core::{Device, Tensor};
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

use crate::align::{self, Fact, Fill, Map, Swap};
use crate::hooks::Hook;
use crate::model::Model;
use crate::tokens::Tok;

/// One model's map into the canonical space.
#[derive(Clone, Debug)]
pub struct View {
    pub name: String,
    /// The model's repo id ("Qwen/Qwen3-0.6B"), so a host can find the view for the
    /// model it is running. Empty if unknown.
    pub repo: String,
    /// The block whose residual stream (at the last subject token) is the key.
    pub block: usize,
    pub mu: DVector<f64>,
    /// (dim, d): orthonormal rows when dim ≤ d.
    pub r: DMatrix<f64>,
    /// Where this view's mean key sits in the canonical space, (dim,).
    pub offset: DVector<f64>,
    /// Scale into the canonical space (about 1 / RMS length of the centred training keys).
    pub s: f64,
    /// Training facts this view was fitted on.
    pub facts: usize,
}

impl View {
    pub fn to_canonical(&self, z: &[f32]) -> DVector<f64> {
        let v = DVector::from_iterator(z.len(), z.iter().map(|&x| x as f64)) - &self.mu;
        (&self.r * v) * self.s + &self.offset
    }

    pub fn from_canonical(&self, c: &DVector<f64>) -> Vec<f32> {
        let z = &self.mu + (self.r.transpose() * (c - &self.offset)) / self.s;
        z.iter().map(|&x| x as f32).collect()
    }
}

#[derive(Clone, Debug)]
pub struct Canonical {
    pub dim: usize,
    pub views: Vec<View>,
    /// Mean over views of ‖g_i R_i x_i − c̃‖² / ‖c̃‖², c̃ the view's canonical points
    /// centred on its facts: 0 is a perfect fit, 1 is no better than the centre.
    pub residual: f64,
    pub iterations: usize,
}

/// Fit the canonical space. `keys[i]` is view i's keys as columns (d_i, n), the same
/// n facts in every view; `has[i][j]` says whether view i has fact j (its column is
/// ignored otherwise). Facts that fewer than two views have are left out.
pub fn fit(names: &[String], blocks: &[usize], keys: &[DMatrix<f64>], has: &[Vec<bool>], dim: usize, max_iter: usize) -> Result<Canonical> {
    let k = keys.len();
    ensure!(k >= 2 && names.len() == k && blocks.len() == k && has.len() == k, "need two or more views, each named, with a block and a fact mask");
    let n = keys[0].ncols();
    ensure!(keys.iter().all(|z| z.ncols() == n) && has.iter().all(|h| h.len() == n), "every view needs the same facts");
    let shared: Vec<bool> = (0..n).map(|j| has.iter().filter(|h| h[j]).count() >= 2).collect();
    let sets: Vec<Vec<usize>> = has.iter().map(|h| (0..n).filter(|&j| h[j] && shared[j]).collect()).collect();
    for (i, s) in sets.iter().enumerate() {
        ensure!(s.len() >= 2, "{} shares only {} facts with the other views", names[i], s.len());
    }

    // Centre and scale each view on its own facts.
    let mut mus = Vec::with_capacity(k);
    let mut scales = Vec::with_capacity(k);
    let mut xs = Vec::with_capacity(k);
    for (z, set) in keys.iter().zip(&sets) {
        let sub = z.select_columns(set);
        let (mu, c) = align::center(&sub);
        let s = (set.len() as f64).sqrt() / c.norm();
        mus.push(mu);
        scales.push(s);
        xs.push(c * s); // (d_i, |set|)
    }

    // Initialise: the largest view's principal coordinates, then each other view
    // rotated onto the facts placed so far, filling in the facts it adds.
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(sets[i].len()));
    let mut c = DMatrix::<f64>::zeros(dim, n);
    let mut placed = vec![false; n];
    let first = order[0];
    let p = align::principal(&xs[first], dim);
    let coords = p.transpose() * &xs[first];
    for (col, &j) in sets[first].iter().enumerate() {
        c.view_mut((0, j), (coords.nrows(), 1)).copy_from(&coords.column(col));
        placed[j] = true;
    }
    for &i in &order[1..] {
        let cols: Vec<usize> = (0..sets[i].len()).filter(|&col| placed[sets[i][col]]).collect();
        ensure!(cols.len() >= 2, "{} shares too few facts with the views before it", names[i]);
        let facts: Vec<usize> = cols.iter().map(|&col| sets[i][col]).collect();
        let r = align::rotation(&xs[i].select_columns(&cols), &c.select_columns(&facts), Fill::Full);
        let rx = &r * &xs[i];
        for (col, &j) in sets[i].iter().enumerate() {
            if !placed[j] {
                c.set_column(j, &rx.column(col));
                placed[j] = true;
            }
        }
    }

    // Alternate: rotate every view onto the canonical points, then re-average.
    let mut rs: Vec<DMatrix<f64>> = vec![DMatrix::zeros(0, 0); k];
    let mut offsets: Vec<DVector<f64>> = vec![DVector::zeros(dim); k];
    let predict = |r: &DMatrix<f64>, x: &DMatrix<f64>, o: &DVector<f64>| {
        let mut rx = r * x;
        for mut col in rx.column_iter_mut() {
            col += o;
        }
        rx
    };
    // A gain per view on top of its unit-RMS scale, fitted to match the spread of its
    // target (as Scale::Spread does pairwise); the canonical points are renormalised to
    // unit RMS each round so the gains cannot all shrink together.
    let mut gains = vec![1.0f64; k];
    let mut residual = f64::INFINITY;
    let mut iterations = 0;
    for it in 0..max_iter.max(1) {
        iterations = it + 1;
        for i in 0..k {
            let (o, target) = align::center(&c.select_columns(&sets[i]));
            rs[i] = align::rotation(&xs[i], &target, Fill::Full);
            gains[i] = target.norm() / (&rs[i] * &xs[i]).norm();
            offsets[i] = o;
        }
        let mut sum = DMatrix::<f64>::zeros(dim, n);
        let mut count = vec![0usize; n];
        for i in 0..k {
            let rx = predict(&(&rs[i] * gains[i]), &xs[i], &offsets[i]);
            for (col, &j) in sets[i].iter().enumerate() {
                let mut dst = sum.column_mut(j);
                dst += rx.column(col);
                count[j] += 1;
            }
        }
        let used: Vec<usize> = (0..n).filter(|&j| count[j] > 0).collect();
        for &j in &used {
            let mut col = sum.column_mut(j);
            col /= count[j] as f64;
        }
        let (centre, _) = align::center(&sum.select_columns(&used));
        for &j in &used {
            let mut col = sum.column_mut(j);
            col -= &centre;
        }
        let rms = sum.norm() / (used.len() as f64).sqrt();
        c = sum / rms;
        // How far each view's rotated keys sit from the new points (centred on its facts).
        let err: f64 = (0..k)
            .map(|i| {
                let (_, target) = align::center(&c.select_columns(&sets[i]));
                let rx = &rs[i] * &xs[i];
                let g = target.norm() / rx.norm();
                (rx * g - &target).norm_squared() / target.norm_squared()
            })
            .sum::<f64>()
            / k as f64;
        // Stop when a round improves the residual by less than a millionth of itself.
        let done = (residual - err).abs() <= 1e-6 * err || err < 1e-14;
        residual = err;
        if done {
            break;
        }
    }
    let views = (0..k)
        .map(|i| View {
            name: names[i].clone(),
            repo: String::new(),
            block: blocks[i],
            mu: mus[i].clone(),
            r: rs[i].clone(),
            offset: offsets[i].clone(),
            s: scales[i] * gains[i],
            facts: sets[i].len(),
        })
        .collect();
    Ok(Canonical { dim, views, residual, iterations })
}

#[derive(Serialize, Deserialize)]
struct Meta {
    dim: usize,
    residual: f64,
    iterations: usize,
    views: Vec<ViewMeta>,
}

#[derive(Serialize, Deserialize)]
struct ViewMeta {
    name: String,
    #[serde(default)]
    repo: String,
    block: usize,
    hidden: usize,
    s: f64,
    facts: usize,
}

impl Canonical {
    pub fn view(&self, name: &str) -> Option<&View> {
        self.views.iter().find(|v| v.name == name)
    }

    /// The view for a model, by repo id.
    pub fn view_for_repo(&self, repo: &str) -> Option<&View> {
        self.views.iter().find(|v| !v.repo.is_empty() && v.repo == repo)
    }

    /// A → canonical → B as one affine map, usable wherever a pairwise [`Map`] is.
    pub fn map(&self, a: &str, b: &str) -> Result<Map> {
        let va = self.view(a).with_context(|| format!("{a} is not in the canonical space"))?;
        let vb = self.view(b).with_context(|| format!("{b} is not in the canonical space"))?;
        // μ_B + R_Bᵀ (s_A R_A (z − μ_A) + o_A − o_B) / s_B, written as μ' + s R (z − μ_A).
        let mu_b = &vb.mu + vb.r.transpose() * (&va.offset - &vb.offset) / vb.s;
        Ok(Map { mu_a: va.mu.clone(), mu_b, r: vb.r.transpose() * &va.r, s: va.s / vb.s })
    }

    /// Writes `canonical.json` (dims, blocks, scales) and `canonical.safetensors`
    /// (`<name>.r` (dim, d), `<name>.mu` (d,) and `<name>.offset` (dim,) per view, f32)
    /// into `dir`.
    pub fn save(&self, dir: impl AsRef<Path>) -> Result<()> {
        let dir = dir.as_ref();
        std::fs::create_dir_all(dir)?;
        let mut tensors = HashMap::new();
        for v in &self.views {
            let r: Vec<f32> = v.r.transpose().iter().map(|&x| x as f32).collect(); // row-major
            tensors.insert(format!("{}.r", v.name), Tensor::from_vec(r, (v.r.nrows(), v.r.ncols()), &Device::Cpu)?);
            let mu: Vec<f32> = v.mu.iter().map(|&x| x as f32).collect();
            tensors.insert(format!("{}.mu", v.name), Tensor::from_vec(mu, v.mu.len(), &Device::Cpu)?);
            let o: Vec<f32> = v.offset.iter().map(|&x| x as f32).collect();
            tensors.insert(format!("{}.offset", v.name), Tensor::from_vec(o, v.offset.len(), &Device::Cpu)?);
        }
        candle_core::safetensors::save(&tensors, dir.join("canonical.safetensors"))?;
        let meta = Meta {
            dim: self.dim,
            residual: self.residual,
            iterations: self.iterations,
            views: self
                .views
                .iter()
                .map(|v| ViewMeta { name: v.name.clone(), repo: v.repo.clone(), block: v.block, hidden: v.mu.len(), s: v.s, facts: v.facts })
                .collect(),
        };
        std::fs::write(dir.join("canonical.json"), serde_json::to_string_pretty(&meta)?)?;
        Ok(())
    }

    pub fn load(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        Self::from_bytes(&std::fs::read_to_string(dir.join("canonical.json"))?, &std::fs::read(dir.join("canonical.safetensors"))?)
    }

    /// From `canonical.json`'s text and `canonical.safetensors`' bytes.
    pub fn from_bytes(json: &str, safetensors: &[u8]) -> Result<Self> {
        let meta: Meta = serde_json::from_str(json)?;
        let t = candle_core::safetensors::load_buffer(safetensors, &Device::Cpu)?;
        let views = meta
            .views
            .into_iter()
            .map(|m| {
                let r = t.get(&format!("{}.r", m.name)).with_context(|| format!("no {}.r", m.name))?.to_vec2::<f32>()?;
                let mu = t.get(&format!("{}.mu", m.name)).with_context(|| format!("no {}.mu", m.name))?.to_vec1::<f32>()?;
                let o = t.get(&format!("{}.offset", m.name)).with_context(|| format!("no {}.offset", m.name))?.to_vec1::<f32>()?;
                ensure!(mu.len() == m.hidden && r.first().is_some_and(|row| row.len() == m.hidden), "{}: wrong shapes", m.name);
                Ok(View {
                    r: DMatrix::from_fn(r.len(), m.hidden, |i, j| r[i][j] as f64),
                    mu: DVector::from_iterator(mu.len(), mu.into_iter().map(f64::from)),
                    offset: DVector::from_iterator(o.len(), o.into_iter().map(f64::from)),
                    name: m.name,
                    repo: m.repo,
                    block: m.block,
                    s: m.s,
                    facts: m.facts,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Canonical { dim: meta.dim, views, residual: meta.residual, iterations: meta.iterations })
    }
}

/// What the recipient does with one key in the slot (see [`trials`]).
#[derive(Clone, Debug, Serialize)]
pub struct Trial {
    pub label: String,
    /// A short greedy continuation.
    pub text: String,
    /// Probability of the key's fact's answer (y's) and of the prompt's own (x's),
    /// as the next words.
    pub p_key: f64,
    pub p_prompt: f64,
    /// The continuation starts with y's answer / x's answer.
    pub says_key: bool,
    pub says_prompt: bool,
}

/// Run `model` on fact `x`'s prompt ("The capital of Germany is") with the residual
/// stream after `block`, at x's last subject token, replaced by each key in turn
/// (`None`: left alone), and report what it says: a greedy continuation of up to
/// `max_new` tokens and the probabilities of y's answer and x's answer.
pub fn trials(
    model: &Model,
    tok: &Tok,
    eos: &[u32],
    x: &Fact,
    y: &Fact,
    block: usize,
    keys: Vec<(String, Option<Vec<f32>>)>,
    max_new: usize,
) -> Result<Vec<Trial>> {
    let e = align::encode(tok, x)?.with_context(|| format!("no clean subject boundary in {:?} for this tokenizer", x.prompt))?;
    let conts = vec![tok.encode(&format!(" {}", y.answers[0]), false)?, tok.encode(&format!(" {}", x.answers[0]), false)?];
    let mut out = Vec::with_capacity(keys.len());
    for (label, key) in keys {
        let (ids, lp) = match &key {
            Some(k) => {
                let mut sw = Swap::new(model, block, e.at, k)?;
                let ids = align::greedy(model, &e.ids, &mut [&mut sw as &mut dyn Hook], max_new, eos, |_| false)?;
                let mut sw = Swap::new(model, block, e.at, k)?;
                (ids, align::continuation_logprobs(model, &e.ids, &conts, &mut [&mut sw as &mut dyn Hook])?)
            }
            None => (align::greedy(model, &e.ids, &mut [], max_new, eos, |_| false)?, align::continuation_logprobs(model, &e.ids, &conts, &mut [])?),
        };
        let text = tok.decode_clean(&ids)?;
        out.push(Trial {
            label,
            says_key: align::judge(&text, &y.answers, true) == align::Verdict::Yes,
            says_prompt: align::judge(&text, &x.answers, true) == align::Verdict::Yes,
            p_key: lp[0].exp(),
            p_prompt: lp[1].exp(),
            text,
        });
    }
    Ok(out)
}
