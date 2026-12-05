//! A map of the canonical key space: every known subject placed in it, for plotting
//! new inputs next to them.
//!
//! Each fact's point is the mean of its models' keys taken into the canonical space
//! ([`crate::canonical`]). The map is the top three principal components of those
//! points. A new input (a typed word, or anything else that ends as a key in one of
//! the space's models) is placed with the same projection, and compared with the
//! known subjects by cosine about the points' centre.
//!
//! Saved next to the space as `atlas.json` (the facts, their 3D coordinates, the
//! projection, and how often one model's key finds the same subject among another's)
//! and `atlas.safetensors` (`points`, (n, dim), f32).

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use candle_core::{Device, Tensor};
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

use crate::align::{self, Fact, KeyCapture, Split};
use crate::canonical::Canonical;
use crate::hooks::Hook;
use crate::model::Model;
use crate::tokens::Tok;

/// The template a fact's prompt came from, with `{}` for the subject.
pub fn template(f: &Fact) -> String {
    let head = &f.prefix[..f.prefix.len() - f.subject.len()];
    format!("{head}{{}}{}", &f.prompt[f.prefix.len()..])
}

/// The text before the subject in `template` with `text` as the subject: the part a
/// key depends on. With no template, `text` alone.
pub fn prefix(template: Option<&str>, text: &str) -> String {
    match template.and_then(|t| t.split_once("{}")) {
        Some((head, _)) => format!("{head}{text}"),
        None => text.to_string(),
    }
}

/// `model`'s key for `prefix`: the residual stream after `block` at its last token.
/// Only the tokens up to the subject matter (attention is causal), so the rest of a
/// prompt is not run.
pub fn key(model: &Model, tok: &Tok, prefix: &str, block: usize) -> Result<Vec<f32>> {
    key_ids(model, &tok.encode(prefix, true)?, block)
}

/// `model`'s key for these token ids: the residual stream after `block` at the last one.
pub fn key_ids(model: &Model, ids: &[u32], block: usize) -> Result<Vec<f32>> {
    ensure!(!ids.is_empty(), "nothing to read a key from");
    ensure!(block < model.n_layers(), "block {block} is past the model's {} blocks", model.n_layers());
    let mut cap = KeyCapture::new(ids.len() - 1, model.n_layers());
    align::greedy(model, ids, &mut [&mut cap as &mut dyn Hook], 1, &[], |_| false)?;
    Ok(cap.keys[block].take().context("no key captured")?.to_vec1::<f32>()?)
}

/// One known subject on the map.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Entry {
    pub relation: String,
    pub subject: String,
    pub answers: Vec<String>,
    pub prompt: String,
    pub prefix: String,
    /// The models whose keys were averaged into its point.
    pub models: Vec<String>,
    /// Held out of the space's fit (Plato's Key's test split).
    pub test: bool,
    /// Its point's first three principal coordinates.
    pub xyz: [f32; 3],
}

impl Entry {
    pub fn fact(&self) -> Fact {
        Fact { relation: self.relation.clone(), subject: self.subject.clone(), answers: self.answers.clone(), prompt: self.prompt.clone(), prefix: self.prefix.clone() }
    }
}

#[derive(Clone, Debug)]
pub struct Atlas {
    pub dim: usize,
    pub entries: Vec<Entry>,
    /// (dim, n): each entry's canonical point.
    pub points: DMatrix<f64>,
    /// The points' mean, and the top three principal directions about it (3, dim).
    pub centre: DVector<f64>,
    pub axes: DMatrix<f64>,
    /// Share of the points' variance along each axis.
    pub explained: [f64; 3],
    /// "a>b": for held-out facts, how often model a's point has b's point for the same
    /// fact as its nearest among all of b's points (cosine). Chance is 1 / facts.
    pub retrieval: HashMap<String, f64>,
    /// Median cosine (about the centre) between two models' points for the same
    /// held-out fact, and for two different facts of the same relation: what
    /// "the models agree" looks like on known subjects.
    pub agree_same: f64,
    pub agree_other: f64,
}

#[derive(Serialize, Deserialize)]
struct Meta {
    dim: usize,
    explained: [f64; 3],
    centre: Vec<f64>,
    axes: Vec<Vec<f64>>,
    retrieval: HashMap<String, f64>,
    #[serde(default)]
    agree_same: f64,
    #[serde(default)]
    agree_other: f64,
    entries: Vec<Entry>,
}

fn cosine(a: &DVector<f64>, b: &DVector<f64>) -> f64 {
    a.dot(b) / (a.norm() * b.norm()).max(1e-30)
}

impl Atlas {
    /// Place every fact that at least one model has a key for. `keys` holds, per
    /// model in the space, its key for every fact at its view's block (all zeros
    /// where its tokenizer gave no clean subject boundary).
    pub fn build(space: &Canonical, facts: &[Fact], keys: &[(&str, &[Vec<f32>])]) -> Result<Atlas> {
        ensure!(!keys.is_empty(), "no keys to place");
        let views = keys
            .iter()
            .map(|(name, k)| {
                let v = space.view(name).with_context(|| format!("{name} is not in the canonical space"))?;
                ensure!(k.len() == facts.len(), "{name}: {} keys for {} facts", k.len(), facts.len());
                Ok((v, *k))
            })
            .collect::<Result<Vec<_>>>()?;
        // Each model's point for each fact, where it has a key.
        let per: Vec<Vec<Option<DVector<f64>>>> = views
            .iter()
            .map(|(v, k)| k.iter().map(|z| z.iter().any(|&x| x != 0.0).then(|| v.to_canonical(z))).collect())
            .collect();
        let mut entries = Vec::new();
        let mut cols = Vec::new();
        for (j, f) in facts.iter().enumerate() {
            let have: Vec<usize> = (0..views.len()).filter(|&i| per[i][j].is_some()).collect();
            if have.is_empty() {
                continue;
            }
            let mean = have.iter().map(|&i| per[i][j].clone().unwrap()).fold(DVector::zeros(space.dim), |a, b| a + b) / have.len() as f64;
            cols.push(mean);
            entries.push(Entry {
                relation: f.relation.clone(),
                subject: f.subject.clone(),
                answers: f.answers.clone(),
                prompt: f.prompt.clone(),
                prefix: f.prefix.clone(),
                models: have.iter().map(|&i| views[i].0.name.clone()).collect(),
                test: align::split_of(&f.subject) == Split::Test,
                xyz: [0.0; 3],
            });
        }
        ensure!(cols.len() >= 3, "only {} facts have keys", cols.len());
        let points = DMatrix::from_columns(&cols);
        let (centre, centred) = align::center(&points);
        let axes = align::principal(&centred, 3).transpose();
        ensure!(axes.nrows() == 3, "the points span fewer than three dimensions");
        let total = centred.norm_squared();
        let coords = &axes * &centred;
        let mut explained = [0.0; 3];
        for (k, e) in explained.iter_mut().enumerate() {
            *e = coords.row(k).norm_squared() / total;
        }
        for (n, e) in entries.iter_mut().enumerate() {
            e.xyz = [coords[(0, n)] as f32, coords[(1, n)] as f32, coords[(2, n)] as f32];
        }

        // Cross-model retrieval on held-out facts: does a's point find b's point for the
        // same fact among all of b's?
        let test: Vec<usize> = (0..facts.len()).filter(|&j| align::split_of(&facts[j].subject) == Split::Test).collect();
        let mut retrieval = HashMap::new();
        for (ia, (va, _)) in views.iter().enumerate() {
            for (ib, (vb, _)) in views.iter().enumerate() {
                if ia == ib {
                    continue;
                }
                let pool: Vec<(usize, DVector<f64>)> = (0..facts.len()).filter_map(|j| per[ib][j].as_ref().map(|p| (j, p - &centre))).collect();
                let (mut hits, mut n) = (0, 0);
                for &j in &test {
                    let (Some(pa), Some(_)) = (&per[ia][j], &per[ib][j]) else { continue };
                    let q = pa - &centre;
                    let best = pool.iter().max_by(|x, y| cosine(&q, &x.1).total_cmp(&cosine(&q, &y.1))).map(|x| x.0);
                    n += 1;
                    hits += (best == Some(j)) as usize;
                }
                if n > 0 {
                    retrieval.insert(format!("{}>{}", va.name, vb.name), hits as f64 / n as f64);
                }
            }
        }
        // Agreement baselines over held-out facts and every pair of models.
        let (mut same, mut other) = (Vec::new(), Vec::new());
        for ia in 0..views.len() {
            for ib in ia + 1..views.len() {
                for (t, &j) in test.iter().enumerate() {
                    let (Some(pa), Some(pb)) = (&per[ia][j], &per[ib][j]) else { continue };
                    same.push(cosine(&(pa - &centre), &(pb - &centre)));
                    // The next held-out fact of the same relation that b has.
                    let k = test[t + 1..].iter().find(|&&k| facts[k].relation == facts[j].relation && per[ib][k].is_some());
                    if let Some(&k) = k {
                        other.push(cosine(&(pa - &centre), &(per[ib][k].as_ref().unwrap() - &centre)));
                    }
                }
            }
        }
        let median = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            if v.is_empty() { 0.0 } else { v[v.len() / 2] }
        };
        let (agree_same, agree_other) = (median(same), median(other));
        Ok(Atlas { dim: space.dim, entries, points, centre, axes, explained, retrieval, agree_same, agree_other })
    }

    /// A canonical point's coordinates on the map.
    pub fn project(&self, c: &DVector<f64>) -> [f64; 3] {
        let p = &self.axes * (c - &self.centre);
        [p[0], p[1], p[2]]
    }

    /// The `k` known subjects nearest `c` by cosine about the centre, best first, as
    /// (entry index, cosine). `relation` limits them to one relation.
    pub fn nearest(&self, c: &DVector<f64>, k: usize, relation: Option<&str>) -> Vec<(usize, f64)> {
        let q = c - &self.centre;
        let mut all: Vec<(usize, f64)> = (0..self.entries.len())
            .filter(|&j| relation.is_none_or(|r| self.entries[j].relation == r))
            .map(|j| (j, cosine(&q, &(self.points.column(j) - &self.centre))))
            .collect();
        all.sort_by(|a, b| b.1.total_cmp(&a.1));
        all.truncate(k);
        all
    }

    /// The relations in file order, with each one's template.
    pub fn relations(&self) -> Vec<(String, String)> {
        let mut out: Vec<(String, String)> = Vec::new();
        for e in &self.entries {
            if !out.iter().any(|(r, _)| *r == e.relation) {
                out.push((e.relation.clone(), template(&e.fact())));
            }
        }
        out
    }

    pub fn save(&self, dir: impl AsRef<Path>) -> Result<()> {
        let dir = dir.as_ref();
        std::fs::create_dir_all(dir)?;
        let meta = Meta {
            dim: self.dim,
            explained: self.explained,
            centre: self.centre.iter().copied().collect(),
            axes: (0..3).map(|k| self.axes.row(k).iter().copied().collect()).collect(),
            retrieval: self.retrieval.clone(),
            agree_same: self.agree_same,
            agree_other: self.agree_other,
            entries: self.entries.clone(),
        };
        std::fs::write(dir.join("atlas.json"), serde_json::to_string(&meta)?)?;
        let pts: Vec<f32> = self.points.iter().map(|&x| x as f32).collect(); // (n, dim) row-major: (dim, n) column-major
        let t = Tensor::from_vec(pts, (self.points.ncols(), self.dim), &Device::Cpu)?;
        candle_core::safetensors::save(&HashMap::from([("points".to_string(), t)]), dir.join("atlas.safetensors"))?;
        Ok(())
    }

    pub fn load(dir: impl AsRef<Path>) -> Result<Atlas> {
        let dir = dir.as_ref();
        Self::from_bytes(&std::fs::read_to_string(dir.join("atlas.json"))?, &std::fs::read(dir.join("atlas.safetensors"))?)
    }

    /// From `atlas.json`'s text and `atlas.safetensors`' bytes.
    pub fn from_bytes(json: &str, safetensors: &[u8]) -> Result<Atlas> {
        let m: Meta = serde_json::from_str(json)?;
        let t = candle_core::safetensors::load_buffer(safetensors, &Device::Cpu)?;
        let pts = t.get("points").context("atlas: no points")?.to_vec2::<f32>()?;
        ensure!(pts.len() == m.entries.len() && pts.iter().all(|r| r.len() == m.dim), "atlas: points do not match the entries");
        ensure!(m.centre.len() == m.dim && m.axes.len() == 3 && m.axes.iter().all(|r| r.len() == m.dim), "atlas: wrong projection shape");
        Ok(Atlas {
            dim: m.dim,
            points: DMatrix::from_fn(m.dim, pts.len(), |i, j| pts[j][i] as f64),
            centre: DVector::from_vec(m.centre),
            axes: DMatrix::from_fn(3, m.dim, |i, j| m.axes[i][j]),
            explained: m.explained,
            retrieval: m.retrieval,
            agree_same: m.agree_same,
            agree_other: m.agree_other,
            entries: m.entries,
        })
    }
}
