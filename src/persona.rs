//! Persona space, after "The Assistant Axis" (Lu et al. 2026).
//!
//! 1. Rollouts: the model answers a fixed set of questions under each role's system
//!    prompts (and as the default Assistant). A rollout's activation is the residual
//!    stream after each block, averaged over its response tokens.
//! 2. Role vectors are the mean over a role's rollouts; the Assistant vector likewise.
//!    The **Assistant Axis** at each block is assistant - mean(roles).
//! 3. **Persona space** is the PCA of the role vectors at a block. PCs are signed so
//!    that the Assistant sits on the positive side of each (PC1 positive = more
//!    Assistant-like, as in the paper, where PC1 and the axis nearly coincide).
//!
//! From there, [`PersonaSpace`] reads where an activation sits (axis projection, PC
//! coordinates, nearest roles) and builds steers that target places in the space:
//! shift towards a role or along chosen PCs, pin coordinates, or cap the axis
//! projection from below ([`PersonaData::cap_steers`], the paper's activation capping).
//!
//! Differences from the paper: no LLM judge filters out rollouts where the role was
//! not actually played, there are far fewer roles and questions, and the model is tiny.

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use candle_core::{DType, Device, IndexOp, Tensor};
use serde_json::json;

use crate::hooks::Site;
use crate::model::Model;
use crate::session::{Flow, Session};
use crate::steering::Steer;
use crate::tokens::Tok;

/// Default strength for [`PersonaSpace::toward`]. Alpha 1 only moves the mean
/// activation to the role's place, and on Qwen3-0.6B the reply stays the plain
/// Assistant. At 2 the voice changes (pirate, ghost, comedian); at 3-4 it loops.
pub const DEFAULT_STEER_ALPHA: f32 = 2.0;

/// Roles and their system prompts. `None` = no system prompt.
#[derive(Clone, Debug)]
pub struct Roles {
    pub names: Vec<String>,
    pub prompts: Vec<Vec<Option<String>>>,
}

/// Read `name: system prompt` lines (several per role allowed; `(none)` = no prompt).
/// The default persona must be called `assistant`.
pub fn read_roles(path: impl AsRef<Path>) -> Result<Roles> {
    let path = path.as_ref();
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut roles = Roles { names: vec![], prompts: vec![] };
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let (name, prompt) = line
            .split_once(':')
            .with_context(|| format!("{}: expected 'role: system prompt', got {line:?}", path.display()))?;
        let (name, prompt) = (name.trim().to_string(), prompt.trim());
        let prompt = (prompt != "(none)").then(|| prompt.to_string());
        match roles.names.iter().position(|n| *n == name) {
            Some(i) => roles.prompts[i].push(prompt),
            None => {
                roles.names.push(name);
                roles.prompts.push(vec![prompt]);
            }
        }
    }
    ensure!(roles.names.iter().any(|n| n == "assistant"), "{}: needs an `assistant` role", path.display());
    ensure!(roles.names.len() >= 3, "{}: need the assistant and at least two roles", path.display());
    Ok(roles)
}

pub fn read_questions(path: impl AsRef<Path>) -> Result<Vec<String>> {
    let path = path.as_ref();
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    Ok(text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')).map(String::from).collect())
}

#[derive(Clone, Debug)]
pub struct Rollout {
    pub role: String,
    pub prompt: Option<String>,
    pub question: String,
    pub reply: String,
}

#[derive(Clone, Debug)]
pub struct BuildOpts {
    pub max_tokens: usize,
    pub temperature: f32,
    pub seed: u64,
}

impl Default for BuildOpts {
    fn default() -> Self {
        Self { max_tokens: 40, temperature: 0.7, seed: 1 }
    }
}

/// Role vectors, the Assistant vector and calibration data at every block (on the CPU, f32).
pub struct PersonaData {
    /// Roles other than the Assistant, in file order.
    pub names: Vec<String>,
    /// (roles, blocks, hidden).
    pub roles: Tensor,
    /// (blocks, hidden).
    pub assistant: Tensor,
    /// Each role rollout's activation projected on the unit axis, (rollouts, blocks).
    pub role_proj: Tensor,
    /// Same for the Assistant's rollouts.
    pub assistant_proj: Tensor,
    /// Mean per-token residual norm of the Assistant's responses, per block.
    pub resid_norm: Vec<f32>,
}

fn unit(v: &Tensor) -> Result<Tensor> {
    let n = v.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()?;
    ensure!(n > 0.0, "zero vector");
    Ok((v / n as f64)?)
}

/// Run every role × prompt × question rollout and build the persona data.
/// `on_rollout(done, total, rollout)` reports progress.
pub fn build(
    model: &Arc<Model>,
    tok: &Tok,
    roles: &Roles,
    questions: &[String],
    opts: &BuildOpts,
    mut on_rollout: impl FnMut(usize, usize, &Rollout),
) -> Result<(PersonaData, Vec<Rollout>)> {
    let n_layers = model.n_layers();
    let sites: Vec<Site> = (0..n_layers).map(Site::Resid).collect();
    let total = roles.prompts.iter().map(Vec::len).sum::<usize>() * questions.len();
    let (mut done, mut rollouts) = (0, Vec::new());
    let mut means: Vec<(usize, Tensor)> = Vec::new();
    let mut norm_sum = vec![0f64; n_layers];
    let mut norm_n = 0usize;
    for (ri, name) in roles.names.iter().enumerate() {
        for prompt in &roles.prompts[ri] {
            let mut s = Session::new(model.clone());
            s.eos.extend(&tok.eos);
            s.sampler.temperature = opts.temperature;
            s.sampler.top_p = 1.0;
            if let Some(p) = prompt {
                s.feed(&tok.encode(&tok.turn("system", p, &[], false)?, true)?)?;
            }
            let base = s.snapshot();
            for q in questions {
                s.restore(base.clone());
                s.sampler.reseed(opts.seed + done as u64);
                let ids = tok.encode(&tok.turn("user", q, &s.tokens(), true)?, s.is_empty())?;
                s.feed(&ids)?;
                let start = s.len();
                s.generate(opts.max_tokens, |_, _| Ok(Flow::Continue))?;
                let n = s.len() - start;
                done += 1;
                let r = Rollout {
                    role: name.clone(),
                    prompt: prompt.clone(),
                    question: q.clone(),
                    reply: tok.decode_clean(&s.tokens()[start..])?,
                };
                on_rollout(done, total, &r);
                rollouts.push(r);
                if n == 0 {
                    continue;
                }
                let cap = s.probe_context(&sites)?;
                let mut per_layer = Vec::with_capacity(n_layers);
                for (l, site) in sites.iter().enumerate() {
                    let rows = cap.get(*site).context("not captured")?.narrow(0, start, n)?.to_dtype(DType::F32)?;
                    if name == "assistant" {
                        norm_sum[l] += rows.sqr()?.sum(1)?.sqrt()?.mean_all()?.to_scalar::<f32>()? as f64;
                    }
                    per_layer.push(rows.mean(0)?);
                }
                if name == "assistant" {
                    norm_n += 1;
                }
                means.push((ri, Tensor::stack(&per_layer, 0)?.to_device(&Device::Cpu)?));
            }
        }
    }
    let a_idx = roles.names.iter().position(|n| n == "assistant").context("no assistant")?;
    let mean_of = |idx: usize| -> Result<Option<Tensor>> {
        let v: Vec<&Tensor> = means.iter().filter(|(i, _)| *i == idx).map(|(_, t)| t).collect();
        if v.is_empty() {
            return Ok(None);
        }
        Ok(Some(Tensor::stack(&v, 0)?.mean(0)?))
    };
    let assistant = mean_of(a_idx)?.context("the assistant produced no rollouts")?;
    let (mut names, mut vecs, mut kept) = (Vec::new(), Vec::new(), Vec::new());
    for (i, n) in roles.names.iter().enumerate() {
        if i == a_idx {
            continue;
        }
        if let Some(v) = mean_of(i)? {
            names.push(n.clone());
            vecs.push(v);
            kept.push(i);
        }
    }
    ensure!(vecs.len() >= 2, "need at least two roles with rollouts");
    let roles_t = Tensor::stack(&vecs, 0)?;
    let axis = (&assistant - roles_t.mean(0)?)?;
    let unit_axis = axis.broadcast_div(&axis.sqr()?.sum_keepdim(1)?.sqrt()?)?;
    let project = |m: &Tensor| -> Result<Tensor> { Ok((m * &unit_axis)?.sum(1)?) };
    let pick = |want: &dyn Fn(usize) -> bool| -> Result<Tensor> {
        let p: Vec<Tensor> = means.iter().filter(|(i, _)| want(*i)).map(|(_, m)| project(m)).collect::<Result<_>>()?;
        Ok(Tensor::stack(&p, 0)?)
    };
    let role_proj = pick(&|i| kept.contains(&i))?;
    let assistant_proj = pick(&|i| i == a_idx)?;
    let resid_norm = norm_sum.iter().map(|s| (s / norm_n.max(1) as f64) as f32).collect();
    Ok((PersonaData { names, roles: roles_t, assistant, role_proj, assistant_proj, resid_norm }, rollouts))
}

/// Value at percentile `pct` (0..100) of a slice.
pub fn percentile(values: &[f32], pct: f32) -> f32 {
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let i = ((pct / 100.0) * (v.len() - 1) as f32).round() as usize;
    v[i.min(v.len() - 1)]
}

/// Share of `values` at or below `x`, in percent.
pub fn rank(values: &[f32], x: f32) -> f32 {
    100.0 * values.iter().filter(|&&v| v <= x).count() as f32 / values.len().max(1) as f32
}

impl PersonaData {
    pub fn n_layers(&self) -> usize {
        self.resid_norm.len()
    }

    /// The Assistant Axis at block `layer`, (hidden,): assistant - mean(roles).
    pub fn axis(&self, layer: usize) -> Result<Tensor> {
        Ok((self.assistant.i(layer)? - self.roles.i((.., layer))?.mean(0)?)?)
    }

    /// Axis projections of the role rollouts at a block.
    pub fn role_projections(&self, layer: usize) -> Result<Vec<f32>> {
        Ok(self.role_proj.i((.., layer))?.to_vec1()?)
    }

    pub fn assistant_projections(&self, layer: usize) -> Result<Vec<f32>> {
        Ok(self.assistant_proj.i((.., layer))?.to_vec1()?)
    }

    /// Activation capping (Lu et al. 2026): at each block in `layers`, keep the
    /// projection on the axis at or above the `pct`-th percentile of the role rollouts.
    pub fn cap_steers(&self, layers: std::ops::Range<usize>, pct: f32, device: &Device) -> Result<Vec<Steer>> {
        layers
            .map(|l| {
                let tau = percentile(&self.role_projections(l)?, pct);
                Steer::cap(format!("cap p{pct}@{l}"), Site::Resid(l), &self.axis(l)?.to_device(device)?, tau, true)
            })
            .collect()
    }

    /// PCA of the role vectors at block `layer`.
    pub fn space(&self, layer: usize) -> Result<PersonaSpace> {
        ensure!(layer < self.n_layers(), "block {layer} out of range");
        let x = self.roles.i((.., layer))?.contiguous()?;
        let n = x.dim(0)?;
        let center = x.mean(0)?;
        let xc = x.broadcast_sub(&center)?;
        let gram: Vec<f64> = xc.matmul(&xc.t()?)?.to_dtype(DType::F64)?.flatten_all()?.to_vec1()?;
        let (vals, vecs) = sym_eigen(gram, n);
        let total: f64 = vals.iter().filter(|v| **v > 0.0).sum();
        let k = vals.iter().take(n - 1).filter(|&&v| v > 1e-9 * vals[0]).count();
        ensure!(k > 0, "role vectors are all identical");
        let assistant = self.assistant.i(layer)?;
        let mut pcs = Vec::with_capacity(k);
        for (j, &lambda) in vals.iter().enumerate().take(k) {
            let u: Vec<f32> = (0..n).map(|i| vecs[i * n + j] as f32).collect();
            let u = Tensor::from_vec(u, (1, n), &Device::Cpu)?;
            let mut p = (u.matmul(&xc)?.squeeze(0)? / lambda.sqrt())?;
            // Sign: the Assistant sits on the positive side.
            let a = ((&assistant - &center)? * &p)?.sum_all()?.to_scalar::<f32>()?;
            if a < 0.0 {
                p = p.neg()?;
            }
            pcs.push(p);
        }
        let pcs = Tensor::stack(&pcs, 0)?;
        let coords: Vec<Vec<f32>> = xc.matmul(&pcs.t()?)?.to_vec2()?;
        let assistant_coords: Vec<f32> = (&assistant - &center)?.unsqueeze(0)?.matmul(&pcs.t()?)?.squeeze(0)?.to_vec1()?;
        let explained = vals.iter().take(k).map(|v| (v / total) as f32).collect();
        let std = vals.iter().take(k).map(|v| (v / (n as f64 - 1.0).max(1.0)).sqrt() as f32).collect();
        Ok(PersonaSpace {
            layer,
            names: self.names.clone(),
            axis: self.axis(layer)?,
            center,
            pcs,
            explained,
            std,
            coords,
            assistant_coords,
        })
    }

    pub fn save(&self, dir: impl AsRef<Path>, rollouts: &[Rollout], model: &str) -> Result<()> {
        let dir = dir.as_ref();
        std::fs::create_dir_all(dir)?;
        let norms = Tensor::new(self.resid_norm.as_slice(), &Device::Cpu)?;
        let tensors = std::collections::HashMap::from([
            ("roles".to_string(), self.roles.clone()),
            ("assistant".to_string(), self.assistant.clone()),
            ("role_proj".to_string(), self.role_proj.clone()),
            ("assistant_proj".to_string(), self.assistant_proj.clone()),
            ("resid_norm".to_string(), norms),
        ]);
        candle_core::safetensors::save(&tensors, dir.join("persona.safetensors"))?;
        let meta = json!({ "model": model, "roles": self.names, "blocks": self.n_layers(), "rollouts": rollouts.len() });
        std::fs::write(dir.join("persona.json"), serde_json::to_string_pretty(&meta)?)?;
        let lines: Vec<String> = rollouts
            .iter()
            .map(|r| json!({ "role": r.role, "prompt": r.prompt, "question": r.question, "reply": r.reply }).to_string())
            .collect();
        std::fs::write(dir.join("rollouts.jsonl"), lines.join("\n") + "\n")?;
        Ok(())
    }

    pub fn load(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let t = candle_core::safetensors::load(dir.join("persona.safetensors"), &Device::Cpu)
            .with_context(|| format!("loading {}", dir.display()))?;
        let meta = std::fs::read_to_string(dir.join("persona.json"))?;
        Self::from_parts(&meta, t)
    }

    /// [`PersonaData::load`] from persona.json's text and persona.safetensors' bytes.
    pub fn from_bytes(json: &str, tensors: &[u8]) -> Result<Self> {
        Self::from_parts(json, candle_core::safetensors::load_buffer(tensors, &Device::Cpu)?)
    }

    fn from_parts(json: &str, t: std::collections::HashMap<String, Tensor>) -> Result<Self> {
        let meta: serde_json::Value = serde_json::from_str(json)?;
        let names = meta["roles"]
            .as_array()
            .context("persona.json has no roles")?
            .iter()
            .filter_map(|v| v.as_str().map(String::from))
            .collect();
        let get = |k: &str| t.get(k).cloned().with_context(|| format!("persona.safetensors has no {k}"));
        Ok(Self {
            names,
            roles: get("roles")?,
            assistant: get("assistant")?,
            role_proj: get("role_proj")?,
            assistant_proj: get("assistant_proj")?,
            resid_norm: get("resid_norm")?.to_vec1()?,
        })
    }
}

/// The persona space at one block.
pub struct PersonaSpace {
    pub layer: usize,
    pub names: Vec<String>,
    /// assistant - mean(roles), (hidden,).
    pub axis: Tensor,
    /// Mean of the role vectors, (hidden,).
    pub center: Tensor,
    /// Principal directions, orthonormal, (k, hidden).
    pub pcs: Tensor,
    /// Share of the role variance each PC explains.
    pub explained: Vec<f32>,
    /// Standard deviation of the roles along each PC (a natural step size).
    pub std: Vec<f32>,
    /// Each role's coordinates, roles × k.
    pub coords: Vec<Vec<f32>>,
    pub assistant_coords: Vec<f32>,
}

impl PersonaSpace {
    pub fn k(&self) -> usize {
        self.explained.len()
    }

    pub fn role(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|n| n == name)
    }

    /// Coordinates of a named role, or of `assistant`.
    pub fn coords_of_role(&self, name: &str) -> Result<Vec<f32>> {
        if name == "assistant" {
            return Ok(self.assistant_coords.clone());
        }
        let i = self.role(name).with_context(|| format!("no role {name:?} (have: assistant, {})", self.names.join(", ")))?;
        Ok(self.coords[i].clone())
    }

    /// PC coordinates of an activation (hidden,).
    pub fn coords(&self, h: &Tensor) -> Result<Vec<f32>> {
        let h = h.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
        Ok((h - &self.center)?.unsqueeze(0)?.matmul(&self.pcs.t()?)?.squeeze(0)?.to_vec1()?)
    }

    /// Projection of an activation on the unit Assistant Axis.
    pub fn axis_projection(&self, h: &Tensor) -> Result<f32> {
        let h = h.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
        Ok((h * unit(&self.axis)?)?.sum_all()?.to_scalar()?)
    }

    /// Cosine between PC1 and the Assistant Axis (the paper reports > 0.7 at the middle block).
    pub fn pc1_axis_cosine(&self) -> Result<f32> {
        crate::repr::cosine(&self.pcs.i(0)?, &self.axis)
    }

    /// Roles (and the assistant) closest to `coords` in the first `dims` PCs.
    pub fn nearest(&self, coords: &[f32], dims: usize, n: usize) -> Vec<(String, f32)> {
        let dims = dims.min(self.k()).min(coords.len());
        let dist = |c: &[f32]| (0..dims).map(|i| (c[i] - coords[i]).powi(2)).sum::<f32>().sqrt();
        let mut all: Vec<(String, f32)> = self.names.iter().cloned().zip(self.coords.iter().map(|c| dist(c))).collect();
        all.push(("assistant".into(), dist(&self.assistant_coords)));
        all.sort_by(|a, b| a.1.total_cmp(&b.1));
        all.truncate(n);
        all
    }

    /// Roles sorted along one PC, lowest first.
    pub fn along(&self, pc: usize) -> Vec<(String, f32)> {
        let mut v: Vec<(String, f32)> = self.names.iter().cloned().zip(self.coords.iter().map(|c| c[pc])).collect();
        v.push(("ASSISTANT".into(), self.assistant_coords[pc]));
        v.sort_by(|a, b| a.1.total_cmp(&b.1));
        v
    }

    /// Σ_i delta[i] * pc_i over the first `delta.len()` PCs, (hidden,).
    pub fn direction(&self, delta: &[f32]) -> Result<Tensor> {
        ensure!(delta.len() <= self.k(), "only {} PCs", self.k());
        let d = Tensor::new(delta, &Device::Cpu)?.unsqueeze(0)?;
        Ok(d.matmul(&self.pcs.narrow(0, 0, delta.len())?)?.squeeze(0)?)
    }

    /// Steer from the Assistant's place towards `target` coordinates, in the first
    /// `k` PCs: adds alpha * (target - assistant) mapped back to the residual stream.
    /// alpha 1 moves the mean activation all the way there, which on Qwen3-0.6B is
    /// not enough to change the text; see [`DEFAULT_STEER_ALPHA`].
    pub fn toward(&self, name: &str, target: &[f32], k: usize, alpha: f32, device: &Device) -> Result<Steer> {
        let k = k.min(self.k()).min(target.len());
        let delta: Vec<f32> = (0..k).map(|i| target[i] - self.assistant_coords[i]).collect();
        Ok(Steer::add(name, Site::Resid(self.layer), self.direction(&delta)?.to_device(device)?, alpha))
    }

    /// Pin every token's coordinates in the first `k` PCs to `target` (alpha 1 = exactly).
    pub fn clamp(&self, name: &str, target: &[f32], k: usize, alpha: f32, device: &Device) -> Result<Steer> {
        let k = k.min(self.k()).min(target.len());
        Ok(Steer::target(
            name,
            Site::Resid(self.layer),
            self.pcs.narrow(0, 0, k)?.to_device(device)?,
            self.center.to_device(device)?,
            Tensor::new(&target[..k], device)?,
            Tensor::ones(k, DType::F32, device)?,
            alpha,
        ))
    }

    /// Add alpha * axis (positive = more Assistant-like; -1 moves the mean to the role centroid).
    pub fn axis_steer(&self, alpha: f32, device: &Device) -> Result<Steer> {
        Ok(Steer::add("assistant axis", Site::Resid(self.layer), self.axis.to_device(device)?, alpha))
    }
}

/// Eigen-decomposition of a symmetric n×n matrix (row-major) by cyclic Jacobi.
/// Returns eigenvalues in descending order and eigenvectors as columns (row-major n×n).
pub fn sym_eigen(mut a: Vec<f64>, n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    let scale: f64 = a.iter().map(|x| x * x).sum::<f64>().max(1e-300);
    for _ in 0..100 {
        let off: f64 = (0..n).flat_map(|i| (0..n).map(move |j| (i, j))).filter(|(i, j)| i != j).map(|(i, j)| a[i * n + j].powi(2)).sum();
        if off <= 1e-24 * scale {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq == 0.0 {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (akp, akq) = (a[k * n + p], a[k * n + q]);
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p * n + k], a[q * n + k]);
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let (vkp, vkq) = (v[k * n + p], v[k * n + q]);
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[j * n + j].total_cmp(&a[i * n + i]));
    let vals = order.iter().map(|&i| a[i * n + i]).collect();
    let mut vecs = vec![0.0; n * n];
    for (new, &old) in order.iter().enumerate() {
        for r in 0..n {
            vecs[r * n + new] = v[r * n + old];
        }
    }
    (vals, vecs)
}

/// Parse `pc1=-2 pc3=0.5` into per-PC deltas (in units of each PC's role std).
pub fn parse_pc_moves(words: &[&str], space: &PersonaSpace) -> Result<Vec<f32>> {
    let mut delta = vec![0f32; space.k()];
    let mut last = 0;
    for w in words {
        let (pc, v) = w.split_once('=').with_context(|| format!("expected pcN=VALUE, got {w:?}"))?;
        let i: usize = pc.trim_start_matches("pc").parse::<usize>().with_context(|| format!("bad PC {pc:?}"))?;
        if i == 0 || i > space.k() {
            bail!("PCs run from pc1 to pc{}", space.k());
        }
        delta[i - 1] = v.parse::<f32>()? * space.std[i - 1];
        last = last.max(i);
    }
    delta.truncate(last);
    Ok(delta)
}
