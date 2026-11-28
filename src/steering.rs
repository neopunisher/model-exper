//! Steering: add, remove or scale directions in the activations while the model runs.
//!
//! A [`Steer`] is an edit at one or more [`Site`]s:
//! - [`Op::Add`]: `x += alpha * v` (activation addition; a sad direction at `resid.11`).
//! - [`Op::Ablate`]: `x -= alpha * (x . r) r` (directional ablation / "abliteration
//!   while running"; alpha 1 removes the direction completely).
//! - [`Op::Scale`]: multiply chosen components (say, MLP neurons) by alpha.
//!
//! [`When::Writing`] restricts an edit to tokens the model generates, the
//! "push only while writing" trick from learn-mech-interp's tomato experiment.
//!
//! Directions come from [`paired_directions`] (the learn-mech-interp recipe:
//! average each sentence from where it parts from its pair, then subtract the
//! means) or [`mean_difference`], or from anywhere else as a plain tensor.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use candle_core::{DType, Device, Tensor};
use rand::{Rng, SeedableRng, rngs::StdRng};

use crate::hooks::{Capture, Hook, HookCtx, Phase, Site};
use crate::kv::{KvCache, Origin, Slot};
use crate::model::Model;

#[derive(Clone, Debug)]
pub enum Op {
    /// `x += alpha * v`.
    Add(Tensor),
    /// `x -= alpha * (x . r) r` with `r` normalised.
    Ablate(Tensor),
    /// `x[.., i] *= alpha` for the listed components (all of them if empty).
    Scale(Vec<usize>),
    /// Activation capping along a unit vector (Lu et al. 2026). With `floor`,
    /// `x <- x - v * min(x.v - tau, 0)` keeps the projection at or above `tau`;
    /// otherwise it is kept at or below. alpha scales the correction (1 = full cap).
    Cap { dir: Tensor, tau: f32, floor: bool },
    /// Move x's coordinates in a subspace towards `coords`:
    /// `x <- x + alpha * B^T (mask * (coords - B (x - center)))`, with `basis` B (k, d)
    /// orthonormal. alpha 1 sets the masked coordinates exactly; the rest of x is untouched.
    Target { basis: Tensor, center: Tensor, coords: Tensor, mask: Tensor },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum When {
    /// Every row the model computes (never probes).
    #[default]
    Always,
    /// Only tokens the model writes itself (origin `Generated`).
    Writing,
    /// Only tokens it reads (everything but `Generated`).
    Reading,
}

#[derive(Clone, Debug)]
pub struct Steer {
    pub name: String,
    pub sites: Vec<Site>,
    pub op: Op,
    pub alpha: f32,
    pub when: When,
    pub enabled: bool,
}

impl Steer {
    pub fn add(name: impl Into<String>, site: Site, vector: Tensor, alpha: f32) -> Self {
        Self { name: name.into(), sites: vec![site], op: Op::Add(vector), alpha, when: When::Always, enabled: true }
    }

    /// Project `direction` out at every site in `sites` (alpha 1 = fully).
    pub fn ablate(name: impl Into<String>, sites: Vec<Site>, direction: &Tensor) -> Result<Self> {
        let d = direction.to_dtype(DType::F32)?;
        let norm = d.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()?;
        ensure!(norm > 0.0, "cannot ablate a zero vector");
        Ok(Self {
            name: name.into(),
            sites,
            op: Op::Ablate((d / norm as f64)?),
            alpha: 1.0,
            when: When::Always,
            enabled: true,
        })
    }

    pub fn scale(name: impl Into<String>, site: Site, components: Vec<usize>, alpha: f32) -> Self {
        Self { name: name.into(), sites: vec![site], op: Op::Scale(components), alpha, when: When::Always, enabled: true }
    }

    /// Cap the projection onto `direction` (normalised here) at `tau`, from below if `floor`.
    pub fn cap(name: impl Into<String>, site: Site, direction: &Tensor, tau: f32, floor: bool) -> Result<Self> {
        let d = direction.to_dtype(DType::F32)?;
        let norm = d.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()?;
        ensure!(norm > 0.0, "cannot cap along a zero vector");
        Ok(Self {
            name: name.into(),
            sites: vec![site],
            op: Op::Cap { dir: (d / norm as f64)?, tau, floor },
            alpha: 1.0,
            when: When::Always,
            enabled: true,
        })
    }

    /// Pull activations at `site` to `coords` in the subspace `basis` (k, d) around
    /// `center` (d,); `mask` (k,) of 0/1 picks which coordinates to move.
    pub fn target(
        name: impl Into<String>,
        site: Site,
        basis: Tensor,
        center: Tensor,
        coords: Tensor,
        mask: Tensor,
        alpha: f32,
    ) -> Self {
        Self {
            name: name.into(),
            sites: vec![site],
            op: Op::Target { basis, center, coords, mask },
            alpha,
            when: When::Always,
            enabled: true,
        }
    }

    pub fn when(mut self, when: When) -> Self {
        self.when = when;
        self
    }

    /// Length of the vector an Add/Ablate uses (before alpha).
    pub fn vector_norm(&self) -> Result<f32> {
        match &self.op {
            Op::Add(v) | Op::Ablate(v) | Op::Cap { dir: v, .. } => {
                Ok(v.to_dtype(DType::F32)?.sqr()?.sum_all()?.sqrt()?.to_scalar()?)
            }
            Op::Scale(_) | Op::Target { .. } => Ok(0.0),
        }
    }

    fn selects(&self, row: &Slot) -> bool {
        match self.when {
            When::Always => true,
            When::Writing => row.origin == Origin::Generated,
            When::Reading => row.origin != Origin::Generated,
        }
    }

    /// Apply to activations `x` from a site. Rows are dim 1 for (1, t, d) sites
    /// and dim 2 for (1, heads, t, d) sites.
    pub fn apply(&self, ctx: &HookCtx<'_>, x: Tensor) -> Result<Tensor> {
        let sel: Vec<bool> = ctx.rows.iter().map(|r| self.selects(r)).collect();
        if !sel.iter().any(|&s| s) {
            return Ok(x);
        }
        let dt = x.dtype();
        let delta = match &self.op {
            Op::Add(v) => v.to_dtype(dt)?.affine(self.alpha as f64, 0.0)?.broadcast_as(x.shape())?,
            Op::Ablate(r) => {
                let r = r.to_dtype(dt)?;
                let proj = x.broadcast_matmul(&r.unsqueeze(1)?)?;
                (proj.broadcast_mul(&r)? * -(self.alpha as f64))?
            }
            Op::Scale(idx) => {
                let d = x.dim(x.rank() - 1)?;
                let mut m = vec![if idx.is_empty() { 1f32 } else { 0f32 }; d];
                for &i in idx {
                    ensure!(i < d, "component {i} out of range ({d})");
                    m[i] = 1.0;
                }
                let m = Tensor::from_vec(m, d, x.device())?.to_dtype(dt)?;
                (x.broadcast_mul(&m)? * (self.alpha as f64 - 1.0))?
            }
            Op::Cap { dir, tau, floor } => {
                let v = dir.to_dtype(dt)?;
                let excess = x.broadcast_matmul(&v.unsqueeze(1)?)?.affine(1.0, -(*tau as f64))?;
                // floor: -v * min(e, 0) = v * relu(-e); ceiling: -v * max(e, 0) = -v * relu(e)
                let push = if *floor { excess.neg()?.relu()? } else { excess.relu()?.neg()? };
                (push.broadcast_mul(&v)? * self.alpha as f64)?
            }
            Op::Target { basis, center, coords, mask } => {
                let b = basis.to_dtype(dt)?;
                let cur = x.broadcast_sub(&center.to_dtype(dt)?)?.broadcast_matmul(&b.t()?)?;
                let gap = coords.to_dtype(dt)?.broadcast_sub(&cur)?.broadcast_mul(&mask.to_dtype(dt)?)?;
                (gap.broadcast_matmul(&b)? * self.alpha as f64)?
            }
        };
        let delta = if sel.iter().all(|&s| s) {
            delta
        } else {
            let t = sel.len();
            let shape: Vec<usize> = match x.rank() {
                3 => vec![1, t, 1],
                4 => vec![1, 1, t, 1],
                r => bail!("cannot select rows of a rank-{r} activation"),
            };
            let m: Vec<f32> = sel.iter().map(|&s| if s { 1.0 } else { 0.0 }).collect();
            delta.broadcast_mul(&Tensor::from_vec(m, shape, x.device())?.to_dtype(dt)?)?
        };
        Ok((x + delta)?)
    }
}

impl Hook for Steer {
    fn activation(&mut self, ctx: &HookCtx<'_>, x: Tensor) -> Result<Tensor> {
        if !self.enabled || ctx.phase == Phase::Probe || !self.sites.contains(&ctx.site) {
            return Ok(x);
        }
        self.apply(ctx, x)
    }
}

/// All of a session's steers as one hook.
pub(crate) struct SteerHook<'a>(pub &'a [Steer]);

impl Hook for SteerHook<'_> {
    fn activation(&mut self, ctx: &HookCtx<'_>, mut x: Tensor) -> Result<Tensor> {
        if ctx.phase == Phase::Probe {
            return Ok(x);
        }
        for s in self.0.iter().filter(|s| s.enabled && s.sites.contains(&ctx.site)) {
            x = s.apply(ctx, x)?;
        }
        Ok(x)
    }
}

/// Run `ids` from position 0 on a throwaway cache and capture `sites`.
pub fn probe(model: &Model, ids: &[u32], sites: &[Site]) -> Result<Capture> {
    ensure!(!ids.is_empty(), "nothing to probe");
    let rows: Vec<Slot> = ids
        .iter()
        .enumerate()
        .map(|(i, &t)| Slot { token: t, pos: i as i64, visible: true, origin: Origin::Prompt, embed: None })
        .collect();
    let cache = KvCache::new(model.n_layers());
    let mut cap = Capture::new(sites.to_vec());
    {
        let mut hooks: [&mut dyn Hook; 1] = [&mut cap];
        model.forward(&model.embed(ids)?, &rows, &cache, Phase::Probe, &mut hooks)?;
    }
    Ok(cap)
}

/// Every row-shaped site of a model: embeddings and each block output.
pub fn hidden_state_sites(model: &Model) -> Vec<Site> {
    std::iter::once(Site::Embed).chain((0..model.n_layers()).map(Site::Resid)).collect()
}

fn check_row_sites(sites: &[Site]) -> Result<()> {
    for s in sites {
        if matches!(s, Site::Q(_) | Site::K(_) | Site::V(_) | Site::Pattern(_)) {
            bail!("{s} is per-head; directions need a row-shaped site (resid, neurons, attn_out, ...)");
        }
    }
    Ok(())
}

/// Read a pairs file: one `a | b` (or `a<TAB>b`) pair per line; `#` lines are comments.
pub fn read_pairs(path: impl AsRef<Path>) -> Result<Vec<(String, String)>> {
    let path = path.as_ref();
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| {
            let (a, b) = l
                .split_once('\t')
                .or_else(|| l.split_once(" | "))
                .with_context(|| format!("{}: no tab or ' | ' in {l:?}", path.display()))?;
            Ok((a.trim().to_string(), b.trim().to_string()))
        })
        .collect()
}

/// Groups of variants: the same scene told once per category.
#[derive(Clone, Debug)]
pub struct Groups {
    /// Category names, in file order (`neutral`, `joy`, ...).
    pub names: Vec<String>,
    /// One entry per scene, holding a sentence per category in `names` order.
    pub rows: Vec<Vec<String>>,
}

/// Read a groups file: blocks separated by blank lines, each line `category: sentence`,
/// the same categories in every block. `#` lines are comments.
pub fn read_groups(path: impl AsRef<Path>) -> Result<Groups> {
    let path = path.as_ref();
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut names: Vec<String> = Vec::new();
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut block: Vec<(String, String)> = Vec::new();
    let mut flush = |block: &mut Vec<(String, String)>| -> Result<()> {
        if block.is_empty() {
            return Ok(());
        }
        let these: Vec<String> = block.iter().map(|(n, _)| n.clone()).collect();
        if names.is_empty() {
            names = these.clone();
        }
        ensure!(these == names, "{}: block has categories {these:?}, expected {names:?}", path.display());
        rows.push(block.drain(..).map(|(_, s)| s).collect());
        Ok(())
    };
    for line in text.lines().map(str::trim) {
        if line.starts_with('#') {
            continue;
        }
        if line.is_empty() {
            flush(&mut block)?;
            continue;
        }
        let (name, sentence) = line
            .split_once(':')
            .with_context(|| format!("{}: expected 'category: sentence', got {line:?}", path.display()))?;
        block.push((name.trim().to_string(), sentence.trim().to_string()));
    }
    flush(&mut block)?;
    ensure!(names.len() >= 2 && !rows.is_empty(), "{}: need at least one block of two categories", path.display());
    Ok(Groups { names, rows })
}

/// One-vs-rest directions, one per category. Every variant of a scene is averaged
/// from the first token where the scene's variants part; category k's direction is
/// the mean over scenes of (variant k - mean of the scene's other variants). With
/// two categories this is [`paired_directions`]. f32 (d,) per site.
pub fn one_vs_rest(model: &Model, rows: &[Vec<Vec<u32>>], sites: &[Site]) -> Result<Vec<HashMap<Site, Tensor>>> {
    check_row_sites(sites)?;
    ensure!(!rows.is_empty(), "no scenes");
    let k = rows[0].len();
    ensure!(k >= 2 && rows.iter().all(|r| r.len() == k), "every scene needs the same number (>= 2) of variants");
    let mut sums: Vec<HashMap<Site, Tensor>> = vec![HashMap::new(); k];
    for row in rows {
        let start = row[1..].iter().map(|v| first_difference(&row[0], v)).min().unwrap_or(0);
        let means = row.iter().map(|ids| mean_rows(model, ids, start, sites)).collect::<Result<Vec<_>>>()?;
        for &site in sites {
            let mut total = means[0][&site].clone();
            for m in &means[1..] {
                total = (total + &m[&site])?;
            }
            for (c, m) in means.iter().enumerate() {
                // x_c - mean(others) = (k x_c - total) / (k - 1)
                let d = ((&m[&site] * k as f64)? - &total)?.affine(1.0 / (k as f64 - 1.0), 0.0)?;
                let acc = match sums[c].remove(&site) {
                    Some(a) => (a + d)?,
                    None => d,
                };
                sums[c].insert(site, acc);
            }
        }
    }
    let n = rows.len() as f64;
    sums.into_iter()
        .map(|m| m.into_iter().map(|(s, t)| Ok((s, (t / n)?))).collect())
        .collect()
}

/// Mean over rows `from..` of each site's activations, f32 (d,).
pub fn mean_rows(model: &Model, ids: &[u32], from: usize, sites: &[Site]) -> Result<HashMap<Site, Tensor>> {
    let cap = probe(model, ids, sites)?;
    let from = from.min(ids.len() - 1);
    sites
        .iter()
        .map(|&s| {
            let x = cap.get(s).context("site was not captured")?;
            let n = x.dim(0)?;
            Ok((s, x.narrow(0, from, n - from)?.to_dtype(DType::F32)?.mean(0)?))
        })
        .collect()
}

fn mean_of(maps: Vec<HashMap<Site, Tensor>>, sites: &[Site]) -> Result<HashMap<Site, Tensor>> {
    let n = maps.len() as f64;
    sites
        .iter()
        .map(|s| {
            let mut acc: Option<Tensor> = None;
            for m in &maps {
                let x = &m[s];
                acc = Some(match acc {
                    None => x.clone(),
                    Some(a) => (a + x)?,
                });
            }
            Ok((*s, (acc.context("no texts")? / n)?))
        })
        .collect()
}

/// Index of the first token where `a` and `b` differ (or the last shared one).
pub fn first_difference(a: &[u32], b: &[u32]) -> usize {
    a.iter()
        .zip(b)
        .position(|(x, y)| x != y)
        .unwrap_or(a.len().min(b.len()).saturating_sub(1))
}

/// Difference of means "towards b", per site: for each pair `(a, b)`, average each
/// text's activations from the first token where the two differ; then mean(b) - mean(a).
/// With pairs `(happy, sad)` this is learn-mech-interp's sad direction. f32 (d,).
pub fn paired_directions(
    model: &Model,
    pairs: &[(Vec<u32>, Vec<u32>)],
    sites: &[Site],
) -> Result<HashMap<Site, Tensor>> {
    check_row_sites(sites)?;
    ensure!(!pairs.is_empty(), "no pairs");
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for (x, y) in pairs {
        let start = first_difference(x, y);
        a.push(mean_rows(model, x, start, sites)?);
        b.push(mean_rows(model, y, start, sites)?);
    }
    let (ma, mb) = (mean_of(a, sites)?, mean_of(b, sites)?);
    sites.iter().map(|s| Ok((*s, (&mb[s] - &ma[s])?))).collect()
}

/// Difference of means between two unpaired sets of texts, each averaged from token
/// `skip` (skip the first token or two: they carry large "attention sink" activations).
pub fn mean_difference(
    model: &Model,
    a: &[Vec<u32>],
    b: &[Vec<u32>],
    sites: &[Site],
    skip: usize,
) -> Result<HashMap<Site, Tensor>> {
    check_row_sites(sites)?;
    let ma = mean_of(a.iter().map(|x| mean_rows(model, x, skip, sites)).collect::<Result<_>>()?, sites)?;
    let mb = mean_of(b.iter().map(|x| mean_rows(model, x, skip, sites)).collect::<Result<_>>()?, sites)?;
    sites.iter().map(|s| Ok((*s, (&mb[s] - &ma[s])?))).collect()
}

/// Mean L2 norm of the rows at `site` (from row `skip`), to size a push.
pub fn activation_norm(model: &Model, ids: &[u32], site: Site, skip: usize) -> Result<f32> {
    let cap = probe(model, ids, &[site])?;
    let x = cap.get(site).context("not captured")?.to_dtype(DType::F32)?;
    let n = x.dim(0)?;
    let skip = skip.min(n - 1);
    Ok(x.narrow(0, skip, n - skip)?.sqr()?.sum(1)?.sqrt()?.mean_all()?.to_scalar()?)
}

/// A random direction with the same length as `v` (a control for steering experiments).
pub fn random_like(v: &Tensor, seed: u64) -> Result<Tensor> {
    let d = v.elem_count();
    let mut rng = StdRng::seed_from_u64(seed);
    let g: Vec<f32> = (0..d)
        .map(|_| {
            let (u1, u2): (f32, f32) = (rng.random::<f32>().max(1e-12), rng.random());
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
        })
        .collect();
    let g = Tensor::from_vec(g, v.shape(), v.device())?;
    let vn = v.to_dtype(DType::F32)?.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()?;
    let gn = g.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()?;
    Ok((g * (vn / gn) as f64)?.to_dtype(v.dtype())?)
}

/// Save directions as safetensors, keyed by site name (`resid.11`, ...).
pub fn save_directions(dirs: &HashMap<Site, Tensor>, path: impl AsRef<Path>) -> Result<()> {
    let named: HashMap<String, Tensor> = dirs.iter().map(|(s, t)| (s.to_string(), t.clone())).collect();
    candle_core::safetensors::save(&named, path)?;
    Ok(())
}

pub fn load_directions(path: impl AsRef<Path>, device: &Device) -> Result<HashMap<Site, Tensor>> {
    by_site(candle_core::safetensors::load(path, device)?)
}

/// [`load_directions`] from a safetensors file's bytes.
pub fn load_directions_bytes(bytes: &[u8], device: &Device) -> Result<HashMap<Site, Tensor>> {
    by_site(candle_core::safetensors::load_buffer(bytes, device)?)
}

fn by_site(named: HashMap<String, Tensor>) -> Result<HashMap<Site, Tensor>> {
    named
        .into_iter()
        .map(|(k, v)| Ok((Site::parse(&k).with_context(|| format!("unknown site {k:?}"))?, v)))
        .collect()
}
