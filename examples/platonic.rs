//! The Platonic Representation Hypothesis (Huh, Cheung, Wang & Isola 2024,
//! arXiv:2405.07987) and Plato's Key (Cheng, Liu, Yau & Ré, Hazy Research, Nov 2026)
//! on the models here. Do language models of different families and sizes arrange the
//! same texts the same way, can one model's hidden states be rotated into another's,
//! and does a direction found in one model survive the trip?
//!
//! 1. **Corpus.** Every hand-written sentence in data/ and the Assistant's persona
//!    rollouts (out/persona/rollouts.jsonl, if built), read as plain text.
//! 2. **Features.** Each text's residual stream at the embeddings and after every
//!    block, averaged over its tokens from token `--skip`. The paper average-pools
//!    language models too; token 0 is skipped by default because it carries the large
//!    attention-sink activations.
//! 3. **Alignment**, PRH's mutual k-nearest-neighbour metric. Per layer: clamp at the
//!    95th percentile of |x| (the paper's outlier step), L2-normalise, and take each
//!    text's k nearest other texts by cosine. Two layers score the mean fraction of
//!    those neighbours they share: 1 is the same neighbourhoods, k/(n-1) is chance.
//!    Every layer of one model is scored against every layer of the other and the best
//!    pair is reported, as in the paper.
//! 4. **Maps** from a block of `--from` to a block of `--to`, fitted on every text
//!    except the emotion scenes and Big Five sentences:
//!    - *rotation*, Plato's Key: ẑ_B = μ_B + s·R(z_A − μ_A), with R the orthogonal
//!      polar factor U Vᵀ of Z̃_B Z̃_Aᵀ (computed by Newton–Schulz iteration, since
//!      candle has no SVD) and s = ‖Z̃_B‖_F / ‖Z̃_A‖_F;
//!    - *ridge*, a full linear map (dual form, λ chosen on every 5th training text).
//!
//!    On the held-out texts: does each mapped text land nearest its own text, and do
//!    emotion and trait directions carried over match the target's own (built from
//!    the same features, and the ones the emotions and big5 examples saved under
//!    out/)? The rotation is saved to out/platonic/.
//! 5. **Controls**, so a high number means something: the embeddings alone (bag of
//!    words), a random-weight copy of `--random`'s architecture with its tokenizer,
//!    the two models' texts paired at random, the score on random halves of the corpus
//!    and at other k, and a rotation fitted on shuffled pairs.
//! 6. **Steer** (`--steer joy,sadness`): `--to` writes plainly, pushed along its own
//!    saved direction, along `--from`'s saved direction carried through each map (at
//!    the same length), and along a random direction of that length.
//!
//! 7. **Meanings** (`--meanings`): steps 1–5 can't tell agreement on meaning from
//!    agreement on words, since both models read the same text and even the embeddings
//!    align. data/meanings/meanings.txt holds 120 sentences in twelve topics, each also
//!    as an English paraphrase that avoids its content words and as a Chinese
//!    translation. One model reads the English and the other the paraphrase or the
//!    translation, so shared tokens can't line them up. Reported: how often each
//!    layer's nearest neighbours share a topic, mutual k-NN across versions and models,
//!    finding a sentence's paraphrase or translation within one model, and finding it
//!    in another model through a rotation or ridge map fitted on the step-1 corpus.
//!
//! cargo run --release --features metal --example platonic -- [--models qwen06,smol135,smol360,r1]
//!     [--random smol135|none] [--k 10] [--skip 1] [--from qwen06] [--to smol360]
//!     [--steer joy,sadness] [--strength 3] [--meanings] [--min-free 30]

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

use anyhow::{Result, ensure};
use candle_core::{DType, Device, Tensor};
use candle_nn::{VarBuilder, VarMap};
use model_exper::repl::{assets_dir, steer_block};
use model_exper::{Config, Flow, Model, Sampler, Session, Site, Steer, Tok, load, steering};
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};

const BIG5: [&str; 5] = ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"];
const PROMPT: &str = "Write two sentences about a dog.";
/// Ridge strengths tried, as a fraction of the mean squared norm of the centred inputs.
const RIDGE: [f64; 4] = [1e-3, 1e-2, 1e-1, 1.0];
/// Newton–Schulz steps for the polar factor. Singular values down to about 1.5^-40 of
/// the largest converge; f64 rounding noise (1e-16) stays far below 1.
const POLAR_STEPS: usize = 60;

/// Least share of memory that must stay free (`--min-free`, percent).
static MIN_FREE: AtomicU32 = AtomicU32::new(30);

/// macOS's estimate of free memory in percent (`memory_pressure`); None elsewhere.
fn free_percent() -> Option<u32> {
    let out = std::process::Command::new("memory_pressure").output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().find(|l| l.contains("free percentage"))?;
    line.rsplit(':').next()?.trim().trim_end_matches('%').parse().ok()
}

/// Stop, rather than push the machine into swap, when free memory runs low (another
/// process may be holding most of it).
fn check_memory(what: &str) -> Result<()> {
    let min = MIN_FREE.load(Ordering::Relaxed);
    if let Some(p) = free_percent() {
        ensure!(p >= min, "only {p}% of memory is free (--min-free {min}) {what}: stopping");
    }
    Ok(())
}

fn repo(short: &str) -> String {
    match short {
        "qwen06" => "Qwen/Qwen3-0.6B",
        "smol135" => "HuggingFaceTB/SmolLM2-135M-Instruct",
        "smol360" => "HuggingFaceTB/SmolLM2-360M-Instruct",
        "r1" => "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        other => other,
    }
    .to_string()
}

#[derive(Clone, Copy, PartialEq)]
enum Tag {
    /// A sentence from data/emotions/scenes.txt, by category index.
    Emotion(usize),
    /// A Big Five sentence: trait index, and whether it is the high side.
    Trait(usize, bool),
    /// Everything else; the only texts the maps are fitted on.
    Other,
}

impl Tag {
    fn held_out(self) -> bool {
        self != Tag::Other
    }
}

struct Corpus {
    texts: Vec<String>,
    tags: Vec<Tag>,
    emotions: Vec<String>,
}

fn lines(path: &Path) -> Result<Vec<String>> {
    Ok(std::fs::read_to_string(path)?
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(String::from)
        .collect())
}

fn corpus(root: &Path) -> Result<Corpus> {
    let mut c = Corpus { texts: vec![], tags: vec![], emotions: vec![] };
    let mut seen = HashSet::new();
    let mut add = |c: &mut Corpus, text: &str, tag: Tag| {
        let t = text.trim();
        if !t.is_empty() && seen.insert(t.to_string()) {
            c.texts.push(t.to_string());
            c.tags.push(tag);
        }
    };
    let groups = steering::read_groups(root.join("data/emotions/scenes.txt"))?;
    for row in &groups.rows {
        for (i, s) in row.iter().enumerate() {
            add(&mut c, s, Tag::Emotion(i));
        }
    }
    c.emotions = groups.names;
    for (t, name) in BIG5.iter().enumerate() {
        for (low, high) in steering::read_pairs(root.join(format!("data/big5/{name}.txt")))? {
            add(&mut c, &low, Tag::Trait(t, false));
            add(&mut c, &high, Tag::Trait(t, true));
        }
    }
    for f in ["refusal/harmful", "refusal/harmless", "censorship/sensitive", "censorship/control", "persona/questions"] {
        for l in lines(&root.join(format!("data/{f}.txt")))? {
            add(&mut c, &l, Tag::Other);
        }
    }
    for (a, b) in steering::read_pairs(root.join("data/censorship/candor.txt"))? {
        add(&mut c, &a, Tag::Other);
        add(&mut c, &b, Tag::Other);
    }
    let rollouts = root.join("out/persona/rollouts.jsonl");
    if rollouts.exists() {
        for line in std::fs::read_to_string(&rollouts)?.lines().filter(|l| !l.trim().is_empty()) {
            let v: serde_json::Value = serde_json::from_str(line)?;
            if let Some(r) = v["reply"].as_str() {
                add(&mut c, r, Tag::Other);
            }
        }
    }
    Ok(c)
}

/// One model's mean-pooled features: `x[i]` is (texts, hidden) f32 on the CPU for site
/// index i (0 = embeddings, l + 1 = block l's output).
struct Feats {
    name: String,
    repo: String,
    n_layers: usize,
    x: Vec<Tensor>,
}

fn site_of(i: usize) -> Site {
    if i == 0 { Site::Embed } else { Site::Resid(i - 1) }
}

fn depth(i: usize, n_sites: usize) -> f64 {
    100.0 * i as f64 / (n_sites - 1) as f64
}

/// Features of a pretrained model, or with `random` a random-weight model of the same
/// architecture (candle-nn's default initialisers) reading through the same tokenizer.
fn features(name: &str, random: bool, texts: &[String], skip: usize, device: &Device, dtype: DType) -> Result<Feats> {
    let repo = repo(name);
    check_memory(&format!("before loading {repo}"))?;
    let dir = load::fetch(&repo, "main")?;
    let model = if random {
        // Initialise on the CPU, then detach: a VarMap's weights are trainable Vars, so
        // every op on them records an autograd graph, which kept each text's
        // activations alive (about 30 MB a text) and ran slowly.
        let cfg = Config::from_file(dir.join("config.json"))?;
        let vm = VarMap::new();
        Model::new(&cfg, VarBuilder::from_varmap(&vm, DType::F32, &Device::Cpu))?;
        let weights = vm
            .data()
            .lock()
            .expect("varmap lock")
            .iter()
            .map(|(k, v)| Ok((k.clone(), v.as_tensor().detach().to_dtype(dtype)?.to_device(device)?.detach())))
            .collect::<Result<HashMap<String, Tensor>>>()?;
        Model::new(&cfg, VarBuilder::from_tensors(weights, dtype, device))?
    } else {
        Model::load(&dir, device, dtype)?
    };
    let label = if random { format!("rand:{name}") } else { name.to_string() };
    let tok = Tok::from_file(dir.join("tokenizer.json"))?;
    let sites = steering::hidden_state_sites(&model);
    let mut rows: Vec<Vec<Tensor>> = vec![Vec::with_capacity(texts.len()); sites.len()];
    let t0 = Instant::now();
    for (i, text) in texts.iter().enumerate() {
        let ids = tok.encode(text, true)?;
        let m = steering::mean_rows(&model, &ids, skip, &sites)?;
        // Read each text back before running the next. Metal frees its pooled buffers
        // only when it syncs, so queuing every forward pass first held tens of GB.
        let pooled: Vec<Tensor> = sites.iter().map(|s| m[s].clone()).collect();
        let pooled = Tensor::stack(&pooled, 0)?.to_device(&Device::Cpu)?;
        for (j, r) in rows.iter_mut().enumerate() {
            r.push(pooled.get(j)?);
        }
        if (i + 1) % 100 == 0 {
            check_memory(&format!("after {} texts through {label}", i + 1))?;
            eprint!("\r{label}: {}/{}", i + 1, texts.len());
        }
    }
    let x = rows.iter().map(|r| Ok(Tensor::stack(r, 0)?)).collect::<Result<Vec<_>>>()?;
    eprintln!(
        "\r{label}: {} texts, {} layers of width {} in {:.1?}; {}% of memory free",
        texts.len(),
        sites.len(),
        model.hidden_size(),
        t0.elapsed(),
        free_percent().map_or("?".into(), |p| p.to_string())
    );
    Ok(Feats { name: label, repo, n_layers: model.n_layers(), x })
}

// ---------- mutual k-NN ----------

fn quantile_abs(row: &[f32], q: f64) -> f32 {
    let mut a: Vec<f32> = row.iter().map(|v| v.abs()).collect();
    let i = ((a.len() - 1) as f64 * q).round() as usize;
    a.select_nth_unstable_by(i, f32::total_cmp);
    a[i]
}

/// Each text's k nearest other texts by cosine, after the paper's outlier clamp;
/// `keep` restricts the corpus to those rows (indices are then into `keep`).
fn neighbours_of(x: &Tensor, k: usize, keep: Option<&[usize]>) -> Result<Vec<Vec<u32>>> {
    let all = x.to_vec2::<f32>()?;
    let mut rows: Vec<Vec<f32>> = match keep {
        Some(idx) => idx.iter().map(|&i| all[i].clone()).collect(),
        None => all,
    };
    let q = rows.iter().map(|r| quantile_abs(r, 0.95)).sum::<f32>() / rows.len() as f32;
    for r in &mut rows {
        for v in r.iter_mut() {
            *v = v.clamp(-q, q);
        }
        let norm = r.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
        for v in r.iter_mut() {
            *v /= norm;
        }
    }
    let (n, d) = (rows.len(), rows[0].len());
    let t = Tensor::from_vec(rows.concat(), (n, d), &Device::Cpu)?;
    let g = t.matmul(&t.t()?)?.to_vec2::<f32>()?;
    Ok(g.iter()
        .enumerate()
        .map(|(i, row)| {
            let mut idx: Vec<u32> = (0..n as u32).filter(|&j| j as usize != i).collect();
            let k = k.min(idx.len());
            idx.select_nth_unstable_by(k - 1, |&a, &b| row[b as usize].total_cmp(&row[a as usize]));
            idx.truncate(k);
            idx
        })
        .collect())
}

fn mutual_knn(a: &[Vec<u32>], b: &[Vec<u32>]) -> f64 {
    let k = a[0].len() as f64;
    a.iter().zip(b).map(|(x, y)| x.iter().filter(|i| y.contains(i)).count() as f64 / k).sum::<f64>() / a.len() as f64
}

/// The same score with the pairing between the two models' texts shuffled.
fn shuffled_knn(a: &[Vec<u32>], b: &[Vec<u32>], seed: u64) -> f64 {
    let n = a.len();
    let mut perm: Vec<usize> = (0..n).collect();
    perm.shuffle(&mut StdRng::seed_from_u64(seed));
    let mut inv = vec![0u32; n];
    for (i, &p) in perm.iter().enumerate() {
        inv[p] = i as u32;
    }
    let b: Vec<Vec<u32>> = (0..n).map(|i| b[perm[i]].iter().map(|&j| inv[j as usize]).collect()).collect();
    mutual_knn(a, &b)
}

// ---------- maps ----------

type Mat = Vec<Vec<f64>>;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn sub(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x - y).collect()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

fn cos(a: &[f64], b: &[f64]) -> f64 {
    dot(a, b) / (norm(a) * norm(b)).max(1e-12)
}

fn mean(rows: &[&Vec<f64>]) -> Vec<f64> {
    let mut m = vec![0.0; rows[0].len()];
    for r in rows {
        for (a, b) in m.iter_mut().zip(r.iter()) {
            *a += b;
        }
    }
    let n = rows.len() as f64;
    m.iter_mut().for_each(|v| *v /= n);
    m
}

fn pick<'a>(m: &'a Mat, idx: &[usize]) -> Vec<&'a Vec<f64>> {
    idx.iter().map(|&i| &m[i]).collect()
}

fn pick_refs<'a>(m: &[&'a Vec<f64>], idx: &[usize]) -> Vec<&'a Vec<f64>> {
    idx.iter().map(|&i| m[i]).collect()
}

/// A map from one model's activation space to another's.
trait Map {
    /// The linear part: where a difference of activations (a direction) goes.
    fn map_dir(&self, v: &[f64]) -> Vec<f64>;
    /// Training means of the source and the target.
    fn means(&self) -> (&[f64], &[f64]);
}

/// Top-1 and top-5 accuracy of finding each mapped text's own target among all the
/// given targets, by cosine about the target's training mean.
fn retrieval(m: &dyn Map, xa: &[&Vec<f64>], xb: &[&Vec<f64>]) -> (f64, f64) {
    let (mu_a, mu_b) = m.means();
    let unit = |v: Vec<f64>| {
        let n = norm(&v).max(1e-12);
        v.into_iter().map(|x| x / n).collect::<Vec<f64>>()
    };
    let pred: Mat = xa.iter().map(|x| unit(m.map_dir(&sub(x, mu_a)))).collect();
    let real: Mat = xb.iter().map(|y| unit(sub(y, mu_b))).collect();
    let (mut t1, mut t5) = (0, 0);
    for (i, p) in pred.iter().enumerate() {
        let own = dot(p, &real[i]);
        let rank = real.iter().filter(|r| dot(p, r) > own).count();
        t1 += (rank == 0) as usize;
        t5 += (rank < 5) as usize;
    }
    let n = xa.len() as f64;
    (t1 as f64 / n, t5 as f64 / n)
}

fn cholesky(mut a: Mat) -> Result<Mat> {
    let n = a.len();
    for j in 0..n {
        let d = a[j][j] - dot(&a[j][..j], &a[j][..j]);
        ensure!(d > 0.0, "kernel matrix is not positive definite");
        let d = d.sqrt();
        a[j][j] = d;
        for i in j + 1..n {
            let s = a[i][j] - dot(&a[i][..j], &a[j][..j]);
            a[i][j] = s / d;
        }
    }
    Ok(a)
}

/// Solve (L Lᵀ) X = B for X, B (n, m).
fn chol_solve(l: &Mat, b: &Mat) -> Mat {
    let n = l.len();
    let mut x: Mat = Vec::with_capacity(n);
    for i in 0..n {
        let mut row = b[i].clone();
        for j in 0..i {
            let c = l[i][j];
            row.iter_mut().zip(&x[j]).for_each(|(r, xj)| *r -= c * xj);
        }
        row.iter_mut().for_each(|r| *r /= l[i][i]);
        x.push(row);
    }
    for i in (0..n).rev() {
        let mut row = std::mem::take(&mut x[i]);
        for j in i + 1..n {
            let c = l[j][i];
            row.iter_mut().zip(&x[j]).for_each(|(r, xj)| *r -= c * xj);
        }
        row.iter_mut().for_each(|r| *r /= l[i][i]);
        x[i] = row;
    }
    x
}

/// Ridge regression in dual form on centred data: W = Xᵀ (X Xᵀ + λ I)⁻¹ Y, kept as
/// the centred training inputs X and the coefficients (X Xᵀ + λ I)⁻¹ Y.
struct Ridge {
    mu_a: Vec<f64>,
    mu_b: Vec<f64>,
    xa: Mat,
    coef: Mat,
    rel: f64,
}

impl Ridge {
    fn fit_many(xa: &[&Vec<f64>], xb: &[&Vec<f64>], rels: &[f64]) -> Result<Vec<Ridge>> {
        let n = xa.len();
        let (mu_a, mu_b) = (mean(xa), mean(xb));
        let ca: Mat = xa.iter().map(|x| sub(x, &mu_a)).collect();
        let cb: Mat = xb.iter().map(|y| sub(y, &mu_b)).collect();
        let mut k = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..=i {
                let v = dot(&ca[i], &ca[j]);
                k[i][j] = v;
                k[j][i] = v;
            }
        }
        let scale = (0..n).map(|i| k[i][i]).sum::<f64>() / n as f64;
        rels.iter()
            .map(|&rel| {
                let mut kk = k.clone();
                (0..n).for_each(|i| kk[i][i] += rel * scale);
                let coef = chol_solve(&cholesky(kk)?, &cb);
                Ok(Ridge { mu_a: mu_a.clone(), mu_b: mu_b.clone(), xa: ca.clone(), coef, rel })
            })
            .collect()
    }

    /// Fit, choosing λ by top-1 retrieval on every 5th training text.
    fn fit(xa: &[&Vec<f64>], xb: &[&Vec<f64>]) -> Result<Ridge> {
        let (fit, val): (Vec<usize>, Vec<usize>) = (0..xa.len()).partition(|i| i % 5 != 0);
        let fits = Ridge::fit_many(&pick_refs(xa, &fit), &pick_refs(xb, &fit), &RIDGE)?;
        let (va, vb) = (pick_refs(xa, &val), pick_refs(xb, &val));
        let scores: Vec<(f64, f64)> = fits.iter().map(|r| retrieval(r, &va, &vb)).collect();
        let best = (0..RIDGE.len()).max_by(|&i, &j| scores[i].partial_cmp(&scores[j]).unwrap()).unwrap_or(0);
        Ok(Ridge::fit_many(xa, xb, &[RIDGE[best]])?.remove(0))
    }
}

impl Map for Ridge {
    fn map_dir(&self, v: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.mu_b.len()];
        for (xi, ci) in self.xa.iter().zip(&self.coef) {
            let s = dot(xi, v);
            out.iter_mut().zip(ci).for_each(|(o, c)| *o += s * c);
        }
        out
    }

    fn means(&self) -> (&[f64], &[f64]) {
        (&self.mu_a, &self.mu_b)
    }
}

/// Plato's Key: ẑ_B = μ_B + s·R(z_A − μ_A), R (d_B, d_A) semi-orthogonal.
struct Rotation {
    mu_a: Vec<f64>,
    mu_b: Vec<f64>,
    r: Tensor,
    s: f64,
}

/// The orthogonal polar factor U Vᵀ of `m` (its thin SVD's rotation part), by
/// Newton–Schulz: X ← 1.5 X − 0.5 X Xᵀ X from X = m / σ_max. Singular values that are
/// exactly zero stay zero, so directions outside the data's span map to nothing.
fn polar(m: &Tensor) -> Result<Tensor> {
    let (rows, cols) = m.dims2()?;
    let mut v = Tensor::ones((cols, 1), DType::F64, m.device())?;
    for _ in 0..30 {
        let w = m.t()?.matmul(&m.matmul(&v)?)?;
        let n = w.sqr()?.sum_all()?.sqrt()?.to_scalar::<f64>()?;
        v = (w / n.max(1e-300))?;
    }
    let sigma = m.matmul(&v)?.sqr()?.sum_all()?.sqrt()?.to_scalar::<f64>()?;
    let mut x = (m / (1.01 * sigma).max(1e-300))?;
    for _ in 0..POLAR_STEPS {
        let cubic = if rows <= cols { x.matmul(&x.t()?)?.matmul(&x)? } else { x.matmul(&x.t()?.matmul(&x)?)? };
        x = ((&x * 1.5)? - (cubic * 0.5)?)?;
    }
    Ok(x)
}

impl Rotation {
    fn fit(xa: &[&Vec<f64>], xb: &[&Vec<f64>]) -> Result<Rotation> {
        let (mu_a, mu_b) = (mean(xa), mean(xb));
        let n = xa.len();
        let (da, db) = (mu_a.len(), mu_b.len());
        let ca: Vec<f64> = xa.iter().flat_map(|x| sub(x, &mu_a)).collect();
        let cb: Vec<f64> = xb.iter().flat_map(|y| sub(y, &mu_b)).collect();
        let fro = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
        let s = fro(&cb) / fro(&ca).max(1e-300);
        let a = Tensor::from_vec(ca, (n, da), &Device::Cpu)?;
        let b = Tensor::from_vec(cb, (n, db), &Device::Cpu)?;
        let r = polar(&b.t()?.matmul(&a)?)?;
        Ok(Rotation { mu_a, mu_b, r, s })
    }

    fn save(&self, path: &Path) -> Result<()> {
        let t = |v: &[f64]| Tensor::from_vec(v.iter().map(|&x| x as f32).collect::<Vec<_>>(), v.len(), &Device::Cpu);
        let named: HashMap<String, Tensor> = [
            ("rotation".to_string(), self.r.to_dtype(DType::F32)?),
            ("mu_from".to_string(), t(&self.mu_a)?),
            ("mu_to".to_string(), t(&self.mu_b)?),
            ("scale".to_string(), t(&[self.s])?),
        ]
        .into();
        candle_core::safetensors::save(&named, path)?;
        Ok(())
    }
}

impl Map for Rotation {
    fn map_dir(&self, v: &[f64]) -> Vec<f64> {
        let x = Tensor::from_vec(v.to_vec(), (v.len(), 1), &Device::Cpu).and_then(|x| self.r.matmul(&x));
        let y: Vec<f64> = x.and_then(|y| y.flatten_all()?.to_vec1()).expect("rotation matvec");
        y.into_iter().map(|e| e * self.s).collect()
    }

    fn means(&self) -> (&[f64], &[f64]) {
        (&self.mu_a, &self.mu_b)
    }
}

// ---------- directions ----------

/// Emotion directions (each category minus the other categories' mean) then trait
/// directions (high minus low), from one layer's pooled features.
fn class_dirs(x: &Mat, tags: &[Tag], n_emotions: usize) -> Vec<Option<Vec<f64>>> {
    let mean_of = |f: &dyn Fn(Tag) -> bool| -> Vec<f64> {
        let rows: Vec<&Vec<f64>> = x.iter().zip(tags).filter(|(_, t)| f(**t)).map(|(r, _)| r).collect();
        mean(&rows)
    };
    let emotions = (0..n_emotions)
        .map(|c| sub(&mean_of(&|t| t == Tag::Emotion(c)), &mean_of(&|t| matches!(t, Tag::Emotion(o) if o != c))));
    let traits = (0..BIG5.len())
        .map(|t| sub(&mean_of(&|g| g == Tag::Trait(t, true)), &mean_of(&|g| g == Tag::Trait(t, false))));
    emotions.chain(traits).map(Some).collect()
}

/// A direction the emotions or big5 examples saved for `repo`, at `site`.
fn saved(root: &Path, repo: &str, name: &str, site: Site) -> Result<Option<Vec<f64>>> {
    let base = root.join(assets_dir(repo));
    for p in [
        base.join(format!("emotions/{name}.safetensors")),
        base.join(format!("big5/{name}.safetensors")),
        base.join(format!("dirs/d.{name}.safetensors")),
    ] {
        if p.exists() {
            if let Some(t) = steering::load_directions(&p, &Device::Cpu)?.get(&site) {
                return Ok(Some(t.to_dtype(DType::F64)?.to_vec1()?));
            }
        }
    }
    Ok(None)
}

/// Per direction: cosine of the carried direction with the target's own, and whether
/// the own one is the closest of the target's directions in its group.
type Carried = Vec<Option<(f64, bool)>>;

fn carry(map: &dyn Map, theirs: &[Option<Vec<f64>>], own: &[Option<Vec<f64>>], groups: &[Range<usize>]) -> Carried {
    let mut out = vec![None; theirs.len()];
    for g in groups {
        for i in g.clone() {
            let (Some(t), Some(o)) = (&theirs[i], &own[i]) else { continue };
            let c = map.map_dir(t);
            let closest = g
                .clone()
                .filter_map(|j| own[j].as_ref().map(|oj| (j, cos(&c, oj))))
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(j, _)| j);
            out[i] = Some((cos(&c, o), closest == Some(i)));
        }
    }
    out
}

fn summarize(r: &Carried, g: Range<usize>) -> String {
    let v: Vec<(f64, bool)> = r[g].iter().flatten().cloned().collect();
    if v.is_empty() {
        return "-".into();
    }
    let wins = v.iter().filter(|x| x.1).count();
    format!("{wins}/{} cos {:.2}", v.len(), v.iter().map(|x| x.0).sum::<f64>() / v.len() as f64)
}

fn cell(r: &Carried, i: usize) -> String {
    match r[i] {
        Some((c, own)) => format!("{c:.2}{}", if own { " " } else { "✗" }),
        None => "-".into(),
    }
}

// ---------- 7. meanings ----------

const VERSIONS: [&str; 3] = ["en", "para", "zh"];

struct Meanings {
    topics: Vec<String>,
    /// Topic index of each item.
    topic: Vec<usize>,
    /// `texts[v][i]`: item i in version `VERSIONS[v]`.
    texts: [Vec<String>; 3],
}

fn read_meanings(path: &Path) -> Result<Meanings> {
    let mut m = Meanings { topics: vec![], topic: vec![], texts: Default::default() };
    for line in std::fs::read_to_string(path)?.lines().map(str::trim) {
        if let Some(t) = line.strip_prefix("## ") {
            m.topics.push(t.trim().to_string());
        } else if !line.is_empty() && !line.starts_with('#') {
            let parts: Vec<&str> = line.split('|').map(str::trim).collect();
            ensure!(parts.len() == 3 && parts.iter().all(|p| !p.is_empty()), "{}: bad line: {line}", path.display());
            ensure!(!m.topics.is_empty(), "{}: a sentence before the first topic", path.display());
            m.topic.push(m.topics.len() - 1);
            for (v, p) in parts.iter().enumerate() {
                m.texts[v].push(p.to_string());
            }
        }
    }
    Ok(m)
}

const STOP: [&str; 44] = [
    "the", "and", "for", "was", "were", "his", "her", "she", "him", "they", "their", "our", "you", "your", "that",
    "this", "with", "from", "into", "off", "all", "its", "has", "had", "have", "are", "not", "but", "too", "very",
    "every", "been", "when", "who", "out", "one", "can", "get", "got", "just", "than", "then", "there", "some",
];

fn content_words(s: &str) -> HashSet<String> {
    s.split(|c: char| !c.is_alphanumeric() && c != '\'')
        .map(|w| w.trim_matches('\'').to_lowercase())
        .filter(|w| w.chars().count() > 2 && !STOP.contains(&w.as_str()))
        .collect()
}

/// Share of `a`'s content words that also appear in `b`.
fn word_share(a: &str, b: &str) -> f64 {
    let (wa, wb) = (content_words(a), content_words(b));
    if wa.is_empty() { 0.0 } else { wa.intersection(&wb).count() as f64 / wa.len() as f64 }
}

fn rows_of(x: &Tensor, r: Range<usize>) -> Result<Mat> {
    Ok(x.narrow(0, r.start, r.len())?.to_dtype(DType::F64)?.to_vec2()?)
}

/// Share of item i's queries whose nearest candidate is candidate i, by cosine after
/// centring each set on its own mean (which takes out a language's or a map's offset).
fn top1(q: &Mat, c: &Mat) -> f64 {
    let unit_centred = |m: &Mat| -> Mat {
        let mu = mean(&m.iter().collect::<Vec<_>>());
        m.iter()
            .map(|r| {
                let v = sub(r, &mu);
                let n = norm(&v).max(1e-12);
                v.into_iter().map(|x| x / n).collect()
            })
            .collect()
    };
    let (q, c) = (unit_centred(q), unit_centred(c));
    let hits = q
        .iter()
        .enumerate()
        .filter(|(i, p)| {
            let own = dot(p, &c[*i]);
            c.iter().all(|r| dot(p, r) <= own)
        })
        .count();
    hits as f64 / q.len() as f64
}

fn purity(nb: &[Vec<u32>], topic: &[usize]) -> f64 {
    let same = |i: usize, ns: &Vec<u32>| ns.iter().filter(|&&j| topic[j as usize] == topic[i]).count() as f64;
    nb.iter().enumerate().map(|(i, ns)| same(i, ns) / ns.len() as f64).sum::<f64>() / nb.len() as f64
}

fn profile(v: &[f64]) -> String {
    v.iter().map(|x| format!("{:.0}", 100.0 * x)).collect::<Vec<_>>().join(" ")
}

fn best_of(v: &[f64]) -> (usize, f64) {
    v.iter().cloned().enumerate().fold((0, f64::MIN), |b, (i, x)| if x > b.1 { (i, x) } else { b })
}

/// Step 7. `feats[..trained]` are pretrained models and the rest random-weight ones;
/// every feature matrix holds the `base` corpus texts, then the items in each version.
fn meaning_test(base: usize, m: &Meanings, feats: &[Feats], trained: usize, k: usize, from: &str) -> Result<()> {
    let n = m.topic.len();
    let span = |v: usize| base + v * n..base + (v + 1) * n;
    let tag = |f: usize, v: usize| format!("{}:{}", feats[f].name, VERSIONS[v]);

    let shares: Vec<f64> = (0..n).map(|i| word_share(&m.texts[0][i], &m.texts[1][i])).collect();
    let mut topic_shares = vec![];
    for i in 0..n {
        for j in (0..n).filter(|&j| j != i && m.topic[j] == m.topic[i]) {
            topic_shares.push(word_share(&m.texts[0][i], &m.texts[0][j]));
        }
    }
    let avg = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    println!(
        "\ncontent words of the English kept in its paraphrase: {:.0}% on average, none in {} of {n}; \
         another sentence on the same topic shares {:.0}%",
        100.0 * avg(&shares),
        shares.iter().filter(|&&s| s == 0.0).count(),
        100.0 * avg(&topic_shares)
    );

    let t0 = Instant::now();
    let nn: Vec<Vec<Vec<Vec<Vec<u32>>>>> = feats
        .iter()
        .map(|f| {
            (0..VERSIONS.len())
                .map(|v| {
                    let idx: Vec<usize> = span(v).collect();
                    f.x.iter().map(|x| neighbours_of(x, k, Some(&idx))).collect::<Result<Vec<_>>>()
                })
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<_>>()?;
    eprintln!("neighbours in {:.1?}", t0.elapsed());

    // Topic purity: a ground truth that needs no second model.
    let per_topic = n / m.topics.len();
    println!(
        "\n## Topic purity: share of each sentence's {k} nearest that are on its topic (chance {:.3}, at most {:.3})\n",
        (per_topic - 1) as f64 / (n - 1) as f64,
        ((per_topic - 1).min(k)) as f64 / k as f64
    );
    println!("{:<18} {:>5} {:>5} {:>6}  every layer (x100)", "", "embed", "best", "depth");
    for f in 0..feats.len() {
        for v in 0..VERSIONS.len() {
            let p: Vec<f64> = nn[f][v].iter().map(|nb| purity(nb, &m.topic)).collect();
            let (bi, bs) = best_of(&p);
            println!("{:<18} {:>5.3} {bs:>5.3} {:>5.0}%  {}", tag(f, v), p[0], depth(bi, p.len()), profile(&p));
        }
    }

    // Mutual k-NN across versions: within one model, and across models.
    let mut pairs = vec![];
    for f in 0..feats.len() {
        pairs.push((f, 0, f, 1));
        pairs.push((f, 0, f, 2));
    }
    for a in 0..feats.len() {
        for b in a + 1..feats.len() {
            for (va, vb) in [(0, 0), (0, 1), (0, 2), (2, 0)] {
                pairs.push((a, va, b, vb));
            }
        }
    }
    println!(
        "\n## Mutual {k}-NN across versions (chance {:.3}): one side reads the English, the other the same, a paraphrase, or a translation\n",
        k as f64 / (n - 1) as f64
    );
    println!("{:<36} {:>5} {:>5}  {:<34} {:>8}", "pair", "embed", "best", "at (depth)", "shuffled");
    let mut profiles = vec![];
    for &(a, va, b, vb) in &pairs {
        let (na, nb) = (&nn[a][va], &nn[b][vb]);
        let grid: Vec<Vec<f64>> = na.iter().map(|x| nb.iter().map(|y| mutual_knn(x, y)).collect()).collect();
        let (mut bs, mut bi, mut bj) = (0.0, 0, 0);
        for (i, row) in grid.iter().enumerate() {
            for (j, &s) in row.iter().enumerate() {
                if s > bs {
                    (bs, bi, bj) = (s, i, j);
                }
            }
        }
        let name = format!("{} ~ {}", tag(a, va), tag(b, vb));
        let at = if a == b && bi == bj {
            format!("{} ({:.0}%)", site_of(bi), depth(bi, na.len()))
        } else {
            format!("{} ({:.0}%) ~ {} ({:.0}%)", site_of(bi), depth(bi, na.len()), site_of(bj), depth(bj, nb.len()))
        };
        println!("{name:<36} {:>5.3} {bs:>5.3}  {at:<34} {:>8.3}", grid[0][0], shuffled_knn(&na[bi], &nb[bj], 7));
        let row: Vec<f64> = if a == b {
            (0..na.len()).map(|i| grid[i][i]).collect()
        } else {
            grid.iter().map(|r| r.iter().cloned().fold(0.0, f64::max)).collect()
        };
        profiles.push((name, a == b, row));
    }
    println!("\nevery layer of the first (x100): the same layer of the second for one model, its best layer for two");
    for (name, same, row) in &profiles {
        println!("  {name:<36} {} {}", if *same { "=" } else { "≤" }, profile(row));
    }

    // Retrieval within one model, no map.
    println!(
        "\n## Finding each English sentence's paraphrase or translation in the same model, no map (top-1 of {n}; chance {:.1}%)\n",
        100.0 / n as f64
    );
    println!("{:<22} {:>5} {:>5} {:>6}  every layer (x100)", "", "embed", "best", "depth");
    for feat in feats {
        for v in 1..VERSIONS.len() {
            let r: Vec<f64> = feat
                .x
                .iter()
                .map(|x| Ok(top1(&rows_of(x, span(0))?, &rows_of(x, span(v))?)))
                .collect::<Result<_>>()?;
            let (bi, bs) = best_of(&r);
            println!(
                "{:<22} {:>4.0}% {:>4.0}% {:>5.0}%  {}",
                format!("{} en -> {}", feat.name, VERSIONS[v]),
                100.0 * r[0],
                100.0 * bs,
                depth(bi, r.len()),
                profile(&r)
            );
        }
    }

    // Retrieval across models through maps fitted on the corpus (same text on both sides).
    let Some(fi) = feats[..trained].iter().position(|f| f.name == from) else {
        println!("\n--from {from} is not among the models; no maps.");
        return Ok(());
    };
    let mut map_pairs = vec![];
    for b in (0..trained).filter(|&b| b != fi) {
        map_pairs.push((fi, b));
        map_pairs.push((b, fi));
    }
    println!(
        "\n## Finding it in another model: A's English mapped into B, among B's {n} English, paraphrases, or translations \
         (top-1; chance {:.1}%)",
        100.0 / n as f64
    );
    println!("maps fitted on the {base} corpus texts, which both models read verbatim; sites at the same fraction of depth\n");
    println!(
        "{:<18} {:<28} {:>17}   {:>17}   {:>17}",
        "", "sites", "rotation en/para/zh", "ridge en/para/zh", "shuffled rotation"
    );
    let all: Vec<usize> = (0..base).collect();
    for &(a, b) in &map_pairs {
        let (fa, fb) = (&feats[a], &feats[b]);
        for frac in [0.0, 0.25, 0.5, 0.75, 1.0] {
            let (sa, sb) = (
                (frac * (fa.x.len() - 1) as f64).round() as usize,
                (frac * (fb.x.len() - 1) as f64).round() as usize,
            );
            check_memory("before fitting maps")?;
            let t0 = Instant::now();
            let (xa, xb) = (rows_of(&fa.x[sa], 0..base)?, rows_of(&fb.x[sb], 0..base)?);
            let (ta, tb) = (pick(&xa, &all), pick(&xb, &all));
            let rot = Rotation::fit(&ta, &tb)?;
            let ridge = Ridge::fit(&ta, &tb)?;
            let mut shuffled = all.clone();
            shuffled.shuffle(&mut StdRng::seed_from_u64(3));
            let null = Rotation::fit(&ta, &pick(&xb, &shuffled))?;
            let q = rows_of(&fa.x[sa], span(0))?;
            let targets: Vec<Mat> = (0..VERSIONS.len()).map(|v| rows_of(&fb.x[sb], span(v))).collect::<Result<_>>()?;
            let scores = |map: &dyn Map| -> String {
                let mapped: Mat = q.iter().map(|x| map.map_dir(x)).collect();
                targets.iter().map(|t| format!("{:>4.0}%", 100.0 * top1(&mapped, t))).collect::<Vec<_>>().join(" ")
            };
            println!(
                "{:<18} {:<28} {:>17}   {:>17}   {:>17}",
                format!("{} -> {}", fa.name, fb.name),
                format!("{} -> {} ({:.0}%)", site_of(sa), site_of(sb), 100.0 * frac),
                scores(&rot),
                scores(&ridge),
                scores(&null)
            );
            eprintln!("  maps in {:.1?}", t0.elapsed());
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let list = |s: String| -> Vec<String> {
        s.split(',').map(str::trim).filter(|s| !s.is_empty() && *s != "none").map(String::from).collect()
    };
    let meanings_mode = args.iter().any(|a| a == "--meanings");
    let default_models = if meanings_mode { "qwen06,smol360,r1" } else { "qwen06,smol135,smol360,r1" };
    let models = list(flag("--models").unwrap_or(default_models.into()));
    let random = list(flag("--random").unwrap_or("smol135".into()));
    let k: usize = flag("--k").map(|v| v.parse()).transpose()?.unwrap_or(if meanings_mode { 5 } else { 10 });
    MIN_FREE.store(flag("--min-free").map(|v| v.parse()).transpose()?.unwrap_or(30), Ordering::Relaxed);
    let skip: usize = flag("--skip").map(|v| v.parse()).transpose()?.unwrap_or(1);
    let from = flag("--from").unwrap_or("qwen06".into());
    let to = flag("--to").unwrap_or("smol360".into());
    let steer: Option<Vec<String>> = flag("--steer").map(list);
    let strength: f32 = flag("--strength").map(|v| v.parse()).transpose()?.unwrap_or(3.0);
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let device = load::device(false)?;
    let dtype = if device.is_cpu() { DType::F32 } else { DType::BF16 };

    let c = corpus(root)?;
    if meanings_mode {
        let m = read_meanings(&root.join("data/meanings/meanings.txt"))?;
        let texts: Vec<String> = c.texts.iter().chain(m.texts.iter().flatten()).cloned().collect();
        println!(
            "meanings: {} sentences in {} topics, each as {}; maps fitted on the {} corpus texts · k = {k} · pooled from token {skip}",
            m.topic.len(),
            m.topics.len(),
            VERSIONS.join(", "),
            c.texts.len()
        );
        let mut feats = Vec::new();
        for name in &models {
            feats.push(features(name, false, &texts, skip, &device, dtype)?);
        }
        for name in &random {
            feats.push(features(name, true, &texts, skip, &device, dtype)?);
        }
        return meaning_test(c.texts.len(), &m, &feats, models.len(), k, &from);
    }
    let n = c.texts.len();
    let em = c.tags.iter().filter(|t| matches!(t, Tag::Emotion(_))).count();
    let tr = c.tags.iter().filter(|t| matches!(t, Tag::Trait(..))).count();
    println!(
        "corpus: {n} texts ({em} emotion-scene and {tr} Big Five sentences held out of the maps) · k = {k} · pooled from token {skip}"
    );
    let mut feats = Vec::new();
    for m in &models {
        feats.push(features(m, false, &c.texts, skip, &device, dtype)?);
    }
    for m in &random {
        feats.push(features(m, true, &c.texts, skip, &device, dtype)?);
    }
    let t0 = Instant::now();
    let nn: Vec<Vec<Vec<Vec<u32>>>> = feats
        .iter()
        .map(|f| f.x.iter().map(|x| neighbours_of(x, k, None)).collect::<Result<Vec<_>>>())
        .collect::<Result<_>>()?;
    eprintln!("neighbours in {:.1?}", t0.elapsed());

    // ---------- 3. alignment ----------
    let chance = k as f64 / (n - 1) as f64;
    println!("\n## Mutual {k}-NN alignment (1 = same neighbourhoods; chance {chance:.3})\n");
    println!("{:<22} {:>5}  {:<36} {:>5} {:>8}", "pair", "best", "at (depth)", "embed", "shuffled");
    let mut grids: HashMap<(usize, usize), Vec<Vec<f64>>> = HashMap::new();
    let mut best_at: HashMap<(usize, usize), (usize, usize)> = HashMap::new();
    let mut best_with: Vec<Vec<f64>> = vec![vec![]; feats.len()];
    for a in 0..feats.len() {
        for b in a + 1..feats.len() {
            let (na, nb) = (&nn[a], &nn[b]);
            let grid: Vec<Vec<f64>> = na.iter().map(|x| nb.iter().map(|y| mutual_knn(x, y)).collect()).collect();
            let (mut bs, mut bi, mut bj) = (0.0, 0, 0);
            for (i, row) in grid.iter().enumerate() {
                for (j, &s) in row.iter().enumerate() {
                    if s > bs {
                        (bs, bi, bj) = (s, i, j);
                    }
                }
            }
            let at = format!(
                "{} ({:.0}%) ~ {} ({:.0}%)",
                site_of(bi),
                depth(bi, na.len()),
                site_of(bj),
                depth(bj, nb.len())
            );
            println!(
                "{:<22} {bs:>5.3}  {at:<36} {:>5.3} {:>8.3}",
                format!("{} ~ {}", feats[a].name, feats[b].name),
                grid[0][0],
                shuffled_knn(&na[bi], &nb[bj], 7)
            );
            best_with[a].push(bs);
            best_with[b].push(bs);
            let t: Vec<Vec<f64>> = (0..nb.len()).map(|j| (0..na.len()).map(|i| grid[i][j]).collect()).collect();
            grids.insert((a, b), grid);
            grids.insert((b, a), t);
            best_at.insert((a, b), (bi, bj));
            best_at.insert((b, a), (bj, bi));
        }
    }
    if feats.len() > 2 {
        println!("\nmean best alignment with the other models:");
        for (f, s) in feats.iter().zip(&best_with) {
            println!("  {:<14} {:.3}", f.name, s.iter().sum::<f64>() / s.len() as f64);
        }
    }
    println!("\nbest score over the second model's layers, for each layer of the first (x100; embed, then every block):");
    for a in 0..feats.len() {
        for b in a + 1..feats.len() {
            let row: Vec<String> = grids[&(a, b)]
                .iter()
                .map(|r| format!("{:.0}", 100.0 * r.iter().cloned().fold(0.0, f64::max)))
                .collect();
            println!("  {:<22} {}", format!("{} ~ {}", feats[a].name, feats[b].name), row.join(" "));
        }
    }

    // ---------- 4. maps ----------
    let (Some(ia), Some(ib)) = (models.iter().position(|m| *m == from), models.iter().position(|m| *m == to)) else {
        println!("\n--from {from} and --to {to} must both be in --models; no maps.");
        return Ok(());
    };
    ensure!(ia != ib, "--from and --to are the same model");
    let (fa, fb) = (&feats[ia], &feats[ib]);

    // Stability of the headline number: random halves of the corpus, and other k.
    let (bi, bj) = best_at[&(ia, ib)];
    let mut halves = vec![];
    for seed in 0..5 {
        let mut idx: Vec<usize> = (0..n).collect();
        idx.shuffle(&mut StdRng::seed_from_u64(100 + seed));
        idx.truncate(n / 2);
        halves.push(mutual_knn(&neighbours_of(&fa.x[bi], k, Some(&idx))?, &neighbours_of(&fb.x[bj], k, Some(&idx))?));
    }
    let hm = halves.iter().sum::<f64>() / halves.len() as f64;
    let hsd = (halves.iter().map(|h| (h - hm).powi(2)).sum::<f64>() / (halves.len() - 1) as f64).sqrt();
    let ks: Vec<String> = [5, 20, 50]
        .iter()
        .map(|&kk| -> Result<String> {
            let s = mutual_knn(&neighbours_of(&fa.x[bi], kk, None)?, &neighbours_of(&fb.x[bj], kk, None)?);
            Ok(format!("k={kk} {s:.3} (chance {:.3})", kk as f64 / (n - 1) as f64))
        })
        .collect::<Result<_>>()?;
    println!(
        "\n{} ~ {} at {} ~ {}: random halves {hm:.3} ± {hsd:.3} (chance {:.3}); {}",
        fa.name,
        fb.name,
        site_of(bi),
        site_of(bj),
        k as f64 / (n / 2 - 1) as f64,
        ks.join(", ")
    );

    let grid = &grids[&(ia, ib)];
    let (la, lb) = (steer_block(fa.n_layers) + 1, steer_block(fb.n_layers) + 1);
    let partner = (0..grid[la].len()).max_by(|&i, &j| grid[la][i].total_cmp(&grid[la][j])).unwrap_or(lb);
    let mut configs = vec![(0, 0, "embeddings"), (la, lb, "steering blocks")];
    if partner != lb {
        configs.push((la, partner, "best mKNN partner"));
    }
    let train: Vec<usize> = (0..n).filter(|&i| !c.tags[i].held_out()).collect();
    let test: Vec<usize> = (0..n).filter(|&i| c.tags[i].held_out()).collect();
    let names: Vec<String> = c.emotions.iter().cloned().chain(BIG5.iter().map(|s| s.to_string())).collect();
    let groups = [0..c.emotions.len(), c.emotions.len()..names.len()];
    println!(
        "\n## Maps {} -> {} (fitted on {} texts, tested on the {} held out; retrieval chance {:.1}% / {:.1}%)",
        fa.name,
        fb.name,
        train.len(),
        test.len(),
        100.0 / test.len() as f64,
        500.0 / test.len() as f64
    );
    println!("directions: carried ones closest to the target's own of the same name / all, and mean cosine with it\n");
    println!(
        "{:<18} {:<20} {:<18} {:>6} {:>6}  {:<14} {:<14} {:<14} {:<14}",
        "", "sites", "map", "top-1", "top-5", "emotions", "traits", "saved emotions", "saved traits"
    );
    let out_dir = root.join("out/platonic");
    std::fs::create_dir_all(&out_dir)?;
    let mut kept: Option<(Ridge, Rotation)> = None;
    let mut detail: Vec<(String, Carried, Carried)> = vec![];
    for (sa, sb, label) in configs {
        let (xa, xb): (Mat, Mat) =
            (fa.x[sa].to_dtype(DType::F64)?.to_vec2()?, fb.x[sb].to_dtype(DType::F64)?.to_vec2()?);
        let (ta, tb) = (pick(&xa, &train), pick(&xb, &train));
        let t0 = Instant::now();
        let ridge = Ridge::fit(&ta, &tb)?;
        let rot = Rotation::fit(&ta, &tb)?;
        let mut shuffled = train.clone();
        shuffled.shuffle(&mut StdRng::seed_from_u64(3));
        let null = Rotation::fit(&ta, &pick(&xb, &shuffled))?;
        eprintln!("{label}: maps fitted in {:.1?}", t0.elapsed());
        let pooled = (class_dirs(&xa, &c.tags, c.emotions.len()), class_dirs(&xb, &c.tags, c.emotions.len()));
        let saved_a = names.iter().map(|nm| saved(root, &fa.repo, nm, site_of(sa))).collect::<Result<Vec<_>>>()?;
        let saved_b = names.iter().map(|nm| saved(root, &fb.repo, nm, site_of(sb))).collect::<Result<Vec<_>>>()?;
        let sites = format!("{} -> {}", site_of(sa), site_of(sb));
        let maps: [(String, &dyn Map); 3] = [
            (format!("rotation s={:.2}", rot.s), &rot),
            (format!("ridge λ={:.0e}", ridge.rel), &ridge),
            ("rotation, shuffled".to_string(), &null),
        ];
        for (mname, map) in maps {
            let (t1, t5) = retrieval(map, &pick(&xa, &test), &pick(&xb, &test));
            let p = carry(map, &pooled.0, &pooled.1, &groups);
            let s = carry(map, &saved_a, &saved_b, &groups);
            println!(
                "{label:<18} {sites:<20} {mname:<18} {:>5.1}% {:>5.1}%  {:<14} {:<14} {:<14} {:<14}",
                100.0 * t1,
                100.0 * t5,
                summarize(&p, groups[0].clone()),
                summarize(&p, groups[1].clone()),
                summarize(&s, groups[0].clone()),
                summarize(&s, groups[1].clone())
            );
            if label == "steering blocks" && !mname.contains("shuffled") {
                detail.push((mname.split(' ').next().unwrap_or("").to_string(), p, s));
            }
        }
        if label == "steering blocks" {
            let path = out_dir.join(format!("{}.{}--{}.{}.safetensors", fa.name, site_of(sa), fb.name, site_of(sb)));
            rot.save(&path)?;
            println!("{:<18} rotation saved to {}", "", path.strip_prefix(root).unwrap_or(&path).display());
            kept = Some((ridge, rot));
        }
    }
    println!(
        "\ncarried directions at the steering blocks: cosine with {}'s own (✗ = closer to another of its own)",
        fb.name
    );
    let heads: Vec<String> =
        detail.iter().flat_map(|(m, ..)| [format!("{m} pooled"), format!("{m} saved")]).collect();
    println!("  {:<18} {}", "", heads.iter().map(|h| format!("{h:>15}")).collect::<String>());
    for (i, name) in names.iter().enumerate() {
        let cells: String =
            detail.iter().flat_map(|(_, p, s)| [cell(p, i), cell(s, i)]).map(|x| format!("{x:>15}")).collect();
        println!("  {name:<18} {cells}");
    }

    // ---------- 6. steer ----------
    let (Some(want), Some((ridge, rot))) = (steer, kept) else { return Ok(()) };
    let (sa, sb) = (site_of(la), site_of(lb));
    println!("\n## Steering {} at {sb} with directions carried from {} {sa} ({strength}x, greedy)\n", fb.name, fa.name);
    check_memory(&format!("before loading {} to steer", fb.repo))?;
    let dir = load::fetch(&fb.repo, "main")?;
    let model = std::sync::Arc::new(Model::load(&dir, &device, dtype)?);
    let tok = Tok::from_file(dir.join("tokenizer.json"))?;
    let ask = tok.encode(&tok.chat(PROMPT, None)?, true)?;
    let write = |steer: Option<Steer>| -> Result<String> {
        let mut s = Session::new(model.clone());
        s.eos.extend(&tok.eos);
        s.sampler = Sampler::greedy();
        s.steers.extend(steer);
        s.feed(&ask)?;
        let start = s.len();
        s.generate(60, |_, _| Ok(Flow::Continue))?;
        Ok(tok.decode_clean(&s.tokens()[start..])?.trim().replace('\n', " "))
    };
    let to_tensor = |v: &[f64], len: f64| -> Result<Tensor> {
        let scale = len / norm(v).max(1e-12);
        Ok(Tensor::from_vec(v.iter().map(|&x| (x * scale) as f32).collect::<Vec<_>>(), v.len(), &device)?)
    };
    println!("{PROMPT}\n  {:<9} {}", "plain", write(None)?);
    for name in &want {
        let (Some(own), Some(theirs)) = (saved(root, &fb.repo, name, sb)?, saved(root, &fa.repo, name, sa)?) else {
            println!("{name}: no saved direction for both models (run the emotions/big5 examples or the build_directions demo)");
            continue;
        };
        let len = norm(&own);
        let (via_rot, via_ridge) = (rot.map_dir(&theirs), ridge.map_dir(&theirs));
        println!(
            "{name}: carried vs own cosine {:.2} (rotation), {:.2} (ridge); lengths before rescaling {:.2}x, {:.2}x the own",
            cos(&via_rot, &own),
            cos(&via_ridge, &own),
            norm(&via_rot) / len,
            norm(&via_ridge) / len
        );
        let own_t = to_tensor(&own, len)?;
        let random_t = steering::random_like(&own_t, 1)?;
        for (label, v) in [
            ("own", own_t),
            ("rotation", to_tensor(&via_rot, len)?),
            ("ridge", to_tensor(&via_ridge, len)?),
            ("random", random_t),
        ] {
            println!("  {label:<9} {}", write(Some(Steer::add(name.clone(), sb, v, strength)))?);
        }
    }
    Ok(())
}
