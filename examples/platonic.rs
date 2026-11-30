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
//! 8. **Hub** (`--hub`): one canonical space every model rotates into, so topics and
//!    directions are defined once and rotated out into any model. A consensus hub is
//!    fitted by generalised Procrustes (each model's centred, unit-spread features at
//!    `--hub-depth` rotated onto their common mean, repeatedly) at each `--hub-dim`;
//!    the first model's own space is the other hub. On the meanings sentences: finding
//!    one model's paraphrase or translation from another's English through each hub
//!    against a direct rotation, and k-means topics fitted in the hub on the first
//!    model's English, with how often each model's version of a sentence lands in the
//!    same topic, in the hub and with the topics rotated out into the model's own
//!    space. Rotations and each model's hub coordinates of the meanings sentences
//!    (bertopic-rs fixture format) go to out/platonic/hub/.
//!
//! 9. **Hub corpus** (`--hub-corpus --fit FIT.json --target TARGET.json --out DIR`): the
//!    hub at scale. Each model reads the `docs` of both files (cut to `--max-tokens`,
//!    pooled at `--hub-depth`, one layer only); a consensus hub (`--hub-dim`, default
//!    512) is fitted on the FIT texts; every TARGET text is rotated into it. Writes, in
//!    the bertopic-rs fixture format: each model's own features (`raw_<model>`), its hub
//!    coordinates (`hub_<model>`), and their mean over the models (`hub_mean`), the
//!    canonical representation; and prints how often one model finds another's version
//!    of a target text in the hub.
//!
//! cargo run --release --features metal --example platonic -- [--models qwen06,smol135,smol360,r1]
//!     [--random smol135|none] [--k 10] [--skip 1] [--from qwen06] [--to smol360]
//!     [--steer joy,sadness] [--strength 3] [--meanings] [--hub] [--hub-depth 0.75]
//!     [--hub-dim 256,512,960] [--min-free 30]

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

use anyhow::{Result, ensure};
use candle_core::{DType, Device, Tensor};
use candle_nn::{VarBuilder, VarMap};
use model_exper::repl::{assets_dir, steer_block};
use model_exper::align;
use model_exper::{Config, Flow, Hook, HookCtx, KvCache, Model, Origin, Phase, Sampler, Session, Site, Slot, Steer, Tok, load, steering};
use nalgebra::{DMatrix, DVector};
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};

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

/// Rows scaled to unit length, after centring on their mean if `centre`.
fn unit_rows(m: &Mat, centre: bool) -> Mat {
    let mu = if centre { mean(&m.iter().collect::<Vec<_>>()) } else { vec![0.0; m[0].len()] };
    m.iter()
        .map(|r| {
            let v = sub(r, &mu);
            let n = norm(&v).max(1e-12);
            v.into_iter().map(|x| x / n).collect()
        })
        .collect()
}

/// For each query, its nearest candidate by cosine after centring each set on its own
/// mean (which takes out a language's or a map's offset).
fn nearest(q: &Mat, c: &Mat) -> Vec<usize> {
    let (q, c) = (unit_rows(q, true), unit_rows(c, true));
    q.iter()
        .map(|p| (0..c.len()).max_by(|&a, &b| dot(p, &c[a]).total_cmp(&dot(p, &c[b]))).unwrap_or(0))
        .collect()
}

// ---------- topics ----------

/// Spherical k-means on unit rows (cosine), from k-means++ starts; the best of
/// `restarts` runs by total similarity to the centroids.
fn kmeans(x: &Mat, k: usize, restarts: u64) -> Vec<usize> {
    let n = x.len();
    let mut best = (f64::MIN, vec![0; n]);
    for seed in 0..restarts {
        let mut rng = StdRng::seed_from_u64(1000 + seed);
        let mut cents: Mat = vec![x[rng.random_range(0..n)].clone()];
        while cents.len() < k {
            let d: Vec<f64> = x
                .iter()
                .map(|r| cents.iter().map(|c| 1.0 - dot(r, c)).fold(f64::MAX, f64::min).max(0.0).powi(2))
                .collect();
            let mut t = rng.random::<f64>() * d.iter().sum::<f64>();
            let mut pick = n - 1;
            for (i, di) in d.iter().enumerate() {
                if t < *di {
                    pick = i;
                    break;
                }
                t -= di;
            }
            cents.push(x[pick].clone());
        }
        let mut labels = vec![usize::MAX; n];
        for _ in 0..100 {
            let new: Vec<usize> = x
                .iter()
                .map(|r| (0..k).max_by(|&a, &b| dot(r, &cents[a]).total_cmp(&dot(r, &cents[b]))).unwrap_or(0))
                .collect();
            if new == labels {
                break;
            }
            labels = new;
            for (c, cent) in cents.iter_mut().enumerate() {
                let members: Vec<&Vec<f64>> = x.iter().zip(&labels).filter(|(_, l)| **l == c).map(|(r, _)| r).collect();
                if !members.is_empty() {
                    let m = mean(&members);
                    let nm = norm(&m).max(1e-12);
                    *cent = m.into_iter().map(|v| v / nm).collect();
                }
            }
        }
        let score: f64 = x.iter().zip(&labels).map(|(r, &l)| dot(r, &cents[l])).sum();
        if score > best.0 {
            best = (score, labels);
        }
    }
    best.1
}

/// Counts of each (a, b) label pair, and of each label on either side.
fn contingency(a: &[usize], b: &[usize]) -> (HashMap<(usize, usize), f64>, HashMap<usize, f64>, HashMap<usize, f64>) {
    let (mut ab, mut ca, mut cb) = (HashMap::new(), HashMap::new(), HashMap::new());
    for (&x, &y) in a.iter().zip(b) {
        *ab.entry((x, y)).or_insert(0.0) += 1.0;
        *ca.entry(x).or_insert(0.0) += 1.0;
        *cb.entry(y).or_insert(0.0) += 1.0;
    }
    (ab, ca, cb)
}

/// Normalised mutual information (arithmetic mean of the entropies).
fn nmi(a: &[usize], b: &[usize]) -> f64 {
    let n = a.len() as f64;
    let (ab, ca, cb) = contingency(a, b);
    let h = |c: &HashMap<usize, f64>| -c.values().map(|&v| v / n * (v / n).ln()).sum::<f64>();
    let mi: f64 = ab.iter().map(|(&(x, y), &v)| v / n * (v * n / (ca[&x] * cb[&y])).ln()).sum();
    let hm = (h(&ca) + h(&cb)) / 2.0;
    if hm <= 0.0 { 0.0 } else { mi / hm }
}

/// Adjusted Rand index.
fn ari(a: &[usize], b: &[usize]) -> f64 {
    let c2 = |v: f64| v * (v - 1.0) / 2.0;
    let (ab, ca, cb) = contingency(a, b);
    let (sab, sa, sb) = (
        ab.values().map(|&v| c2(v)).sum::<f64>(),
        ca.values().map(|&v| c2(v)).sum::<f64>(),
        cb.values().map(|&v| c2(v)).sum::<f64>(),
    );
    let expect = sa * sb / c2(a.len() as f64);
    let most = (sa + sb) / 2.0;
    if most == expect { 0.0 } else { (sab - expect) / (most - expect) }
}

/// TF-IDF bags of words, the representation classical topic models (LDA, LSI, NMF)
/// work from: content words for English, single characters for Chinese.
fn bag_of_words(texts: &[&String]) -> Mat {
    let cjk = |c: char| ('\u{4e00}'..='\u{9fff}').contains(&c);
    let tokens = |t: &str| -> Vec<String> {
        if t.chars().any(cjk) {
            t.chars().filter(|&c| cjk(c)).map(String::from).collect()
        } else {
            content_words(t).into_iter().collect()
        }
    };
    let docs: Vec<Vec<String>> = texts.iter().map(|t| tokens(t)).collect();
    let mut vocab: HashMap<&str, usize> = HashMap::new();
    let mut df: Vec<f64> = vec![];
    for d in &docs {
        for w in d.iter().collect::<HashSet<_>>() {
            let i = *vocab.entry(w.as_str()).or_insert_with(|| {
                df.push(0.0);
                df.len() - 1
            });
            df[i] += 1.0;
        }
    }
    let n = docs.len() as f64;
    docs.iter()
        .map(|d| {
            let mut v = vec![0.0; df.len()];
            for w in d {
                let i = vocab[w.as_str()];
                v[i] += (n / df[i]).ln();
            }
            v
        })
        .collect()
}

/// One representation's clusterings: the English alone, then the English together with
/// each other version (each version centred on its own mean when `centre`).
struct TopicScores {
    en_nmi: f64,
    en_ari: f64,
    /// Per other version: NMI of the joint clustering, and the share of sentences
    /// whose other version lands in their cluster.
    joint: Vec<(f64, f64)>,
}

fn topic_scores(versions: &[Mat], topic: &[usize], k: usize, centre: bool) -> TopicScores {
    let en = unit_rows(&versions[0], centre);
    let labels = kmeans(&en, k, 10);
    let joint = versions[1..]
        .iter()
        .map(|other| {
            let both: Mat = en.iter().cloned().chain(unit_rows(other, centre)).collect();
            let l = kmeans(&both, k, 10);
            let n = en.len();
            let truth: Vec<usize> = topic.iter().chain(topic).cloned().collect();
            (nmi(&l, &truth), (0..n).filter(|&i| l[i] == l[n + i]).count() as f64 / n as f64)
        })
        .collect();
    TopicScores { en_nmi: nmi(&labels, topic), en_ari: ari(&labels, topic), joint }
}

/// Share of queries whose nearest candidate is their own.
fn top1(q: &Mat, c: &Mat) -> f64 {
    nearest(q, c).iter().enumerate().filter(|(i, j)| i == *j).count() as f64 / q.len() as f64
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

    // Topics: cluster each representation and compare with the hand-labelled topics.
    let kt = m.topics.len();
    println!(
        "\n## Topics found by clustering (spherical k-means, k = {kt}) against the {kt} hand-labelled topics\n"
    );
    println!("NMI and ARI: 1 = exactly the hand topics, about 0 = unrelated. \"together\": the share of sentences whose");
    println!("paraphrase (translation) lands in their cluster when both versions are clustered at once.\n");
    println!(
        "{:<26} {:>6} {:>6}   {:>8} {:>8}   {:>8} {:>8}",
        "", "en NMI", "ARI", "+para NMI", "together", "+zh NMI", "together"
    );
    let row = |label: String, t: &TopicScores| {
        println!(
            "{label:<26} {:>6.2} {:>6.2}   {:>9.2} {:>7.0}%   {:>8.2} {:>7.0}%",
            t.en_nmi,
            t.en_ari,
            t.joint[0].0,
            100.0 * t.joint[0].1,
            t.joint[1].0,
            100.0 * t.joint[1].1
        )
    };
    let all_texts: Vec<&String> = m.texts.iter().flatten().collect();
    let bags = bag_of_words(&all_texts);
    let bag_versions: Vec<Mat> = (0..VERSIONS.len()).map(|v| bags[v * n..(v + 1) * n].to_vec()).collect();
    row("bag of words (TF-IDF)".into(), &topic_scores(&bag_versions, &m.topic, kt, false));
    let mut best_sites = vec![];
    for f in feats {
        let per_layer: Vec<f64> = f
            .x
            .iter()
            .map(|x| Ok(nmi(&kmeans(&unit_rows(&rows_of(x, span(0))?, true), kt, 10), &m.topic)))
            .collect::<Result<_>>()?;
        let (bi, _) = best_of(&per_layer);
        for site in if bi == 0 { vec![0] } else { vec![0, bi] } {
            let versions: Vec<Mat> = (0..VERSIONS.len()).map(|v| rows_of(&f.x[site], span(v))).collect::<Result<_>>()?;
            row(format!("{} {} ({:.0}%)", f.name, site_of(site), depth(site, f.x.len())), &topic_scores(&versions, &m.topic, kt, true));
        }
        best_sites.push((bi, per_layer));
    }
    println!("\nEnglish NMI at every layer (x100):");
    for (f, (_, per_layer)) in feats.iter().zip(&best_sites) {
        println!("  {:<14} {}", f.name, profile(per_layer));
    }
    // How one model's clusters lie over the hand topics.
    let fq = feats[..trained].iter().position(|f| f.name == from).unwrap_or(0);
    let site = best_sites[fq].0;
    let labels = kmeans(&unit_rows(&rows_of(&feats[fq].x[site], span(0))?, true), kt, 10);
    println!("\n{}'s clusters at {} over the hand topics (sentences outside a cluster's main topic listed):", feats[fq].name, site_of(site));
    let mut order: Vec<usize> = (0..kt).collect();
    let main_topic = |c: usize| -> (usize, usize) {
        let mut counts = vec![0; kt];
        (0..n).filter(|&i| labels[i] == c).for_each(|i| counts[m.topic[i]] += 1);
        let (t, &most) = counts.iter().enumerate().max_by_key(|&(_, &v)| v).unwrap_or((0, &0));
        (t, most)
    };
    order.sort_by_key(|&c| main_topic(c).0);
    for c in order {
        let members: Vec<usize> = (0..n).filter(|&i| labels[i] == c).collect();
        if members.is_empty() {
            continue;
        }
        let mut counts: Vec<(usize, usize)> = (0..kt).map(|t| (t, members.iter().filter(|&&i| m.topic[i] == t).count())).filter(|x| x.1 > 0).collect();
        counts.sort_by_key(|x| std::cmp::Reverse(x.1));
        let mix: Vec<String> = counts.iter().map(|(t, c)| format!("{} {c}", m.topics[*t])).collect();
        println!("  cluster of {:>2}: {}", members.len(), mix.join(", "));
        let main = counts[0].0;
        for &i in members.iter().filter(|&&i| m.topic[i] != main) {
            println!("      [{}] {}", m.topics[m.topic[i]], m.texts[0][i]);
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

    // Examples: sentences the maps found and missed, and one sentence's neighbours.
    let Some(b) = (0..trained).find(|&b| b != fi) else { return Ok(()) };
    let (fa, fb) = (&feats[fi], &feats[b]);
    let mid = |f: &Feats| (0.5 * (f.x.len() - 1) as f64).round() as usize;
    let (sa, sb) = (mid(fa), mid(fb));
    let fit = |sa: usize, sb: usize| -> Result<Rotation> {
        let (xa, xb) = (rows_of(&fa.x[sa], 0..base)?, rows_of(&fb.x[sb], 0..base)?);
        Rotation::fit(&pick(&xa, &all), &pick(&xb, &all))
    };
    let (rot, flat) = (fit(sa, sb)?, fit(0, 0)?);
    let found = |map: &Rotation, sa: usize, sb: usize, v: usize| -> Result<Vec<usize>> {
        let q: Mat = rows_of(&fa.x[sa], span(0))?.iter().map(|x| map.map_dir(x)).collect();
        Ok(nearest(&q, &rows_of(&fb.x[sb], span(v))?))
    };
    let topic = |i: usize| &m.topics[m.topic[i]];
    for v in 1..VERSIONS.len() {
        let (deep, shallow) = (found(&rot, sa, sb, v)?, found(&flat, 0, 0, v)?);
        println!(
            "\n## Examples: {}'s English rotated into {} reading the {} ({} -> {}; and embed -> embed)",
            fa.name,
            fb.name,
            if v == 1 { "paraphrases" } else { "translations" },
            site_of(sa),
            site_of(sb)
        );
        println!("\nfound at depth, missed by the embeddings-only rotation:");
        let mut seen = HashSet::new();
        for i in (0..n).filter(|&i| deep[i] == i && shallow[i] != i) {
            if seen.len() < 5 && seen.insert(m.topic[i]) {
                println!("  [{}] {}", topic(i), m.texts[0][i]);
                println!("      found:      {}", m.texts[v][i]);
                println!("      embeddings: {}", m.texts[v][shallow[i]]);
            }
        }
        let misses: Vec<usize> = (0..n).filter(|&i| deep[i] != i).collect();
        println!("\nmissed at depth ({} of {n}):", misses.len());
        for &i in misses.iter().take(if v == 1 { 12 } else { 6 }) {
            println!("  [{}] {}", topic(i), m.texts[0][i]);
            println!("      wanted: {}", m.texts[v][i]);
            println!("      picked: [{}] {}", topic(deep[i]), m.texts[v][deep[i]]);
        }
    }
    let p: Vec<f64> = nn[fi][0].iter().map(|nb| purity(nb, &m.topic)).collect();
    let (deep_site, _) = best_of(&p);
    for i in [0, 6 * per_topic + 7] {
        println!("\n## The {k} sentences nearest \"{}\" in {} (English)", m.texts[0][i], fa.name);
        for site in [0, deep_site] {
            println!("  at {} ({:.0}%):", site_of(site), depth(site, p.len()));
            for &j in &nn[fi][0][site][i] {
                println!("    [{}] {}", topic(j as usize), m.texts[0][j as usize]);
            }
        }
    }
    Ok(())
}

// ---------- 8. hub ----------

/// Rows `r` of a feature matrix as columns of a (width, rows) f64 matrix.
fn cols_of(x: &Tensor, r: Range<usize>) -> Result<DMatrix<f64>> {
    let rows = rows_of(x, r)?;
    let d = rows.first().map_or(0, Vec::len);
    Ok(DMatrix::from_fn(d, rows.len(), |i, j| rows[j][i]))
}

/// Columns of `m` as rows.
fn rows_from(m: &DMatrix<f64>) -> Mat {
    m.column_iter().map(|c| c.iter().cloned().collect()).collect()
}

/// Rows mapped through `map` (z_B = μ_B + s R (z_A − μ_A)).
fn through(map: &align::Map, rows: &Mat) -> Mat {
    let d = rows.first().map_or(0, Vec::len);
    let mut x = DMatrix::from_fn(d, rows.len(), |i, j| rows[j][i]);
    for mut c in x.column_iter_mut() {
        c -= &map.mu_a;
    }
    let mut y = (&map.r * x) * map.s;
    for mut c in y.column_iter_mut() {
        c += &map.mu_b;
    }
    rows_from(&y)
}

/// Centred, scaled to unit root-mean-square column norm; returns (mean, scale, z).
fn standardise(x: &DMatrix<f64>) -> (DVector<f64>, f64, DMatrix<f64>) {
    let (mu, z) = align::center(x);
    let scale = z.norm() / (z.ncols() as f64).sqrt();
    (mu, scale, z / scale)
}

/// The Procrustes rotation taking centred columns `za` onto `zb`, as the polar factor
/// of zb zaᵀ by Newton–Schulz (candle's multithreaded matmuls; nalgebra's SVD is
/// single-threaded and far slower at these sizes). Zero singular directions stay zero,
/// like `align::Fill::Span`.
fn ns_rotation(za: &DMatrix<f64>, zb: &DMatrix<f64>) -> Result<DMatrix<f64>> {
    let m = zb * za.transpose();
    let (rows, cols) = (m.nrows(), m.ncols());
    let t = Tensor::from_vec(m.transpose().as_slice().to_vec(), (rows, cols), &Device::Cpu)?;
    let v: Vec<f64> = polar(&t)?.flatten_all()?.to_vec1()?;
    Ok(DMatrix::from_row_slice(rows, cols, &v))
}

/// Plato's Key from columns of `a` to columns of `b` with the Newton–Schulz rotation.
fn ns_procrustes(a: &DMatrix<f64>, b: &DMatrix<f64>) -> Result<align::Map> {
    let (mu_a, za) = align::center(a);
    let (mu_b, zb) = align::center(b);
    let r = ns_rotation(&za, &zb)?;
    Ok(align::Map { mu_a, mu_b, r, s: zb.norm() / za.norm() })
}

/// A hub: each model's map into it (on the training texts), and how well each fits.
struct Hub {
    name: String,
    maps: Vec<align::Map>,
    /// Per model: share of its (standardised) variance inside the hub, and the
    /// relative residual between its rotated features and the hub.
    fit: Vec<(f64, f64)>,
}

/// Generalised Procrustes onto a k-dimensional consensus, started from the first
/// model's top k principal directions.
fn consensus_hub(xs: &[DMatrix<f64>], k: usize, iters: usize) -> Result<Hub> {
    let std: Vec<(DVector<f64>, f64, DMatrix<f64>)> = xs.iter().map(standardise).collect();
    let z0 = &std[0].2;
    let eig = (z0 * z0.transpose()).symmetric_eigen();
    let mut order: Vec<usize> = (0..eig.eigenvalues.len()).collect();
    order.sort_by(|&a, &b| eig.eigenvalues[b].total_cmp(&eig.eigenvalues[a]));
    let k = k.min(order.len()).min(std.iter().map(|s| s.2.nrows()).min().unwrap_or(k));
    let top = DMatrix::from_fn(eig.eigenvectors.nrows(), k, |i, j| eig.eigenvectors[(i, order[j])]);
    let mut hub = top.transpose() * z0;
    let n = hub.ncols() as f64;
    let mut rs: Vec<DMatrix<f64>> = vec![];
    for it in 0..iters {
        rs = std.iter().map(|(_, _, z)| ns_rotation(z, &hub)).collect::<Result<_>>()?;
        let mut next = DMatrix::zeros(k, hub.ncols());
        for (r, (_, _, z)) in rs.iter().zip(&std) {
            next += r * z;
        }
        next /= std.len() as f64;
        next *= n.sqrt() / next.norm();
        let change = (&next - &hub).norm() / hub.norm();
        hub = next;
        eprintln!("  consensus-{k}: round {} changed the hub by {change:.1e}", it + 1);
        if change < 1e-4 {
            break;
        }
    }
    let fit = rs
        .iter()
        .zip(&std)
        .map(|(r, (_, _, z))| {
            let rz = r * z;
            (rz.norm_squared() / z.norm_squared(), (&rz - &hub).norm() / hub.norm())
        })
        .collect();
    let maps = rs
        .into_iter()
        .zip(std)
        .map(|(r, (mu, scale, _))| align::Map { mu_a: mu, mu_b: DVector::zeros(k), r, s: 1.0 / scale })
        .collect();
    Ok(Hub { name: format!("consensus-{k}"), maps, fit })
}

/// The first model's own (standardised) space as the hub, the others rotated into it.
fn model_hub(xs: &[DMatrix<f64>], name: &str) -> Result<Hub> {
    let std: Vec<(DVector<f64>, f64, DMatrix<f64>)> = xs.iter().map(standardise).collect();
    let hub = &std[0].2;
    let d = hub.nrows();
    let mut maps = vec![];
    let mut fit = vec![];
    for (i, (mu, scale, z)) in std.iter().enumerate() {
        let r = if i == 0 { DMatrix::identity(d, d) } else { ns_rotation(z, hub)? };
        let rz = &r * z;
        fit.push((rz.norm_squared() / z.norm_squared(), (&rz - hub).norm() / hub.norm()));
        maps.push(align::Map { mu_a: mu.clone(), mu_b: DVector::zeros(d), r, s: 1.0 / scale });
    }
    Ok(Hub { name: format!("{name}-space"), maps, fit })
}

/// Unit-length means of each cluster's unit rows.
fn centroids(unit: &Mat, labels: &[usize], k: usize) -> Mat {
    (0..k)
        .map(|c| {
            let members: Vec<&Vec<f64>> = unit.iter().zip(labels).filter(|(_, l)| **l == c).map(|(r, _)| r).collect();
            let m = if members.is_empty() { vec![0.0; unit[0].len()] } else { mean(&members) };
            let n = norm(&m).max(1e-12);
            m.into_iter().map(|v| v / n).collect()
        })
        .collect()
}

fn assign(unit: &Mat, cents: &Mat) -> Vec<usize> {
    unit.iter()
        .map(|r| (0..cents.len()).max_by(|&a, &b| dot(r, &cents[a]).total_cmp(&dot(r, &cents[b]))).unwrap_or(0))
        .collect()
}

fn same(a: &[usize], b: &[usize]) -> f64 {
    a.iter().zip(b).filter(|(x, y)| x == y).count() as f64 / a.len() as f64
}

/// Write rows as a bertopic-rs matrix fixture: JSON header plus little-endian f32.
fn write_f32_fixture(dir: &Path, stem: &str, header: serde_json::Value, rows: &Mat) -> Result<()> {
    let bytes: Vec<u8> = rows.iter().flatten().flat_map(|&v| (v as f32).to_le_bytes()).collect();
    std::fs::write(dir.join(format!("{stem}.f32")), bytes)?;
    let mut h = header;
    h["embeddings"] = serde_json::json!({
        "rows": rows.len(),
        "cols": rows.first().map_or(0, Vec::len),
        "f32_file": format!("{stem}.f32"),
    });
    std::fs::write(dir.join(format!("{stem}.json")), serde_json::to_string(&h)?)?;
    Ok(())
}

/// Step 8: fit hubs on the corpus texts, test them on the meanings sentences.
fn hub_test(root: &Path, base: usize, m: &Meanings, feats: &[Feats], frac: f64, dims: &[usize]) -> Result<()> {
    ensure!(feats.len() >= 2, "the hub needs at least two models");
    let n = m.topic.len();
    let span = |v: usize| base + v * n..base + (v + 1) * n;
    let sites: Vec<usize> = feats.iter().map(|f| (frac * (f.x.len() - 1) as f64).round() as usize).collect();
    let names: Vec<String> =
        feats.iter().zip(&sites).map(|(f, &s)| format!("{} {}", f.name, site_of(s))).collect();
    println!("\n## Hub: one shared space for {}, fitted on the {base} corpus texts", names.join(", "));
    let xs: Vec<DMatrix<f64>> = feats.iter().zip(&sites).map(|(f, &s)| cols_of(&f.x[s], 0..base)).collect::<Result<_>>()?;
    let t0 = Instant::now();
    let mut hubs: Vec<Hub> = dims.iter().map(|&k| consensus_hub(&xs, k, 30)).collect::<Result<_>>()?;
    hubs.push(model_hub(&xs, &feats[0].name)?);
    eprintln!("hubs fitted in {:.1?}", t0.elapsed());

    println!("\nfit on the corpus: each model's variance inside the hub, and its residual from the hub");
    for h in &hubs {
        let cells: Vec<String> =
            feats.iter().zip(&h.fit).map(|(f, (inside, resid))| format!("{} {:.2}/{:.2}", f.name, inside, resid)).collect();
        println!("  {:<16} {}", h.name, cells.join("   "));
    }

    // Each model's meanings sentences, per version, in its own space.
    let own: Vec<Vec<Mat>> = feats
        .iter()
        .zip(&sites)
        .map(|(f, &s)| (0..VERSIONS.len()).map(|v| rows_of(&f.x[s], span(v))).collect::<Result<Vec<_>>>())
        .collect::<Result<_>>()?;

    // Retrieval: A's English against B's paraphrase or translation.
    println!(
        "\nfinding B's paraphrase / translation from A's English (top-1 of {n}; chance {:.1}%): through each hub, and by a direct A -> B rotation",
        100.0 / n as f64
    );
    let mut header = format!("  {:<16} {:<10}", "", "A");
    for f in feats {
        header += &format!(" {:>15}", format!("-> {}", f.name));
    }
    println!("{header}");
    let direct: Vec<Vec<Option<align::Map>>> = (0..feats.len())
        .map(|a| {
            (0..feats.len())
                .map(|b| if a == b { Ok(None) } else { ns_procrustes(&xs[a], &xs[b]).map(Some) })
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<_>>()?;
    let mut rows_out: Vec<(String, Vec<Vec<String>>)> = vec![];
    for h in &hubs {
        let in_hub: Vec<Vec<Mat>> =
            own.iter().zip(&h.maps).map(|(vs, map)| vs.iter().map(|x| through(map, x)).collect()).collect();
        let mut cells = vec![];
        for a in 0..feats.len() {
            let row: Vec<String> = (0..feats.len())
                .map(|b| {
                    let p = top1(&in_hub[a][0], &in_hub[b][1]);
                    let z = top1(&in_hub[a][0], &in_hub[b][2]);
                    format!("{:>3.0}/{:<3.0}", 100.0 * p, 100.0 * z)
                })
                .collect();
            cells.push(row);
        }
        rows_out.push((h.name.clone(), cells));
    }
    let mut cells = vec![];
    for a in 0..feats.len() {
        let row: Vec<String> = (0..feats.len())
            .map(|b| match &direct[a][b] {
                None => {
                    let p = top1(&own[a][0], &own[a][1]);
                    let z = top1(&own[a][0], &own[a][2]);
                    format!("{:>3.0}/{:<3.0}", 100.0 * p, 100.0 * z)
                }
                Some(map) => {
                    let q = through(map, &own[a][0]);
                    format!("{:>3.0}/{:<3.0}", 100.0 * top1(&q, &own[b][1]), 100.0 * top1(&q, &own[b][2]))
                }
            })
            .collect();
        cells.push(row);
    }
    rows_out.push(("direct".into(), cells));
    for (name, cells) in &rows_out {
        for (a, row) in cells.iter().enumerate() {
            let label = if a == 0 { name.as_str() } else { "" };
            println!("  {label:<16} {:<10} {}", feats[a].name, row.iter().map(|c| format!(" {c:>15}")).collect::<String>());
        }
    }
    println!("  (paraphrase%/translation%; the diagonal of \"direct\" is within one model, no map)");

    // Topics fitted in each hub on the first model's English, then assigned.
    let kt = m.topics.len();
    println!(
        "\ntopics in the hub: k-means ({kt}) on {}'s English in the hub; how often each model's version of a sentence lands in that sentence's topic",
        feats[0].name
    );
    println!("(\"out\": the topic centroids rotated out into the model's own space and assigned there)\n");
    println!("  {:<16} {:<10} {:>6} {:>6} {:>6}   {:>6} {:>6} {:>6}   {:>8}", "", "", "en", "para", "zh", "en out", "para", "zh", "NMI(en)");
    let out_dir = root.join("out/platonic/hub");
    std::fs::create_dir_all(&out_dir)?;
    for h in &hubs {
        let in_hub: Vec<Vec<Mat>> =
            own.iter().zip(&h.maps).map(|(vs, map)| vs.iter().map(|x| through(map, x)).collect()).collect();
        let ref_unit = unit_rows(&in_hub[0][0], true);
        let labels = kmeans(&ref_unit, kt, 10);
        let cents = centroids(&ref_unit, &labels, kt);
        let chance: f64 = (0..kt).map(|c| (labels.iter().filter(|&&l| l == c).count() as f64 / n as f64).powi(2)).sum();
        for (f, feat) in feats.iter().enumerate() {
            let in_cells: Vec<String> = (0..VERSIONS.len())
                .map(|v| format!("{:>5.0}%", 100.0 * same(&assign(&unit_rows(&in_hub[f][v], true), &cents), &labels)))
                .collect();
            // Rotate the centroids out: directions R^T c in the model's own space.
            let map = &h.maps[f];
            let out_cents: Mat = cents
                .iter()
                .map(|c| {
                    let v = map.r.transpose() * DVector::from_column_slice(c);
                    let nv = v.norm().max(1e-12);
                    v.iter().map(|x| x / nv).collect()
                })
                .collect();
            let out_cells: Vec<String> = (0..VERSIONS.len())
                .map(|v| format!("{:>5.0}%", 100.0 * same(&assign(&unit_rows(&own[f][v], true), &out_cents), &labels)))
                .collect();
            let en_assign = assign(&unit_rows(&in_hub[f][0], true), &cents);
            println!(
                "  {:<16} {:<10} {}   {}   {:>8.2}",
                if f == 0 { h.name.as_str() } else { "" },
                feat.name,
                in_cells.join(" "),
                out_cells.join(" "),
                nmi(&en_assign, &m.topic)
            );
        }
        println!("  {:<16} {:<10} chance {:.0}%", "", "", 100.0 * chance);

        // Save the rotations and the hub coordinates of the meanings sentences.
        let dir = out_dir.join(&h.name);
        std::fs::create_dir_all(&dir)?;
        for ((feat, &site), (map, versions)) in feats.iter().zip(&sites).zip(h.maps.iter().zip(&in_hub)) {
            let to32 = |v: &DVector<f64>| -> Result<Tensor> {
                Ok(Tensor::from_vec(v.iter().map(|&x| x as f32).collect::<Vec<_>>(), v.len(), &Device::Cpu)?)
            };
            let r = Tensor::from_vec(
                map.r.transpose().iter().map(|&x| x as f32).collect::<Vec<_>>(),
                (map.r.nrows(), map.r.ncols()),
                &Device::Cpu,
            )?;
            let named: HashMap<String, Tensor> = [
                ("rotation".to_string(), r),
                ("mu".to_string(), to32(&map.mu_a)?),
                ("scale".to_string(), Tensor::from_vec(vec![map.s as f32], 1, &Device::Cpu)?),
            ]
            .into();
            candle_core::safetensors::save(&named, dir.join(format!("{}.{}.safetensors", feat.name, site_of(site))))?;
            let rows: Mat = versions.iter().flatten().cloned().collect();
            let docs: Vec<&String> = m.texts.iter().flatten().collect();
            let header = serde_json::json!({
                "hub": h.name,
                "model": feat.repo,
                "site": site_of(site).to_string(),
                "docs": docs,
                "versions": VERSIONS,
            });
            write_f32_fixture(&dir, &format!("meanings.{}", feat.name), header, &rows)?;
        }
    }
    println!("\nrotations (h = scale · rotation · (x − mu), rotation row-major (hub, model)) and hub coordinates saved under out/platonic/hub/");
    Ok(())
}

// ---------- 9. hub corpus ----------

struct CorpusHub {
    fit: std::path::PathBuf,
    target: std::path::PathBuf,
    out: std::path::PathBuf,
    depth: f64,
    dim: usize,
    max_tokens: usize,
    skip: usize,
}

fn read_docs(path: &Path) -> Result<Vec<String>> {
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
    Ok(serde_json::from_value(v["docs"].clone())?)
}

/// Pools one site's rows (from token `from`) and then stops the forward pass with an
/// error, so the blocks above the site never run.
struct PoolAndStop {
    site: Site,
    from: usize,
    pooled: Option<Tensor>,
}

impl Hook for PoolAndStop {
    fn activation(&mut self, ctx: &HookCtx<'_>, x: Tensor) -> Result<Tensor> {
        if ctx.site == self.site {
            let rows = x.squeeze(0)?;
            let n = rows.dim(0)?;
            let from = self.from.min(n - 1);
            self.pooled = Some(rows.narrow(0, from, n - from)?.to_dtype(DType::F32)?.mean(0)?);
            anyhow::bail!("pooled at {}; stopping the forward pass", self.site);
        }
        Ok(x)
    }
}

/// `steering::mean_rows` for one site, stopping at that site.
fn pooled_at(model: &Model, ids: &[u32], site: Site, from: usize) -> Result<Tensor> {
    let rows: Vec<Slot> = ids
        .iter()
        .enumerate()
        .map(|(i, &t)| Slot { token: t, pos: i as i64, visible: true, origin: Origin::Prompt, embed: None })
        .collect();
    let cache = KvCache::new(model.n_layers());
    let mut pool = PoolAndStop { site, from, pooled: None };
    let res = {
        let mut hooks: [&mut dyn Hook; 1] = [&mut pool];
        model.forward(&model.embed(ids)?, &rows, &cache, Phase::Probe, &mut hooks)
    };
    match (res, pool.pooled) {
        (_, Some(p)) => Ok(p),
        (Err(e), None) => Err(e),
        (Ok(_), None) => anyhow::bail!("{site} was never reached"),
    }
}

/// Texts read back to the CPU together, so the GPU keeps working while the CPU
/// tokenises; small enough that Metal's buffer pool stays bounded.
const READBACK: usize = 32;

/// One layer's mean-pooled features of `texts` (each cut to `max_tokens`), as rows,
/// stopping each pass at the layer and reading back every `READBACK` texts.
fn features_at_fast(model: &Model, tok: &Tok, site: Site, texts: &[String], skip: usize, max_tokens: usize, label: &str) -> Result<Mat> {
    let t0 = Instant::now();
    let mut rows: Mat = Vec::with_capacity(texts.len());
    let mut pending: Vec<Tensor> = Vec::with_capacity(READBACK);
    let flush = |pending: &mut Vec<Tensor>, rows: &mut Mat| -> Result<()> {
        if !pending.is_empty() {
            let block: Vec<Vec<f32>> = Tensor::stack(pending, 0)?.to_device(&Device::Cpu)?.to_vec2()?;
            rows.extend(block.into_iter().map(|r| r.into_iter().map(f64::from).collect()));
            pending.clear();
        }
        Ok(())
    };
    for (i, text) in texts.iter().enumerate() {
        let mut ids = tok.encode(text, true)?;
        ids.truncate(max_tokens.max(skip + 1));
        pending.push(pooled_at(model, &ids, site, skip)?);
        if pending.len() == READBACK {
            flush(&mut pending, &mut rows)?;
        }
        if (i + 1) % 500 == 0 {
            check_memory(&format!("after {} texts through {label}", i + 1))?;
            eprint!("\r{label}: {}/{} ({:.0?})", i + 1, texts.len(), t0.elapsed());
        }
    }
    flush(&mut pending, &mut rows)?;
    eprintln!("\r{label}: {} texts in {:.1?}; {}% of memory free", texts.len(), t0.elapsed(), free_percent().map_or("?".into(), |p| p.to_string()));
    Ok(rows)
}

/// One layer's mean-pooled features of `texts` (each cut to `max_tokens`), as rows.
fn features_at(model: &Model, tok: &Tok, site: Site, texts: &[String], skip: usize, max_tokens: usize, label: &str) -> Result<Mat> {
    let t0 = Instant::now();
    let mut rows = Vec::with_capacity(texts.len());
    for (i, text) in texts.iter().enumerate() {
        let mut ids = tok.encode(text, true)?;
        ids.truncate(max_tokens.max(skip + 1));
        let m = steering::mean_rows(model, &ids, skip, &[site])?;
        let row: Vec<f32> = m[&site].to_device(&Device::Cpu)?.to_dtype(DType::F32)?.to_vec1()?;
        rows.push(row.into_iter().map(f64::from).collect());
        if (i + 1) % 500 == 0 {
            check_memory(&format!("after {} texts through {label}", i + 1))?;
            eprint!("\r{label}: {}/{} ({:.0?})", i + 1, texts.len(), t0.elapsed());
        }
    }
    eprintln!("\r{label}: {} texts in {:.1?}; {}% of memory free", texts.len(), t0.elapsed(), free_percent().map_or("?".into(), |p| p.to_string()));
    Ok(rows)
}

fn corpus_hub(models: &[String], o: &CorpusHub) -> Result<()> {
    let device = load::device(false)?;
    let dtype = if device.is_cpu() { DType::F32 } else { DType::BF16 };
    let fit_docs = read_docs(&o.fit)?;
    let target_docs = read_docs(&o.target)?;
    std::fs::create_dir_all(&o.out)?;
    println!(
        "hub corpus: fit on {} texts ({}), place {} texts ({}); depth {}, {} dims, up to {} tokens",
        fit_docs.len(),
        o.fit.display(),
        target_docs.len(),
        o.target.display(),
        o.depth,
        o.dim,
        o.max_tokens
    );
    let mut fit_x: Vec<DMatrix<f64>> = vec![];
    let mut target_rows: Vec<Mat> = vec![];
    let mut sites = vec![];
    for name in models {
        let repo = repo(name);
        check_memory(&format!("before loading {repo}"))?;
        let dir = load::fetch(&repo, "main")?;
        let model = Model::load(&dir, &device, dtype)?;
        let tok = Tok::from_file(dir.join("tokenizer.json"))?;
        let all = steering::hidden_state_sites(&model);
        let site = all[(o.depth * (all.len() - 1) as f64).round() as usize];
        // Check the fast path against the plain one on a few texts, and time both.
        let probe_texts = &fit_docs[..64.min(fit_docs.len())];
        let t0 = Instant::now();
        let slow = features_at(&model, &tok, site, probe_texts, o.skip, o.max_tokens, &format!("{name} check, plain"))?;
        let t_slow = t0.elapsed();
        let t0 = Instant::now();
        let fast = features_at_fast(&model, &tok, site, probe_texts, o.skip, o.max_tokens, &format!("{name} check, fast"))?;
        let t_fast = t0.elapsed();
        let diff = slow.iter().flatten().zip(fast.iter().flatten()).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        println!("{name} {site}: fast path {:.2}x the speed of the plain one on {} texts; largest difference {diff:.2e}", t_slow.as_secs_f64() / t_fast.as_secs_f64(), probe_texts.len());
        ensure!(diff < 1e-3, "the fast path disagrees with the plain one by {diff}");
        let fit_rows = features_at_fast(&model, &tok, site, &fit_docs, o.skip, o.max_tokens, &format!("{name} fit"))?;
        let rows = features_at_fast(&model, &tok, site, &target_docs, o.skip, o.max_tokens, &format!("{name} target"))?;
        let d = fit_rows[0].len();
        fit_x.push(DMatrix::from_fn(d, fit_rows.len(), |i, j| fit_rows[j][i]));
        let header = serde_json::json!({ "model": repo, "site": site.to_string(), "source": o.target.display().to_string() });
        write_f32_fixture(&o.out, &format!("raw_{name}"), header, &rows)?;
        target_rows.push(rows);
        sites.push(site);
    }
    let t0 = Instant::now();
    let hub = consensus_hub(&fit_x, o.dim, 30)?;
    eprintln!("hub fitted in {:.1?}", t0.elapsed());
    println!("\nfit: each model's variance inside the hub, and its residual from the hub (on the fit texts)");
    for (name, (inside, resid)) in models.iter().zip(&hub.fit) {
        println!("  {name:<10} {inside:.2} / {resid:.2}");
    }
    let in_hub: Vec<Mat> = hub.maps.iter().zip(&target_rows).map(|(map, rows)| through(map, rows)).collect();
    for ((name, rows), site) in models.iter().zip(&in_hub).zip(&sites) {
        let header = serde_json::json!({ "model": repo(name), "site": site.to_string(), "hub": hub.name, "fit": o.fit.display().to_string() });
        write_f32_fixture(&o.out, &format!("hub_{name}"), header, rows)?;
    }
    let n = in_hub[0].len();
    let mean_rows: Mat = (0..n).map(|i| mean(&in_hub.iter().map(|m| &m[i]).collect::<Vec<_>>())).collect();
    let header = serde_json::json!({ "models": models, "hub": hub.name, "fit": o.fit.display().to_string(), "note": "mean of the models' hub coordinates" });
    write_f32_fixture(&o.out, "hub_mean", header, &mean_rows)?;

    // Does the hub line the models up on these texts? One model's text against all
    // the others' versions, on a sample.
    let mut idx: Vec<usize> = (0..n).collect();
    idx.shuffle(&mut StdRng::seed_from_u64(5));
    idx.truncate(2000.min(n));
    let pick = |m: &Mat| -> Mat { idx.iter().map(|&i| m[i].clone()).collect() };
    println!("\nfinding the same text in another model's hub coordinates (top-1 of {}; chance {:.2}%)", idx.len(), 100.0 / idx.len() as f64);
    for (a, name_a) in models.iter().enumerate() {
        let cells: Vec<String> = models
            .iter()
            .enumerate()
            .map(|(b, name_b)| if a == b { format!("{name_b} -") } else { format!("{name_b} {:.0}%", 100.0 * top1(&pick(&in_hub[a]), &pick(&in_hub[b]))) })
            .collect();
        println!("  {name_a:<10} -> {}", cells.join("   "));
    }
    println!("\nwritten to {}: raw_<model>, hub_<model>, hub_mean (.json + .f32)", o.out.display());
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let list = |s: String| -> Vec<String> {
        s.split(',').map(str::trim).filter(|s| !s.is_empty() && *s != "none").map(String::from).collect()
    };
    if args.iter().any(|a| a == "--hub-corpus") {
        let need = |name: &str| flag(name).ok_or_else(|| anyhow::anyhow!("--hub-corpus needs {name}"));
        let models = list(flag("--models").unwrap_or("qwen06,smol360,r1".into()));
        MIN_FREE.store(flag("--min-free").map(|v| v.parse()).transpose()?.unwrap_or(30), Ordering::Relaxed);
        let opts = CorpusHub {
            fit: need("--fit")?.into(),
            target: need("--target")?.into(),
            out: need("--out")?.into(),
            depth: flag("--hub-depth").map(|v| v.parse()).transpose()?.unwrap_or(0.75),
            dim: flag("--hub-dim").map(|v| v.parse()).transpose()?.unwrap_or(512),
            max_tokens: flag("--max-tokens").map(|v| v.parse()).transpose()?.unwrap_or(256),
            skip: flag("--skip").map(|v| v.parse()).transpose()?.unwrap_or(1),
        };
        return corpus_hub(&models, &opts);
    }
    let hub_mode = args.iter().any(|a| a == "--hub");
    let meanings_mode = hub_mode || args.iter().any(|a| a == "--meanings");
    let default_models = if meanings_mode { "qwen06,smol360,r1" } else { "qwen06,smol135,smol360,r1" };
    let models = list(flag("--models").unwrap_or(default_models.into()));
    let random = list(flag("--random").unwrap_or(if hub_mode { "none" } else { "smol135" }.into()));
    let hub_depth: f64 = flag("--hub-depth").map(|v| v.parse()).transpose()?.unwrap_or(0.75);
    let hub_dims: Vec<usize> =
        list(flag("--hub-dim").unwrap_or("256,512,960".into())).iter().map(|v| v.parse()).collect::<Result<_, _>>()?;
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
        if hub_mode {
            return hub_test(root, c.texts.len(), &m, &feats, hub_depth, &hub_dims);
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
