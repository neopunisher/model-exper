//! Plato's Key (Hazy Research, 2026-11-25) on the models this crate runs: does a
//! rotation plus one scale let model B recall a fact from model A's key?
//!
//! 1. Per model, cached in out/platos/<repo>/: greedy recall of every fact in
//!    data/facts (plain completion, no chat template), and its key, the residual
//!    stream after every block at the last subject token.
//! 2. Per pair A -> B, on facts both recall, split by subject 70 / 10 / 20: for every
//!    donor block ℓ_A and recipient block ℓ_B in the grid, fit
//!    z_B = μ_B + s R (z_A − μ_A) (R from the SVD of Z̃_B Z̃_Aᵀ, s = ‖Z̃_B‖ / ‖Z̃_A‖) on
//!    the training keys, and keep the pair with the best validation transfer.
//!    A swap runs B on fact x's prompt ("The capital of Germany is") with its key at
//!    ℓ_B replaced by the mapped key of fact y ("France", same relation, different
//!    answer); it is a hit when B answers y ("Paris").
//! 3. On the test facts, at the chosen blocks: the rotation (and its variants), the
//!    self-swap (B's own key for y, the ceiling), and controls (a random rotation,
//!    a rotation fitted on shuffled pairs, B's mean key, no swap).
//!
//! cargo run --release --features metal --example platos_key -- [--models qwen06,smol360,smol135,ds15]
//!     [--pairs all | a>b,...] [--stride 2] [--from 0.05] [--to 0.6] [--val 80] [--recall-only]
//!     [--min-free 30]   (stop when less than this % of memory is free, checked as it runs)

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use candle_core::{DType, Device, Tensor};
use model_exper::align::{self, Encoded, Fact, Fill, KeyCapture, Map, Scale, Split, Swap};
use model_exper::{Hook, Model, Tok, load, repl};
use nalgebra::DMatrix;
use serde_json::json;

fn repo(short: &str) -> String {
    match short {
        "qwen06" => "Qwen/Qwen3-0.6B",
        "smol135" => "HuggingFaceTB/SmolLM2-135M-Instruct",
        "smol360" => "HuggingFaceTB/SmolLM2-360M-Instruct",
        "ds15" => "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        other if other.contains('/') => other,
        other => panic!("unknown model {other}: qwen06, smol135, smol360, ds15 or a repo id"),
    }
    .to_string()
}

fn digest(facts: &[Fact]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for f in facts {
        for b in f.prompt.bytes().chain(f.answers.join("|").bytes()).chain([0]) {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    format!("{h:016x}")
}

/// One model's recall and keys: `keys[layer][fact]`, (hidden,) each.
struct Known {
    short: String,
    n_layers: usize,
    ok: Vec<bool>,
    keys: Vec<Vec<Vec<f32>>>,
}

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
        ensure!(p >= min, "only {p}% of memory is free (--min-free {min}) before {what}: stopping");
    }
    Ok(())
}

fn open(repo: &str, device: &Device, dtype: DType) -> Result<(Arc<Model>, Tok, Vec<u32>)> {
    check_memory(&format!("loading {repo}"))?;
    let dir = load::fetch(repo, "main")?;
    let (s, tok) = repl::open_model(&dir, device, dtype)?;
    Ok((s.model().clone(), tok, s.eos.clone()))
}

/// Recall and keys for every fact, from the cache if it matches these facts.
fn prepare(short: &str, facts: &[Fact], out: &Path, device: &Device, dtype: DType) -> Result<Known> {
    let repo = repo(short);
    let dir = out.join(repo.replace('/', "__"));
    let (meta_path, keys_path) = (dir.join("recall.json"), dir.join("keys.safetensors"));
    if let Ok(text) = std::fs::read_to_string(&meta_path) {
        let meta: serde_json::Value = serde_json::from_str(&text)?;
        if meta["digest"] == digest(facts) && keys_path.exists() {
            let n_layers = meta["n_layers"].as_u64().context("n_layers")? as usize;
            let ok = meta["facts"].as_array().context("facts")?.iter().map(|f| f["ok"] == true).collect();
            let tensors = candle_core::safetensors::load(&keys_path, &Device::Cpu)?;
            let keys = (0..n_layers)
                .map(|l| Ok(tensors[&format!("resid.{l}")].to_vec2::<f32>()?))
                .collect::<Result<Vec<_>>>()?;
            return Ok(Known { short: short.into(), n_layers, ok, keys });
        }
    }
    let (model, tok, eos) = open(&repo, device, dtype)?;
    let (n, d) = (model.n_layers(), model.hidden_size());
    let t0 = Instant::now();
    let mut ok = Vec::with_capacity(facts.len());
    let mut keys = vec![Vec::with_capacity(facts.len()); n];
    let mut rows = Vec::with_capacity(facts.len());
    for (i, f) in facts.iter().enumerate() {
        if i % 50 == 0 {
            check_memory("extracting keys")?;
        }
        let (text, hit, at) = match align::encode(&tok, f)? {
            Some(e) => {
                let mut cap = KeyCapture::new(e.at, n);
                let (text, hit) = align::answer(&model, &tok, &e.ids, &f.answers, &mut [&mut cap as &mut dyn Hook], &eos)?;
                for (l, k) in cap.keys.into_iter().enumerate() {
                    keys[l].push(k.context("no key captured")?.to_vec1::<f32>()?);
                }
                (text, hit, Some(e.at))
            }
            None => {
                for k in keys.iter_mut() {
                    k.push(vec![0.0; d]);
                }
                (String::new(), false, None)
            }
        };
        ok.push(hit);
        rows.push(json!({"relation": f.relation, "subject": f.subject, "at": at, "text": text, "ok": hit}));
    }
    eprintln!("{short}: {} facts in {:.0}s", facts.len(), t0.elapsed().as_secs_f32());
    std::fs::create_dir_all(&dir)?;
    let mut tensors = HashMap::new();
    for (l, k) in keys.iter().enumerate() {
        let flat: Vec<f32> = k.iter().flatten().copied().collect();
        tensors.insert(format!("resid.{l}"), Tensor::from_vec(flat, (facts.len(), d), &Device::Cpu)?);
    }
    candle_core::safetensors::save(&tensors, &keys_path)?;
    let meta = json!({"repo": repo, "n_layers": n, "hidden": d, "digest": digest(facts), "facts": rows});
    std::fs::write(&meta_path, serde_json::to_string_pretty(&meta)?)?;
    Ok(Known { short: short.into(), n_layers: n, ok, keys })
}

/// (x, y) swaps: run x's prompt with y's key. x is the next fact of the same relation
/// in `idx` whose answers share nothing with y's.
fn swaps(facts: &[Fact], idx: &[usize]) -> Vec<(usize, usize)> {
    let mut by_rel: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for &i in idx {
        by_rel.entry(facts[i].relation.as_str()).or_default().push(i);
    }
    let mut out = Vec::new();
    for list in by_rel.values() {
        for (k, &y) in list.iter().enumerate() {
            if let Some(&x) = (1..list.len()).map(|j| &list[(k + j) % list.len()]).find(|&&x| facts[x].differs(&facts[y])) {
                out.push((x, y));
            }
        }
    }
    out
}

/// Evenly spaced subset of at most `n`.
fn thin<T: Clone>(v: &[T], n: usize) -> Vec<T> {
    if v.len() <= n {
        return v.to_vec();
    }
    (0..n).map(|i| v[i * v.len() / n].clone()).collect()
}

struct Recipient<'a> {
    model: &'a Model,
    tok: &'a Tok,
    eos: &'a [u32],
    enc: &'a [Option<Encoded>],
}

impl Recipient<'_> {
    /// Hits out of `swaps` when x's key at block `layer` is replaced by `key(y)`
    /// (`None`: no swap).
    fn transfer(&self, facts: &[Fact], swaps: &[(usize, usize)], layer: usize, key: impl Fn(usize) -> Option<Vec<f32>>) -> Result<usize> {
        let mut hits = 0;
        for (i, &(x, y)) in swaps.iter().enumerate() {
            if i % 50 == 0 {
                check_memory("running swaps")?;
            }
            let e = self.enc[x].as_ref().context("recipient fact without an encoding")?;
            let hit = match key(y) {
                Some(k) => {
                    let mut sw = Swap::new(self.model, layer, e.at, &k)?;
                    align::answer(self.model, self.tok, &e.ids, &facts[y].answers, &mut [&mut sw as &mut dyn Hook], self.eos)?.1
                }
                None => align::answer(self.model, self.tok, &e.ids, &facts[y].answers, &mut [], self.eos)?.1,
            };
            hits += hit as usize;
        }
        Ok(hits)
    }
}

/// The donor keys, mapped.
fn via<'a>(map: &'a Map, keys: &'a [Vec<f32>]) -> impl Fn(usize) -> Option<Vec<f32>> + 'a {
    move |y| Some(map.apply(&keys[y]))
}

fn pct(h: usize, n: usize) -> f64 {
    if n == 0 { 0.0 } else { 100.0 * h as f64 / n as f64 }
}

fn layer_grid(n: usize, from: f32, to: f32, stride: usize) -> Vec<usize> {
    let lo = ((from * n as f32).round() as usize).max(1) - 1;
    let hi = ((to * n as f32).round() as usize).clamp(lo + 1, n) - 1;
    (lo..=hi).step_by(stride.max(1)).collect()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let num = |name: &str, d: f32| flag(name).and_then(|v| v.parse().ok()).unwrap_or(d);
    let models: Vec<String> = flag("--models").unwrap_or("qwen06,smol360,smol135,ds15".into()).split(',').map(String::from).collect();
    let stride = num("--stride", 2.0) as usize;
    let (from, to) = (num("--from", 0.05), num("--to", 0.6));
    let n_val = num("--val", 80.0) as usize;
    MIN_FREE.store(num("--min-free", 30.0) as u32, Ordering::Relaxed);
    check_memory("starting")?;
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let out: PathBuf = root.join("out/platos");

    let device = load::device(false)?;
    let dtype = if device.is_cpu() { DType::F32 } else { DType::BF16 };
    repl::set_sink(Some(Box::new(|_| {})));
    let facts = align::read_facts(root.join("data/facts"))?;
    let relations: Vec<String> = {
        let mut r: Vec<String> = facts.iter().map(|f| f.relation.clone()).collect();
        r.dedup();
        r
    };
    println!("{} facts, {} relations", facts.len(), relations.len());

    let known: Vec<Known> = models.iter().map(|m| prepare(m, &facts, &out, &device, dtype)).collect::<Result<_>>()?;

    // Recall per relation.
    print!("{:<18}", "recall");
    for k in &known {
        print!(" {:>8}", k.short);
    }
    println!();
    for rel in relations.iter().map(String::as_str).chain(["all"]) {
        print!("{rel:<18}");
        for k in &known {
            let idx: Vec<usize> = (0..facts.len()).filter(|&i| rel == "all" || facts[i].relation == rel).collect();
            let hits = idx.iter().filter(|&&i| k.ok[i]).count();
            print!(" {:>7.0}%", pct(hits, idx.len()));
        }
        println!();
    }
    if args.iter().any(|a| a == "--recall-only") {
        return Ok(());
    }

    let pairs: Vec<(usize, usize)> = match flag("--pairs").as_deref() {
        None | Some("all") => (0..known.len()).flat_map(|b| (0..known.len()).filter(move |&a| a != b).map(move |a| (a, b))).collect(),
        Some(list) => list
            .split(',')
            .filter_map(|p| p.split_once('>'))
            .map(|(a, b)| {
                let at = |s: &str| known.iter().position(|k| k.short == s).with_context(|| format!("{s} is not in --models"));
                Ok((at(a)?, at(b)?))
            })
            .collect::<Result<_>>()?,
    };

    // Earlier runs' pairs are kept; a pair run again replaces its old entry.
    let results_path = out.join("results.json");
    let mut results: Vec<serde_json::Value> = std::fs::read_to_string(&results_path)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default();
    let mut loaded: Option<(usize, Arc<Model>, Tok, Vec<u32>, Vec<Option<Encoded>>)> = None;
    println!(
        "\n{:<17} {:>5} {:>7} {:>7} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6}",
        "A > B", "test", "ℓA", "ℓB", "rot", "self", "keep", "span", "print", "lsq", "rand", "shuf", "mean", "none"
    );
    for (ai, bi) in pairs {
        let (a, b) = (&known[ai], &known[bi]);
        if loaded.as_ref().is_none_or(|l| l.0 != bi) {
            let (model, tok, eos) = open(&repo(&b.short), &device, dtype)?;
            let enc = facts.iter().map(|f| align::encode(&tok, f)).collect::<Result<Vec<_>>>()?;
            loaded = Some((bi, model, tok, eos, enc));
        }
        let (_, model, tok, eos, enc) = loaded.as_ref().unwrap();
        let rec = Recipient { model, tok, eos, enc };
        let t0 = Instant::now();

        let common: Vec<usize> = (0..facts.len()).filter(|&i| a.ok[i] && b.ok[i]).collect();
        let part = |s: Split| common.iter().copied().filter(|&i| align::split_of(&facts[i].subject) == s).collect::<Vec<_>>();
        let (train, val, test) = (part(Split::Train), part(Split::Val), part(Split::Test));
        ensure!(train.len() > 10, "{} > {}: only {} training facts", a.short, b.short, train.len());
        let val_swaps = thin(&swaps(&facts, &val), n_val);
        let test_swaps = swaps(&facts, &test);
        let cols = |k: &Known, l: usize, idx: &[usize]| align::stack(&idx.iter().map(|&i| k.keys[l][i].as_slice()).collect::<Vec<_>>());

        // Layer search on validation swaps.
        let (grid_a, grid_b) = (layer_grid(a.n_layers, from, to, stride), layer_grid(b.n_layers, from, to, stride));
        let mut grid = vec![vec![0usize; grid_a.len()]; grid_b.len()];
        let mut self_val = vec![0usize; grid_b.len()];
        let mut best = (0usize, grid_a[0], grid_b[0]);
        for (jb, &lb) in grid_b.iter().enumerate() {
            let zb = cols(b, lb, &train);
            self_val[jb] = rec.transfer(&facts, &val_swaps, lb, |y| Some(b.keys[lb][y].clone()))?;
            for (ja, &la) in grid_a.iter().enumerate() {
                let map = align::procrustes(&cols(a, la, &train), &zb, Scale::Spread, Fill::Full);
                let hits = rec.transfer(&facts, &val_swaps, lb, |y| Some(map.apply(&a.keys[la][y])))?;
                grid[jb][ja] = hits;
                if hits > best.0 {
                    best = (hits, la, lb);
                }
            }
        }
        let (_, la, lb) = best;

        // Test at the chosen blocks.
        let (za, zb) = (cols(a, la, &train), cols(b, lb, &train));
        let fit = |scale, fill| align::procrustes(&za, &zb, scale, fill);
        let rot = fit(Scale::Spread, Fill::Full);
        let span = fit(Scale::Spread, Fill::Span);
        let printed = fit(Scale::AsPrinted, Fill::Full);
        let lsq = fit(Scale::LeastSquares, Fill::Full);
        let random = align::with_rotation(&za, &zb, align::haar(zb.nrows(), za.nrows(), 7), Scale::Spread);
        let perm = align::permutation(train.len(), 7);
        let shuffled_a = DMatrix::from_fn(za.nrows(), za.ncols(), |i, j| za[(i, perm[j])]);
        let shuffled = align::procrustes(&shuffled_a, &zb, Scale::Spread, Fill::Full);
        let mean: Vec<f32> = rot.mu_b.iter().map(|&x| x as f32).collect();
        let donor = a.keys[la].as_slice();
        let n = test_swaps.len();
        let row: Vec<(&str, usize)> = vec![
            ("rotation", rec.transfer(&facts, &test_swaps, lb, via(&rot, donor))?),
            ("self", rec.transfer(&facts, &test_swaps, lb, |y| Some(b.keys[lb][y].clone()))?),
            ("span", rec.transfer(&facts, &test_swaps, lb, via(&span, donor))?),
            ("as_printed", rec.transfer(&facts, &test_swaps, lb, via(&printed, donor))?),
            ("least_squares", rec.transfer(&facts, &test_swaps, lb, via(&lsq, donor))?),
            ("random", rec.transfer(&facts, &test_swaps, lb, via(&random, donor))?),
            ("shuffled", rec.transfer(&facts, &test_swaps, lb, via(&shuffled, donor))?),
            ("mean", rec.transfer(&facts, &test_swaps, lb, |_| Some(mean.clone()))?),
            ("none", rec.transfer(&facts, &test_swaps, lb, |_| None)?),
        ];
        let get = |k: &str| row.iter().find(|r| r.0 == k).unwrap().1;
        let depth = |l: usize, n: usize| format!("{}/{}", l + 1, n);
        println!(
            "{:<17} {:>5} {:>7} {:>7} {:>5.0}% {:>5.0}% {:>5.0}% {:>5.0}% {:>5.0}% {:>5.0}% {:>5.1}% {:>5.1}% {:>5.1}% {:>5.1}%   ({} train, {:.0}s)",
            format!("{} > {}", a.short, b.short),
            n,
            depth(la, a.n_layers),
            depth(lb, b.n_layers),
            pct(get("rotation"), n),
            pct(get("self"), n),
            100.0 * get("rotation") as f64 / get("self").max(1) as f64,
            pct(get("span"), n),
            pct(get("as_printed"), n),
            pct(get("least_squares"), n),
            pct(get("random"), n),
            pct(get("shuffled"), n),
            pct(get("mean"), n),
            pct(get("none"), n),
            train.len(),
            t0.elapsed().as_secs_f32(),
        );
        results.retain(|r| !(r["donor"] == a.short.as_str() && r["recipient"] == b.short.as_str()));
        results.push(json!({
            "donor": a.short, "recipient": b.short,
            "train": train.len(), "val_swaps": val_swaps.len(), "test_swaps": n,
            "donor_block": la, "recipient_block": lb,
            "donor_layers": a.n_layers, "recipient_layers": b.n_layers,
            "test_hits": row.iter().map(|(k, v)| (k.to_string(), json!(v))).collect::<serde_json::Map<_, _>>(),
            "grid_donor_blocks": grid_a, "grid_recipient_blocks": grid_b,
            "val_hits": grid, "self_val_hits": self_val,
        }));
        std::fs::create_dir_all(&out)?;
        std::fs::write(&results_path, serde_json::to_string_pretty(&results)?)?;
    }
    Ok(())
}
