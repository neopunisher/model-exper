//! Shared by the Plato's Key examples (platos_key, platos_more): the model list, each
//! model's cached recall and keys, swap lists, and the memory guard.

#![allow(dead_code)]

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use candle_core::{DType, Device, Tensor};
use model_exper::align::{self, Encoded, Fact, KeyCapture, Map, Swap};
use model_exper::{Hook, Model, Tok, load, repl};
use serde_json::json;

pub fn repo(short: &str) -> String {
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

pub fn digest(facts: &[Fact]) -> String {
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
pub struct Known {
    pub short: String,
    pub n_layers: usize,
    pub ok: Vec<bool>,
    pub keys: Vec<Vec<Vec<f32>>>,
}

/// Least share of memory that must stay free (`--min-free`, percent).
pub static MIN_FREE: AtomicU32 = AtomicU32::new(30);

/// macOS's estimate of free memory in percent (`memory_pressure`); None elsewhere.
pub fn free_percent() -> Option<u32> {
    let out = std::process::Command::new("memory_pressure").output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().find(|l| l.contains("free percentage"))?;
    line.rsplit(':').next()?.trim().trim_end_matches('%').parse().ok()
}

/// Stop, rather than push the machine into swap, when free memory runs low (another
/// process may be holding most of it).
pub fn check_memory(what: &str) -> Result<()> {
    let min = MIN_FREE.load(Ordering::Relaxed);
    if let Some(p) = free_percent() {
        ensure!(p >= min, "only {p}% of memory is free (--min-free {min}) before {what}: stopping");
    }
    Ok(())
}

pub fn open(repo: &str, device: &Device, dtype: DType) -> Result<(Arc<Model>, Tok, Vec<u32>)> {
    check_memory(&format!("loading {repo}"))?;
    let dir = load::fetch(repo, "main")?;
    let (s, tok) = repl::open_model(&dir, device, dtype)?;
    Ok((s.model().clone(), tok, s.eos.clone()))
}

/// Recall and keys for every fact, from the cache if it matches these facts.
pub fn prepare(short: &str, facts: &[Fact], out: &Path, device: &Device, dtype: DType) -> Result<Known> {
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
pub fn swaps(facts: &[Fact], idx: &[usize]) -> Vec<(usize, usize)> {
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
pub fn thin<T: Clone>(v: &[T], n: usize) -> Vec<T> {
    if v.len() <= n {
        return v.to_vec();
    }
    (0..n).map(|i| v[i * v.len() / n].clone()).collect()
}

pub struct Recipient<'a> {
    pub model: &'a Model,
    pub tok: &'a Tok,
    pub eos: &'a [u32],
    pub enc: &'a [Option<Encoded>],
}

impl Recipient<'_> {
    /// Hits out of `swaps` when x's key at block `layer` is replaced by `key(y)`
    /// (`None`: no swap).
    pub fn transfer(&self, facts: &[Fact], swaps: &[(usize, usize)], layer: usize, key: impl Fn(usize) -> Option<Vec<f32>>) -> Result<usize> {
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
pub fn via<'a>(map: &'a Map, keys: &'a [Vec<f32>]) -> impl Fn(usize) -> Option<Vec<f32>> + 'a {
    move |y| Some(map.apply(&keys[y]))
}

pub fn pct(h: usize, n: usize) -> f64 {
    if n == 0 { 0.0 } else { 100.0 * h as f64 / n as f64 }
}

pub fn layer_grid(n: usize, from: f32, to: f32, stride: usize) -> Vec<usize> {
    let lo = ((from * n as f32).round() as usize).max(1) - 1;
    let hi = ((to * n as f32).round() as usize).clamp(lo + 1, n) - 1;
    (lo..=hi).step_by(stride.max(1)).collect()
}
