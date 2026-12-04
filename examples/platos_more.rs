//! Plato's Key, the follow-ups: the parts of the post that platos_key does not run.
//! Every pair reuses the blocks platos_key chose (out/platos/results.json) and each
//! model's cached recall and keys, so only the recipient's swaps run here.
//!
//! - compress: fit the rotation in each model's top-k principal components of its
//!   training keys (k = 16 … 256), the recipient's other components at their mean.
//! - ridge: ridge regression A → B instead of a rotation, as fitted (it shrinks) and
//!   rescaled to B's spread; the penalty is picked on validation swaps.
//! - chain: A → M → C by composing the A → M and M → C maps, against the direct A → C
//!   map, on A → C's test swaps. M never runs.
//! - dark: facts B gets wrong that A gets right. Is the fact still in B (a "dark
//!   memory": right with three in-context examples, or its answer ranked first among
//!   up to 50 answers of the relation), and does A's rotated key bring it out?
//!
//! cargo run --release --features accelerate --example platos_more -- [--models qwen06,smol360,smol135]
//!     [--parts compress,ridge,chain,dark] [--val 80] [--min-free 30]

#[path = "platos/shared.rs"]
mod shared;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::time::Instant;

use anyhow::{Context, Result};
use candle_core::DType;
use model_exper::align::{self, Encoded, Fact, Fill, Map, Scale, Split, Swap};
use model_exper::{Hook, Model, Tok, load, repl};
use nalgebra::DMatrix;
use serde_json::{Value, json};
use shared::*;

const KS: [usize; 5] = [16, 32, 64, 128, 256];
const ALPHAS: [f64; 5] = [0.001, 0.01, 0.1, 1.0, 10.0];
const SHOTS: usize = 3;
const CANDIDATES: usize = 50;

/// Is a fact B misses still in B? From the cache in out/platos/<repo>/dark.json.
#[derive(Clone, Debug)]
struct Probe {
    few_shot: bool,
    few_shot_text: String,
    /// 1 = B's likeliest answer among the relation's candidates.
    rank: usize,
    candidates: usize,
}

impl Probe {
    fn dark(&self) -> bool {
        self.few_shot || self.rank == 1
    }
}

/// The facts B misses outside the training split, probed: three in-context examples
/// (training facts of the same relation that B recalls), and the rank of the canonical
/// answer by log-probability among up to 50 canonical answers of the relation.
fn probe(facts: &[Fact], b: &Known, model: &Model, tok: &Tok, eos: &[u32], enc: &[Option<Encoded>], out: &Path) -> Result<HashMap<usize, Probe>> {
    let path = out.join(repo(&b.short).replace('/', "__")).join("dark.json");
    if let Ok(text) = std::fs::read_to_string(&path) {
        let v: Value = serde_json::from_str(&text)?;
        if v["digest"] == digest(facts) {
            let mut m = HashMap::new();
            for r in v["facts"].as_array().context("facts")? {
                let p = Probe {
                    few_shot: r["few_shot"] == true,
                    few_shot_text: r["few_shot_text"].as_str().unwrap_or_default().into(),
                    rank: r["rank"].as_u64().context("rank")? as usize,
                    candidates: r["candidates"].as_u64().context("candidates")? as usize,
                };
                m.insert(r["fact"].as_u64().context("fact")? as usize, p);
            }
            return Ok(m);
        }
    }
    let t0 = Instant::now();
    let misses: Vec<usize> = (0..facts.len())
        .filter(|&i| !b.ok[i] && enc[i].is_some() && align::split_of(&facts[i].subject) != Split::Train)
        .collect();
    let mut m = HashMap::new();
    let mut rows = Vec::new();
    for (n, &y) in misses.iter().enumerate() {
        if n % 25 == 0 {
            check_memory("probing misses")?;
        }
        let f = &facts[y];
        let same = |i: usize| facts[i].relation == f.relation && i != y && f.differs(&facts[i]);
        // Few-shot.
        let shots: Vec<usize> = (0..facts.len())
            .filter(|&i| same(i) && b.ok[i] && align::split_of(&facts[i].subject) == Split::Train)
            .take(SHOTS)
            .collect();
        let mut text = String::new();
        for &s in &shots {
            text.push_str(&format!("{} {}.\n", facts[s].prompt, facts[s].answers[0]));
        }
        text.push_str(&f.prompt);
        let ids = tok.encode(&text, true)?;
        let (fs_text, few_shot) = align::answer(model, tok, &ids, &f.answers, &mut [], eos)?;
        // Rank among the relation's canonical answers.
        let conts = candidates(facts, y, tok)?;
        let rank = rank_on(model, &enc[y].as_ref().unwrap().ids, &conts, &mut [])?;
        let p = Probe { few_shot, few_shot_text: fs_text, rank, candidates: conts.len() };
        rows.push(json!({"fact": y, "relation": f.relation, "subject": f.subject, "few_shot": p.few_shot,
            "few_shot_text": p.few_shot_text, "rank": p.rank, "candidates": p.candidates}));
        m.insert(y, p);
    }
    eprintln!("{}: probed {} misses in {:.0}s", b.short, misses.len(), t0.elapsed().as_secs_f32());
    std::fs::write(&path, serde_json::to_string_pretty(&json!({"digest": digest(facts), "facts": rows}))?)?;
    Ok(m)
}

/// Token ids of y's canonical answer (first) and up to 49 other canonical answers of
/// its relation, each with a leading space.
fn candidates(facts: &[Fact], y: usize, tok: &Tok) -> Result<Vec<Vec<u32>>> {
    let f = &facts[y];
    let mut cands: Vec<&str> = vec![&f.answers[0]];
    for i in (0..facts.len()).filter(|&i| facts[i].relation == f.relation && i != y && f.differs(&facts[i])) {
        let a = facts[i].answers[0].as_str();
        if cands.len() < CANDIDATES && !cands.iter().any(|c| c.eq_ignore_ascii_case(a)) {
            cands.push(a);
        }
    }
    cands.iter().map(|c| tok.encode(&format!(" {c}"), false)).collect()
}

/// Rank of the first candidate by log-probability after `ids` (1 = likeliest).
fn rank_on(model: &Model, ids: &[u32], conts: &[Vec<u32>], hooks: &mut [&mut dyn Hook]) -> Result<usize> {
    let lp = align::continuation_logprobs(model, ids, conts, hooks)?;
    Ok(1 + lp[1..].iter().filter(|&&x| x > lp[0]).count())
}

/// How many (x, y) put y's answer first among its candidates, on x's prompt with y's
/// key (from `key`) swapped in at block `layer`.
fn ranked_first(
    rec: &Recipient,
    facts: &[Fact],
    pairs: &[(usize, usize)],
    layer: usize,
    key: impl Fn(usize) -> Vec<f32>,
) -> Result<usize> {
    let mut hits = 0;
    for (i, &(x, y)) in pairs.iter().enumerate() {
        if i % 25 == 0 {
            check_memory("ranking answers")?;
        }
        let e = rec.enc[x].as_ref().context("no encoding")?;
        let mut sw = Swap::new(rec.model, layer, e.at, &key(y))?;
        hits += (rank_on(rec.model, &e.ids, &candidates(facts, y, rec.tok)?, &mut [&mut sw as &mut dyn Hook])? == 1) as usize;
    }
    Ok(hits)
}

/// The blocks platos_key chose for A > B.
fn blocks(results: &[Value], a: &str, b: &str) -> Option<(usize, usize)> {
    let r = results.iter().find(|r| r["donor"] == a && r["recipient"] == b)?;
    Some((r["donor_block"].as_u64()? as usize, r["recipient_block"].as_u64()? as usize))
}

/// Facts both recall, by split.
fn common(facts: &[Fact], a: &Known, b: &Known, s: Split) -> Vec<usize> {
    (0..facts.len()).filter(|&i| a.ok[i] && b.ok[i] && align::split_of(&facts[i].subject) == s).collect()
}

fn cols(k: &Known, l: usize, idx: &[usize]) -> DMatrix<f64> {
    align::stack(&idx.iter().map(|&i| k.keys[l][i].as_slice()).collect::<Vec<_>>())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let num = |name: &str, d: f32| flag(name).and_then(|v| v.parse().ok()).unwrap_or(d);
    let models: Vec<String> = flag("--models").unwrap_or("qwen06,smol360,smol135".into()).split(',').map(String::from).collect();
    let parts: Vec<String> = flag("--parts").unwrap_or("compress,ridge,chain,dark".into()).split(',').map(String::from).collect();
    let part = |p: &str| parts.iter().any(|x| x == p);
    let n_val = num("--val", 80.0) as usize;
    MIN_FREE.store(num("--min-free", 30.0) as u32, Ordering::Relaxed);
    check_memory("starting")?;
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let out: PathBuf = root.join("out/platos");

    let device = load::device(false)?;
    let dtype = if device.is_cpu() { DType::F32 } else { DType::BF16 };
    repl::set_sink(Some(Box::new(|_| {})));
    let facts = align::read_facts(root.join("data/facts"))?;
    let known: Vec<Known> = models.iter().map(|m| prepare(m, &facts, &out, &device, dtype)).collect::<Result<_>>()?;
    let results: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(out.join("results.json")).context("run platos_key first")?)?;

    let more_path = out.join("more.json");
    let mut more: serde_json::Map<String, Value> = std::fs::read_to_string(&more_path)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default();

    for (bi, b) in known.iter().enumerate() {
        let donors: Vec<(usize, usize, usize)> = known
            .iter()
            .enumerate()
            .filter(|&(ai, _)| ai != bi)
            .filter_map(|(ai, a)| blocks(&results, &a.short, &b.short).map(|(la, lb)| (ai, la, lb)))
            .collect();
        if donors.is_empty() {
            continue;
        }
        let (model, tok, eos) = open(&repo(&b.short), &device, dtype)?;
        let enc = facts.iter().map(|f| align::encode(&tok, f)).collect::<Result<Vec<_>>>()?;
        let rec = Recipient { model: &model, tok: &tok, eos: &eos, enc: &enc };
        let probes = if part("dark") { Some(probe(&facts, b, &model, &tok, &eos, &enc, &out)?) } else { None };

        for &(ai, la, lb) in &donors {
            let a = &known[ai];
            let name = format!("{} > {}", a.short, b.short);
            let t0 = Instant::now();
            let train = common(&facts, a, b, Split::Train);
            let val_swaps = thin(&swaps(&facts, &common(&facts, a, b, Split::Val)), n_val);
            let test_swaps = swaps(&facts, &common(&facts, a, b, Split::Test));
            let n = test_swaps.len();
            let (za, zb) = (cols(a, la, &train), cols(b, lb, &train));
            let rot = align::procrustes(&za, &zb, Scale::Spread, Fill::Full);
            let donor = a.keys[la].as_slice();
            let test = |m: &Map| rec.transfer(&facts, &test_swaps, lb, via(m, donor));
            let rot_hits = test(&rot)?;
            let self_hits = rec.transfer(&facts, &test_swaps, lb, |y| Some(b.keys[lb][y].clone()))?;
            println!("\n{name}: ℓ {}/{} > {}/{}, {} train, {n} test swaps: rotation {:.0}%, self-swap {:.0}%",
                la + 1, a.n_layers, lb + 1, b.n_layers, train.len(), pct(rot_hits, n), pct(self_hits, n));
            let mut entry = json!({"donor": a.short, "recipient": b.short, "donor_block": la, "recipient_block": lb,
                "train": train.len(), "test_swaps": n, "rotation": rot_hits, "self": self_hits});

            if part("compress") {
                let mut row = serde_json::Map::new();
                print!("  top-k:");
                for k in KS.iter().copied().filter(|&k| k < train.len()) {
                    let h = test(&align::procrustes_top(&za, &zb, k))?;
                    print!("  k={k} {:.0}% ({:.0}% of rotation)", pct(h, n), 100.0 * h as f64 / rot_hits.max(1) as f64);
                    row.insert(k.to_string(), json!(h));
                }
                println!();
                entry["compress"] = Value::Object(row);
            }

            if part("ridge") {
                for rescale in [false, true] {
                    let mut best = (0usize, ALPHAS[0]);
                    let mut val = Vec::new();
                    for &alpha in &ALPHAS {
                        let m = align::ridge(&za, &zb, alpha, rescale);
                        let h = rec.transfer(&facts, &val_swaps, lb, via(&m, donor))?;
                        val.push(h);
                        if h > best.0 {
                            best = (h, alpha);
                        }
                    }
                    let m = align::ridge(&za, &zb, best.1, rescale);
                    let h = test(&m)?;
                    let label = if rescale { "ridge_rescaled" } else { "ridge" };
                    println!("  {label}: α={} (val {:?} of {}) → {:.0}% (rotation {:.0}%), s={:.2}",
                        best.1, val, val_swaps.len(), pct(h, n), pct(rot_hits, n), m.s);
                    entry[label] = json!({"alpha": best.1, "val_hits": val, "val_swaps": val_swaps.len(), "test_hits": h, "s": m.s});
                }
            }

            if part("chain") {
                let mut chains = Vec::new();
                for (mi, mid) in known.iter().enumerate().filter(|&(mi, _)| mi != ai && mi != bi) {
                    // M's block is the one it donates from in M > B.
                    let Some((lm, _)) = blocks(&results, &mid.short, &b.short) else { continue };
                    let am_train = common(&facts, a, mid, Split::Train);
                    let mb_train = common(&facts, mid, b, Split::Train);
                    let am = align::procrustes(&cols(a, la, &am_train), &cols(mid, lm, &am_train), Scale::Spread, Fill::Full);
                    let mb = align::procrustes(&cols(mid, lm, &mb_train), &cols(b, lb, &mb_train), Scale::Spread, Fill::Full);
                    let h = test(&am.then(&mb))?;
                    println!("  chain via {} (ℓ {}/{}): {:.0}% = {:.0}% of direct",
                        mid.short, lm + 1, mid.n_layers, pct(h, n), 100.0 * h as f64 / rot_hits.max(1) as f64);
                    chains.push(json!({"via": known[mi].short, "via_block": lm, "test_hits": h,
                        "train_am": am_train.len(), "train_mb": mb_train.len()}));
                }
                entry["chain"] = json!(chains);
            }

            if let Some(probes) = &probes {
                // y: a fact A recalls and B misses (outside training). x: the next fact of
                // the same relation that B can encode, with a different answer.
                let misses: Vec<usize> = {
                    let mut v: Vec<usize> = probes.keys().copied().filter(|&y| a.ok[y]).collect();
                    v.sort();
                    v
                };
                let pairs: Vec<(usize, usize)> = misses
                    .iter()
                    .filter_map(|&y| {
                        let rel: Vec<usize> = (0..facts.len()).filter(|&i| facts[i].relation == facts[y].relation).collect();
                        let k = rel.iter().position(|&i| i == y)?;
                        (1..rel.len()).map(|j| rel[(k + j) % rel.len()]).find(|&x| enc[x].is_some() && facts[x].differs(&facts[y])).map(|x| (x, y))
                    })
                    .collect();
                let dark: Vec<(usize, usize)> = pairs.iter().copied().filter(|p| probes[&p.1].dark()).collect();
                let light: Vec<(usize, usize)> = pairs.iter().copied().filter(|p| !probes[&p.1].dark()).collect();
                let own = |v: &[(usize, usize)]| v.iter().map(|&(_, y)| (y, y)).collect::<Vec<_>>();
                let random = align::with_rotation(&za, &zb, align::haar(zb.nrows(), za.nrows(), 7), Scale::Spread);
                let perm = align::permutation(train.len(), 7);
                let shuffled_a = DMatrix::from_fn(za.nrows(), za.ncols(), |i, j| za[(i, perm[j])]);
                let shuffled = align::procrustes(&shuffled_a, &zb, Scale::Spread, Fill::Full);
                let mean: Vec<f32> = rot.mu_b.iter().map(|&x| x as f32).collect();
                let few = pairs.iter().filter(|p| probes[&p.1].few_shot).count();
                let top = pairs.iter().filter(|p| probes[&p.1].rank == 1).count();
                println!("  dark: {} facts A recalls and B misses; dark {} ({} few-shot, {} ranked first)", pairs.len(), dark.len(), few, top);
                let mut row = serde_json::Map::new();
                for (label, set) in [("dark", &dark), ("not_dark", &light)] {
                    let m = set.len();
                    let r = [
                        ("rotation", rec.transfer(&facts, set, lb, via(&rot, donor))?),
                        ("rotation_own_prompt", rec.transfer(&facts, &own(set), lb, via(&rot, donor))?),
                        ("self", rec.transfer(&facts, set, lb, |y| Some(b.keys[lb][y].clone()))?),
                        ("random", rec.transfer(&facts, set, lb, via(&random, donor))?),
                        ("shuffled", rec.transfer(&facts, set, lb, via(&shuffled, donor))?),
                        ("mean", rec.transfer(&facts, set, lb, |_| Some(mean.clone()))?),
                        ("none", rec.transfer(&facts, set, lb, |_| None)?),
                    ];
                    // The same, judged by rank instead of the greedy reply (blind to format:
                    // " the city of Amman" fails the reply check but can rank Amman first).
                    let rk = [
                        ("rank_none_own_prompt", set.iter().filter(|p| probes[&p.1].rank == 1).count()),
                        ("rank_rotation", ranked_first(&rec, &facts, set, lb, |y| rot.apply(&donor[y]))?),
                        ("rank_rotation_own_prompt", ranked_first(&rec, &facts, &own(set), lb, |y| rot.apply(&donor[y]))?),
                        ("rank_self", ranked_first(&rec, &facts, set, lb, |y| b.keys[lb][y].clone())?),
                        ("rank_random", ranked_first(&rec, &facts, set, lb, |y| random.apply(&donor[y]))?),
                    ];
                    print!("    {label:<9} n={m:<3}");
                    for (k, h) in r.iter().chain(&rk) {
                        print!("  {k} {h} ({:.0}%)", pct(*h, m));
                    }
                    println!();
                    let mut o: serde_json::Map<String, Value> = r.iter().chain(&rk).map(|(k, h)| (k.to_string(), json!(h))).collect();
                    o.insert("n".into(), json!(m));
                    row.insert(label.into(), Value::Object(o));
                }
                row.insert("few_shot".into(), json!(few));
                row.insert("ranked_first".into(), json!(top));
                entry["dark"] = Value::Object(row);
            }
            println!("  ({:.0}s)", t0.elapsed().as_secs_f32());
            // Parts not run this time keep their earlier results.
            let key = format!("{}>{}", a.short, b.short);
            let mut merged = more.get(&key).cloned().unwrap_or_else(|| json!({}));
            for (k, v) in entry.as_object().unwrap() {
                merged[k] = v.clone();
            }
            more.insert(key, merged);
            std::fs::write(&more_path, serde_json::to_string_pretty(&more)?)?;
        }
    }
    Ok(())
}
