//! Plato's Key through one canonical key space instead of a rotation per pair.
//!
//! Fits [`model_exper::canonical`] (generalized Procrustes, one orthogonal map per
//! model) on the training facts each model recalls, at one block per model, and saves
//! it to out/platos/canonical/<dim>/ (a later run with the same models and blocks
//! loads it instead, unless `--refit`). Then, for every ordered pair, runs the test swaps
//! of platos_key through A → canonical → B and compares them with the direct pairwise
//! rotation (at the pair's own blocks from results.json, and refitted at the canonical
//! blocks), with ridge (from more.json, if platos_more has run) and with the
//! self-swap.
//!
//! Each model's block is the median of the blocks platos_key chose for it, as donor
//! and as recipient, unless `--blocks qwen06=7,smol360=9` says otherwise.
//!
//! cargo run --release --features accelerate --example platos_canonical -- [--models qwen06,smol360,smol135,ds15]
//!     [--dims 256] [--blocks name=block,...] [--fit-only] [--refit] [--min-free 30]

#[path = "platos/shared.rs"]
mod shared;

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::time::Instant;

use anyhow::{Context, Result};
use candle_core::DType;
use model_exper::align::{self, Fill, Scale, Split};
use model_exper::canonical::{self, Canonical};
use model_exper::{load, repl};
use serde_json::{Value, json};
use shared::*;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let num = |name: &str, d: f32| flag(name).and_then(|v| v.parse().ok()).unwrap_or(d);
    let models: Vec<String> = flag("--models").unwrap_or("qwen06,smol360,smol135,ds15".into()).split(',').map(String::from).collect();
    let dims: Vec<usize> = flag("--dims").unwrap_or("256".into()).split(',').map(|d| d.parse()).collect::<Result<_, _>>()?;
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
    let more: Value = std::fs::read_to_string(out.join("more.json")).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(json!({}));
    let pair = |a: &str, b: &str| results.iter().find(|r| r["donor"] == a && r["recipient"] == b);

    // One block per model.
    let overrides: Vec<(String, usize)> = flag("--blocks")
        .map(|s| s.split(',').filter_map(|kv| kv.split_once('=').and_then(|(k, v)| Some((k.to_string(), v.parse().ok()?)))).collect())
        .unwrap_or_default();
    let blocks: Vec<usize> = known
        .iter()
        .map(|k| {
            if let Some((_, b)) = overrides.iter().find(|(n, _)| *n == k.short) {
                return Ok(*b);
            }
            let mut seen: Vec<usize> = results
                .iter()
                .filter(|r| models.contains(&r["donor"].as_str().unwrap_or_default().to_string()) && models.contains(&r["recipient"].as_str().unwrap_or_default().to_string()))
                .flat_map(|r| {
                    let mut v = Vec::new();
                    if r["donor"] == k.short.as_str() {
                        v.push(r["donor_block"].as_u64().unwrap_or(0) as usize);
                    }
                    if r["recipient"] == k.short.as_str() {
                        v.push(r["recipient_block"].as_u64().unwrap_or(0) as usize);
                    }
                    v
                })
                .collect();
            seen.sort();
            seen.get((seen.len().max(1) - 1) / 2).copied().with_context(|| format!("no platos_key results for {}; pass --blocks", k.short))
        })
        .collect::<Result<_>>()?;
    for (k, b) in known.iter().zip(&blocks) {
        println!("{:<8} block {}/{}", k.short, b + 1, k.n_layers);
    }

    // Fit, on training facts each model recalls.
    let names: Vec<String> = known.iter().map(|k| k.short.clone()).collect();
    let keys: Vec<_> = known.iter().zip(&blocks).map(|(k, &b)| align::stack(&k.keys[b].iter().map(Vec::as_slice).collect::<Vec<_>>())).collect();
    let has: Vec<Vec<bool>> = known
        .iter()
        .map(|k| (0..facts.len()).map(|j| k.ok[j] && align::split_of(&facts[j].subject) == Split::Train).collect())
        .collect();
    let mut spaces: Vec<Canonical> = Vec::new();
    for &dim in &dims {
        let t0 = Instant::now();
        let dir = out.join("canonical").join(dim.to_string());
        // Reuse a saved fit for the same models and blocks unless --refit.
        let saved = Canonical::load(&dir).ok().filter(|c| {
            !args.iter().any(|a| a == "--refit")
                && c.views.len() == names.len()
                && c.views.iter().zip(names.iter().zip(&blocks)).all(|(v, (n, &b))| v.name == *n && v.block == b)
        });
        let mut c = match saved {
            Some(c) => c,
            None => canonical::fit(&names, &blocks, &keys, &has, dim, 500)?,
        };
        // The repo ids let the playground find the view for the model it runs.
        for v in &mut c.views {
            v.repo = repo(&v.name);
        }
        println!(
            "canonical dim {dim}: residual {:.3} after {} rounds ({:.1}s); facts per model {:?}",
            c.residual,
            c.iterations,
            t0.elapsed().as_secs_f32(),
            c.views.iter().map(|v| v.facts).collect::<Vec<_>>()
        );
        c.save(&dir)?;
        spaces.push(c);
    }

    if args.iter().any(|a| a == "--fit-only") {
        return Ok(());
    }

    // Every ordered pair, one recipient model loaded at a time.
    let mut rows = Vec::new();
    println!(
        "\n{:<17} {:>5} {:>7} {:>7} {:>6} {:>9} {:>6} {:>6} {:>6}   {}",
        "A > B", "test", "ℓA", "ℓB", "self", "direct*", "direct", "ridge", "ridgeS",
        dims.iter().map(|d| format!("canon{d}")).collect::<Vec<_>>().join(" ")
    );
    for (bi, b) in known.iter().enumerate() {
        let (model, tok, eos) = open(&repo(&b.short), &device, dtype)?;
        let enc = facts.iter().map(|f| align::encode(&tok, f)).collect::<Result<Vec<_>>>()?;
        let rec = Recipient { model: &model, tok: &tok, eos: &eos, enc: &enc };
        let lb = blocks[bi];
        for (ai, a) in known.iter().enumerate().filter(|&(ai, _)| ai != bi) {
            let t0 = Instant::now();
            let la = blocks[ai];
            let common = |s: Split| (0..facts.len()).filter(|&i| a.ok[i] && b.ok[i] && align::split_of(&facts[i].subject) == s).collect::<Vec<_>>();
            let (train, test) = (common(Split::Train), common(Split::Test));
            let test_swaps = swaps(&facts, &test);
            let n = test_swaps.len();
            let cols = |k: &Known, l: usize| align::stack(&train.iter().map(|&i| k.keys[l][i].as_slice()).collect::<Vec<_>>());
            let direct = align::procrustes(&cols(a, la), &cols(b, lb), Scale::Spread, Fill::Full);
            let donor = a.keys[la].as_slice();
            let self_hits = rec.transfer(&facts, &test_swaps, lb, |y| Some(b.keys[lb][y].clone()))?;
            let direct_hits = rec.transfer(&facts, &test_swaps, lb, via(&direct, donor))?;
            let mut canon_hits = Vec::new();
            for c in &spaces {
                let m = c.map(&a.short, &b.short)?;
                canon_hits.push(rec.transfer(&facts, &test_swaps, lb, via(&m, donor))?);
            }
            // The pair's own platos_key result (blocks picked on validation for this pair).
            let own = pair(&a.short, &b.short);
            let own_n = own.and_then(|r| r["test_swaps"].as_u64()).unwrap_or(0) as usize;
            let own_hits = own.and_then(|r| r["test_hits"]["rotation"].as_u64()).map(|h| h as usize);
            let key = format!("{}>{}", a.short, b.short);
            let ridge = |label: &str| more[&key][label]["test_hits"].as_u64().map(|h| h as usize);
            let show = |h: Option<usize>, n: usize| h.map_or("-".to_string(), |h| format!("{:.0}%", pct(h, n)));
            println!(
                "{:<17} {:>5} {:>7} {:>7} {:>6} {:>9} {:>6} {:>6} {:>6}   {}   ({:.0}s)",
                format!("{} > {}", a.short, b.short),
                n,
                format!("{}/{}", la + 1, a.n_layers),
                format!("{}/{}", lb + 1, b.n_layers),
                show(Some(self_hits), n),
                show(own_hits, own_n),
                show(Some(direct_hits), n),
                show(ridge("ridge"), own_n),
                show(ridge("ridge_rescaled"), own_n),
                canon_hits.iter().map(|&h| format!("{:>7.0}%", pct(h, n))).collect::<Vec<_>>().join(" "),
                t0.elapsed().as_secs_f32()
            );
            rows.push(json!({
                "donor": a.short, "recipient": b.short, "donor_block": la, "recipient_block": lb,
                "train": train.len(), "test_swaps": n, "self": self_hits, "direct": direct_hits,
                "canonical": dims.iter().zip(&canon_hits).map(|(d, h)| (d.to_string(), json!(h))).collect::<serde_json::Map<_, _>>(),
                "direct_own_blocks": own_hits, "direct_own_blocks_swaps": own_n,
                "ridge_own_blocks": ridge("ridge"), "ridge_rescaled_own_blocks": ridge("ridge_rescaled"),
            }));
            std::fs::write(
                out.join("canonical").join("results.json"),
                serde_json::to_string_pretty(&json!({
                    "models": names, "blocks": blocks, "dims": dims,
                    "fits": spaces.iter().map(|c| json!({"dim": c.dim, "residual": c.residual, "iterations": c.iterations,
                        "facts": c.views.iter().map(|v| v.facts).collect::<Vec<_>>()})).collect::<Vec<_>>(),
                    "pairs": rows,
                }))?,
            )?;
        }
    }
    println!("\n*direct at the pair's own blocks (platos_key, picked on validation); ridge and ridgeS are at those blocks too.");
    Ok(())
}
