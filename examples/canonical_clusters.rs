//! Clusters of the canonical key space, and what points drawn from them or moved
//! between them mean to each model. Drives the REPL's `:canon clusters | sample | point
//! | walk | nudge` (src/repl/explore.rs), one model at a time, the model reading its own
//! points (each carried in from the space):
//!
//! 1. The clusters (k-means, k 12) and what they hold.
//! 2. Samples: N points from each cluster's Gaussian, swapped into a prompt of the
//!    cluster's commonest relation. How often does the model name a known subject of
//!    that relation (not the prompt's own answer), and how often is that subject in the
//!    cluster sampled? Chance for the second is the cluster's share of the relation.
//! 3. Walks: from known subjects the model gets right, straight to another cluster's
//!    centre in 10 steps. Where does the answer first leave its starting class, and
//!    where does it first name a subject of the target cluster? Distances are in units
//!    of the starting cluster's spread (root-mean-square distance of its members from
//!    their mean).
//! 4. Noise: the same subjects moved a random direction by 0.5 to 3 spreads. How often
//!    does the answer leave its class?
//!
//! Results go to out/clusters/results.json.
//!
//! With `--agree`, instead: every model in one session, each cluster's samples put into
//! all of them through one shared prompt. Does the same canonical point mean the same
//! subject to every model? Results go to out/clusters/agree.json.
//!
//! cargo run --release --features metal --example canonical_clusters -- [--n 20] [--models qwen06,smol360,smol135,ds15] [--min-free 25] [--agree]

#[path = "platos/shared.rs"]
mod shared;

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use anyhow::{Context, Result};
use candle_core::DType;
use model_exper::atlas::Atlas;
use model_exper::repl::{self, Ctx};
use model_exper::{Session, load};
use serde_json::{Value, json};
use shared::*;

/// Walks: (from cluster, to cluster), numbered as `:canon clusters` numbers them.
const WALKS: [(usize, usize); 3] = [(4, 2), (2, 4), (11, 7)];
const NOISE: [f64; 5] = [0.5, 1.0, 1.5, 2.0, 3.0];
/// Starting subjects per walk.
const STARTS: usize = 8;

struct Run {
    s: Session,
    c: Ctx,
    events: Rc<RefCell<Vec<Value>>>,
}

impl Run {
    /// Run a line; the events of type `t` it sent.
    fn exec(&mut self, line: &str, t: &str) -> Result<Vec<Value>> {
        self.events.borrow_mut().clear();
        repl::exec(&mut self.s, &mut self.c, line)?;
        let ev = self.events.borrow();
        if let Some(e) = ev.iter().find(|e| e["t"] == "error") {
            anyhow::bail!("{line}: {}", e["text"]);
        }
        Ok(ev.iter().filter(|e| e["t"] == t).cloned().collect())
    }
    fn one(&mut self, line: &str, t: &str) -> Result<Value> {
        self.exec(line, t)?.into_iter().next().with_context(|| format!("{line}: no {t} event"))
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    MIN_FREE.store(flag("--min-free").and_then(|v| v.parse().ok()).unwrap_or(25), Ordering::Relaxed);
    let n: usize = flag("--n").and_then(|v| v.parse().ok()).unwrap_or(20);
    let models: Vec<String> = flag("--models").unwrap_or("qwen06,smol360,smol135,ds15".into()).split(',').map(String::from).collect();
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    std::env::set_current_dir(root)?;
    let device = load::device(false)?;
    let dtype = if device.is_cpu() { DType::F32 } else { DType::BF16 };
    let mut results = Vec::new();
    let mut cluster_list = Value::Null;
    let atlas = Atlas::load("out/platos/canonical/256").context("no atlas: run :canon once in the REPL")?;
    if args.iter().any(|a| a == "--agree") {
        return agree(&models, n, &device, dtype);
    }

    for short in &models {
        check_memory(short)?;
        let t0 = Instant::now();
        let (model, tok, eos) = open(&repo(short), &device, dtype)?;
        let mut s = Session::new(model);
        for id in eos {
            if !s.eos.contains(&id) {
                s.eos.push(id);
            }
        }
        let events: Rc<RefCell<Vec<Value>>> = Rc::default();
        let sink = events.clone();
        repl::set_sink(Some(Box::new(move |ev| sink.borrow_mut().push(ev))));
        let mut r = Run { s, c: Ctx::new(tok, repo(short), false), events };
        let cl = r.one(":canon clusters", "canon_clusters")?;
        if cluster_list.is_null() {
            println!("{} clusters (mean cosine to their centre {}):", cl["k"], cl["cohesion"]);
            for c in cl["clusters"].as_array().unwrap() {
                let rels: Vec<String> = c["relations"].as_array().unwrap().iter().take(3).map(|x| format!("{} {}", x[0].as_str().unwrap(), x[1])).collect();
                let top: Vec<&str> = c["top"].as_array().unwrap().iter().take(5).map(|x| x.as_str().unwrap()).collect();
                println!("  {:>2} {:>4}  {:<50} {}", c["id"], c["size"], rels.join(", "), top.join(", "));
            }
            cluster_list = cl.clone();
        }

        // 2. Samples.
        println!("\n{short}: {n} samples per cluster · named a known subject of the relation · of those, in the cluster (chance)");
        let mut samples = Vec::new();
        for c in cl["clusters"].as_array().unwrap() {
            let id = c["id"].as_u64().unwrap();
            let ev = match r.one(&format!(":canon sample {id} n={n}"), "canon_samples") {
                Ok(ev) => ev,
                Err(e) => {
                    println!("  {id:>2} skipped: {e:#}");
                    continue;
                }
            };
            let rate = &ev["rate"][0];
            let (named, hit) = (rate["named"].as_u64().unwrap(), rate["in_class"].as_u64().unwrap());
            println!("  {id:>2} {:<18} {:<46} named {:>3}%  in cluster {:>3}% of those (chance {:.0}%)",
                ev["relation"].as_str().unwrap(), format!("{:?}", ev["prompt"]["prompt"].as_str().unwrap()),
                100 * named / n as u64, if named > 0 { 100 * hit / named } else { 0 }, 100.0 * ev["chance"].as_f64().unwrap());
            samples.push(json!({"cluster": id, "relation": ev["relation"], "prompt": ev["prompt"]["prompt"], "n": n, "named": named, "in_class": hit, "chance": ev["chance"]}));
        }

        // 3 and 4. Walks and noise from known subjects the model gets right.
        let mut walks = Vec::new();
        let mut noise = Vec::new();
        for (from, to) in WALKS {
            let c = &cl["clusters"][from - 1];
            let rel = c["relations"][0][0].as_str().unwrap().to_string();
            let mut done = 0;
            let (mut flips, mut reaches, mut dists) = (Vec::new(), Vec::new(), Vec::new());
            let mut changed = vec![0usize; NOISE.len()];
            for j in c["members"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize) {
                if done == STARTS {
                    break;
                }
                let e = &atlas.entries[j];
                if e.relation != rel {
                    continue;
                }
                let subj = (&e.relation, &e.subject);
                let Ok(w) = r.one(&format!(":canon point {}/{}", subj.0, subj.1), "canon_point").and_then(|_| r.one(&format!(":canon walk to={to} steps=10"), "canon_walk")) else { continue };
                // Only subjects whose own point, in the walk's prompt, names a subject of their own cluster.
                if w["start_class"][0].as_u64() != Some(from as u64) {
                    continue;
                }
                done += 1;
                let (d, sp) = (w["distance"].as_f64().unwrap(), w["spread"].as_f64().unwrap());
                let m = &w["models"][0];
                flips.push(m["flip"].as_f64().map(|t| t * d / sp));
                reaches.push(m["reach"].as_f64().map(|t| t * d / sp));
                dists.push(d / sp);
                // Noise around the same subject, in the point's own prompt.
                let start = r.one(":canon nudge back", "canon_point")?;
                let class0 = start["said"][0]["cluster"].clone();
                for (k, &sz) in NOISE.iter().enumerate() {
                    let ev = r.one(&format!(":canon nudge noise={sz} from=start"), "canon_point")?;
                    changed[k] += (ev["said"][0]["cluster"] != class0) as usize;
                }
            }
            let med = |v: &[f64]| -> Option<f64> {
                let mut v = v.to_vec();
                v.sort_by(f64::total_cmp);
                (!v.is_empty()).then(|| v[v.len() / 2])
            };
            let flip_vals: Vec<f64> = flips.iter().flatten().copied().collect();
            let reach_vals: Vec<f64> = reaches.iter().flatten().copied().collect();
            println!(
                "  walk {from}→{to} ({rel}) from {done} subjects, centre {:.1} spreads away: answer leaves its class in {}/{done}, median at {:.1} spreads; names cluster {to} in {}/{done}, median at {:.1}",
                med(&dists).unwrap_or(0.0), flip_vals.len(), med(&flip_vals).unwrap_or(f64::NAN), reach_vals.len(), med(&reach_vals).unwrap_or(f64::NAN)
            );
            println!("    noise {}: answer left its class {}",
                NOISE.iter().map(|x| format!("{x}")).collect::<Vec<_>>().join("/"),
                changed.iter().map(|c| format!("{c}/{done}")).collect::<Vec<_>>().join(", "));
            walks.push(json!({"from": from, "to": to, "relation": rel, "subjects": done, "distance": dists, "flip": flips, "reach": reaches}));
            noise.push(json!({"cluster": from, "relation": rel, "subjects": done, "sizes": NOISE, "changed": changed}));
        }
        println!("  ({:.0}s)", t0.elapsed().as_secs_f32());
        results.push(json!({"model": short, "samples": samples, "walks": walks, "noise": noise}));
        repl::set_sink(None);
    }
    std::fs::create_dir_all("out/clusters")?;
    std::fs::write("out/clusters/results.json", serde_json::to_string_pretty(&json!({"clusters": cluster_list, "n": n, "models": results}))?)?;
    println!("\nwrote out/clusters/results.json");
    Ok(())
}

/// The same canonical points in every model: one session runs the first model, and
/// `models=all` loads the rest beside it.
fn agree(models: &[String], n: usize, device: &candle_core::Device, dtype: DType) -> Result<()> {
    for m in models {
        check_memory(m)?;
    }
    let first = &models[0];
    let (model, tok, eos) = open(&repo(first), device, dtype)?;
    let mut s = Session::new(model);
    s.eos.extend(eos);
    let events: Rc<RefCell<Vec<Value>>> = Rc::default();
    let sink = events.clone();
    repl::set_sink(Some(Box::new(move |ev| sink.borrow_mut().push(ev))));
    let mut r = Run { s, c: Ctx::new(tok, repo(first), false), events };
    let cl = r.one(":canon clusters", "canon_clusters")?;
    let names = models.join(",");
    let mut out = Vec::new();
    let mut total: std::collections::BTreeMap<String, [f64; 3]> = Default::default();
    println!("{n} samples per cluster, each put into {names} through one prompt: pairs that named the same subject, of those where both named one (shuffled)");
    for c in cl["clusters"].as_array().unwrap() {
        let id = c["id"].as_u64().unwrap();
        let t0 = Instant::now();
        let ev = match r.one(&format!(":canon sample {id} n={n} models={names}"), "canon_samples") {
            Ok(ev) => ev,
            Err(e) => {
                println!("  {id:>2} skipped: {e:#}");
                continue;
            }
        };
        let pairs: Vec<String> = ev["agree"].as_array().unwrap().iter().map(|a| {
            let t = total.entry(format!("{}-{}", a["a"].as_str().unwrap(), a["b"].as_str().unwrap())).or_default();
            t[0] += a["same"].as_f64().unwrap();
            t[1] += a["both"].as_f64().unwrap();
            t[2] += a["chance"].as_f64().unwrap() * a["both"].as_f64().unwrap();
            format!("{}-{} {}/{} ({:.0}%)", a["a"].as_str().unwrap(), a["b"].as_str().unwrap(), a["same"], a["both"], 100.0 * a["chance"].as_f64().unwrap())
        }).collect();
        let named: Vec<String> = ev["rate"].as_array().unwrap().iter().map(|x| format!("{} {}", x["model"].as_str().unwrap(), x["named"])).collect();
        println!("  {id:>2} {:<16} {:?}  named: {}  ·  {}  ({:.0}s)", ev["relation"].as_str().unwrap(), ev["prompt"]["prompt"].as_str().unwrap(), named.join(" "), pairs.join(", "), t0.elapsed().as_secs_f32());
        out.push(json!({"cluster": id, "relation": ev["relation"], "prompt": ev["prompt"]["prompt"], "rate": ev["rate"], "agree": ev["agree"]}));
    }
    println!("all clusters:");
    for (k, t) in &total {
        println!("  {k:<16} same subject {}/{} ({:.0}%), shuffled {:.0}%", t[0], t[1], 100.0 * t[0] / t[1].max(1.0), 100.0 * t[2] / t[1].max(1.0));
    }
    repl::set_sink(None);
    std::fs::create_dir_all("out/clusters")?;
    std::fs::write("out/clusters/agree.json", serde_json::to_string_pretty(&json!({"n": n, "models": models, "clusters": out}))?)?;
    println!("wrote out/clusters/agree.json");
    Ok(())
}
