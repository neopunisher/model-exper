//! The same characters as different tokens, over many known subjects: `:canon spell` on
//! every 12th subject of the atlas, each model reading its own spellings (the
//! tokenizer's own, two halves, letter by letter, and 3 drawn uniformly from every way
//! its vocabulary can write the name). Per kind of spelling:
//!
//! - how close the key lands to the own spelling's point (cosine about the centre),
//! - how often the nearest known subject of the relation is still the subject,
//! - the probability of the answer with the whole prompt written that way,
//! - the probability of the answer with the key swapped into another subject's prompt.
//!
//! Also how many ways each name can be written. Results: out/clusters/spellings.json.
//!
//! cargo run --release --features metal --example canonical_spellings -- [--models qwen06,smol360,smol135,ds15] [--every 12]

#[path = "platos/shared.rs"]
mod shared;

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::atomic::Ordering;

use anyhow::{Context, Result};
use candle_core::DType;
use model_exper::atlas::Atlas;
use model_exper::repl::{self, Ctx};
use model_exper::{Session, load};
use serde_json::{Value, json};
use shared::*;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    MIN_FREE.store(flag("--min-free").and_then(|v| v.parse().ok()).unwrap_or(25), Ordering::Relaxed);
    let every: usize = flag("--every").and_then(|v| v.parse().ok()).unwrap_or(12);
    let models: Vec<String> = flag("--models").unwrap_or("qwen06,smol360,smol135,ds15".into()).split(',').map(String::from).collect();
    std::env::set_current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")))?;
    let device = load::device(false)?;
    let dtype = if device.is_cpu() { DType::F32 } else { DType::BF16 };
    let atlas = Atlas::load("out/platos/canonical/256").context("no atlas: run :canon once in the REPL")?;
    let subjects: Vec<(String, String)> = atlas.entries.iter().step_by(every).map(|e| (e.relation.clone(), e.subject.clone())).collect();
    let mut results = Vec::new();
    for short in &models {
        check_memory(short)?;
        let (model, tok, eos) = open(&repo(short), &device, dtype)?;
        let mut s = Session::new(model);
        s.eos.extend(eos);
        let mut c = Ctx::new(tok, repo(short), false);
        let events: Rc<RefCell<Vec<Value>>> = Rc::default();
        let sink = events.clone();
        repl::set_sink(Some(Box::new(move |ev| sink.borrow_mut().push(ev))));
        repl::exec(&mut s, &mut c, ":canon")?;
        // kind -> [n, cos, same, direct p, swap p]
        let mut by: BTreeMap<String, [f64; 5]> = BTreeMap::new();
        let mut ways = Vec::new();
        let mut rows = Vec::new();
        for (rel, subj) in &subjects {
            events.borrow_mut().clear();
            let line = format!(":canon spell rel={rel} {rel}/{subj}");
            if repl::exec(&mut s, &mut c, &line).is_err() {
                continue;
            }
            let ev = events.borrow();
            let Some(ev) = ev.iter().find(|e| e["t"] == "canon_spell") else { continue };
            let m = &ev["models"][0];
            ways.push(m["ways"].as_f64().unwrap_or(0.0));
            let ask = ev["ask"]["rows"].as_array();
            for (i, r) in m["rows"].as_array().unwrap().iter().enumerate() {
                let kind = r["cut"].as_str().unwrap().split(' ').next().unwrap().to_string();
                let e = by.entry(kind).or_default();
                e[0] += 1.0;
                e[1] += r["cos"].as_f64().unwrap();
                e[2] += r["same"].as_bool().unwrap() as u8 as f64;
                e[3] += r["direct_p"].as_f64().unwrap_or(0.0);
                e[4] += ask.and_then(|a| a.get(i + 1)).and_then(|x| x["p_key"].as_f64()).unwrap_or(0.0);
            }
            rows.push(json!({"relation": rel, "subject": subj, "ways": m["ways"], "rows": m["rows"], "ask": ev["ask"]}));
        }
        ways.sort_by(f64::total_cmp);
        println!("{short}: {} subjects; ways to write a name: median {:.0}, most {:.3e}", rows.len(), ways.get(ways.len() / 2).copied().unwrap_or(0.0), ways.last().copied().unwrap_or(0.0));
        println!("  {:<8} {:>5} {:>8} {:>13} {:>12} {:>12}", "spelling", "n", "cos", "same subject", "p(answer)", "swapped");
        let mut table = Vec::new();
        for (k, e) in &by {
            let n = e[0].max(1.0);
            println!("  {k:<8} {:>5} {:>8.2} {:>12.0}% {:>11.1}% {:>11.1}%", e[0], e[1] / n, 100.0 * e[2] / n, 100.0 * e[3] / n, 100.0 * e[4] / n);
            table.push(json!({"kind": k, "n": e[0], "cos": e[1] / n, "same": e[2] / n, "direct_p": e[3] / n, "swap_p": e[4] / n}));
        }
        results.push(json!({"model": short, "subjects": rows.len(), "ways_median": ways.get(ways.len() / 2), "table": table, "rows": rows}));
        repl::set_sink(None);
    }
    std::fs::create_dir_all("out/clusters")?;
    std::fs::write("out/clusters/spellings.json", serde_json::to_string_pretty(&json!({"every": every, "models": results}))?)?;
    println!("wrote out/clusters/spellings.json");
    Ok(())
}
