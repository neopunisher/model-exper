//! Recall as the summed probability of an answer, over many continuations at once.
//!
//! Greedy decoding counts a swap as recalled only if the single likeliest reply names
//! the answer. Ranking scores the answer's own tokens against the relation's other
//! answers, blind to how the model would phrase it. Here the model writes many
//! continuations ([`model_exper::branch`]), up to 12 tokens each, and sums their weights
//! per answer. With `--judge anywhere` (the default) a path's answer is the earliest of
//! the relation's canonical answers named as a whole word in its first sentence
//! (" located in Minsk" names Minsk). The path ends once that word is complete or the
//! sentence ends. With `--judge start` the path must open with the answer (after "the",
//! "a" or "an"), as greedy recall is judged, and ends as soon as it can no longer do so.
//! A path that names no answer is labelled by its first clause. A fact counts as recalled when its answer has the largest summed share (printed
//! first), or, more leniently, the largest among the paths that name any of the
//! relation's answers (printed second, a forced choice like rank-1).
//!
//! Two evaluations, both with the recipient's key at the subject replaced:
//! - dark: the facts the recipient misses that the donor knows and that are still in
//!   the recipient (platos_more's "dark memories"), with the donor's key rotated in
//!   (the pairwise Procrustes map at platos_key's blocks).
//! - canon: platos_canonical's test swaps, the donor's key through the 256-dim canonical
//!   space.
//!
//! Controls: dark memories with no swap, on x's prompt and on y's own; canonical swaps
//! with the recipient's own key for y (the self-swap).
//!
//! Each prints greedy (judged at the start, as platos_more does), the same greedy reply under
//! this run's judge, and rank-1, next to four trees: beam (Gumbel-top-k, k=8, T=1),
//! sample (n=16 at T=1), hot (n=16 at T=1.5, weighted p/q) and entropy (branch above
//! 1 nat into up to 3 tokens of at least 2%, at most 16 paths). Results:
//! out/branch/recall_<judge>.json.
//!
//! cargo run --release --features accelerate --example branch_recall -- [--recipient qwen06]
//!     [--donors smol360] [--parts dark,canon] [--judge anywhere|start] [--limit N] [--min-free 25]

#[path = "platos/shared.rs"]
mod shared;

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::time::Instant;

use anyhow::{Context, Result};
use candle_core::DType;
use model_exper::align::{self, Fact, Fill, Scale, Split, Swap, Verdict};
use model_exper::branch::{self, Method, Opts};
use model_exper::canonical::Canonical;
use model_exper::{Hook, Model, Tok, load, repl};
use serde_json::{Value, json};
use shared::*;

const CANDIDATES: usize = 50;
const MAX_NEW: usize = 12;

fn methods() -> Vec<(&'static str, Opts)> {
    let base = Opts { max_new: MAX_NEW, seed: 7, ..Opts::default() };
    vec![
        ("beam", Opts { method: Method::Beam { k: 8 }, temperature: 1.0, ..base.clone() }),
        ("sample", Opts { method: Method::Sample { n: 16 }, temperature: 1.0, ..base.clone() }),
        ("hot", Opts { method: Method::Sample { n: 16 }, temperature: 1.5, ..base.clone() }),
        ("entropy", Opts { method: Method::Entropy { threshold: 1.0, width: 3, leaves: 16 }, min_p: 0.02, ..base }),
    ]
}

/// The canonical answers of y's relation, y's first: (label, accepted answers).
fn answers_of(facts: &[Fact], y: usize) -> Vec<(String, Vec<String>)> {
    let f = &facts[y];
    let mut out = vec![(f.answers[0].to_lowercase(), f.answers.clone())];
    for g in facts.iter().filter(|g| g.relation == f.relation) {
        let label = g.answers[0].to_lowercase();
        if out.len() < 4 * CANDIDATES && !out.iter().any(|(l, _)| *l == label) {
            out.push((label, g.answers.clone()));
        }
    }
    out
}

/// Token ids of y's canonical answer (first) and up to 49 other canonical answers of
/// its relation (as platos_more ranks them).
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

/// [`align::judge`], also through a leading "a"/"an" (" a decrease" names "decrease").
fn names(text: &str, answers: &[String], done: bool) -> Verdict {
    let t = text.trim_start_matches(|c: char| c.is_whitespace() || "\"'“”‘’«»:*".contains(c));
    let lower = t.to_lowercase();
    if !done && (lower == "a" || lower == "an") {
        return Verdict::Open;
    }
    let bare = ["a ", "an "].iter().find_map(|a| lower.strip_prefix(a).map(|_| &t[a.len()..]));
    let v = [Some(align::judge(text, answers, done)), bare.map(|b| align::judge(b, answers, done))];
    if v.contains(&Some(Verdict::Yes)) {
        Verdict::Yes
    } else if v.contains(&Some(Verdict::Open)) {
        Verdict::Open
    } else {
        Verdict::No
    }
}

/// The first sentence of a continuation: up to a line end, "!", "?" or ". ", and whether
/// it has ended there.
fn sentence(text: &str) -> (&str, bool) {
    let t = text.trim_start();
    let lead = text.len() - t.len();
    let mut end = None;
    for (i, c) in t.char_indices() {
        let next = t[i + c.len_utf8()..].chars().next();
        if c == '\n' || c == '!' || c == '?' || (c == '.' && next.is_some_and(char::is_whitespace)) {
            end = Some(i + c.len_utf8());
            break;
        }
    }
    match end {
        Some(e) => (&text[..lead + e], true),
        None => (text, false),
    }
}

/// The earliest of the relation's answers named as a whole word in the first sentence:
/// (its index in `labels`, and whether the word is complete, with a boundary after it).
fn named(text: &str, labels: &[(String, Vec<String>)]) -> Option<(usize, bool)> {
    let (scope, _) = sentence(text);
    let t = scope.to_lowercase();
    let word = |c: Option<char>| c.is_some_and(|c| c.is_alphanumeric());
    let mut best: Option<(usize, usize, usize, bool)> = None; // (start, -len, label, complete)
    for (li, (_, answers)) in labels.iter().enumerate() {
        for a in answers {
            let a = a.to_lowercase();
            if a.trim().is_empty() {
                continue;
            }
            let mut from = 0;
            while let Some(i) = t[from..].find(&a) {
                let at = from + i;
                let after = t[at + a.len()..].chars().next();
                if !word(t[..at].chars().next_back()) && !word(after) {
                    let cand = (at, usize::MAX - a.len(), li, after.is_some());
                    if best.is_none_or(|b| (cand.0, cand.1) < (b.0, b.1)) {
                        best = Some(cand);
                    }
                    break;
                }
                from = at + a.len().max(1);
                while !t.is_char_boundary(from) {
                    from += 1;
                }
            }
        }
    }
    best.map(|b| (b.2, b.3))
}

/// How a path is judged: `Start`, the reply must open with the answer (as greedy
/// recall is judged); `Anywhere`, the answer may come anywhere in the first sentence
/// (" located in Minsk" names Minsk).
#[derive(Clone, Copy, PartialEq)]
enum Judge {
    Start,
    Anywhere,
}

static JUDGE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
fn judge_mode() -> Judge {
    if JUDGE.load(Ordering::Relaxed) { Judge::Anywhere } else { Judge::Start }
}

#[derive(Default, Clone)]
struct Tally {
    n: usize,
    greedy: usize,
    /// The greedy reply under the trees' judge.
    greedy_same: usize,
    rank1: usize,
    /// Per method: y's answer has the largest share; the largest among paths that name
    /// one of the relation's answers; summed share; summed mass; forwards.
    top: HashMap<&'static str, (usize, usize, f64, f64, usize)>,
}

/// One swap (x's prompt, y's key, or no swap) judged every way. Returns the row for the
/// JSON and adds to `t`.
#[allow(clippy::too_many_arguments)]
fn judge_one(
    model: &Model,
    tok: &Tok,
    eos: &[u32],
    facts: &[Fact],
    x: usize,
    y: usize,
    ids: &[u32],
    swap: Option<(usize, usize, Vec<f32>)>,
    t: &mut Tally,
) -> Result<Value> {
    let mk = || -> Result<Option<Swap>> { swap.as_ref().map(|(l, at, k)| Swap::new(model, *l, *at, k)).transpose() };
    let mut sw = mk()?;
    let mut hooks: Vec<&mut dyn Hook> = sw.iter_mut().map(|s| s as &mut dyn Hook).collect();
    let (text, ok) = align::answer(model, tok, ids, &facts[y].answers, &mut hooks, eos)?;
    let mut sw = mk()?;
    let mut hooks: Vec<&mut dyn Hook> = sw.iter_mut().map(|s| s as &mut dyn Hook).collect();
    let lp = align::continuation_logprobs(model, ids, &candidates(facts, y, tok)?, &mut hooks)?;
    let rank = 1 + lp[1..].iter().filter(|&&v| v > lp[0]).count();
    let labels = answers_of(facts, y);
    let label_text = |text: &str| -> String {
        let hit = match judge_mode() {
            Judge::Start => labels.iter().position(|(_, a)| names(text, a, true) == Verdict::Yes),
            Judge::Anywhere => named(text, &labels).map(|(i, _)| i),
        };
        hit.map_or_else(|| format!("~{}", branch::clause(text)), |i| labels[i].0.clone())
    };
    let label_of = |tokens: &[u32]| label_text(&tok.decode_clean(tokens).unwrap_or_default());
    // The greedy reply judged as the trees are: one path, the same judge.
    let mut sw = mk()?;
    let mut hooks: Vec<&mut dyn Hook> = sw.iter_mut().map(|s| s as &mut dyn Hook).collect();
    let g = align::greedy(model, ids, &mut hooks, MAX_NEW, eos, |p| {
        let s = tok.decode_clean(p).unwrap_or_default();
        match judge_mode() {
            Judge::Start => labels.iter().all(|(_, a)| names(&s, a, false) != Verdict::Open),
            Judge::Anywhere => sentence(&s).1 || named(&s, &labels).is_some_and(|(_, done)| done),
        }
    })?;
    let greedy_judged = label_of(&g) == labels[0].0;
    t.n += 1;
    t.greedy += ok as usize;
    t.greedy_same += greedy_judged as usize;
    t.rank1 += (rank == 1) as usize;
    let want = labels[0].0.clone();
    let own = facts[x].answers[0].to_lowercase();
    let mut row = json!({"x": x, "y": y, "subject": facts[y].subject, "relation": facts[y].relation, "greedy": text, "greedy_ok": ok, "rank": rank});
    for (name, opts) in methods() {
        let mut sw = mk()?;
        let mut hooks: Vec<&mut dyn Hook> = sw.iter_mut().map(|s| s as &mut dyn Hook).collect();
        // A path ends once its answer is settled (see `Judge`).
        let settled = |p: &[u32]| {
            let s = tok.decode_clean(p).unwrap_or_default();
            match judge_mode() {
                Judge::Start => labels.iter().all(|(_, a)| names(&s, a, false) != Verdict::Open),
                // The sentence is over, or an answer is named and its word complete.
                Judge::Anywhere => sentence(&s).1 || named(&s, &labels).is_some_and(|(_, done)| done),
            }
        };
        let tree = branch::on_model(model, ids, &mut hooks, &opts, eos, settled)?;
        let groups = branch::group(&tree, |l| label_of(&l.tokens));
        let mine = groups.iter().find(|g| g.label == want);
        let (share, mass) = mine.map_or((0.0, 0.0), |g| (g.share, g.mass));
        let top = groups.first().is_some_and(|g| g.label == want);
        // Among the answers of the relation only (a forced choice, as rank-1, but over
        // what the model writes).
        let named = groups.iter().find(|g| !g.label.starts_with('~')).is_some_and(|g| g.label == want);
        let e = t.top.entry(name).or_default();
        e.0 += top as usize;
        e.1 += named as usize;
        e.2 += share;
        e.3 += mass;
        e.4 += tree.forwards;
        row[name] = json!({
            "top": top, "named_top": named, "share": share, "mass": mass, "found_mass": tree.mass(), "forwards": tree.forwards,
            "own_share": groups.iter().find(|g| g.label == own).map_or(0.0, |g| g.share),
            "answers": groups.iter().take(5).map(|g| json!({"label": g.label, "share": g.share, "mass": g.mass, "paths": g.leaves.len(),
                "best": tok.decode_clean(&tree.leaves[g.leaves[0]].tokens).unwrap_or_default(), "end": tree.leaves[g.leaves[0]].end.name()})).collect::<Vec<_>>(),
        });
    }
    Ok(row)
}

fn show(label: &str, t: &Tally) -> Value {
    let p = |h: usize| pct(h, t.n);
    print!("  {label:<26} n={:<4} greedy {:>3} ({:>3.0}%)  greedy, same judge {:>3}  rank-1 {:>3} ({:>3.0}%)", t.n, t.greedy, p(t.greedy), t.greedy_same, t.rank1, p(t.rank1));
    let mut out = json!({"n": t.n, "greedy": t.greedy, "greedy_same_judge": t.greedy_same, "rank1": t.rank1});
    for (name, _) in methods() {
        let e = t.top.get(name).cloned().unwrap_or_default();
        let n = t.n.max(1) as f64;
        print!("  {name} {:>3}/{:<3} p̄ {:.2}", e.0, e.1, e.2 / n);
        out[name] = json!({"top": e.0, "named_top": e.1, "mean_share": e.2 / n, "mean_mass": e.3 / n, "forwards": e.4});
    }
    println!();
    out
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let recipient = flag("--recipient").unwrap_or("qwen06".into());
    let donors: Vec<String> = flag("--donors").unwrap_or("smol360".into()).split(',').map(String::from).collect();
    let parts = flag("--parts").unwrap_or("dark,canon".into());
    let limit: usize = flag("--limit").and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    let judge = flag("--judge").unwrap_or("anywhere".into());
    anyhow::ensure!(judge == "anywhere" || judge == "start", "--judge anywhere|start");
    JUDGE.store(judge == "anywhere", Ordering::Relaxed);
    MIN_FREE.store(flag("--min-free").and_then(|v| v.parse().ok()).unwrap_or(25), Ordering::Relaxed);
    check_memory("starting")?;
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let out = root.join("out/platos");
    let device = load::device(false)?;
    let dtype = if device.is_cpu() { DType::F32 } else { DType::BF16 };
    repl::set_sink(Some(Box::new(|_| {})));
    let facts = align::read_facts(root.join("data/facts"))?;
    let b = prepare(&recipient, &facts, &out, &device, dtype)?;
    let results: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(out.join("results.json")).context("run platos_key first")?)?;
    let (model, tok, eos) = open(&repo(&recipient), &device, dtype)?;
    let enc = facts.iter().map(|f| align::encode(&tok, f)).collect::<Result<Vec<_>>>()?;
    let mut report = serde_json::Map::new();

    for donor in &donors {
        let a = prepare(donor, &facts, &out, &device, dtype)?;
        let name = format!("{donor}>{recipient}");
        let mut entry = serde_json::Map::new();
        let common = |s: Split| (0..facts.len()).filter(|&i| a.ok[i] && b.ok[i] && align::split_of(&facts[i].subject) == s).collect::<Vec<_>>();
        let train = common(Split::Train);
        let cols = |k: &Known, l: usize| align::stack(&train.iter().map(|&i| k.keys[l][i].as_slice()).collect::<Vec<_>>());

        if parts.contains("dark") {
            let r = results.iter().find(|r| r["donor"] == donor.as_str() && r["recipient"] == recipient.as_str()).context("no platos_key result for this pair")?;
            let (la, lb) = (r["donor_block"].as_u64().unwrap() as usize, r["recipient_block"].as_u64().unwrap() as usize);
            let rot = align::procrustes(&cols(&a, la), &cols(&b, lb), Scale::Spread, Fill::Full);
            let probes: Value = serde_json::from_str(&std::fs::read_to_string(out.join(repo(&recipient).replace('/', "__")).join("dark.json")).context("run platos_more --parts dark first")?)?;
            anyhow::ensure!(probes["digest"] == digest(&facts), "dark.json is for other facts: rerun platos_more --parts dark");
            let dark_y: HashMap<usize, bool> = probes["facts"]
                .as_array()
                .unwrap()
                .iter()
                .map(|p| (p["fact"].as_u64().unwrap() as usize, p["few_shot"] == true || p["rank"] == 1))
                .collect();
            // As platos_more: y a fact A recalls and B misses; x the next fact of y's
            // relation that B can encode, with a different answer.
            let mut ys: Vec<usize> = dark_y.keys().copied().filter(|&y| a.ok[y] && dark_y[&y]).collect();
            ys.sort();
            let pairs: Vec<(usize, usize)> = ys
                .iter()
                .filter_map(|&y| {
                    let rel: Vec<usize> = (0..facts.len()).filter(|&i| facts[i].relation == facts[y].relation).collect();
                    let k = rel.iter().position(|&i| i == y)?;
                    (1..rel.len()).map(|j| rel[(k + j) % rel.len()]).find(|&x| enc[x].is_some() && facts[x].differs(&facts[y])).map(|x| (x, y))
                })
                .take(limit)
                .collect();
            println!("\n{name}: {} dark memories (block {}/{} > {}/{})", pairs.len(), la + 1, a.n_layers, lb + 1, b.n_layers);
            let t0 = Instant::now();
            let (mut t_rot, mut t_none, mut t_own) = (Tally::default(), Tally::default(), Tally::default());
            let mut rows = Vec::new();
            for (i, &(x, y)) in pairs.iter().enumerate() {
                if i % 10 == 0 {
                    check_memory("dark memories")?;
                }
                let ex = enc[x].as_ref().unwrap();
                let key = rot.apply(&a.keys[la][y]);
                let rotated = judge_one(&model, &tok, &eos, &facts, x, y, &ex.ids, Some((lb, ex.at, key)), &mut t_rot)?;
                let none = judge_one(&model, &tok, &eos, &facts, x, y, &ex.ids, None, &mut t_none)?;
                let own = match enc[y].as_ref() {
                    Some(ey) => Some(judge_one(&model, &tok, &eos, &facts, y, y, &ey.ids, None, &mut t_own)?),
                    None => None,
                };
                rows.push(json!({"rotation": rotated, "none": none, "own_prompt": own}));
                if i % 10 == 9 {
                    eprintln!("  {}/{} ({:.0}s)", i + 1, pairs.len(), t0.elapsed().as_secs_f32());
                }
            }
            let mut d = serde_json::Map::new();
            d.insert("rotation".into(), show("rotated key, x's prompt", &t_rot));
            d.insert("none".into(), show("no swap, x's prompt", &t_none));
            d.insert("own_prompt".into(), show("no swap, y's own prompt", &t_own));
            d.insert("rows".into(), json!(rows));
            println!("  ({:.0}s)", t0.elapsed().as_secs_f32());
            entry.insert("dark".into(), Value::Object(d));
        }

        if parts.contains("canon") {
            let c = Canonical::load(out.join("canonical/256")).context("run platos_canonical first")?;
            let (la, lb) = (
                c.views.iter().find(|v| v.name == *donor).context("donor not in the canonical space")?.block,
                c.views.iter().find(|v| v.name == recipient).context("recipient not in the canonical space")?.block,
            );
            let m = c.map(donor, &recipient)?;
            let test = swaps(&facts, &common(Split::Test));
            let test: Vec<(usize, usize)> = test.into_iter().take(limit).collect();
            println!("\n{name}: {} canonical test swaps (block {}/{} > {}/{})", test.len(), la + 1, a.n_layers, lb + 1, b.n_layers);
            let t0 = Instant::now();
            let (mut t_canon, mut t_self) = (Tally::default(), Tally::default());
            let mut rows = Vec::new();
            for (i, &(x, y)) in test.iter().enumerate() {
                if i % 10 == 0 {
                    check_memory("canonical swaps")?;
                }
                let ex = enc[x].as_ref().unwrap();
                let canon = judge_one(&model, &tok, &eos, &facts, x, y, &ex.ids, Some((lb, ex.at, m.apply(&a.keys[la][y]))), &mut t_canon)?;
                let own = judge_one(&model, &tok, &eos, &facts, x, y, &ex.ids, Some((lb, ex.at, b.keys[lb][y].clone())), &mut t_self)?;
                rows.push(json!({"canonical": canon, "self": own}));
                if i % 20 == 19 {
                    eprintln!("  {}/{} ({:.0}s)", i + 1, test.len(), t0.elapsed().as_secs_f32());
                }
            }
            let mut d = serde_json::Map::new();
            d.insert("canonical".into(), show("canonical key, x's prompt", &t_canon));
            d.insert("self".into(), show("own key (self-swap)", &t_self));
            d.insert("rows".into(), json!(rows));
            println!("  ({:.0}s)", t0.elapsed().as_secs_f32());
            entry.insert("canon".into(), Value::Object(d));
        }
        report.insert(name, Value::Object(entry));
        std::fs::create_dir_all(root.join("out/branch"))?;
        std::fs::write(root.join(format!("out/branch/recall_{judge}.json")), serde_json::to_string_pretty(&report)?)?;
    }
    println!("\nwrote out/branch/recall_{judge}.json");
    Ok(())
}
