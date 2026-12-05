//! The branching sampler on a made-up model whose exact distribution can be enumerated:
//! full enumeration, Gumbel-top-k without replacement, importance weights that undo
//! the temperature, branching only where the model is unsure, and on a real (tiny)
//! model, path probabilities that match `continuation_logprobs`.

mod common;

use std::collections::{BTreeMap, BTreeSet};

use anyhow::Result;
use model_exper::align;
use model_exper::branch::{self, Method, Opts};

const EOS: u32 = 3;
const DEPTH: usize = 3;

/// Logits after `path`: four tokens, the last an end token that gets likelier with depth.
fn logits(path: &[u32]) -> Vec<f32> {
    let mut h: u64 = 1469598103934665603;
    for &t in path {
        h = (h ^ (t as u64 + 1)).wrapping_mul(1099511628211);
    }
    let mut out = Vec::new();
    for i in 0..4u64 {
        let x = ((h.wrapping_mul(i + 7) >> 33) % 1000) as f32 / 250.0 - 2.0;
        out.push(x);
    }
    out[EOS as usize] = path.len() as f32 - 1.5;
    out
}

fn grow(opts: &Opts) -> branch::Tree {
    branch::grow(Vec::<u32>::new(), logits(&[]), opts, &[EOS], |_| false, |p: &Vec<u32>, t| -> Result<(Vec<u32>, Vec<f32>)> {
        let mut p = p.clone();
        p.push(t);
        let l = logits(&p);
        Ok((p, l))
    })
    .unwrap()
}

/// Every complete path (up to DEPTH tokens or an end token) with its exact probability.
fn exact() -> BTreeMap<Vec<u32>, f64> {
    let mut out = BTreeMap::new();
    let mut stack = vec![(vec![], 1.0f64)];
    while let Some((p, pr)) = stack.pop() {
        let l = logits(&p);
        let m = l.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let z: f64 = l.iter().map(|&x| (x as f64 - m).exp()).sum();
        for t in 0..4u32 {
            let q = pr * ((l[t as usize] as f64 - m).exp() / z);
            if t == EOS {
                *out.entry(p.clone()).or_default() += q;
                continue;
            }
            let mut c = p.clone();
            c.push(t);
            if c.len() == DEPTH {
                out.insert(c, q);
            } else {
                stack.push((c, q));
            }
        }
    }
    out
}

/// The answer a path comes to: its first token.
fn first(tokens: &[u32]) -> String {
    tokens.first().map_or("end".into(), |t| t.to_string())
}

fn truth() -> BTreeMap<String, f64> {
    let mut by = BTreeMap::new();
    for (p, q) in exact() {
        *by.entry(first(&p)).or_default() += q;
    }
    by
}

fn shares(t: &branch::Tree) -> BTreeMap<String, f64> {
    branch::group(t, |l| first(&l.tokens)).into_iter().map(|a| (a.label, a.share)).collect()
}

#[test]
fn branching_everywhere_enumerates_every_path() {
    let ex = exact();
    assert!((ex.values().sum::<f64>() - 1.0).abs() < 1e-9);
    let opts = Opts { method: Method::Entropy { threshold: 0.0, width: 4, leaves: 1000 }, min_p: 0.0, max_new: DEPTH, ..Opts::default() };
    let t = grow(&opts);
    assert_eq!(t.leaves.len(), ex.len(), "one leaf per path");
    assert!((t.mass() - 1.0).abs() < 1e-6, "all the mass: {}", t.mass());
    for l in &t.leaves {
        assert!((l.logp.exp() - ex[&l.tokens]).abs() < 1e-6);
        assert!((l.weight - ex[&l.tokens]).abs() < 1e-6, "weights are p when everything is found");
    }
    // Paths that end early share their prefix: fewer forwards than nodes.
    assert!(t.forwards < t.nodes.len());
}

#[test]
fn a_beam_with_room_for_everything_is_exact() {
    let ex = exact();
    let t = grow(&Opts { method: Method::Beam { k: 1000 }, temperature: 2.0, max_new: DEPTH, ..Opts::default() });
    assert_eq!(t.leaves.len(), ex.len());
    assert!(t.kappa.is_none(), "nothing left out");
    for (k, v) in truth() {
        assert!((shares(&t)[&k] - v).abs() < 1e-6, "{k}");
    }
}

#[test]
fn gumbel_top_k_draws_distinct_paths_and_reweights_them() {
    let tr = truth();
    let k = 6;
    let runs = 1500;
    let mut mean: BTreeMap<String, f64> = BTreeMap::new();
    for seed in 0..runs {
        let t = grow(&Opts { method: Method::Beam { k }, temperature: 1.5, max_new: DEPTH, seed, ..Opts::default() });
        assert_eq!(t.leaves.len(), k, "seed {seed}: {:?}", t.leaves.iter().map(|l| (&l.tokens, l.end)).collect::<Vec<_>>());
        let distinct: BTreeSet<Vec<u32>> = t.leaves.iter().map(|l| l.tokens.clone()).collect();
        assert_eq!(distinct.len(), k, "without replacement");
        assert!((t.leaves.iter().map(|l| l.weight).sum::<f64>() - 1.0).abs() < 1e-9);
        for (a, s) in shares(&t) {
            *mean.entry(a).or_default() += s / runs as f64;
        }
    }
    for (a, v) in &tr {
        let m = mean.get(a).copied().unwrap_or(0.0);
        assert!((m - v).abs() < 0.04, "answer {a}: estimated {m:.3}, exact {v:.3}");
    }
}

#[test]
fn hot_samples_weighted_by_p_over_q_recover_p() {
    let tr = truth();
    let runs = 400;
    let (mut est, mut raw): (BTreeMap<String, f64>, BTreeMap<String, f64>) = Default::default();
    for seed in 0..runs {
        let t = grow(&Opts { method: Method::Sample { n: 48 }, temperature: 3.0, max_new: DEPTH, seed, ..Opts::default() });
        assert_eq!(t.leaves.iter().map(|l| l.draws).sum::<usize>(), 48, "every draw ends in a leaf");
        for (a, s) in shares(&t) {
            *est.entry(a).or_default() += s / runs as f64;
        }
        for l in &t.leaves {
            *raw.entry(first(&l.tokens)).or_default() += l.draws as f64 / 48.0 / runs as f64;
        }
    }
    let err = |m: &BTreeMap<String, f64>| tr.iter().map(|(a, v)| (m.get(a).copied().unwrap_or(0.0) - v).abs()).fold(0.0, f64::max);
    assert!(err(&est) < 0.03, "reweighted: off by {:.3}", err(&est));
    assert!(err(&raw) > 2.0 * err(&est), "raw hot frequencies are further off ({:.3} vs {:.3})", err(&raw), err(&est));
}

#[test]
fn it_branches_only_where_the_model_is_unsure() {
    // Sure of token 1 first (and of nothing ending), then unsure among 0, 1, 2.
    let sure = |p: &[u32]| -> Vec<f32> { if p.is_empty() { vec![0.0, 9.0, 0.0, -9.0] } else { vec![1.0, 1.0, 1.0, -9.0] } };
    let opts = Opts { method: Method::Entropy { threshold: 0.5, width: 3, leaves: 5 }, max_new: 3, ..Opts::default() };
    let t = branch::grow(vec![], sure(&[]), &opts, &[EOS], |_| false, |p: &Vec<u32>, tk| -> Result<(Vec<u32>, Vec<f32>)> {
        let mut p = p.clone();
        p.push(tk);
        let l = sure(&p);
        Ok((p, l))
    })
    .unwrap();
    assert_eq!(t.nodes[0].children.len(), 1, "one child where sure");
    assert_eq!(t.nodes[t.nodes[0].children[0]].children.len(), 3, "three where unsure");
    assert_eq!(t.leaves.len(), 5, "the leaf budget");
    assert!(t.leaves.iter().all(|l| l.tokens[0] == 1));
}

#[test]
fn answers_are_cut_to_their_first_clause() {
    assert_eq!(branch::clause(" The Eiffel Tower, in Paris."), "eiffel tower");
    assert_eq!(branch::clause("\n\"Santiago\" is"), "santiago");
    assert_eq!(branch::first_word(" the city of Amman."), "city");
    assert!(branch::clause_done(" Paris."));
    assert!(!branch::clause_done(" Paris"));
    assert!(!branch::clause_done(" ."), "nothing before the stop");
}

#[test]
fn paths_on_a_model_carry_their_own_log_probability() {
    let (m, tok) = (common::tiny(), common::byte_tok());
    let ids = tok.encode("The capital of Peru is", false).unwrap();
    let opts = Opts { method: Method::Beam { k: 4 }, max_new: 4, ..Opts::default() };
    let t = branch::on_model(&m, &ids, &mut [], &opts, &[], |_| false).unwrap();
    assert_eq!(t.leaves.len(), 4);
    let conts: Vec<Vec<u32>> = t.leaves.iter().map(|l| l.tokens.clone()).collect();
    let lp = align::continuation_logprobs(&m, &ids, &conts, &mut []).unwrap();
    for (l, want) in t.leaves.iter().zip(lp) {
        assert!((l.logp - want).abs() < 1e-3, "{} vs {want}", l.logp);
    }
    // The prompt ran once; each later token once per node that went on.
    let open = t.nodes.iter().skip(1).filter(|n| n.end.is_none()).count();
    assert_eq!(t.forwards, open);
}

#[test]
fn branch_through_the_repl_leaves_the_context_alone() {
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::sync::Arc;

    use model_exper::Session;
    use model_exper::repl::{self, Ctx};
    use serde_json::Value;

    let mut s = Session::new(Arc::new(common::tiny()));
    let mut c = Ctx::new(common::byte_tok(), "test/tiny", false);
    let events: Rc<RefCell<Vec<Value>>> = Rc::default();
    let sink = events.clone();
    repl::set_sink(Some(Box::new(move |ev| sink.borrow_mut().push(ev))));
    repl::exec(&mut s, &mut c, "The capital of Peru").unwrap();
    let before = s.tokens();
    for (line, paths) in [(":branch k=4 len=3 is", 4), (":branch sample n=10 t=2 len=3", 0), (":branch entropy h=0 width=2 leaves=5 min=0 len=4", 5)] {
        events.borrow_mut().clear();
        repl::exec(&mut s, &mut c, line).unwrap();
        assert_eq!(s.tokens(), before, "{line}: the context is unchanged");
        let ev = events.borrow().iter().find(|e| e["t"] == "branch").cloned().expect("a branch event");
        let nodes = ev["nodes"].as_array().unwrap();
        let leaves: Vec<&Value> = nodes.iter().filter(|n| !n["leaf"].is_null()).collect();
        if paths > 0 {
            assert_eq!(leaves.len(), paths, "{line}");
        }
        let w: f64 = leaves.iter().map(|n| n["weight"].as_f64().unwrap()).sum();
        assert!((w - 1.0).abs() < 1e-6, "{line}: weights sum to 1");
        let share: f64 = ev["answers"].as_array().unwrap().iter().map(|a| a["share"].as_f64().unwrap()).sum();
        assert!((share - 1.0).abs() < 1e-6, "{line}: shares sum to 1");
        // Every node but the root hangs off an earlier node.
        assert!(nodes.iter().skip(1).all(|n| n["parent"].as_u64().unwrap() < n["id"].as_u64().unwrap()));
    }
    assert!(repl::exec(&mut s, &mut c, ":branch stop=never").is_err());
    repl::set_sink(None);
}
