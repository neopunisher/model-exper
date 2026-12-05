//! Many continuations at once, as one tree that shares its prefixes.
//!
//! Greedy decoding gives one answer and hides how much the model believed it. Sampling
//! hotter finds more of what the model might say, but a hot sample's frequency is not
//! the model's probability. Here every path keeps both: log p (temperature 1, the model's
//! own belief) and log q (what the search used to find it), so each path can be
//! weighted back to p. Three ways to grow the tree ([`Method`]):
//!
//! - `Sample`: n draws at temperature T. Draws that pick the same token share a node,
//!   so a common prefix runs once. Each draw is weighted by p/q (importance sampling),
//!   and the weights are normalised.
//! - `Beam`: stochastic beam search (Gumbel-top-k, Kool, van Hoof and Welling 2019):
//!   k distinct sequences, drawn without replacement from the tempered model. Each is
//!   weighted by p over its chance of being in the sample, q = 1 − exp(−exp(φ − κ)), where φ is
//!   its tempered log-probability and κ the (k+1)-th largest perturbed score. Sequences
//!   that end early keep their place, so κ is an approximation there.
//! - `Entropy`: take the likeliest token while the next-token entropy is low, and branch
//!   into the likeliest few only where it is high. Deterministic. Weights are p over
//!   the paths found.
//!
//! [`group`] then sums the paths by the answer they come to. `share` is the summed
//! weight: an estimate of the answer's probability across all its phrasings. `mass` is the
//! summed p of the distinct paths actually found, a lower bound on that probability.
//!
//! The tree is grown by [`grow`] over any state that can be cloned and extended by one
//! token: a bare KV cache ([`on_model`]: a forked cache shares the prefix's tensors) or a
//! session snapshot ([`on_session`]: steering and hooks apply).

use std::collections::BTreeMap;

use anyhow::{Result, ensure};
use candle_core::IndexOp;
use rand::{Rng, SeedableRng, rngs::StdRng};

use crate::hooks::{Hook, Phase};
use crate::kv::{KvCache, Origin, Slot};
use crate::model::Model;
use crate::session::{Session, SlotSpec, Snapshot};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Method {
    /// `n` draws at the temperature, merged where they share a prefix.
    Sample { n: usize },
    /// Gumbel-top-k stochastic beam search: `k` distinct sequences.
    Beam { k: usize },
    /// The likeliest token while the entropy (nats, temperature 1) is under `threshold`.
    /// Above it, up to `width` tokens of at least `min_p` each, and at most `leaves` paths.
    Entropy { threshold: f32, width: usize, leaves: usize },
}

impl Method {
    pub fn name(&self) -> &'static str {
        match self {
            Method::Sample { .. } => "sample",
            Method::Beam { .. } => "beam",
            Method::Entropy { .. } => "entropy",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Opts {
    pub method: Method,
    /// Temperature of the search (Sample and Beam). The weights always refer to p at 1.
    pub temperature: f32,
    /// Longest path, in tokens.
    pub max_new: usize,
    pub seed: u64,
    /// Entropy: the least probability a branch needs.
    pub min_p: f32,
}

impl Default for Opts {
    fn default() -> Self {
        Self { method: Method::Beam { k: 8 }, temperature: 1.0, max_new: 12, seed: 1, min_p: 0.02 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    /// The model chose an end token (not part of the path).
    Eos,
    /// The caller's `done` said the path is complete.
    Done,
    /// It reached `max_new` tokens.
    Length,
}

impl End {
    pub fn name(&self) -> &'static str {
        match self {
            End::Eos => "eos",
            End::Done => "done",
            End::Length => "length",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Node {
    pub parent: Option<usize>,
    /// `None` at the root.
    pub token: Option<u32>,
    pub depth: usize,
    /// Log-probability of the path to here, temperature 1.
    pub logp: f64,
    /// The same at the search's temperature.
    pub logq: f64,
    /// p of this node's token given its parent (temperature 1).
    pub step_p: f64,
    /// Entropy of the next-token distribution here (nats, temperature 1), if expanded.
    pub entropy: Option<f64>,
    pub children: Vec<usize>,
    /// Set on the last node of a path. (Beam: a path that ended and was later pushed out
    /// of the beam keeps this but is not among the leaves.)
    pub end: Option<End>,
    /// Sample: how many draws passed through here.
    pub draws: usize,
}

#[derive(Clone, Debug)]
pub struct Leaf {
    pub node: usize,
    /// The path's tokens (an end token left out).
    pub tokens: Vec<u32>,
    pub logp: f64,
    pub logq: f64,
    /// Normalised: the leaves' weights sum to 1.
    pub weight: f64,
    pub draws: usize,
    pub end: End,
}

#[derive(Clone, Debug)]
pub struct Tree {
    pub nodes: Vec<Node>,
    pub leaves: Vec<Leaf>,
    pub opts: Opts,
    /// One-token forward passes run (the prompt's not counted).
    pub forwards: usize,
    /// Beam: the threshold κ of the last expansion (`None`: nothing was left out).
    pub kappa: Option<f64>,
}

impl Tree {
    /// Total p of the distinct paths found.
    pub fn mass(&self) -> f64 {
        self.leaves.iter().map(|l| l.logp.exp()).sum()
    }
}

fn log_softmax(logits: &[f32], t: f32) -> Vec<f64> {
    let t = t.max(1e-4) as f64;
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let z = logits.iter().map(|&x| ((x as f64 - m) / t).exp()).sum::<f64>().ln();
    logits.iter().map(|&x| (x as f64 - m) / t - z).collect()
}

fn entropy(lp: &[f64]) -> f64 {
    lp.iter().filter(|l| l.is_finite()).map(|&l| -l.exp() * l).sum()
}

/// ln(1 − eˣ) for x ≤ 0.
fn log1mexp(x: f64) -> f64 {
    if x > -std::f64::consts::LN_2 { (-x.exp_m1()).ln() } else { (-x.exp()).ln_1p() }
}

/// A Gumbel(φ) variable `g`, conditioned so the largest of its siblings is `z`, shifted
/// so that largest becomes the parent's `top` (Kool et al. 2019, appendix B).
fn conditional_gumbel(top: f64, z: f64, g: f64) -> f64 {
    let v = top - g + log1mexp(g - z);
    top - v.max(0.0) - (-v.abs()).exp().ln_1p()
}

/// ln of the chance a sequence with tempered log-probability `phi` is in a Gumbel-top-k
/// sample with threshold `kappa`: ln(1 − exp(−exp(φ − κ))).
fn log_inclusion(phi: f64, kappa: f64) -> f64 {
    let a = phi - kappa;
    if a < -30.0 {
        a
    } else if a > 4.0 {
        0.0
    } else {
        (-(-a.exp()).exp_m1()).ln()
    }
}

/// A path still growing: its node, the state after its last token, and the logits there.
struct Open<S> {
    node: usize,
    state: S,
    logits: Vec<f32>,
}

/// A beam entry: its node, its perturbed score G, and its open state if it goes on.
type BeamItem<S> = (usize, f64, Option<Open<S>>);

struct Grower<'a, S, D, E> {
    nodes: Vec<Node>,
    opts: &'a Opts,
    eos: &'a [u32],
    done: D,
    extend: E,
    forwards: usize,
    _s: std::marker::PhantomData<S>,
}

impl<S: Clone, D: FnMut(&[u32]) -> bool, E: FnMut(&S, u32) -> Result<(S, Vec<f32>)>> Grower<'_, S, D, E> {
    fn path(&self, mut n: usize) -> Vec<u32> {
        let mut out = Vec::new();
        while let Some(p) = self.nodes[n].parent {
            if let Some(t) = self.nodes[n].token
                && self.nodes[n].end != Some(End::Eos)
            {
                out.push(t);
            }
            n = p;
        }
        out.reverse();
        out
    }

    /// Add `token` under `parent`, then end the path there or run the token. Returns the
    /// new node and, if it goes on, its open state.
    fn child(&mut self, parent: &Open<S>, token: u32, lp: f64, lq: f64, draws: usize) -> Result<(usize, Option<Open<S>>)> {
        let pn = &self.nodes[parent.node];
        let node = Node {
            parent: Some(parent.node),
            token: Some(token),
            depth: pn.depth + 1,
            logp: pn.logp + lp,
            logq: pn.logq + lq,
            step_p: lp.exp(),
            entropy: None,
            children: Vec::new(),
            end: None,
            draws,
        };
        let id = self.nodes.len();
        self.nodes.push(node);
        self.nodes[parent.node].children.push(id);
        if self.eos.contains(&token) {
            self.nodes[id].end = Some(End::Eos);
            return Ok((id, None));
        }
        let path = self.path(id);
        if (self.done)(&path) {
            self.nodes[id].end = Some(End::Done);
            return Ok((id, None));
        }
        if self.nodes[id].depth >= self.opts.max_new {
            self.nodes[id].end = Some(End::Length);
            return Ok((id, None));
        }
        let (state, logits) = (self.extend)(&parent.state, token)?;
        self.forwards += 1;
        Ok((id, Some(Open { node: id, state, logits })))
    }

    fn sample(&mut self, root: Open<S>, n: usize) -> Result<()> {
        let mut rng = StdRng::seed_from_u64(self.opts.seed);
        self.nodes[0].draws = n;
        let mut stack = vec![root];
        while let Some(o) = stack.pop() {
            let lp = log_softmax(&o.logits, 1.0);
            let lq = log_softmax(&o.logits, self.opts.temperature);
            self.nodes[o.node].entropy = Some(entropy(&lp));
            // This node's draws, each continued by one token from q.
            let mut u: Vec<f64> = (0..self.nodes[o.node].draws).map(|_| rng.random::<f64>()).collect();
            u.sort_by(f64::total_cmp);
            let mut counts: BTreeMap<u32, usize> = BTreeMap::new();
            let (mut acc, mut k) = (0.0, 0);
            let mut last = 0;
            for (i, &l) in lq.iter().enumerate() {
                let q = l.exp();
                if q == 0.0 {
                    continue;
                }
                last = i;
                acc += q;
                while k < u.len() && u[k] < acc {
                    *counts.entry(i as u32).or_default() += 1;
                    k += 1;
                }
            }
            // Rounding can leave the last draw or two past the total.
            if k < u.len() {
                *counts.entry(last as u32).or_default() += u.len() - k;
            }
            for (t, c) in counts {
                let (_, open) = self.child(&o, t, lp[t as usize], lq[t as usize], c)?;
                stack.extend(open);
            }
        }
        Ok(())
    }

    /// Returns κ and the final beam's nodes (a path that ended early and was later
    /// pushed out of the beam keeps its node, but is not in the sample).
    fn beam(&mut self, root: Open<S>, k: usize) -> Result<(Option<f64>, Vec<usize>)> {
        ensure!(k > 0, "beam width 0");
        let mut rng = StdRng::seed_from_u64(self.opts.seed);
        let mut beam: Vec<BeamItem<S>> = vec![(0, 0.0, Some(root))];
        let mut kappa = None;
        while beam.iter().any(|b| b.2.is_some()) {
            enum Cand {
                Keep(usize),
                Child { from: usize, token: u32, lp: f64, lq: f64 },
            }
            let mut cands: Vec<(f64, Cand)> = Vec::new();
            for (bi, (node, g, open)) in beam.iter().enumerate() {
                let Some(o) = open else {
                    cands.push((*g, Cand::Keep(bi)));
                    continue;
                };
                let lp = log_softmax(&o.logits, 1.0);
                let lq = log_softmax(&o.logits, self.opts.temperature);
                self.nodes[*node].entropy = Some(entropy(&lp));
                let phi = self.nodes[*node].logq;
                let perturbed: Vec<f64> = lq
                    .iter()
                    .map(|&l| {
                        let u: f64 = rng.random::<f64>().max(1e-300);
                        phi + l - (-u.ln()).ln()
                    })
                    .collect();
                let z = perturbed.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut kids: Vec<(f64, usize)> =
                    perturbed.iter().enumerate().filter(|(_, x)| x.is_finite()).map(|(i, &x)| (conditional_gumbel(*g, z, x), i)).collect();
                // Only this parent's k + 1 best can matter (k kept, one for κ).
                let m = (k + 1).min(kids.len());
                if m > 0 && m < kids.len() {
                    kids.select_nth_unstable_by(m - 1, |a, b| b.0.total_cmp(&a.0));
                    kids.truncate(m);
                }
                for (gi, i) in kids {
                    cands.push((gi, Cand::Child { from: bi, token: i as u32, lp: lp[i], lq: lq[i] }));
                }
            }
            cands.sort_by(|a, b| b.0.total_cmp(&a.0));
            kappa = cands.get(k).map(|c| c.0);
            cands.truncate(k);
            let mut old: Vec<Option<BeamItem<S>>> = beam.into_iter().map(Some).collect();
            let mut next = Vec::with_capacity(k);
            // Children first, while their parents' states are still here.
            for (g, c) in &cands {
                if let Cand::Child { from, token, lp, lq } = c {
                    let parent = old[*from].as_ref().and_then(|b| b.2.as_ref()).expect("an open parent");
                    let (id, open) = self.child(parent, *token, *lp, *lq, 0)?;
                    next.push((id, *g, open));
                }
            }
            for (_, c) in &cands {
                if let Cand::Keep(bi) = c {
                    next.push(old[*bi].take().expect("kept once"));
                }
            }
            next.sort_by(|a, b| b.1.total_cmp(&a.1));
            beam = next;
        }
        Ok((kappa, beam.iter().map(|b| b.0).collect()))
    }

    fn entropy_branch(&mut self, root: Open<S>, threshold: f32, width: usize, leaves: usize) -> Result<()> {
        let mut level = vec![root];
        let mut paths = 1usize;
        while !level.is_empty() {
            level.sort_by(|a, b| self.nodes[b.node].logp.total_cmp(&self.nodes[a.node].logp));
            let mut next = Vec::new();
            for o in level {
                let lp = log_softmax(&o.logits, 1.0);
                let h = entropy(&lp);
                self.nodes[o.node].entropy = Some(h);
                let mut ranked: Vec<usize> = (0..lp.len()).collect();
                let w = width.max(1).min(ranked.len());
                ranked.select_nth_unstable_by(w - 1, |&a, &b| lp[b].total_cmp(&lp[a]));
                ranked.truncate(w);
                ranked.sort_by(|&a, &b| lp[b].total_cmp(&lp[a]));
                let mut c = if h < threshold as f64 {
                    1
                } else {
                    ranked.iter().filter(|&&i| lp[i].exp() >= self.opts.min_p as f64).count().max(1)
                };
                c = c.min(1 + leaves.saturating_sub(paths));
                paths += c - 1;
                for &t in &ranked[..c] {
                    let (_, open) = self.child(&o, t as u32, lp[t], lp[t], 0)?;
                    next.extend(open);
                }
            }
            level = next;
        }
        Ok(())
    }
}

/// Grow a tree from `root` (a state whose next-token logits are `logits`). `extend`
/// runs one more token on a copy of a state and returns the new state with its logits;
/// `done` says a path (its tokens so far) is complete.
pub fn grow<S: Clone>(
    root: S,
    logits: Vec<f32>,
    opts: &Opts,
    eos: &[u32],
    done: impl FnMut(&[u32]) -> bool,
    extend: impl FnMut(&S, u32) -> Result<(S, Vec<f32>)>,
) -> Result<Tree> {
    ensure!(opts.max_new > 0, "max_new is 0");
    let root_node =
        Node { parent: None, token: None, depth: 0, logp: 0.0, logq: 0.0, step_p: 1.0, entropy: None, children: vec![], end: None, draws: 0 };
    let mut g = Grower { nodes: vec![root_node], opts, eos, done, extend, forwards: 0, _s: std::marker::PhantomData };
    let root = Open { node: 0, state: root, logits };
    let mut kappa = None;
    let mut sample: Option<Vec<usize>> = None;
    match opts.method {
        Method::Sample { n } => {
            ensure!(n > 0 && opts.temperature > 0.0, "sample needs n > 0 and a temperature above 0");
            g.sample(root, n)?
        }
        Method::Beam { k } => {
            ensure!(opts.temperature > 0.0, "beam needs a temperature above 0");
            let (kp, last) = g.beam(root, k)?;
            kappa = kp;
            sample = Some(last);
        }
        Method::Entropy { threshold, width, leaves } => g.entropy_branch(root, threshold, width, leaves.max(1))?,
    }
    let mut leaves: Vec<Leaf> = (0..g.nodes.len())
        .filter(|i| sample.as_ref().is_none_or(|s| s.contains(i)))
        .filter_map(|i| {
            let n = &g.nodes[i];
            n.end.map(|end| Leaf { node: i, tokens: g.path(i), logp: n.logp, logq: n.logq, weight: 0.0, draws: n.draws, end })
        })
        .collect();
    // Unnormalised log weights: p/q per draw (Sample), p over the inclusion chance
    // (Beam), p (Entropy).
    let lw: Vec<f64> = leaves
        .iter()
        .map(|l| match opts.method {
            Method::Sample { .. } => (l.draws as f64).ln() + l.logp - l.logq,
            Method::Beam { .. } => l.logp - kappa.map_or(0.0, |k| log_inclusion(l.logq, k)),
            Method::Entropy { .. } => l.logp,
        })
        .collect();
    let m = lw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let z: f64 = lw.iter().map(|&x| (x - m).exp()).sum();
    for (l, w) in leaves.iter_mut().zip(&lw) {
        l.weight = if z > 0.0 { (w - m).exp() / z } else { 0.0 };
    }
    Ok(Tree { nodes: g.nodes, leaves, opts: opts.clone(), forwards: g.forwards, kappa })
}

/// Grow a tree after `ids` on a fresh cache, with `hooks` on every forward pass (a
/// [`crate::align::Swap`] at a prompt slot acts once, in the prompt). Branches share
/// the prompt's cached keys and values.
pub fn on_model(
    model: &Model,
    ids: &[u32],
    hooks: &mut [&mut dyn Hook],
    opts: &Opts,
    eos: &[u32],
    done: impl FnMut(&[u32]) -> bool,
) -> Result<Tree> {
    ensure!(!ids.is_empty(), "nothing to continue");
    let rows: Vec<Slot> =
        ids.iter().enumerate().map(|(i, &t)| Slot { token: t, pos: i as i64, visible: true, origin: Origin::Prompt, embed: None }).collect();
    let mut cache = KvCache::new(model.n_layers());
    let fwd = model.forward(&model.embed(ids)?, &rows, &cache, Phase::Probe, hooks)?;
    let logits = model.logits(&fwd.hidden.i((0, ids.len() - 1))?)?;
    cache.commit(fwd.kv, rows)?;
    grow(cache, logits, opts, eos, done, |c: &KvCache, t| {
        let mut c = c.clone();
        let rows = vec![Slot { token: t, pos: c.next_pos(), visible: true, origin: Origin::Generated, embed: None }];
        let fwd = model.forward(&model.embed(&[t])?, &rows, &c, Phase::Probe, hooks)?;
        let logits = model.logits(&fwd.hidden.i((0, 0))?)?;
        c.commit(fwd.kv, rows)?;
        Ok((c, logits))
    })
}

/// Grow a tree from the session's context, with `extra` tokens after it (on the copies
/// only). Steering and your hooks apply. The session is left as it was.
pub fn on_session(s: &mut Session, extra: &[u32], opts: &Opts, done: impl FnMut(&[u32]) -> bool) -> Result<Tree> {
    let before = s.snapshot();
    let eos = s.eos.clone();
    let res = (|| {
        if !extra.is_empty() {
            s.feed(extra)?;
        }
        let logits = s.next_logits()?.to_vec();
        let root = s.snapshot();
        grow(root, logits, opts, &eos, done, |st: &Snapshot, t| {
            s.restore(st.clone());
            s.feed_specs(vec![SlotSpec::token(t, Origin::Generated)])?;
            let logits = s.next_logits()?.to_vec();
            Ok((s.snapshot(), logits))
        })
    })();
    s.restore(before);
    res
}

/// Paths that come to the same answer.
#[derive(Clone, Debug)]
pub struct Answer {
    pub label: String,
    /// Summed weight: the estimated probability of this answer, all phrasings together.
    pub share: f64,
    /// Summed p of the distinct paths found (a lower bound on the answer's probability).
    pub mass: f64,
    /// Indices into `tree.leaves`, likeliest first.
    pub leaves: Vec<usize>,
}

/// Group the leaves by `label`, the answer with the largest share first.
pub fn group(tree: &Tree, mut label: impl FnMut(&Leaf) -> String) -> Vec<Answer> {
    let mut by: BTreeMap<String, Answer> = BTreeMap::new();
    for (i, l) in tree.leaves.iter().enumerate() {
        let key = label(l);
        let a = by.entry(key.clone()).or_insert(Answer { label: key, share: 0.0, mass: 0.0, leaves: vec![] });
        a.share += l.weight;
        a.mass += l.logp.exp();
        a.leaves.push(i);
    }
    let mut out: Vec<Answer> = by.into_values().collect();
    for a in &mut out {
        a.leaves.sort_by(|&x, &y| tree.leaves[y].logp.total_cmp(&tree.leaves[x].logp));
    }
    out.sort_by(|a, b| b.share.total_cmp(&a.share).then(b.mass.total_cmp(&a.mass)));
    out
}

fn strip_open(text: &str) -> &str {
    text.trim_start_matches(|c: char| c.is_whitespace() || "\"'“”‘’«»*:-".contains(c))
}

/// An answer as its first clause: up to the first punctuation or line end, in lower
/// case, without a leading article or quotes.
pub fn clause(text: &str) -> String {
    let t = strip_open(text);
    let end = t.find(|c: char| ".,;:!?\n()\"“”".contains(c)).unwrap_or(t.len());
    let mut s = t[..end].trim().to_lowercase();
    for a in ["the ", "a ", "an "] {
        if let Some(r) = s.strip_prefix(a) {
            s = r.to_string();
            break;
        }
    }
    s
}

/// An answer as its first word (after an article), in lower case.
pub fn first_word(text: &str) -> String {
    let c = clause(text);
    c.split_whitespace().next().unwrap_or_default().to_string()
}

/// Is a continuation complete as an answer: has it some text and then a clause end?
pub fn clause_done(text: &str) -> bool {
    let t = strip_open(text);
    t.find(|c: char| ".,;:!?\n()".contains(c)).is_some_and(|i| !t[..i].trim().is_empty())
}
