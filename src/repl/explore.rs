//! Clusters of the canonical space, and points moved around in it:
//!
//!   :canon clusters [K]                      group the known subjects (k-means, K=12)
//!   :canon sample C[~D] [n=N] [t=T] [temp=X] [rel=R] [models=..]
//!                                            points drawn from cluster C (or between C
//!                                            and D at T), and what each model says
//!   :canon point SUBJECT|#C|input|sample [rel=R] [models=..]   pick a point to move
//!   :canon move X Y [Z]                      move it on the map (the rest stays fixed)
//!   :canon nudge toward=C|axis=I|noise=S [step=F] [from=start] | back
//!   :canon walk to=C [steps=N]               walk it to cluster C's centre, and find
//!                                            where each model's answer changes class
//!
//! A point is judged by swapping it (carried into each model) into one prompt of a
//! relation, for a subject outside the point's cluster, and seeing which known
//! subject's answer the model gives; that subject's cluster is the answer's class.

use nalgebra::DVector;
use rand::SeedableRng;
use rand::rngs::StdRng;

use super::*;
use crate::clusters::{self, Clusters};

/// The clusters, the point being moved, and the latest samples.
#[derive(Default)]
pub(super) struct Explore {
    clusters: Option<Clusters>,
    point: Option<Point>,
    samples: Vec<DVector<f64>>,
    draws: u64,
    /// The latest typed or picture input's point (mean over its models).
    pub(super) last_input: Option<DVector<f64>>,
}

struct Point {
    p: DVector<f64>,
    /// Where it started, and that start's cluster.
    p0: DVector<f64>,
    start: usize,
    from: String,
    relation: String,
    x: Fact,
    models: Vec<String>,
}

/// What one model said with a point swapped in.
struct Said {
    model: String,
    text: String,
    /// The known subject of the relation whose answer it gave (nearest the point if
    /// several share it), and that subject's cluster.
    subject: Option<String>,
    cluster: Option<usize>,
    /// It gave the prompt's own answer: the key made no difference.
    own: bool,
    /// Probability of the nearest subject's answer (in the relation) and of the prompt's own.
    p_near: f64,
    p_prompt: f64,
}

impl Said {
    /// The answer's class: the cluster of the subject it names, unless it is the prompt's own.
    fn class(&self) -> Option<usize> {
        if self.own { None } else { self.cluster }
    }
    fn json(&self) -> Value {
        json!({"model": self.model, "text": self.text, "subject": self.subject, "cluster": self.class().map(|q| q + 1), "own": self.own,
            "p_near": (self.p_near * 1000.0).round() / 1000.0, "p_prompt": (self.p_prompt * 1000.0).round() / 1000.0})
    }
    fn short(&self) -> String {
        let t: String = self.text.trim().chars().take(24).collect();
        match (self.subject.as_deref(), self.class()) {
            _ if self.own => format!("{} {t:?} (the prompt's own)", self.model),
            (Some(s), Some(q)) => format!("{} {t:?} ({s}, {})", self.model, q + 1),
            _ => format!("{} {t:?} (no known answer)", self.model),
        }
    }
}

impl Explore {
    /// Forget the point, the samples and the latest input; the clusters stay (they are
    /// fitted on the known subjects, not on inputs).
    pub(super) fn clear(&mut self) {
        *self = Explore { clusters: self.clusters.take(), draws: self.draws, ..Default::default() };
    }
}

const DEFAULT_K: usize = 12;

fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

/// The clusters, fitted on first use (or again with another k).
pub(super) fn ensure_clusters(cs: &mut CanonState, k: Option<usize>) -> Result<()> {
    let atlas = cs.atlas.as_ref().context("no map of known subjects for this space")?;
    let have = cs.explore.clusters.as_ref().map(|c| c.clusters.len());
    let want = k.or(have).unwrap_or(DEFAULT_K);
    if have != Some(want) {
        let cl = Clusters::fit(atlas, want, 1)?;
        // A point picked up before keeps its place; its cluster is renumbered.
        if let Some(pt) = cs.explore.point.as_mut() {
            pt.start = cl.of(&pt.p0).0;
        }
        cs.explore.clusters = Some(cl);
    }
    Ok(())
}

/// The cluster a point falls in, 1-based, for events about inputs (once clusters exist).
pub(super) fn cluster_tag(cs: &CanonState, p: &DVector<f64>) -> Value {
    cs.explore.clusters.as_ref().map_or(Value::Null, |c| json!(c.of(p).0 + 1))
}

/// For the page's state: how many clusters, and whether there is a point to move.
pub(super) fn summary(cs: &CanonState) -> Value {
    json!({"k": cs.explore.clusters.as_ref().map(|c| c.clusters.len()), "point": cs.explore.point.is_some(), "samples": cs.explore.samples.len()})
}

/// The page's picture of the clusters.
pub(super) fn clusters_json(cs: &CanonState) -> Value {
    let (Some(cl), Some(a)) = (&cs.explore.clusters, &cs.atlas) else { return Value::Null };
    json!({
        "t": "canon_clusters",
        "k": cl.clusters.len(),
        "cohesion": round3(cl.cohesion),
        "assign": cl.assign.iter().map(|q| q + 1).collect::<Vec<_>>(),
        "clusters": cl.clusters.iter().enumerate().map(|(q, c)| json!({
            "id": q + 1,
            "label": c.label,
            "size": c.members.len(),
            "relations": c.relations,
            "top": clusters::distinct_subjects(a, &c.members, 8),
            "members": c.members,
            "spread": round3(c.spread),
        })).collect::<Vec<_>>(),
    })
}

/// The models to ask: `models=a,b|all`, or the running one.
pub(super) fn pick_models(cs: &CanonState, model_name: &str, spec: Option<&str>) -> Result<Vec<String>> {
    let all: Vec<String> = cs.space.views.iter().map(|v| v.name.clone()).collect();
    let names: Vec<String> = match spec {
        Some("all") => all.clone(),
        Some(list) => list.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect(),
        None => vec![cs.space.view_for_repo(model_name).map(|v| v.name.clone()).with_context(|| {
            format!("{model_name} is not in the canonical space: pass models=NAME,.. ({})", all.join(", "))
        })?],
    };
    for n in &names {
        ensure!(all.contains(n), "no model {n:?} in the space: one of {}", all.join(", "));
    }
    Ok(names)
}

/// The running model's tokenizer, or another model's.
enum TokRef<'a> {
    Here(&'a Tok),
    Probe(Arc<Tok>),
}

impl TokRef<'_> {
    fn get(&self) -> &Tok {
        match self {
            TokRef::Here(t) => t,
            TokRef::Probe(t) => t,
        }
    }
}

/// A model and its tokenizer and stop tokens: the running one, or another loaded on demand.
fn runner<'a>(cs: &mut CanonState, s: &Session, tok: &'a Tok, current: Option<&str>, name: &str) -> Result<(Arc<Model>, TokRef<'a>, Vec<u32>)> {
    if Some(name) == current {
        return Ok((s.model().clone(), TokRef::Here(tok), s.eos.clone()));
    }
    let (m, t) = canon_probe(cs, s, name)?;
    let eos = t.eos.clone();
    Ok((m, TokRef::Probe(t), eos))
}

/// The prompt a point is judged in: a fact of `relation` whose subject is in none of the
/// clusters `away` and far from the first (so their answers differ from the prompt's
/// own), that every model in `models` can read.
fn prompt_for(cs: &mut CanonState, s: &Session, tok: &Tok, current: Option<&str>, models: &[String], relation: &str, away: &[usize]) -> Result<Fact> {
    let atlas = cs.atlas.clone().context("no map")?;
    let cl = cs.explore.clusters.as_ref().context("no clusters")?;
    let q = away[0];
    let dir = cl.dirs.column(q).into_owned();
    let mut cands: Vec<(usize, f64)> = (0..atlas.entries.len())
        .filter(|&j| atlas.entries[j].relation == relation)
        .map(|j| (j, (atlas.points.column(j) - &atlas.centre).normalize().dot(&dir)))
        .collect();
    // Outside those clusters first, farthest first; if the relation lies wholly inside
    // them, its member farthest from the first cluster's centre.
    cands.sort_by(|a, b| (away.contains(&cl.assign[a.0]), a.1).partial_cmp(&(away.contains(&cl.assign[b.0]), b.1)).unwrap());
    let toks: Vec<TokRef> = models.iter().map(|m| runner(cs, s, tok, current, m).map(|r| r.1)).collect::<Result<_>>()?;
    cands
        .iter()
        .map(|&(j, _)| atlas.entries[j].fact())
        .find(|f| toks.iter().all(|t| crate::align::encode(t.get(), f).ok().flatten().is_some()))
        .with_context(|| format!("no {relation} prompt that every model can read (cluster {})", q + 1))
}

/// Swap `p` into `x`'s prompt in each model and see which known subject's answer each gives.
#[allow(clippy::too_many_arguments)]
fn judge_point(cs: &mut CanonState, s: &Session, tok: &Tok, current: Option<&str>, models: &[String], p: &DVector<f64>, x: &Fact, relation: &str) -> Result<Vec<Said>> {
    let atlas = cs.atlas.clone().context("no map")?;
    let yi = atlas.nearest(p, 1, Some(relation)).first().map(|x| x.0).context("no subjects in this relation")?;
    let y = atlas.entries[yi].fact();
    let mut out = Vec::new();
    for name in models {
        let view = cs.space.view(name).context("no such model")?.clone();
        let (model, t, eos) = runner(cs, s, tok, current, name)?;
        let key = view.from_canonical(p);
        let row = canonical::trials(&model, t.get(), &eos, x, &y, view.block, vec![("point".into(), Some(key))], 10)?.remove(0);
        // The known subject of the relation whose answer comes first in the reply (of
        // several with the same answer, the one nearest the point).
        let mut hit: Option<(usize, usize)> = None;
        for (j, _) in atlas.nearest(p, atlas.entries.len(), Some(relation)) {
            if let Some(at) = atlas.entries[j].answers.iter().filter_map(|a| named_at(&row.text, a)).min()
                && hit.is_none_or(|(_, b)| at < b)
            {
                hit = Some((j, at));
            }
        }
        let cl = cs.explore.clusters.as_ref().unwrap();
        out.push(Said {
            model: name.clone(),
            text: row.text,
            subject: hit.map(|(j, _)| atlas.entries[j].subject.clone()),
            cluster: hit.map(|(j, _)| cl.assign[j]),
            own: row.says_prompt,
            p_near: row.p_key,
            p_prompt: row.p_prompt,
        });
    }
    Ok(out)
}

/// Where `answer` first appears in `text` as whole words (case ignored), as a byte offset.
pub(super) fn named_at(text: &str, answer: &str) -> Option<usize> {
    let (t, a) = (text.to_lowercase(), answer.to_lowercase());
    if a.trim().is_empty() {
        return None;
    }
    let word = |c: Option<char>| c.is_some_and(|c| c.is_alphanumeric());
    let mut from = 0;
    while let Some(i) = t[from..].find(&a) {
        let at = from + i;
        if !word(t[..at].chars().next_back()) && !word(t[at + a.len()..].chars().next()) {
            return Some(at);
        }
        from = at + a.len().max(1);
        while !t.is_char_boundary(from) {
            from += 1;
        }
    }
    None
}

/// Where a point is: map coordinates, its cluster, its nearest known subjects.
fn place(cs: &CanonState, p: &DVector<f64>) -> Value {
    let atlas = cs.atlas.as_ref().unwrap();
    let cl = cs.explore.clusters.as_ref().unwrap();
    let (q, cos) = cl.of(p);
    let near: Vec<Value> = atlas
        .nearest(p, 4, None)
        .into_iter()
        .map(|(j, c)| json!({"subject": atlas.entries[j].subject, "relation": atlas.entries[j].relation, "cos": round3(c), "i": j}))
        .collect();
    json!({"xyz": atlas.project(p).map(round3), "cluster": q + 1, "cluster_cos": round3(cos), "near": near})
}

/// Options anywhere on the line (for commands whose positional parts come first).
fn options_anywhere(args: &str, keys: &[&str]) -> (HashMap<String, String>, Vec<String>) {
    let mut opts = HashMap::new();
    let mut rest = Vec::new();
    for w in args.split_whitespace() {
        match w.split_once('=') {
            Some((k, v)) if keys.contains(&k) => {
                opts.insert(k.to_string(), v.to_string());
            }
            _ => rest.push(w.to_string()),
        }
    }
    (opts, rest)
}

fn cluster_id(cl: &Clusters, s: &str) -> Result<usize> {
    let q: usize = s.trim_start_matches('#').parse().with_context(|| format!("{s:?} is not a cluster number"))?;
    ensure!(q >= 1 && q <= cl.clusters.len(), "clusters are numbered 1 to {}", cl.clusters.len());
    Ok(q - 1)
}

fn f64_opt(opts: &HashMap<String, String>, k: &str, default: f64) -> Result<f64> {
    opts.get(k).map_or(Ok(default), |v| v.parse().with_context(|| format!("{k}={v} is not a number")))
}

/// `:canon clusters | sample | point | move | nudge | walk`.
pub(super) fn exec(s: &mut Session, c: &mut Ctx, sub: &str, args: &str) -> Result<()> {
    let model_name = c.model_name.clone();
    let cs = c.canon.as_mut().unwrap();
    let tok = &c.tok;
    let current = cs.space.view_for_repo(&model_name).map(|v| v.name.clone());
    let current = current.as_deref();
    match sub {
        "clusters" => {
            let k = match args.trim() {
                "" => None,
                a => Some(a.parse::<usize>().with_context(|| format!(":canon clusters [K]: {a:?} is not a number"))?),
            };
            ensure_clusters(cs, k)?;
            let a = cs.atlas.as_ref().unwrap();
            let cl = cs.explore.clusters.as_ref().unwrap();
            outln!("{} clusters of {} known subjects (k-means on cosine; mean cosine to their centre {:.2})", cl.clusters.len(), a.entries.len(), cl.cohesion);
            for (q, k) in cl.clusters.iter().enumerate() {
                let rels: Vec<String> = k.relations.iter().take(3).map(|(r, n)| format!("{} {}%", r.replace('_', " "), 100 * n / k.members.len())).collect();
                outln!("  {:>2} {:<4} {:<34} {}", q + 1, k.members.len(), rels.join(", "), clusters::distinct_subjects(a, &k.members, 5).join(", "));
            }
            let v = clusters_json(cs);
            emit(|| v);
        }
        "sample" => {
            ensure_clusters(cs, None)?;
            let (opts, rest) = options_anywhere(args, &["n", "t", "temp", "rel", "models"]);
            let spec = rest.first().context(":canon sample CLUSTER[~CLUSTER] [n=N] [t=T] [temp=X] [rel=R] [models=..]")?;
            let cl = cs.explore.clusters.as_ref().unwrap();
            let (qa, qb) = match spec.split_once('~') {
                Some((a, b)) => (cluster_id(cl, a)?, Some(cluster_id(cl, b)?)),
                None => (cluster_id(cl, spec)?, None),
            };
            let n = f64_opt(&opts, "n", 5.0)?.clamp(1.0, 50.0) as usize;
            let t = f64_opt(&opts, "t", 0.5)?;
            let temp = f64_opt(&opts, "temp", 1.0)?;
            let relation = opts.get("rel").cloned().unwrap_or_else(|| cl.clusters[qa].relations[0].0.clone());
            let models = pick_models(cs, &model_name, opts.get("models").map(String::as_str))?;
            let away: Vec<usize> = std::iter::once(qa).chain(qb).collect();
            let x = prompt_for(cs, s, tok, current, &models, &relation, &away)?;
            let atlas = cs.atlas.clone().unwrap();
            // Chance: the share of the relation's subjects in the cluster (a model that
            // ignored the key but named some subject of the relation at random).
            let cl = cs.explore.clusters.as_ref().unwrap();
            let in_rel: Vec<usize> = (0..atlas.entries.len()).filter(|&j| atlas.entries[j].relation == relation).collect();
            let chance = in_rel.iter().filter(|&&j| cl.assign[j] == qa).count() as f64 / in_rel.len().max(1) as f64;
            cs.explore.draws += 1;
            let mut rng = StdRng::seed_from_u64(1000 + cs.explore.draws);
            let what = match qb {
                Some(b) => format!("between clusters {} and {} at t {t}", qa + 1, b + 1),
                None => format!("from cluster {} ({})", qa + 1, cl.clusters[qa].label),
            };
            outln!("{n} points drawn {what}{}, each swapped into {:?} ({} is the prompt's own answer)", if temp != 1.0 { format!(", spread ×{temp}") } else { String::new() }, x.prompt, x.answers[0]);
            let mut samples = Vec::new();
            let mut hits = vec![0usize; models.len()];
            let mut named = vec![0usize; models.len()];
            let mut points = Vec::new();
            // Per sample, per model: the known subject it named (not the prompt's own).
            let mut named_subj: Vec<Vec<Option<String>>> = Vec::new();
            for i in 0..n {
                let cl = cs.explore.clusters.as_ref().unwrap();
                let za = cl.sample(qa, temp, &mut rng);
                let z = match qb {
                    Some(b) => &za * (1.0 - t) + cl.sample(b, temp, &mut rng) * t,
                    None => za,
                };
                let said = judge_point(cs, s, tok, current, &models, &z, &x, &relation)?;
                let at = place(cs, &z);
                for (m, w) in said.iter().enumerate() {
                    hits[m] += (w.class() == Some(qa)) as usize;
                    named[m] += w.class().is_some() as usize;
                }
                outln!("  {:>2} lands in {} near {} · {}", i + 1, at["cluster"], at["near"][0]["subject"].as_str().unwrap_or(""), said.iter().map(Said::short).collect::<Vec<_>>().join(" · "));
                samples.push(json!({"at": at, "said": said.iter().map(Said::json).collect::<Vec<_>>()}));
                named_subj.push(said.iter().map(|w| w.class().and(w.subject.clone())).collect());
                points.push(z);
            }
            let rate: Vec<Value> = (0..models.len())
                .map(|m| json!({"model": models[m], "in_class": hits[m], "named": named[m], "n": n}))
                .collect();
            outln!(
                "  named a known {} subject (not the prompt's own): {}; of those, from cluster {}: {} (chance {:.0}%: the cluster's share of the {} subjects)",
                relation.replace('_', " "),
                (0..models.len()).map(|m| format!("{} {}/{n}", models[m], named[m])).collect::<Vec<_>>().join(", "),
                qa + 1,
                (0..models.len()).map(|m| format!("{} {}/{}", models[m], hits[m], named[m])).collect::<Vec<_>>().join(", "),
                100.0 * chance,
                relation.replace('_', " ")
            );
            // The same canonical point in every model: how often do two models name the
            // same subject? Chance: one model's answer on sample i against the other's on
            // sample j ≠ i (the same answer habits, a different point).
            let agree = agreement(&models, &named_subj);
            for a in &agree {
                outln!(
                    "  {} and {} both named one on {}: the same subject {} ({:.0}%; shuffled {:.0}%)",
                    a["a"].as_str().unwrap(), a["b"].as_str().unwrap(), a["both"], a["same"],
                    100.0 * a["same"].as_f64().unwrap() / a["both"].as_f64().unwrap().max(1.0),
                    100.0 * a["chance"].as_f64().unwrap()
                );
            }
            cs.explore.samples = points;
            let v = json!({"t": "canon_samples", "cluster": qa + 1, "other": qb.map(|b| b + 1), "t_mix": t, "temp": temp, "relation": relation,
                "prompt": {"subject": x.subject, "prompt": x.prompt, "answer": x.answers[0]}, "chance": round3(chance), "samples": samples, "rate": rate, "agree": agree});
            emit(|| v);
        }
        "point" => {
            ensure_clusters(cs, None)?;
            let (opts, rest) = options_anywhere(args, &["rel", "models"]);
            let spec = rest.join(" ");
            let atlas = cs.atlas.clone().unwrap();
            if spec == "back" {
                let pt = cs.explore.point.as_mut().context("no point yet: :canon point SUBJECT|#C|input|sample")?;
                pt.p = pt.p0.clone();
            } else {
                let (p, from) = if let Some(q) = spec.strip_prefix('#') {
                    let q = cluster_id(cs.explore.clusters.as_ref().unwrap(), q)?;
                    (cs.explore.clusters.as_ref().unwrap().clusters[q].mean.clone(), format!("the centre of cluster {}", q + 1))
                } else if spec == "input" {
                    (cs.explore.last_input.clone().context("no input placed yet")?, "the latest input".to_string())
                } else if let Some(i) = spec.strip_prefix("sample") {
                    let i: usize = if i.is_empty() { cs.explore.samples.len() } else { i.parse().context(":canon point sampleN")? };
                    ensure!(i >= 1 && i <= cs.explore.samples.len(), "no sample {i} (there are {})", cs.explore.samples.len());
                    (cs.explore.samples[i - 1].clone(), format!("sample {i}"))
                } else {
                    let (rel, subj) = match spec.split_once('/') {
                        Some((r, x)) => (Some(r.trim()), x.trim()),
                        None => (None, spec.trim()),
                    };
                    ensure!(!subj.is_empty(), ":canon point SUBJECT|RELATION/SUBJECT|#C|input|sample[N]|back");
                    let j = (0..atlas.entries.len())
                        .find(|&j| atlas.entries[j].subject.eq_ignore_ascii_case(subj) && rel.is_none_or(|r| atlas.entries[j].relation == r))
                        .with_context(|| format!("no known subject {spec:?}"))?;
                    (atlas.points.column(j).into_owned(), format!("{}/{}", atlas.entries[j].relation, atlas.entries[j].subject))
                };
                let cl = cs.explore.clusters.as_ref().unwrap();
                let start = cl.of(&p).0;
                let relation = opts.get("rel").cloned().unwrap_or_else(|| {
                    // A subject's own relation; otherwise its cluster's commonest.
                    spec.split_once('/').map(|(r, _)| r.to_string()).or_else(|| {
                        let near = atlas.nearest(&p, 1, None);
                        near.first().filter(|x| x.1 > 0.999).map(|x| atlas.entries[x.0].relation.clone())
                    }).unwrap_or_else(|| cl.clusters[start].relations[0].0.clone())
                });
                let models = pick_models(cs, &model_name, opts.get("models").map(String::as_str))?;
                let x = prompt_for(cs, s, tok, current, &models, &relation, &[start])?;
                cs.explore.point = Some(Point { p: p.clone(), p0: p, start, from, relation, x, models });
            }
            report_point(cs, s, tok, current, "point")?;
        }
        "move" => {
            ensure_clusters(cs, None)?;
            let to: Vec<f64> = args.split_whitespace().map(|w| w.parse::<f64>()).collect::<std::result::Result<_, _>>().context(":canon move X Y [Z] (map coordinates)")?;
            ensure!((1..=3).contains(&to.len()), ":canon move X Y [Z] (map coordinates)");
            let atlas = cs.atlas.clone().unwrap();
            let pt = cs.explore.point.as_mut().context("no point yet: :canon point SUBJECT|#C|input|sample")?;
            pt.p = clusters::moved_to(&atlas.axes, &atlas.centre, &pt.p, &to);
            report_point(cs, s, tok, current, "move")?;
        }
        "nudge" => {
            ensure_clusters(cs, None)?;
            let (opts, rest) = options_anywhere(args, &["toward", "axis", "noise", "step", "from"]);
            let atlas = cs.atlas.clone().unwrap();
            if rest.first().map(String::as_str) == Some("back") {
                let pt = cs.explore.point.as_mut().context("no point yet")?;
                pt.p = pt.p0.clone();
            } else {
                cs.explore.draws += 1;
                let mut rng = StdRng::seed_from_u64(5000 + cs.explore.draws);
                let cl = cs.explore.clusters.as_ref().unwrap();
                let pt = cs.explore.point.as_ref().context("no point yet: :canon point SUBJECT|#C|input|sample")?;
                let spread = cl.clusters[pt.start].spread;
                // from=start: step from where the point started, not from where it is.
                let base = if opts.get("from").map(String::as_str) == Some("start") { pt.p0.clone() } else { pt.p.clone() };
                let p = if let Some(q) = opts.get("toward") {
                    let q = cluster_id(cl, q)?;
                    let step = f64_opt(&opts, "step", 0.1)?;
                    &base + (&cl.clusters[q].mean - &base) * step
                } else if let Some(i) = opts.get("axis") {
                    let i: usize = i.parse().context("axis=1, 2 or 3")?;
                    ensure!((1..=3).contains(&i), "axis=1, 2 or 3 (the map's axes)");
                    let mut d = [0.0; 3];
                    d[i - 1] = f64_opt(&opts, "step", 0.25)?;
                    clusters::moved(&atlas.axes, &base, d)
                } else if let Some(sz) = opts.get("noise") {
                    let sz: f64 = sz.parse().context("noise=SIZE, in units of the starting cluster's spread")?;
                    &base + clusters::random_direction(base.len(), &mut rng) * (sz * spread)
                } else {
                    bail!(":canon nudge toward=C [step=F] | axis=1|2|3 [step=F] | noise=SIZE [from=start] | back");
                };
                cs.explore.point.as_mut().unwrap().p = p;
            }
            report_point(cs, s, tok, current, "nudge")?;
        }
        "walk" => {
            ensure_clusters(cs, None)?;
            let (opts, _) = options_anywhere(args, &["to", "steps"]);
            let cl = cs.explore.clusters.as_ref().unwrap();
            let to = cluster_id(cl, opts.get("to").context(":canon walk to=C [steps=N]")?)?;
            let steps = f64_opt(&opts, "steps", 10.0)?.clamp(1.0, 40.0) as usize;
            let pt = cs.explore.point.as_ref().context("no point yet: :canon point SUBJECT|#C|input|sample")?;
            let (p0, goal, relation, models, start, from) = (pt.p.clone(), cl.clusters[to].mean.clone(), pt.relation.clone(), pt.models.clone(), pt.start, pt.from.clone());
            let spread = cl.clusters[start].spread;
            let label = cl.clusters[to].label.clone();
            // A prompt whose own answer is in neither cluster.
            let x = prompt_for(cs, s, tok, current, &models, &relation, &[start, to])?;
            let dist = (&goal - &p0).norm();
            outln!("walking from {from} to the centre of cluster {} ({label}) in {steps} steps, {:.2} apart ({:.1}× cluster {}'s spread), in {:?}",
                to + 1, dist, dist / spread, start + 1, x.prompt);
            let mut rows = Vec::new();
            let mut first: Vec<Option<usize>> = vec![None; models.len()];
            let mut flip: Vec<Option<f64>> = vec![None; models.len()];
            let mut reach: Vec<Option<f64>> = vec![None; models.len()];
            for i in 0..=steps {
                let t = i as f64 / steps as f64;
                let z = &p0 + (&goal - &p0) * t;
                let said = judge_point(cs, s, tok, current, &models, &z, &x, &relation)?;
                for (m, w) in said.iter().enumerate() {
                    if i == 0 {
                        first[m] = w.class();
                    } else if flip[m].is_none() && w.class() != first[m] {
                        flip[m] = Some(t);
                    }
                    if reach[m].is_none() && w.class() == Some(to) {
                        reach[m] = Some(t);
                    }
                }
                let at = place(cs, &z);
                outln!("  t {t:.2} · in {} · {}", at["cluster"], said.iter().map(Said::short).collect::<Vec<_>>().join(" · "));
                rows.push(json!({"t": round3(t), "at": at, "said": said.iter().map(Said::json).collect::<Vec<_>>()}));
            }
            let fmt = |v: &Option<f64>| v.map_or("never".to_string(), |t| format!("t {t:.2} ({:.1}× spread)", t * dist / spread));
            for (m, name) in models.iter().enumerate() {
                outln!("  {name}: first answer outside its starting class at {}; first answer from cluster {} at {}", fmt(&flip[m]), to + 1, fmt(&reach[m]));
            }
            let v = json!({"t": "canon_walk", "from": from, "start": start + 1, "start_class": first.iter().map(|q| q.map(|q| q + 1)).collect::<Vec<_>>(), "to": to + 1, "distance": round3(dist), "spread": round3(spread), "prompt": x.prompt, "relation": relation,
                "steps": rows, "models": models.iter().enumerate().map(|(m, n)| json!({"model": n, "flip": flip[m].map(round3), "reach": reach[m].map(round3)})).collect::<Vec<_>>()});
            emit(|| v);
        }
        _ => unreachable!(),
    }
    Ok(())
}

/// For each pair of models: samples where both named a known subject, how many of those
/// are the same subject, and the same rate between different samples (chance).
pub(super) fn agreement(models: &[String], named: &[Vec<Option<String>>]) -> Vec<Value> {
    let mut out = Vec::new();
    for a in 0..models.len() {
        for b in a + 1..models.len() {
            let (mut both, mut same) = (0usize, 0usize);
            let (mut pairs, mut hits) = (0usize, 0usize);
            for (i, x) in named.iter().enumerate() {
                if let (Some(p), Some(q)) = (&x[a], &x[b]) {
                    both += 1;
                    same += (p == q) as usize;
                }
                for (j, y) in named.iter().enumerate() {
                    if let (true, Some(p), Some(q)) = (i != j, &x[a], &y[b]) {
                        pairs += 1;
                        hits += (p == q) as usize;
                    }
                }
            }
            out.push(json!({"a": models[a], "b": models[b], "both": both, "same": same, "chance": round3(hits as f64 / pairs.max(1) as f64)}));
        }
    }
    out
}

/// Judge the point where it is now and tell the page.
fn report_point(cs: &mut CanonState, s: &Session, tok: &Tok, current: Option<&str>, how: &str) -> Result<()> {
    let pt = cs.explore.point.as_ref().unwrap();
    let (p, p0, x, relation, models, start, from) = (pt.p.clone(), pt.p0.clone(), pt.x.clone(), pt.relation.clone(), pt.models.clone(), pt.start, pt.from.clone());
    let said = judge_point(cs, s, tok, current, &models, &p, &x, &relation)?;
    let at = place(cs, &p);
    let spread = cs.explore.clusters.as_ref().unwrap().clusters[start].spread;
    let moved = (&p - &p0).norm();
    outln!("{from}{} · in cluster {} near {} · in {:?}: {}",
        if moved > 1e-9 { format!(", moved {moved:.2} ({:.1}× cluster {}'s spread)", moved / spread, start + 1) } else { String::new() },
        at["cluster"], at["near"][0]["subject"].as_str().unwrap_or(""), x.prompt, said.iter().map(Said::short).collect::<Vec<_>>().join(" · "));
    let v = json!({"t": "canon_point", "how": how, "from": from, "start": start + 1, "at": at, "origin": cs.atlas.as_ref().unwrap().project(&p0).map(round3),
        "moved": round3(moved), "spread": round3(spread), "relation": relation, "prompt": {"subject": x.subject, "prompt": x.prompt, "answer": x.answers[0]},
        "said": said.iter().map(Said::json).collect::<Vec<_>>()});
    emit(|| v);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{agreement, named_at};

    #[test]
    fn answers_are_found_as_whole_words() {
        assert_eq!(named_at(" Paris, and the capital of", "Paris"), Some(1));
        assert_eq!(named_at(" called Asunción.", "asunción"), Some(8));
        assert_eq!(named_at(" Parisian cafés", "Paris"), None);
        assert_eq!(named_at(" Oslo is not Osl", "Osl"), Some(13));
        // The earliest whole-word match wins.
        assert_eq!(named_at(" Lima, then Lima", "Lima"), Some(1));
        assert_eq!(named_at(" Lima", " "), None);
        assert_eq!(named_at("", "Lima"), None);
    }

    #[test]
    fn agreement_counts_pairs_and_a_shuffled_baseline() {
        let m = vec!["a".to_string(), "b".to_string()];
        let s = |x: &str| Some(x.to_string());
        // Sample 1: both say Paris; 2: Rome vs Paris; 3: only a names one.
        let named = vec![vec![s("Paris"), s("Paris")], vec![s("Rome"), s("Paris")], vec![s("Oslo"), None]];
        let v = agreement(&m, &named);
        assert_eq!((v[0]["both"].as_u64(), v[0]["same"].as_u64()), (Some(2), Some(1)));
        // Shuffled pairs with both named: (1,2) Paris/Paris, (2,1) Rome/Paris, (3,1) Oslo/Paris, (3,2) Oslo/Paris.
        assert_eq!(v[0]["chance"].as_f64(), Some(0.25));
    }
}
