//! `:branch`: many continuations of the context at once, as a tree that shares its
//! prefixes ([`crate::branch`]), summed by the answer they come to.

use super::*;
use crate::branch::{self, Method, Opts};

const KEYS: &[&str] = &["k", "n", "t", "h", "width", "leaves", "len", "min", "seed", "stop", "group"];

fn num<T: std::str::FromStr>(o: &HashMap<String, String>, k: &str, d: T) -> Result<T> {
    o.get(k).map_or(Ok(d), |v| v.parse().map_err(|_| anyhow::anyhow!("{k}={v} is not a number")))
}

/// `:branch [beam|sample|entropy] [k=8] [n=32] [t=1] [h=1] [width=3] [leaves=16] [len=12]
/// [min=0.02] [seed=1] [stop=clause|line|end] [group=clause|word|text] [TEXT]`. Options
/// come first; the rest is text to continue after the context (on the copies only).
pub(super) fn exec(s: &mut Session, c: &mut Ctx, args: &str) -> Result<()> {
    let mut method = "beam".to_string();
    let mut o: HashMap<String, String> = HashMap::new();
    let mut words = args.split_whitespace().peekable();
    while let Some(w) = words.peek() {
        if matches!(*w, "beam" | "sample" | "entropy") {
            method = w.to_string();
        } else if let Some((k, v)) = w.split_once('=').filter(|(k, _)| KEYS.contains(k)) {
            o.insert(k.into(), v.into());
        } else {
            break;
        }
        words.next();
    }
    let text = words.collect::<Vec<_>>().join(" ");
    let m = match method.as_str() {
        "beam" => Method::Beam { k: num(&o, "k", 8usize)?.clamp(1, 64) },
        "sample" => Method::Sample { n: num(&o, "n", 32usize)?.clamp(1, 512) },
        _ => Method::Entropy { threshold: num(&o, "h", 1.0f32)?, width: num(&o, "width", 3usize)?.clamp(1, 16), leaves: num(&o, "leaves", 16usize)?.clamp(1, 128) },
    };
    let opts = Opts {
        method: m,
        temperature: num(&o, "t", 1.0f32)?,
        max_new: num(&o, "len", 12usize)?.clamp(1, 64),
        seed: num(&o, "seed", 1u64)?,
        min_p: num(&o, "min", 0.02f32)?,
    };
    let stop = o.get("stop").map_or("clause", String::as_str).to_string();
    let grouping = o.get("group").map_or("clause", String::as_str).to_string();
    ensure!(matches!(stop.as_str(), "clause" | "line" | "end"), "stop=clause, line or end");
    ensure!(matches!(grouping.as_str(), "clause" | "word" | "text"), "group=clause, word or text");
    let extra = if text.is_empty() { vec![] } else { encode_for(s, c, &text)? };
    ensure!(!s.is_empty() || !extra.is_empty(), "the context is empty: give text to continue, or feed something first");
    let tok = &c.tok;
    let done = |p: &[u32]| {
        let t = tok.decode_clean(p).unwrap_or_default();
        match stop.as_str() {
            "clause" => branch::clause_done(&t),
            "line" => t.trim_start().contains('\n'),
            _ => false,
        }
    };
    let tree = branch::on_session(s, &extra, &opts, done)?;
    let text_of = |l: &branch::Leaf| tok.decode_clean(&l.tokens).unwrap_or_default();
    let label = |l: &branch::Leaf| {
        let t = text_of(l);
        match grouping.as_str() {
            "word" => branch::first_word(&t),
            "text" => t.trim().to_string(),
            _ => branch::clause(&t),
        }
    };
    let groups = branch::group(&tree, label);
    // Each leaf's answer, by its group's rank.
    let mut answer_of = vec![usize::MAX; tree.leaves.len()];
    for (gi, g) in groups.iter().enumerate() {
        for &li in &g.leaves {
            answer_of[li] = gi;
        }
    }
    let leaf_of: HashMap<usize, usize> = tree.leaves.iter().enumerate().map(|(i, l)| (l.node, i)).collect();

    let how = match opts.method {
        Method::Beam { k } => format!("beam k={k} t={}", opts.temperature),
        Method::Sample { n } => format!("sample n={n} t={}", opts.temperature),
        Method::Entropy { threshold, width, leaves } => format!("entropy h={threshold} width={width} leaves={leaves}"),
    };
    outln!(
        "{how}: {} paths, {} answers · {} forward passes for {} tokens · the paths found hold p {:.3}",
        tree.leaves.len(),
        groups.len(),
        tree.forwards,
        tree.nodes.len() - 1,
        tree.mass(),
    );
    let share_name = match opts.method {
        Method::Sample { .. } => "draws weighted by p/q",
        Method::Beam { .. } => "p over each path's chance of being drawn",
        Method::Entropy { .. } => "p of the paths found",
    };
    outln!("{}", c.dim(&format!("answers, summed over their phrasings (share: {share_name}; p: summed p of the paths found)")));
    for g in groups.iter().take(12) {
        let best = &tree.leaves[g.leaves[0]];
        outln!(
            "  {:>5}  p {:<7} {:>3} path{}  {:<24} {:?}",
            format!("{:.0}%", 100.0 * g.share),
            format!("{:.3}", g.mass),
            g.leaves.len(),
            if g.leaves.len() == 1 { " " } else { "s" },
            if g.label.is_empty() { "(nothing)".to_string() } else { g.label.clone() },
            text_of(best)
        );
    }
    if groups.len() > 12 {
        outln!("{}", c.dim(&format!("  … {} more", groups.len() - 12)));
    }

    emit(|| {
        let nodes: Vec<Value> = tree
            .nodes
            .iter()
            .enumerate()
            .map(|(i, n)| {
                let leaf = leaf_of.get(&i);
                json!({
                    "id": i,
                    "parent": n.parent,
                    "piece": n.token.map(|t| if n.end == Some(branch::End::Eos) { "⏹".to_string() } else { tok.decode(&[t]).unwrap_or_default() }),
                    "depth": n.depth,
                    "step_p": n.step_p,
                    "p": n.logp.exp(),
                    "entropy": n.entropy,
                    "end": n.end.map(|e| e.name()),
                    "draws": n.draws,
                    "leaf": leaf,
                    "weight": leaf.map(|&l| tree.leaves[l].weight),
                    "answer": leaf.map(|&l| answer_of[l]),
                })
            })
            .collect();
        json!({
            "t": "branch",
            "method": opts.method.name(),
            "how": how,
            "temperature": opts.temperature,
            "text": text,
            "forwards": tree.forwards,
            "mass": tree.mass(),
            "kappa": tree.kappa,
            "nodes": nodes,
            "answers": groups.iter().map(|g| json!({
                "label": g.label, "share": g.share, "mass": g.mass, "paths": g.leaves.len(),
                "best": text_of(&tree.leaves[g.leaves[0]]),
            })).collect::<Vec<_>>(),
        })
    });
    Ok(())
}
