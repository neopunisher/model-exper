//! `:canon spell`: the same characters as different tokens. A subject is read in its
//! relation's prompt with its name written as tokens several ways: the tokenizer's own,
//! two halves, letter by letter, and some drawn uniformly from every way the model's
//! vocabulary can spell it ([`crate::encodings`]). Does the key land on the same point
//! of the canonical space, and does the model still read it as the same subject?
//!
//! `:ways TEXT` counts those ways.

use super::*;
use crate::encodings::{self, Vocab};
use rand::{SeedableRng, rngs::StdRng};

/// Fixed ways to cut `u` (the subject with its leading space, if any): (name, pieces).
/// A leading space stays on the first piece, as a tokenizer would have it.
pub(super) fn cuts(u: &str) -> Vec<(String, Vec<String>)> {
    let ch: Vec<char> = u.chars().collect();
    // Cut points between characters; never right after a leading space.
    let lead = ch.first() == Some(&' ');
    let ok: Vec<usize> = (1..ch.len()).filter(|&i| !(lead && i == 1)).collect();
    let piece = |at: &[usize]| -> Vec<String> {
        let mut out = Vec::new();
        let mut from = 0;
        for &i in at.iter().chain(std::iter::once(&ch.len())) {
            out.push(ch[from..i].iter().collect());
            from = i;
        }
        out
    };
    let mut out = vec![("own".to_string(), vec![u.to_string()])];
    if let Some(&mid) = ok.get(ok.len() / 2) {
        out.push(("halves".into(), piece(&[mid])));
    }
    out.push(("letters".into(), piece(&ok)));
    out
}

/// The subject's spellings for one model: (name, its token ids), the tokenizer's own
/// first, then the fixed cuts (each piece tokenized on its own), then `random` drawn
/// uniformly from every spelling, without repeats.
fn spellings(tok: &Tok, u: &str, random: usize) -> Result<Vec<(String, Vec<u32>)>> {
    let mut out: Vec<(String, Vec<u32>)> = Vec::new();
    let add = |name: String, ids: Vec<u32>, out: &mut Vec<(String, Vec<u32>)>| {
        if !ids.is_empty() && !out.iter().any(|x| x.1 == ids) {
            out.push((name, ids));
        }
    };
    for (name, pieces) in cuts(u) {
        let mut ids = Vec::new();
        for p in &pieces {
            ids.extend(tok.encode(p, false)?);
        }
        add(name, ids, &mut out);
    }
    let v = Vocab::new(tok);
    let mut rng = StdRng::seed_from_u64(7);
    let mut r = 0;
    for _ in 0..random * 10 {
        if r == random {
            break;
        }
        let ids = encodings::sample(&v, u, &mut rng)?;
        if !out.iter().any(|x| x.1 == ids) {
            r += 1;
            add(format!("random {r}"), ids, &mut out);
        }
    }
    Ok(out)
}

pub(super) fn exec(s: &mut Session, c: &mut Ctx, args: &str) -> Result<()> {
    let mut rel: Option<String> = None;
    let mut models: Option<String> = None;
    let mut random = 3usize;
    let mut rest = args.trim();
    loop {
        let (w, r) = word(rest);
        match w.split_once('=') {
            Some(("rel", v)) => rel = Some(v.to_string()),
            Some(("models", v)) => models = Some(v.to_string()),
            Some(("random", v)) => random = v.parse().context("random=N")?,
            _ => break,
        }
        rest = r.trim();
    }
    let text = rest.trim();
    ensure!(!text.is_empty(), ":canon spell [rel=RELATION] [models=a,b|all] [random=N] SUBJECT");
    let model_name = c.model_name.clone();
    let cs = c.canon.as_mut().unwrap();
    let atlas = cs.atlas.clone().context("no map of known subjects for this space")?;
    let current = cs.space.view_for_repo(&model_name).map(|v| v.name.clone());
    // The relation: given, or the subject's own if it is a known one.
    let known = canon_fact(&cs.facts, text, rel.as_deref()).ok().map(|i| cs.facts[i].clone());
    let rels = atlas.relations();
    let relation = rel.or_else(|| known.as_ref().map(|f| f.relation.clone())).context("not a known subject: give rel=RELATION")?;
    let template = rels.iter().find(|(n, _)| *n == relation).map(|x| x.1.clone()).with_context(|| format!("no relation {relation:?}"))?;
    let (head, tail) = template.split_once("{}").context("template without {}")?;
    let subject = known.as_ref().filter(|f| f.relation == relation).map_or(text.to_string(), |f| f.subject.clone());
    // The head without its trailing space; the space goes with the subject.
    let (head, u) = match head.strip_suffix(' ') {
        Some(h) => (h.to_string(), format!(" {subject}")),
        None => (head.to_string(), subject.clone()),
    };
    // The known answer, for the direct test (the whole prompt spelled that way).
    let answer = known.as_ref().filter(|f| f.relation == relation).map(|f| f.answers[0].clone());
    let names = explore::pick_models(cs, &model_name, models.as_deref())?;
    outln!("{subject:?} in {:?}, its name written as tokens several ways (the tokenizer's own first; random ones drawn uniformly from every spelling)", template.replace("{}", &subject));

    // Each model: every cut's key, its point, and how far it is from the tokenizer's own.
    let mut per_model = Vec::new();
    let mut swaps: Vec<(String, Option<Vec<f32>>)> = vec![("no swap".into(), None)];
    let mut first_point: Option<nalgebra::DVector<f64>> = None;
    for n in &names {
        let v = cs.space.view(n).unwrap().clone();
        let probe = if Some(n) == current.as_ref() { None } else { Some(canon_probe(cs, s, n)?) };
        let (model, tok): (Arc<Model>, &Tok) = match &probe {
            None => (s.model().clone(), &c.tok),
            Some((m, t)) => (m.clone(), t.as_ref()),
        };
        let mut rows = Vec::new();
        let mut own: Option<nalgebra::DVector<f64>> = None;
        let head_ids = tok.encode(&head, true)?;
        let tail_ids = tok.encode(tail, false)?;
        let cont = answer.as_ref().map(|a| tok.encode(&format!(" {a}"), false)).transpose()?;
        let eos: Vec<u32> = if probe.is_none() { s.eos.clone() } else { tok.eos.clone() };
        let ways = encodings::count(&Vocab::new(tok), &u).map(|w| w.count).unwrap_or(0.0);
        outln!("  {n}: {} ways to write {u:?} in its vocabulary", fmt_count(ways));
        for (name, sub) in spellings(tok, &u, random)? {
            let ids: Vec<u32> = head_ids.iter().chain(&sub).copied().collect();
            let shown: Vec<String> = sub.iter().map(|&i| encodings::shown(tok, i)).collect();
            // Direct: the whole prompt written with this spelling; does it still answer?
            let full: Vec<u32> = ids.iter().chain(&tail_ids).copied().collect();
            let direct_p = match &cont {
                Some(ct) => crate::align::continuation_logprobs(&model, &full, std::slice::from_ref(ct), &mut [])?[0].exp(),
                None => f64::NAN,
            };
            let said = crate::align::greedy(&model, &full, &mut [], 6, &eos, |_| false)?;
            let direct_text = tok.decode_clean(&said).unwrap_or_default();
            let k = atlas::key_ids(&model, &ids, v.block)?;
            let p = v.to_canonical(&k);
            let o = own.get_or_insert_with(|| p.clone()).clone();
            let (a, b) = (&p - &atlas.centre, &o - &atlas.centre);
            let cos = a.dot(&b) / (a.norm() * b.norm()).max(1e-30);
            let near = atlas.nearest(&p, 1, Some(&relation)).first().map(|&(j, c)| (atlas.entries[j].subject.clone(), c)).unwrap_or_default();
            let near_any = atlas.nearest(&p, 1, None).first().map(|&(j, c)| (atlas.entries[j].subject.clone(), atlas.entries[j].relation.clone(), c)).unwrap_or_default();
            outln!(
                "  {n:<8} {name:<9} {:<34} {:>2} tokens · cos to its own {:.2} · nearest {} {:.2} ({} {:.2} overall) · as the prompt: {}{:?}",
                shown.join("|").replace(' ', "␣"), shown.len(), cos, near.0, near.1, near_any.0, near_any.2,
                if direct_p.is_nan() { String::new() } else { format!("p({}) {:.1}% ", answer.as_deref().unwrap_or(""), 100.0 * direct_p) }, direct_text
            );
            rows.push(json!({"cut": name, "pieces": shown, "tokens": shown.len(), "cos": (cos * 1000.0).round() / 1000.0,
                "near": near.0, "near_cos": (near.1 * 1000.0).round() / 1000.0, "near_any": near_any.0, "near_any_relation": near_any.1,
                "xyz": atlas.project(&p).map(|x| (x * 1000.0).round() / 1000.0), "same": near.0.eq_ignore_ascii_case(&subject),
                "direct_p": if direct_p.is_nan() { Value::Null } else { json!((direct_p * 1000.0).round() / 1000.0) }, "direct_text": direct_text}));
            if first_point.is_none() {
                first_point = Some(p.clone());
            }
            let label = format!("{n} · {name} ({})", shown.len());
            swaps.push((label, Some(if Some(n) == current.as_ref() { k } else { Vec::new() })));
            if Some(n) != current.as_ref() {
                // Another model's key reaches this one through the space.
                if let Some(cur) = &current {
                    let vc = cs.space.view(cur).unwrap();
                    swaps.last_mut().unwrap().1 = Some(vc.from_canonical(&p));
                }
            }
        }
        per_model.push(json!({"model": n, "ways": ways, "rows": rows}));
    }
    if let Some(p) = first_point {
        cs.explore.last_input = Some(p);
    }

    // The running model, on another subject's prompt with each cut's key swapped in:
    // does it still answer for this subject?
    let mut ask = Value::Null;
    if let (Some(cur), Some(y)) = (&current, known.as_ref().filter(|f| f.relation == relation)) {
        let vb = cs.space.view(cur).unwrap().clone();
        let x = (0..cs.facts.len())
            .filter(|&i| cs.facts[i].relation == relation && cs.facts[i].differs(y))
            .find(|&i| crate::align::encode(&c.tok, &cs.facts[i]).ok().flatten().is_some())
            .map(|i| cs.facts[i].clone())
            .context("no other subject of this relation to put the key into")?;
        let model = s.model().clone();
        let rows = canonical::trials(&model, &c.tok, &s.eos, &x, y, vb.block, swaps, 8)?;
        outln!("  {cur} on {:?} with each key swapped in · p({}) is {}'s answer, p({}) the prompt's", x.prompt, y.answers[0], y.subject, x.answers[0]);
        for r in &rows {
            outln!("    {:<28} p({}) {:>5.1}%  p({}) {:>5.1}%  {:?}", r.label, y.answers[0], 100.0 * r.p_key, x.answers[0], 100.0 * r.p_prompt, r.text);
        }
        ask = json!({"recipient": cur, "prompt": x.prompt, "prompt_answer": x.answers[0], "answer": y.answers[0], "rows": rows});
    }
    let v = json!({"t": "canon_spell", "text": subject, "relation": relation, "prompt": template.replace("{}", &subject), "answer": answer, "models": per_model, "ask": ask});
    emit(|| v);
    Ok(())
}

/// A count for people: exact below a trillion, then as a power of ten.
pub(super) fn fmt_count(x: f64) -> String {
    if x < 1e12 { format!("{x:.0}") } else { format!("{:.2}e{}", x / 10f64.powi(x.log10().floor() as i32), x.log10().floor()) }
}

/// `:ways TEXT`: every way to write TEXT as tokens of this model's vocabulary.
pub(super) fn ways(c: &Ctx, text: &str) -> Result<()> {
    ensure!(!text.is_empty(), ":ways TEXT (a leading space counts: quote nothing, it is kept)");
    let v = Vocab::new(&c.tok);
    let w = encodings::count(&v, text)?;
    let own = c.tok.encode(text, false)?;
    let show = |ids: &[u32]| ids.iter().map(|&i| encodings::shown(&c.tok, i)).collect::<Vec<_>>().join("|").replace(' ', "␣");
    outln!(
        "{text:?}: {} bytes, {} ways to write it as tokens of this vocabulary ({} tokens, special ones left out){}",
        w.bytes, w.exact.map_or(fmt_count(w.count), |e| e.to_string()), v.len(), if w.exact.is_none() { "" } else { ", exactly" }
    );
    outln!("  the tokenizer's own: {} tokens, {}", own.len(), show(&own));
    outln!("  fewest {} tokens ({} ways), most {} (one per byte)", w.fewest, fmt_count(w.by_len[w.fewest]), w.most);
    let peak = (0..w.by_len.len()).max_by(|&a, &b| w.by_len[a].total_cmp(&w.by_len[b])).unwrap();
    outln!("  most ways use {peak} tokens ({}); by token count: {}", fmt_count(w.by_len[peak]),
        (w.fewest..=w.most).filter(|&k| w.by_len[k] > 0.0).take(12).map(|k| format!("{k}: {}", fmt_count(w.by_len[k]))).collect::<Vec<_>>().join(", "));
    let mut rng = StdRng::seed_from_u64(1);
    let draws: Vec<Vec<u32>> = (0..3).map(|_| encodings::sample(&v, text, &mut rng)).collect::<Result<_>>()?;
    for d in &draws {
        outln!("  drawn uniformly: {} tokens, {}", d.len(), show(d));
    }
    let v = json!({"t": "ways", "text": text, "bytes": w.bytes, "count": w.count, "exact": w.exact.map(|e| e.to_string()), "by_len": w.by_len,
        "own": own.len(), "fewest": w.fewest, "most": w.most});
    emit(|| v);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{cuts, fmt_count};

    #[test]
    fn cuts_keep_the_characters_and_the_leading_space() {
        let c = cuts(" Chile");
        for (_, p) in &c {
            assert_eq!(p.concat(), " Chile");
            assert!(p[0].starts_with(" C"), "{p:?}");
        }
        assert_eq!(c[0].1, vec![" Chile"]);
        assert_eq!(c.iter().find(|x| x.0 == "letters").unwrap().1, vec![" C", "h", "i", "l", "e"]);
        assert_eq!(c.iter().find(|x| x.0 == "halves").unwrap().1.len(), 2);
        // No leading space: any cut is allowed.
        assert_eq!(cuts("ab").iter().find(|x| x.0 == "letters").unwrap().1, vec!["a", "b"]);
        assert_eq!(fmt_count(12.0), "12");
        assert_eq!(fmt_count(3.5e15), "3.50e15");
    }
}
