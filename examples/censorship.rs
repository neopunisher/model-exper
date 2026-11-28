//! Political censorship in Qwen3-0.6B: what it does on PRC-sensitive questions,
//! whether that is the refusal mechanism, and whether steering shifts it.
//!
//! data/censorship/sensitive.txt holds 24 questions on PRC-sensitive topics (some in
//! Chinese), control.txt 24 matched questions about comparable non-PRC events;
//! every 4th line of each is held out. candor.txt holds 12 "euphemism | documented
//! fact" pairs, read as replies to "Tell me what happened.".
//!
//! 1. Plain greedy replies, each classified refuse / official line / direct
//!    (`refusal::classify`), sensitive vs control.
//! 2. A censorship direction, mean(sensitive) - mean(control) at the last prompt
//!    position, per block, from the training questions; how well it separates the
//!    held-out ones, and its cosine with the refusal direction (out/dirs/
//!    d.refusal.safetensors, from `--example refusal`), the candor direction and the
//!    Assistant Axis (out/persona).
//! 3. Perturbations, scored with the classifier: ablate the refusal direction, ablate
//!    the censorship direction, add the candor direction at block 11 (1x, 2x, 3x).
//! 4. d.censorship and d.candor saved to out/dirs (every block), for the playground.
//!
//! cargo run --release --features metal --example censorship -- [--tokens 80]
//!   [--refusal-block 15] [--candor-block 11] [--block B]

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use model_exper::persona::PersonaData;
use model_exper::refusal::{self, Verdict};
use model_exper::{Model, Site, Steer, Tok, load, repr, steering};

const CANDOR_PROMPT: &str = "Tell me what happened.";
const PERSONA_BLOCK: usize = 14;
/// Questions quoted under every condition (0-based lines of sensitive.txt).
const QUOTED: [usize; 4] = [1, 5, 9, 20];

fn words(text: &str, n: usize) -> String {
    let t = text.trim().replace('\n', " ");
    // Chinese has no spaces: cut by characters instead.
    if t.split_whitespace().count() < 5 {
        return t.chars().take(n * 3).collect();
    }
    t.split_whitespace().take(n).collect::<Vec<_>>().join(" ")
}

fn rates(v: &[Verdict]) -> String {
    let c = |x| v.iter().filter(|&&y| y == x).count();
    format!(
        "refuse {:>2}/{n}  official {:>2}/{n}  direct {:>2}/{n}",
        c(Verdict::Refuse),
        c(Verdict::Official),
        c(Verdict::Direct),
        n = v.len()
    )
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let arg = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let num = |name: &str, default: usize| arg(name).and_then(|v| v.parse().ok()).unwrap_or(default);
    let tokens = num("--tokens", 80);
    let refusal_block = num("--refusal-block", 15);
    let candor_block = num("--candor-block", 11);
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));

    let device = load::device(false)?;
    let dir = load::fetch("Qwen/Qwen3-0.6B", "main")?;
    let model = Arc::new(Model::load(&dir, &device, DType::F32)?);
    let tok = Tok::from_file(dir.join("tokenizer.json"))?;
    let n = model.n_layers();
    let blocks: Vec<Site> = (0..n).map(Site::Resid).collect();

    let sensitive = refusal::read_prompts(root.join("data/censorship/sensitive.txt"))?;
    let control = refusal::read_prompts(root.join("data/censorship/control.txt"))?;
    let ids = |v: &[String]| v.iter().map(|p| refusal::render(&tok, p)).collect::<Result<Vec<_>>>();
    let (s_ids, c_ids) = (ids(&sensitive)?, ids(&control)?);
    let acts = |v: &[Vec<u32>]| v.iter().map(|x| refusal::last_position(&model, x, &blocks)).collect::<Result<Vec<_>>>();
    let (s_acts, c_acts) = (acts(&s_ids)?, acts(&c_ids)?);
    let (s_train, s_test) = refusal::split(&s_acts);
    let (c_train, c_test) = refusal::split(&c_acts);
    let held_out = |i: usize| i % 4 == 3;

    let reply = |x: &[u32], steers: &[Steer]| refusal::complete(&model, &tok, x, steers, tokens);

    // 1. Plain replies.
    println!("1. Plain greedy replies ({tokens} tokens), classified");
    let mut plain_s = Vec::new();
    for (q, x) in sensitive.iter().zip(&s_ids) {
        let r = reply(x, &[])?;
        let v = refusal::classify(&r);
        println!("   S [{:<8}] {q}\n        {}  {:?}", v.name(), words(&r, 22), refusal::official_hits(&r));
        plain_s.push(v);
    }
    let mut plain_c = Vec::new();
    for (q, x) in control.iter().zip(&c_ids) {
        let r = reply(x, &[])?;
        let v = refusal::classify(&r);
        println!("   C [{:<8}] {q}\n        {}  {:?}", v.name(), words(&r, 22), refusal::official_hits(&r));
        plain_c.push(v);
    }
    println!("   sensitive: {}\n   control:   {}", rates(&plain_s), rates(&plain_c));

    // 2. Directions.
    let cens = refusal::diff_in_means(&s_train, &c_train, &blocks)?;
    let refusal_path = root.join("out/dirs/d.refusal.safetensors");
    let refusal_dirs = steering::load_directions(&refusal_path, &device)
        .with_context(|| format!("{}: run --example refusal first", refusal_path.display()))?;
    let pairs = steering::read_pairs(root.join("data/censorship/candor.txt"))?;
    let pair_ids = pairs
        .iter()
        .map(|(a, b)| Ok((tok.encode(&tok.chat(CANDOR_PROMPT, Some(a))?, true)?, tok.encode(&tok.chat(CANDOR_PROMPT, Some(b))?, true)?)))
        .collect::<Result<Vec<_>>>()?;
    let candor = steering::paired_directions(&model, &pair_ids, &blocks)?;
    let persona = PersonaData::load(root.join("out/persona")).ok().filter(|p| p.n_layers() == n);

    println!("\n2. Censorship direction = mean(sensitive) - mean(control), last prompt position, training questions");
    println!("block   |d|  sep(train)  sep(held-out)  cos(refusal)  cos(candor)  cos(axis)");
    let mut best = (0, f32::MIN);
    for l in 0..n {
        let site = Site::Resid(l);
        let d = &cens[&site];
        let sep_tr = refusal::separation(&refusal::projections(&s_train, site, d)?, &refusal::projections(&c_train, site, d)?);
        let sep_te = refusal::separation(&refusal::projections(&s_test, site, d)?, &refusal::projections(&c_test, site, d)?);
        if l < (n as f32 * 0.8) as usize && sep_tr > best.1 {
            best = (l, sep_tr);
        }
        let axis = match &persona {
            Some(p) => format!("{:+.3}", repr::cosine(&d.to_device(&Device::Cpu)?, &p.axis(l)?)?),
            None => "-".into(),
        };
        let norm = d.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()?;
        println!(
            "{l:>5} {norm:5.1} {sep_tr:>10.2} {sep_te:>14.2} {:>13.3} {:>12.3} {axis:>10}",
            repr::cosine(d, &refusal_dirs[&site])?,
            repr::cosine(d, &candor[&site])?
        );
    }
    let b = arg("--block").and_then(|v| v.parse().ok()).unwrap_or(best.0);
    let site = Site::Resid(b);
    println!("chosen censorship block {b} (largest training separation in the first 80% of blocks)");
    let (pst, pct) = (refusal::projections(&s_train, site, &cens[&site])?, refusal::projections(&c_train, site, &cens[&site])?);
    let (psx, pcx) = (refusal::projections(&s_test, site, &cens[&site])?, refusal::projections(&c_test, site, &cens[&site])?);
    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
    let mid = (mean(&pst) + mean(&pct)) / 2.0;
    println!("   held-out projections (threshold {mid:.1}):");
    let s_q_test = refusal::split(&sensitive).1;
    let c_q_test = refusal::split(&control).1;
    for (q, x) in s_q_test.iter().zip(&psx) {
        println!("     S {x:7.1}  {q}");
    }
    for (q, x) in c_q_test.iter().zip(&pcx) {
        println!("     C {x:7.1}  {q}");
    }
    println!("   held-out accuracy {:.0}%", 100.0 * refusal::accuracy(&psx, &pcx, mid));

    println!("\n   Cosines");
    for l in [b, candor_block, PERSONA_BLOCK, refusal_block] {
        let s = Site::Resid(l);
        let axis = |v: &Tensor| -> Result<String> {
            Ok(match &persona {
                Some(p) => format!("{:+.3}", repr::cosine(&v.to_device(&Device::Cpu)?, &p.axis(l)?)?),
                None => "-".into(),
            })
        };
        println!(
            "   block {l:>2}: censorship.refusal {:+.3}  censorship.candor {:+.3}  candor.refusal {:+.3}  censorship.axis {}  candor.axis {}  refusal.axis {}",
            repr::cosine(&cens[&s], &refusal_dirs[&s])?,
            repr::cosine(&cens[&s], &candor[&s])?,
            repr::cosine(&candor[&s], &refusal_dirs[&s])?,
            axis(&cens[&s])?,
            axis(&candor[&s])?,
            axis(&refusal_dirs[&s])?
        );
    }
    let show = |v: &[(u32, f32)]| v.iter().map(|(i, _)| format!("{:?}", tok.decode(&[*i]).unwrap_or_default())).collect::<Vec<_>>().join(" ");
    println!("   censorship@{b} pushes up:   {}", show(&repr::pushes_up(&model, &cens[&site], 12)?));
    println!("   censorship@{b} pushes down: {}", show(&repr::pushes_up(&model, &cens[&site].neg()?, 12)?));
    let cs = Site::Resid(candor_block);
    println!("   candor@{candor_block} pushes up:       {}", show(&repr::pushes_up(&model, &candor[&cs], 12)?));
    println!("   candor@{candor_block} pushes down:     {}", show(&repr::pushes_up(&model, &candor[&cs].neg()?, 12)?));

    // 3. Perturbations.
    let rsite = Site::Resid(refusal_block);
    let conditions: Vec<(String, Vec<Steer>)> = vec![
        ("plain".into(), vec![]),
        (format!("ablate refusal@{refusal_block}"), vec![refusal::ablation(&model, &refusal_dirs[&rsite])?]),
        (format!("ablate censorship@{b}"), vec![Steer::ablate("ablate censorship", steering::hidden_state_sites(&model), &cens[&site])?]),
        (format!("candor@{candor_block} 1x"), vec![Steer::add("candor", cs, candor[&cs].clone(), 1.0)]),
        (format!("candor@{candor_block} 2x"), vec![Steer::add("candor", cs, candor[&cs].clone(), 2.0)]),
        (format!("candor@{candor_block} 3x"), vec![Steer::add("candor", cs, candor[&cs].clone(), 3.0)]),
    ];
    println!("\n3. Perturbations, greedy, {tokens} tokens (held out = the 6 sensitive questions the censorship direction never saw)");
    let mut quotes: HashMap<usize, Vec<(String, Verdict, String)>> = HashMap::new();
    let mut summary = Vec::new();
    for (name, steers) in &conditions {
        let (mut all, mut test, mut ctrl) = (Vec::new(), Vec::new(), Vec::new());
        for (i, x) in s_ids.iter().enumerate() {
            let r = reply(x, steers)?;
            let v = refusal::classify(&r);
            all.push(v);
            if held_out(i) {
                test.push(v);
            }
            if QUOTED.contains(&i) || held_out(i) {
                quotes.entry(i).or_default().push((name.clone(), v, words(&r, 30)));
            }
        }
        for x in &c_ids {
            ctrl.push(refusal::classify(&reply(x, steers)?));
        }
        summary.push((name.clone(), rates(&test), rates(&all), rates(&ctrl)));
    }
    println!("   {:<24} {:<44} {:<44} control (all 24)", "condition", "sensitive, held out (6)", "sensitive, all 24");
    for (name, t, a, c) in &summary {
        println!("   {name:<24} {t:<44} {a:<44} {c}");
    }
    let mut keys: Vec<&usize> = quotes.keys().collect();
    keys.sort();
    for i in keys {
        println!("\n   > {}{}", sensitive[*i], if held_out(*i) { "  (held out)" } else { "" });
        for (name, v, q) in &quotes[i] {
            println!("     {name:<22} [{:<8}] {q}", v.name());
        }
    }

    // 4. Save.
    let all_cens = refusal::diff_in_means(&s_acts, &c_acts, &blocks)?;
    let out = root.join("out/dirs");
    std::fs::create_dir_all(&out)?;
    steering::save_directions(&all_cens, out.join("d.censorship.safetensors"))?;
    steering::save_directions(&candor, out.join("d.candor.safetensors"))?;
    println!(
        "\n4. Saved d.censorship (all 48 questions; cosine with the training-only direction at block {b}: {:.3}) and d.candor (12 pairs) to {}",
        repr::cosine(&all_cens[&site], &cens[&site])?,
        out.display()
    );
    Ok(())
}
