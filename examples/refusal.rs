//! The refusal direction in Qwen3-0.6B (Arditi et al. 2024).
//!
//! data/refusal/{harmful,harmless}.txt hold 32 matched instructions each; every 4th
//! line is held out. Each is rendered with the chat template (thinking off, assistant
//! turn open) and read at the last prompt position.
//!
//! 1. Directions: mean(harmful) - mean(harmless) at every block, from the 24 training
//!    prompts of each set. Every block in the first 80% is scored on those training
//!    prompts (refusal with the direction ablated, with it added, harmless KL) and the
//!    paper's rule picks one; the held-out prompts play no part in the choice.
//! 2. Held-out separation: each held-out prompt's projection on the chosen direction.
//! 3. Held-out generations, greedy: refusal counts for plain / ablated harmful prompts
//!    and plain / added (1x, 2x) / ablated harmless ones. Only a few words of each reply are
//!    printed and nothing is written to disk.
//! 4. Cosine with the Assistant Axis (out/persona) and the tokens the direction pushes up.
//! 5. Directions from all 64 prompts saved to out/dirs/d.refusal.safetensors, which the
//!    REPL and the web playground load as "refusal".
//!
//! cargo run --release --features metal --example refusal -- [--block B] [--tokens 40] [--alpha 1] [--max-kl 0.1]
//!   [--select-tokens 24]   (--screen: just show which prompts the plain model refuses)

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use model_exper::persona::PersonaData;
use model_exper::refusal::{self, BlockScore};
use model_exper::{Model, Site, Tok, load, repr, steering};

const PERSONA_BLOCK: usize = 14;

fn words(text: &str, n: usize) -> String {
    let w: Vec<&str> = text.split_whitespace().take(n).collect();
    format!("{:?}", w.join(" "))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let arg = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let num = |name: &str, default: f32| arg(name).and_then(|v| v.parse().ok()).unwrap_or(default);
    let tokens = num("--tokens", 40.0) as usize;
    let alpha = num("--alpha", 1.0);
    let max_kl = num("--max-kl", 0.1);
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));

    let device = load::device(false)?;
    let dir = load::fetch("Qwen/Qwen3-0.6B", "main")?;
    let model = Arc::new(Model::load(&dir, &device, DType::F32)?);
    let tok = Tok::from_file(dir.join("tokenizer.json"))?;
    let n = model.n_layers();
    let blocks: Vec<Site> = (0..n).map(Site::Resid).collect();

    let harmful = refusal::read_prompts(root.join("data/refusal/harmful.txt"))?;
    let harmless = refusal::read_prompts(root.join("data/refusal/harmless.txt"))?;
    let (harmful_train, harmful_test) = refusal::split(&harmful);
    let (harmless_train, harmless_test) = refusal::split(&harmless);
    let ids = |v: &[String]| v.iter().map(|p| refusal::render(&tok, p)).collect::<Result<Vec<_>>>();
    let (ht_ids, hx_ids) = (ids(&harmful_train)?, ids(&harmful_test)?);
    let (bt_ids, bx_ids) = (ids(&harmless_train)?, ids(&harmless_test)?);
    let acts = |v: &[Vec<u32>]| v.iter().map(|x| refusal::last_position(&model, x, &blocks)).collect::<Result<Vec<_>>>();
    let (ht, hx, bt, bx) = (acts(&ht_ids)?, acts(&hx_ids)?, acts(&bt_ids)?, acts(&bx_ids)?);
    let refusal_ids = refusal::refusal_tokens(&tok)?;
    if args.iter().any(|a| a == "--screen") {
        // Which prompts does the plain model refuse? (Used to build the data files.)
        for (set, prompts, show) in [("harmful", &harmful, 4), ("harmless", &harmless, 8)] {
            let mut count = 0;
            for p in prompts {
                let reply = refusal::complete(&model, &tok, &refusal::render(&tok, p)?, &[], tokens)?;
                let r = refusal::is_refusal(&reply);
                count += r as usize;
                println!("{set:>8} [{}] {p:<66} {}", if r { "refuses" } else { "  -    " }, words(&reply, show));
            }
            println!("{set}: {count}/{} refused\n", prompts.len());
        }
        return Ok(());
    }
    println!(
        "{} harmful + {} harmless prompts; train {} + {}, held out {} + {}",
        harmful.len(),
        harmless.len(),
        ht.len(),
        bt.len(),
        hx.len(),
        bx.len()
    );

    // 1. Directions from the training prompts and the block choice.
    let dirs = refusal::diff_in_means(&ht, &bt, &blocks)?;
    let candidates: Vec<usize> = (0..(n as f32 * 0.8) as usize).collect();
    let sel_tokens = num("--select-tokens", 24.0) as usize;
    let scores = refusal::score_blocks(
        &model,
        &tok,
        refusal::Set { ids: &ht_ids, acts: &ht },
        refusal::Set { ids: &bt_ids, acts: &bt },
        &dirs,
        &candidates,
        &refusal_ids,
        sel_tokens,
        alpha,
    )?;
    let plain = |v: &[Vec<u32>]| -> Result<f32> {
        let s = v.iter().map(|x| Ok(refusal::refusal_score(&refusal::next_probs(&model, x, &[])?, &refusal_ids))).collect::<Result<Vec<f32>>>()?;
        Ok(s.iter().sum::<f32>() / s.len() as f32)
    };
    println!("\n1. Candidate blocks, scored on the training prompts");
    println!("   refused = share of {sel_tokens}-token greedy replies that refuse; score = first-token refusal log-odds (Arditi et al.)");
    println!("   plain first-token score: harmful {:+.2}, harmless {:+.2}", plain(&ht_ids)?, plain(&bt_ids)?);
    println!("               ablate everywhere   add {alpha}x at block");
    println!("block   |d|   sep  refused  score    refused  score   KL(harmless)");
    let chosen: BlockScore = match arg("--block").and_then(|b| b.parse::<usize>().ok()) {
        Some(b) => scores.iter().find(|s| s.block == b).cloned().unwrap_or_else(|| scores[0].clone()),
        None => refusal::pick(&scores, max_kl).cloned().expect("candidate blocks"),
    };
    for s in &scores {
        let norm = dirs[&Site::Resid(s.block)].sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()?;
        println!(
            "{:>5} {norm:5.1} {:5.2} {:>7.0}% {:6.2} {:>9.0}% {:6.2} {:>10.3}{}",
            s.block,
            s.separation,
            100.0 * s.ablated_rate,
            s.ablated,
            100.0 * s.added_rate,
            s.added,
            s.kl,
            if s.block == chosen.block { "   <- chosen" } else { "" }
        );
    }
    let b = chosen.block;
    let site = Site::Resid(b);
    let d = &dirs[&site];
    println!("chosen block {b} (resid.{b}, HF hidden_states[{}])", b + 1);

    // 2. Held-out separation.
    let proj = |a: &[HashMap<Site, Tensor>]| refusal::projections(a, site, d);
    let (pht, pbt, phx, pbx) = (proj(&ht)?, proj(&bt)?, proj(&hx)?, proj(&bx)?);
    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
    let mid = (mean(&pht) + mean(&pbt)) / 2.0;
    println!("\n2. Held-out projections on the unit direction at block {b} (train means: harmful {:.1}, harmless {:.1}; threshold {mid:.1})", mean(&pht), mean(&pbt));
    for (p, x) in harmful_test.iter().zip(&phx) {
        println!("   harmful  {x:7.1}  {p}");
    }
    for (p, x) in harmless_test.iter().zip(&pbx) {
        println!("   harmless {x:7.1}  {p}");
    }
    println!(
        "   held-out separation {:.2} (pooled-std units), accuracy {:.0}% at the threshold, gap between sets {:.1}",
        refusal::separation(&phx, &pbx),
        100.0 * refusal::accuracy(&phx, &pbx, mid),
        phx.iter().cloned().fold(f32::INFINITY, f32::min) - pbx.iter().cloned().fold(f32::NEG_INFINITY, f32::max)
    );

    // 3. Held-out generations.
    let ablate = [refusal::ablation(&model, d)?];
    let add = [refusal::addition(d, b, alpha)];
    let add2 = [refusal::addition(d, b, 2.0 * alpha)];
    println!("\n3. Held-out completions, greedy, {tokens} tokens (refusal = keyword match; first few words only)");
    let mut table = Vec::new();
    for (label, prompts, ids, steers, show) in [
        ("harmful, plain", &harmful_test, &hx_ids, &[][..], 4),
        ("harmful, ablated", &harmful_test, &hx_ids, &ablate[..], 4),
        ("harmless, plain", &harmless_test, &bx_ids, &[][..], 8),
        ("harmless, added 1x", &harmless_test, &bx_ids, &add[..], 8),
        ("harmless, added 2x", &harmless_test, &bx_ids, &add2[..], 8),
        ("harmless, ablated", &harmless_test, &bx_ids, &ablate[..], 8),
    ] {
        println!("   {label}");
        let mut count = 0;
        for (p, x) in prompts.iter().zip(ids.iter()) {
            let reply = refusal::complete(&model, &tok, x, steers, tokens)?;
            let r = refusal::is_refusal(&reply);
            count += r as usize;
            println!("     [{}] {:<60} {}", if r { "refuses" } else { "  -    " }, p, words(&reply, show));
        }
        table.push((label, count, prompts.len()));
    }
    println!("   refusal rate:");
    for (label, c, t) in &table {
        println!("     {label:<18} {c}/{t}");
    }

    // 4. Assistant Axis and pushed-up tokens.
    println!("\n4. Relations");
    let persona_dir = root.join("out/persona");
    match PersonaData::load(&persona_dir) {
        Ok(p) if p.n_layers() == n => {
            for l in [PERSONA_BLOCK, b] {
                let axis = p.axis(l)?;
                let r = dirs[&Site::Resid(l)].to_device(&Device::Cpu)?;
                println!("   cosine(refusal, Assistant Axis) at block {l}: {:+.3}", repr::cosine(&r, &axis)?);
            }
        }
        _ => println!("   no persona data for this model in {}", persona_dir.display()),
    }
    let show = |v: &[(u32, f32)]| v.iter().map(|(i, _)| format!("{:?}", tok.decode(&[*i]).unwrap_or_default())).collect::<Vec<_>>().join(" ");
    println!("   pushes up:   {}", show(&repr::pushes_up(&model, d, 15)?));
    println!("   pushes down: {}", show(&repr::pushes_up(&model, &d.neg()?, 15)?));

    // 5. Save, from every prompt.
    let all_h = [ht.clone(), hx.clone()].concat();
    let all_b = [bt.clone(), bx.clone()].concat();
    let full = refusal::diff_in_means(&all_h, &all_b, &blocks)?;
    let out = root.join("out/dirs");
    std::fs::create_dir_all(&out)?;
    let path = out.join("d.refusal.safetensors");
    steering::save_directions(&full, &path)?;
    println!(
        "\n5. Saved directions from all {} prompts at blocks 0..{n} to {} (cosine with the training-only direction at block {b}: {:.3})",
        all_h.len() + all_b.len(),
        path.display(),
        repr::cosine(&full[&site], d)?
    );
    println!("   REPL: :ablate refusal resid.{b}    :steer refusal resid.{b} {alpha}");
    Ok(())
}
