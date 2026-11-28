//! Big Five personality directions, from made-up sentence pairs.
//!
//! data/big5/<trait>.txt holds 16 "low | high" pairs per trait. Each sentence is read
//! as the assistant's reply to "Tell me about yourself.", averaged from the token
//! where it parts from its pair, and the high mean minus the low mean is the trait's
//! direction at every block (learn-mech-interp's sad-direction recipe). Positive
//! means more of the trait; for neuroticism, more anxious.
//!
//! 1. Held-out check: directions from the first 12 pairs; for the other 4, does
//!    (high - low) point the same way? Cosine per block.
//! 2. Directions from all 16 pairs, saved to out/big5/<trait>.safetensors
//!    (REPL: `:dirs load open out/big5/openness.safetensors`).
//! 3. How much the five directions overlap, and which tokens each pushes up.
//! 4. Replies to two prompts, pushed towards each trait's low and high end.
//!
//! cargo run --release --features metal --example big5 -- [--layer 11] [--strength 2]

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::Result;
use candle_core::{DType, Tensor};
use model_exper::{Flow, Model, Session, Site, Steer, Tok, load, repr, steering};

const TRAITS: [&str; 5] = ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"];
const PERSONA: &str = "Tell me about yourself.";
const PROMPTS: [&str; 2] = [
    "Describe your ideal weekend in two sentences.",
    "Your friend cancelled your plans at the last minute. In two sentences, how do you react?",
];
const TRAIN: usize = 12;

type Means = HashMap<Site, Tensor>;

fn mean_diff(pairs: &[(Means, Means)], site: Site) -> Result<Tensor> {
    let mut acc: Option<Tensor> = None;
    for (lo, hi) in pairs {
        let d = (&hi[&site] - &lo[&site])?;
        acc = Some(match acc {
            None => d,
            Some(a) => (a + d)?,
        });
    }
    Ok((acc.expect("pairs") / pairs.len() as f64)?)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let arg = |name: &str, default: f32| -> f32 {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let layer = arg("--layer", 11.0) as usize;
    let strength = arg("--strength", 2.0);
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let out = root.join("out/big5");
    std::fs::create_dir_all(&out)?;

    let device = load::device(false)?;
    let dir = load::fetch("Qwen/Qwen3-0.6B", "main")?;
    let model = Arc::new(Model::load(&dir, &device, DType::F32)?);
    let tok = Tok::from_file(dir.join("tokenizer.json"))?;
    let n = model.n_layers();
    let sites: Vec<Site> = (0..n).map(Site::Resid).collect();
    let steer_site = Site::Resid(layer);

    // Per pair: mean activations of the low and high sentence from where they differ.
    let mut dirs: HashMap<&str, HashMap<Site, Tensor>> = HashMap::new();
    let mut held_out: Vec<Vec<f32>> = Vec::new();
    let mut correct: Vec<usize> = Vec::new();
    for t in TRAITS {
        let mut means = Vec::new();
        for (lo, hi) in steering::read_pairs(root.join(format!("data/big5/{t}.txt")))? {
            let lo = tok.encode(&tok.chat(PERSONA, Some(&lo))?, true)?;
            let hi = tok.encode(&tok.chat(PERSONA, Some(&hi))?, true)?;
            let start = steering::first_difference(&lo, &hi);
            means.push((steering::mean_rows(&model, &lo, start, &sites)?, steering::mean_rows(&model, &hi, start, &sites)?));
        }
        let (train, test) = means.split_at(TRAIN);
        let mut cos = vec![0f32; n];
        let mut right = 0;
        for (l, &site) in sites.iter().enumerate() {
            let d = mean_diff(train, site)?;
            for (lo, hi) in test {
                let c = repr::cosine(&(&hi[&site] - &lo[&site])?, &d)?;
                cos[l] += c / test.len() as f32;
                if site == steer_site && c > 0.0 {
                    right += 1;
                }
            }
        }
        held_out.push(cos);
        correct.push(right);
        let full: HashMap<Site, Tensor> =
            sites.iter().map(|&s| Ok((s, mean_diff(&means, s)?))).collect::<Result<_>>()?;
        steering::save_directions(&full, out.join(format!("{t}.safetensors")))?;
        dirs.insert(t, full);
    }

    println!("1. Held-out check: cosine of each test pair's (high - low) with the direction from the other {TRAIN} pairs");
    println!("block     O     C     E     A     N");
    for l in (0..n).step_by(2).chain(std::iter::once(layer)) {
        let row: Vec<String> = held_out.iter().map(|c| format!("{:5.2}", c[l])).collect();
        println!("{l:>5} {}{}", row.join(" "), if l == layer { "   <- steering block" } else { "" });
    }
    let acc: Vec<String> = correct.iter().map(|c| format!("{c}/{}", 16 - TRAIN)).collect();
    println!("test pairs pointing the right way at block {layer}: {}\n", acc.join("  "));

    println!("2. Saved {} directions to {}\n", TRAITS.len(), out.display());

    println!("3. Overlap at block {layer} (cosine) and length");
    println!("      O     C     E     A     N    |d|");
    for a in TRAITS {
        let da = &dirs[a][&steer_site];
        let row = TRAITS
            .iter()
            .map(|b| Ok(format!("{:5.2}", repr::cosine(da, &dirs[b][&steer_site])?)))
            .collect::<Result<Vec<_>>>()?;
        let norm = da.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()?;
        println!("{}  {}  {norm:5.1}", a[..1].to_uppercase(), row.join(" "));
    }
    for t in TRAITS {
        let up = repr::pushes_up(&model, &dirs[t][&steer_site], 8)?;
        let down = repr::pushes_up(&model, &dirs[t][&steer_site].neg()?, 8)?;
        let show = |v: &[(u32, f32)]| v.iter().map(|(i, _)| format!("{:?}", tok.decode(&[*i]).unwrap_or_default())).collect::<Vec<_>>().join(" ");
        println!("{t:>17} + {}\n{:>17} - {}", show(&up), "", show(&down));
    }

    println!("\n4. Replies, pushed {strength}x along each direction at block {layer} (sampled at 0.5, same seed)");
    let reply = |steers: Vec<Steer>, prompt: &str| -> Result<String> {
        let mut s = Session::new(model.clone());
        s.eos.extend(&tok.eos);
        s.sampler.temperature = 0.5;
        s.sampler.top_p = 1.0;
        s.steers = steers;
        s.feed(&tok.encode(&tok.chat(prompt, None)?, true)?)?;
        let start = s.len();
        s.generate(70, |_, _| Ok(Flow::Continue))?;
        Ok(tok.decode_clean(&s.tokens()[start..])?.trim().replace('\n', " "))
    };
    for prompt in PROMPTS {
        println!("\n> {prompt}\n  plain: {}", reply(vec![], prompt)?);
        for t in TRAITS {
            for sign in [-1.0f32, 1.0] {
                let v = dirs[t][&steer_site].clone();
                let st = Steer::add(t, steer_site, v, sign * strength);
                println!("  {}{}: {}", t[..1].to_uppercase(), if sign > 0.0 { "+" } else { "-" }, reply(vec![st], prompt)?);
            }
        }
    }
    Ok(())
}
