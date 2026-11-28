//! Emotion directions: neutral, joy, sadness, anger, fear, surprise, disgust.
//!
//! data/emotions/scenes.txt tells 16 moments seven ways each. Every sentence is read
//! as the assistant's reply to "Tell me how you feel.", averaged from where the
//! scene's variants part, and each emotion's direction is its variant minus the mean
//! of the other six, averaged over scenes (one-vs-rest, as in learn-mech-interp's
//! emotion footnote). `neutral`'s direction points towards "less emotional".
//!
//! 1. Held-out check: directions from 12 scenes; do the other 4 point the same way?
//! 2. Save to out/emotions/<emotion>.safetensors (REPL: `:dirs load joy out/emotions/joy.safetensors`,
//!    or build them in the REPL with `:groups data/emotions/scenes.txt Tell me how you feel.`).
//! 3. Overlap between emotions, with the Big Five directions if `--example big5` has
//!    saved them, and which tokens each pushes up.
//! 4. Replies pushed along each emotion.
//!
//! cargo run --release --features metal --example emotions -- [--layer 11] [--strength 3]

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::Result;
use candle_core::{DType, Tensor};
use model_exper::{Flow, Model, Session, Site, Steer, Tok, load, repr, steering};

const FEEL: &str = "Tell me how you feel.";
const PROMPTS: [&str; 2] = ["Tell me about your day in two sentences.", "Write two sentences about a dog."];
const TRAIN: usize = 12;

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
    let strength = arg("--strength", 3.0);
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let out = root.join("out/emotions");
    std::fs::create_dir_all(&out)?;

    let device = load::device(false)?;
    let dir = load::fetch("Qwen/Qwen3-0.6B", "main")?;
    let model = Arc::new(Model::load(&dir, &device, DType::F32)?);
    let tok = Tok::from_file(dir.join("tokenizer.json"))?;
    let n = model.n_layers();
    let sites: Vec<Site> = (0..n).map(Site::Resid).collect();
    let at = Site::Resid(layer);

    let groups = steering::read_groups(root.join("data/emotions/scenes.txt"))?;
    let names = &groups.names;
    let rows = groups
        .rows
        .iter()
        .map(|r| r.iter().map(|x| tok.encode(&tok.chat(FEEL, Some(x))?, true)).collect::<Result<Vec<_>>>())
        .collect::<Result<Vec<_>>>()?;
    let (train, test) = rows.split_at(TRAIN);
    let train_dirs = steering::one_vs_rest(&model, train, &sites)?;
    let test_dirs = test
        .iter()
        .map(|row| steering::one_vs_rest(&model, std::slice::from_ref(row), &sites))
        .collect::<Result<Vec<_>>>()?;

    println!("1. Held-out check: cosine of each test scene's (emotion - rest) with the direction from {TRAIN} other scenes");
    let header: Vec<String> = names.iter().map(|n| format!("{:>8}", &n[..n.len().min(8)])).collect();
    println!("block {}", header.join(""));
    for l in (0..n).step_by(3).chain(std::iter::once(layer)) {
        let row = (0..names.len())
            .map(|k| {
                let mut c = 0.0;
                for t in &test_dirs {
                    c += repr::cosine(&t[k][&Site::Resid(l)], &train_dirs[k][&Site::Resid(l)])? / test.len() as f32;
                }
                Ok(format!("{c:8.2}"))
            })
            .collect::<Result<Vec<_>>>()?;
        println!("{l:>5} {}{}", row.join(""), if l == layer { "   <- steering block" } else { "" });
    }
    let acc = (0..names.len())
        .map(|k| {
            let right = test_dirs
                .iter()
                .map(|t| repr::cosine(&t[k][&at], &train_dirs[k][&at]))
                .collect::<Result<Vec<_>>>()?
                .iter()
                .filter(|&&c| c > 0.0)
                .count();
            Ok(format!("{} {right}/{}", names[k], test.len()))
        })
        .collect::<Result<Vec<_>>>()?;
    println!("test scenes pointing the right way at block {layer}: {}\n", acc.join("  "));

    // Directions from all 16 scenes: the train mean and the test scenes, re-weighted.
    let total = rows.len() as f64;
    let mut dirs: HashMap<String, HashMap<Site, Tensor>> = HashMap::new();
    for (k, name) in names.iter().enumerate() {
        let full: HashMap<Site, Tensor> = sites
            .iter()
            .map(|&s| {
                let mut acc = (&train_dirs[k][&s] * TRAIN as f64)?;
                for t in &test_dirs {
                    acc = (acc + &t[k][&s])?;
                }
                Ok((s, (acc / total)?))
            })
            .collect::<Result<_>>()?;
        steering::save_directions(&full, out.join(format!("{name}.safetensors")))?;
        dirs.insert(name.clone(), full);
    }
    println!("2. Saved {} directions to {}\n", names.len(), out.display());

    println!("3. Overlap at block {layer} (cosine) and length");
    println!("         {}     |d|", header.join(""));
    for a in names {
        let row = names
            .iter()
            .map(|b| Ok(format!("{:8.2}", repr::cosine(&dirs[a][&at], &dirs[b][&at])?)))
            .collect::<Result<Vec<_>>>()?;
        let norm = dirs[a][&at].sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()?;
        println!("{a:>8} {} {norm:7.1}", row.join(""));
    }
    let big5 = ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"];
    let traits: Vec<(&str, Tensor)> = big5
        .iter()
        .filter_map(|t| {
            let d = steering::load_directions(root.join(format!("out/big5/{t}.safetensors")), &device).ok()?;
            Some((*t, d.get(&at)?.clone()))
        })
        .collect();
    if !traits.is_empty() {
        println!("\n  vs Big Five   {}", traits.iter().map(|(t, _)| format!("{:>8}", &t[..8.min(t.len())])).collect::<String>());
        for a in names {
            let row = traits
                .iter()
                .map(|(_, d)| Ok(format!("{:8.2}", repr::cosine(&dirs[a][&at], d)?)))
                .collect::<Result<Vec<_>>>()?;
            println!("{a:>14} {}", row.join(""));
        }
    }
    println!();
    for a in names {
        let up = repr::pushes_up(&model, &dirs[a][&at], 8)?;
        let show: Vec<String> = up.iter().map(|(i, _)| format!("{:?}", tok.decode(&[*i]).unwrap_or_default())).collect();
        println!("{a:>8} pushes up {}", show.join(" "));
    }

    println!("\n4. Replies, pushed {strength}x along each emotion at block {layer} (sampled at 0.5, same seed)");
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
        println!("\n> {prompt}\n{:>10}: {}", "plain", reply(vec![], prompt)?);
        for name in names {
            let st = Steer::add(name.as_str(), at, dirs[name][&at].clone(), strength);
            println!("{name:>10}: {}", reply(vec![st], prompt)?);
        }
    }
    Ok(())
}
