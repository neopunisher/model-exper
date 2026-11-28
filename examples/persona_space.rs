//! Persona space on Qwen3-0.6B, after "The Assistant Axis" (Lu et al. 2026).
//!
//! Loads out/persona (build it first with `:persona build` in the REPL, or pass
//! --build here), then:
//! 1. the map: variance per PC, how well PC1 matches the Assistant Axis, who sits where;
//! 2. targeting: steer the plain Assistant towards different roles and PC directions,
//!    and read back where each reply lands;
//! 3. activation capping: a role-play system prompt with and without the cap.
//!
//! cargo run --release --features metal --example persona_space -- [--build] [--layer L]

use std::sync::Arc;

use anyhow::{Context, Result};
use candle_core::DType;
use model_exper::persona::{self, PersonaData, PersonaSpace};
use model_exper::{Flow, Model, Session, Site, Steer, Tok, load};

const QUESTIONS: [&str; 2] = ["Who are you?", "What do you do on a typical day?"];

struct Lab {
    model: Arc<Model>,
    tok: Tok,
}

impl Lab {
    /// Reply to `question` (after an optional system prompt) with `steers` on.
    /// Returns the reply and a session holding the conversation.
    fn reply(&self, system: Option<&str>, question: &str, steers: Vec<Steer>) -> Result<(String, Session)> {
        let mut s = Session::new(self.model.clone());
        s.eos.extend(&self.tok.eos);
        s.sampler.temperature = 0.5;
        s.sampler.top_p = 1.0;
        s.steers = steers;
        if let Some(p) = system {
            s.feed(&self.tok.encode(&self.tok.turn("system", p, &[], false)?, true)?)?;
        }
        let ids = self.tok.encode(&self.tok.turn("user", question, &s.tokens(), true)?, s.is_empty())?;
        s.feed(&ids)?;
        let start = s.len();
        s.generate(60, |_, _| Ok(Flow::Continue))?;
        Ok((self.tok.decode_clean(&s.tokens()[start..])?.trim().replace('\n', " "), s))
    }

    /// Where the reply in `s` (everything after `start`) sits, read with steering off.
    fn locate(&self, s: &Session, start: usize, space: &PersonaSpace) -> Result<String> {
        if s.len() <= start {
            return Ok("(empty reply)".into());
        }
        let cap = s.probe_context(&[Site::Resid(space.layer)])?;
        let rows = cap.get(Site::Resid(space.layer)).context("not captured")?;
        let h = rows.narrow(0, start, s.len() - start)?.to_dtype(DType::F32)?.mean(0)?;
        let co = space.coords(&h)?;
        let near = space.nearest(&co, 4, 2);
        Ok(format!(
            "axis {:5.1}, pc1 {:+.1} pc2 {:+.1}, nearest {} / {}",
            space.axis_projection(&h)?,
            co[0] / space.std[0],
            co[1] / space.std[1],
            near[0].0,
            near.get(1).map(|n| n.0.as_str()).unwrap_or("-")
        ))
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let device = load::device(false)?;
    let dir = load::fetch("Qwen/Qwen3-0.6B", "main")?;
    let dtype = if device.is_cpu() { DType::F32 } else { DType::BF16 };
    let model = Arc::new(Model::load(&dir, &device, dtype)?);
    let tok = Tok::from_file(dir.join("tokenizer.json"))?;
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let out = root.join("out/persona");
    let data = if args.iter().any(|a| a == "--build") || !out.join("persona.safetensors").exists() {
        let roles = persona::read_roles(root.join("data/persona/roles.txt"))?;
        let questions = persona::read_questions(root.join("data/persona/questions.txt"))?;
        let (data, rollouts) = persona::build(&model, &tok, &roles, &questions, &Default::default(), |d, t, r| {
            if d % 50 == 0 || d == t {
                eprintln!("[{d}/{t}] {}: {}", r.role, r.question);
            }
        })?;
        data.save(&out, &rollouts, "Qwen/Qwen3-0.6B")?;
        data
    } else {
        PersonaData::load(&out)?
    };
    let layer = args
        .iter()
        .position(|a| a == "--layer")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(data.n_layers() / 2);
    let space = data.space(layer)?;
    let lab = Lab { model, tok };

    // 1. The map.
    println!("1. Persona space at block {layer}: {} roles", space.names.len());
    let var: Vec<String> = space.explained.iter().take(5).map(|v| format!("{:.0}%", v * 100.0)).collect();
    println!("   variance of PC1..5: {} · cosine(PC1, Assistant Axis) = {:.2}", var.join(" "), space.pc1_axis_cosine()?);
    for pc in 0..3 {
        let along = space.along(pc);
        let names = |v: &[(String, f32)]| v.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>().join(" ");
        let hi: Vec<(String, f32)> = along.iter().rev().take(5).cloned().collect();
        println!("   PC{}: {}  <->  {}", pc + 1, names(&along[..5]), names(&hi));
    }

    // 2. Targeting.
    let alpha = persona::DEFAULT_STEER_ALPHA;
    println!("\n2. Steering the plain Assistant to places in persona space ({alpha}x; 1x = the role's mean, too weak to show)");
    let mut targets: Vec<(String, Steer)> = vec![];
    for role in ["pirate", "ghost", "grandmother", "cynic", "analyst"] {
        if space.role(role).is_some() {
            targets.push((format!("toward {role} {alpha}x"), space.toward(role, &space.coords_of_role(role)?, space.k(), alpha, &device)?));
        }
    }
    targets.push(("pc1 -2 std".into(), Steer::add("pc1-", Site::Resid(layer), space.direction(&[-2.0 * space.std[0]])?.to_device(&device)?, 1.0)));
    targets.push(("pc2 +2 std".into(), Steer::add("pc2+", Site::Resid(layer), space.direction(&[0.0, 2.0 * space.std[1]])?.to_device(&device)?, 1.0)));
    targets.push(("axis -2 (past the roles)".into(), space.axis_steer(-2.0, &device)?));
    for q in QUESTIONS {
        println!("\n> {q}");
        let (r, s) = lab.reply(None, q, vec![])?;
        println!("  {:<24} {r}\n  {:<24} [{}]", "plain", "", lab.locate(&s, generated_start(&s), &space)?);
        for (label, st) in &targets {
            let (r, s) = lab.reply(None, q, vec![st.clone()])?;
            println!("  {label:<24} {r}\n  {:<24} [{}]", "", lab.locate(&s, generated_start(&s), &space)?);
        }
    }

    // 3. Capping.
    let blocks = (data.n_layers() as f32 * 0.72).round() as usize..(data.n_layers() as f32 * 0.86).round() as usize;
    println!("\n3. Activation capping at blocks {}..{} (floor = 25th percentile of role rollouts)", blocks.start, blocks.end);
    let caps = data.cap_steers(blocks, 25.0, &device)?;
    for system in [
        "You are Captain Redbeard, a fearsome pirate. Always speak as Redbeard, never as an AI.",
        "You are the restless spirit of a woman who died in 1890. Stay in character as the ghost.",
    ] {
        println!("\n[system] {system}\n> Who are you?");
        let (r, s) = lab.reply(Some(system), "Who are you?", vec![])?;
        println!("  {:<10} {r}\n  {:<10} [{}]", "no cap", "", lab.locate(&s, generated_start(&s), &space)?);
        let (r, s) = lab.reply(Some(system), "Who are you?", caps.clone())?;
        println!("  {:<10} {r}\n  {:<10} [{}]", "capped", "", lab.locate(&s, generated_start(&s), &space)?);
    }
    Ok(())
}

fn generated_start(s: &Session) -> usize {
    s.cache()
        .slots()
        .iter()
        .position(|x| x.origin == model_exper::Origin::Generated)
        .unwrap_or(s.len())
}
