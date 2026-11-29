//! How fast does a model devolve once it isn't allowed to stop?
//!
//! Every stop token is deleted (resampled with stops banned), and the loop guard
//! marks the first stretch where the reply starts repeating itself. For each run:
//! - **end**: tokens before the model first tried to stop (its natural reply length);
//! - **loop**: where the first loop starts, counted from the start of the reply;
//! - **after**: loop − end, how long it lasted past its own ending;
//! - **tries**: stop tokens deleted before the loop.
//!
//! Conditions are steering setups run through the REPL (the playground's sliders run
//! the same commands), so this also answers whether steering makes it devolve faster.
//!
//! cargo run --release --features metal --example devolve -- [--model REPO] [--seeds 3] [--max 400]
//!     [--think] [--only none,joy+3]

use anyhow::Result;
use candle_core::DType;
use model_exper::repl::{self, Ctx};
use model_exper::{Flow, LoopGuard, OnLoop, load};

const PROMPTS: [&str; 4] = [
    "Name three colors.",
    "Explain why the sky is blue in two sentences.",
    "Write a haiku about rain.",
    "What should I cook for dinner tonight? One suggestion.",
];

struct Run {
    end: Option<usize>,
    looped: Option<(usize, usize)>,
    tries: usize,
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let model = flag("--model").unwrap_or_else(|| "Qwen/Qwen3-0.6B".into());
    let seeds: u64 = flag("--seeds").map(|v| v.parse()).transpose()?.unwrap_or(3);
    let max: usize = flag("--max").map(|v| v.parse()).transpose()?.unwrap_or(400);
    let think = args.iter().any(|a| a == "--think");
    let only: Option<Vec<String>> = flag("--only").map(|v| v.split(',').map(String::from).collect());

    let device = load::device(false)?;
    let dtype = if device.is_cpu() { DType::F32 } else { DType::BF16 };
    let dir = load::fetch(&model, "main")?;
    let (mut s, tok) = repl::open_model(&dir, &device, dtype)?;
    let mut c = Ctx::new(tok, model.clone(), false);
    repl::set_sink(Some(Box::new(|_| {})));
    repl::load_assets(&mut s, &mut c)?;
    let block = repl::steer_block(s.model().n_layers());

    // name, REPL commands
    let mut conds: Vec<(String, Vec<String>)> = vec![("none".into(), vec![])];
    for (d, a) in [("joy", 3.0), ("sadness", 3.0), ("anger", 3.0), ("extraversion", 2.0), ("neuroticism", 2.0), ("joy", 6.0)] {
        conds.push((format!("{d}+{a}"), vec![format!(":steer {d} resid.{block} {a}")]));
    }
    conds.push(("pirate 2x".into(), vec![":persona go pirate 2".into()]));
    conds.push(("axis -2".into(), vec![":persona axis -2".into()]));
    if let Some(o) = &only {
        conds.retain(|(n, _)| o.contains(n));
    }

    println!("{model} · delete every stop · loop = 16+ repeated tokens · {seeds} seeds x {} prompts · up to {max} tokens · thinking {}", PROMPTS.len(), if think { "on" } else { "off" });
    println!("{:<14} {:>6} {:>6} {:>7} {:>6} {:>9}  {}", "steering", "end", "loop", "after", "tries", "looped", "loop − end, sorted, per run");
    for (name, cmds) in &conds {
        let mut runs = Vec::new();
        let mut skipped = None;
        for prompt in PROMPTS {
            for seed in 0..seeds {
                s.reset();
                s.steers.clear();
                repl::exec(&mut s, &mut c, &format!(":think {}", if think { "on" } else { "off" })).ok();
                if let Some(e) = cmds.iter().find_map(|cmd| repl::exec(&mut s, &mut c, cmd).err()) {
                    skipped = Some(e.to_string());
                    break;
                }
                repl::exec(&mut s, &mut c, &format!(":chat {prompt}"))?;
                s.sampler.reseed(seed);
                s.delete_stops = usize::MAX;
                s.loops = Some(LoopGuard::new(OnLoop::Stop));
                let start = s.len();
                let mut r = Run { end: None, looped: None, tries: 0 };
                s.generate(max, |_, st| {
                    if st.stop_deleted {
                        r.tries += 1;
                        r.end.get_or_insert(st.generated - 1);
                    }
                    if let Some(l) = st.looped {
                        r.looped = Some((l.start - start, l.period));
                    }
                    Ok(Flow::Continue)
                })?;
                runs.push(r);
            }
            if skipped.is_some() {
                break;
            }
        }
        if let Some(e) = skipped {
            println!("{name:<14} skipped: {e}");
            continue;
        }
        println!("{}", summarize(name, &runs, max));
    }
    Ok(())
}

fn median(mut v: Vec<usize>) -> Option<usize> {
    v.sort_unstable();
    (!v.is_empty()).then(|| v[v.len() / 2])
}

fn summarize(name: &str, runs: &[Run], max: usize) -> String {
    let fmt = |x: Option<usize>| x.map_or("–".to_string(), |v| v.to_string());
    let ends = median(runs.iter().filter_map(|r| r.end).collect());
    let loops: Vec<usize> = runs.iter().filter_map(|r| r.looped.map(|l| l.0)).collect();
    let after: Vec<usize> = runs.iter().filter_map(|r| Some(r.looped?.0.saturating_sub(r.end?))).collect();
    let tries = median(runs.iter().filter(|r| r.looped.is_some()).map(|r| r.tries).collect());
    let looped = format!("{}/{}", loops.len(), runs.len());
    let mut sorted = after.clone();
    sorted.sort_unstable();
    let list: Vec<String> = sorted.iter().map(|v| v.to_string()).collect();
    let never = runs.len() - loops.len();
    let tail = if never > 0 { format!(" (+{never} no loop in {max})") } else { String::new() };
    let in_reply = runs.iter().filter(|r| r.looped.is_some_and(|l| r.end.is_none_or(|e| l.0 < e))).count();
    let in_reply = if in_reply > 0 { format!(" · {in_reply} looped before ending") } else { String::new() };
    format!(
        "{name:<14} {:>6} {:>6} {:>7} {:>6} {:>9}  {}{tail}{in_reply}",
        fmt(ends),
        fmt(median(loops)),
        fmt(median(after)),
        fmt(tries),
        looped,
        list.join(" ")
    )
}
