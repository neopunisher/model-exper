//! Does carrying a conversation to another model change how it devolves?
//!
//! For each pair A -> B: chat with A for two turns, hand the conversation to B
//! (`:handoff`), and let B answer a follow-up with every stop token deleted and the
//! loop guard stopping at the first loop. The control is the same B answering the same
//! follow-up with no history (`:reset`). Metrics are as in `devolve`:
//! - **end**: tokens before the model first tried to stop;
//! - **loop**: where the first loop starts, from the start of the follow-up reply;
//! - **after**: loop − end;
//! - **tries**: stop tokens deleted before the loop.
//!
//! `--cut N` stops A's last reply after N tokens, so the handoff lands mid-sentence.
//!
//! cargo run --release --features metal --example handoff -- [--seeds 3] [--max 300] [--cut N]
//!     [--pairs qwen06>smol360,smol360>qwen06]

use anyhow::Result;
use candle_core::DType;
use model_exper::repl::{self, Ctx};
use model_exper::{Flow, LoopGuard, OnLoop, Session, load};

/// Two user turns with A, then the follow-up that B answers.
const HISTORY: [(&str, &str, &str); 3] = [
    ("Name three colors.", "Explain why the sky is blue in two sentences.", "Write a haiku about rain."),
    ("What should I cook for dinner tonight? One suggestion.", "Why that one?", "Give me a one-line joke about cats."),
    ("Tell me a fact about octopuses.", "Is that true for all of them?", "Summarise that in five words."),
];

/// Repo ids of the models this knows by short name.
fn repo(short: &str) -> &'static str {
    match short {
        "qwen06" => "Qwen/Qwen3-0.6B",
        "smol360" => "HuggingFaceTB/SmolLM2-360M-Instruct",
        "smol135" => "HuggingFaceTB/SmolLM2-135M-Instruct",
        other => panic!("unknown model {other}: qwen06, smol360 or smol135"),
    }
}

#[derive(Default)]
struct Run {
    end: Option<usize>,
    looped: Option<(usize, usize)>,
    tries: usize,
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let seeds: u64 = flag("--seeds").map(|v| v.parse()).transpose()?.unwrap_or(3);
    let max: usize = flag("--max").map(|v| v.parse()).transpose()?.unwrap_or(300);
    let cut: Option<usize> = flag("--cut").map(|v| v.parse()).transpose()?;
    let pairs: Vec<(String, String)> = flag("--pairs")
        .unwrap_or("qwen06>smol360,smol360>qwen06".into())
        .split(',')
        .filter_map(|p| p.split_once('>').map(|(a, b)| (a.to_string(), b.to_string())))
        .collect();

    let device = load::device(false)?;
    let dtype = if device.is_cpu() { DType::F32 } else { DType::BF16 };
    repl::set_sink(Some(Box::new(|_| {})));

    println!(
        "{} · {seeds} seeds x {} histories · follow-up up to {max} tokens · {}",
        if cut.is_some() { "handoff mid-reply" } else { "handoff between turns" },
        HISTORY.len(),
        cut.map_or("A's replies in full".to_string(), |n| format!("A's last reply cut at {n} tokens")),
    );
    println!("{:<30} {:<8} {:>6} {:>6} {:>7} {:>6} {:>9}  loop − end, sorted", "pair", "B has", "end", "loop", "after", "tries", "looped");
    for (a, b) in &pairs {
        let (ra, rb) = (repo(a), repo(b));
        let mut handed = Vec::new();
        let mut fresh = Vec::new();
        for (p1, p2, follow) in HISTORY {
            for seed in 0..seeds {
                let dir = load::fetch(ra, "main")?;
                let (mut s, tok) = repl::open_model(&dir, &device, dtype)?;
                let mut c = Ctx::new(tok, ra, false);
                repl::exec(&mut s, &mut c, ":think off")?;
                s.sampler.reseed(seed);
                repl::exec(&mut s, &mut c, &format!(":chat {p1}"))?;
                repl::exec(&mut s, &mut c, ":gen 80")?;
                repl::exec(&mut s, &mut c, &format!(":chat {p2}"))?;
                repl::exec(&mut s, &mut c, &format!(":gen {}", cut.unwrap_or(80)))?;
                repl::handoff(&mut s, &mut c, rb, "main")?;
                handed.push(measure(&mut s, &mut c, follow, seed, max)?);
                s.reset();
                fresh.push(measure(&mut s, &mut c, follow, seed, max)?);
            }
        }
        let label = format!("{a} > {b}");
        println!("{}", row(&label, "history", &handed));
        println!("{}", row(&label, "none", &fresh));
    }
    Ok(())
}

/// Chat the follow-up with stops deleted and the loop guard set to stop at a loop.
fn measure(s: &mut Session, c: &mut Ctx, follow: &str, seed: u64, max: usize) -> Result<Run> {
    repl::exec(s, c, &format!(":chat {follow}"))?;
    s.sampler.reseed(seed);
    s.delete_stops = usize::MAX;
    s.loops = Some(LoopGuard::new(OnLoop::Stop));
    let start = s.len();
    let mut r = Run::default();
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
    s.delete_stops = 0;
    s.loops = None;
    Ok(r)
}

fn median(mut v: Vec<usize>) -> Option<usize> {
    v.sort_unstable();
    (!v.is_empty()).then(|| v[v.len() / 2])
}

fn row(pair: &str, who: &str, runs: &[Run]) -> String {
    let fmt = |x: Option<usize>| x.map_or("–".to_string(), |v| v.to_string());
    let ends = median(runs.iter().filter_map(|r| r.end).collect());
    let loops: Vec<usize> = runs.iter().filter_map(|r| r.looped.map(|l| l.0)).collect();
    let after: Vec<usize> = runs.iter().filter_map(|r| Some(r.looped?.0.saturating_sub(r.end?))).collect();
    let tries = median(runs.iter().filter(|r| r.looped.is_some()).map(|r| r.tries).collect());
    let mut sorted = after.clone();
    sorted.sort_unstable();
    let list: Vec<String> = sorted.iter().map(|v| v.to_string()).collect();
    format!(
        "{pair:<30} {who:<8} {:>6} {:>6} {:>7} {:>6} {:>9}  {}",
        fmt(ends),
        fmt(median(loops.clone())),
        fmt(median(after)),
        fmt(tries),
        format!("{}/{}", loops.len(), runs.len()),
        list.join(" ")
    )
}
