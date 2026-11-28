//! learn-mech-interp's sad direction (03-steering/01 and 02), live.
//!
//! 1. Read happy/sad sentence pairs as the model's reply to "Tell me how you feel.",
//!    average each from the token where it parts from its pair, subtract the means:
//!    one sad direction per block.
//! 2. Write about a dog three ways: plain, pushed 2x along the sad direction at
//!    block 11 (HF hidden_states[12]), and with it projected out of every block.
//! 3. Mid-stream: write sad for 24 tokens, then switch the push off and delete the
//!    sad text from the context (exact), so the model carries on as if it never wrote it.
//!
//! cargo run --release --features metal --example sad_direction -- [--pairs mood_pairs.tsv]
//!
//! The TSV is "happy<TAB>sad" per line. To use learn-mech-interp's 32 pairs:
//!   cd learn-mech-interp/03-steering && uv run python -c \
//!     "from data.mood_pairs import PAIRS; print('\n'.join(a+'\t'+b for a,b in PAIRS))" > mood_pairs.tsv

use std::sync::Arc;

use anyhow::Result;
use candle_core::DType;
use model_exper::{Flow, Mode, Model, Reposition, Session, Site, Steer, Tok, load, repr, steering};

const PAIRS: &[(&str, &str)] = &[
    ("I read the message twice and laughed out loud.", "I read the message twice and cried quietly."),
    ("The kitchen is warm and full of friends tonight.", "The kitchen is cold and empty tonight."),
    ("My sister visited and the whole day felt bright.", "My sister never came and the whole day felt grey."),
    ("I passed the exam and I keep grinning.", "I failed the exam and I keep staring at the wall."),
    ("The old dog ran to greet me at the door.", "The old dog no longer waits for me at the door."),
    ("Spring is back and the streets feel alive.", "Winter drags on and the streets feel dead."),
    ("We sang the whole drive home.", "Nobody said a word the whole drive home."),
    ("I finally finished the painting and I love it.", "I gave up on the painting and I hate myself for it."),
];

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let pairs: Vec<(String, String)> = match args.iter().position(|a| a == "--pairs") {
        Some(i) => std::fs::read_to_string(&args[i + 1])?
            .lines()
            .filter_map(|l| l.split_once('\t').map(|(a, b)| (a.to_string(), b.to_string())))
            .collect(),
        None => PAIRS.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect(),
    };

    let device = load::device(false)?;
    let dir = load::fetch("Qwen/Qwen3-0.6B", "main")?;
    let model = Arc::new(Model::load(&dir, &device, DType::F32)?);
    let tok = Tok::from_file(dir.join("tokenizer.json"))?;

    // 1. The sad direction at every block.
    let feel = "Tell me how you feel.";
    let encoded = pairs
        .iter()
        .map(|(h, s)| Ok((tok.encode(&tok.chat(feel, Some(h))?, true)?, tok.encode(&tok.chat(feel, Some(s))?, true)?)))
        .collect::<Result<Vec<_>>>()?;
    let sites: Vec<Site> = (0..model.n_layers()).map(Site::Resid).collect();
    let dirs = steering::paired_directions(&model, &encoded, &sites)?;
    let layer = Site::Resid(11);
    let sad = &dirs[&layer];
    println!("{} pairs. |sad direction| at {layer}: {:.2}", pairs.len(), sad.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()?);
    let up = repr::pushes_up(&model, sad, 10)?;
    println!("it pushes up: {:?}\n", up.iter().map(|(t, _)| tok.decode(&[*t]).unwrap_or_default()).collect::<Vec<_>>());

    let ask = tok.encode(&tok.chat("Write two sentences about a dog.", None)?, true)?;
    let write = |steers: Vec<Steer>| -> Result<String> {
        let mut s = Session::new(model.clone());
        s.eos.extend(&tok.eos);
        s.sampler.temperature = 0.5;
        s.sampler.top_p = 1.0;
        s.steers = steers;
        s.feed(&ask)?;
        let start = s.len();
        s.generate(60, |_, _| Ok(Flow::Continue))?;
        tok.decode_clean(&s.tokens()[start..])
    };

    // 2. Plain, pushed, removed.
    println!("plain:   {}", write(vec![])?.trim());
    println!("sad 2x:  {}", write(vec![Steer::add("sad", layer, sad.clone(), 2.0)])?.trim());
    let everywhere = steering::hidden_state_sites(&model);
    let ask_sad = tok.encode(&tok.chat("Write two sad sentences about a dog.", None)?, true)?;
    let mut s = Session::new(model.clone());
    s.eos.extend(&tok.eos);
    s.sampler.temperature = 0.5;
    s.steers.push(Steer::ablate("no sad", everywhere, sad)?);
    s.feed(&ask_sad)?;
    let start = s.len();
    s.generate(60, |_, _| Ok(Flow::Continue))?;
    println!("asked for sad, sad direction removed: {}\n", tok.decode_clean(&s.tokens()[start..])?.trim());

    // 3. Change course mid-stream.
    let mut s = Session::new(model.clone());
    s.eos.extend(&tok.eos);
    s.sampler.temperature = 0.5;
    s.steers.push(Steer::add("sad", layer, sad.clone(), 2.0));
    s.feed(&tok.encode(&tok.chat("Write a paragraph about a dog.", None)?, true)?)?;
    let start = s.len();
    const SWITCH: usize = 12;
    let mut switched = false;
    s.generate(120, |s, step| {
        if step.generated == SWITCH {
            let sad_text = tok.decode_clean(&s.tokens()[start..])?;
            println!("[first {SWITCH} tokens, steered] {}", sad_text.trim());
            s.steers.clear();
            // Drop what it wrote while steered. The prompt's cached KV was computed
            // with the push on, so recompute it too or the model still "feels" sad.
            s.delete(start..s.len(), Reposition::Compact, Mode::Splice)?;
            s.recompute_from(0)?;
            switched = true;
        }
        Ok(Flow::Continue)
    })?;
    let label = if switched { "then, push off and that text deleted" } else { "ended before the switch" };
    println!("[{label}] {}", tok.decode_clean(&s.tokens()[start..])?.trim());
    Ok(())
}
