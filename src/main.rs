//! The terminal REPL for live context surgery and steering (see `repl` in the library
//! for the commands), and `--serve`, the web playground.

mod serve;

use std::io::{BufRead, IsTerminal, Write};
use std::path::PathBuf;

use anyhow::Result;
use candle_core::DType;
use clap::Parser;
use model_exper::load;
use model_exper::repl::{Ctx, exec, load_assets, open_model};

#[derive(Parser)]
#[command(about = "Edit a running model's context and KV cache, steer it, and look inside")]
struct Args {
    /// Hugging Face repo (llama, mistral, qwen2 or qwen3 architecture)
    #[arg(long, default_value = "Qwen/Qwen3-0.6B")]
    model: String,
    #[arg(long, default_value = "main")]
    revision: String,
    /// Local model directory (config.json, tokenizer.json, *.safetensors) instead of the Hub
    #[arg(long)]
    model_dir: Option<PathBuf>,
    /// Run on the CPU even if Metal/CUDA was compiled in
    #[arg(long)]
    cpu: bool,
    /// f32, f16 or bf16 (default: f32 on CPU, bf16 on GPU)
    #[arg(long)]
    dtype: Option<String>,
    #[arg(long, default_value_t = 0.7)]
    temperature: f32,
    #[arg(long, default_value_t = 0.9)]
    top_p: f32,
    #[arg(long, default_value_t = 1.0)]
    repeat_penalty: f32,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// A REPL line to run first (repeatable)
    #[arg(short = 'e', long = "exec")]
    exec: Vec<String>,
    /// A file of REPL lines to run first
    #[arg(long)]
    script: Option<PathBuf>,
    /// Exit after -e / --script instead of opening the prompt
    #[arg(long)]
    batch: bool,
    /// Serve the web playground at this address (e.g. 127.0.0.1:8077) instead of the prompt
    #[arg(long, num_args = 0..=1, default_missing_value = "127.0.0.1:8077")]
    serve: Option<String>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let device = load::device(args.cpu)?;
    let dtype = match &args.dtype {
        Some(d) => load::parse_dtype(d)?,
        None if device.is_cpu() => DType::F32,
        None => DType::BF16,
    };
    let dir = match &args.model_dir {
        Some(d) => d.clone(),
        None => load::fetch(&args.model, &args.revision)?,
    };
    let (mut s, tok) = open_model(&dir, &device, dtype)?;
    s.sampler.temperature = args.temperature;
    s.sampler.top_p = args.top_p;
    s.sampler.repeat_penalty = args.repeat_penalty;
    s.sampler.reseed(args.seed);
    let name = args.model_dir.as_ref().map(|d| d.display().to_string()).unwrap_or(args.model.clone());
    let mut c = Ctx::new(tok, name, args.serve.is_none() && std::io::stdout().is_terminal());

    // The saved persona space and directions for this model, if any were built.
    if let Err(e) = load_assets(&mut s, &mut c) {
        eprintln!("saved directions / persona space not loaded: {e:#}");
    }

    let mut lines: Vec<String> = Vec::new();
    if let Some(p) = &args.script {
        lines.extend(std::fs::read_to_string(p)?.lines().map(String::from));
    }
    lines.extend(args.exec.iter().cloned());
    for l in &lines {
        if !l.trim().is_empty() && !l.trim_start().starts_with('#') {
            println!("{}", c.dim(&format!("» {l}")));
        }
        match exec(&mut s, &mut c, l) {
            Ok(true) => return Ok(()),
            Ok(false) => {}
            Err(e) => {
                eprintln!("error: {e:#}");
                if args.batch {
                    std::process::exit(1);
                }
            }
        }
    }
    if args.batch {
        return Ok(());
    }
    if let Some(addr) = &args.serve {
        return serve::run(&mut s, &mut c, addr);
    }

    println!("{}", c.dim("type :help for commands"));
    let stdin = std::io::stdin();
    let mut line = String::new();
    loop {
        print!("» ");
        std::io::stdout().flush()?;
        line.clear();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        match exec(&mut s, &mut c, &line) {
            Ok(true) => break,
            Ok(false) => {}
            Err(e) => eprintln!("error: {e:#}"),
        }
    }
    Ok(())
}
