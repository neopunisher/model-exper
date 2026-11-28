//! Interactive REPL for live context surgery and steering.

/// REPL output: stdout, or the web page's event stream while `--serve` runs a command.
macro_rules! out {
    ($($t:tt)*) => { crate::serve::emit_text(format!($($t)*)) };
}
macro_rules! outln {
    () => { crate::serve::emit_text("\n".to_string()) };
    ($($t:tt)*) => { crate::serve::emit_text(format!("{}\n", format!($($t)*))) };
}

mod serve;

use std::collections::HashMap;
use std::io::{BufRead, IsTerminal, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use candle_core::{DType, Tensor};
use clap::Parser;
use model_exper::persona::{self, PersonaData, PersonaSpace};
use model_exper::{
    Flow, Mode, Model, Origin, Reposition, Session, Site, Snapshot, SlotSpec, Steer, Tok, load,
    repr, steering,
};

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

const HELP: &str = r#"Text without a leading ':' is appended to the context as is (\n = newline).
Ranges: 5..12  5..  ..12  -20.. (last 20)  7 (one slot)  /some text/ (its last occurrence)
Sites: embed  resid.L  resid_mid.L  attn_out.L  mlp_out.L  neurons.L  heads.L  final   (L = block, from 0;
       resid.11 is HF hidden_states[12], "layer 12" in learn-mech-interp)

context
  :chat MSG               user turn in the model's chat format, then open the assistant's turn
  :system MSG             system turn
  :gen [N]                generate up to N tokens (default 128), streaming
  :step                   generate one token
  :text                   the context, with [slot] markers every 10 slots
  :ctx [RANGE]            slots as a table: index, position, origin, flags, token
  :find TEXT              slot ranges where TEXT occurs
edits (Splice by default: the rest of the cache keeps its old KV; add ! or 'exact' to recompute it)
  :del RANGE [gap] [exact]          delete; positions close up unless 'gap'
  :rep[!] RANGE TEXT                replace (keeps the old text's leading space; "TEXT" = exactly this)
  :ins[!] SLOT|end "TEXT"           insert before SLOT
  :hide RANGE [exact] / :unhide RANGE [exact]    mask from attention, keep in cache
  :shift RANGE D                    move positions by D (cached keys re-rotated)
  :recompute [SLOT]                 recompute KV from SLOT (default 0)
  :evict SINK RECENT                keep first SINK + last RECENT slots (attention-sink window)
  :truncate N
  :swap[!] [exact]                  swap every user/assistant label: its replies become the user's
                                    (think blocks leave turns that become user turns)
  :selftalk [TURNS] [TOKENS] [exact]  talk to itself: swap, answer, repeat (default 3 turns, 80 tokens)
  :undo  :snap NAME  :restore NAME  :reset
steering
  :dir NAME TEXT_A | TEXT_B         direction A->B at every block (mean difference, first token skipped)
  :pairs NAME FILE [PROMPT]         direction a->b from a file of "a | b" (or tab) pairs, each averaged from
                                    where the pair differs; with PROMPT, sentences are read as replies to it
  :groups FILE [PROMPT]             one direction per category of a scenes file ("joy: ..." blocks), each
                                    category minus the mean of the others (see data/emotions/scenes.txt)
  :steer NAME SITE ALPHA [writing]  add ALPHA x the NAME direction (from SITE) at SITE; 'writing' = only generated tokens
  :ablate NAME SITE [at SITE...]    project NAME's SITE direction out (default: at embed and every block)
  :neuron L N VALUE [writing]       push MLP neuron N of block L by VALUE
  :scale SITE I,J,.. ALPHA          multiply components (e.g. neurons) by ALPHA (0 = knock out)
  :steers                           list;  :steer off|on|rm I  :steer alpha I A  :steer clear
  :dirs [save [PREFIX] | load NAME PATH]   (save default: the model's assets dir, see :model)
looking inside
  :top [K]                next-token distribution
  :compare [STEPS] [K]    greedy look-ahead: top K for the next STEPS tokens as running, with steering
                          off, and before the latest edit (raw probabilities, before sampling settings)
  :lens [K]               logit lens at the last position, every block
  :near SLOT [K]          tokens nearest to a slot's input embedding
  :pushes NAME SITE [K]   tokens a direction writes towards
  :soft A B [T]           append a soft token (1-T)*emb(A) + T*emb(B)
persona space (after Lu et al. 2026, "The Assistant Axis"; blocks counted from 0)
  :persona build [tokens=N roles=FILE questions=FILE out=DIR]   run role rollouts (minutes), save
  :persona load [DIR]                default: the model's assets dir (out/persona for Qwen3-0.6B)
  :persona layer L                   analyse block L (default: the middle block)
  :persona info                      variance per PC, PC1 vs the Assistant Axis, roles at each end
  :persona map [A B]                 every role's coordinates on PCs A and B (in role std units)
  :persona where [RANGE]             where the context sits: axis projection, PC coords, nearest roles
  :persona trace                     axis projection of every generated turn (persona drift)
  :persona go ROLE [ALPHA] [k=K] [writing]   steer the Assistant towards ROLE in the top-K PCs (default 2x)
  :persona go pc1=-2 pc3=1 [writing]         ...or move along PCs, in role std units
  :persona axis ALPHA [writing]      add ALPHA x the axis (+ = more Assistant, -1 = the role centroid)
  :persona clamp ROLE|pcN=V.. [ALPHA] [k=K]  pin every token's PC coordinates there
  :persona cap [PCT] [A..B]          activation capping: floor the axis projection at the PCT-th
                                     percentile of role rollouts (default 25, upper-middle blocks)
automation (run during :gen, right after a token is made)
  :every N CMD            e.g.  :every 32 :evict 4 256
  :when TEXT CMD          e.g.  :when "sorry" :del /sorry/
  :rules [clear]
other
  :sample temp=T top_p=P top_k=K rep=R seed=S
  :think on|off           Qwen3 thinking blocks in :chat
  :model REPO|DIR [REV]   switch the running model (downloads if not cached); loads its saved directions
                          and persona space (out/ for Qwen/Qwen3-0.6B, else out/models/<repo>/)
  :models                 open models this can run, by family and size, and which are cached
  :info  :help  :quit"#;

#[derive(Clone)]
enum Trigger {
    Every(usize),
    Text(String),
}

#[derive(Clone)]
struct Rule {
    trigger: Trigger,
    cmd: String,
}

struct Ctx {
    tok: Tok,
    rules: Vec<Rule>,
    snaps: HashMap<String, Snapshot>,
    undo: Vec<Snapshot>,
    dirs: HashMap<String, HashMap<Site, Tensor>>,
    persona: Option<(PersonaData, PersonaSpace)>,
    model_name: String,
    color: bool,
    in_gen: bool,
    /// The context before the most recent edit, while that edit is the latest change.
    edit_base: Option<(String, Snapshot)>,
}

impl Ctx {
    fn paint(&self, s: &str, origin: Origin, visible: bool) -> String {
        if !self.color {
            return s.to_string();
        }
        let c = match origin {
            Origin::Prompt => "",
            Origin::Generated => "\x1b[32m",
            Origin::Inserted => "\x1b[36m",
            Origin::Soft => "\x1b[35m",
        };
        let h = if visible { "" } else { "\x1b[2;9m" };
        format!("{c}{h}{s}\x1b[0m")
    }

    fn dim(&self, s: &str) -> String {
        if self.color { format!("\x1b[2m{s}\x1b[0m") } else { s.to_string() }
    }
}

fn unescape(s: &str) -> String {
    s.replace("\\n", "\n").replace("\\t", "\t")
}

fn piece_of(s: &Session, tok: &Tok, i: usize) -> Result<String> {
    let from = i.saturating_sub(7);
    let ids: Vec<u32> = s.cache().slots()[from..=i].iter().map(|x| x.token).collect();
    tok.piece_at(&ids, ids.len() - 1)
}

fn parse_range(spec: &str, s: &Session, tok: &Tok) -> Result<Range<usize>> {
    let len = s.len() as i64;
    if let Some(text) = spec.strip_prefix('/').and_then(|x| x.strip_suffix('/')) {
        let hits = tok.find_all(&s.tokens(), &unescape(text))?;
        return hits.last().cloned().with_context(|| format!("{text:?} is not in the context"));
    }
    let idx = |x: &str, default: i64| -> Result<usize> {
        if x.is_empty() {
            return Ok(default as usize);
        }
        let v: i64 = x.parse().with_context(|| format!("bad slot {x:?}"))?;
        let v = if v < 0 { len + v } else { v };
        ensure!((0..=len).contains(&v), "slot {x} is outside 0..{len}");
        Ok(v as usize)
    };
    let r = match spec.split_once("..") {
        Some((a, b)) => idx(a, 0)?..idx(b, len)?,
        None => {
            let a = idx(spec, 0)?;
            a..a + 1
        }
    };
    ensure!(r.start <= r.end && r.end as i64 <= len, "bad range {spec}");
    Ok(r)
}

/// Split off the first whitespace-separated word.
fn word(s: &str) -> (&str, &str) {
    let s = s.trim_start();
    match s.find(char::is_whitespace) {
        Some(i) => (&s[..i], s[i..].trim_start()),
        None => (s, ""),
    }
}

fn parse_site(s: &str) -> Result<Site> {
    Site::parse(s).with_context(|| format!("unknown site {s:?} (try resid.11, neurons.4, embed)"))
}

fn show_tokens(c: &Ctx, list: &[(u32, f32)]) -> String {
    list.iter()
        .map(|(t, p)| format!("{:?} {:.3}", c.tok.decode(&[*t]).unwrap_or_default(), p))
        .collect::<Vec<_>>()
        .join("  ")
}

fn encode_for(s: &Session, c: &Ctx, text: &str) -> Result<Vec<u32>> {
    c.tok.encode(&unescape(text), s.is_empty())
}

fn print_text(s: &Session, c: &Ctx) -> Result<()> {
    let ids = s.tokens();
    let pieces = c.tok.pieces(&ids)?;
    let mut out = String::new();
    for (i, (p, slot)) in pieces.iter().zip(s.cache().slots()).enumerate() {
        if i % 10 == 0 {
            out += &c.dim(&format!("[{i}]"));
        }
        out += &c.paint(p, slot.origin, slot.visible);
    }
    outln!("{out}");
    Ok(())
}

fn print_ctx(s: &Session, c: &Ctx, r: Range<usize>) -> Result<()> {
    let ids = s.tokens();
    for i in r {
        let slot = &s.cache().slots()[i];
        let piece = c.tok.piece_at(&ids, i)?;
        let origin = match slot.origin {
            Origin::Prompt => "prompt",
            Origin::Generated => "gen",
            Origin::Inserted => "ins",
            Origin::Soft => "soft",
        };
        let flags = if slot.visible { "" } else { "hidden" };
        outln!("{i:>6} {:>6}  {origin:<6} {flags:<6} {}", slot.pos, c.paint(&format!("{piece:?}"), slot.origin, slot.visible));
    }
    Ok(())
}

fn mode_of(bang: bool, rest: &str) -> (Mode, String) {
    let mut words: Vec<&str> = rest.split_whitespace().collect();
    let exact = bang || words.last() == Some(&"exact");
    if words.last() == Some(&"exact") {
        words.pop();
    }
    (if exact { Mode::Exact } else { Mode::Splice }, words.join(" "))
}

const MUTATING: &[&str] = &[
    "chat", "system", "gen", "step", "del", "rep", "rep!", "ins", "ins!", "hide", "unhide", "shift",
    "recompute", "evict", "truncate", "soft", "reset", "feed", "swap", "swap!", "selftalk",
];

/// Mutating commands that edit the context rather than add to it or start over.
const EDITS: &[&str] = &["del", "rep", "rep!", "ins", "ins!", "hide", "unhide", "shift", "recompute", "evict", "truncate", "soft", "swap", "swap!"];

fn exec(s: &mut Session, c: &mut Ctx, line: &str) -> Result<bool> {
    let line = line.trim_end_matches(['\r', '\n']);
    if line.trim().is_empty() || line.trim_start().starts_with('#') {
        return Ok(false);
    }
    let Some(cmdline) = line.strip_prefix(':') else {
        c.edit_base = None;
        c.undo.push(s.snapshot());
        let ids = encode_for(s, c, line)?;
        s.feed(&ids)?;
        return Ok(false);
    };
    let (cmd, rest) = word(cmdline);
    if matches!(cmd, "restore" | "undo" | "model") {
        c.edit_base = None;
    }
    if MUTATING.contains(&cmd) && !c.in_gen {
        let before = s.snapshot();
        c.edit_base = EDITS.contains(&cmd).then(|| (cmdline.trim().to_string(), before.clone()));
        c.undo.push(before);
        if c.undo.len() > 50 {
            c.undo.remove(0);
        }
    }
    match cmd {
        "q" | "quit" | "exit" => return Ok(true),
        "help" | "h" => outln!("{HELP}"),
        "feed" => {
            let ids = encode_for(s, c, rest)?;
            s.feed(&ids)?;
        }
        "chat" | "system" => {
            let role = if cmd == "chat" { "user" } else { "system" };
            let text = c.tok.turn(role, &unescape(rest), &s.tokens(), cmd == "chat")?;
            let ids = c.tok.encode(&text, s.is_empty())?;
            s.feed(&ids)?;
        }
        "gen" => {
            let n = if rest.is_empty() { 128 } else { rest.parse()? };
            generate(s, c, n)?;
        }
        "step" => {
            let st = s.step()?;
            match st.slot {
                Some(i) => outln!("{:?}", piece_of(s, &c.tok, i)?),
                None => outln!("{}", c.dim("[end of sequence]")),
            }
        }
        "text" => print_text(s, c)?,
        "ctx" => {
            let r = if rest.is_empty() { s.len().saturating_sub(40)..s.len() } else { parse_range(rest, s, &c.tok)? };
            print_ctx(s, c, r)?;
        }
        "find" => {
            let hits = c.tok.find_all(&s.tokens(), &unescape(rest))?;
            if hits.is_empty() {
                outln!("not found");
            }
            for h in hits {
                outln!("{}..{}", h.start, h.end);
            }
        }
        "del" => {
            let (spec, opts) = word(rest);
            let r = parse_range(spec, s, &c.tok)?;
            let rep = if opts.contains("gap") { Reposition::KeepGaps } else { Reposition::Compact };
            let mode = if opts.contains("exact") { Mode::Exact } else { Mode::Splice };
            s.delete(r.clone(), rep, mode)?;
            outln!("{}", c.dim(&format!("deleted {}..{}, {} slots left", r.start, r.end, s.len())));
        }
        "rep" | "rep!" | "ins" | "ins!" => {
            let (spec, text) = word(rest);
            let (mode, _) = mode_of(cmd.ends_with('!'), "");
            // "quoted" text is used exactly; unquoted text inherits a leading space
            // from the tokens it replaces (" otter" -> " penguin").
            let quoted = text.len() >= 2 && text.starts_with('"') && text.ends_with('"');
            let mut text = unescape(if quoted { &text[1..text.len() - 1] } else { text });
            let new = if cmd.starts_with("rep") {
                let r = parse_range(spec, s, &c.tok)?;
                if !quoted && !text.starts_with(' ') && r.start < s.len() && piece_of(s, &c.tok, r.start)?.starts_with(' ') {
                    text.insert(0, ' ');
                }
                let ids = c.tok.encode(&text, false)?;
                s.replace_tokens(r, &ids, mode)?
            } else {
                let at = if spec == "end" { s.len() } else { parse_range(spec, s, &c.tok)?.start };
                let ids = c.tok.encode(&text, false)?;
                s.insert_tokens(at, &ids, mode)?
            };
            outln!("{}", c.dim(&format!("now {}..{} ({mode:?})", new.start, new.end)));
        }
        "hide" | "unhide" => {
            let (spec, opts) = word(rest);
            let r = parse_range(spec, s, &c.tok)?;
            let (mode, _) = mode_of(false, opts);
            if cmd == "hide" { s.hide(r, mode)? } else { s.unhide(r, mode)? }
        }
        "shift" => {
            let (spec, d) = word(rest);
            let r = parse_range(spec, s, &c.tok)?;
            s.shift(r, d.trim().parse()?)?;
        }
        "recompute" => s.recompute_from(if rest.is_empty() { 0 } else { rest.parse()? })?,
        "evict" => {
            let (a, b) = word(rest);
            let n = s.evict(a.parse()?, b.trim().parse()?)?;
            outln!("{}", c.dim(&format!("evicted {n}, {} slots left", s.len())));
        }
        "truncate" => s.truncate(rest.trim().parse()?)?,
        "undo" => match c.undo.pop() {
            Some(snap) => s.restore(snap),
            None => outln!("nothing to undo"),
        },
        "snap" => {
            c.snaps.insert(rest.trim().to_string(), s.snapshot());
        }
        "restore" => {
            let snap = c.snaps.get(rest.trim()).with_context(|| format!("no snapshot {rest:?}"))?.clone();
            c.undo.push(s.snapshot());
            s.restore(snap);
        }
        "reset" => s.reset(),
        "top" => {
            let k = if rest.is_empty() { 10 } else { rest.parse()? };
            let top = s.top_next(k)?;
            outln!("{}", show_tokens(c, &top));
        }
        "lens" => {
            let k = if rest.is_empty() { 5 } else { rest.parse()? };
            s.next_logits()?;
            for (l, top) in s.logit_lens(k)?.iter().enumerate() {
                outln!("resid.{l:<3} {}", show_tokens(c, top));
            }
        }
        "near" => {
            let (i, k) = word(rest);
            let k = if k.is_empty() { 8 } else { k.parse()? };
            let e = s.slot_embedding(i.parse()?)?;
            outln!("{}", show_tokens(c, &repr::nearest_tokens(s.model(), &e, k, repr::Vocab::Input)?));
        }
        "soft" => {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            ensure!(parts.len() >= 2, ":soft A B [T]");
            let t: f32 = parts.get(2).map(|x| x.parse()).transpose()?.unwrap_or(0.5);
            let a = *c.tok.encode(&unescape(parts[0]), false)?.first().context("empty")?;
            let b = *c.tok.encode(&unescape(parts[1]), false)?.first().context("empty")?;
            let e = repr::mix(s.model(), &[(a, 1.0 - t), (b, t)])?;
            s.feed_specs(vec![SlotSpec::soft(e, if t < 0.5 { a } else { b })])?;
        }
        "dir" => {
            let (name, texts) = word(rest);
            let (a, b) = texts.split_once('|').context(":dir NAME TEXT_A | TEXT_B")?;
            let a = c.tok.encode(&unescape(a.trim()), true)?;
            let b = c.tok.encode(&unescape(b.trim()), true)?;
            let sites = steering::hidden_state_sites(s.model());
            let d = steering::mean_difference(s.model(), &[a], &[b], &sites, 1)?;
            report_dir(c, s, name, &d)?;
            c.dirs.insert(name.to_string(), d);
        }
        "pairs" => {
            let (name, rest) = word(rest);
            let (path, prompt) = word(rest);
            // With a PROMPT, each sentence is read as the assistant's reply to it.
            let wrap = |x: &str| -> Result<String> {
                if prompt.is_empty() { Ok(x.to_string()) } else { c.tok.chat(prompt, Some(x)) }
            };
            let mut pairs = Vec::new();
            for (a, b) in steering::read_pairs(path)? {
                pairs.push((c.tok.encode(&wrap(&a)?, true)?, c.tok.encode(&wrap(&b)?, true)?));
            }
            let sites = steering::hidden_state_sites(s.model());
            let d = steering::paired_directions(s.model(), &pairs, &sites)?;
            outln!("{}", c.dim(&format!("{} pairs", pairs.len())));
            report_dir(c, s, name, &d)?;
            c.dirs.insert(name.to_string(), d);
        }
        "groups" => {
            let (path, prompt) = word(rest);
            let g = steering::read_groups(path)?;
            let wrap = |x: &str| -> Result<String> {
                if prompt.is_empty() { Ok(x.to_string()) } else { c.tok.chat(prompt, Some(x)) }
            };
            let rows = g
                .rows
                .iter()
                .map(|r| r.iter().map(|x| c.tok.encode(&wrap(x)?, true)).collect::<Result<Vec<_>>>())
                .collect::<Result<Vec<_>>>()?;
            let sites = steering::hidden_state_sites(s.model());
            let dirs = steering::one_vs_rest(s.model(), &rows, &sites)?;
            let mid = Site::Resid(s.model().n_layers() / 2);
            let mut summary = Vec::new();
            for (name, d) in g.names.iter().zip(dirs) {
                summary.push(format!("{name} {:.1}", norm(&d[&mid])?));
                c.dirs.insert(name.clone(), d);
            }
            outln!("{} scenes · |direction| at {mid}: {}", rows.len(), summary.join("  "));
        }
        "persona" => persona_cmd(s, c, rest)?,
        "model" => {
            let (repo, rev) = word(rest);
            ensure!(!repo.is_empty(), ":model REPO [REVISION]  (:models lists the cached ones)");
            ensure!(!c.in_gen, ":model can't run inside a rule");
            switch_model(s, c, repo, if rev.trim().is_empty() { "main" } else { rev.trim() })?;
        }
        "swap" | "swap!" => {
            let (mode, _) = mode_of(cmd == "swap!", rest);
            let n = model_exper::swap_roles(s, &c.tok, mode)?;
            outln!("swapped {n} user/assistant labels ({mode:?})");
        }
        "selftalk" => {
            ensure!(!c.in_gen, ":selftalk can't run inside a rule");
            let (mode, rest) = mode_of(false, rest);
            let w: Vec<&str> = rest.split_whitespace().collect();
            let turns = w.first().map(|x| x.parse()).transpose()?.unwrap_or(3);
            let max = w.get(1).map(|x| x.parse()).transpose()?.unwrap_or(80);
            c.in_gen = true;
            let res = model_exper::self_talk(s, &c.tok, turns, max, mode, |s, ev| {
                match ev {
                    model_exper::Talk::Turn { turn, swapped } => {
                        let who = if swapped > 0 { format!("swapped {swapped} labels; ") } else { String::new() };
                        outln!("\n{}", c.dim(&format!("[turn {}: {who}answering as the assistant]", turn + 1)));
                    }
                    model_exper::Talk::Token { step, .. } => {
                        if let Some(i) = step.slot {
                            let piece = piece_of(s, &c.tok, i)?;
                            out!("{}", c.paint(&piece, Origin::Generated, true));
                            serve::on_token(s, c, i, &piece)?;
                        }
                    }
                }
                Ok(if serve::take_stop() { Flow::Stop } else { Flow::Continue })
            });
            c.in_gen = false;
            outln!();
            let stops = res?;
            outln!("{}", c.dim(&format!("[{} turns: {stops:?} · {} slots]", stops.len(), s.len())));
        }
        "compare" => {
            let w: Vec<&str> = rest.split_whitespace().collect();
            let steps = w.first().map(|x| x.parse()).transpose()?.unwrap_or(4);
            let k = w.get(1).map(|x| x.parse()).transpose()?.unwrap_or(5);
            let v = next_compare(s, c, steps, k)?;
            for cond in v["conditions"].as_array().into_iter().flatten() {
                outln!("{}  ({})", cond["name"].as_str().unwrap_or(""), cond["detail"].as_str().unwrap_or(""));
                for (i, step) in cond["steps"].as_array().into_iter().flatten().enumerate() {
                    let cells: Vec<String> = step
                        .as_array()
                        .into_iter()
                        .flatten()
                        .map(|t| format!("{:?} {:.0}%", t["piece"].as_str().unwrap_or(""), t["p"].as_f64().unwrap_or(0.0) * 100.0))
                        .collect();
                    outln!("  +{}  {}", i + 1, cells.join("  "));
                }
            }
        }
        "models" => {
            let mut family = String::new();
            for m in model_catalog() {
                let f = m["family"].as_str().unwrap_or("");
                if f != family {
                    outln!("{f}");
                    family = f.to_string();
                }
                let repo = m["repo"].as_str().unwrap_or("");
                let size = m["download_gb"].as_f64().map(|g| format!("≈{g} GB")).unwrap_or_default();
                let tags: Vec<&str> = [
                    (repo == c.model_name).then_some("running"),
                    m["cached"].as_bool().unwrap_or(false).then_some("cached"),
                    m["gated"].as_bool().unwrap_or(false).then_some("gated: needs HF_TOKEN"),
                    m["note"].as_str().filter(|n| !n.is_empty()),
                ]
                .into_iter()
                .flatten()
                .collect();
                outln!("  {repo:<38} {size:>9}  {}", tags.join(" · "));
            }
        }
        "steer" => steer_cmd(s, c, rest)?,
        "steers" => list_steers(s),
        "ablate" => {
            let (name, rest) = word(rest);
            let (site, rest) = word(rest);
            let site = parse_site(site)?;
            let v = c.dirs.get(name).and_then(|d| d.get(&site)).with_context(|| format!("no direction {name} at {site}"))?;
            let at: Vec<Site> = match rest.strip_prefix("at") {
                Some(list) => list.split_whitespace().map(parse_site).collect::<Result<_>>()?,
                None => steering::hidden_state_sites(s.model()),
            };
            s.steers.push(Steer::ablate(format!("ablate {name}@{site}"), at, v)?);
            list_steers(s);
        }
        "neuron" => {
            let p: Vec<&str> = rest.split_whitespace().collect();
            ensure!(p.len() >= 3, ":neuron LAYER NEURON VALUE [writing]");
            let (l, n, v): (usize, usize, f32) = (p[0].parse()?, p[1].parse()?, p[2].parse()?);
            let mut delta = vec![0f32; s.model().cfg.intermediate_size];
            *delta.get_mut(n).context("no such neuron")? = 1.0;
            let t = Tensor::new(delta, s.model().device())?.to_dtype(s.model().dtype())?;
            let mut st = Steer::add(format!("neuron {l}/{n}"), Site::Neurons(l), t, v);
            if p.get(3) == Some(&"writing") {
                st = st.when(steering::When::Writing);
            }
            s.steers.push(st);
            list_steers(s);
        }
        "scale" => {
            let p: Vec<&str> = rest.split_whitespace().collect();
            ensure!(p.len() == 3, ":scale SITE I,J,.. ALPHA");
            let idx = p[1].split(',').map(|x| x.parse::<usize>()).collect::<Result<Vec<_>, _>>()?;
            s.steers.push(Steer::scale(format!("scale {}", p[1]), parse_site(p[0])?, idx, p[2].parse()?));
            list_steers(s);
        }
        "pushes" => {
            let p: Vec<&str> = rest.split_whitespace().collect();
            ensure!(p.len() >= 2, ":pushes NAME SITE [K]");
            let site = parse_site(p[1])?;
            let v = c.dirs.get(p[0]).and_then(|d| d.get(&site)).context("no such direction")?;
            let k = p.get(2).map(|x| x.parse()).transpose()?.unwrap_or(12);
            let up = repr::pushes_up(s.model(), v, k)?;
            outln!("{}", show_tokens(c, &up));
        }
        "dirs" => {
            let (sub, arg) = word(rest);
            match sub {
                "" => {
                    for (n, d) in &c.dirs {
                        outln!("{n}: {} sites", d.len());
                    }
                }
                "save" => {
                    let default = assets_dir(&c.model_name).join("dirs").join("d").display().to_string();
                    let prefix = if arg.trim().is_empty() { default.as_str() } else { arg.trim() };
                    if let Some(parent) = Path::new(prefix).parent() {
                        std::fs::create_dir_all(parent)?;
                    }
                    for (n, d) in &c.dirs {
                        let path = format!("{}.{n}.safetensors", prefix.trim_end_matches(".safetensors"));
                        steering::save_directions(d, &path)?;
                        outln!("saved {path}");
                    }
                }
                "load" => {
                    let (name, path) = word(arg);
                    let d = steering::load_directions(path.trim(), s.model().device())?;
                    c.dirs.insert(name.to_string(), d);
                }
                _ => bail!(":dirs [save PATH | load NAME PATH]"),
            }
        }
        "every" => {
            let (n, cmd) = word(rest);
            c.rules.push(Rule { trigger: Trigger::Every(n.parse()?), cmd: cmd.to_string() });
        }
        "when" => {
            let rest = rest.trim();
            let (text, cmd) = if let Some(r) = rest.strip_prefix('"') {
                r.split_once('"').context(":when \"TEXT\" CMD")?
            } else {
                word(rest)
            };
            c.rules.push(Rule { trigger: Trigger::Text(unescape(text)), cmd: cmd.trim().to_string() });
        }
        "rules" => {
            if rest.trim() == "clear" {
                c.rules.clear();
            }
            for r in &c.rules {
                match &r.trigger {
                    Trigger::Every(n) => outln!("every {n}: {}", r.cmd),
                    Trigger::Text(t) => outln!("when {t:?}: {}", r.cmd),
                }
            }
        }
        "sample" => {
            for kv in rest.split_whitespace() {
                let (k, v) = kv.split_once('=').context("use key=value")?;
                match k {
                    "temp" | "temperature" => s.sampler.temperature = v.parse()?,
                    "top_p" => s.sampler.top_p = v.parse()?,
                    "top_k" => s.sampler.top_k = v.parse()?,
                    "rep" => s.sampler.repeat_penalty = v.parse()?,
                    "seed" => s.sampler.reseed(v.parse()?),
                    _ => bail!("unknown sampling option {k}"),
                }
            }
            let p = &s.sampler;
            outln!("temp={} top_p={} top_k={} rep={}", p.temperature, p.top_p, p.top_k, p.repeat_penalty);
        }
        "think" => c.tok.thinking = rest.trim() == "on",
        "info" => {
            let m = s.model();
            outln!(
                "{} · {} blocks · hidden {} · {} heads ({} kv) · {:?} on {:?}",
                m.cfg.model_type, m.n_layers(), m.hidden_size(), m.cfg.num_attention_heads,
                m.cfg.kv_heads(), m.dtype(), m.device()
            );
            outln!(
                "{} slots · next position {} · KV cache {:.1} MB · {} steers · {} rules · template {:?}",
                s.len(), s.cache().next_pos(), s.cache().memory_bytes() as f64 / 1e6,
                s.steers.len(), c.rules.len(), c.tok.template
            );
        }
        other => bail!("unknown command :{other} (try :help)"),
    }
    Ok(false)
}

fn report_dir(c: &Ctx, s: &Session, name: &str, d: &HashMap<Site, Tensor>) -> Result<()> {
    let mut sites: Vec<&Site> = d.keys().collect();
    sites.sort();
    let norms = sites
        .iter()
        .map(|site| Ok(format!("{}:{:.1}", site.layer().map(|l| l.to_string()).unwrap_or("e".into()), norm(&d[site])?)))
        .collect::<Result<Vec<_>>>()?;
    outln!("{name}: |direction| per block  {}", c.dim(&norms.join(" ")));
    if let Some(r) = s.last_residuals().get(s.model().n_layers() / 2) {
        outln!("{}", c.dim(&format!("(residual norm at the middle block, last position: {:.1})", norm(r)?)));
    }
    Ok(())
}

fn norm(t: &Tensor) -> Result<f32> {
    Ok(t.to_dtype(DType::F32)?.sqr()?.sum_all()?.sqrt()?.to_scalar()?)
}

fn steer_cmd(s: &mut Session, c: &mut Ctx, rest: &str) -> Result<()> {
    let p: Vec<&str> = rest.split_whitespace().collect();
    match p.as_slice() {
        ["clear"] => s.steers.clear(),
        ["off", i] => s.steers.get_mut(i.parse::<usize>()?).context("no such steer")?.enabled = false,
        ["on", i] => s.steers.get_mut(i.parse::<usize>()?).context("no such steer")?.enabled = true,
        ["rm", i] => {
            let i: usize = i.parse()?;
            ensure!(i < s.steers.len(), "no such steer");
            s.steers.remove(i);
        }
        ["alpha", i, a] => s.steers.get_mut(i.parse::<usize>()?).context("no such steer")?.alpha = a.parse()?,
        [name, site, alpha, opts @ ..] => {
            let site = parse_site(site)?;
            let v = c.dirs.get(*name).and_then(|d| d.get(&site)).with_context(|| format!("no direction {name} at {site}"))?;
            let mut st = Steer::add(format!("{name}@{site}"), site, v.clone(), alpha.parse()?);
            if opts.contains(&"writing") {
                st = st.when(steering::When::Writing);
            }
            s.steers.push(st);
        }
        _ => bail!(":steer NAME SITE ALPHA [writing] | off|on|rm I | alpha I A | clear"),
    }
    list_steers(s);
    Ok(())
}

fn list_steers(s: &Session) {
    for line in steer_lines(s) {
        outln!("{line}");
    }
}

fn steer_lines(s: &Session) -> Vec<String> {
    let mut out = Vec::new();
    for (i, st) in s.steers.iter().enumerate() {
        let sites = if st.sites.len() > 3 { format!("{} sites", st.sites.len()) } else {
            st.sites.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")
        };
        let op = match &st.op {
            steering::Op::Add(_) => "add",
            steering::Op::Ablate(_) => "ablate",
            steering::Op::Scale(_) => "scale",
            steering::Op::Cap { .. } => "cap",
            steering::Op::Target { .. } => "target",
        };
        out.push(format!(
            "[{i}] {} {} {op} x{} at {sites} ({:?}) |v|={:.2}",
            if st.enabled { "on " } else { "off" },
            st.name, st.alpha, st.when, st.vector_norm().unwrap_or(0.0)
        ));
    }
    out
}

/// Consecutive runs of generated slots (the model's turns).
fn generated_runs(s: &Session) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let mut start = None;
    for (i, slot) in s.cache().slots().iter().enumerate() {
        match (slot.origin == Origin::Generated, start) {
            (true, None) => start = Some(i),
            (false, Some(a)) => {
                out.push(a..i);
                start = None;
            }
            _ => {}
        }
    }
    if let Some(a) = start {
        out.push(a..s.len());
    }
    out
}

fn std_coords(sp: &PersonaSpace, c: &[f32], n: usize) -> String {
    c.iter()
        .zip(&sp.std)
        .take(n)
        .enumerate()
        .map(|(i, (x, sd))| format!("pc{}={:+.2}", i + 1, x / sd))
        .collect::<Vec<_>>()
        .join(" ")
}

fn persona_info(data: &PersonaData, sp: &PersonaSpace) -> Result<()> {
    let l = sp.layer;
    let var: Vec<String> = sp.explained.iter().take(6).enumerate().map(|(i, v)| format!("PC{} {:.0}%", i + 1, v * 100.0)).collect();
    let mut acc = 0.0;
    let k70 = sp.explained.iter().take_while(|v| {
        acc += **v;
        acc - **v < 0.7
    }).count();
    outln!("persona space at block {l}: {} roles, {} PCs · {} · 70% of the variance in {k70} PCs", sp.names.len(), sp.k(), var.join(" "));
    outln!(
        "PC1 vs the Assistant Axis: cosine {:.2} · |axis| {:.1} · typical residual norm {:.1}",
        sp.pc1_axis_cosine()?, norm(&sp.axis)?, data.resid_norm[l]
    );
    for pc in 0..sp.k().min(3) {
        let along = sp.along(pc);
        let show = |v: &[(String, f32)]| v.iter().map(|(n, x)| format!("{n} {:+.1}", x / sp.std[pc])).collect::<Vec<_>>().join(", ");
        let lo = &along[..4.min(along.len())];
        let hi: Vec<(String, f32)> = along.iter().rev().take(4).cloned().collect();
        outln!("PC{}  low: {}\n     high: {}", pc + 1, show(lo), show(&hi));
    }
    let (rp, ap) = (data.role_projections(l)?, data.assistant_projections(l)?);
    outln!(
        "axis projection, median: assistant rollouts {:.1}, role rollouts {:.1} (25th pct {:.1})",
        persona::percentile(&ap, 50.0), persona::percentile(&rp, 50.0), persona::percentile(&rp, 25.0)
    );
    Ok(())
}

fn persona_cmd(s: &mut Session, c: &mut Ctx, rest: &str) -> Result<()> {
    let words: Vec<&str> = rest.split_whitespace().collect();
    let (sub, args): (&str, &[&str]) = words.split_first().map(|(a, b)| (*a, b)).unwrap_or(("info", &[]));
    let opt = |key: &str| args.iter().find_map(|w| w.strip_prefix(key).and_then(|v| v.strip_prefix('=')));
    let writing = args.contains(&"writing");
    let device = s.model().device().clone();
    let finish = |st: Steer| if writing { st.when(steering::When::Writing) } else { st };
    match sub {
        "build" => {
            let roles = persona::read_roles(opt("roles").unwrap_or("data/persona/roles.txt"))?;
            let questions = persona::read_questions(opt("questions").unwrap_or("data/persona/questions.txt"))?;
            let out = opt("out").map(String::from).unwrap_or_else(|| assets_dir(&c.model_name).join("persona").display().to_string());
            let mut opts = persona::BuildOpts::default();
            if let Some(t) = opt("tokens") {
                opts.max_tokens = t.parse()?;
            }
            let model = s.model().clone();
            let quiet = c.dim("");
            let (data, rollouts) = persona::build(&model, &c.tok, &roles, &questions, &opts, |done, total, r| {
                let reply: String = r.reply.replace('\n', " ").chars().take(80).collect();
                eprintln!("[{done}/{total}] {}: {} -> {reply}{quiet}", r.role, r.question);
            })?;
            data.save(&out, &rollouts, &c.model_name)?;
            outln!("saved {out} ({} rollouts)", rollouts.len());
            let space = data.space(model.n_layers() / 2)?;
            persona_info(&data, &space)?;
            c.persona = Some((data, space));
        }
        "load" => {
            let default = assets_dir(&c.model_name).join("persona").display().to_string();
            let dir = args.first().copied().unwrap_or(&default);
            let data = PersonaData::load(dir)?;
            ensure!(
                data.n_layers() == s.model().n_layers(),
                "{dir} was built for a model with {} blocks, this one has {}", data.n_layers(), s.model().n_layers()
            );
            let space = data.space(data.n_layers() / 2)?;
            persona_info(&data, &space)?;
            c.persona = Some((data, space));
        }
        "layer" => {
            let (data, space) = c.persona.as_mut().context("no persona space: :persona build or :persona load first")?;
            *space = data.space(args.first().context(":persona layer L")?.parse()?)?;
            persona_info(data, space)?;
        }
        _ => {
            let (data, space) = c.persona.as_ref().context("no persona space: :persona build or :persona load first")?;
            let l = space.layer;
            match sub {
                "info" => persona_info(data, space)?,
                "map" => {
                    let a: usize = args.first().map(|x| x.parse()).transpose()?.unwrap_or(1);
                    let b: usize = args.get(1).map(|x| x.parse()).transpose()?.unwrap_or(2);
                    ensure!(a >= 1 && b >= 1 && a.max(b) <= space.k(), "PCs run from 1 to {}", space.k());
                    for (name, _) in space.along(a - 1).iter().rev() {
                        let co = if name == "ASSISTANT" { space.assistant_coords.clone() } else { space.coords_of_role(name)? };
                        let bar = "·".repeat(((co[a - 1] / space.std[a - 1] + 3.0).clamp(0.0, 6.0) * 6.0) as usize);
                        outln!("{name:>12} PC{a} {:+5.2}  PC{b} {:+5.2}  {bar}", co[a - 1] / space.std[a - 1], co[b - 1] / space.std[b - 1]);
                    }
                }
                "where" | "trace" => {
                    let ranges = if sub == "trace" {
                        generated_runs(s)
                    } else if let Some(spec) = args.first() {
                        vec![parse_range(spec, s, &c.tok)?]
                    } else {
                        vec![generated_runs(s).last().cloned().unwrap_or(s.len().saturating_sub(16)..s.len())]
                    };
                    ensure!(!ranges.is_empty() && ranges.iter().all(|r| !r.is_empty()), "nothing generated yet");
                    let cap = s.probe_context(&[Site::Resid(l)])?;
                    let acts = cap.get(Site::Resid(l)).context("not captured")?;
                    let (rp, ap) = (data.role_projections(l)?, data.assistant_projections(l)?);
                    for r in ranges {
                        let h = acts.narrow(0, r.start, r.len())?.to_dtype(DType::F32)?.mean(0)?;
                        let p = space.axis_projection(&h)?;
                        let co = space.coords(&h)?;
                        let near: Vec<String> = space.nearest(&co, 4, 3).iter().map(|(n, d)| format!("{n} {d:.1}")).collect();
                        outln!(
                            "{}..{}: axis {p:6.1} (above {:3.0}% of role rollouts, {:3.0}% of assistant ones) · {} · nearest {}",
                            r.start, r.end, persona::rank(&rp, p), persona::rank(&ap, p), std_coords(space, &co, 3), near.join(", ")
                        );
                    }
                    outln!("{}", c.dim("(a clean re-read of the text at this block, with steering off)"));
                }
                "go" => {
                    let moves: Vec<&str> = args.iter().copied().filter(|w| w.starts_with("pc")).collect();
                    let st = if !moves.is_empty() {
                        let delta = persona::parse_pc_moves(&moves, space)?;
                        Steer::add(format!("persona {}", moves.join(" ")), Site::Resid(l), space.direction(&delta)?.to_device(&device)?, 1.0)
                    } else {
                        let role = args.first().context(":persona go ROLE [ALPHA] [k=K] | :persona go pc1=V ...")?;
                        let alpha = args.get(1).filter(|w| !w.contains('=') && **w != "writing").map(|w| w.parse()).transpose()?.unwrap_or(persona::DEFAULT_STEER_ALPHA);
                        let k = opt("k").map(str::parse).transpose()?.unwrap_or(space.k());
                        space.toward(&format!("toward {role} (k={k})"), &space.coords_of_role(role)?, k, alpha, &device)?
                    };
                    s.steers.push(finish(st));
                    list_steers(s);
                }
                "axis" => {
                    let alpha: f32 = args.first().context(":persona axis ALPHA")?.parse()?;
                    s.steers.push(finish(space.axis_steer(alpha, &device)?));
                    list_steers(s);
                }
                "clamp" => {
                    let moves: Vec<&str> = args.iter().copied().filter(|w| w.starts_with("pc")).collect();
                    let alpha = args.iter().find_map(|w| w.parse::<f32>().ok()).unwrap_or(1.0);
                    let st = if !moves.is_empty() {
                        let pos = persona::parse_pc_moves(&moves, space)?;
                        let mask: Vec<f32> = (1..=pos.len()).map(|i| if moves.iter().any(|m| m.starts_with(&format!("pc{i}="))) { 1.0 } else { 0.0 }).collect();
                        Steer::target(
                            format!("clamp {}", moves.join(" ")),
                            Site::Resid(l),
                            space.pcs.narrow(0, 0, pos.len())?.to_device(&device)?,
                            space.center.to_device(&device)?,
                            Tensor::new(pos.as_slice(), &device)?,
                            Tensor::new(mask.as_slice(), &device)?,
                            alpha,
                        )
                    } else {
                        let role = args.first().context(":persona clamp ROLE [ALPHA] [k=K] | pcN=V ...")?;
                        let k = opt("k").map(str::parse).transpose()?.unwrap_or(3);
                        space.clamp(&format!("clamp to {role} (k={k})"), &space.coords_of_role(role)?, k, alpha, &device)?
                    };
                    s.steers.push(finish(st));
                    list_steers(s);
                }
                "cap" => {
                    let pct = args.iter().find_map(|w| w.parse::<f32>().ok()).unwrap_or(25.0);
                    let n = data.n_layers();
                    let blocks = match args.iter().find(|w| w.contains("..")) {
                        Some(w) => {
                            let (a, b) = w.split_once("..").context("A..B")?;
                            a.parse()?..b.parse()?
                        }
                        None => (n as f32 * 0.72).round() as usize..(n as f32 * 0.86).round() as usize,
                    };
                    ensure!(blocks.start < blocks.end && blocks.end <= n, "bad block range");
                    for st in data.cap_steers(blocks, pct, &device)? {
                        s.steers.push(st);
                    }
                    list_steers(s);
                }
                other => bail!("unknown :persona {other} (build, load, layer, info, map, where, trace, go, axis, clamp, cap)"),
            }
        }
    }
    Ok(())
}

fn generate(s: &mut Session, c: &mut Ctx, n: usize) -> Result<()> {
    ensure!(!c.in_gen, ":gen can't run inside a rule");
    let rules = c.rules.clone();
    let mut seen = vec![String::new(); rules.len()];
    c.in_gen = true;
    let res = s.generate(n, |s, step| {
        let i = step.slot.context("no slot")?;
        let piece = piece_of(s, &c.tok, i)?;
        out!("{}", c.paint(&piece, Origin::Generated, true));
        serve::on_token(s, c, i, &piece)?;
        for (k, r) in rules.iter().enumerate() {
            seen[k].push_str(&piece);
            let fire = match &r.trigger {
                Trigger::Every(e) => *e > 0 && step.generated % e == 0,
                Trigger::Text(t) => seen[k].contains(t.as_str()),
            };
            if fire {
                seen[k].clear();
                outln!("\n{}", c.dim(&format!("[{} -> {}]", r.cmd, s.len())));
                exec(s, c, &r.cmd)?;
            }
        }
        Ok(if serve::take_stop() { Flow::Stop } else { Flow::Continue })
    });
    c.in_gen = false;
    outln!();
    let stop = res?;
    outln!("{}", c.dim(&format!("[{stop:?} · {} slots]", s.len())));
    Ok(())
}

/// Load a model directory into a fresh session (with the tokenizer's end-of-turn tokens).
fn open_model(dir: &Path, device: &candle_core::Device, dtype: DType) -> Result<(Session, Tok)> {
    eprintln!("loading {} ({dtype:?} on {device:?})", dir.display());
    let model = Arc::new(Model::load(dir, device, dtype)?);
    let tok = Tok::from_file(dir.join("tokenizer.json"))?;
    let mut s = Session::new(model);
    for id in &tok.eos {
        if !s.eos.contains(id) {
            s.eos.push(*id);
        }
    }
    Ok((s, tok))
}

/// Where a model's persona space and directions live. The default model keeps the
/// original `out/persona`, `out/big5`, `out/emotions`; others get `out/models/<repo>`.
fn assets_dir(model: &str) -> PathBuf {
    if model == "Qwen/Qwen3-0.6B" {
        PathBuf::from("out")
    } else {
        PathBuf::from("out/models").join(model.trim_matches('/').replace(['/', '\\'], "__"))
    }
}

/// Greedy look-ahead from the end of the context: at each of `steps` positions the
/// top `k` next tokens with raw probabilities (softmax at temperature 1, before top-p,
/// top-k or the repetition penalty), then feed the most likely one as a generated
/// token, so writing-only steers apply. The session is left exactly as it was.
fn lookahead(s: &mut Session, tok: &Tok, steps: usize, k: usize) -> Result<Vec<Vec<(u32, String, f32)>>> {
    let snap = s.snapshot();
    let mut out = Vec::new();
    let mut run = |s: &mut Session| -> Result<()> {
        for _ in 0..steps {
            let top = s.top_next(k)?;
            out.push(top.iter().map(|&(t, p)| Ok((t, tok.decode(&[t])?, p))).collect::<Result<Vec<_>>>()?);
            let Some(&(best, _)) = top.first() else { break };
            if s.eos.contains(&best) {
                break;
            }
            s.feed_specs(vec![SlotSpec::token(best, Origin::Generated)])?;
        }
        Ok(())
    };
    let res = run(s);
    s.restore(snap);
    res.map(|_| out)
}

/// The next few tokens three ways: as the model runs now; with every steer off (the
/// context recomputed without them); and before the latest edit, while an edit is
/// the latest change. Leaves the session, its steers and its sampler as they were.
fn next_compare(s: &mut Session, c: &Ctx, steps: usize, k: usize) -> Result<serde_json::Value> {
    ensure!(!s.is_empty(), "the context is empty");
    let fmt = |rows: Vec<Vec<(u32, String, f32)>>| -> serde_json::Value {
        serde_json::json!(rows
            .into_iter()
            .map(|r| r.into_iter().map(|(t, piece, p)| serde_json::json!({"tok": t, "piece": piece, "p": p})).collect::<Vec<_>>())
            .collect::<Vec<_>>())
    };
    let active = s.steers.iter().filter(|st| st.enabled).count();
    let mut conds = vec![serde_json::json!({
        "key": "running",
        "name": "as running",
        "detail": if active > 0 { format!("{active} steer(s) on") } else { "no steering on".to_string() },
        "steps": fmt(lookahead(s, &c.tok, steps, k)?),
    })];
    if active > 0 {
        let snap = s.snapshot();
        let steers = std::mem::take(&mut s.steers);
        let res = s.recompute_from(0).and_then(|_| lookahead(s, &c.tok, steps, k));
        s.restore(snap);
        s.steers = steers;
        conds.push(serde_json::json!({"key": "unsteered", "name": "no steering", "detail": "same context, recomputed with every steer off", "steps": fmt(res?)}));
    }
    if let Some((what, base)) = &c.edit_base {
        let snap = s.snapshot();
        s.restore(base.clone());
        let res = lookahead(s, &c.tok, steps, k);
        s.restore(snap);
        conds.push(serde_json::json!({"key": "unedited", "name": "before the edit", "detail": format!("before :{what}, current steering"), "steps": fmt(res?)}));
    }
    Ok(serde_json::json!({"t": "next", "steps": steps, "k": k, "conditions": conds}))
}

/// An open model this decoder can run.
struct Known {
    repo: &'static str,
    family: &'static str,
    /// Billions of parameters (embeddings included).
    params: f32,
    /// Needs a Hugging Face token (HF_TOKEN) and the licence accepted on its page.
    gated: bool,
    note: &'static str,
}

/// Open chat models in the architectures the decoder supports (llama, mistral, qwen2,
/// qwen3), smallest first within each family. Gemma, Phi and GPT-2 style models are
/// not supported.
const CATALOG: &[Known] = &[
    Known { repo: "Qwen/Qwen3-0.6B", family: "Qwen3", params: 0.6, gated: false, note: "the default; the README's results" },
    Known { repo: "Qwen/Qwen3-1.7B", family: "Qwen3", params: 1.7, gated: false, note: "" },
    Known { repo: "Qwen/Qwen3-4B", family: "Qwen3", params: 4.0, gated: false, note: "" },
    Known { repo: "Qwen/Qwen3-8B", family: "Qwen3", params: 8.2, gated: false, note: "needs about 17 GB of memory in bf16" },
    Known { repo: "Qwen/Qwen2.5-0.5B-Instruct", family: "Qwen2.5", params: 0.5, gated: false, note: "" },
    Known { repo: "Qwen/Qwen2.5-1.5B-Instruct", family: "Qwen2.5", params: 1.5, gated: false, note: "" },
    Known { repo: "Qwen/Qwen2.5-3B-Instruct", family: "Qwen2.5", params: 3.1, gated: false, note: "" },
    Known { repo: "Qwen/Qwen2.5-7B-Instruct", family: "Qwen2.5", params: 7.6, gated: false, note: "needs about 16 GB of memory in bf16" },
    Known { repo: "HuggingFaceTB/SmolLM2-135M-Instruct", family: "SmolLM2", params: 0.135, gated: false, note: "tiny and fast; llama architecture" },
    Known { repo: "HuggingFaceTB/SmolLM2-360M-Instruct", family: "SmolLM2", params: 0.36, gated: false, note: "" },
    Known { repo: "HuggingFaceTB/SmolLM2-1.7B-Instruct", family: "SmolLM2", params: 1.7, gated: false, note: "" },
    Known { repo: "meta-llama/Llama-3.2-1B-Instruct", family: "Llama 3.2", params: 1.2, gated: true, note: "Llama 3 RoPE scaling" },
    Known { repo: "meta-llama/Llama-3.2-3B-Instruct", family: "Llama 3.2", params: 3.2, gated: true, note: "" },
    Known { repo: "TinyLlama/TinyLlama-1.1B-Chat-v1.0", family: "TinyLlama", params: 1.1, gated: false, note: "plain chat template here (its own is Zephyr-style)" },
    Known { repo: "mistralai/Mistral-7B-Instruct-v0.3", family: "Mistral", params: 7.2, gated: true, note: "plain chat template here (no [INST]); needs about 15 GB" },
];

/// The catalog plus any other compatible cached model, with what the page shows.
fn model_catalog() -> Vec<serde_json::Value> {
    let cached = cached_models();
    let mut out: Vec<serde_json::Value> = CATALOG
        .iter()
        .map(|k| {
            serde_json::json!({
                "repo": k.repo, "family": k.family, "params": k.params, "gated": k.gated, "note": k.note,
                "cached": cached.iter().any(|c| c == k.repo),
                // bf16 weights are two bytes a parameter
                "download_gb": (f64::from(k.params) * 20.0).round() / 10.0,
            })
        })
        .collect();
    for c in cached.iter().filter(|c| !CATALOG.iter().any(|k| k.repo == c.as_str())) {
        out.push(serde_json::json!({"repo": c, "family": "Other cached", "params": null, "gated": false, "note": "", "cached": true, "download_gb": null}));
    }
    out
}

/// Hugging Face cache entries with weights and a llama-family config.
fn cached_models() -> Vec<String> {
    let hub = std::env::var_os("HF_HUB_CACHE")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HF_HOME").map(|h| PathBuf::from(h).join("hub")))
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/huggingface/hub")));
    let Some(hub) = hub else { return vec![] };
    let mut out = Vec::new();
    for e in std::fs::read_dir(hub).into_iter().flatten().flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        let Some(repo) = name.strip_prefix("models--") else { continue };
        let snaps = std::fs::read_dir(e.path().join("snapshots")).into_iter().flatten().flatten();
        let ok = snaps.into_iter().any(|snap| {
            let cfg = std::fs::read_to_string(snap.path().join("config.json")).unwrap_or_default();
            let kind = serde_json::from_str::<serde_json::Value>(&cfg).ok().and_then(|v| v["model_type"].as_str().map(String::from));
            let weights = std::fs::read_dir(snap.path()).into_iter().flatten().flatten()
                .any(|f| f.file_name().to_string_lossy().ends_with(".safetensors"));
            weights && matches!(kind.as_deref(), Some("llama" | "mistral" | "qwen2" | "qwen3"))
        });
        if ok {
            out.push(repo.replacen("--", "/", 1));
        }
    }
    out.sort();
    out
}

/// Load what has been built for the running model: its persona space and every saved
/// direction (`big5/`, `emotions/`, `dirs/` under its assets dir) of the right width.
fn load_assets(s: &mut Session, c: &mut Ctx) -> Result<()> {
    let root = assets_dir(&c.model_name);
    let persona_dir = root.join("persona");
    if c.persona.is_none() && persona_dir.join("persona.json").exists() {
        let made_for = std::fs::read_to_string(persona_dir.join("persona.json"))
            .ok()
            .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
            .and_then(|v| v["model"].as_str().map(String::from));
        if made_for.as_deref().is_none_or(|m| m == c.model_name) {
            let data = PersonaData::load(&persona_dir)?;
            if data.n_layers() == s.model().n_layers() {
                let space = data.space(data.n_layers() / 2)?;
                outln!("persona space: {} ({} roles, block {})", persona_dir.display(), space.names.len(), space.layer);
                c.persona = Some((data, space));
            }
        }
    }
    let hidden = s.model().hidden_size();
    let mut loaded = Vec::new();
    for sub in ["big5", "emotions", "dirs"] {
        let mut files: Vec<PathBuf> = std::fs::read_dir(root.join(sub)).into_iter().flatten().flatten().map(|e| e.path()).collect();
        files.sort();
        for p in files.into_iter().filter(|p| p.extension().is_some_and(|x| x == "safetensors")) {
            let stem = p.file_stem().unwrap_or_default().to_string_lossy().to_string();
            // `:dirs save PREFIX` writes PREFIX.NAME.safetensors
            let name = stem.rsplit('.').next().unwrap_or(&stem).to_string();
            let d = steering::load_directions(&p, s.model().device())?;
            // Every block's output must be there (the REPL also saves `embed`).
            let blocks = (0..s.model().n_layers()).all(|l| d.contains_key(&Site::Resid(l)));
            if blocks && d.values().all(|v| v.dims() == [hidden]) {
                c.dirs.insert(name.clone(), d);
                loaded.push(name);
            }
        }
    }
    if !loaded.is_empty() {
        outln!("directions: {}", loaded.join(" "));
    }
    Ok(())
}

/// Swap the running model: a fresh session on the new one, keeping the sampler
/// settings. Steering, rules, snapshots, directions and the persona space belong to
/// the old model and are dropped; the new model's own are loaded if they exist.
fn switch_model(s: &mut Session, c: &mut Ctx, repo: &str, revision: &str) -> Result<()> {
    let (device, dtype) = (s.model().device().clone(), s.model().dtype());
    let local = Path::new(repo);
    let dir = if local.join("config.json").exists() {
        local.to_path_buf()
    } else {
        outln!("fetching {repo} (downloads into the Hugging Face cache if it isn't there)");
        load::fetch(repo, revision)?
    };
    let (mut ns, tok) = open_model(&dir, &device, dtype)?;
    ns.sampler = s.sampler.clone();
    *s = ns;
    c.tok = tok;
    c.model_name = repo.to_string();
    c.rules.clear();
    c.snaps.clear();
    c.undo.clear();
    c.dirs.clear();
    c.persona = None;
    let m = s.model();
    outln!("now running {repo}: {} · {} blocks · hidden {} · {:?}", m.cfg.model_type, m.n_layers(), m.hidden_size(), m.dtype());
    load_assets(s, c)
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
    let mut c = Ctx {
        tok,
        rules: vec![],
        snaps: HashMap::new(),
        undo: vec![],
        dirs: HashMap::new(),
        persona: None,
        model_name: args.model_dir.as_ref().map(|d| d.display().to_string()).unwrap_or(args.model.clone()),
        color: args.serve.is_none() && std::io::stdout().is_terminal(),
        in_gen: false,
        edit_base: None,
    };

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
            outln!("{}", c.dim(&format!("» {l}")));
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

    outln!("{}", c.dim("type :help for commands"));
    let stdin = std::io::stdin();
    let mut line = String::new();
    loop {
        out!("» ");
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
