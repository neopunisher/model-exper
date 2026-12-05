//! The REPL's command language, shared by the terminal (`src/main.rs`), the web
//! playground server (`--serve`) and the WebAssembly build: [`exec`] runs one line
//! against a [`Session`] and a [`Ctx`].
//!
//! Output goes through a sink: with none installed it is printed to stdout; a host
//! can install one with [`set_sink`] to receive it, and the per-token telemetry and
//! [`state`] snapshots, as JSON events instead.

/// REPL output: stdout, or the installed sink.
macro_rules! out {
    ($($t:tt)*) => { crate::repl::emit_text(format!($($t)*)) };
}
macro_rules! outln {
    () => { crate::repl::emit_text("\n".to_string()) };
    ($($t:tt)*) => { crate::repl::emit_text(format!("{}\n", format!($($t)*))) };
}

mod explore;
mod spell;
mod tree;

use std::cell::RefCell;
use std::collections::HashMap;
use std::io::Write;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result, bail, ensure};
use candle_core::{D, DType, Device, Tensor};
use serde_json::{Value, json};

use crate::align::Fact;
use crate::atlas::{self, Atlas};
use crate::canonical::{self, Canonical};
use crate::persona::{self, PersonaData, PersonaSpace};
use crate::{
    Flow, Loop, LoopGuard, Mode, Model, OnLoop, Origin, Reposition, Session, Site, Snapshot, SlotSpec, Steer,
    Step, Tok, repr, steering,
};

// ---------- the sink ----------

static STOP: AtomicBool = AtomicBool::new(false);

thread_local! {
    static SINK: RefCell<Option<Box<dyn FnMut(Value)>>> = const { RefCell::new(None) };
}

/// Install (or with `None` remove) the receiver of every event: `out` text, `token`
/// telemetry, and whatever the host emits itself.
pub fn set_sink(sink: Option<Box<dyn FnMut(Value)>>) {
    SINK.with(|s| *s.borrow_mut() = sink);
}

/// Send an event to the sink. False when none is installed.
pub fn emit(make: impl FnOnce() -> Value) -> bool {
    SINK.with(|s| match s.borrow_mut().as_mut() {
        Some(f) => {
            f(make());
            true
        }
        None => false,
    })
}

/// Where `out!` / `outln!` go.
pub fn emit_text(text: String) {
    if !emit(|| json!({"t": "out", "text": &text})) {
        print!("{text}");
        let _ = std::io::stdout().flush();
    }
}

/// Ask a running `:gen` or `:selftalk` to stop after its current token.
pub fn request_stop() {
    STOP.store(true, Ordering::SeqCst);
}

/// Forget a stop nobody acted on (call before running a new command).
pub fn clear_stop() {
    STOP.store(false, Ordering::SeqCst);
}

/// True once after [`request_stop`]; generation checks it after every token.
pub fn take_stop() -> bool {
    STOP.swap(false, Ordering::SeqCst)
}

pub const HELP: &str = r#"Text without a leading ':' is appended to the context as is (\n = newline).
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
canonical key space (Plato's Key: one shared space for several models' subject keys)
  :canon [load DIM|DIR]   load it (default out/platos/canonical/256, made by examples/platos_canonical.rs)
  :canon facts [RELATION] the relations, or one relation's subjects
  :canon swap DONOR REL/SUBJECT [| SUBJECT]   run this model on another subject's prompt with DONOR's key
                          for SUBJECT, carried through the space: does it answer SUBJECT? Compared with no
                          swap, this model's own key, and the donor key rotated at random. The context is untouched.
  :canon embed [rel=RELATION|auto|none] [models=a,b|all] TEXT   read TEXT's key in each model (in RELATION's
                          prompt, e.g. "The capital of TEXT"; auto, the default, tries every relation and keeps the
                          one whose nearest known subject is closest; none, the text alone), place it in the space
                          and list the nearest known subjects. Other models load on first use. This model then
                          answers the relation's prompt for another subject with each model's key swapped in.
  :canon picture [rel=RELATION] PATH   a picture (JPEG, PNG or WebP) into the space through CLIP, with a map
                          fitted on the known subjects' names (examples/canonical_pictures.rs); its nearest
                          known subjects, and this model answering the relation's prompt with it as the key
  :canon map              send the map of every known subject and its clusters (for the playground)
  :canon clusters [K]     group the known subjects into K clusters (k-means on cosine; 12 by default)
  :canon sample C[~D] [n=N] [t=T] [temp=X] [rel=R] [models=a,b|all]   draw N points from cluster C's
                          Gaussian (mean + top 8 directions + the rest), or between C and D at T, swap each
                          into a prompt of C's commonest relation, and see whose answer each model gives
  :canon point SUBJECT|REL/SUBJECT|#C|input|sample[N]|back [rel=R] [models=..]   pick a point to move
  :canon move X Y [Z]     move it on the map (map coordinates; every direction off the map stays fixed)
  :canon nudge toward=C [step=F] | axis=1|2|3 [step=F] | noise=SIZE [from=start] | back   move it by a
                          step (noise: a random direction, SIZE times its starting cluster's spread)
  :canon walk to=C [steps=N]   walk it to cluster C's centre: where does each model's answer change class?
  :canon spell [rel=R] [models=..] [random=N] SUBJECT   the same characters as different tokens: the
                          subject's key with its name written several ways (its own, halves, letters, N
                          drawn from every spelling): same point? same subject? same answer swapped in?
  :canon clear | drop     forget the inputs, samples and moved point (clusters stay) | unload the other models
automation (run during :gen, right after a token is made)
  :every N CMD            e.g.  :every 32 :evict 4 256
  :when TEXT CMD          e.g.  :when "sorry" :del /sorry/
  :rules [clear]
other
  :sample temp=T top_p=P top_k=K rep=R seed=S
  :think on|off           Qwen3 thinking blocks in :chat
  :think effort E         thinking effort 0..1 (0 = off, 0.5 = medium, 1 = long): sets the next three
  :think budget MIN MAX   floor and cap on think-block tokens (MAX 'none' = no cap)
  :think bias B           add B to the </think> logit while thinking (+ = stop sooner)
  :think                  show the settings and the last think block's length
  :branch [beam|sample|entropy] [k=8] [n=32] [t=1] [h=1] [width=3] [leaves=16] [len=12] [TEXT]
                          many continuations at once, as a tree sharing its prefixes (on copies;
                          the context is left as it was), summed by the answer they come to.
                          beam: k distinct paths (Gumbel-top-k) at temperature t; sample: n draws
                          at t, weighted by p/q; entropy: the likeliest token until the entropy
                          passes h nats, then up to width tokens of at least min=0.02 each.
                          stop=clause|line|end, group=clause|word|text; TEXT is continued
                          after the context
  :ways TEXT | :ways "TEXT"   count every way to write TEXT as tokens of this vocabulary (quotes keep
                          a leading space), by token count, with a few drawn uniformly
  :stops                  p(stop) now, stop deletions left, the loop guard
  :stops eta [LIMIT] [N]  run ahead (on a copy) and count tokens until the model tries to stop:
                          sample 1 uses the session's own sampler, so it is what :gen would do;
                          N > 1 adds runs with other seeds (default limit 256, N 1)
  :stops delete N         delete the next N stop tokens: each one is resampled with stops banned
  :loops off|mark|stop|retry [run=R] [period=P] [heat=S] [max=M] [hold=H]
                          watch for the reply repeating itself (R+ tokens repeated, period up to P);
                          retry rewinds to the first copy, bans the token that restarted it and
                          samples S hotter per loop (up to M) for H tokens (default 16 128 0.2 0.6 32)
  :handoff REPO|DIR [REV] carry the conversation to another model mid-stream: its messages are re-rendered in
                          the new model's chat template, and an open reply continues there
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

pub struct Ctx {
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
    /// A `:gen` that is part-way through, when generation runs in budgeted chunks.
    gen_state: Option<GenState>,
    /// The latest `:gen` ended on a stop token. The stop is not fed, so the reply
    /// reads as open in the context; this says it is really finished.
    reply_ended: bool,
    gen_budget: Option<usize>,
    canon: Option<CanonState>,
    /// Files handed over by a host without a filesystem (the browser's uploads), by
    /// name; the latest few.
    files: Vec<(String, Vec<u8>)>,
    files_seq: usize,
}

/// Where a chunked `:gen` stands.
struct GenState {
    left: usize,
    done: usize,
    seen: Vec<String>,
    rules: Vec<Rule>,
    /// Context length when the :gen started (reply offsets are counted from here).
    start: usize,
    deleted: usize,
    /// p(stop) at each sampled token.
    p_stop: Vec<f32>,
    loops: Vec<Loop>,
    rewound: usize,
    max_heat: f32,
}

impl Ctx {
    /// A fresh REPL state for a model whose tokenizer is `tok`. `color` turns on ANSI colours.
    pub fn new(tok: Tok, model_name: impl Into<String>, color: bool) -> Self {
        Self {
            tok,
            rules: vec![],
            snaps: HashMap::new(),
            undo: vec![],
            dirs: HashMap::new(),
            persona: None,
            model_name: model_name.into(),
            color,
            in_gen: false,
            edit_base: None,
            gen_state: None,
            reply_ended: false,
            gen_budget: None,
            canon: None,
            files: Vec::new(),
            files_seq: 0,
        }
    }

    /// Keep a file's bytes under a name commands can use as a path (`upload:N/NAME`),
    /// for hosts without files. Only the latest 4 are kept.
    pub fn put_file(&mut self, name: &str, bytes: Vec<u8>) -> String {
        self.files_seq += 1;
        let clean: String = name.chars().filter(|c| !c.is_control() && *c != '/' && *c != '\\').take(80).collect();
        let path = format!("upload:{}/{}", self.files_seq, if clean.trim().is_empty() { "file" } else { clean.trim() });
        self.files.push((path.clone(), bytes));
        if self.files.len() > 4 {
            self.files.remove(0);
        }
        path
    }

    /// A file's bytes: one handed over by [`Ctx::put_file`], or else from disk.
    fn read_file(&self, path: &str) -> Result<Vec<u8>> {
        if let Some((_, b)) = self.files.iter().find(|(p, _)| p == path) {
            return Ok(b.clone());
        }
        ensure!(!cfg!(target_arch = "wasm32"), "no file {path} here: in the browser, pictures come from the Picture… button");
        std::fs::read(path).with_context(|| format!("reading {path}"))
    }

    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    pub fn tok(&self) -> &Tok {
        &self.tok
    }

    /// Add a direction (one vector per site), as `:dirs load` does.
    pub fn add_direction(&mut self, name: impl Into<String>, d: HashMap<Site, Tensor>) {
        self.dirs.insert(name.into(), d);
    }

    /// Use a persona space, as `:persona load` does, analysed at the middle block.
    pub fn set_persona(&mut self, data: PersonaData) -> Result<()> {
        let space = data.space(data.n_layers() / 2)?;
        self.persona = Some((data, space));
        Ok(())
    }

    /// Generate at most this many tokens per call, leaving the rest of a `:gen` to
    /// [`continue_gen`] (for hosts that must yield between tokens, like a web worker).
    pub fn set_gen_budget(&mut self, n: Option<usize>) {
        self.gen_budget = n;
    }

    /// Whether a `:gen` is part-way through (see [`Ctx::set_gen_budget`]).
    pub fn generating(&self) -> bool {
        self.gen_state.is_some()
    }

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

    pub fn dim(&self, s: &str) -> String {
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

pub fn exec(s: &mut Session, c: &mut Ctx, line: &str) -> Result<bool> {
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
    if matches!(cmd, "restore" | "undo" | "model" | "handoff") {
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
        "canon" => canon_cmd(s, c, rest)?,
        "branch" => tree::exec(s, c, rest)?,
        "ways" => spell::ways(c, rest.trim().strip_prefix('"').and_then(|x| x.strip_suffix('"')).unwrap_or(rest.trim()))?,
        #[cfg(not(feature = "hub"))]
        "model" => bail!("this build can't switch models"),
        #[cfg(feature = "hub")]
        "handoff" => {
            let (repo, rev) = word(rest);
            ensure!(!repo.is_empty(), ":handoff REPO [REVISION]: carry the conversation to another model");
            ensure!(!c.in_gen, ":handoff can't run inside a rule");
            handoff(s, c, repo, if rev.trim().is_empty() { "main" } else { rev.trim() })?;
        }
        #[cfg(feature = "hub")]
        "model" => {
            let (repo, rev) = word(rest);
            ensure!(!repo.is_empty(), ":model REPO [REVISION]  (:models lists the cached ones)");
            ensure!(!c.in_gen, ":model can't run inside a rule");
            switch_model(s, c, repo, if rev.trim().is_empty() { "main" } else { rev.trim() })?;
        }
        "swap" | "swap!" => {
            let (mode, _) = mode_of(cmd == "swap!", rest);
            let n = crate::swap_roles(s, &c.tok, mode)?;
            outln!("swapped {n} user/assistant labels ({mode:?})");
        }
        "selftalk" => {
            ensure!(!c.in_gen, ":selftalk can't run inside a rule");
            let (mode, rest) = mode_of(false, rest);
            let w: Vec<&str> = rest.split_whitespace().collect();
            let turns = w.first().map(|x| x.parse()).transpose()?.unwrap_or(3);
            let max = w.get(1).map(|x| x.parse()).transpose()?.unwrap_or(80);
            c.in_gen = true;
            let res = crate::self_talk(s, &c.tok, turns, max, mode, |s, ev| {
                match ev {
                    crate::Talk::Turn { turn, swapped } => {
                        let who = if swapped > 0 { format!("swapped {swapped} labels; ") } else { String::new() };
                        outln!("\n{}", c.dim(&format!("[turn {}: {who}answering as the assistant]", turn + 1)));
                    }
                    crate::Talk::Token { step, .. } => {
                        if let Some(i) = step.slot {
                            let piece = piece_of(s, &c.tok, i)?;
                            out!("{}", c.paint(&piece, Origin::Generated, true));
                            on_token(s, c, step, &piece)?;
                        }
                    }
                }
                Ok(if take_stop() { Flow::Stop } else { Flow::Continue })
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
        "think" => think_cmd(s, c, rest)?,
        "stops" => stops_cmd(s, c, rest)?,
        "loops" => loops_cmd(s, rest)?,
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

fn think_cmd(s: &mut Session, c: &mut Ctx, rest: &str) -> Result<()> {
    use crate::thinking::ThinkBudget;
    let p: Vec<&str> = rest.split_whitespace().collect();
    let fresh = |tok: &Tok| -> Result<ThinkBudget> {
        ThinkBudget::for_tok(tok)?.context("this model's vocabulary has no <think> tokens")
    };
    match p.as_slice() {
        [] => {}
        ["on"] => c.tok.thinking = true,
        ["off"] => {
            c.tok.thinking = false;
            s.think = None;
        }
        ["effort", e] => {
            let e: f32 = e.parse().context("effort is a number from 0 to 1")?;
            if e <= 0.0 {
                c.tok.thinking = false;
                s.think = None;
            } else {
                s.think = Some(fresh(&c.tok)?.with_effort(e));
                c.tok.thinking = true;
            }
        }
        ["budget", min, max] => {
            let mut t = match s.think.take() {
                Some(t) => t,
                None => fresh(&c.tok)?,
            };
            t.min = min.parse()?;
            t.max = if *max == "none" { None } else { Some(max.parse()?) };
            t.effort = None;
            s.think = Some(t);
            c.tok.thinking = true;
        }
        ["bias", b] => {
            let mut t = match s.think.take() {
                Some(t) => t,
                None => fresh(&c.tok)?,
            };
            t.bias = b.parse()?;
            t.effort = None;
            s.think = Some(t);
            c.tok.thinking = true;
        }
        _ => bail!(":think on|off | effort E | budget MIN MAX|none | bias B"),
    }
    let mode = if c.tok.thinking { "on" } else { "off" };
    match &s.think {
        Some(t) => {
            let last = t
                .last_block(s.cache().slots())
                .map(|(n, closed)| format!(" · last think block {n} tokens{}", if closed { "" } else { " (open)" }))
                .unwrap_or_default();
            outln!("thinking {mode} · {}{last}", t.describe());
        }
        None => outln!("thinking {mode} · no budget"),
    }
    Ok(())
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

pub fn steer_lines(s: &Session) -> Vec<String> {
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
    ensure!(c.gen_state.is_none(), "a :gen is already running");
    let rules = c.rules.clone();
    c.gen_state = Some(GenState {
        left: n,
        done: 0,
        seen: vec![String::new(); rules.len()],
        rules,
        start: s.len(),
        deleted: 0,
        p_stop: vec![],
        loops: vec![],
        rewound: 0,
        max_heat: 0.0,
    });
    continue_gen(s, c).map(|_| ())
}

/// Carry on with a `:gen` that the generation budget (see [`Ctx::set_gen_budget`])
/// paused: up to one budget's worth of tokens. Returns whether any is still left.
/// Rules count tokens across the pieces, as if it had run in one go.
pub fn continue_gen(s: &mut Session, c: &mut Ctx) -> Result<bool> {
    let Some(mut g) = c.gen_state.take() else { return Ok(false) };
    let k = g.left.min(c.gen_budget.unwrap_or(usize::MAX));
    c.in_gen = true;
    let res = s.generate(k, |s, step| {
        let i = step.slot.context("no slot")?;
        let piece = piece_of(s, &c.tok, i)?;
        if step.stop_deleted {
            g.deleted += 1;
            out!("{}", c.dim("[stop deleted]"));
        }
        out!("{}", c.paint(&piece, Origin::Generated, true));
        on_token(s, c, step, &piece)?;
        g.p_stop.push(step.p_stop);
        g.max_heat = g.max_heat.max(step.heat);
        if let (Some(l), Some(guard)) = (step.looped, s.loops.as_ref()) {
            let at = l.start.saturating_sub(g.start);
            let what = match guard.on_loop {
                OnLoop::Mark => "carrying on".to_string(),
                OnLoop::Stop => "stopping".to_string(),
                OnLoop::Retry => {
                    g.rewound += 1;
                    let h = (s.heat() + guard.heat_step).min(guard.max_heat);
                    g.max_heat = g.max_heat.max(h);
                    format!("rewinding {} tokens, temperature +{h:.1}", l.repeated())
                }
            };
            outln!("\n{}", c.dim(&format!("[loop from +{at}: period {}, {:.1} copies; {what}]", l.period, l.copies())));
            g.loops.push(l);
        }
        let count = g.done + step.generated;
        for k in 0..g.rules.len() {
            g.seen[k].push_str(&piece);
            let fire = match &g.rules[k].trigger {
                Trigger::Every(every) => *every > 0 && count % *every == 0,
                Trigger::Text(t) => g.seen[k].contains(t.as_str()),
            };
            if fire {
                g.seen[k].clear();
                let cmd = g.rules[k].cmd.clone();
                outln!("\n{}", c.dim(&format!("[{cmd} -> {}]", s.len())));
                exec(s, c, &cmd)?;
            }
        }
        Ok(if take_stop() { Flow::Stop } else { Flow::Continue })
    });
    c.in_gen = false;
    let stop = res?;
    if stop == crate::Stop::MaxTokens && g.left > k {
        g.left -= k;
        g.done += k;
        c.gen_state = Some(g);
        return Ok(true);
    }
    outln!();
    let thought = match s.think.as_ref().and_then(|t| t.last_block(s.cache().slots()).map(|b| (b, t))) {
        Some(((n, closed), t)) => format!(" · thought {n} tokens{}{}", if t.nudges > 0 { format!(", nudged {}x", t.nudges) } else { String::new() }, if t.capped { ", capped" } else if !closed { ", still open" } else { "" }),
        None => String::new(),
    };
    c.reply_ended = stop == crate::Stop::Eos;
    let ends = gen_endings(s, &g, stop);
    outln!("{}", c.dim(&format!("[{stop:?} · {} slots{thought}{ends}]", s.len())));
    Ok(false)
}

/// The end-of-:gen notes on stopping and looping.
fn gen_endings(s: &Session, g: &GenState, stop: crate::Stop) -> String {
    let mut out = String::new();
    let wrote = s.len().saturating_sub(g.start);
    out += &format!(" · {wrote} tokens");
    if g.p_stop.len() > wrote {
        out += &format!(" ({} sampled)", g.p_stop.len());
    }
    if g.deleted > 0 {
        out += &format!(" · deleted the stop {}x", g.deleted);
    }
    if s.delete_stops > 0 {
        out += &format!(" ({} more to delete)", s.delete_stops);
    }
    if stop != crate::Stop::Eos
        && let Some(&last) = g.p_stop.last()
    {
        let (at, peak) = g.p_stop.iter().enumerate().fold((0, 0f32), |b, (i, &p)| if p > b.1 { (i, p) } else { b });
        out += &format!(" · p(stop) now {}, peak {} at +{at}", pct(last), pct(peak));
    }
    if let Some(first) = g.loops.first() {
        out += &format!(" · first loop at +{} (period {})", first.start.saturating_sub(g.start), first.period);
        if g.rewound > 0 {
            out += &format!(", rewound {}x, up to +{:.1} temperature", g.rewound, g.max_heat);
        } else if g.loops.len() > 1 {
            out += &format!(", {} loops", g.loops.len());
        }
    }
    out
}

fn pct(p: f32) -> String {
    if p >= 0.1 { format!("{:.0}%", p * 100.0) } else if p >= 0.001 { format!("{:.1}%", p * 100.0) } else { format!("{:.0e}", p) }
}

fn stops_cmd(s: &mut Session, c: &mut Ctx, rest: &str) -> Result<()> {
    let p: Vec<&str> = rest.split_whitespace().collect();
    match p.as_slice() {
        [] => {}
        ["delete", n] => s.delete_stops = n.parse().context(":stops delete N (0 = keep every stop)")?,
        ["eta", more @ ..] if more.len() <= 2 => {
            let limit = more.first().map(|x| x.parse()).transpose()?.unwrap_or(256);
            let n: usize = more.get(1).map(|x| x.parse()).transpose()?.unwrap_or(1).max(1);
            ensure!(!s.is_empty(), "the context is empty");
            let mut lens = Vec::new();
            for k in 0..n {
                let seed = (k > 0).then(|| 1000 + k as u64);
                let r = s.tokens_to_stop(limit, seed)?;
                if k == 0 {
                    let text = c.tok.decode(&r.tokens)?;
                    let tail: String = text.chars().rev().take(80).collect::<Vec<_>>().into_iter().rev().collect();
                    let (peak_at, peak) = r.p_stop.iter().enumerate().fold((0, 0f32), |b, (i, &p)| if p > b.1 { (i, p) } else { b });
                    if r.stopped {
                        outln!("tries to stop in {} tokens (this sampler, as :gen would) · p(stop) peaks {} at +{peak_at}", r.tokens.len(), pct(peak));
                        outln!("{}", c.dim(&format!("  ...{tail:?}")));
                    } else {
                        outln!("no stop within {limit} tokens (this sampler) · p(stop) peaks {} at +{peak_at}", pct(peak));
                    }
                }
                lens.push(r.stopped.then_some(r.tokens.len()));
            }
            if n > 1 {
                let fmt: Vec<String> = lens.iter().map(|l| l.map_or(format!(">{limit}"), |l| l.to_string())).collect();
                let mut got: Vec<usize> = lens.iter().flatten().copied().collect();
                got.sort_unstable();
                let median = if got.len() * 2 > n { format!(" · median {}", got[n / 2]) } else { String::new() };
                outln!("{n} samples: {}{median}", fmt.join(", "));
            }
            return Ok(());
        }
        _ => bail!(":stops | :stops eta [LIMIT] [SAMPLES] | :stops delete N"),
    }
    let now = s.stop_prob().map(pct).unwrap_or_else(|| "–".into());
    let loops = s.loops.as_ref().map_or("off".to_string(), |g| g.describe());
    outln!("p(stop) now {now} · deleting the next {} stop tokens · loops: {loops}", s.delete_stops);
    Ok(())
}

fn loops_cmd(s: &mut Session, rest: &str) -> Result<()> {
    let mut words = rest.split_whitespace();
    let mode = words.next();
    let on = match mode {
        None => None,
        Some("off") => {
            s.loops = None;
            None
        }
        Some("mark") => Some(OnLoop::Mark),
        Some("stop") => Some(OnLoop::Stop),
        Some("retry") => Some(OnLoop::Retry),
        Some(other) => bail!("unknown loop action {other}: off, mark, stop or retry"),
    };
    if let Some(on) = on {
        let mut g = s.loops.take().unwrap_or_else(|| LoopGuard::new(on));
        g.on_loop = on;
        for w in words {
            let (k, v) = w.split_once('=').context("options look like run=16")?;
            match k {
                "run" => g.min_run = v.parse::<usize>()?.max(1),
                "period" => g.max_period = v.parse::<usize>()?.max(1),
                "heat" => g.heat_step = v.parse()?,
                "max" => g.max_heat = v.parse()?,
                "hold" => g.hold = v.parse()?,
                _ => bail!("unknown loop option {k}: run, period, heat, max, hold"),
            }
        }
        s.loops = Some(g);
    }
    outln!("loops: {}", s.loops.as_ref().map_or("off".to_string(), |g| g.describe()));
    Ok(())
}

/// End a paused `:gen` now (the host's Stop between pieces).
pub fn cancel_gen(s: &Session, c: &mut Ctx) {
    if c.gen_state.take().is_some() {
        outln!();
        outln!("{}", c.dim(&format!("[Callback · {} slots]", s.len())));
    }
}

/// Load a model directory into a fresh session (with the tokenizer's end-of-turn tokens).
pub fn open_model(dir: &Path, device: &candle_core::Device, dtype: DType) -> Result<(Session, Tok)> {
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
pub fn assets_dir(model: &str) -> PathBuf {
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
pub fn next_compare(s: &mut Session, c: &Ctx, steps: usize, k: usize) -> Result<serde_json::Value> {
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
    Known { repo: "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", family: "DeepSeek-R1 distill", params: 1.8, gated: false, note: "a qwen2 reasoning model that always thinks: try :think effort" },
    Known { repo: "TinyLlama/TinyLlama-1.1B-Chat-v1.0", family: "TinyLlama", params: 1.1, gated: false, note: "plain chat template here (its own is Zephyr-style)" },
    Known { repo: "mistralai/Mistral-7B-Instruct-v0.3", family: "Mistral", params: 7.2, gated: true, note: "plain chat template here (no [INST]); needs about 15 GB" },
];

/// The catalog plus any other compatible cached model, with what the page shows.
pub fn model_catalog() -> Vec<serde_json::Value> {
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
pub fn cached_models() -> Vec<String> {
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
pub fn load_assets(s: &mut Session, c: &mut Ctx) -> Result<()> {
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

/// A model directory from a local path (one with a config.json) or the Hugging Face cache.
#[cfg(feature = "hub")]
fn resolve_model(repo: &str, revision: &str) -> Result<PathBuf> {
    let local = Path::new(repo);
    if local.join("config.json").exists() {
        return Ok(local.to_path_buf());
    }
    outln!("fetching {repo} (downloads into the Hugging Face cache if it isn't there)");
    crate::load::fetch(repo, revision)
}

/// `:handoff`: move the conversation to another model mid-stream. The messages are
/// carried as text, rendered in the new model's own chat template, and fed to it;
/// an open reply continues where it was cut. Steering, directions and the persona
/// space belong to the old model and are dropped (the new model's are loaded if it
/// has them). The sampler and the loop guard carry over.
#[cfg(feature = "hub")]
pub fn handoff(s: &mut Session, c: &mut Ctx, repo: &str, revision: &str) -> Result<()> {
    let mut msgs = crate::selfchat::conversation(&c.tok, &s.tokens())?;
    if msgs.is_empty() {
        outln!("no chat turns in the context to carry over: starting fresh");
        return switch_model(s, c, repo, revision);
    }
    if c.reply_ended && let Some(m) = msgs.last_mut() {
        m.open = false;
    }
    let (device, dtype) = (s.model().device().clone(), s.model().dtype());
    let from = c.model_name.clone();
    let dir = resolve_model(repo, revision)?;
    let (mut ns, tok) = open_model(&dir, &device, dtype)?;
    ns.sampler = s.sampler.clone();
    ns.loops = s.loops.clone();
    let ids = crate::selfchat::carry(&tok, &msgs)?;
    let open = msgs.last().is_some_and(|m| m.open);
    ns.feed(&ids)?;
    *s = ns;
    c.tok = tok;
    c.model_name = repo.to_string();
    c.rules.clear();
    c.snaps.clear();
    c.undo.clear();
    c.edit_base = None;
    c.dirs.clear();
    c.persona = None;
    if let Some(cs) = &mut c.canon {
        cs.last = None;
    }
    let m = s.model();
    outln!(
        "handed {} messages ({} tokens, {}) from {from} to {repo}: {} · {} blocks · {:?}",
        msgs.len(),
        ids.len(),
        if open { "the last reply cut off, continuing it" } else { "ready for the next turn" },
        m.cfg.model_type,
        m.n_layers(),
        m.dtype()
    );
    load_assets(s, c)
}

/// Swap the running model: a fresh session on the new one, keeping the sampler
/// settings. Steering, rules, snapshots, directions and the persona space belong to
/// the old model and are dropped; the new model's own are loaded if they exist.
#[cfg(feature = "hub")]
pub fn switch_model(s: &mut Session, c: &mut Ctx, repo: &str, revision: &str) -> Result<()> {
    let (device, dtype) = (s.model().device().clone(), s.model().dtype());
    let dir = resolve_model(repo, revision)?;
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
    if let Some(cs) = &mut c.canon {
        cs.last = None;
        cs.probes.retain(|n, _| cs.space.view(n).is_none_or(|v| v.repo != repo));
    }
    let m = s.model();
    outln!("now running {repo}: {} · {} blocks · hidden {} · {:?}", m.cfg.model_type, m.n_layers(), m.hidden_size(), m.dtype());
    load_assets(s, c)
}


// ---------- telemetry and state for hosts ----------

fn origin_name(o: Origin) -> &'static str {
    match o {
        Origin::Prompt => "prompt",
        Origin::Generated => "gen",
        Origin::Inserted => "ins",
        Origin::Soft => "soft",
    }
}

/// Telemetry for one generated token: where the model's own (steered) residual
/// stream sits in persona space as it writes it.
pub fn on_token(s: &Session, c: &Ctx, step: &Step, piece: &str) -> Result<()> {
    let i = step.slot.unwrap_or(s.len());
    let mut live = Value::Null;
    if let Some((_, sp)) = &c.persona {
        if let Some(h) = s.last_residuals().get(sp.layer) {
            let co = sp.coords(h)?;
            let pc: Vec<f32> = co.iter().zip(&sp.std).take(3).map(|(x, sd)| x / sd).collect();
            live = json!({"pc": pc, "axis": sp.axis_projection(h)?});
        }
    }
    let looped = step.looped.map(|l| json!({"period": l.period, "start": l.start, "repeat_from": l.repeat_from, "end": l.end}));
    emit(|| {
        json!({
            "t": "token", "i": i, "piece": piece, "live": live, "slots": s.len(),
            "p_stop": step.p_stop, "stop_deleted": step.stop_deleted, "heat": step.heat, "loop": looped,
        })
    });
    Ok(())
}

/// The persona map: every role, the Assistant, and the axis percentiles, with PC
/// coordinates in units of the roles' spread.
fn persona_map(c: &Ctx) -> Result<Value> {
    let Some((data, sp)) = &c.persona else { return Ok(Value::Null) };
    let std3 = |v: &[f32]| v.iter().zip(&sp.std).take(3).map(|(x, sd)| x / sd).collect::<Vec<f32>>();
    let roles: Vec<Value> = sp.names.iter().zip(&sp.coords).map(|(n, co)| json!({"name": n, "pc": std3(co)})).collect();
    let (rp, ap) = (data.role_projections(sp.layer)?, data.assistant_projections(sp.layer)?);
    Ok(json!({
        "layer": sp.layer,
        "explained": sp.explained.iter().take(3).collect::<Vec<_>>(),
        "roles": roles,
        "assistant": std3(&sp.assistant_coords),
        "axis": {
            "role_p25": persona::percentile(&rp, 25.0),
            "role_median": persona::percentile(&rp, 50.0),
            "assistant_median": persona::percentile(&ap, 50.0),
        },
    }))
}

/// The block the trait and emotion sliders steer at: block 11 of Qwen3-0.6B's 28
/// (HF layer 12, where the README's results come from), at the same depth elsewhere.
pub fn steer_block(n_layers: usize) -> usize {
    ((n_layers as f32) * 11.0 / 28.0).round() as usize
}

const BIG5: &[&str] = &["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"];
const EMOTIONS: &[&str] = &["neutral", "joy", "sadness", "anger", "fear", "surprise", "disgust"];

fn group_of(name: &str) -> &'static str {
    if BIG5.contains(&name) {
        "big5"
    } else if EMOTIONS.contains(&name) {
        "emotion"
    } else {
        "other"
    }
}

fn unit(v: &candle_core::Tensor) -> Result<candle_core::Tensor> {
    let v = v.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
    let n = v.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()?;
    Ok((v / (n.max(1e-6)) as f64)?)
}

/// The loaded directions, sorted Big Five, emotions, others; for each, where it points
/// in persona space at the persona block (PC units of the roles' spread, x1).
fn dir_list(c: &Ctx) -> Result<Vec<Value>> {
    let mut names: Vec<&String> = c.dirs.keys().collect();
    let rank = |n: &str| BIG5.iter().chain(EMOTIONS).position(|x| *x == n).unwrap_or(99);
    names.sort_by_key(|n| (rank(n), n.to_string()));
    names
        .into_iter()
        .map(|n| {
            let mut pc = Value::Null;
            if let Some((_, sp)) = &c.persona {
                if let Some(v) = c.dirs[n].get(&Site::Resid(sp.layer)) {
                    let v = v.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
                    let co: Vec<f32> = v.unsqueeze(0)?.matmul(&sp.pcs.t()?)?.squeeze(0)?.to_vec1()?;
                    pc = json!(co.iter().zip(&sp.std).take(3).map(|(x, sd)| x / sd).collect::<Vec<_>>());
                }
            }
            Ok(json!({"name": n, "group": group_of(n), "pc": pc}))
        })
        .collect()
}

/// A clean re-read of the context (steering off, as `:persona where` does): each
/// slot's `[pc1, pc2, pc3, axis]` in persona space, and its projection on every
/// loaded direction (unit length) at the steering block.
fn slot_map(s: &Session, c: &Ctx) -> Result<(Value, Value)> {
    if s.is_empty() {
        return Ok((json!([]), json!({})));
    }
    let sb = steer_block(s.model().n_layers());
    let mut sites = vec![Site::Resid(sb)];
    if let Some((_, sp)) = &c.persona {
        sites.push(Site::Resid(sp.layer));
    }
    let cap = s.probe_context(&sites)?;
    let rows = |site: Site| -> Result<candle_core::Tensor> {
        let a = cap.get(site).context("not captured")?.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
        Ok(if a.rank() == 3 { a.squeeze(0)? } else { a })
    };
    let mut meters = serde_json::Map::new();
    if !c.dirs.is_empty() {
        let acts = rows(Site::Resid(sb))?;
        for (name, d) in &c.dirs {
            if let Some(v) = d.get(&Site::Resid(sb)) {
                let p = acts.matmul(&unit(v)?.unsqueeze(1)?)?.squeeze(1)?.to_vec1::<f32>()?;
                meters.insert(name.clone(), json!(p));
            }
        }
    }
    let Some((_, sp)) = &c.persona else { return Ok((Value::Null, Value::Object(meters))) };
    let acts = rows(Site::Resid(sp.layer))?;
    let k = 3.min(sp.std.len());
    let co = acts.broadcast_sub(&sp.center)?.matmul(&sp.pcs.narrow(0, 0, k)?.t()?)?.to_vec2::<f32>()?;
    let n = sp.axis.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()?;
    let unit = (&sp.axis / n as f64)?;
    let ax = acts.broadcast_mul(&unit.unsqueeze(0)?)?.sum(D::Minus1)?.to_vec1::<f32>()?;
    let rows: Vec<Vec<f32>> = co
        .iter()
        .zip(ax)
        .map(|(row, a)| row.iter().zip(&sp.std).map(|(x, sd)| x / sd).chain([a]).collect())
        .collect();
    Ok((json!(rows), Value::Object(meters)))
}

pub fn state(s: &Session, c: &Ctx) -> Result<Value> {
    let ids = s.tokens();
    let pieces = c.tok.pieces(&ids)?;
    let slots: Vec<Value> = s
        .cache()
        .slots()
        .iter()
        .zip(&pieces)
        .map(|(sl, p)| json!({"tok": sl.token, "piece": p, "pos": sl.pos, "origin": origin_name(sl.origin), "vis": sl.visible}))
        .collect();
    let mut snaps: Vec<&String> = c.snaps.keys().collect();
    snaps.sort();
    let (map, meters) = slot_map(s, c)?;
    Ok(json!({
        "t": "state",
        "slots": slots,
        "map": map,
        "meters": meters,
        "dirs": dir_list(c)?,
        "steer_block": steer_block(s.model().n_layers()),
        "n_layers": s.model().n_layers(),
        "assets": assets_dir(&c.model_name).display().to_string(),
        "models": cached_models(),
        "catalog": model_catalog(),
        "persona": persona_map(c)?,
        "canon": canon_state(c),
        "steers": steer_lines(s),
        "rules": c.rules.iter().map(|r| r.cmd.clone()).collect::<Vec<_>>(),
        "snaps": snaps,
        "next_pos": s.cache().next_pos(),
        "kv_mb": s.cache().memory_bytes() as f64 / 1e6,
        "thinking": c.tok.thinking,
        "think_effort": s.think.as_ref().and_then(|t| t.effort),
        "think_budget": s.think.as_ref().map(|t| t.describe()),
        "can_think": c.tok.can_think(),
        "p_stop": s.stop_prob(),
        "delete_stops": s.delete_stops,
        "loops": s.loops.as_ref().map(|g| match g.on_loop { OnLoop::Mark => "mark", OnLoop::Stop => "stop", OnLoop::Retry => "retry" }),
        "sampler": {"temp": s.sampler.temperature, "top_p": s.sampler.top_p, "top_k": s.sampler.top_k},
        "model": c.model_name,
    }))
}


// ---------- the canonical key space (Plato's Key) ----------

const CANON_DIR: &str = "out/platos/canonical/256";
const FACTS_DIR: &str = "data/facts";

/// A canonical key space and what `:canon` needs alongside it.
struct CanonState {
    dir: PathBuf,
    space: Canonical,
    facts: Vec<Fact>,
    /// Donor name -> its key for every fact at its block, and whether it recalls each
    /// fact (from out/platos/<repo>/, written by examples/platos_key.rs).
    donors: HashMap<String, (Vec<Vec<f32>>, Vec<bool>)>,
    last: Option<Value>,
    /// Every known subject placed in the space (atlas.json next to the space).
    atlas: Option<Atlas>,
    /// Other models in the space, loaded for `:canon embed`: name -> (model, tokenizer).
    probes: HashMap<String, (Arc<Model>, Arc<Tok>)>,
    /// The latest `:canon embed` results, oldest first.
    inputs: Vec<Value>,
    /// CLIP's image tower and its map into the space, for `:canon picture` (natively
    /// loaded on first use; the browser's host hands them over with [`set_pictures`]).
    clip: Option<(crate::vision::ClipVision, crate::vision::PictureMap)>,
    /// The host can supply them on request (the browser fetches CLIP on the first picture).
    pictures_offered: bool,
    /// Clusters, sampled points and the point being moved (`:canon clusters` etc.).
    explore: explore::Explore,
}

fn canon_load(dir: &Path) -> Result<CanonState> {
    let space = Canonical::load(dir)
        .with_context(|| format!("no canonical space in {} (examples/platos_canonical.rs makes one)", dir.display()))?;
    let facts = crate::align::read_facts(FACTS_DIR)?;
    let mut cs = CanonState {
        dir: dir.to_path_buf(),
        space,
        facts,
        donors: HashMap::new(),
        last: None,
        atlas: None,
        probes: HashMap::new(),
        inputs: Vec::new(),
        clip: None,
        pictures_offered: false,
        explore: Default::default(),
    };
    cs.atlas = match Atlas::load(dir) {
        Ok(a) if a.dim == cs.space.dim && a.entries.len() <= cs.facts.len() => Some(a),
        _ => canon_build_atlas(&mut cs).map_err(|e| outln!("no map of known subjects: {e:#}")).ok(),
    };
    Ok(cs)
}

/// A canonical space and its atlas from bytes, for hosts without files (the browser).
/// `:canon swap` needs the donors' cached keys and is not available there.
pub fn set_canonical(c: &mut Ctx, space: Canonical, atlas: Atlas) {
    let facts = atlas.entries.iter().map(|e| e.fact()).collect();
    c.canon = Some(CanonState {
        dir: PathBuf::from("(bundled)"),
        space,
        facts,
        donors: HashMap::new(),
        last: None,
        atlas: Some(atlas),
        probes: HashMap::new(),
        inputs: Vec::new(),
        clip: None,
        pictures_offered: false,
        explore: Default::default(),
    });
}

/// Say the host can supply CLIP for pictures (it fetches it when a picture is placed).
pub fn offer_pictures(c: &mut Ctx) {
    if let Some(cs) = c.canon.as_mut() {
        cs.pictures_offered = true;
    }
}

/// Whether `:canon picture` can run without the host supplying CLIP first.
pub fn pictures_loaded(c: &Ctx) -> bool {
    c.canon.as_ref().is_some_and(|cs| cs.clip.is_some())
}

/// CLIP's image tower and the picture map, from a host without files.
pub fn set_pictures(c: &mut Ctx, clip: crate::vision::ClipVision, map: crate::vision::PictureMap) -> Result<()> {
    let cs = c.canon.as_mut().context("load the canonical space first")?;
    cs.clip = Some((clip, map));
    Ok(())
}

/// Place every fact from the models' cached keys, and save the result next to the space.
fn canon_build_atlas(cs: &mut CanonState) -> Result<Atlas> {
    outln!("placing the known subjects in the space (once; saved as atlas.json)");
    let names: Vec<String> = cs.space.views.iter().map(|v| v.name.clone()).collect();
    let mut have = Vec::new();
    for n in &names {
        match canon_donor(cs, n) {
            Ok(_) => have.push(n.clone()),
            Err(e) => outln!("  {n}: {e:#}"),
        }
    }
    let keys: Vec<(&str, &[Vec<f32>])> = have.iter().map(|n| (n.as_str(), cs.donors[n].0.as_slice())).collect();
    let a = Atlas::build(&cs.space, &cs.facts, &keys)?;
    a.save(&cs.dir)?;
    Ok(a)
}

/// Percentage of memory free (macOS `memory_pressure`); None where unknown.
#[cfg(feature = "hub")]
fn free_percent() -> Option<u32> {
    let out = std::process::Command::new("memory_pressure").output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().find(|l| l.contains("free percentage"))?;
    line.rsplit(':').next()?.trim().trim_end_matches('%').parse().ok()
}

/// Another model of the space, for reading keys: loaded on first use and kept.
fn canon_probe(cs: &mut CanonState, s: &Session, name: &str) -> Result<(Arc<Model>, Arc<Tok>)> {
    if let Some((m, t)) = cs.probes.get(name) {
        return Ok((m.clone(), t.clone()));
    }
    let v = cs.space.view(name).with_context(|| format!("{name} is not in the canonical space"))?;
    ensure!(!v.repo.is_empty(), "the canonical space does not record {name}'s repo");
    #[cfg(feature = "hub")]
    {
        if let Some(p) = free_percent() {
            ensure!(p >= 25, "only {p}% of memory is free: not loading {} (:canon drop unloads the others)", v.repo);
        }
        outln!("loading {} to read its keys (:canon drop unloads it)", v.repo);
        let dir = resolve_model(&v.repo, "main")?;
        let (ns, tok) = open_model(&dir, s.model().device(), s.model().dtype())?;
        let (m, tok) = (ns.model().clone(), Arc::new(tok));
        cs.probes.insert(name.to_string(), (m.clone(), tok.clone()));
        Ok((m, tok))
    }
    #[cfg(not(feature = "hub"))]
    {
        let _ = s;
        bail!("{name} can't be loaded here: only the running model reads keys in this build")
    }
}

/// A fact by "relation/subject" or a bare subject (case ignored), preferring
/// `relation` when the subject appears under several.
fn canon_fact(facts: &[Fact], spec: &str, relation: Option<&str>) -> Result<usize> {
    let (rel, subj) = match spec.split_once('/') {
        Some((r, x)) if facts.iter().any(|f| f.relation == r.trim()) => (Some(r.trim()), x.trim()),
        _ => (None, spec.trim()),
    };
    let hits: Vec<usize> = (0..facts.len())
        .filter(|&i| facts[i].subject.eq_ignore_ascii_case(subj) && rel.is_none_or(|r| facts[i].relation == r))
        .collect();
    let pick = hits.iter().copied().find(|&i| relation.is_some_and(|r| facts[i].relation == r)).or(hits.first().copied());
    pick.with_context(|| format!("no fact {spec:?} in {FACTS_DIR} (:canon facts lists them)"))
}

fn canon_donor<'a>(cs: &'a mut CanonState, name: &str) -> Result<&'a (Vec<Vec<f32>>, Vec<bool>)> {
    if !cs.donors.contains_key(name) {
        let v = cs.space.view(name).with_context(|| format!("{name} is not in the canonical space"))?;
        ensure!(!v.repo.is_empty(), "the canonical space does not record {name}'s repo; rerun examples/platos_canonical.rs");
        let dir = PathBuf::from("out/platos").join(v.repo.replace('/', "__"));
        let meta: Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("recall.json")).with_context(|| format!("no cached keys for {name} in {}", dir.display()))?,
        )?;
        let rows = meta["facts"].as_array().context("recall.json: facts")?;
        ensure!(
            rows.len() == cs.facts.len() && rows.iter().zip(&cs.facts).all(|(r, f)| r["subject"] == f.subject.as_str() && r["relation"] == f.relation.as_str()),
            "{name}'s cached keys are for other facts; rerun examples/platos_key.rs"
        );
        let ok = rows.iter().map(|r| r["ok"] == true).collect();
        let t = candle_core::safetensors::load(dir.join("keys.safetensors"), &Device::Cpu)?;
        let keys = t.get(&format!("resid.{}", v.block)).with_context(|| format!("no block {} in {name}'s keys", v.block))?.to_vec2::<f32>()?;
        cs.donors.insert(name.to_string(), (keys, ok));
    }
    Ok(&cs.donors[name])
}

fn canon_cmd(s: &mut Session, c: &mut Ctx, rest: &str) -> Result<()> {
    let (sub, args) = word(rest);
    if sub == "load" {
        let a = args.trim();
        let dir = if a.is_empty() {
            PathBuf::from(CANON_DIR)
        } else if a.chars().all(|ch| ch.is_ascii_digit()) {
            PathBuf::from("out/platos/canonical").join(a)
        } else {
            PathBuf::from(a)
        };
        c.canon = Some(canon_load(&dir)?);
    } else if c.canon.is_none() {
        c.canon = Some(canon_load(Path::new(CANON_DIR))?);
    }
    let model_name = c.model_name.clone();
    let cs = c.canon.as_mut().unwrap();
    match sub {
        "" | "load" | "status" => {
            let views: Vec<String> = cs.space.views.iter().map(|v| format!("{} (resid.{}, {} facts)", v.name, v.block, v.facts)).collect();
            outln!("canonical space {} · {} dims · residual {:.3} · {}", cs.dir.display(), cs.space.dim, cs.space.residual, views.join(", "));
            match cs.space.view_for_repo(&model_name) {
                Some(v) => outln!("this model is {} in it, at resid.{}; donors: {}", v.name, v.block,
                    cs.space.views.iter().filter(|w| w.name != v.name).map(|w| w.name.as_str()).collect::<Vec<_>>().join(", ")),
                None => outln!("{model_name} is not in it: switch to one of its models, or add this one with examples/platos_canonical.rs"),
            }
        }
        "facts" => {
            let rel = args.trim();
            if rel.is_empty() {
                let mut rels: Vec<(&str, usize)> = Vec::new();
                for f in &cs.facts {
                    match rels.last_mut() {
                        Some((r, n)) if *r == f.relation => *n += 1,
                        _ => rels.push((&f.relation, 1)),
                    }
                }
                outln!("{}", rels.iter().map(|(r, n)| format!("{r} ({n})")).collect::<Vec<_>>().join("  "));
            } else {
                let subs: Vec<String> = cs.facts.iter().filter(|f| f.relation == rel).map(|f| format!("{} → {}", f.subject, f.answers[0])).collect();
                ensure!(!subs.is_empty(), "no relation {rel:?}");
                outln!("{}", subs.join(" · "));
            }
        }
        "swap" => {
            let (donor, spec) = word(args);
            let (yspec, xspec) = match spec.split_once('|') {
                Some((a, b)) => (a.trim(), Some(b.trim())),
                None => (spec.trim(), None),
            };
            ensure!(!donor.is_empty() && !yspec.is_empty(), ":canon swap DONOR RELATION/SUBJECT [| SUBJECT]");
            let names = cs.space.views.iter().map(|v| v.name.as_str()).collect::<Vec<_>>().join(", ");
            let vb = cs.space.view_for_repo(&model_name).with_context(|| format!("{model_name} is not in the canonical space ({names})"))?.clone();
            let va = cs.space.view(donor).with_context(|| format!("no donor {donor:?}: one of {names}"))?.clone();
            ensure!(va.name != vb.name, "{donor} is the model running; pick another donor ({names})");
            let y = canon_fact(&cs.facts, yspec, None)?;
            let rel = cs.facts[y].relation.clone();
            let x = match xspec {
                Some(sp) => canon_fact(&cs.facts, sp, Some(&rel))?,
                None => {
                    let same: Vec<usize> = (0..cs.facts.len()).filter(|&i| cs.facts[i].relation == rel).collect();
                    let k = same.iter().position(|&i| i == y).unwrap_or(0);
                    (1..same.len())
                        .map(|j| same[(k + j) % same.len()])
                        .find(|&i| cs.facts[i].differs(&cs.facts[y]) && crate::align::encode(&c.tok, &cs.facts[i]).ok().flatten().is_some())
                        .context("no other subject of this relation to put the key into")?
                }
            };
            ensure!(x != y, "the prompt's subject is the key's own; pick another");
            let (dk, recalls) = {
                let (keys, ok) = canon_donor(cs, donor)?;
                (keys[y].clone(), ok[y])
            };
            ensure!(dk.iter().any(|&v| v != 0.0), "{donor} has no key for {} (no clean subject boundary in its tokenizer)", cs.facts[y].subject);
            let mapped = cs.space.map(&va.name, &vb.name)?.apply(&dk);
            // Control: the donor's point rotated at random inside the space.
            let q = crate::align::haar(cs.space.dim, cs.space.dim, 17 + y as u64);
            let random = vb.from_canonical(&(&va.offset + q * (va.to_canonical(&dk) - &va.offset)));
            let model = s.model().clone();
            let fy = cs.facts[y].clone();
            let fx = cs.facts[x].clone();
            let ey = crate::align::encode(&c.tok, &fy)?.with_context(|| format!("no clean subject boundary in {:?} for this tokenizer", fy.prompt))?;
            let mut cap = crate::align::KeyCapture::new(ey.at, model.n_layers());
            crate::align::greedy(&model, &ey.ids, &mut [&mut cap as &mut dyn crate::Hook], 1, &s.eos, |_| false)?;
            let own = cap.keys[vb.block].take().context("no key captured")?.to_vec1::<f32>()?;
            let rows = canonical::trials(
                &model,
                &c.tok,
                &s.eos,
                &fx,
                &fy,
                vb.block,
                vec![
                    ("no swap".into(), None),
                    (format!("{}'s key, via the space", va.name), Some(mapped)),
                    (format!("{}'s own key", vb.name), Some(own)),
                    ("random rotation (control)".into(), Some(random)),
                ],
                10,
            )?;
            let (ya, xa) = (&fy.answers[0], &fx.answers[0]);
            outln!(
                "{}'s key for {}/{} (resid.{}) → {} dims → {} (resid.{}); {} recalls it on its own: {}",
                va.name, rel, fy.subject, va.block, cs.space.dim, vb.name, vb.block, va.name, if recalls { "yes" } else { "no" }
            );
            outln!("prompt {:?} · the key's answer {ya}, the prompt's {xa}", fx.prompt);
            for r in &rows {
                let mark = if r.says_key { "✓" } else if r.says_prompt { "=" } else { " " };
                outln!(
                    "  {mark} {:<28} p({ya}) {:>6.1}%  p({xa}) {:>6.1}%  {:?}",
                    r.label, 100.0 * r.p_key, 100.0 * r.p_prompt, r.text
                );
            }
            outln!("{}", c.dim(&format!("✓ starts with {ya}   = starts with {xa}")));
            let cs = c.canon.as_mut().unwrap();
            let v = json!({
                "t": "canon", "donor": va.name, "recipient": vb.name, "dim": cs.space.dim,
                "donor_block": va.block, "recipient_block": vb.block, "relation": rel,
                "key_subject": fy.subject, "key_answer": ya, "prompt_subject": fx.subject, "prompt": fx.prompt,
                "prompt_answer": xa, "donor_recalls": recalls, "rows": rows,
            });
            cs.last = Some(v.clone());
            emit(|| v);
        }
        "map" => {
            let a = cs.atlas.as_ref().context("no map of known subjects for this space")?;
            let v = canon_atlas_json(a);
            outln!("{} known subjects in {} relations · PC1–3 hold {:.0}%, {:.0}%, {:.0}% of their spread", a.entries.len(), a.relations().len(),
                100.0 * a.explained[0], 100.0 * a.explained[1], 100.0 * a.explained[2]);
            emit(|| v);
            explore::ensure_clusters(cs, None)?;
            let v = explore::clusters_json(cs);
            emit(|| v);
        }
        "clusters" | "sample" | "point" | "move" | "nudge" | "walk" => explore::exec(s, c, sub, args)?,
        "spell" => spell::exec(s, c, args)?,
        "embed" => canon_embed(s, c, args)?,
        "picture" => canon_picture(s, c, args)?,
        "clear" => {
            cs.inputs.clear();
            cs.explore.clear();
            outln!("cleared the inputs, the samples and the moved point");
        }
        "drop" => {
            let n = cs.probes.len();
            cs.probes.clear();
            outln!("unloaded {n} other model(s)");
        }
        other => bail!(":canon {other}? :canon [load DIM|DIR] | facts [RELATION] | swap DONOR REL/SUBJECT [| SUBJECT] | embed [rel=R] [models=..] TEXT | picture PATH | map | clusters [K] | sample C[~D] | point SPEC | move X Y | nudge .. | walk to=C | spell SUBJECT | clear | drop"),
    }
    Ok(())
}

fn canon_state(c: &Ctx) -> Value {
    let Some(cs) = &c.canon else {
        return if Path::new(CANON_DIR).join("canonical.json").exists() { json!({"loaded": false}) } else { Value::Null };
    };
    let mut relations: Vec<Value> = Vec::new();
    let mut cur: Option<(&str, Vec<&str>)> = None;
    for f in &cs.facts {
        match &mut cur {
            Some((r, subs)) if *r == f.relation => subs.push(&f.subject),
            _ => {
                if let Some((r, subs)) = cur.take() {
                    relations.push(json!({"name": r, "subjects": subs}));
                }
                cur = Some((&f.relation, vec![&f.subject]));
            }
        }
    }
    if let Some((r, subs)) = cur {
        relations.push(json!({"name": r, "subjects": subs}));
    }
    json!({
        "loaded": true,
        "dir": cs.dir.display().to_string(),
        "dim": cs.space.dim,
        "views": cs.space.views.iter().map(|v| json!({"name": v.name, "repo": v.repo, "block": v.block, "hidden": v.mu.len()})).collect::<Vec<_>>(),
        "current": cs.space.view_for_repo(&c.model_name).map(|v| v.name.clone()),
        "relations": relations,
        "last": cs.last,
        "atlas": cs.atlas.as_ref().map(|a| json!({"n": a.entries.len(), "explained": a.explained})),
        "probes": cs.probes.keys().collect::<Vec<_>>(),
        "inputs": cs.inputs,
        "swap": !cs.dir.starts_with("(bundled)"),
        "pictures": cs.clip.is_some() || cs.pictures_offered || (!cfg!(target_arch = "wasm32") && cs.dir.join("pictures.json").exists()),
        "pictures_loaded": cs.clip.is_some(),
        "clusters": explore::summary(cs),
    })
}

/// The map for the page: relations, and per subject [x, y, z, relation index, held out].
fn canon_atlas_json(a: &Atlas) -> Value {
    let rels = a.relations();
    let ri = |r: &str| rels.iter().position(|(n, _)| n == r).unwrap_or(0);
    let mut ret: Vec<(&String, &f64)> = a.retrieval.iter().collect();
    ret.sort_by(|x, y| x.0.cmp(y.0));
    json!({
        "t": "canon_atlas",
        "dim": a.dim,
        "explained": a.explained,
        "relations": rels.iter().map(|(n, t)| json!({"name": n, "template": t})).collect::<Vec<_>>(),
        "retrieval": ret.iter().map(|(k, v)| json!([k, v])).collect::<Vec<_>>(),
        "subjects": a.entries.iter().map(|e| json!([e.subject, e.answers[0], ri(&e.relation), (e.xyz[0] * 1000.0).round() / 1000.0,
            (e.xyz[1] * 1000.0).round() / 1000.0, (e.xyz[2] * 1000.0).round() / 1000.0, e.test])).collect::<Vec<_>>(),
    })
}

/// `:canon embed [rel=RELATION] [models=a,b|all] TEXT`.
fn canon_embed(s: &mut Session, c: &mut Ctx, args: &str) -> Result<()> {
    let mut rel: Option<String> = Some("auto".into());
    let mut models: Option<String> = None;
    let mut rest = args.trim();
    loop {
        let (w, r) = word(rest);
        match w.split_once('=') {
            Some(("rel", v)) => rel = (!v.is_empty() && v != "none" && v != "alone").then(|| v.to_string()),
            Some(("models", v)) => models = Some(v.to_string()),
            _ => break,
        }
        rest = r.trim();
    }
    let text = rest.trim();
    ensure!(!text.is_empty(), ":canon embed [rel=RELATION] [models=a,b|all] TEXT");
    let model_name = c.model_name.clone();
    let cs = c.canon.as_mut().unwrap();
    let atlas = cs.atlas.clone().context("no map of known subjects for this space")?;
    let current = cs.space.view_for_repo(&model_name).map(|v| v.name.clone());
    let all: Vec<String> = cs.space.views.iter().map(|v| v.name.clone()).collect();
    let names: Vec<String> = match models.as_deref() {
        Some("all") => all.clone(),
        Some(list) => list.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect(),
        None => vec![current.clone().with_context(|| format!("{model_name} is not in the canonical space: pass models=NAME,.. ({})", all.join(", ")))?],
    };
    for n in &names {
        ensure!(all.contains(n), "no model {n:?} in the space: one of {}", all.join(", "));
    }
    let rels = atlas.relations();
    // The relations to try: one, every one (auto), or none (the text alone).
    let tries: Vec<Option<(String, String)>> = match rel.as_deref() {
        Some("auto") => rels.iter().cloned().map(Some).collect(),
        Some(r) => vec![Some(rels.iter().find(|(n, _)| n == r).cloned().with_context(|| format!("no relation {r:?} (:canon facts lists them)"))?)],
        None => vec![None],
    };
    // Each model's key for the text in each prompt tried, and its point in the space.
    let mut found: Vec<Vec<(String, Vec<f32>, nalgebra::DVector<f64>)>> = vec![Vec::new(); tries.len()];
    for n in &names {
        let v = cs.space.view(n).unwrap().clone();
        let probe = if Some(n) == current.as_ref() { None } else { Some(canon_probe(cs, s, n)?) };
        for (t, tr) in tries.iter().enumerate() {
            let pre = atlas::prefix(tr.as_ref().map(|x| x.1.as_str()), text);
            let k = match &probe {
                None => atlas::key(s.model(), &c.tok, &pre, v.block)?,
                Some((model, tok)) => atlas::key(model, tok, &pre, v.block)?,
            };
            let p = v.to_canonical(&k);
            found[t].push((n.clone(), k, p));
        }
    }
    // Auto: the relation whose nearest known subject is closest, averaged over models.
    let best = (0..tries.len())
        .max_by(|&a, &b| {
            let fit = |t: usize| {
                let r = tries[t].as_ref().map(|x| x.0.as_str());
                found[t].iter().map(|(_, _, p)| atlas.nearest(p, 1, r).first().map_or(0.0, |x| x.1)).sum::<f64>()
            };
            fit(a).total_cmp(&fit(b))
        })
        .unwrap_or(0);
    let auto = rel.as_deref() == Some("auto");
    let rel = tries[best].as_ref().map(|x| x.0.clone());
    let template = tries[best].as_ref().map(|x| x.1.clone());
    let pre = atlas::prefix(template.as_deref(), text);
    let pts = std::mem::take(&mut found[best]);
    let near = |p: &nalgebra::DVector<f64>, r: Option<&str>, k: usize| -> Vec<Value> {
        atlas.nearest(p, k, r).into_iter().map(|(j, cos)| {
            let e = &atlas.entries[j];
            json!({"relation": e.relation, "subject": e.subject, "answer": e.answers[0], "cos": (cos * 1000.0).round() / 1000.0, "i": j})
        }).collect()
    };
    let label = |v: &Value| format!("{} ({}) {:.2}", v["subject"].as_str().unwrap_or(""), v["relation"].as_str().unwrap_or("").replace('_', " "), v["cos"].as_f64().unwrap_or(0.0));
    outln!(
        "{:?} {}{}",
        text,
        match &template { Some(t) => format!("in {:?}", t.replace("{}", text)), None => "on its own".into() },
        if auto { " (auto: the relation whose prompt fits it best)" } else { "" }
    );
    let mut points = Vec::new();
    for (n, _, p) in &pts {
        let xyz = atlas.project(p);
        let nn = near(p, None, 6);
        let nr = rel.as_deref().map(|r| near(p, Some(r), 4));
        outln!("  {n:<8} nearest: {}", nn.iter().take(4).map(label).collect::<Vec<_>>().join(" · "));
        if let Some(nr) = &nr {
            outln!("  {:<8} in {}: {}", "", rel.as_deref().unwrap_or_default().replace('_', " "), nr.iter().take(3).map(label).collect::<Vec<_>>().join(" · "));
        }
        points.push(json!({"model": n, "xyz": xyz.map(|x| (x * 1000.0).round() / 1000.0), "nearest": nn, "in_relation": nr, "cluster": explore::cluster_tag(cs, p)}));
    }
    if !pts.is_empty() {
        cs.explore.last_input = Some(pts.iter().fold(nalgebra::DVector::zeros(cs.space.dim), |a, p| a + &p.2) / pts.len() as f64);
    }
    // Do the models agree? Cosine between their points, about the map's centre.
    let mut pairs = Vec::new();
    for i in 0..pts.len() {
        for j in i + 1..pts.len() {
            let (a, b) = (&pts[i].2 - &atlas.centre, &pts[j].2 - &atlas.centre);
            let cos = a.dot(&b) / (a.norm() * b.norm()).max(1e-30);
            pairs.push(json!({"a": pts[i].0, "b": pts[j].0, "cos": (cos * 1000.0).round() / 1000.0}));
        }
    }
    if !pairs.is_empty() {
        outln!("  agreement (cosine between models' points; on held-out known subjects the median is {:.2} for the same subject, {:.2} for another of its relation): {}", atlas.agree_same, atlas.agree_other, pairs.iter().map(|p| format!("{}–{} {:.2}", p["a"].as_str().unwrap(), p["b"].as_str().unwrap(), p["cos"].as_f64().unwrap())).collect::<Vec<_>>().join(" · "));
    }

    // With a relation: this model answers its prompt for another subject with each key
    // swapped in, scored on the nearest known subject's answer.
    let mut ask = Value::Null;
    if let (Some(r), Some(cur)) = (&rel, &current) {
        let vb = cs.space.view(cur).unwrap().clone();
        let mean = pts.iter().fold(nalgebra::DVector::zeros(cs.space.dim), |a, p| a + &p.2) / pts.len() as f64;
        let yi = atlas.nearest(&mean, 1, Some(r)).first().map(|x| x.0).context("no subjects in this relation")?;
        let y = atlas.entries[yi].fact();
        let x = (0..cs.facts.len())
            .filter(|&i| cs.facts[i].relation == *r && cs.facts[i].differs(&y))
            .find(|&i| crate::align::encode(&c.tok, &cs.facts[i]).ok().flatten().is_some())
            .map(|i| cs.facts[i].clone())
            .context("no other subject of this relation to put the key into")?;
        let mut keys: Vec<(String, Option<Vec<f32>>)> = vec![("no swap".into(), None)];
        for (n, k, p) in &pts {
            let key = if n == cur { k.clone() } else { vb.from_canonical(p) };
            keys.push((if n == cur { format!("{n}'s key (this model)") } else { format!("{n}'s key, via the space") }, Some(key)));
        }
        let model = s.model().clone();
        let rows = canonical::trials(&model, &c.tok, &s.eos, &x, &y, vb.block, keys, 8)?;
        outln!("  {cur} on {:?} with the key swapped in · p({}) is the nearest subject's ({}) answer, p({}) the prompt's", x.prompt, y.answers[0], y.subject, x.answers[0]);
        for r in &rows {
            outln!("    {:<30} p({}) {:>5.1}%  p({}) {:>5.1}%  {:?}", r.label, y.answers[0], 100.0 * r.p_key, x.answers[0], 100.0 * r.p_prompt, r.text);
        }
        ask = json!({"recipient": cur, "prompt": x.prompt, "prompt_subject": x.subject, "prompt_answer": x.answers[0],
            "near_subject": y.subject, "near_answer": y.answers[0], "rows": rows});
    }
    let v = json!({"t": "canon_embed", "text": text, "relation": rel, "auto": auto, "prompt": pre, "points": points, "pairs": pairs, "ask": ask,
        "baseline": {"same": atlas.agree_same, "other": atlas.agree_other}});
    cs.inputs.push(v.clone());
    if cs.inputs.len() > 8 {
        cs.inputs.remove(0);
    }
    emit(|| v);
    Ok(())
}

/// `:canon picture [rel=RELATION] PATH`: a picture into the space through CLIP.
fn canon_picture(s: &mut Session, c: &mut Ctx, args: &str) -> Result<()> {
    let mut rest = args.trim();
    let mut rel: Option<String> = None;
    if let (w, r) = word(rest)
        && let Some(v) = w.strip_prefix("rel=")
    {
        rel = (!v.is_empty() && v != "auto").then(|| v.to_string());
        rest = r.trim();
    }
    ensure!(!rest.is_empty(), ":canon picture [rel=RELATION] PATH");
    let path = rest.to_string();
    let bytes = c.read_file(&path)?;
    let model_name = c.model_name.clone();
    let cs = c.canon.as_mut().unwrap();
    let atlas = cs.atlas.clone().context("no map of known subjects for this space")?;
    if cs.clip.is_none() {
        #[cfg(target_arch = "wasm32")]
        bail!("CLIP is not loaded yet: the page fetches it for the first picture");
        #[cfg(not(target_arch = "wasm32"))]
        {
            let pm = crate::vision::PictureMap::load(&cs.dir)
                .with_context(|| format!("no picture map in {} (examples/canonical_pictures.rs fits it)", cs.dir.display()))?;
            outln!("loading CLIP's image tower ({}) for pictures", crate::vision::CLIP_REPO);
            cs.clip = Some((crate::vision::ClipVision::open(s.model().device())?, pm));
        }
    }
    let (clip, pm) = cs.clip.as_ref().unwrap();
    let e = clip.image(&bytes)?;
    let p = pm.picture_point(&e);
    let xyz = atlas.project(&p);
    let nn: Vec<Value> = atlas
        .nearest(&p, 6, None)
        .into_iter()
        .map(|(j, cos)| {
            let e = &atlas.entries[j];
            json!({"relation": e.relation, "subject": e.subject, "answer": e.answers[0], "cos": (cos * 1000.0).round() / 1000.0, "i": j})
        })
        .collect();
    let name = path.rsplit(['/', '\\']).next().unwrap_or("").to_string();
    outln!("{name} through CLIP: nearest {}", nn.iter().take(5).map(|v| format!("{} ({}) {:.2}", v["subject"].as_str().unwrap_or(""), v["relation"].as_str().unwrap_or("").replace('_', " "), v["cos"].as_f64().unwrap_or(0.0))).collect::<Vec<_>>().join(" · "));
    let rel = rel.or_else(|| nn.first().and_then(|v| v["relation"].as_str()).map(String::from));

    // This model answers the relation's prompt for another subject with the picture's key.
    let mut ask = Value::Null;
    if let (Some(r), Some(vb)) = (&rel, cs.space.view_for_repo(&model_name).cloned()) {
        let yi = atlas.nearest(&p, 1, Some(r)).first().map(|x| x.0).context("no subjects in this relation")?;
        let y = atlas.entries[yi].fact();
        let x = (0..cs.facts.len())
            .filter(|&i| cs.facts[i].relation == *r && cs.facts[i].differs(&y))
            .find(|&i| crate::align::encode(&c.tok, &cs.facts[i]).ok().flatten().is_some())
            .map(|i| cs.facts[i].clone())
            .context("no other subject of this relation to put the key into")?;
        let model = s.model().clone();
        let keys = vec![("no swap".to_string(), None), ("the picture's key, via the space".to_string(), Some(vb.from_canonical(&p)))];
        let rows = canonical::trials(&model, &c.tok, &s.eos, &x, &y, vb.block, keys, 8)?;
        outln!("  {} on {:?} with the picture's key swapped in · p({}) is the nearest subject's ({}) answer", vb.name, x.prompt, y.answers[0], y.subject);
        for r in &rows {
            outln!("    {:<34} p({}) {:>5.1}%  p({}) {:>5.1}%  {:?}", r.label, y.answers[0], 100.0 * r.p_key, x.answers[0], 100.0 * r.p_prompt, r.text);
        }
        ask = json!({"recipient": vb.name, "prompt": x.prompt, "prompt_subject": x.subject, "prompt_answer": x.answers[0],
            "near_subject": y.subject, "near_answer": y.answers[0], "rows": rows});
    }
    cs.explore.last_input = Some(p.clone());
    let v = json!({"t": "canon_embed", "kind": "picture", "text": name, "path": path, "relation": rel, "auto": false,
        "prompt": format!("CLIP {}", crate::vision::CLIP_REPO), "points": [{"model": "picture", "xyz": xyz.map(|x| (x * 1000.0).round() / 1000.0), "nearest": nn, "in_relation": Value::Null, "cluster": explore::cluster_tag(cs, &p)}],
        "pairs": [], "ask": ask, "baseline": {"same": atlas.agree_same, "other": atlas.agree_other}});
    cs.inputs.push(v.clone());
    if cs.inputs.len() > 8 {
        cs.inputs.remove(0);
    }
    emit(|| v);
    Ok(())
}

