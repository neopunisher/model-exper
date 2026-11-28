//! `--serve`: a web playground over the REPL.
//!
//! One thread owns the model and runs REPL lines one at a time, exactly as typed
//! at the prompt. While a line runs, everything it prints and a telemetry event
//! per generated token go to the browser as server-sent events, and after it a
//! `state` event describes the whole context: every slot, the steers, and each
//! slot's place in persona space. Every event is also appended to
//! `out/telemetry/<unix time>.jsonl`.
//!
//! The HTTP server is a few lines on `std::net` so each event can be flushed the
//! moment it exists. It runs REPL commands, which can read and write files, so it
//! binds to 127.0.0.1 unless told otherwise.

use std::cell::RefCell;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Sender};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use candle_core::{D, DType, Device};
use model_exper::persona;
use model_exper::{Origin, Session, Site};
use serde_json::{Value, json};

use super::{Ctx, exec, steer_lines};

const PAGE: &str = include_str!("../web/index.html");
/// Scripts the page can play, in this order.
const DEMOS: &[&str] = &[
    "data/demos/surgery.repl",
    "data/demos/live_rules.repl",
    "data/demos/feelings.repl",
    "data/demos/censorship.repl",
    "data/persona/demo.repl",
    "data/demos/build_directions.repl",
];

static STOP: AtomicBool = AtomicBool::new(false);

struct Sink {
    tx: Sender<Value>,
    log: Option<File>,
    t0: Instant,
}

thread_local! {
    static SINK: RefCell<Option<Sink>> = const { RefCell::new(None) };
}

/// Send an event to the page that started the running command (and the telemetry
/// log). False when no page is listening, i.e. at the terminal prompt.
fn emit(make: impl FnOnce() -> Value) -> bool {
    SINK.with(|s| {
        let mut s = s.borrow_mut();
        let Some(sink) = s.as_mut() else { return false };
        let mut ev = make();
        ev["ms"] = json!(sink.t0.elapsed().as_secs_f64() * 1e3);
        if let Some(f) = sink.log.as_mut() {
            let _ = writeln!(f, "{ev}");
        }
        let _ = sink.tx.send(ev);
        true
    })
}

/// Where `out!` / `outln!` go.
pub fn emit_text(text: String) {
    if !emit(|| json!({"t": "out", "text": &text})) {
        print!("{text}");
        let _ = std::io::stdout().flush();
    }
}

/// True once after the page pressed stop; `:gen` checks it after every token.
pub fn take_stop() -> bool {
    STOP.swap(false, Ordering::SeqCst)
}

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
pub fn on_token(s: &Session, c: &Ctx, i: usize, piece: &str) -> Result<()> {
    let mut live = Value::Null;
    if let Some((_, sp)) = &c.persona {
        if let Some(h) = s.last_residuals().get(sp.layer) {
            let co = sp.coords(h)?;
            let pc: Vec<f32> = co.iter().zip(&sp.std).take(3).map(|(x, sd)| x / sd).collect();
            live = json!({"pc": pc, "axis": sp.axis_projection(h)?});
        }
    }
    emit(|| json!({"t": "token", "i": i, "piece": piece, "live": live, "slots": s.len()}));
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

fn state(s: &Session, c: &Ctx) -> Result<Value> {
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
        "assets": super::assets_dir(&c.model_name).display().to_string(),
        "models": super::cached_models(),
        "catalog": super::model_catalog(),
        "persona": persona_map(c)?,
        "steers": steer_lines(s),
        "rules": c.rules.iter().map(|r| r.cmd.clone()).collect::<Vec<_>>(),
        "snaps": snaps,
        "next_pos": s.cache().next_pos(),
        "kv_mb": s.cache().memory_bytes() as f64 / 1e6,
        "thinking": c.tok.thinking,
        "can_think": matches!(c.tok.template, model_exper::tokens::Template::ChatMl { think: true }),
        "sampler": {"temp": s.sampler.temperature, "top_p": s.sampler.top_p, "top_k": s.sampler.top_k},
        "model": c.model_name,
    }))
}

enum Job {
    /// Run a REPL line, streaming its events.
    Line(String, Sender<Value>),
    /// Just report the state.
    State(Sender<Value>),
    /// The next-token look-ahead (steps, k), as running / unsteered / before the edit.
    Next(usize, usize, Sender<Value>),
}

pub fn run(s: &mut Session, c: &mut Ctx, addr: &str) -> Result<()> {
    let listener = TcpListener::bind(addr).with_context(|| format!("can't listen on {addr}"))?;
    std::fs::create_dir_all("out/telemetry")?;
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let log_path = format!("out/telemetry/{stamp}.jsonl");
    let log = File::create(&log_path)?;
    eprintln!("playground: http://{addr}  (telemetry: {log_path})");

    let (jobs, inbox) = mpsc::channel::<Job>();
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let jobs = jobs.clone();
            std::thread::spawn(move || {
                if let Err(e) = handle(stream, jobs) {
                    eprintln!("http: {e:#}");
                }
            });
        }
    });

    let t0 = Instant::now();
    for job in inbox {
        let (tx, line) = match job {
            Job::Line(l, tx) => (tx, Some(l)),
            Job::State(tx) => (tx, None),
            Job::Next(steps, k, tx) => {
                SINK.with(|q| *q.borrow_mut() = Some(Sink { tx, log: log.try_clone().ok(), t0 }));
                match super::next_compare(s, c, steps, k) {
                    Ok(v) => emit(|| v),
                    Err(e) => emit(|| json!({"t": "error", "text": format!("{e:#}")})),
                };
                SINK.with(|q| *q.borrow_mut() = None);
                continue;
            }
        };
        SINK.with(|k| *k.borrow_mut() = Some(Sink { tx, log: log.try_clone().ok(), t0 }));
        if let Some(line) = line {
            STOP.store(false, Ordering::SeqCst);
            let started = Instant::now();
            emit(|| json!({"t": "cmd", "line": &line}));
            // `:quit` returns true; the playground keeps running.
            if let Err(e) = exec(s, c, &line) {
                emit(|| json!({"t": "error", "text": format!("{e:#}")}));
            }
            emit(|| json!({"t": "took", "line": &line, "secs": started.elapsed().as_secs_f64()}));
        }
        match state(s, c) {
            Ok(st) => emit(|| st),
            Err(e) => emit(|| json!({"t": "error", "text": format!("state: {e:#}")})),
        };
        SINK.with(|k| *k.borrow_mut() = None);
    }
    Ok(())
}

fn respond(stream: &mut TcpStream, status: &str, kind: &str, body: &[u8]) -> Result<()> {
    write!(stream, "HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n", body.len())?;
    stream.write_all(body)?;
    Ok(stream.flush()?)
}

fn handle(mut stream: TcpStream, jobs: Sender<Job>) -> Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut first = String::new();
    reader.read_line(&mut first)?;
    let mut parts = first.split_whitespace();
    let (method, path) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""));
    let mut len = 0usize;
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h)? == 0 || h.trim().is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                len = v.trim().parse()?;
            }
        }
    }
    if len > 1 << 20 {
        bail!("request too large");
    }
    let mut body = vec![0u8; len];
    reader.read_exact(&mut body)?;
    let body = String::from_utf8(body)?;

    match (method, path.split('?').next().unwrap_or("")) {
        ("GET", "/" | "/index.html") => respond(&mut stream, "200 OK", "text/html; charset=utf-8", PAGE.as_bytes()),
        ("GET", "/api/demos") => {
            let demos: Vec<Value> = DEMOS
                .iter()
                .filter_map(|p| {
                    let text = std::fs::read_to_string(p).ok()?;
                    let name = Path::new(p).file_stem()?.to_string_lossy().replace('_', " ");
                    let name = if *p == "data/persona/demo.repl" { "persona space".to_string() } else { name };
                    Some(json!({"name": name, "path": p, "lines": text.lines().collect::<Vec<_>>()}))
                })
                .collect();
            respond(&mut stream, "200 OK", "application/json", json!(demos).to_string().as_bytes())
        }
        ("GET", "/api/state") => {
            let (tx, rx) = mpsc::channel();
            jobs.send(Job::State(tx))?;
            let st = rx.iter().find(|e| e["t"] == "state").unwrap_or(json!({"t": "error"}));
            respond(&mut stream, "200 OK", "application/json", st.to_string().as_bytes())
        }
        ("GET", "/api/next") => {
            let q = |key: &str| {
                path.split_once('?')
                    .and_then(|(_, qs)| qs.split('&').find_map(|kv| kv.strip_prefix(key)?.strip_prefix('=')))
                    .and_then(|v| v.parse::<usize>().ok())
            };
            let (steps, k) = (q("steps").unwrap_or(4).clamp(1, 12), q("k").unwrap_or(6).clamp(1, 20));
            let (tx, rx) = mpsc::channel();
            jobs.send(Job::Next(steps, k, tx))?;
            let v = rx.iter().find(|e| e["t"] == "next" || e["t"] == "error").unwrap_or(json!({"t": "error", "text": "no answer"}));
            respond(&mut stream, "200 OK", "application/json", v.to_string().as_bytes())
        }
        ("POST", "/api/stop") => {
            STOP.store(true, Ordering::SeqCst);
            respond(&mut stream, "204 No Content", "text/plain", b"")
        }
        ("POST", "/api/cmd") => {
            let (tx, rx) = mpsc::channel();
            jobs.send(Job::Line(body.trim_end().to_string(), tx))?;
            write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n")?;
            stream.flush()?;
            for ev in rx {
                if write!(stream, "data: {ev}\n\n").and_then(|_| stream.flush()).is_err() {
                    // The page went away: stop generating, let the command finish quietly.
                    STOP.store(true, Ordering::SeqCst);
                }
            }
            Ok(())
        }
        _ => respond(&mut stream, "404 Not Found", "text/plain", b"not found"),
    }
}
