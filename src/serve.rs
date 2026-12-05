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

use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::mpsc::{self, Sender};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use model_exper::Session;
use model_exper::repl::{self, Ctx, emit, exec, next_compare, state};
use serde_json::{Value, json};

/// Route the REPL's events to one request's stream, stamped with the time since the
/// server started and appended to the telemetry log.
fn route(tx: Sender<Value>, log: &File, t0: Instant) {
    let mut log = log.try_clone().ok();
    repl::set_sink(Some(Box::new(move |mut ev: Value| {
        ev["ms"] = json!(t0.elapsed().as_secs_f64() * 1e3);
        if let Some(f) = log.as_mut() {
            let _ = writeln!(f, "{ev}");
        }
        let _ = tx.send(ev);
    })));
}

const PAGE: &str = include_str!("../web/index.html");
/// Scripts the page can play, in this order.
const DEMOS: &[&str] = &[
    "data/demos/surgery.repl",
    "data/demos/live_rules.repl",
    "data/demos/feelings.repl",
    "data/demos/censorship.repl",
    "data/demos/canonical_keys.repl",
    "data/persona/demo.repl",
    "data/demos/build_directions.repl",
];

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
                route(tx, &log, t0);
                match next_compare(s, c, steps, k) {
                    Ok(v) => emit(|| v),
                    Err(e) => emit(|| json!({"t": "error", "text": format!("{e:#}")})),
                };
                repl::set_sink(None);
                continue;
            }
        };
        route(tx, &log, t0);
        if let Some(line) = line {
            repl::clear_stop();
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
        repl::set_sink(None);
    }
    Ok(())
}

fn respond(stream: &mut TcpStream, status: &str, kind: &str, body: &[u8]) -> Result<()> {
    write!(stream, "HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n", body.len())?;
    stream.write_all(body)?;
    Ok(stream.flush()?)
}

/// A picture from the page, saved under out/uploads/ for `:canon picture`. Only JPEG,
/// PNG and WebP, by their first bytes; the name is the time it arrived.
fn save_upload(bytes: &[u8], name: &str) -> Result<String> {
    let ext = if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        "jpg"
    } else if bytes.starts_with(b"\x89PNG") {
        "png"
    } else if bytes.len() > 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        "webp"
    } else {
        bail!("not a JPEG, PNG or WebP picture");
    };
    // Its own folder, under the name it came with (letters, digits, '-', '_' only).
    let stem = name.rsplit_once('.').map_or(name, |(s, _)| s);
    let stem: String = stem.chars().map(|c| if c.is_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).take(60).collect();
    let stem = if stem.trim_matches('_').is_empty() { "picture".to_string() } else { stem };
    let ms = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_millis();
    let dir = format!("out/uploads/{ms}");
    std::fs::create_dir_all(&dir)?;
    let p = format!("{dir}/{stem}.{ext}");
    std::fs::write(&p, bytes)?;
    Ok(p)
}

/// `name`'s value in a URL's query string, percent-decoded.
fn query_param(path: &str, name: &str) -> Option<String> {
    let q = path.split_once('?')?.1;
    let v = q.split('&').find_map(|kv| kv.strip_prefix(name)?.strip_prefix('='))?;
    let (b, mut out, mut i) = (v.as_bytes(), Vec::new(), 0);
    while i < b.len() {
        match b[i] {
            b'%' if i + 2 < b.len() => {
                match u8::from_str_radix(std::str::from_utf8(&b[i + 1..i + 3]).ok()?, 16) {
                    Ok(x) => out.push(x),
                    Err(_) => return None,
                }
                i += 3;
            }
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            c => {
                out.push(c);
                i += 1;
            }
        }
    }
    String::from_utf8(out).ok()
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
    let upload = method == "POST" && path.split('?').next() == Some("/api/upload");
    if len > if upload { 16 << 20 } else { 1 << 20 } {
        bail!("request too large");
    }
    let mut bytes = vec![0u8; len];
    reader.read_exact(&mut bytes)?;
    if upload {
        return match save_upload(&bytes, &query_param(path, "name").unwrap_or_default()) {
            Ok(p) => respond(&mut stream, "200 OK", "application/json", json!({"path": p}).to_string().as_bytes()),
            Err(e) => respond(&mut stream, "400 Bad Request", "application/json", json!({"error": format!("{e:#}")}).to_string().as_bytes()),
        };
    }
    let body = String::from_utf8(bytes)?;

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
            repl::request_stop();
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
                    repl::request_stop();
                }
            }
            Ok(())
        }
        _ => respond(&mut stream, "404 Not Found", "text/plain", b"not found"),
    }
}
