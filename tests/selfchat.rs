//! Swapping the user and assistant labels, checked on tiny random-weight models with
//! small hand-built byte-level BPE tokenizers for each chat template.

use std::collections::HashMap;
use std::str::FromStr;
use std::sync::Arc;

use candle_core::{DType, Device, Tensor};
use candle_nn::{VarBuilder, VarMap};
use model_exper::selfchat::{self, Talk};
use model_exper::tokens::{DS_END, Template};
use model_exper::{Config, Flow, Mode, Model, Sampler, Session, Tok, hooks::LogitBias};
use serde_json::json;
use tokenizers::Tokenizer;

const VOCAB: usize = 160;
const TOL: f32 = 1e-4;

/// Byte-level BPE over printable ASCII, space and newline, with merges that make
/// "user" one token, "assistant" two ("assist" "ant") and "system" two.
fn tokenizer(specials: &[&str]) -> Tok {
    let mut vocab = serde_json::Map::new();
    let mut add = |t: &str| {
        let n = vocab.len();
        vocab.entry(t.to_string()).or_insert(json!(n));
    };
    add("Ġ");
    add("Ċ");
    for b in 33u8..=126 {
        add(&(b as char).to_string());
    }
    let merges = [
        "u s", "e r", "us er", "a s", "as s", "i s", "ass is", "assis t", "a n", "an t", "s y", "sy s", "t e",
        "te m", "Ċ Ċ",
    ];
    for m in merges {
        add(&m.replace(' ', ""));
    }
    let n = vocab.len();
    let added: Vec<_> = specials
        .iter()
        .enumerate()
        .map(|(i, s)| {
            json!({"id": n + i, "content": s, "single_word": false, "lstrip": false, "rstrip": false,
                   "normalized": false, "special": true})
        })
        .collect();
    assert!(n + specials.len() <= VOCAB);
    let j = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
                  "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
                  "vocab": vocab, "merges": merges},
    });
    Tok::new(Tokenizer::from_str(&j.to_string()).unwrap())
}

fn toks() -> Vec<(&'static str, Tok)> {
    vec![
        ("chatml+think", tokenizer(&["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"])),
        ("chatml", tokenizer(&["<|im_start|>", "<|im_end|>", "<|endoftext|>"])),
        ("llama3", tokenizer(&["<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"])),
        ("plain", tokenizer(&["</s>"])),
    ]
}

fn model() -> Arc<Model> {
    let json = format!(
        r#"{{"model_type":"qwen3","hidden_size":64,"intermediate_size":96,"num_hidden_layers":3,
            "num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"vocab_size":{VOCAB},
            "rms_norm_eps":1e-6,"rope_theta":10000.0}}"#
    );
    let cfg: Config = serde_json::from_str(&json).unwrap();
    let vm = VarMap::new();
    let vb = VarBuilder::from_varmap(&vm, DType::F32, &Device::Cpu);
    Arc::new(Model::new(&cfg, vb).unwrap())
}

fn session(m: &Arc<Model>, tok: &Tok) -> Session {
    let mut s = Session::new(m.clone());
    s.sampler = Sampler::greedy();
    s.eos = tok.eos.clone();
    s
}

fn fresh(m: &Arc<Model>, tok: &Tok, ids: &[u32]) -> Session {
    let mut s = session(m, tok);
    s.feed(ids).unwrap();
    s
}

fn logits(s: &mut Session) -> Vec<f32> {
    s.next_logits().unwrap().to_vec()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn flat(t: &Tensor) -> Vec<f32> {
    t.flatten_all().unwrap().to_vec1().unwrap()
}

/// A finished chat as the template renders it. `think`: give assistant turns the
/// empty think block, as `Tok::turn` does when opening a reply.
fn render(tok: &Tok, turns: &[(&str, &str)], think: bool) -> String {
    let mut s = String::new();
    for (role, msg) in turns {
        let block = if think && *role == "assistant" { "<think>\n\n</think>\n\n" } else { "" };
        s += &match tok.template {
            Template::ChatMl { .. } => format!("<|im_start|>{role}\n{block}{msg}<|im_end|>\n"),
            Template::Llama3 => format!("<|start_header_id|>{role}<|end_header_id|>\n\n{msg}<|eot_id|>"),
            Template::DeepSeek => match *role {
                "system" => msg.to_string(),
                "user" => format!("<｜User｜>{msg}"),
                _ => format!("<｜Assistant｜>{block}{msg}<｜end▁of▁sentence｜>"),
            },
            Template::Plain => format!("{role}: {msg}\n"),
        };
    }
    s
}

fn swapped(turns: &[(&'static str, &'static str)]) -> Vec<(&'static str, &'static str)> {
    turns
        .iter()
        .map(|&(r, m)| (match r { "user" => "assistant", "assistant" => "user", o => o }, m))
        .collect()
}

const CHAT: [(&str, &str); 5] = [
    ("system", "Be kind to the user: you are an assistant."),
    ("user", "Hi! Who are you?"),
    ("assistant", "I am a helper. And you?"),
    ("user", "user: just a user"),
    ("assistant", "Nice to meet you."),
];

fn think_of(tok: &Tok) -> bool {
    tok.template == Template::ChatMl { think: true }
}

#[test]
fn templates_are_detected_and_labels_differ_in_length() {
    let want = [
        Template::ChatMl { think: true },
        Template::ChatMl { think: false },
        Template::Llama3,
        Template::Plain,
    ];
    for ((name, tok), t) in toks().iter().zip(want) {
        assert_eq!(tok.template, t, "{name}");
        assert_eq!(tok.encode("user", false).unwrap().len(), 1);
        assert_eq!(tok.encode("assistant", false).unwrap().len(), 2);
        let ids = tok.encode(&render(tok, &CHAT, false), false).unwrap();
        let roles: Vec<String> = selfchat::labels(tok, &ids).unwrap().into_iter().map(|l| l.role).collect();
        assert_eq!(roles, ["system", "user", "assistant", "user", "assistant"], "{name}");
    }
}

#[test]
fn exact_swap_equals_a_fresh_run_over_the_swapped_text() {
    let m = model();
    for (name, tok) in toks() {
        let think = think_of(&tok);
        let ids = tok.encode(&render(&tok, &CHAT, think), false).unwrap();
        let want = tok.encode(&render(&tok, &swapped(&CHAT), false), false).unwrap();
        let mut s = fresh(&m, &tok, &ids);
        let n = selfchat::swap_roles(&mut s, &tok, Mode::Exact).unwrap();
        assert_eq!(n, 4, "{name}: swap count");
        assert_eq!(s.tokens(), want, "{name}: tokens\n{}", tok.decode(&s.tokens()).unwrap());
        let pos: Vec<i64> = s.cache().slots().iter().map(|x| x.pos).collect();
        assert_eq!(pos, (0..want.len() as i64).collect::<Vec<_>>(), "{name}: positions");
        let d = max_diff(&logits(&mut s), &logits(&mut fresh(&m, &tok, &want)));
        assert!(d < TOL, "{name}: logits differ by {d}");
    }
}

#[test]
fn spliced_swap_has_the_right_tokens_and_layer0_kv_but_stale_messages() {
    let m = model();
    for (name, tok) in toks() {
        let think = think_of(&tok);
        let ids = tok.encode(&render(&tok, &CHAT, think), false).unwrap();
        let want = tok.encode(&render(&tok, &swapped(&CHAT), false), false).unwrap();
        let mut s = fresh(&m, &tok, &ids);
        assert_eq!(selfchat::swap_roles(&mut s, &tok, Mode::Splice).unwrap(), 4, "{name}");
        assert_eq!(s.tokens(), want, "{name}");
        let mut f = fresh(&m, &tok, &want);
        let (k, v) = s.cache().layer(0).unwrap();
        let (fk, fv) = f.cache().layer(0).unwrap();
        assert!(max_diff(&flat(k), &flat(fk)) < TOL, "{name}: layer 0 keys");
        assert!(max_diff(&flat(v), &flat(fv)) < TOL, "{name}: layer 0 values");
        assert!(max_diff(&logits(&mut s), &logits(&mut f)) > 1e-4, "{name}: splice looked exact");
    }
}

#[test]
fn double_swap_restores_the_original_tokens() {
    let m = model();
    for (name, tok) in toks() {
        // Labels only: an exact round trip, think blocks and all.
        let ids = tok.encode(&render(&tok, &CHAT, think_of(&tok)), false).unwrap();
        for mode in [Mode::Splice, Mode::Exact] {
            let mut s = fresh(&m, &tok, &ids);
            let before = logits(&mut s);
            assert_eq!(selfchat::swap_labels(&mut s, &tok, mode).unwrap(), 4);
            assert_ne!(s.tokens(), ids);
            assert_eq!(selfchat::swap_labels(&mut s, &tok, mode).unwrap(), 4);
            assert_eq!(s.tokens(), ids, "{name} {mode:?}");
            if mode == Mode::Exact {
                assert!(max_diff(&before, &logits(&mut s)) < TOL, "{name}: exact round trip");
            }
        }
        // swap_roles round-trips a history without think blocks.
        let plain_ids = tok.encode(&render(&tok, &CHAT, false), false).unwrap();
        let mut s = fresh(&m, &tok, &plain_ids);
        selfchat::swap_roles(&mut s, &tok, Mode::Exact).unwrap();
        selfchat::swap_roles(&mut s, &tok, Mode::Exact).unwrap();
        assert_eq!(s.tokens(), plain_ids, "{name}: swap_roles twice");
    }
}

#[test]
fn system_turns_are_untouched() {
    let m = model();
    for (name, tok) in toks() {
        let ids = tok.encode(&render(&tok, &CHAT, think_of(&tok)), false).unwrap();
        let sys = tok.encode(&render(&tok, &CHAT[..1], false), false).unwrap();
        for mode in [Mode::Splice, Mode::Exact] {
            let mut s = fresh(&m, &tok, &ids);
            let k0 = flat(&s.cache().layer(2).unwrap().0.narrow(2, 0, sys.len()).unwrap());
            selfchat::swap_roles(&mut s, &tok, mode).unwrap();
            assert_eq!(&s.tokens()[..sys.len()], &sys[..], "{name} {mode:?}");
            let k1 = flat(&s.cache().layer(2).unwrap().0.narrow(2, 0, sys.len()).unwrap());
            assert!(max_diff(&k0, &k1) == 0.0, "{name} {mode:?}: system KV changed");
            let l = selfchat::labels(&tok, &s.tokens()).unwrap();
            assert_eq!(l[0].role, "system");
        }
        // A context with no user/assistant turns swaps nothing.
        let mut s = fresh(&m, &tok, &sys);
        assert_eq!(selfchat::swap_roles(&mut s, &tok, Mode::Exact).unwrap(), 0);
        assert_eq!(s.tokens(), sys);
    }
}

#[test]
fn turns_built_with_tok_turn_swap_too() {
    // Contexts the REPL builds: Tok::turn plus an open (unfinished) reply.
    let m = model();
    for (name, tok) in toks() {
        let mut ids = tok.encode(&tok.turn("system", "Be brief.", &[], false).unwrap(), false).unwrap();
        ids.extend(tok.encode(&tok.turn("user", "Hello there", &ids, true).unwrap(), false).unwrap());
        ids.extend(tok.encode(" General", false).unwrap());
        let mut s = fresh(&m, &tok, &ids);
        assert_eq!(selfchat::swap_roles(&mut s, &tok, Mode::Exact).unwrap(), 2, "{name}");
        let roles: Vec<String> = selfchat::labels(&tok, &s.tokens()).unwrap().into_iter().map(|l| l.role).collect();
        assert_eq!(roles, ["system", "assistant", "user"], "{name}");
        let text = tok.decode(&s.tokens()).unwrap();
        assert!(!text.contains("<think>"), "{name}: think block left in a user turn: {text:?}");
        assert!(text.ends_with(" General"), "{name}: {text:?}");
        let d = max_diff(&logits(&mut s), &logits(&mut fresh(&m, &tok, &s.tokens())));
        assert!(d < TOL, "{name}");
    }
}

#[test]
fn self_talk_alternates_turns_and_streams_tokens() {
    let m = model();
    for (name, tok) in toks() {
        let mut ids = tok.encode(&tok.turn("system", "Talk.", &[], false).unwrap(), false).unwrap();
        ids.extend(tok.encode(&tok.turn("user", "Hi", &ids, true).unwrap(), false).unwrap());
        for mode in [Mode::Splice, Mode::Exact] {
            let mut s = fresh(&m, &tok, &ids);
            // Random weights: keep the model off the chat tokens, except end-of-turn.
            let ban: HashMap<u32, f32> = (0..VOCAB as u32)
                .filter(|&t| t as usize >= 111 && !tok.eos.contains(&t) || tok.raw(t) == "Ċ" || tok.raw(t) == "ĊĊ")
                .map(|t| (t, f32::NEG_INFINITY))
                .collect();
            s.hooks.push(Box::new(LogitBias(ban)));
            let mut events = Vec::new();
            let stops = selfchat::self_talk(&mut s, &tok, 3, 5, mode, |_, ev| {
                events.push(match ev {
                    Talk::Turn { turn, swapped } => format!("turn {turn} swapped {swapped}"),
                    Talk::Token { turn, .. } => format!("token {turn}"),
                });
                Ok(Flow::Continue)
            })
            .unwrap();
            assert_eq!(stops.len(), 3, "{name}");
            let turns: Vec<&String> = events.iter().filter(|e| e.starts_with("turn")).collect();
            // The first reply answers the user; later ones swap system-less labels.
            assert_eq!(turns[0], "turn 0 swapped 0", "{name}");
            assert_eq!(turns[1], "turn 1 swapped 2", "{name}");
            assert_eq!(turns[2], "turn 2 swapped 3", "{name}");
            let roles: Vec<String> = selfchat::labels(&tok, &s.tokens()).unwrap().into_iter().map(|l| l.role).collect();
            assert_eq!(roles, ["system", "user", "assistant", "user", "assistant"], "{name} {mode:?}");
            if mode == Mode::Exact {
                // Generation after an exact swap is a normal run: the cache is still exact.
                let d = max_diff(&logits(&mut s), &logits(&mut fresh(&m, &tok, &s.tokens())));
                assert!(d < TOL, "{name}: exact self-talk drifted by {d}");
            }
        }
    }
}

#[test]
fn deepseek_template_turns_labels_and_swaps() {
    let tok = tokenizer(&["<｜begin▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>", DS_END, "<think>", "</think>"]);
    assert_eq!(tok.template, Template::DeepSeek);
    assert!(tok.thinking && tok.can_think(), "R1 distills think by default");
    assert!(tok.eos.contains(&tok.id(DS_END).unwrap()));
    // BOS opens a fresh context (this tokenizer does not add one when encoding).
    assert_eq!(tok.chat("Hi!", None).unwrap(), "<｜begin▁of▁sentence｜><｜User｜>Hi!<｜Assistant｜><think>\n");

    // A reply is closed before the next user turn; a closed reply or a user turn is not.
    let replied = tok.encode("<｜User｜>Hi!<｜Assistant｜>Yes.", false).unwrap();
    assert_eq!(tok.turn("user", "Ok", &replied, true).unwrap(), format!("{DS_END}<｜User｜>Ok<｜Assistant｜><think>\n"));
    let closed = tok.encode(&format!("<｜User｜>Hi!<｜Assistant｜>Yes.{DS_END}"), false).unwrap();
    assert_eq!(tok.turn("user", "Ok", &closed, false).unwrap(), "<｜User｜>Ok");
    let asked = tok.encode("<｜User｜>Hi!", false).unwrap();
    assert_eq!(tok.turn("user", "Ok", &asked, false).unwrap(), "<｜User｜>Ok");
    assert_eq!(selfchat::reply_header(&tok, &replied).unwrap(), format!("{DS_END}<｜Assistant｜><think>\n"));

    // Labels, and swapping them twice is the identity.
    let text = format!("<｜User｜>Hi! Who are you?<｜Assistant｜>I am a helper.{DS_END}<｜User｜>And you?");
    let ids = tok.encode(&text, false).unwrap();
    let roles: Vec<String> = selfchat::labels(&tok, &ids).unwrap().into_iter().map(|l| l.role).collect();
    assert_eq!(roles, ["User", "Assistant", "User"]);
    let m = model();
    let mut s = fresh(&m, &tok, &ids);
    assert_eq!(selfchat::swap_labels(&mut s, &tok, Mode::Exact).unwrap(), 3);
    assert_eq!(
        tok.decode(&s.tokens()).unwrap(),
        format!("<｜Assistant｜>Hi! Who are you?<｜User｜>I am a helper.{DS_END}<｜Assistant｜>And you?")
    );
    selfchat::swap_labels(&mut s, &tok, Mode::Exact).unwrap();
    assert_eq!(s.tokens(), ids);
    let mut f = fresh(&m, &tok, &ids);
    assert!(max_diff(&logits(&mut s), &logits(&mut f)) < TOL);
}
