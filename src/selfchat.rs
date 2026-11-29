//! Let the model talk to itself: swap every `user` and `assistant` label already in
//! the context, so its own last reply becomes the other speaker's message, then let
//! it answer.
//!
//! The swap is a context edit like any other ([`Session::replace_tokens`]), so it
//! takes a [`Mode`]: `Exact` leaves the cache equal to a fresh run over the swapped
//! text; `Splice` rewrites only the label slots and leaves every message's KV as it
//! was computed under the old labels (the model's memory of who said what is then a
//! mix of both, which is an experiment of its own).
//!
//! Only `user` and `assistant` labels change; `system` turns (and any other role)
//! are left alone. "user" and "assistant" usually tokenize to different lengths,
//! so later slots move to follow, as with any replace.
//!
//! **Think blocks (Qwen3).** [`swap_roles`] strips the `<think>...</think>` block at
//! the start of every turn that becomes a user turn (the other speaker never sees the
//! model's thinking), and adds none to the old user turns that become assistant
//! turns. That is what Qwen3's own chat template renders for a history: only the
//! assistant turn being generated carries a think block, and [`self_talk`] opens each
//! new assistant turn with the empty one that [`Tok::turn`] uses when thinking is off.
//! [`swap_labels`] changes the labels and nothing else, so it is its own inverse.

use std::ops::Range;

use anyhow::{Result, bail};

use crate::session::{Flow, Mode, Session, Step, Stop};
use crate::tokens::{Template, Tok};

/// A chat header found in the context.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Label {
    /// The role name as written (`user`, `assistant`, `system`, ...).
    pub role: String,
    /// Tokens holding the role name (may include neighbouring text if a token
    /// straddles it).
    pub tokens: Range<usize>,
    /// Byte range of the role name in the decoded context.
    pub bytes: Range<usize>,
    /// Byte offset where the turn's message starts (after the header).
    pub body: usize,
}

/// The decoded context with the byte offset of every token.
struct Text {
    text: String,
    starts: Vec<usize>,
}

impl Text {
    fn new(tok: &Tok, ids: &[u32]) -> Result<Self> {
        let mut text = String::new();
        let mut starts = Vec::with_capacity(ids.len());
        for p in tok.pieces(ids)? {
            starts.push(text.len());
            text.push_str(&p);
        }
        Ok(Self { text, starts })
    }

    /// Tokens covering bytes `b..e`.
    fn tokens(&self, b: usize, e: usize) -> Range<usize> {
        let first = self.starts.partition_point(|&s| s <= b).saturating_sub(1);
        let end = self.starts.partition_point(|&s| s < e).max(first + 1);
        first..end
    }

    fn start_of(&self, i: usize) -> usize {
        self.starts.get(i).copied().unwrap_or(self.text.len())
    }
}

fn headers(tok: &Tok, t: &Text) -> Vec<Label> {
    let s = t.text.as_str();
    let mut out = Vec::new();
    let mut push = |b: usize, e: usize, body: usize| {
        out.push(Label { role: s[b..e].to_string(), tokens: t.tokens(b, e), bytes: b..e, body });
    };
    match tok.template {
        Template::ChatMl { .. } => {
            const OPEN: &str = "<|im_start|>";
            for (i, _) in s.match_indices(OPEN) {
                let b = i + OPEN.len();
                let e = s[b..].find(['\n', '<']).map_or(s.len(), |k| b + k);
                let body = if s[e..].starts_with('\n') { e + 1 } else { e };
                push(b, e, body);
            }
        }
        Template::Llama3 => {
            const OPEN: &str = "<|start_header_id|>";
            const CLOSE: &str = "<|end_header_id|>";
            for (i, _) in s.match_indices(OPEN) {
                let b = i + OPEN.len();
                let Some(k) = s[b..].find(CLOSE) else { continue };
                let e = b + k;
                let body = e + CLOSE.len();
                let body = body + (s[body..].len() - s[body..].trim_start_matches('\n').len());
                push(b, e, body);
            }
        }
        Template::DeepSeek => {
            for open in ["<｜User｜>", "<｜Assistant｜>"] {
                for (i, _) in s.match_indices(open) {
                    let b = i + "<｜".len();
                    let e = i + open.len() - "｜>".len();
                    push(b, e, i + open.len());
                }
            }
            out.sort_by_key(|l| l.bytes.start);
        }
        Template::Plain => {
            let mut line = 0;
            loop {
                let rest = &s[line..];
                for role in ["user", "assistant", "system"] {
                    if rest.strip_prefix(role).is_some_and(|r| r.starts_with(':')) {
                        push(line, line + role.len(), line + role.len() + 1);
                        break;
                    }
                }
                match rest.find('\n') {
                    Some(k) => line += k + 1,
                    None => break,
                }
            }
        }
    }
    out
}

/// One message of a conversation as plain text (see [`conversation`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Message {
    /// `user`, `assistant`, `system` (lower case, whatever the template calls them).
    pub role: String,
    /// The message without its header or closing token. A think block at the start is dropped.
    pub text: String,
    /// The turn has no closing token yet: the conversation ends inside this message.
    pub open: bool,
}

/// The conversation in `ids` as plain messages, in the template it was written in.
/// Think blocks are dropped (the next model should not see the last one's thinking).
pub fn conversation(tok: &Tok, ids: &[u32]) -> Result<Vec<Message>> {
    let t = Text::new(tok, ids)?;
    let s = t.text.as_str();
    let mut out = Vec::new();
    for h in headers(tok, &t) {
        let body = think_block(tok, s, h.body).map_or(h.body, |r| r.end);
        let end = turn_end(tok, s, h.body).max(body);
        out.push(Message {
            role: h.role.to_lowercase(),
            text: s[body..end].trim_start_matches('\n').to_string(),
            open: end == s.len(),
        });
    }
    Ok(out)
}

/// Token ids that write `msgs` in `tok`'s template: each message as its turn, and an
/// open message (the reply cut off mid-way) continued as the assistant's text so far.
pub fn carry(tok: &Tok, msgs: &[Message]) -> Result<Vec<u32>> {
    let mut ids: Vec<u32> = Vec::new();
    for m in msgs {
        let text = if m.open {
            reply_header(tok, &ids)? + &m.text
        } else {
            tok.turn(&m.role, &m.text, &ids, false)?
        };
        ids.extend(tok.encode(&text, ids.is_empty())?);
    }
    Ok(ids)
}

/// Every chat header in `ids`, in order.
pub fn labels(tok: &Tok, ids: &[u32]) -> Result<Vec<Label>> {
    Ok(headers(tok, &Text::new(tok, ids)?))
}

/// End of the turn whose message starts at `body` (the closing token, the next
/// header, or the end of the context).
fn turn_end(tok: &Tok, s: &str, body: usize) -> usize {
    let marks: &[&str] = match tok.template {
        Template::ChatMl { .. } => &["<|im_end|>", "<|im_start|>"],
        Template::Llama3 => &["<|eot_id|>", "<|start_header_id|>"],
        Template::DeepSeek => &[crate::tokens::DS_END, "<｜User｜>", "<｜Assistant｜>"],
        Template::Plain => &["\n"],
    };
    marks.iter().filter_map(|m| s[body..].find(m)).min().map_or(s.len(), |k| body + k)
}

/// Bytes of a `<think>...</think>` block (and the newlines after it) at the start of
/// the message beginning at `body`.
fn think_block(tok: &Tok, s: &str, body: usize) -> Option<Range<usize>> {
    if !tok.can_think() || !s[body..].starts_with("<think>") {
        return None;
    }
    let end = turn_end(tok, s, body);
    let close = s[body..end].find("</think>")? + body + "</think>".len();
    let after = s[close..end].len() - s[close..end].trim_start_matches('\n').len();
    Some(body..close + after)
}

fn swap_name(role: &str) -> Option<&'static str> {
    match role {
        "user" => Some("assistant"),
        "assistant" => Some("user"),
        "User" => Some("Assistant"),
        "Assistant" => Some("User"),
        _ => None,
    }
}

/// Swap every `user` and `assistant` label in the context and strip the think block
/// from turns that become user turns (see the module docs). Returns how many labels
/// were swapped.
pub fn swap_roles(session: &mut Session, tok: &Tok, mode: Mode) -> Result<usize> {
    swap(session, tok, mode, true)
}

/// Swap every `user` and `assistant` label and change nothing else (its own inverse).
pub fn swap_labels(session: &mut Session, tok: &Tok, mode: Mode) -> Result<usize> {
    swap(session, tok, mode, false)
}

fn swap(session: &mut Session, tok: &Tok, mode: Mode, strip_think: bool) -> Result<usize> {
    let ids = session.tokens();
    let t = Text::new(tok, &ids)?;
    // Text edits: (bytes, replacement), in order.
    let mut edits: Vec<(Range<usize>, &str)> = Vec::new();
    for h in headers(tok, &t) {
        let Some(new) = swap_name(&h.role) else { continue };
        edits.push((h.bytes.clone(), new));
        if strip_think && h.role.eq_ignore_ascii_case("assistant") {
            if let Some(r) = think_block(tok, &t.text, h.body) {
                edits.push((r, ""));
            }
        }
    }
    let swapped = edits.iter().filter(|(_, w)| !w.is_empty()).count();
    if edits.is_empty() {
        return Ok(0);
    }

    // Group edits that touch the same tokens, then re-encode each group's tokens.
    let mut groups: Vec<(Range<usize>, Vec<(Range<usize>, &str)>)> = Vec::new();
    for (b, w) in edits {
        let r = t.tokens(b.start, b.end);
        match groups.last_mut() {
            Some((g, es)) if r.start < g.end => {
                g.end = g.end.max(r.end);
                es.push((b, w));
            }
            _ => groups.push((r, vec![(b, w)])),
        }
    }
    let mut offset: isize = 0;
    let mut first = None;
    for (r, es) in groups {
        let (cb, ce) = (t.start_of(r.start), t.start_of(r.end));
        let mut new = String::new();
        let mut at = cb;
        for (b, w) in es {
            new.push_str(&t.text[at..b.start]);
            new.push_str(w);
            at = b.end;
        }
        new.push_str(&t.text[at..ce]);
        let new_ids = if new.is_empty() { vec![] } else { tok.encode(&new, false)? };
        let start = (r.start as isize + offset) as usize;
        let end = (r.end as isize + offset) as usize;
        // Splice each one; an exact swap recomputes once from the first edit below.
        session.replace_tokens(start..end, &new_ids, Mode::Splice)?;
        offset += new_ids.len() as isize - r.len() as isize;
        first.get_or_insert(start);
    }
    if mode == Mode::Exact {
        if let Some(f) = first {
            session.recompute_from(f)?;
        }
    }
    Ok(swapped)
}

/// Text that closes the turn open at the end of `context` and opens an assistant
/// turn (with Qwen3's empty think block when thinking is off), like [`Tok::turn`].
pub fn reply_header(tok: &Tok, context: &[u32]) -> Result<String> {
    let tail = tok.decode(&context[context.len().saturating_sub(4)..])?;
    let mut s = String::new();
    match tok.template {
        Template::ChatMl { think } => {
            if !context.is_empty() {
                if tail.ends_with("<|im_end|>") {
                    s.push('\n');
                } else if !tail.ends_with("<|im_end|>\n") {
                    s.push_str("<|im_end|>\n");
                }
            }
            s += "<|im_start|>assistant\n";
            if think && !tok.thinking {
                s += "<think>\n\n</think>\n\n";
            }
        }
        Template::Llama3 => {
            if !context.is_empty() && !tail.ends_with("<|eot_id|>") {
                s += "<|eot_id|>";
            }
            s += "<|start_header_id|>assistant<|end_header_id|>\n\n";
        }
        Template::DeepSeek => {
            let text = tok.decode(context)?;
            if text.rfind("<｜Assistant｜>") > text.rfind("<｜User｜>") && !tail.ends_with(crate::tokens::DS_END) {
                s += crate::tokens::DS_END;
            }
            s += "<｜Assistant｜>";
            s += if tok.thinking { "<think>\n" } else { "<think>\n\n</think>\n\n" };
        }
        Template::Plain => {
            if !context.is_empty() && !tail.ends_with('\n') {
                s.push('\n');
            }
            s += "assistant:";
        }
    }
    Ok(s)
}

/// What [`self_talk`] reports to its callback.
#[derive(Debug)]
pub enum Talk<'a> {
    /// Reply `turn` (0-based) is about to be generated; `swapped` labels were
    /// swapped first (0 when the model was answering a user turn already).
    Turn { turn: usize, swapped: usize },
    /// A token of reply `turn` was fed.
    Token { turn: usize, step: &'a Step },
}

/// Where the conversation stands at the end of the context.
enum Next {
    /// An open assistant turn with nothing in it yet: just generate.
    Generate,
    /// The last turn is the user's: open an assistant turn.
    Open,
    /// The last turn is the model's reply: swap, then open an assistant turn.
    Swap,
}

fn next(tok: &Tok, ids: &[u32]) -> Result<Next> {
    let t = Text::new(tok, ids)?;
    let hs = headers(tok, &t);
    let Some(last) = hs.iter().rev().find(|h| swap_name(&h.role).is_some()) else {
        bail!("no user or assistant turn in the context to answer");
    };
    let s = &t.text;
    Ok(match last.role.as_str() {
        "user" => Next::Open,
        _ => {
            let body = think_block(tok, s, last.body).map_or(last.body, |r| r.end);
            let open = turn_end(tok, s, body) == s.len();
            if open && s[body..].trim().is_empty() && hs.last() == Some(last) { Next::Generate } else { Next::Swap }
        }
    })
}

/// Let the model hold a conversation with itself for `turns` replies of at most
/// `max_tokens` each. Each reply: if the model's own reply is the last turn, swap
/// the labels ([`swap_roles`] with `mode`) so it becomes the user's message, close
/// that turn, open an assistant turn and generate until end-of-turn. If the context
/// ends in a user turn or an empty assistant turn, the first reply simply answers it.
///
/// With [`Template::Plain`] there is no end-of-turn token, so a reply also ends at
/// its first newline (the newline is dropped).
///
/// `on_token` sees every event and may edit the session; returning [`Flow::Stop`]
/// ends the whole conversation. Returns how each reply ended.
pub fn self_talk<F>(
    session: &mut Session,
    tok: &Tok,
    turns: usize,
    max_tokens: usize,
    mode: Mode,
    mut on_token: F,
) -> Result<Vec<Stop>>
where
    F: FnMut(&mut Session, Talk<'_>) -> Result<Flow>,
{
    let mut stops = Vec::with_capacity(turns);
    for turn in 0..turns {
        let mut swapped = 0;
        // After a reply, always swap (even an empty reply leaves an empty open turn).
        let n = if turn == 0 { next(tok, &session.tokens())? } else { Next::Swap };
        match n {
            Next::Generate => {}
            n => {
                if matches!(n, Next::Swap) {
                    swapped = swap_roles(session, tok, mode)?;
                }
                let head = reply_header(tok, &session.tokens())?;
                let ids = tok.encode(&head, session.is_empty())?;
                session.feed(&ids)?;
            }
        }
        if on_token(session, Talk::Turn { turn, swapped })? == Flow::Stop {
            stops.push(Stop::Callback);
            break;
        }
        let mut user_stop = false;
        let plain = tok.template == Template::Plain;
        let stop = session.generate(max_tokens, |s, step| {
            if plain {
                if let Some(i) = step.slot {
                    let piece = tok.piece_at(&s.tokens(), i)?;
                    if let Some(k) = piece.find('\n') {
                        s.truncate(i)?;
                        if k > 0 {
                            let ids = tok.encode(&piece[..k], false)?;
                            s.feed(&ids)?;
                        }
                        return Ok(Flow::Stop);
                    }
                }
            }
            let flow = on_token(s, Talk::Token { turn, step })?;
            user_stop = flow == Flow::Stop;
            Ok(flow)
        })?;
        let stop = if stop == Stop::Callback && !user_stop { Stop::Eos } else { stop };
        stops.push(stop);
        if user_stop {
            break;
        }
    }
    Ok(stops)
}
